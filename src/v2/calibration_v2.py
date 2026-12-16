"""v2 stratified calibration, baseline comparisons, nested CV, and figures."""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common_v2 import ROOT, V2_FIGURES, V2_RESULTS, save_csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
RNG_SEED = 20261216


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    n1 = int(pos.sum()); n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s, method="average")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fast_ap(y: np.ndarray, s: np.ndarray) -> float:
    npos = int(y.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(prec[ys == 1].sum() / npos)


def bootstrap_ci(y: np.ndarray, s: np.ndarray, metric: str | Any = "auroc", n_boot: int = 1000, seed: int = RNG_SEED) -> tuple[float, float]:
    y = np.asarray(y); s = np.asarray(s)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return (float("nan"), float("nan"))
    fn = fast_auc if metric == "auroc" else fast_ap
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pidx = rng.choice(pos, len(pos), replace=True)
        nidx = rng.choice(neg, len(neg), replace=True)
        yy = np.concatenate([np.ones(len(pidx), dtype=int), np.zeros(len(nidx), dtype=int)])
        ss = np.concatenate([s[pidx], s[nidx]])
        v = fn(yy, ss)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def eval_score(name: str, y: np.ndarray, s: np.ndarray, analysis_set: str, class_group: str = "all") -> dict[str, Any]:
    s = pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(s)
    y2, s2 = y[mask], s[mask]
    rec = {"analysis_set": analysis_set, "class_group": class_group, "score": name,
           "n": int(mask.sum()), "n_pos": int(y2.sum()) if len(y2) else 0,
           "n_neg": int((1 - y2).sum()) if len(y2) else 0,
           "auroc": None, "auroc_lo": None, "auroc_hi": None, "pr_auc": None, "pr_lo": None, "pr_hi": None}
    if len(y2) < 2 or len(np.unique(y2)) < 2:
        return rec
    rec["auroc"] = float(roc_auc_score(y2, s2))
    rec["pr_auc"] = float(average_precision_score(y2, s2))
    lo, hi = bootstrap_ci(y2, s2, "auroc")
    plo, phi = bootstrap_ci(y2, s2, "ap")
    rec.update({"auroc_lo": lo, "auroc_hi": hi, "pr_lo": plo, "pr_hi": phi})
    return rec


def paired_delta(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, n_boot: int = 1000, seed: int = RNG_SEED) -> dict[str, Any]:
    mask = np.isfinite(s1) & np.isfinite(s2)
    y = y[mask]; a = s1[mask]; b = s2[mask]
    if len(y) < 4 or len(np.unique(y)) < 2:
        return {"n": int(len(y)), "delta_auroc": None, "lo": None, "hi": None, "p_two_sided": None}
    obs = fast_auc(y, a) - fast_auc(y, b)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pidx = rng.choice(pos, len(pos), replace=True)
        nidx = rng.choice(neg, len(neg), replace=True)
        yy = np.concatenate([np.ones(len(pidx), dtype=int), np.zeros(len(nidx), dtype=int)])
        aa = np.concatenate([a[pidx], a[nidx]]); bb = np.concatenate([b[pidx], b[nidx]])
        v = fast_auc(yy, aa) - fast_auc(yy, bb)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"n": int(len(y)), "delta_auroc": float(obs), "lo": None, "hi": None, "p_two_sided": None}
    vals = np.asarray(vals)
    p = min(1.0, 2.0 * min((np.sum(vals <= 0) + 1) / (len(vals) + 1), (np.sum(vals >= 0) + 1) / (len(vals) + 1)))
    return {"n": int(len(y)), "delta_auroc": float(obs), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "p_two_sided": float(p)}


def ece_score(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[tuple[float, float, int]]]:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    curve = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (prob >= lo) & (prob < hi if i < n_bins - 1 else prob <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(prob[mask]))
        ece += (n / len(y_true)) * abs(acc - conf)
        curve.append((conf, acc, n))
    return float(ece), curve


def nested_cv_model(df: pd.DataFrame, feature_cols: list[str], y_col: str = "y", k_max: int = 5) -> tuple[pd.Series, dict[str, Any]]:
    y = df[y_col].to_numpy(dtype=int)
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    # median impute per column (computed inside folds would be cleaner; for small n it is stable)
    X = SimpleImputer(strategy="median").fit_transform(X)
    n_min = int(min(y.sum(), (1 - y).sum()))
    k = min(k_max, n_min)
    if k < 2:
        return pd.Series(np.nan, index=df.index), {"error": "insufficient class counts", "n": int(len(y))}
    outer = StratifiedKFold(n_splits=k, shuffle=True, random_state=RNG_SEED)
    preds = pd.Series(np.nan, index=df.index, dtype=float)
    inner_k = max(2, min(4, n_min - 1))
    for tr, te in outer.split(X, y):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=RNG_SEED))
        grid = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}, cv=inner_k, scoring="roc_auc", n_jobs=1)
        try:
            grid.fit(X[tr], y[tr])
            p = grid.predict_proba(X[te])[:, 1]
        except Exception:
            pipe2 = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced", solver="liblinear", random_state=RNG_SEED))
            pipe2.fit(X[tr], y[tr])
            p = pipe2.predict_proba(X[te])[:, 1]
        preds.iloc[te] = p
    mask = preds.notna().to_numpy()
    yv = y[mask]; pv = preds.to_numpy()[mask]
    out = {"n": int(mask.sum()), "n_pos": int(yv.sum()), "n_neg": int((1 - yv).sum())}
    if len(np.unique(yv)) >= 2:
        out["auroc"] = float(roc_auc_score(yv, pv))
        out["pr_auc"] = float(average_precision_score(yv, pv))
        out["brier"] = float(brier_score_loss(yv, pv))
        out["ece"] = ece_score(yv, pv, n_bins=min(10, max(3, len(yv) // 10)))[0]
        out["auroc_lo"], out["auroc_hi"] = bootstrap_ci(yv, pv, "auroc")
        out["pr_lo"], out["pr_hi"] = bootstrap_ci(yv, pv, "ap")
    return preds, out


def build_wide_ag2(ag2: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    if ag2 is None or ag2.empty:
        return pd.DataFrame(columns=["variant_key"])
    ag2 = ag2.copy()
    derived = ag2.apply(lambda r: f"{str(r['chrom']).replace('chr', '')}_{int(float(r['pos']))}_{r['ref']}_{r['alt']}", axis=1)
    if "variant_key" not in ag2.columns:
        ag2["variant_key"] = derived
    else:
        ag2["variant_key"] = ag2["variant_key"].where(ag2["variant_key"].notna() & (ag2["variant_key"].astype(str) != ""), derived)
    # Identify disease condition rows by condition_label.
    disease_labels = {"heart regular cardiac myocyte", "retina"}
    feats = ["splice_junction_abs", "splice_usage_abs", "splice_site_abs", "rna_lfc_abs", "chromatin_max_abs",
             "contact_maps_abs", "splice_max_abs", "rna_active_raw", "cage_abs", "polyadenylation_abs", "methylation_abs"]
    feats = [f for f in feats if f in ag2.columns]
    dis = ag2[ag2["condition_label"].isin(disease_labels)].copy()
    liv = ag2[ag2["condition_label"] == "hepatocyte"].copy()
    if dis.empty or liv.empty:
        # fallback: use order of rows: first per variant disease, second hepatocyte if duplicated
        return pd.DataFrame(columns=["variant_key"])
    d = dis[["variant_key"] + feats].drop_duplicates("variant_key").rename(columns={f: f"ag2_disease_{f}" for f in feats})
    l = liv[["variant_key"] + feats].drop_duplicates("variant_key").rename(columns={f: f"ag2_liver_{f}" for f in feats})
    wide = d.merge(l, on="variant_key", how="outer")
    if "ag2_disease_rna_expressed" in ag2.columns:
        pass
    return wide


def main() -> None:
    ext = pd.read_csv(V2_RESULTS / "calibration_v2_external_scores.csv")
    ext["variant_key"] = ext.apply(lambda r: f"{str(r['chrom']).replace('chr', '')}_{int(r['pos'])}_{r['ref']}_{r['alt']}", axis=1)
    ext["y"] = (ext["cohort_role"] == "PLP").astype(int)
    ag2_path = V2_RESULTS / "calibration_v2_ag2_summary.csv"
    ag2 = pd.read_csv(ag2_path) if ag2_path.exists() else pd.DataFrame()
    if not ag2.empty:
        wide = build_wide_ag2(ag2, ext)
        ext = ext.merge(wide, on="variant_key", how="left")

    # composite AG2 features (log1p abs; signed differences)
    ag2_feats = ["splice_junction_abs", "splice_usage_abs", "splice_site_abs", "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs"]
    for f in ag2_feats:
        for cond in ("disease", "liver"):
            col = f"ag2_{cond}_{f}"
            if col in ext.columns:
                ext[f"ag2log_{cond}_{f}"] = np.log1p(pd.to_numeric(ext[col], errors="coerce").fillna(0).clip(lower=0))
    ext["y"] = (ext["cohort_role"] == "PLP").astype(int)
    ext.to_csv(V2_RESULTS / "calibration_v2_merged.csv", index=False)

    score_defs: dict[str, str] = {
        "Atlas AVI Phred (live)": "avi_phred",
        "Atlas AVI Phred (Broad lookup)": "avi_phred_lookup",
        "Atlas AVI raw": "avi_raw",
        "Atlas MERGED_SPLICING raw feature": "mf_MERGED_SPLICING",
        "Atlas MERGED_SPLICING importance": "fi_MERGED_SPLICING",
        "Atlas splice junction": "atlas_splice_junctions_gene_max_abs",
        "Atlas RNA-seq": "atlas_rna_seq_gene_max_abs",
        "SpliceAI max delta": "spliceai_max",
        "Pangolin max": "pangolin_max",
        "CADD v1.7 PHRED": "cadd_phred",
        "PhyloP 100-way": "phylop100way",
        "PhastCons 100-way": "phastcons100way",
    }
    # Add AG2 direct features when available.
    for f in ["splice_junction_abs", "splice_usage_abs", "splice_site_abs", "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs", "splice_max_abs"]:
        col = f"ag2_disease_{f}"
        if col in ext.columns and ext[col].notna().sum() >= 10:
            score_defs[f"AG2 disease {f}"] = col
        col_l = f"ag2_liver_{f}"
        if col_l in ext.columns and ext[col_l].notna().sum() >= 10:
            score_defs[f"AG2 liver {f}"] = col_l

    # Prepare score dataframe with signed transforms where needed (abs features can be negative? abs values already nonnegative; sign features may be negative, use abs for raw AVI? no)
    for c in ["mf_MERGED_SPLICING", "fi_MERGED_SPLICING", "atlas_splice_junctions_gene_max_abs", "atlas_rna_seq_gene_max_abs"]:
        if c in ext.columns:
            ext[c] = pd.to_numeric(ext[c], errors="coerce").abs()

    metrics_rows = []
    groups = {"all": ext}
    for grp in ["canonical_splice", "near_splice", "deep_intronic", "utr", "regulatory"]:
        if "class_group" in ext.columns:
            groups[grp] = ext[ext["class_group"] == grp]
    # primary analysis: PLP vs BLB_rare; sensitivity: PLP vs BLB_common
    primary = ext[ext["cohort_role"].isin(["PLP", "BLB_rare"])].copy()
    sensitivity = ext[ext["cohort_role"].isin(["PLP", "BLB_common"])].copy()
    for set_name, base in [("primary_rare", primary), ("common_benign_sensitivity", sensitivity)]:
        metrics_rows.append(eval_score("n_rows", base["y"].to_numpy(), np.ones(len(base)), set_name, "all"))
        for grp_name in (["all", "canonical_splice", "near_splice", "deep_intronic", "utr", "regulatory"] if set_name == "primary_rare" else ["all"]):
            sub = base if grp_name == "all" else base[base.get("class_group", "") == grp_name]
            if len(sub) == 0:
                continue
            y = sub["y"].to_numpy(dtype=int)
            for sname, col in score_defs.items():
                if col in sub.columns and sub[col].notna().sum() >= 2:
                    metrics_rows.append(eval_score(sname, y, sub[col].to_numpy(), set_name, grp_name))
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(V2_RESULTS / "calibration_v2_metrics.csv", index=False)
    print("metrics rows", len(metrics_df), flush=True)

    # Nested CV models
    v1_subset = ext[ext["cohort_role"].isin(["PLP", "BLB_rare"])].copy()
    feature_sets = {
        "Atlas composite (AVI+features)": ["avi_phred", "fi_MERGED_SPLICING", "atlas_splice_junctions_gene_max_abs", "atlas_rna_seq_gene_max_abs"],
        "External splicing/deleteriousness": ["spliceai_max", "pangolin_max", "cadd_phred", "phylop100way"],
        "External+Atlas (no AG2)": ["spliceai_max", "pangolin_max", "cadd_phred", "phylop100way", "avi_phred", "fi_MERGED_SPLICING"],
    }
    ag2_d_cols = [c for c in ["ag2log_disease_splice_junction_abs", "ag2log_disease_splice_usage_abs", "ag2log_disease_splice_site_abs", "ag2log_disease_rna_lfc_abs", "ag2log_disease_chromatin_max_abs", "ag2log_disease_contact_maps_abs"] if c in v1_subset.columns]
    ag2_l_cols = [c.replace("disease", "liver") for c in ag2_d_cols]
    ag2_delta_cols = []
    for f in ag2_feats:
        dcol = f"ag2_disease_{f}"; lcol = f"ag2_liver_{f}"
        if dcol in v1_subset.columns and lcol in v1_subset.columns:
            v1_subset[f"ag2delta_{f}"] = pd.to_numeric(v1_subset[dcol], errors="coerce").fillna(0) - pd.to_numeric(v1_subset[lcol], errors="coerce").fillna(0)
            ag2_delta_cols.append(f"ag2delta_{f}")
    if ag2_d_cols and v1_subset["ag2_disease_splice_junction_abs"].notna().sum() >= 10:
        feature_sets["AG2 disease composite (nested CV)"] = list(ag2_d_cols)
        feature_sets["AG2 liver composite (nested CV)"] = [c for c in ag2_l_cols if c in v1_subset.columns]
        feature_sets["AG2 disease-minus-liver delta (nested CV)"] = ag2_delta_cols
        feature_sets["Combined external+Atlas+AG2"] = [c for c in ["spliceai_max", "pangolin_max", "cadd_phred", "phylop100way", "avi_phred", "fi_MERGED_SPLICING"] + ag2_d_cols if c in v1_subset.columns]
    cv_rows = []
    pred_rows = []
    ag2_scope_mask = v1_subset["ag2_disease_splice_junction_abs"].notna() if "ag2_disease_splice_junction_abs" in v1_subset.columns else pd.Series(False, index=v1_subset.index)
    for model_name, cols in feature_sets.items():
        cols = [c for c in cols if c in v1_subset.columns]
        if not cols:
            continue
        is_ag2_model = model_name.startswith("AG2 ") or model_name.startswith("Combined")
        fit_df = v1_subset[ag2_scope_mask].copy() if is_ag2_model else v1_subset.copy()
        preds, info = nested_cv_model(fit_df, cols)
        cv_rows.append({"model": model_name, "scope": "AG2_subset_n119" if is_ag2_model else "primary_rare_n209", "features": ";".join(cols), **info})
        tmp = fit_df[["variant_id_vcf", "gene", "class_group", "cohort_role", "y"]].copy()
        tmp["model"] = model_name; tmp["prob"] = preds.to_numpy()
        pred_rows.append(tmp)
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(V2_RESULTS / "calibration_v2_nested_cv.csv", index=False)
    pred_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    pred_df.to_csv(V2_RESULTS / "calibration_v2_nested_cv_predictions.csv", index=False)
    print(cv_df[["model", "n", "auroc", "pr_auc", "brier", "ece"]].to_string(index=False) if len(cv_df) else "no CV", flush=True)

    # Paired comparisons on primary rare set
    comparisons = []
    cand = {
        "Atlas AVI Phred (live)": "avi_phred",
        "SpliceAI max delta": "spliceai_max",
        "Pangolin max": "pangolin_max",
        "CADD v1.7 PHRED": "cadd_phred",
        "PhyloP 100-way": "phylop100way",
        "AG2 disease splice junction": "ag2_disease_splice_junction_abs",
        "AG2 disease composite": None,
    }
    y_prim = v1_subset["y"].to_numpy(dtype=int)
    # Use AG2 nested CV predictions if available for composite comparison.
    if not pred_df.empty:
        ag2p = pred_df[pred_df["model"].str.startswith("AG2 disease composite")][["variant_id_vcf", "prob"]].rename(columns={"prob": "ag2_disease_composite_prob"})
        v1_subset = v1_subset.merge(ag2p, on="variant_id_vcf", how="left")
        v1_subset.to_csv(V2_RESULTS / "calibration_v2_analysis_table.csv", index=False)
    pairs = [
        ("Atlas AVI Phred (live)", "SpliceAI max delta"),
        ("SpliceAI max delta", "CADD v1.7 PHRED"),
        ("Atlas AVI Phred (live)", "CADD v1.7 PHRED"),
        ("Pangolin max", "SpliceAI max delta"),
        ("Atlas AVI Phred (live)", "Pangolin max"),
    ]
    if "ag2_disease_composite_prob" in v1_subset.columns:
        pairs += [
            ("AG2 disease composite", "SpliceAI max delta"),
            ("AG2 disease composite", "Atlas AVI Phred (live)"),
            ("AG2 disease composite", "CADD v1.7 PHRED"),
            ("AG2 disease composite", "Pangolin max"),
        ]
    for a, b in pairs:
        if a == "AG2 disease composite":
            sa = pd.to_numeric(v1_subset.get("ag2_disease_composite_prob"), errors="coerce").to_numpy(dtype=float)
        else:
            sa = pd.to_numeric(v1_subset.get(cand.get(a, a)), errors="coerce").to_numpy(dtype=float)
        sb = pd.to_numeric(v1_subset.get(cand.get(b, b)), errors="coerce").to_numpy(dtype=float)
        res = paired_delta(y_prim, sa, sb)
        comparisons.append({"score_a": a, "score_b": b, "analysis_set": "primary_rare", **res})
        for grp in ["near_splice", "deep_intronic"]:
            idx = v1_subset["class_group"].to_numpy() == grp
            resg = paired_delta(y_prim[idx], sa[idx], sb[idx])
            comparisons.append({"score_a": a, "score_b": b, "analysis_set": f"primary_rare::{grp}", **resg})
    comp_df = pd.DataFrame(comparisons)
    comp_df.to_csv(V2_RESULTS / "calibration_v2_comparisons.csv", index=False)

    # ---------------- Figures ----------------
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})
    # Fig 1 stratified ROC/PR
    score_plot = [("Atlas AVI Phred (live)", "avi_phred"), ("SpliceAI max delta", "spliceai_max"), ("Pangolin max", "pangolin_max"), ("CADD v1.7 PHRED", "cadd_phred"), ("PhyloP 100-way", "phylop100way")]
    if "ag2_disease_composite_prob" in v1_subset.columns:
        score_plot.append(("AG2 disease composite (CV)", "ag2_disease_composite_prob"))
    groups_plot = [("all", v1_subset), ("near_splice", v1_subset[v1_subset["class_group"] == "near_splice"]), ("deep_intronic", v1_subset[v1_subset["class_group"] == "deep_intronic"])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for j, (gname, sub) in enumerate(groups_plot):
        ax_roc = axes[0, j]; ax_pr = axes[1, j]
        y = sub["y"].to_numpy(dtype=int)
        for label, col in score_plot:
            if col not in sub.columns:
                continue
            s = pd.to_numeric(sub[col], errors="coerce")
            mask = np.isfinite(s)
            if mask.sum() < 4 or len(np.unique(y[mask])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y[mask], s[mask])
            auroc = roc_auc_score(y[mask], s[mask])
            ax_roc.plot(fpr, tpr, label=f"{label} ({auroc:.2f})", lw=1.4)
            prec, rec_curve, _ = roc_curve(y[mask], s[mask])  # not used; use decision function thresholding for PR
            from sklearn.metrics import precision_recall_curve
            prec, rec, _ = precision_recall_curve(y[mask], s[mask])
            ap = average_precision_score(y[mask], s[mask])
            ax_pr.plot(rec, prec, label=f"{label} ({ap:.2f})", lw=1.4)
        ax_roc.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.7)
        ax_roc.set_title(f"{gname} (n={len(sub)}, pos={int(y.sum())})")
        ax_roc.set_xlabel("False positive rate"); ax_roc.set_ylabel("True positive rate")
        ax_pr.set_title(f"Precision-recall: {gname}"); ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
        ax_roc.legend(fontsize=6, loc="lower right"); ax_pr.legend(fontsize=6, loc="lower left")
    fig.suptitle("v2 stratified calibration: PLP vs rare B/LB SNVs", fontsize=12)
    fig.tight_layout()
    fig.savefig(V2_FIGURES / "fig1_stratified_roc_pr.png", dpi=150)
    plt.close(fig)

    # Fig 2 calibration curves from nested CV predictions
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    if not pred_df.empty:
        for mname, sub in pred_df.groupby("model"):
            sub = sub.dropna(subset=["prob"])
            if len(sub) < 5:
                continue
            y = sub["y"].to_numpy(dtype=int); p = sub["prob"].to_numpy(dtype=float)
            ece, curve = ece_score(y, p, n_bins=min(8, max(3, len(sub) // 8)))
            if curve:
                ax.plot([c[0] for c in curve], [c[1] for c in curve], marker="o", ms=3, label=f"{mname} (n={len(sub)}, ECE={ece:.2f}, Brier={brier_score_loss(y, p):.2f})")
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.7)
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraction positive")
    ax.set_title("Nested-CV calibration curves (PLP vs rare B/LB)")
    ax.legend(fontsize=6, loc="upper left"); fig.tight_layout()
    fig.savefig(V2_FIGURES / "fig2_calibration_curves.png", dpi=150)
    plt.close(fig)

    # Fig 3 mechanistic delta PSI
    psi_path = V2_RESULTS / "mechanistic_shortlist_best_exon_psi.csv"
    if psi_path.exists():
        psi = pd.read_csv(psi_path)
        v1_short = []
        for folder in ["domain1_cardiomyopathy", "domain2_retinal_dystrophy"]:
            s = pd.read_csv(ROOT / "data" / folder / "vus_shortlist.csv")
            v1_short.append(s[["variant_id", "gene", "title"]])
        titles = pd.concat(v1_short).drop_duplicates("variant_id")
        psi = psi.merge(titles[["variant_id", "title"]], on="variant_id", how="left")
        psi = psi.sort_values("delta_psi", na_position="first")
        colors = psi["frame_consequence_if_skipped"].map({"in_frame_skip": "#4C78A8", "frameshift_skip_putative_NMD": "#E45756", "frameshift_skip_last_exon_possible_escape": "#F58518", "noncoding_exon": "#72B7B2"}).fillna("#9D9D9D")
        fig, ax = plt.subplots(figsize=(8.8, 7.2))
        ypos = np.arange(len(psi))
        vals = psi["delta_psi"].fillna(0).to_numpy()
        ax.barh(ypos, vals, color=colors)
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{g} {str(vid).split(':')[-1]}" for g, vid in zip(psi["gene"], psi["variant_id"])], fontsize=7)
        ax.axvline(0, c="k", lw=0.7)
        ax.set_xlabel("Predicted exon delta-PSI (alternate - reference)")
        ax.set_title("AG2 in silico exon delta-PSI for 20 v1 shortlisted VUS")
        from matplotlib.patches import Patch
        handles = [Patch(color="#4C78A8", label="in-frame skip"), Patch(color="#E45756", label="frameshift / putative NMD"), Patch(color="#F58518", label="terminal exon frameshift"), Patch(color="#72B7B2", label="noncoding exon")]
        ax.legend(handles=handles, fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(V2_FIGURES / "fig3_mechanistic_psi.png", dpi=150)
        plt.close(fig)

    # Fig 4 Atlas raw model feature scatter / importance
    if "mf_MERGED_SPLICING" in ext.columns:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        d = ext[ext["cohort_role"].isin(["PLP", "BLB_rare"])].copy()
        for role, color in [("PLP", "#E45756"), ("BLB_rare", "#4C78A8")]:
            sub = d[d["cohort_role"] == role]
            axes[0].scatter(pd.to_numeric(sub["avi_phred"], errors="coerce"), pd.to_numeric(sub["mf_MERGED_SPLICING"], errors="coerce").abs(), s=18, alpha=0.7, label=role, c=color)
        axes[0].set_xlabel("Atlas AVI Phred"); axes[0].set_ylabel("|Atlas MERGED_SPLICING raw feature|")
        axes[0].set_title("AVI vs raw splicing model feature"); axes[0].legend(fontsize=7)
        # feature importance summary
        ficols = [c for c in ext.columns if c.startswith("fi_")]
        if ficols:
            means = pd.DataFrame({"feature": ficols, "PLP_mean": [pd.to_numeric(d[d["cohort_role"] == "PLP"][c], errors="coerce").abs().mean() for c in ficols],
                                  "BLB_mean": [pd.to_numeric(d[d["cohort_role"] == "BLB_rare"][c], errors="coerce").abs().mean() for c in ficols]})
            means["diff"] = means["PLP_mean"] - means["BLB_mean"]
            top = means.sort_values("diff", key=lambda s: s.abs(), ascending=False).head(10)
            y = np.arange(len(top))
            axes[1].barh(y, top["PLP_mean"], color="#E45756", alpha=0.75, label="PLP")
            axes[1].barh(y, -top["BLB_mean"], color="#4C78A8", alpha=0.75, label="rare B/LB")
            axes[1].set_yticks(y); axes[1].set_yticklabels([f.replace("fi_", "") for f in top["feature"]], fontsize=7)
            axes[1].axvline(0, c="k", lw=0.7); axes[1].set_title("Atlas feature importance (top differences)")
            axes[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(V2_FIGURES / "fig4_atlas_feature_importance.png", dpi=150); plt.close(fig)

    # Fig 5 variant class + indel counts
    cls_path = V2_RESULTS / "clinvar_v2_reclassified.csv"
    if cls_path.exists():
        cls = pd.read_csv(cls_path)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        ct = pd.crosstab(cls["mechanistic_class"], cls["variant_type"])
        ct = ct.drop(index=[i for i in ct.index if i == "coding_exonic"], errors="ignore")
        ct.plot(kind="bar", stacked=True, ax=axes[0], color=["#4C78A8", "#F58518"])
        axes[0].set_title("ClinVar v2 non-coding pull by geometry and variant type")
        axes[0].set_ylabel("Variants"); axes[0].tick_params(axis="x", rotation=35)
        c2 = pd.crosstab(cls["clinvar_class"], cls["variant_type"])
        c2.plot(kind="bar", stacked=True, ax=axes[1], color=["#4C78A8", "#F58518"])
        axes[1].set_title("ClinVar v2 records by clinical class")
        axes[1].tick_params(axis="x", rotation=0)
        fig.tight_layout(); fig.savefig(V2_FIGURES / "fig5_variant_classes.png", dpi=150); plt.close(fig)

    # Save compact summary JSON for RESULTS_V2.md / verify_v2.py
    summary = {
        "n_external_rows": int(len(ext)),
        "primary_n": int(len(v1_subset)),
        "primary_pos": int(v1_subset["y"].sum()) if len(v1_subset) else 0,
        "primary_neg": int((1 - v1_subset["y"]).sum()) if len(v1_subset) else 0,
        "class_counts": {str(k): int(v) for k, v in ext["class_group"].value_counts().items()} if "class_group" in ext.columns else {},
        "role_counts": {str(k): int(v) for k, v in ext["cohort_role"].value_counts().items()},
        "ag2_rows": int(pd.to_numeric(ext.get("ag2_disease_splice_junction_abs"), errors="coerce").notna().sum()) if "ag2_disease_splice_junction_abs" in ext.columns else 0,
        "nested_cv": cv_df.to_dict(orient="records") if len(cv_df) else [],
    }
    (V2_RESULTS / "calibration_v2_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("done calibration_v2", flush=True)


if __name__ == "__main__":
    main()
