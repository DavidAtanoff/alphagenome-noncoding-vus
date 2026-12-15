"""Calibration metrics, thresholds, and Atlas-based VUS shortlist."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .annotations import annotate_gnomad, annotate_rsid
from .clinvar import is_rare
from .common import CONTROL_LABEL, DISEASE_LABEL, RESULTS, save_json

AG2_FEATURES = [
    "splice_junction_abs",
    "splice_usage_abs",
    "splice_site_abs",
    "rna_lfc_abs",
    "chromatin_max_abs",
    "contact_maps_abs",
]
ATLAS_FEATURES = [
    "avi_phred",
    "fi_MERGED_SPLICING",
    "atlas_splice_junctions_gene_max_abs",
    "atlas_rna_seq_gene_max_abs",
]


def bootstrap_ci(y: np.ndarray, score: np.ndarray, fn, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        try:
            vals.append(fn(y[idx], score[idx]))
        except Exception:
            continue
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def eval_metric(name: str, y: np.ndarray, score: np.ndarray, notes: str = "") -> dict[str, Any]:
    s = pd.to_numeric(pd.Series(score), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return {"metric": name, "n": len(y), "auroc": None, "auroc_lo": None, "auroc_hi": None, "pr_auc": None, "pr_lo": None, "pr_hi": None, "notes": notes}
    auroc = float(roc_auc_score(y, s))
    pr = float(average_precision_score(y, s))
    lo_a, hi_a = bootstrap_ci(y, s, roc_auc_score)
    lo_p, hi_p = bootstrap_ci(y, s, average_precision_score)
    return {
        "metric": name,
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "auroc": auroc,
        "auroc_lo": lo_a,
        "auroc_hi": hi_a,
        "pr_auc": pr,
        "pr_lo": lo_p,
        "pr_hi": hi_p,
        "notes": notes,
    }


def _matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    arr = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0).to_numpy(dtype=float)
    return np.log1p(arr)


def fit_model(X: np.ndarray, y: np.ndarray):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42),
    )
    model.fit(X, y)
    return model


def model_scores(X: np.ndarray, y: np.ndarray, prefix: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    model = fit_model(X, y)
    out[f"{prefix}_apparent"] = model.predict_proba(X)[:, 1]
    n_min = int(min(y.sum(), (1 - y).sum()))
    k = min(5, n_min)
    if k >= 2:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
        out[f"{prefix}_cv"] = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    else:
        out[f"{prefix}_cv"] = out[f"{prefix}_apparent"]
    out[f"{prefix}_model"] = model
    return out


def load_ag2_wide(path: Path) -> pd.DataFrame:
    ag2 = pd.read_csv(path)
    keep = ["variant_id"] + [c for c in AG2_FEATURES + ["rna_active_raw", "rna_lfc_raw", "rna_lfc_direction", "rna_expressed", "splice_junction_raw", "splice_usage_raw", "splice_site_raw", "splice_max_abs", "any_track_max_abs", "ag2_error"] if c in ag2.columns]
    heart = ag2[ag2.condition_label == DISEASE_LABEL][keep].copy()
    heart = heart.rename(columns={c: f"heart_{c}" for c in keep if c != "variant_id" and c != "ag2_error"})
    liver = ag2[ag2.condition_label == CONTROL_LABEL][keep].copy()
    liver = liver.rename(columns={c: f"liver_{c}" for c in keep if c != "variant_id" and c != "ag2_error"})
    return heart.merge(liver, on="variant_id", how="outer")


def merged_calibration() -> tuple[pd.DataFrame, dict[str, Any]]:
    cal = pd.read_csv(RESULTS / "calibration_variants.csv").loc[:, lambda d: ~d.columns.duplicated()]
    atlas = pd.read_csv(RESULTS / "calibration_atlas_scores.csv").loc[:, lambda d: ~d.columns.duplicated()]
    atlas_keep = ["variant_id"] + [c for c in atlas.columns if c.startswith(("avi_", "fi_", "atlas_"))]
    atlas_keep = list(dict.fromkeys(atlas_keep))
    atlas = atlas[atlas_keep].copy()
    ag2 = load_ag2_wide(RESULTS / "calibration_ag2_summary.csv")
    df = cal.merge(atlas, on="variant_id", how="left").merge(ag2, on="variant_id", how="left")
    df = df.loc[:, ~df.columns.duplicated()].copy()
    info = {
        "n_total": int(len(df)),
        "n_pathogenic": int((df.clinvar_class == "PLP").sum()),
        "n_benign": int((df.clinvar_class == "BLB").sum()),
        "genes_pathogenic": sorted(df[df.clinvar_class == "PLP"].gene.unique().tolist()),
        "genes_benign": sorted(df[df.clinvar_class == "BLB"].gene.unique().tolist()),
        "consequence_counts": df.groupby(["clinvar_class", "consequence_category"]).size().to_dict(),
    }
    return df, info


def _emoji_key(k: Any) -> str:
    return str(k)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def threshold_stats(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {"threshold": float(threshold), "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def youden_threshold(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    candidates = np.unique(score)
    best_t = float(candidates[0]) if len(candidates) else 0.0
    best_j = -1.0
    for t in candidates:
        st = threshold_stats(y, score, float(t))
        j = st["sensitivity"] + st["specificity"] - 1.0
        if j > best_j:
            best_j = j
            best_t = float(t)
    out = threshold_stats(y, score, best_t)
    out["youden_j"] = float(best_j)
    return out


def high_specificity_threshold(y: np.ndarray, score: np.ndarray, target_spec: float = 0.90) -> dict[str, float]:
    neg = np.sort(score[y == 0])
    if len(neg) == 0:
        return threshold_stats(y, score, float("inf"))
    idx = int(np.ceil(target_spec * len(neg))) - 1
    idx = max(0, min(idx, len(neg) - 1))
    t = float(neg[idx]) + 1e-9
    out = threshold_stats(y, score, t)
    out["target_specificity"] = target_spec
    return out


def run_calibration() -> tuple[pd.DataFrame, dict[str, Any]]:
    df, info = merged_calibration()
    y = (df["clinvar_class"] == "PLP").astype(int).to_numpy()
    metrics: list[dict[str, Any]] = []

    # Single-metric Atlas and AG2 scoring
    single_scores: dict[str, pd.Series] = {}
    single_scores["atlas_avi_phred"] = pd.to_numeric(df.get("avi_phred"), errors="coerce").fillna(0)
    single_scores["atlas_avi_raw"] = pd.to_numeric(df.get("avi_raw"), errors="coerce").fillna(0)
    if "fi_MERGED_SPLICING" in df.columns:
        single_scores["atlas_merged_splicing_fi_abs"] = pd.to_numeric(df["fi_MERGED_SPLICING"], errors="coerce").abs().fillna(0)
    if "atlas_splice_junctions_gene_max_abs" in df.columns:
        single_scores["atlas_splice_junction_gene_abs"] = pd.to_numeric(df["atlas_splice_junctions_gene_max_abs"], errors="coerce").fillna(0)
    if "atlas_splice_site_usage_gene_max_abs" in df.columns:
        single_scores["atlas_splice_usage_gene_abs"] = pd.to_numeric(df["atlas_splice_site_usage_gene_max_abs"], errors="coerce").fillna(0)
    if "atlas_rna_seq_gene_max_abs" in df.columns:
        single_scores["atlas_rna_seq_gene_abs"] = pd.to_numeric(df["atlas_rna_seq_gene_max_abs"], errors="coerce").fillna(0)
    for cond in ("heart", "liver"):
        for feat in AG2_FEATURES:
            col = f"{cond}_{feat}"
            if col in df.columns:
                single_scores[f"{cond}_{feat}"] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        if f"{cond}_rna_lfc_abs" in df.columns and f"{cond}_splice_junction_abs" in df.columns:
            single_scores[f"{cond}_rna_junction_max"] = pd.concat(
                [pd.to_numeric(df[f"{cond}_rna_lfc_abs"], errors="coerce"), pd.to_numeric(df[f"{cond}_splice_junction_abs"], errors="coerce")], axis=1
            ).max(axis=1).fillna(0)
    for feat in ["splice_junction_abs", "splice_usage_abs", "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs"]:
        if f"heart_{feat}" in df.columns and f"liver_{feat}" in df.columns:
            single_scores[f"delta_heart_minus_liver_{feat}"] = pd.to_numeric(df[f"heart_{feat}"], errors="coerce").fillna(0) - pd.to_numeric(df[f"liver_{feat}"], errors="coerce").fillna(0)

    for name, s in single_scores.items():
        metrics.append(eval_metric(name, y, s.to_numpy()))

    # Atlas composite model
    atlas_cols = ["avi_phred", "fi_MERGED_SPLICING", "atlas_splice_junctions_gene_max_abs", "atlas_rna_seq_gene_max_abs"]
    for c in atlas_cols:
        if c not in df.columns:
            df[c] = 0.0
    X_atlas = _matrix(df, atlas_cols)
    X_atlas[:, 0] = pd.to_numeric(df["avi_phred"], errors="coerce").fillna(0).to_numpy()  # phred already log-like
    res_atlas = model_scores(X_atlas, y, "atlas_composite")
    metrics.append(eval_metric("atlas_composite_apparent", y, res_atlas["atlas_composite_apparent"], "logistic model; apparent"))
    metrics.append(eval_metric("atlas_composite_cv", y, res_atlas["atlas_composite_cv"], "logistic model; cross-validated"))
    df["atlas_composite_prob_apparent"] = res_atlas["atlas_composite_apparent"]
    df["atlas_composite_prob_cv"] = res_atlas["atlas_composite_cv"]

    # AG2 heart and liver composites
    heart_cols = [f"heart_{c}" for c in AG2_FEATURES]
    liver_cols = [f"liver_{c}" for c in AG2_FEATURES]
    for c in heart_cols + liver_cols:
        if c not in df.columns:
            df[c] = 0.0
    X_heart = _matrix(df, heart_cols)
    X_liver = _matrix(df, liver_cols)
    res_heart = model_scores(X_heart, y, "ag2_heart_composite")
    res_liver = model_scores(X_liver, y, "ag2_liver_composite")
    metrics.append(eval_metric("ag2_heart_composite_apparent", y, res_heart["ag2_heart_composite_apparent"], "logistic model; apparent"))
    metrics.append(eval_metric("ag2_heart_composite_cv", y, res_heart["ag2_heart_composite_cv"], "logistic model; cross-validated"))
    metrics.append(eval_metric("ag2_liver_composite_apparent", y, res_liver["ag2_liver_composite_apparent"], "logistic model; apparent"))
    metrics.append(eval_metric("ag2_liver_composite_cv", y, res_liver["ag2_liver_composite_cv"], "logistic model; cross-validated"))
    df["ag2_heart_prob_apparent"] = res_heart["ag2_heart_composite_apparent"]
    df["ag2_heart_prob_cv"] = res_heart["ag2_heart_composite_cv"]
    df["ag2_liver_prob_apparent"] = res_liver["ag2_liver_composite_apparent"]
    df["ag2_liver_prob_cv"] = res_liver["ag2_liver_composite_cv"]

    # Heart-specific delta composite
    delta_cols = ["splice_junction_abs", "splice_usage_abs", "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs"]
    X_delta = np.column_stack([
        np.clip(pd.to_numeric(df[f"heart_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float) - pd.to_numeric(df[f"liver_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float), 0, None)
        for c in delta_cols
    ])
    X_delta = np.log1p(X_delta)
    # Heart/liver difference model is not forced through log1p absolute; use standardized signed difference.
    X_delta_raw = np.column_stack([
        (pd.to_numeric(df[f"heart_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float) - pd.to_numeric(df[f"liver_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float))
        for c in delta_cols
    ])
    res_delta = model_scores(X_delta_raw, y, "ag2_heart_minus_liver_composite")
    metrics.append(eval_metric("ag2_heart_minus_liver_composite_apparent", y, res_delta["ag2_heart_minus_liver_composite_apparent"], "logistic model on heart-liver deltas"))
    metrics.append(eval_metric("ag2_heart_minus_liver_composite_cv", y, res_delta["ag2_heart_minus_liver_composite_cv"], "logistic model on deltas; cross-validated"))
    df["ag2_delta_prob_apparent"] = res_delta["ag2_heart_minus_liver_composite_apparent"]
    df["ag2_delta_prob_cv"] = res_delta["ag2_heart_minus_liver_composite_cv"]

    # Paired heart - liver AUROC difference
    delta_boot = []
    rng = np.random.default_rng(123)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    sh = res_heart["ag2_heart_composite_apparent"]
    sl = res_liver["ag2_liver_composite_apparent"]
    for _ in range(1000):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        try:
            delta_boot.append(float(roc_auc_score(y[idx], sh[idx]) - roc_auc_score(y[idx], sl[idx])))
        except Exception:
            continue
    delta_ci = [float(np.percentile(delta_boot, 2.5)), float(np.percentile(delta_boot, 97.5))] if delta_boot else [None, None]

    # Thresholds on the primary AG2 heart score and AVI Phred
    p_heart = df["ag2_heart_prob_apparent"].to_numpy(dtype=float)
    p_liver = df["ag2_liver_prob_apparent"].to_numpy(dtype=float)
    avi = pd.to_numeric(df.get("avi_phred"), errors="coerce").fillna(0).to_numpy(dtype=float)
    thresholds = {
        "ag2_heart_youden": youden_threshold(y, p_heart),
        "ag2_heart_spec90": high_specificity_threshold(y, p_heart, 0.90),
        "ag2_liver_youden": youden_threshold(y, p_liver),
        "atlas_avi_phred_youden": youden_threshold(y, avi),
        "atlas_avi_phred_spec90": high_specificity_threshold(y, avi, 0.90),
    }

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(RESULTS / "calibration_metrics.csv", index=False)
    df.to_csv(RESULTS / "calibration_scored.csv", index=False)

    af_summary = {}
    for cls in ("PLP", "BLB"):
        sub = df[df.clinvar_class == cls]
        af = pd.to_numeric(sub.get("gnomad_af_max"), errors="coerce").fillna(0.0)
        af_summary[cls] = {
            "n": int(len(sub)),
            "n_absent_or_not_found": int((sub["gnomad_found"].astype(str).str.lower() == "false").sum()),
            "median_af": float(af.median()) if len(af) else None,
            "mean_af": float(af.mean()) if len(af) else None,
            "max_af": float(af.max()) if len(af) else None,
            "n_af_lt_1e-4": int((af < 1e-4).sum()),
        }

    model_info = {
        "info": info,
        "af_summary": af_summary,
        "thresholds": thresholds,
        "heart_minus_liver_auroc_delta": {
            "delta": float(roc_auc_score(y, sh) - roc_auc_score(y, sl)),
            "ci95": delta_ci,
        },
        "feature_sets": {"heart": heart_cols, "liver": liver_cols, "atlas": atlas_cols},
    }
    summary = {"model": model_info, "metrics": metrics, "metrics_table": metrics_df.to_dict(orient="records")}
    save_json(RESULTS / "calibration_summary.json", _json_safe(summary))
    return df, summary


def _atlas_cols(atlas: pd.DataFrame) -> list[str]:
    cols = ["variant_id"] + [c for c in atlas.columns if c.startswith(("avi_", "fi_", "atlas_"))]
    return list(dict.fromkeys(cols))


def make_shortlist(n_shortlist: int = 12, max_per_gene: int = 2, scan_n: int = 50) -> pd.DataFrame:
    vus = pd.read_csv(RESULTS / "vus_screen_variants.csv").loc[:, lambda d: ~d.columns.duplicated()]
    atlas = pd.read_csv(RESULTS / "vus_atlas_scores.csv").loc[:, lambda d: ~d.columns.duplicated()]
    atlas_sub = atlas[_atlas_cols(atlas)].copy()
    df = vus.merge(atlas_sub, on="variant_id", how="left")
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df["avi_phred"] = pd.to_numeric(df.get("avi_phred"), errors="coerce").fillna(0.0)
    df["atlas_error"] = df.get("atlas_error", "").fillna("")
    df = df[df["atlas_error"] == ""].copy()
    df = df.sort_values(["avi_phred", "avi_raw"], ascending=[False, False]).reset_index(drop=True)
    df["atlas_rank"] = np.arange(1, len(df) + 1)

    scan = df.head(scan_n).drop(columns=[c for c in df.columns if c.startswith("gnomad_")], errors="ignore").copy()
    print(f"[shortlist] annotating gnomAD for top {len(scan)} Atlas VUS", flush=True)
    ann_rows = []
    for i, r in enumerate(scan.itertuples(index=False), start=1):
        a = annotate_gnomad(r.chrom, int(r.pos), r.ref, r.alt)
        ann_rows.append(
            {
                "gnomad_found": a["gnomad_found"],
                "gnomad_af_max": a["af_max"],
                "gnomad_exome_af": a["exome_af"],
                "gnomad_genome_af": a["genome_af"],
                "gnomad_joint_af": a["joint_af"],
                "gnomad_rsids": ";".join(a["rsids"]),
            }
        )
        if i % 10 == 0:
            print(f"[shortlist] gnomAD {i}/{len(scan)}", flush=True)
    scan = pd.concat([scan.reset_index(drop=True), pd.DataFrame(ann_rows)], axis=1)
    scan["is_rare_or_absent"] = scan.apply(lambda r: is_rare(r["gnomad_af_max"], r["gnomad_found"]), axis=1)
    scan.to_csv(RESULTS / "vus_atlas_ranked_annotated.csv", index=False)

    rare = scan[scan["is_rare_or_absent"]].copy().sort_values("atlas_rank")
    chosen = []
    per_gene: dict[str, int] = {}
    for _, r in rare.iterrows():
        g = r["gene"]
        if per_gene.get(g, 0) < max_per_gene:
            chosen.append(r)
            per_gene[g] = per_gene.get(g, 0) + 1
        if len(chosen) >= n_shortlist:
            break
    if len(chosen) < n_shortlist:
        chosen_ids = {r["variant_id"] for r in chosen}
        for _, r in rare.iterrows():
            if r["variant_id"] in chosen_ids:
                continue
            chosen.append(r)
            chosen_ids.add(r["variant_id"])
            if len(chosen) >= n_shortlist:
                break
    short = pd.DataFrame(chosen).sort_values("atlas_rank").reset_index(drop=True)
    # rsID: gnomAD rsids first, then Ensembl.
    rsids = []
    for r in short.itertuples(index=False):
        rid = str(getattr(r, "gnomad_rsids", "") or "").split(";")[0]
        if not rid.startswith("rs"):
            rid = annotate_rsid(r.chrom, int(r.pos), r.ref, r.alt)
        rsids.append(rid)
    short["rsid"] = rsids
    short.to_csv(RESULTS / "vus_shortlist.csv", index=False)
    print("[shortlist] saved", len(short), "variants:", short[["gene", "variant_id", "avi_phred"]].to_string(index=False), flush=True)
    return short


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "calibration"
    if what == "calibration":
        d, s = run_calibration()
        print(pd.DataFrame(s["metrics"])[["metric", "auroc", "auroc_lo", "auroc_hi", "pr_auc"]].to_string(index=False))
    elif what == "shortlist":
        print(make_shortlist().to_string(index=False))
    else:
        raise SystemExit("Use 'calibration' or 'shortlist'")
