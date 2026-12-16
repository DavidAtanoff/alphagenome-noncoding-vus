"""Audit AlphaGenome v2 raw score scales across disease vs hepatocyte conditions.

Reads only existing v2 outputs:
  results/v2/calibration_v2_ag2_summary.csv
  results/v2/calibration_v2_analysis_table.csv
  results/v2/cohort_v2_calibration_snvs.csv

Writes:
  results/v2/ag2_scale_audit_v2_distributions.csv
  results/v2/ag2_scale_audit_v2_metrics.csv
  results/v2/ag2_scale_audit_v2_pairs.csv
  results/v2/ag2_scale_audit_v2_summary.json

No live API calls are made and no existing file is modified.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import V2_RESULTS, save_csv, save_json

FEATURES = [
    "splice_junction_abs",
    "splice_usage_abs",
    "splice_site_abs",
    "splice_max_abs",
    "rna_lfc_abs",
    "any_track_max_abs",
]


def _auroc(y: np.ndarray, x: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    y, x = y[mask], x[mask]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    pos = x[y == 1]
    neg = x[y == 0]
    # average ranks for ties
    vals = np.concatenate([pos, neg])
    order = vals.argsort(kind="mergesort")
    ranks = np.empty(len(vals), dtype=float)
    sorted_vals = vals[order]
    i = 0
    while i < len(vals):
        j = i + 1
        while j < len(vals) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg = (i + j - 1) / 2.0 + 1.0
        ranks[order[i:j]] = avg
        i = j
    rpos = ranks[: len(pos)].sum()
    return float((rpos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _pr_auc(y: np.ndarray, x: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=int)
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    y, x = y[mask], x[mask]
    if y.sum() == 0:
        return None
    order = np.argsort(-x, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(prec[ys == 1].sum() / y.sum())


def _condition_group(label: str) -> str:
    s = str(label).lower()
    if "hepatocyte" in s:
        return "hepatocyte"
    if "heart" in s:
        return "heart"
    if "retina" in s:
        return "retina"
    return "other"


def _zscore(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    mu = v.mean()
    sd = v.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.where(v.notna(), 0.0, np.nan), index=s.index)
    return (v - mu) / sd


def _rank_pct(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    return v.rank(method="average", pct=True)


def _dist_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (cond_label, cond_group), sub in df.groupby(["condition_label", "condition_group"], dropna=False):
        for feat in FEATURES:
            if feat not in sub.columns:
                continue
            v = pd.to_numeric(sub[feat], errors="coerce").dropna().to_numpy(dtype=float)
            if len(v) == 0:
                continue
            rows.append({
                "condition_label": cond_label,
                "condition_group": cond_group,
                "feature": feat,
                "n": int(len(v)),
                "mean": float(np.mean(v)),
                "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                "median": float(np.median(v)),
                "q10": float(np.percentile(v, 10)),
                "q25": float(np.percentile(v, 25)),
                "q75": float(np.percentile(v, 75)),
                "q90": float(np.percentile(v, 90)),
                "min": float(np.min(v)),
                "max": float(np.max(v)),
                "zero_fraction": float(np.mean(v == 0)),
                "near_zero_fraction_le_0_01": float(np.mean(v <= 0.01)),
            })
    return rows


def main() -> None:
    summary = pd.read_csv(V2_RESULTS / "calibration_v2_ag2_summary.csv")
    analysis = pd.read_csv(V2_RESULTS / "calibration_v2_analysis_table.csv", low_memory=False)

    # Always derive a canonical key from coordinates; existing variant_key can be empty/NaN.
    def _key(df: pd.DataFrame) -> pd.Series:
        chrom = df["chrom"].astype(str).str.replace("chr", "", regex=False).str.strip()
        pos = pd.to_numeric(df["pos"], errors="coerce").astype("Int64").astype(str)
        ref = df["ref"].astype(str).str.strip().str.upper()
        alt = df["alt"].astype(str).str.strip().str.upper()
        return chrom + "_" + pos + "_" + ref + "_" + alt

    derived = _key(summary)
    existing = summary.get("variant_key", pd.Series("", index=summary.index)).astype(str)
    bad = existing.isin(["", "nan", "None", "NaN"]) | existing.str.lower().eq("nan")
    summary["variant_key"] = derived.where(bad | ~existing.notna(), existing)
    summary["variant_key"] = summary["variant_key"].astype(str)

    summary["condition_group"] = summary["condition_label"].map(_condition_group)
    summary["disease_pooled"] = summary["condition_group"].isin(["heart", "retina"])

    # Merge labels from analysis table by variant_key; fall back to cohort table if needed.
    if "variant_key" in analysis.columns:
        analysis["variant_key"] = analysis["variant_key"].astype(str)
    else:
        analysis["variant_key"] = (
            analysis["chrom"].astype(str).str.replace("chr", "", regex=False).str.strip()
            + "_" + pd.to_numeric(analysis["pos"], errors="coerce").astype("Int64").astype(str)
            + "_" + analysis["ref"].astype(str).str.strip().str.upper()
            + "_" + analysis["alt"].astype(str).str.strip().str.upper()
        )
    label_cols = [c for c in ["variant_key", "variant_id_vcf", "gene", "y", "cohort_role", "class_group"] if c in analysis.columns]
    labels = analysis[label_cols].drop_duplicates("variant_key")
    s = summary.merge(labels, on="variant_key", how="left", suffixes=("", "_label"))
    if "y" not in s.columns or s["y"].isna().any():
        cohort = pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv", low_memory=False)
        cohort["variant_key"] = (
            cohort["chrom"].astype(str).str.replace("chr", "", regex=False).str.strip()
            + "_" + pd.to_numeric(cohort["pos"], errors="coerce").astype("Int64").astype(str)
            + "_" + cohort["ref"].astype(str).str.strip().str.upper()
            + "_" + cohort["alt"].astype(str).str.strip().str.upper()
        )
        csub = cohort[["variant_key", "clinvar_class", "cohort_role"]].drop_duplicates("variant_key")
        csub["y_fallback"] = (csub["clinvar_class"] == "PLP").astype(int)
        s = s.merge(csub[["variant_key", "y_fallback"]], on="variant_key", how="left")
        s["y"] = pd.to_numeric(s.get("y"), errors="coerce").fillna(s["y_fallback"])
    s["y"] = pd.to_numeric(s["y"], errors="coerce")

    # Distribution audit by condition.
    dist = pd.DataFrame(_dist_rows(s))
    save_csv(V2_RESULTS / "ag2_scale_audit_v2_distributions.csv", dist)

    # Per-condition z-score and rank percentile.
    for feat in FEATURES:
        if feat not in s.columns:
            continue
        s[f"{feat}__z"] = np.nan
        s[f"{feat}__rankpct"] = np.nan
        for cond in ["heart", "retina", "hepatocyte"]:
            idx = s["condition_group"] == cond
            s.loc[idx, f"{feat}__z"] = _zscore(s.loc[idx, feat]).to_numpy()
            s.loc[idx, f"{feat}__rankpct"] = _rank_pct(s.loc[idx, feat]).to_numpy()

    # Disease pooled distribution per feature (heart+retina) and hepatocyte.
    dist_pooled_rows = []
    for feat in FEATURES:
        if feat not in s.columns:
            continue
        for grp, mask in [("disease_pooled", s["disease_pooled"]), ("hepatocyte", s["condition_group"] == "hepatocyte")]:
            v = pd.to_numeric(s.loc[mask, feat], errors="coerce").dropna().to_numpy(dtype=float)
            if len(v):
                dist_pooled_rows.append({
                    "condition_label": grp, "condition_group": grp, "feature": feat, "n": int(len(v)),
                    "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                    "median": float(np.median(v)), "q10": float(np.percentile(v, 10)),
                    "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
                    "q90": float(np.percentile(v, 90)), "min": float(np.min(v)), "max": float(np.max(v)),
                    "zero_fraction": float(np.mean(v == 0)), "near_zero_fraction_le_0_01": float(np.mean(v <= 0.01)),
                })
    dist_all = pd.concat([dist, pd.DataFrame(dist_pooled_rows)], ignore_index=True)
    save_csv(V2_RESULTS / "ag2_scale_audit_v2_distributions.csv", dist_all)

    # Pivot paired disease vs hepatocyte per variant.
    disease = s[s["disease_pooled"]].copy()
    liver = s[s["condition_group"] == "hepatocyte"].copy()
    base_cols = ["variant_key", "variant_id", "target_gene", "condition_label", "condition", "condition_group", "y"] + [c for c in FEATURES if c in s.columns]
    norm_cols = [c for c in s.columns if c.endswith("__z") or c.endswith("__rankpct")]
    disease = disease[[c for c in base_cols + norm_cols if c in disease.columns]].drop_duplicates("variant_key")
    liver = liver[[c for c in base_cols + norm_cols if c in liver.columns]].drop_duplicates("variant_key")
    ren_d = {c: f"{c}_disease_norm" for c in norm_cols if c in disease.columns}
    ren_h = {c: f"{c}_hepatocyte_norm" for c in norm_cols if c in liver.columns}
    disease = disease.rename(columns=ren_d)
    liver = liver.rename(columns=ren_h)
    pairs = disease.merge(liver, on="variant_key", how="inner", suffixes=("_disease", "_hepatocyte"))
    save_csv(V2_RESULTS / "ag2_scale_audit_v2_pairs.csv", pairs)

    # Metrics: raw vs normalized disease and hepatocyte.
    metric_rows: list[dict[str, Any]] = []
    for feat in FEATURES:
        if f"{feat}_disease" not in pairs.columns or f"{feat}_hepatocyte" not in pairs.columns:
            continue
        for mode, col_d, col_h in [
            ("raw", f"{feat}_disease", f"{feat}_hepatocyte"),
            ("within_condition_z", f"{feat}__z_disease_norm", f"{feat}__z_hepatocyte_norm"),
            ("within_condition_rank", f"{feat}__rankpct_disease_norm", f"{feat}__rankpct_hepatocyte_norm"),
        ]:
            if col_d not in pairs.columns or col_h not in pairs.columns:
                continue
            y_col = "y_disease" if "y_disease" in pairs.columns else ("y" if "y" in pairs.columns else "y_hepatocyte")
            for cond_name, col in [("disease", col_d), ("hepatocyte", col_h)]:
                x = pd.to_numeric(pairs[col], errors="coerce").to_numpy(dtype=float)
                y = pd.to_numeric(pairs[y_col], errors="coerce").to_numpy()
                mask = np.isfinite(x) & np.isfinite(y)
                metric_rows.append({
                    "feature": feat, "normalization": mode, "condition": cond_name,
                    "n": int(mask.sum()), "n_pos": int(np.nansum(y[mask] == 1)),
                    "n_neg": int(np.nansum(y[mask] == 0)),
                    "auroc": _auroc(y[mask], x[mask]),
                    "pr_auc": _pr_auc(y[mask], x[mask]),
                    "median_pos": float(np.nanmedian(x[mask & (y == 1)])) if np.any(mask & (y == 1)) else None,
                    "median_neg": float(np.nanmedian(x[mask & (y == 0)])) if np.any(mask & (y == 0)) else None,
                })
    metrics = pd.DataFrame(metric_rows)
    save_csv(V2_RESULTS / "ag2_scale_audit_v2_metrics.csv", metrics)

    # Paired summary: hepatocyte > disease counts and scale ratios.
    pair_rows: list[dict[str, Any]] = []
    for feat in FEATURES:
        if f"{feat}_disease" not in pairs.columns or f"{feat}_hepatocyte" not in pairs.columns:
            continue
        d_col, h_col = f"{feat}_disease", f"{feat}_hepatocyte"
        d = pd.to_numeric(pairs[d_col], errors="coerce")
        h = pd.to_numeric(pairs[h_col], errors="coerce")
        m = d.notna() & h.notna()
        dd, hh = d[m], h[m]
        dz_col = f"{feat}__z_disease_norm"
        hz_col = f"{feat}__z_hepatocyte_norm"
        dz = pd.to_numeric(pairs.get(dz_col), errors="coerce") if dz_col in pairs.columns else pd.Series(dtype=float)
        hz = pd.to_numeric(pairs.get(hz_col), errors="coerce") if hz_col in pairs.columns else pd.Series(dtype=float)
        mz = dz.notna() & hz.notna()
        pair_rows.append({
            "feature": feat, "n_paired": int(m.sum()),
            "median_disease_raw": float(dd.median()) if len(dd) else None,
            "median_hepatocyte_raw": float(hh.median()) if len(hh) else None,
            "mean_disease_raw": float(dd.mean()) if len(dd) else None,
            "mean_hepatocyte_raw": float(hh.mean()) if len(hh) else None,
            "ratio_hepatocyte_over_disease_median": float(hh.median() / dd.median()) if len(dd) and dd.median() != 0 else None,
            "n_hepatocyte_gt_disease_raw": int((hh > dd).sum()),
            "frac_hepatocyte_gt_disease_raw": float((hh > dd).mean()) if len(dd) else None,
            "n_disease_gt_hepatocyte_raw": int((dd > hh).sum()),
            "n_ties_raw": int((dd == hh).sum()),
            "median_difference_raw_disease_minus_hepatocyte": float((dd - hh).median()) if len(dd) else None,
            "n_paired_z": int(mz.sum()),
            "median_disease_z": float(dz[mz].median()) if mz.any() else None,
            "median_hepatocyte_z": float(hz[mz].median()) if mz.any() else None,
            "n_hepatocyte_gt_disease_z": int((hz[mz] > dz[mz]).sum()),
            "n_disease_gt_hepatocyte_z": int((dz[mz] > hz[mz]).sum()),
            "median_difference_z_disease_minus_hepatocyte": float((dz[mz] - hz[mz]).median()) if mz.any() else None,
        })
    paired_df = pd.DataFrame(pair_rows)
    save_csv(V2_RESULTS / "ag2_scale_audit_v2_pairs_summary.csv", paired_df)

    # Compact summary JSON.
    def _metric_lookup(feat: str, norm: str, cond: str) -> dict[str, Any] | None:
        if metrics.empty or "feature" not in metrics.columns:
            return None
        r = metrics[(metrics["feature"] == feat) & (metrics["normalization"] == norm) & (metrics["condition"] == cond)]
        return r.iloc[0].to_dict() if len(r) else None

    summary_out = {
        "n_summary_rows": int(len(s)),
        "n_variants_ag2": int(s["variant_key"].nunique()),
        "n_paired_variants": int(len(pairs)),
        "conditions": {str(k): int(v) for k, v in s["condition_group"].value_counts().items()},
        "n_errors": int((s.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()),
        "features": [f for f in FEATURES if f in s.columns],
        "distributions_file": "ag2_scale_audit_v2_distributions.csv",
        "metrics_file": "ag2_scale_audit_v2_metrics.csv",
        "pairs_file": "ag2_scale_audit_v2_pairs.csv",
        "pairs_summary_file": "ag2_scale_audit_v2_pairs_summary.csv",
        "selected_metrics": {
            "splice_max_abs_raw_disease": _metric_lookup("splice_max_abs", "raw", "disease"),
            "splice_max_abs_raw_hepatocyte": _metric_lookup("splice_max_abs", "raw", "hepatocyte"),
            "splice_max_abs_z_disease": _metric_lookup("splice_max_abs", "within_condition_z", "disease"),
            "splice_max_abs_z_hepatocyte": _metric_lookup("splice_max_abs", "within_condition_z", "hepatocyte"),
            "splice_max_abs_rank_disease": _metric_lookup("splice_max_abs", "within_condition_rank", "disease"),
            "splice_max_abs_rank_hepatocyte": _metric_lookup("splice_max_abs", "within_condition_rank", "hepatocyte"),
            "splice_junction_abs_raw_disease": _metric_lookup("splice_junction_abs", "raw", "disease"),
            "splice_junction_abs_raw_hepatocyte": _metric_lookup("splice_junction_abs", "raw", "hepatocyte"),
            "splice_junction_abs_z_disease": _metric_lookup("splice_junction_abs", "within_condition_z", "disease"),
            "splice_junction_abs_z_hepatocyte": _metric_lookup("splice_junction_abs", "within_condition_z", "hepatocyte"),
        },
        "paired_scale_summary": paired_df.to_dict("records"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "non_splice_scale_note": (
            "The 3.5-8.6x raw hepatocyte-over-disease median ratio applies only to splice features: splice junction/max 3.53x, splice usage 6.67x, splice site 8.59x. "
            "Non-splice features behave differently: RNA |LFC| median ratio 1.30x (hepatocyte larger in 74/119 raw, 84/119 after z), and any_track_max_abs median ratio 0.84x "
            "(disease larger in 69/119 raw and 73/119 after z; hepatocyte larger in 50/119 raw and 46/119 after z). "
            "For that reason verify_v2.py checks paired ratio >1 only for splice_* rows and also requires splice_max_abs."
        ),
        "notes": [
            "Read-only audit of existing 119-variant AG2 subset (disease heart/retina + hepatocyte); no new API calls.",
            "Raw scores are absolute track effects on the native AG2 scale; within-condition z/rank normalization is computed across variants within each condition.",
            "Because each variant has one disease condition (heart for domain1, retina for domain2), z-normalization is within its own disease condition; hepatocyte is normalized within hepatocyte.",
            "The 3.5-8.6x raw hepatocyte ratio applies to splice features only; non-splice features (RNA |LFC| 1.30x, any-track 0.84x) behave differently (see non_splice_scale_note).",
        ],
    }
    save_json(V2_RESULTS / "ag2_scale_audit_v2_summary.json", summary_out)
    print(json.dumps({k: summary_out[k] for k in ["n_summary_rows", "n_paired_variants", "conditions", "n_errors"]}, indent=2), flush=True)
    print(paired_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
