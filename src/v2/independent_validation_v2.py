"""Independent-validation style checks using ClinGen expert-panel variants.

This module tries two routes:
1. Temporal holdout: variants whose ClinVar classification changed after the v1
   snapshot (2026-12-15). The current v2 pull contains no such class changes.
2. Expert-panel reviewed variants: high-confidence ClinVar labels. Most of these
   were already present in the v2 calibration set, so they are not fully
   independent; the overlap is reported explicitly.

Outputs:
  independent_validation_v2_cohort.csv
  independent_validation_v2_external.csv
  independent_validation_v2_ag2.csv
  independent_validation_v2_metrics.csv
  independent_validation_v2_summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import V2_RESULTS, api_key_present, save_csv, save_json


def _variant_id(df: pd.DataFrame) -> pd.Series:
    return (
        df["chrom"].astype(str)
        + ":"
        + df["affected_start"].astype(int).astype(str)
        + ":"
        + df["ref"].astype(str)
        + ">"
        + df["alt"].astype(str)
    )


def _load_last_evaluated() -> dict[str, str]:
    out: dict[str, str] = {}
    d = Path(V2_RESULTS).parents[1] / "cache" / "v2" / "clinvar"
    if not d.exists():
        return out
    for p in d.glob("sum_*.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        res = data.get("result") or {}
        for uid in res.get("uids", []):
            rec = res.get(uid)
            if not isinstance(rec, dict):
                continue
            gc = rec.get("germline_classification") or {}
            out[str(rec.get("uid", uid))] = str(gc.get("last_evaluated", ""))
    return out


def build() -> tuple[pd.DataFrame, dict[str, Any]]:
    v2 = pd.read_csv(V2_RESULTS / "clinvar_v2_all_noncoding.csv", low_memory=False)
    v1_frames = [
        pd.read_csv("data/domain1_cardiomyopathy/clinvar_parsed_all.csv", low_memory=False),
        pd.read_csv("data/domain2_retinal_dystrophy/clinvar_parsed_all.csv", low_memory=False),
    ]
    v1 = pd.concat(v1_frames, ignore_index=True)
    v1["key"] = (
        v1["chrom"].astype(str) + ":" + v1["pos"].astype(int).astype(str)
        + ":" + v1["ref"].astype(str) + ">" + v1["alt"].astype(str)
    )
    v2["key"] = _variant_id(v2)
    v1_class = v1.groupby("key")["clinvar_class"].agg(lambda s: ";".join(sorted(set(s.astype(str)))))
    v2_class = v2.groupby("key")["clinvar_class"].agg(lambda s: ";".join(sorted(set(s.astype(str)))))
    shared = pd.concat([v1_class.rename("v1_class"), v2_class.rename("v2_class")], axis=1).dropna()
    changed = shared[shared["v1_class"] != shared["v2_class"]]
    reclass = changed.reset_index().rename(columns={"index": "variant_key"})
    save_csv(V2_RESULTS / "temporal_reclassification_v2.csv", reclass)

    cal = pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv", low_memory=False)
    cal_keys = set(_variant_id(cal))
    exp = v2[v2["review_status"].fillna("").str.contains("expert panel", case=False)].copy()
    exp["variant_id"] = _variant_id(exp)
    exp["in_calibration_snv_set"] = exp["variant_id"].isin(cal_keys)
    exp["in_v1_snapshot"] = exp["key"].isin(set(v1["key"]))
    dates = _load_last_evaluated()
    exp["last_evaluated"] = exp.get("clinvar_uid").astype(str).map(lambda u: dates.get(u, ""))
    exp["is_post_v1_snapshot"] = exp["last_evaluated"].astype(str) >= "2026/12/15 00:00"
    exp["validation_role"] = np.where(
        exp["variant_type"] == "SNV",
        np.where(exp["in_calibration_snv_set"], "expert_panel_snv_overlap_calibration", "expert_panel_snv_new"),
        "expert_panel_indel",
    )
    save_csv(V2_RESULTS / "independent_validation_v2_cohort.csv", exp)

    snv = exp[exp["variant_type"] == "SNV"].copy()
    meta = {
        "v1_snapshot_date": "2026-12-15",
        "v1_noncoding_rows": int(len(v1)),
        "v2_noncoding_rows": int(len(v2)),
        "v1_v2_shared_variant_keys": int(len(shared)),
        "n_temporal_reclassifications": int(len(changed)),
        "n_v2_last_evaluated_after_2026_12_15": int((exp["last_evaluated"].astype(str) >= "2026/12/15 00:00").sum()),
        "v2_max_last_evaluated_expert_panel": str(exp["last_evaluated"].max()) if len(exp) else "",
        "n_expert_panel_total": int(len(exp)),
        "n_expert_panel_snv": int(len(snv)),
        "n_expert_panel_snv_plp": int((snv["clinvar_class"] == "PLP").sum()),
        "n_expert_panel_snv_blb": int((snv["clinvar_class"] == "BLB").sum()),
        "n_expert_panel_snv_vus": int((snv["clinvar_class"] == "VUS").sum()),
        "n_expert_panel_snv_in_calibration": int(snv["in_calibration_snv_set"].sum()),
        "n_expert_panel_snv_new": int((~snv["in_calibration_snv_set"]).sum()),
        "n_expert_panel_indels": int((exp["variant_type"] == "indel").sum()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "Temporal holdout: no v1-v2 classification changes were present, and no variant had a ClinVar last_evaluated date after the v1 snapshot date.",
            "Expert-panel route: 40 expert-panel rows; 33 SNVs (20 PLP, 9 BLB, 4 VUS). 27/33 SNVs are already in the v2 calibration set, so this is not a fully independent test.",
            "Only 6 expert-panel SNVs are new to the calibration set (2 PLP, 4 VUS, 0 BLB), so a new-only PLP-vs-BLB AUROC is not estimable.",
            "Expert-panel indels are retained in the cohort output but not included in the SNV AUROC analysis.",
        ],
    }
    save_json(V2_RESULTS / "independent_validation_v2_summary.json", meta)
    print(json.dumps(meta, indent=2), flush=True)
    return exp, meta


def score_external() -> pd.DataFrame:
    from .external_v2 import annotate_all, apply_pangolin_cache

    exp = pd.read_csv(V2_RESULTS / "independent_validation_v2_cohort.csv", low_memory=False)
    snv = exp[exp["variant_type"] == "SNV"].copy()
    snv["pos"] = pd.to_numeric(snv["affected_start"], errors="coerce").astype(int)
    snv["ref"] = snv["ref"].astype(str).str.upper()
    snv["alt"] = snv["alt"].astype(str).str.upper()
    out = annotate_all(snv, include_pangolin=True, include_ucsc=True, workers=4, pangolin_workers=4)
    out = apply_pangolin_cache(out)
    save_csv(V2_RESULTS / "independent_validation_v2_external.csv", out)
    print("expert external rows", len(out), "pangolin scored", int(out["pangolin_max"].notna().sum()), flush=True)
    return out


def retry_pangolin(delay: float = 10.0, max_attempts: int = 4) -> pd.DataFrame:
    from .external_v2 import retry_pangolin_missing

    path = V2_RESULTS / "independent_validation_v2_external.csv"
    df = pd.read_csv(path)
    updated, log = retry_pangolin_missing(
        df, delay=delay, cooldown=300.0, max_attempts=max_attempts,
        progress_path=V2_RESULTS / "independent_validation_v2_pangolin_retry_log.csv",
    )
    save_csv(path, updated)
    return updated


def score_ag2(workers: int = 4) -> pd.DataFrame:
    from .ag2_v2 import score_table

    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AG2 scoring.")
    exp = pd.read_csv(V2_RESULTS / "independent_validation_v2_cohort.csv", low_memory=False)
    snv = exp[exp["variant_type"] == "SNV"].copy()
    snv["pos"] = pd.to_numeric(snv["affected_start"], errors="coerce").astype(int)
    snv["variant_id"] = snv["chrom"].astype(str) + ":" + snv["pos"].astype(str) + ":" + snv["ref"].astype(str) + ">" + snv["alt"].astype(str)
    if "domain_id" not in snv.columns:
        snv["domain_id"] = snv["gene"].map(
            lambda g: "domain1" if g in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2")
    summary = score_table(snv, extra_conditions=True, workers=workers)
    save_csv(V2_RESULTS / "independent_validation_v2_ag2.csv", summary)
    # Pivot one row per variant.
    summary["is_hepatocyte"] = summary["condition"].astype(str) == "CL:0000182"
    rows = []
    for vid, g in summary.groupby("variant_id", dropna=False):
        rec: dict[str, Any] = {"variant_id": vid}
        for c in ["variant_key", "gene", "chrom", "pos", "ref", "alt"]:
            if c in g.columns:
                rec[c] = g.iloc[0][c]
        d = g[~g["is_hepatocyte"]]
        h = g[g["is_hepatocyte"]]
        for prefix, sub in [("disease", d), ("hepatocyte", h)]:
            if len(sub):
                r = sub.iloc[0]
                for c in ["splice_max_abs", "rna_lfc_abs", "any_track_max_abs", "ag2_error"]:
                    if c in sub.columns:
                        rec[f"ag2_{prefix}_{c}"] = r.get(c)
        rows.append(rec)
    pivot = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "independent_validation_v2_ag2_pivot.csv", pivot)
    return summary


def _auroc(y: np.ndarray, x: np.ndarray) -> float | None:
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, x))
    except Exception:
        pos, neg = x[y == 1], x[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return None
        if len(np.unique(x)) < 2:
            return 0.5
        ranks = pd.Series(np.concatenate([pos, neg])).rank(method="average").to_numpy()
        return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    cohort = pd.read_csv(V2_RESULTS / "independent_validation_v2_cohort.csv", low_memory=False)
    snv = cohort[cohort["variant_type"] == "SNV"].copy()
    snv["key"] = snv["chrom"].astype(str).str.replace("chr", "", regex=False) + "_" + snv["affected_start"].astype(int).astype(str) + "_" + snv["ref"].astype(str) + "_" + snv["alt"].astype(str)
    ext_path = V2_RESULTS / "independent_validation_v2_external.csv"
    if ext_path.exists():
        ext = pd.read_csv(ext_path, low_memory=False)
        ext["key"] = ext["chrom"].astype(str).str.replace("chr", "", regex=False) + "_" + ext["pos"].astype(int).astype(str) + "_" + ext["ref"].astype(str) + "_" + ext["alt"].astype(str)
        keep = ["key"] + [c for c in ["spliceai_max", "cadd_phred", "avi_raw", "avi_phred", "atlas_splice_junctions_gene_max_abs", "atlas_splice_site_usage_gene_max_abs", "atlas_rna_seq_gene_max_abs", "phylop100way", "phastcons100way", "pangolin_max", "pangolin_gain", "pangolin_loss"] if c in ext.columns]
        ext = ext[keep].drop_duplicates("key")
        snv = snv.merge(ext, on="key", how="left")
    ag2_path = V2_RESULTS / "independent_validation_v2_ag2_pivot.csv"
    if ag2_path.exists():
        ag2 = pd.read_csv(ag2_path, low_memory=False)
        ag2["key"] = ag2["chrom"].astype(str).str.replace("chr", "", regex=False) + "_" + ag2["pos"].astype(int).astype(str) + "_" + ag2["ref"].astype(str) + "_" + ag2["alt"].astype(str)
        ag2 = ag2.drop(columns=[c for c in ag2.columns if c in snv.columns and c != "key"], errors="ignore")
        snv = snv.merge(ag2.drop_duplicates("key"), on="key", how="left")
    save_csv(V2_RESULTS / "independent_validation_v2_scored.csv", snv)

    labeled = snv[snv["clinvar_class"].isin(["PLP", "BLB"])].copy()
    y = (labeled["clinvar_class"] == "PLP").astype(int).to_numpy()
    predictors = ["spliceai_max", "pangolin_max", "cadd_phred", "avi_raw", "avi_phred",
                  "atlas_splice_junctions_gene_max_abs", "atlas_splice_site_usage_gene_max_abs",
                  "atlas_rna_seq_gene_max_abs", "phylop100way", "phastcons100way",
                  "ag2_disease_splice_max_abs", "ag2_hepatocyte_splice_max_abs",
                  "ag2_disease_rna_lfc_abs", "ag2_hepatocyte_rna_lfc_abs"]
    rows = []
    for p in predictors:
        if p not in labeled.columns:
            continue
        vals = pd.to_numeric(labeled[p], errors="coerce")
        mask = vals.notna().to_numpy()
        auc = _auroc(y[mask], vals[mask].to_numpy(dtype=float)) if mask.sum() and len(np.unique(y[mask])) == 2 else None
        rows.append({
            "predictor": p, "n_scored": int(mask.sum()), "n_plp": int((y[mask] == 1).sum()),
            "n_blb": int((y[mask] == 0).sum()), "auroc": auc,
            "median_plp": float(np.nanmedian(vals[mask & (y == 1)])) if (mask & (y == 1)).any() else None,
            "median_blb": float(np.nanmedian(vals[mask & (y == 0)])) if (mask & (y == 0)).any() else None,
        })
    metrics = pd.DataFrame(rows).sort_values("auroc", ascending=False, na_position="last")
    save_csv(V2_RESULTS / "independent_validation_v2_metrics.csv", metrics)

    base_meta = json.loads((V2_RESULTS / "independent_validation_v2_summary.json").read_text(encoding="utf-8"))
    base_meta["external_pangolin_scored_snv"] = int(pd.to_numeric(snv.get("pangolin_max"), errors="coerce").notna().sum()) if "pangolin_max" in snv else 0
    base_meta["ag2_scored_snv"] = int(pd.to_numeric(snv.get("ag2_disease_splice_max_abs"), errors="coerce").notna().sum()) if "ag2_disease_splice_max_abs" in snv else 0
    base_meta["expert_panel_metrics_note"] = "AUROC is expert-panel PLP vs BLB SNVs only; 27/33 SNVs overlap the calibration set, so this is not an independent validation."
    base_meta["top_metrics"] = metrics.head(12).to_dict("records")
    base_meta["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json(V2_RESULTS / "independent_validation_v2_summary.json", base_meta)
    print(json.dumps(base_meta, indent=2, default=str), flush=True)
    return metrics, base_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--retry-pangolin", action="store_true")
    ap.add_argument("--ag2", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--delay", type=float, default=10.0)
    args = ap.parse_args()
    if args.build:
        build()
    if args.external:
        score_external()
    if args.retry_pangolin:
        retry_pangolin(delay=args.delay)
    if args.ag2:
        score_ag2(workers=args.workers)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
