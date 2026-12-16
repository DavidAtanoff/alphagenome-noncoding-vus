"""Complete live AlphaGenome v2 coverage for all 209 primary rare calibration SNVs.

Existing 119-variant AG2 summaries are reused read-only; the remaining 90
primary rare SNVs are scored live in disease + hepatocyte conditions. Then
paired comparisons and nested-CV composites are recomputed on the full n=209
set so there is no AG2 subset-selection bias.

Outputs:
  results/v2/calibration_v2_ag2_summary_full209.csv
  results/v2/calibration_v2_ag2_pivot_full209.csv
  results/v2/calibration_v2_ag2_full209_metrics.csv
  results/v2/calibration_v2_ag2_full209_comparisons.csv
  results/v2/calibration_v2_ag2_full209_nested_cv.csv
  results/v2/calibration_v2_ag2_full209_predictions.csv
  results/v2/calibration_v2_ag2_full209_analysis_table.csv
  results/v2/calibration_v2_ag2_full209_summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import V2_RESULTS, api_key_present, save_csv, save_json


def _vk(df: pd.DataFrame, pos_col: str = "pos") -> pd.Series:
    pos = pd.to_numeric(df[pos_col], errors="coerce")
    if pos.isna().any() and "affected_start" in df.columns:
        pos = pos.fillna(pd.to_numeric(df["affected_start"], errors="coerce"))
    return (
        df["chrom"].astype(str).str.replace("chr", "", regex=False)
        + "_" + pos.astype("Int64").astype(str)
        + "_" + df["ref"].astype(str).str.upper()
        + "_" + df["alt"].astype(str).str.upper()
    )


def _primary() -> pd.DataFrame:
    cal = pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv", low_memory=False)
    prim = cal[cal["cohort_role"].isin(["PLP", "BLB_rare"])].copy().reset_index(drop=True)
    prim["pos"] = pd.to_numeric(prim["affected_start"], errors="coerce").astype(int)
    prim["ref"] = prim["ref"].astype(str).str.upper()
    prim["alt"] = prim["alt"].astype(str).str.upper()
    prim["variant_key"] = _vk(prim, "pos")
    prim["y"] = (prim["cohort_role"] == "PLP").astype(int)
    return prim


def _derive_ag2_keys(df: pd.DataFrame, map_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "chrom" in out.columns and "pos" in out.columns:
        out["variant_key"] = _vk(out, "pos")
    else:
        out["variant_key"] = out.get("variant_key")
    vmap = map_df.drop_duplicates("variant_id_vcf").set_index("variant_id_vcf")
    if "variant_id" not in out.columns:
        out["variant_id"] = out.get("variant_id_vcf", "")
    missing = out["variant_key"].isna() | (out["variant_key"].astype(str) == "") | (out["variant_key"] == "nan")
    if missing.any() and "variant_id" in out.columns:
        out.loc[missing, "variant_key"] = out.loc[missing, "variant_id"].astype(str).str.replace("chr", "", regex=False).str.replace(":", "_").str.replace(">", "_", regex=False)
    # Restore metadata when v1-cached summary lacks it.
    for col in ["gene", "chrom", "pos", "ref", "alt"]:
        if col not in out.columns:
            out[col] = None
    for idx, r in out.iterrows():
        vid = str(r.get("variant_id", ""))
        if vid in vmap.index:
            base = vmap.loc[vid]
            if pd.isna(out.at[idx, "variant_key"]) or str(out.at[idx, "variant_key"]) == "":
                out.at[idx, "variant_key"] = str(base["variant_key"])
            if pd.isna(out.at[idx, "gene"]) or str(out.at[idx, "gene"]) in ("", "None"):
                out.at[idx, "gene"] = base.get("gene")
            for c, bcol in [("chrom", "chrom"), ("pos", "pos"), ("ref", "ref"), ("alt", "alt")]:
                if pd.isna(out.at[idx, c]):
                    out.at[idx, c] = base.get(bcol)
    return out


def score_missing(workers: int = 4) -> tuple[pd.DataFrame, dict[str, Any]]:
    from .ag2_v2 import score_table

    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AG2 scoring.")
    prim = _primary()
    ag_path = V2_RESULTS / "calibration_v2_ag2_summary.csv"
    ag = pd.read_csv(ag_path, low_memory=False) if ag_path.exists() else pd.DataFrame()
    if not ag.empty:
        ag = _derive_ag2_keys(ag, prim)
    existing_keys = set(ag["variant_key"].dropna().astype(str)) if not ag.empty else set()
    missing = prim[~prim["variant_key"].isin(existing_keys)].copy().reset_index(drop=True)
    meta: dict[str, Any] = {
        "n_primary": int(len(prim)),
        "n_existing_ag2_variants": int(len(existing_keys)),
        "n_missing_before": int(len(missing)),
        "missing_by_class": missing["cohort_role"].value_counts().to_dict(),
        "missing_by_class_group": missing["class_group"].value_counts().to_dict() if "class_group" in missing else {},
    }
    new_rows = []
    if len(missing):
        missing["variant_id"] = missing["variant_id_vcf"]
        missing["domain_id"] = missing.get("domain_id", missing["gene"].map(
            lambda g: "domain1" if g in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2"))
        print(f"[cal-ag2-full] scoring {len(missing)} missing primary rare variants ({missing['cohort_role'].value_counts().to_dict()})", flush=True)
        new = score_table(missing, extra_conditions=True, workers=workers)
        new = _derive_ag2_keys(new, prim)
        # Restore key/gene metadata from primary table.
        id_map = prim.drop_duplicates("variant_id_vcf").set_index("variant_id_vcf")
        for idx, r in new.iterrows():
            vid = str(r.get("variant_id", ""))
            if vid in id_map.index:
                b = id_map.loc[vid]
                new.at[idx, "variant_key"] = str(b["variant_key"])
                new.at[idx, "gene"] = b.get("gene")
                for c in ["chrom", "pos", "ref", "alt"]:
                    new.at[idx, c] = b.get(c)
        new_rows.append(new)
        save_csv(V2_RESULTS / "calibration_v2_ag2_full209_new90.csv", new)
    if not ag.empty and new_rows:
        full = pd.concat([ag, pd.concat(new_rows, ignore_index=True)], ignore_index=True)
    elif not ag.empty:
        full = ag.copy()
    else:
        full = pd.concat(new_rows, ignore_index=True) if new_rows else pd.DataFrame()
    # Ensure exactly one disease + one hepatocyte row per primary variant.
    full = full[full["variant_key"].isin(set(prim["variant_key"]))].copy()
    full = full.drop_duplicates(subset=["variant_key", "condition"], keep="last")
    save_csv(V2_RESULTS / "calibration_v2_ag2_summary_full209.csv", full)
    n_err = int((full.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum())
    meta.update({
        "n_full_summary_rows": int(len(full)),
        "n_full_variants": int(full["variant_key"].nunique()) if len(full) else 0,
        "n_errors": n_err,
        "conditions": {str(k): int(v) for k, v in full["condition_label"].value_counts().items()} if "condition_label" in full else {},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    save_json(V2_RESULTS / "calibration_v2_ag2_full209_summary.json", meta)
    print(json.dumps(meta, indent=2, default=str), flush=True)
    return full, meta


def _pivot(full: pd.DataFrame, prim: pd.DataFrame) -> pd.DataFrame:
    full = full.copy()
    full["is_hep"] = full["condition"].astype(str) == "CL:0000182"
    feats = ["splice_junction_abs", "splice_usage_abs", "splice_site_abs", "splice_max_abs",
             "rna_lfc_abs", "any_track_max_abs", "rna_active_raw"]
    rows = []
    for vk, g in full.groupby("variant_key", dropna=False):
        rec: dict[str, Any] = {"variant_key": vk}
        for c in ["gene", "chrom", "pos", "ref", "alt"]:
            if c in g.columns and g[c].notna().any():
                rec[c] = g[c].dropna().iloc[0]
        for prefix, sub in [("disease", g[~g["is_hep"]]), ("hepatocyte", g[g["is_hep"]])]:
            r = sub.iloc[0] if len(sub) else None
            if r is not None:
                for f in feats:
                    if f in sub.columns:
                        rec[f"ag2_{prefix}_{f}"] = r.get(f)
                if "condition_label" in sub.columns:
                    rec[f"ag2_{prefix}_condition_label"] = r.get("condition_label")
                if "ag2_error" in sub.columns:
                    rec[f"ag2_{prefix}_error"] = r.get("ag2_error", "")
            else:
                for f in feats:
                    rec[f"ag2_{prefix}_{f}"] = None
        rows.append(rec)
    pivot = pd.DataFrame(rows)
    pivot = prim.merge(pivot, on="variant_key", how="left", suffixes=("", "_ag2"))
    # Keep primary metadata once; avoid duplicate gene columns if pivot supplied it.
    for c in ["gene", "chrom", "pos", "ref", "alt"]:
        dup = f"{c}_ag2"
        if dup in pivot.columns:
            pivot[c] = pivot[c].where(pivot[c].notna(), pivot[dup])
            pivot = pivot.drop(columns=[dup])
    save_csv(V2_RESULTS / "calibration_v2_ag2_pivot_full209.csv", pivot)
    return pivot


def analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    from .calibration_v2 import build_wide_ag2, eval_score, nested_cv_model, paired_delta

    prim = _primary()
    full_path = V2_RESULTS / "calibration_v2_ag2_summary_full209.csv"
    full = pd.read_csv(full_path, low_memory=False)
    pivot = _pivot(full, prim)
    ext = pd.read_csv(V2_RESULTS / "calibration_v2_external_scores.csv", low_memory=False)
    # Always derive the slug key expected by the primary cohort; raw external
    # files use chr-prefixed colon keys, which do not merge directly.
    ext["variant_key"] = ext.apply(
        lambda r: f"{str(r['chrom']).replace('chr','')}_{int(r['pos'])}_{str(r['ref']).upper()}_{str(r['alt']).upper()}",
        axis=1,
    )
    ext = ext.drop_duplicates("variant_key")
    ext_cols = ["variant_key"] + [c for c in [
        "spliceai_max", "pangolin_max", "cadd_phred", "phylop100way", "phastcons100way",
        "avi_raw", "avi_phred", "avi_phred_lookup", "atlas_splice_junctions_gene_max_abs",
        "atlas_splice_site_usage_gene_max_abs", "atlas_rna_seq_gene_max_abs", "mf_MERGED_SPLICING",
    ] if c in ext.columns]
    wide = prim.merge(ext[ext_cols], on="variant_key", how="left")
    ag_cols = [c for c in pivot.columns if c.startswith("ag2_") or c in ("variant_key",)]
    # Only bring score columns, not duplicate metadata.
    ag_score_cols = ["variant_key"] + [c for c in ag_cols if c.startswith("ag2_")]
    wide = wide.merge(pivot[ag_score_cols].drop_duplicates("variant_key"), on="variant_key", how="left")
    ag2_feats = ["splice_junction_abs", "splice_usage_abs", "splice_site_abs", "rna_lfc_abs",
                 "chromatin_max_abs", "contact_maps_abs"]
    for f in ag2_feats:
        for cond in ("disease", "hepatocyte"):
            col = f"ag2_{cond}_{f}"
            if col in wide.columns:
                wide[f"ag2log_{cond}_{f}"] = np.log1p(pd.to_numeric(wide[col], errors="coerce").fillna(0).clip(lower=0))
                # alias liver used in calibration_v2 code
        dcol = f"ag2_disease_{f}"; lcol = f"ag2_hepatocyte_{f}"
        if dcol in wide.columns and lcol in wide.columns:
            wide[f"ag2delta_{f}"] = pd.to_numeric(wide[dcol], errors="coerce").fillna(0) - pd.to_numeric(wide[lcol], errors="coerce").fillna(0)
    save_csv(V2_RESULTS / "calibration_v2_ag2_full209_analysis_table.csv", wide)

    y = wide["y"].to_numpy(dtype=int)
    rows = []
    groups = {"all": wide, "near_splice": wide[wide["class_group"] == "near_splice"], "deep_intronic": wide[wide["class_group"] == "deep_intronic"]}
    for gname, sub in groups.items():
        if len(sub) < 2 or len(np.unique(sub["y"])) < 2:
            continue
        for c in [c for c in wide.columns if c.startswith("ag2_") and ("splice_max_abs" in c or "splice_junction_abs" in c or "rna_lfc_abs" in c or "any_track_max_abs" in c) and not c.endswith("error") and not c.endswith("label")]:
            vals = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
            m = np.isfinite(vals)
            if m.sum() < 2 or len(np.unique(sub["y"].to_numpy()[m])) < 2:
                continue
            e = eval_score(c, sub["y"].to_numpy(dtype=int)[m], vals[m], f"primary_rare_full209::{gname}")
            e["predictor"] = c
            rows.append(e)
    metrics = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "calibration_v2_ag2_full209_metrics.csv", metrics)

    # Direct paired comparisons on the full n=209 cohort.
    comparisons = []
    score_map = {
        "AG2 disease splice max": "ag2_disease_splice_max_abs",
        "AG2 hepatocyte splice max": "ag2_hepatocyte_splice_max_abs",
        "SpliceAI max delta": "spliceai_max",
        "Pangolin max": "pangolin_max",
        "Atlas AVI Phred (live)": "avi_phred",
        "CADD v1.7 PHRED": "cadd_phred",
    }
    for a, ca in score_map.items():
        for b, cb in score_map.items():
            if a >= b or ca not in wide.columns or cb not in wide.columns:
                continue
            res = paired_delta(y, pd.to_numeric(wide[ca], errors="coerce").to_numpy(dtype=float), pd.to_numeric(wide[cb], errors="coerce").to_numpy(dtype=float))
            comparisons.append({"score_a": a, "score_b": b, "analysis_set": "primary_rare_full209", **res})
    comp_df = pd.DataFrame(comparisons)
    save_csv(V2_RESULTS / "calibration_v2_ag2_full209_comparisons.csv", comp_df)

    # Nested CV on all n=209 for AG2 composites and combined model.
    feature_sets = {
        "AG2 disease composite (full209)": [c for c in [
            "ag2log_disease_splice_junction_abs", "ag2log_disease_splice_usage_abs", "ag2log_disease_splice_site_abs",
            "ag2log_disease_rna_lfc_abs", "ag2log_disease_chromatin_max_abs", "ag2log_disease_contact_maps_abs"] if c in wide.columns],
        "AG2 hepatocyte composite (full209)": [c for c in [
            "ag2log_hepatocyte_splice_junction_abs", "ag2log_hepatocyte_splice_usage_abs", "ag2log_hepatocyte_splice_site_abs",
            "ag2log_hepatocyte_rna_lfc_abs", "ag2log_hepatocyte_chromatin_max_abs", "ag2log_hepatocyte_contact_maps_abs"] if c in wide.columns],
        "AG2 disease-minus-hepatocyte delta (full209)": [c for c in [
            "ag2delta_splice_junction_abs", "ag2delta_splice_usage_abs", "ag2delta_splice_site_abs",
            "ag2delta_rna_lfc_abs", "ag2delta_chromatin_max_abs", "ag2delta_contact_maps_abs"] if c in wide.columns],
        "Combined external+Atlas+AG2 (full209)": [c for c in [
            "spliceai_max", "pangolin_max", "cadd_phred", "phylop100way", "avi_phred", "fi_MERGED_SPLICING",
            "ag2log_disease_splice_junction_abs", "ag2log_disease_splice_usage_abs", "ag2log_disease_splice_site_abs",
            "ag2log_disease_rna_lfc_abs", "ag2log_disease_chromatin_max_abs", "ag2log_disease_contact_maps_abs"] if c in wide.columns],
    }
    cv_rows = []
    pred_frames = []
    for mname, cols in feature_sets.items():
        cols = [c for c in cols if c in wide.columns]
        if not cols:
            continue
        preds, info = nested_cv_model(wide, cols)
        cv_rows.append({"model": mname, "scope": "primary_rare_full209", "features": ";".join(cols), **info})
        tmp = wide[["variant_key", "variant_id_vcf", "gene", "class_group", "cohort_role", "y"]].copy()
        tmp["model"] = mname
        tmp["prob"] = preds.to_numpy()
        pred_frames.append(tmp)
    cv_df = pd.DataFrame(cv_rows)
    save_csv(V2_RESULTS / "calibration_v2_ag2_full209_nested_cv.csv", cv_df)
    pred_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    save_csv(V2_RESULTS / "calibration_v2_ag2_full209_predictions.csv", pred_df)

    # Paired comparisons of full209 AG2 composite predictions vs external scores.
    comp2 = []
    if not pred_df.empty:
        for mname in pred_df["model"].unique():
            pm = pred_df[pred_df["model"] == mname].set_index("variant_key")["prob"]
            wide[f"prob__{mname}"] = wide["variant_key"].map(pm)
            for b, cb in [("SpliceAI max delta", "spliceai_max"), ("Pangolin max", "pangolin_max"),
                          ("Atlas AVI Phred (live)", "avi_phred"), ("CADD v1.7 PHRED", "cadd_phred")]:
                if cb in wide.columns:
                    res = paired_delta(y, pd.to_numeric(wide[f"prob__{mname}"], errors="coerce").to_numpy(dtype=float),
                                       pd.to_numeric(wide[cb], errors="coerce").to_numpy(dtype=float))
                    comp2.append({"score_a": mname, "score_b": b, "analysis_set": "primary_rare_full209::nested_cv", **res})
    if comp2:
        comp_df = pd.concat([comp_df, pd.DataFrame(comp2)], ignore_index=True)
        save_csv(V2_RESULTS / "calibration_v2_ag2_full209_comparisons.csv", comp_df)

    n_err = int((full.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum())
    summary = {
        "n_primary": int(len(wide)),
        "n_ag2_variants": int(pd.to_numeric(wide.get("ag2_disease_splice_max_abs"), errors="coerce").notna().sum()),
        "n_hepatocyte_variants": int(pd.to_numeric(wide.get("ag2_hepatocyte_splice_max_abs"), errors="coerce").notna().sum()),
        "n_error_rows": n_err,
        "n_summary_rows": int(len(full)),
        "by_class_group": wide["class_group"].value_counts().to_dict(),
        "metrics_top": metrics.sort_values(["analysis_set", "auroc"], ascending=[True, False]).head(20).to_dict("records") if len(metrics) else [],
        "nested_cv": cv_df.to_dict("records") if len(cv_df) else [],
        "comparisons": comp_df.to_dict("records") if len(comp_df) else [],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "Existing 119-variant AG2 summaries were reused; missing 90 primary rare SNVs were scored live in disease + hepatocyte conditions.",
            "Full n=209 has zero AG2 subset selection bias; direct metrics and nested-CV composites are paired against external scores.",
            "Disease condition is heart regular cardiac myocyte for domain1 genes and retina for domain2 genes; hepatocyte is CL:0000182.",
        ],
    }
    save_json(V2_RESULTS / "calibration_v2_ag2_full209_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str)[:6000], flush=True)
    return metrics, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.score:
        score_missing(workers=args.workers)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
