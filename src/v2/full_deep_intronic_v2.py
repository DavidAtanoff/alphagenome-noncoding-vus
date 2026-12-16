"""Unselected full-cohort deep-intronic evaluation (all 1,728 deep SNVs).

Reports metrics for all 39 P/LP deep-intronic SNVs versus:
  - all 1,543 B/LB deep-intronic SNVs (unselected)
  - all 199 rare B/LB deep-intronic SNVs (AF < 1e-4 or absent)

External scoring: Ensembl VEP SpliceAI/CADD (all 1,728), Broad AVI lookup
(Atlas AVI; all 1,728), public Pangolin endpoint on a fixed-seed stratified
subset if full coverage is infeasible (honestly reported), and live AG2 on
the existing 78 matched variants plus a fixed-seed random B/LB expansion.

Subcommands:
  python -m src.v2.full_deep_intronic_v2 --external
  python -m src.v2.full_deep_intronic_v2 --pangolin-subset
  python -m src.v2.full_deep_intronic_v2 --ag2-extra
  python -m src.v2.full_deep_intronic_v2 --analyze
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


def _norm_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    chrom = out["chrom"].astype(str).str.replace("chr", "", regex=False)
    pos = pd.to_numeric(out.get("pos", out.get("affected_start")), errors="coerce")
    out["variant_key"] = chrom + "_" + pos.astype("Int64").astype(str) + "_" + out["ref"].astype(str).str.upper() + "_" + out["alt"].astype(str).str.upper()
    out["pos_key"] = out["variant_key"]
    out["pos"] = pos.astype(int)
    out["ref"] = out["ref"].astype(str).str.upper()
    out["alt"] = out["alt"].astype(str).str.upper()
    return out


def load_deep() -> pd.DataFrame:
    deep = pd.read_csv(V2_RESULTS / "deep_intronic_v2_all_snv.csv", low_memory=False)
    deep = _norm_keys(deep)
    if "gene" not in deep.columns:
        deep["gene"] = ""
    if "domain_id" not in deep.columns:
        deep["domain_id"] = deep["gene"].map(lambda g: "domain1" if g in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2")
    return deep


def run_external(workers: int = 4) -> pd.DataFrame:
    from .external_v2 import vep_annotate, avi_lookup_annotate

    deep = load_deep()
    print(f"[deep-full] VEP SpliceAI/CADD for {len(deep)} deep SNVs", flush=True)
    vep = vep_annotate(deep, gene_col="gene")
    print(f"[deep-full] VEP rows {len(vep)} spliceai notna {int(pd.to_numeric(vep.get('spliceai_max'), errors='coerce').notna().sum())}", flush=True)
    avi = avi_lookup_annotate(vep, workers=workers)
    print(f"[deep-full] AVI lookup notna {int(pd.to_numeric(avi.get('avi_raw_lookup'), errors='coerce').notna().sum())}", flush=True)
    save_csv(V2_RESULTS / "deep_intronic_v2_full_external.csv", avi)
    return avi


def run_pangolin_subset(n_total: int = 300, seed: int = 20261216, workers: int = 2) -> pd.DataFrame:
    from .external_v2 import pangolin_annotate

    deep = load_deep()
    # Include all 39 P/LP + fixed-seed random BLB controls (n_total - 39).
    plp = deep[deep["clinvar_class"] == "PLP"]
    blb = deep[deep["clinvar_class"] == "BLB"]
    need = max(0, int(n_total) - len(plp))
    rng = np.random.default_rng(seed)
    take = min(need, len(blb))
    idx = rng.choice(blb.index.to_numpy(), size=take, replace=False)
    sub = pd.concat([plp, blb.loc[sorted(idx)]], ignore_index=True).drop_duplicates("variant_key")
    sub["selection"] = np.where(sub["clinvar_class"] == "PLP", "all_PLP", "random_BLB")
    print(f"[deep-full] Pangolin subset: {len(sub)} variants ({sub['clinvar_class'].value_counts().to_dict()})", flush=True)
    # Use existing cached Pangolin values first; then endpoint for missing.
    from .external_v2 import apply_pangolin_cache, _pangolin_one
    out = apply_pangolin_cache(sub)
    # Only query missing; requests are slow/rate-limited. Keep workers low.
    missing = out[out["pangolin_max"].isna()].copy()
    print(f"[deep-full] Pangolin cached {int(out['pangolin_max'].notna().sum())}/{len(out)}; querying {len(missing)}", flush=True)
    if len(missing):
        import concurrent.futures as cf
        recs = missing.to_dict("records")
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_pangolin_one, recs))
        ann = pd.DataFrame(res)
        if len(ann):
            ann = ann.drop_duplicates("variant_key")
            out = out.merge(ann[["variant_key", "pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"]],
                            on="variant_key", how="left", suffixes=("", "_new"))
            for c in ["pangolin_max", "pangolin_gain", "pangolin_loss"]:
                cn = f"{c}_new"
                if cn in out.columns:
                    out[c] = pd.to_numeric(out[c], errors="coerce").combine_first(pd.to_numeric(out[cn], errors="coerce"))
                    out = out.drop(columns=[cn])
            if "pangolin_error_new" in out.columns:
                out["pangolin_error"] = out.get("pangolin_error").fillna(out["pangolin_error_new"])
                out = out.drop(columns=["pangolin_error_new"])
    out = apply_pangolin_cache(out)
    save_csv(V2_RESULTS / "deep_intronic_v2_full_pangolin_subset.csv", out)
    print(f"[deep-full] Pangolin subset scored {int(out['pangolin_max'].notna().sum())}/{len(out)}", flush=True)
    return out


def run_pangolin_full(workers: int = 2) -> pd.DataFrame:
    """Attempt full 1,728 Pangolin coverage on the public interactive endpoint.

    Kept separate because the endpoint is rate-limited; the result file records
    exact coverage and outcomes honestly.
    """
    from .external_v2 import apply_pangolin_cache, _pangolin_one

    deep = load_deep()
    out = apply_pangolin_cache(deep)
    missing = out[out["pangolin_max"].isna()].copy()
    print(f"[deep-full] Pangolin full: cached {int(out['pangolin_max'].notna().sum())}/{len(out)}; querying {len(missing)}", flush=True)
    import concurrent.futures as cf
    recs = missing.to_dict("records")
    res = []
    if recs:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_pangolin_one, r) for r in recs]
            for i, f in enumerate(cf.as_completed(futs), start=1):
                try:
                    res.append(f.result())
                except Exception as exc:
                    res.append({"variant_key": "", "pangolin_error": f"{type(exc).__name__}: {exc}"[:120]})
                if i % 50 == 0 or i == len(futs):
                    print(f"[deep-full] pangolin full {i}/{len(futs)}", flush=True)
    if res:
        ann = pd.DataFrame(res).drop_duplicates("variant_key")
        ann = ann[ann["variant_key"].astype(str) != ""]
        out = out.merge(ann[["variant_key", "pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"]],
                        on="variant_key", how="left", suffixes=("", "_new"))
        for c in ["pangolin_max", "pangolin_gain", "pangolin_loss"]:
            cn = f"{c}_new"
            if cn in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce").combine_first(pd.to_numeric(out[cn], errors="coerce"))
                out = out.drop(columns=[cn])
        if "pangolin_error_new" in out.columns:
            out["pangolin_error"] = out.get("pangolin_error").fillna(out["pangolin_error_new"])
            out = out.drop(columns=["pangolin_error_new"])
    out = apply_pangolin_cache(out)
    save_csv(V2_RESULTS / "deep_intronic_v2_full_pangolin.csv", out)
    print(f"[deep-full] Pangolin full scored {int(out['pangolin_max'].notna().sum())}/{len(out)}", flush=True)
    return out


def _ag2_pivot(summary: pd.DataFrame) -> pd.DataFrame:
    s = summary.copy()
    s["is_hep"] = s["condition"].astype(str) == "CL:0000182"
    cols = ["splice_max_abs", "rna_lfc_abs", "rna_active_abs", "any_track_max_abs",
            "splice_junction_abs", "splice_usage_abs", "splice_site_abs"]
    rows = []
    for vk, g in s.groupby("variant_key", dropna=False):
        rec: dict[str, Any] = {"variant_key": vk}
        for c in ["gene", "chrom", "pos", "ref", "alt"]:
            if c in g.columns and g[c].notna().any():
                rec[c] = g[c].dropna().iloc[0]
        for prefix, sub in [("disease", g[~g["is_hep"]]), ("hepatocyte", g[g["is_hep"]])]:
            if len(sub):
                r = sub.iloc[0]
                for c in cols + ["ag2_error"]:
                    if c in sub.columns:
                        rec[f"ag2_{prefix}_{c}"] = r.get(c)
            else:
                for c in cols:
                    rec[f"ag2_{prefix}_{c}"] = None
        rows.append(rec)
    return pd.DataFrame(rows)


def run_ag2_extra(n_random: int = 120, seed: int = 20261216, workers: int = 4) -> pd.DataFrame:
    from .ag2_v2 import score_table

    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AG2 scoring.")
    deep = load_deep()
    existing_pivot_path = V2_RESULTS / "deep_intronic_v2_ag2_pivot.csv"
    existing = pd.read_csv(existing_pivot_path) if existing_pivot_path.exists() else pd.DataFrame()
    if len(existing):
        existing = _norm_keys(existing)
        # existing has chrom,pos,ref,alt and variant_key already (slug style)
        existing["pos"] = pd.to_numeric(existing["pos"], errors="coerce").astype(int)
    existing_keys = set(existing["variant_key"].astype(str)) if len(existing) else set()
    plp = deep[deep["clinvar_class"] == "PLP"]
    blb_pool = deep[(deep["clinvar_class"] == "BLB") & (~deep["variant_key"].isin(existing_keys))].copy()
    rng = np.random.default_rng(seed)
    take = min(int(n_random), len(blb_pool))
    idx = rng.choice(blb_pool.index.to_numpy(), size=take, replace=False)
    extra = deep.loc[sorted(idx)].copy()
    extra["variant_id"] = extra["variant_id"]
    print(f"[deep-full] AG2 expansion: {len(extra)} random B/LB variants (n_random={n_random})", flush=True)
    if len(extra):
        extra["domain_id"] = extra.get("domain_id", extra["gene"].map(
            lambda g: "domain1" if g in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2"))
        extra["variant_id"] = extra.get("variant_id_vcf", extra["variant_id"])
        summary = score_table(extra, extra_conditions=True, workers=workers)
        # Ensure keys and metadata.
        summary = _norm_keys(summary) if all(c in summary.columns for c in ["chrom", "pos", "ref", "alt"]) else summary
        id_map = extra.drop_duplicates("variant_id").set_index("variant_id")
        if "variant_key" not in summary.columns:
            summary["variant_key"] = None
        for i, r in summary.iterrows():
            vid = str(r.get("variant_id", ""))
            if vid in id_map.index:
                b = id_map.loc[vid]
                summary.at[i, "variant_key"] = str(b["variant_key"])
                summary.at[i, "gene"] = b.get("gene")
                for c in ["chrom", "pos", "ref", "alt"]:
                    summary.at[i, c] = b.get(c)
        summary = summary.dropna(subset=["variant_key"])
        save_csv(V2_RESULTS / "deep_intronic_v2_ag2_extra_summary.csv", summary)
        extra_pivot = _ag2_pivot(summary)
        extra_pivot["ag2_selection"] = "random_BLB_expansion"
    else:
        extra_pivot = pd.DataFrame()
    if len(existing):
        existing["ag2_selection"] = existing.get("ag2_selection", "matched_78_cohort")
        if len(extra_pivot):
            extra_pivot["ag2_selection"] = "random_BLB_expansion"
            combined = pd.concat([existing, extra_pivot], ignore_index=True).drop_duplicates("variant_key", keep="last")
        else:
            combined = existing.copy()
    else:
        combined = extra_pivot.copy()
    # Add labels/roles from deep.
    meta_cols = ["variant_key", "clinvar_class", "cohort_role", "is_rare", "gene", "domain_id"]
    meta = deep[[c for c in meta_cols if c in deep.columns]].drop_duplicates("variant_key")
    combined = combined.drop(columns=[c for c in ["clinvar_class", "is_rare", "domain_id"] if c in combined.columns], errors="ignore")
    combined = combined.merge(meta, on="variant_key", how="left", suffixes=("", "_deep"))
    if "cohort_role" in combined.columns:
        combined["cohort_role"] = combined["cohort_role"].fillna("deep_not_matched")
    save_csv(V2_RESULTS / "deep_intronic_v2_ag2_expanded_pivot.csv", combined)
    info = {
        "n_existing": int(len(existing)), "n_new_random_blb": int(len(extra_pivot)),
        "n_combined": int(len(combined)), "n_errors": int((summary.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()) if len(extra) else 0,
        "class_counts": combined["clinvar_class"].value_counts().to_dict() if "clinvar_class" in combined.columns else {},
        "selection_counts": combined["ag2_selection"].value_counts().to_dict() if "ag2_selection" in combined.columns else {},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json(V2_RESULTS / "deep_intronic_v2_ag2_expanded_summary.json", info)
    print(json.dumps(info, indent=2, default=str), flush=True)
    return combined


def _metrics_fpr(y: np.ndarray, s: np.ndarray, target_sens: list[float] = [0.80, 0.90, 0.95]) -> dict[str, Any]:
    pos = s[y == 1]; neg = s[y == 0]
    out: dict[str, Any] = {}
    for t in target_sens:
        if len(pos) == 0 or len(neg) == 0:
            out[f"fpr_at_{int(round(t*100))}pct_sensitivity"] = None
            continue
        k = max(1, min(len(pos), int(np.ceil(t * len(pos)))))
        thresh = np.sort(pos)[::-1][k - 1]
        out[f"fpr_at_{int(round(t*100))}pct_sensitivity"] = float(np.mean(neg >= thresh))
    return out


def _eval_one(name: str, sub: pd.DataFrame, col: str, set_name: str) -> dict[str, Any]:
    from .calibration_v2 import bootstrap_ci, eval_score, fast_ap, fast_auc

    rec: dict[str, Any] = {"analysis_set": set_name, "predictor": name, "column": col,
                           "n_total": int(len(sub)), "n_scored": 0, "n_pos": 0, "n_neg": 0,
                           "auroc": None, "auroc_lo": None, "auroc_hi": None,
                           "pr_auc": None, "pr_lo": None, "pr_hi": None,
                           "recall_top_npos": None, "recall_top_100": None, "recall_top_10pct": None,
                           "precision_top_npos": None, "fpr_top_npos": None,
                           "fpr_at_80pct_sensitivity": None, "fpr_at_90pct_sensitivity": None,
                           "fpr_at_95pct_sensitivity": None,
                           "median_pos": None, "median_neg": None}
    if col not in sub.columns:
        return rec
    s = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
    y = (sub["clinvar_class"] == "PLP").astype(int).to_numpy()
    mask = np.isfinite(s)
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
        rec["n_scored"] = int(mask.sum())
        return rec
    yy, ss = y[mask], s[mask]
    npos = int(yy.sum()); nneg = int(len(yy) - npos)
    rec.update({"n_scored": int(mask.sum()), "n_pos": npos, "n_neg": nneg})
    rec["auroc"] = float(fast_auc(yy, ss))
    rec["pr_auc"] = float(fast_ap(yy, ss))
    lo, hi = bootstrap_ci(yy, ss, "auroc", n_boot=300)
    plo, phi = bootstrap_ci(yy, ss, "ap", n_boot=300)
    rec.update({"auroc_lo": lo, "auroc_hi": hi, "pr_lo": plo, "pr_hi": phi})
    order = np.argsort(-ss, kind="mergesort")
    ysort = yy[order]
    for k, key in [(npos, "recall_top_npos"), (100, "recall_top_100"), (max(1, int(round(0.10 * len(yy)))), "recall_top_10pct")]:
        k = min(k, len(ysort))
        top = ysort[:k]
        rec[key] = float(top.sum() / npos) if npos else None
        if key == "recall_top_npos":
            rec["precision_top_npos"] = float(top.sum() / k) if k else None
            neg_top = int((1 - top).sum())
            rec["fpr_top_npos"] = float(neg_top / nneg) if nneg else None
    rec.update(_metrics_fpr(yy, ss))
    rec["median_pos"] = float(np.median(ss[yy == 1]))
    rec["median_neg"] = float(np.median(ss[yy == 0]))
    return rec


def analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    deep = load_deep()
    ext_path = V2_RESULTS / "deep_intronic_v2_full_external.csv"
    if ext_path.exists():
        ext = pd.read_csv(ext_path, low_memory=False)
        ext = _norm_keys(ext)
        # Keep score columns only, avoid duplicate metadata.
        add_cols = [c for c in ext.columns if c in [
            "variant_key", "spliceai_max", "spliceai_ag", "spliceai_al", "spliceai_dg", "spliceai_dl",
            "cadd_phred", "cadd_raw", "vep_error", "avi_raw_lookup", "avi_phred_lookup", "avi_lookup_error",
        ]]
        ext = ext[add_cols].drop_duplicates("variant_key")
        deep = deep.merge(ext, on="variant_key", how="left")
    # Merge existing matched-cohort external live Atlas fields (only 78) for secondary reporting.
    old_ext_path = V2_RESULTS / "deep_intronic_v2_external.csv"
    if old_ext_path.exists():
        old = pd.read_csv(old_ext_path, low_memory=False)
        old = _norm_keys(old)
        old_cols = [c for c in ["variant_key", "pangolin_max", "pangolin_gain", "pangolin_loss",
                                "avi_raw", "avi_phred", "atlas_splice_junctions_gene_max_abs",
                                "atlas_splice_site_usage_gene_max_abs", "atlas_rna_seq_gene_max_abs", "pangolin_error"] if c in old.columns]
        old = old[old_cols].drop_duplicates("variant_key")
        # avoid duplicate columns already present (except variant_key)
        dup = [c for c in old.columns if c != "variant_key" and c in deep.columns]
        # For pangolin columns, fill from old cached results.
        if "pangolin_max" in old.columns:
            deep = deep.merge(old[[c for c in old.columns if c not in dup or c == "variant_key"]], on="variant_key", how="left", suffixes=("", "_old"))
        else:
            deep = deep.merge(old, on="variant_key", how="left", suffixes=("", "_old"))
    # Pangolin subset/full override/merge.
    for fname in ["deep_intronic_v2_full_pangolin.csv", "deep_intronic_v2_full_pangolin_subset.csv"]:
        p = V2_RESULTS / fname
        if p.exists():
            pang = pd.read_csv(p, low_memory=False)
            pang = _norm_keys(pang)
            pc = [c for c in ["variant_key", "pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"] if c in pang.columns]
            pang = pang[pc].drop_duplicates("variant_key")
            if "pangolin_max" in deep.columns:
                deep = deep.drop(columns=[c for c in ["pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"] if c in deep.columns], errors="ignore")
            deep = deep.merge(pang, on="variant_key", how="left")
            break
    # AG2 expanded pivot.
    ag_path = V2_RESULTS / "deep_intronic_v2_ag2_expanded_pivot.csv"
    if not ag_path.exists():
        ag_path = V2_RESULTS / "deep_intronic_v2_ag2_pivot.csv"
    if ag_path.exists():
        ag = pd.read_csv(ag_path, low_memory=False)
        ag = _norm_keys(ag)
        ag = ag.drop_duplicates("variant_key")
        deep = deep.merge(ag.drop(columns=[c for c in ag.columns if c in deep.columns and c != "variant_key"], errors="ignore"),
                          on="variant_key", how="left")
    save_csv(V2_RESULTS / "deep_intronic_v2_full_scored.csv", deep)

    predictors = [
        ("SpliceAI max delta", "spliceai_max"),
        ("Pangolin max", "pangolin_max"),
        ("Atlas AVI raw (Broad lookup)", "avi_raw_lookup"),
        ("Atlas AVI Phred (Broad lookup)", "avi_phred_lookup"),
        ("CADD v1.7 PHRED", "cadd_phred"),
        ("Atlas splice junction (live, matched subset)", "atlas_splice_junctions_gene_max_abs"),
        ("AG2 disease splice max", "ag2_disease_splice_max_abs"),
        ("AG2 hepatocyte splice max", "ag2_hepatocyte_splice_max_abs"),
        ("AG2 disease RNA |LFC|", "ag2_disease_rna_lfc_abs"),
        ("AG2 hepatocyte RNA |LFC|", "ag2_hepatocyte_rna_lfc_abs"),
    ]
    rows = []
    eval_sets = {
        "unselected_deep_all_BLB": deep[deep["clinvar_class"].isin(["PLP", "BLB"])].copy(),
        "unselected_deep_rare_BLB": deep[deep["clinvar_class"].isin(["PLP", "BLB"]) & ((deep["clinvar_class"] == "PLP") | (deep["is_rare"] == True))].copy(),
    }
    # AG2 evaluation sets.
    if "ag2_disease_splice_max_abs" in deep.columns:
        ag = deep[deep["ag2_disease_splice_max_abs"].notna()].copy()
        if "ag2_selection" in ag.columns:
            rand = ag[ag["ag2_selection"] == "random_BLB_expansion"]
            if len(rand):
                # PLP (all scored matched) + random B/LB expansion.
                eval_sets["ag2_all_PLP_vs_random_BLB"] = ag[((ag["clinvar_class"] == "PLP") | (ag["ag2_selection"] == "random_BLB_expansion")) & ag["clinvar_class"].isin(["PLP", "BLB"])].copy()
        eval_sets["ag2_all_scored_expanded"] = ag[ag["clinvar_class"].isin(["PLP", "BLB"])].copy()
        eval_sets["ag2_matched_78_cohort"] = ag[ag["ag2_selection"] == "matched_78_cohort"].copy() if "ag2_selection" in ag.columns else pd.DataFrame()
    # Pangolin subset or full evaluation set if partial.
    if "pangolin_max" in deep.columns:
        pg = deep[deep["pangolin_max"].notna() & deep["clinvar_class"].isin(["PLP", "BLB"])]
        if len(pg) and len(pg) < len(deep[deep["clinvar_class"].isin(["PLP", "BLB"])]):
            eval_sets["pangolin_scored_subset"] = pg.copy()
    for set_name, sub in eval_sets.items():
        if sub is None or len(sub) == 0:
            continue
        for name, col in predictors:
            if col in sub.columns and pd.to_numeric(sub[col], errors="coerce").notna().sum() > 0:
                rows.append(_eval_one(name, sub, col, set_name))
    metrics = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "deep_intronic_v2_full_metrics.csv", metrics)

    # Coverage summaries.
    base_binary = deep[deep["clinvar_class"].isin(["PLP", "BLB"])]
    meta = {
        "n_all_deep_snvs": int(len(deep)),
        "n_plp": int((deep["clinvar_class"] == "PLP").sum()),
        "n_blb_all": int((deep["clinvar_class"] == "BLB").sum()),
        "n_blb_rare": int(((deep["clinvar_class"] == "BLB") & (deep["is_rare"] == True)).sum()),
        "n_vus": int((deep["clinvar_class"] == "VUS").sum()),
        "coverage": {
            "spliceai": int(pd.to_numeric(deep.get("spliceai_max"), errors="coerce").notna().sum()),
            "cadd": int(pd.to_numeric(deep.get("cadd_phred"), errors="coerce").notna().sum()),
            "atlas_avi_lookup": int(pd.to_numeric(deep.get("avi_raw_lookup"), errors="coerce").notna().sum()),
            "pangolin": int(pd.to_numeric(deep.get("pangolin_max"), errors="coerce").notna().sum()),
            "ag2": int(pd.to_numeric(deep.get("ag2_disease_splice_max_abs"), errors="coerce").notna().sum()),
        },
        "metrics_note": (
            "Unselected full-cohort metrics use all 1,728 deep-intronic SNVs (39 P/LP vs 1,543 B/LB, and separately 39 vs 199 rare B/LB). "
            "Pangolin and live AG2 are reported on their scored subsets with exact coverage; they are not full 1,728 coverage unless coverage equals 1,728."
        ),
        "top_metrics": metrics.sort_values(["analysis_set", "auroc"], ascending=[True, False]).head(30).to_dict("records") if len(metrics) else [],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "Deep-intronic definition: >20 bp from nearest exon boundary in MANE transcript.",
            "SpliceAI/CADD via Ensembl VEP; Atlas AVI via Broad precomputed lookup; Pangolin via public endpoint with existing cache.",
            "AG2 is live disease (heart/retina) vs hepatocyte; existing 78 matched-cohort scores are reused and random B/LB variants were added.",
        ],
    }
    save_json(V2_RESULTS / "deep_intronic_v2_full_summary.json", meta)
    print(json.dumps(meta, indent=2, default=str)[:6000], flush=True)
    return metrics, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--pangolin-subset", action="store_true")
    ap.add_argument("--pangolin-full", action="store_true")
    ap.add_argument("--ag2-extra", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-random", type=int, default=120)
    ap.add_argument("--n-pangolin", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()
    if args.external:
        run_external(workers=args.workers)
    if args.pangolin_subset:
        run_pangolin_subset(n_total=args.n_pangolin, seed=args.seed, workers=2)
    if args.pangolin_full:
        run_pangolin_full(workers=2)
    if args.ag2_extra:
        run_ag2_extra(n_random=args.n_random, seed=args.seed, workers=args.workers)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
