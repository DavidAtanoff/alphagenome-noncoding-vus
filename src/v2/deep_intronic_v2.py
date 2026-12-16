"""Expanded balanced deep-intronic cohort and external/AG2 comparison.

Steps:
  python -m src.v2.deep_intronic_v2 --build
  python -m src.v2.deep_intronic_v2 --external
  python -m src.v2.deep_intronic_v2 --retry-pangolin
  python -m src.v2.deep_intronic_v2 --ag2
  python -m src.v2.deep_intronic_v2 --analyze

All inputs are read-only v1/v2 outputs. New outputs go to results/v2/.
Live Atlas and AG2 steps use ALPHA_GENOME_API_KEY from the local .env.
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
from .prep_clinvar_gnomad import annotate_gnomad


def _variant_key(df: pd.DataFrame) -> pd.Series:
    return (
        df["chrom"].astype(str)
        + ":"
        + df["pos"].astype(int).astype(str)
        + ":"
        + df["ref"].astype(str)
        + ">"
        + df["alt"].astype(str)
    )


def build_cohort() -> tuple[pd.DataFrame, dict[str, Any]]:
    clin = pd.read_csv(V2_RESULTS / "clinvar_v2_all_noncoding.csv", low_memory=False)
    deep = clin[
        (clin["mechanistic_class"] == "deep_intronic")
        & (clin["variant_type"] == "SNV")
    ].copy().reset_index(drop=True)
    deep["pos"] = pd.to_numeric(deep["affected_start"], errors="coerce").astype(int)
    deep["vcf_pos"] = deep["pos"]
    deep["ref"] = deep["ref"].astype(str).str.upper()
    deep["alt"] = deep["alt"].astype(str).str.upper()
    deep["variant_id"] = _variant_key(deep)
    deep["variant_key"] = (
        deep["chrom"].astype(str)
        + ":"
        + deep["pos"].astype(str)
        + ":"
        + deep["pos"].astype(str)
        + ":"
        + deep["ref"]
        + ">"
        + deep["alt"]
    )
    deep = annotate_gnomad(deep, workers=4)
    save_csv(V2_RESULTS / "deep_intronic_v2_all_snv.csv", deep)

    # Keep all P/LP deep-intronic SNVs; use rare B/LB SNVs as matched controls.
    plp = deep[deep["clinvar_class"] == "PLP"].copy().reset_index(drop=True)
    blb = deep[(deep["clinvar_class"] == "BLB") & (deep["is_rare"] == True)].copy().reset_index(drop=True)
    if len(blb) < len(plp):
        blb = deep[deep["clinvar_class"] == "BLB"].copy().reset_index(drop=True)

    # Greedy 1:1 matching: same gene strongly preferred, then similar log distance.
    used: set[int] = set()
    matches: list[dict[str, Any]] = []
    for i, p in plp.iterrows():
        gene = str(p["gene"])
        dist = max(float(p["distance_to_splice"]), 1.0)
        same = blb[blb["gene"] == gene]
        pool = same if len(same) else blb
        candidates = pool[~pool.index.isin(used)]
        if candidates.empty:
            candidates = blb[~blb.index.isin(used)]
        if candidates.empty:
            break
        score = (
            (candidates["gene"].astype(str) != gene).astype(int) * 1000.0
            + (np.log10(candidates["distance_to_splice"].astype(float).clip(lower=1.0)) - np.log10(dist)).abs()
            + (candidates["distance_to_splice"].astype(float) - dist).abs() / 5000.0
            + (candidates["domain_id"].astype(str) != str(p["domain_id"])).astype(int) * 100.0
        )
        j = int(score.idxmin())
        used.add(j)
        matches.append({"plp_index": int(i), "blb_index": int(j), "same_gene": bool(str(blb.at[j, "gene"]) == gene)})

    cohort_parts = []
    for n, m in enumerate(matches, start=1):
        p = plp.loc[m["plp_index"]].to_dict()
        b = blb.loc[m["blb_index"]].to_dict()
        p.update({"cohort_role": "deep_PLP", "match_pair_id": f"DP{n:03d}", "matched_same_gene": True})
        b.update({"cohort_role": "deep_BLB_control", "match_pair_id": f"DP{n:03d}", "matched_same_gene": m["same_gene"]})
        cohort_parts.extend([p, b])
    cohort = pd.DataFrame(cohort_parts).reset_index(drop=True)

    meta = {
        "n_deep_intronic_snvs": int(len(deep)),
        "n_deep_plp_snvs": int(len(plp)),
        "n_deep_blb_rare_snvs_available": int(len(blb)),
        "n_matched_pairs": int(len(matches)),
        "n_cohort_variants": int(len(cohort)),
        "n_same_gene_matches": int(sum(m["same_gene"] for m in matches)),
        "pairs_by_gene": cohort[cohort["cohort_role"] == "deep_PLP"]["gene"].value_counts().to_dict(),
        "cohort_domains": cohort["domain_id"].value_counts().to_dict(),
        "plp_rare_count": int((plp["is_rare"] == True).sum()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "All deep-intronic ClinVar SNVs in the v2 pull were annotated with gnomAD v4.",
            "All P/LP deep-intronic SNVs were retained; B/LB controls were restricted to rare variants where available.",
            "Controls were greedily matched 1:1 on gene, domain, and distance-to-splice similarity.",
            "Deep-intronic here means >20 bp from the nearest exon boundary in the MANE transcript (see v2 mechanistic_class).",
        ],
    }
    save_json(V2_RESULTS / "deep_intronic_v2_cohort_summary.json", meta)
    save_csv(V2_RESULTS / "deep_intronic_v2_cohort.csv", cohort)
    print(json.dumps(meta, indent=2), flush=True)
    return cohort, meta


def run_external() -> pd.DataFrame:
    from .external_v2 import annotate_all

    cohort = pd.read_csv(V2_RESULTS / "deep_intronic_v2_cohort.csv")
    for c in ["pos"]:
        if c not in cohort.columns:
            cohort[c] = pd.to_numeric(cohort["affected_start"], errors="coerce").astype(int)
    out = annotate_all(cohort, include_pangolin=True, include_ucsc=True, workers=6, pangolin_workers=8)
    save_csv(V2_RESULTS / "deep_intronic_v2_external.csv", out)
    print("external scored", len(out), "pangolin scored", int(out["pangolin_max"].notna().sum()), flush=True)
    return out


def retry_pangolin(delay: float = 10.0, cooldown: float = 300.0, max_attempts: int = 4,
                   max_variants: int | None = None) -> pd.DataFrame:
    from .external_v2 import retry_pangolin_missing

    path = V2_RESULTS / "deep_intronic_v2_external.csv"
    ext = pd.read_csv(path)
    before = int(ext["pangolin_max"].notna().sum()) if "pangolin_max" in ext.columns else 0
    updated, log = retry_pangolin_missing(
        ext, delay=delay, cooldown=cooldown, max_attempts=max_attempts,
        max_variants=max_variants,
        progress_path=V2_RESULTS / "deep_intronic_v2_pangolin_retry_log.csv",
    )
    save_csv(path, updated)
    after = int(updated["pangolin_max"].notna().sum())
    summary = {
        "before_scored": before, "after_scored": after, "total": int(len(updated)),
        "newly_scored": after - before, "attempts": len(log),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json(V2_RESULTS / "deep_intronic_v2_pangolin_retry_status.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return updated


def run_ag2(workers: int = 6) -> pd.DataFrame:
    from .ag2_v2 import score_table

    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AG2 scoring.")
    cohort = pd.read_csv(V2_RESULTS / "deep_intronic_v2_cohort.csv")
    cohort["pos"] = pd.to_numeric(cohort.get("pos", cohort["affected_start"]), errors="coerce").astype(int)
    if "variant_id" not in cohort.columns:
        cohort["variant_id"] = _variant_key(cohort)
    if "domain_id" not in cohort.columns:
        cohort["domain_id"] = cohort["gene"].map(
            lambda g: "domain1" if g in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2")
    summary = score_table(cohort, extra_conditions=True, workers=workers)
    # Some v1-cached summaries lack variant_key/gene metadata; restore them.
    cohort_map = cohort.drop_duplicates("variant_id").set_index("variant_id")["gene"].to_dict()
    if "variant_key" not in summary.columns:
        summary["variant_key"] = None
    missing_vk = summary["variant_key"].isna()
    summary.loc[missing_vk, "variant_key"] = (
        summary.loc[missing_vk, "variant_id"].astype(str)
        .str.replace("chr", "", regex=False).str.replace(":", "_").str.replace(">", "_", regex=False)
    )
    if "gene" not in summary.columns:
        summary["gene"] = None
    missing_gene = summary["gene"].isna()
    summary.loc[missing_gene, "gene"] = summary.loc[missing_gene, "variant_id"].map(cohort_map)
    save_csv(V2_RESULTS / "deep_intronic_v2_ag2_summary.csv", summary)
    # Pivot one row per variant, disease vs hepatocyte.
    disease_conds = set(summary["condition"].astype(str)) - {"CL:0000182"}
    cols = ["variant_key", "gene", "chrom", "pos", "ref", "alt", "condition", "ag2_error",
            "splice_max_abs", "rna_lfc_abs", "rna_active_abs", "any_track_max_abs",
            "splice_junction_abs", "splice_usage_abs", "splice_site_abs"]
    keep = [c for c in cols if c in summary.columns]
    s = summary[keep].copy()
    s["is_hepatocyte"] = s["condition"].astype(str) == "CL:0000182"
    rows = []
    for vk, g in s.groupby("variant_key", dropna=False):
        rec: dict[str, Any] = {"variant_key": vk}
        for c in ["gene", "chrom", "pos", "ref", "alt"]:
            if c in g.columns:
                rec[c] = g.iloc[0][c]
        d = g[~g["is_hepatocyte"]]
        h = g[g["is_hepatocyte"]]
        for prefix, sub in [("disease", d), ("hepatocyte", h)]:
            if len(sub):
                r = sub.iloc[0]
                for c in ["splice_max_abs", "rna_lfc_abs", "rna_active_abs", "any_track_max_abs",
                          "splice_junction_abs", "splice_usage_abs", "splice_site_abs", "ag2_error"]:
                    if c in sub.columns:
                        rec[f"ag2_{prefix}_{c}"] = r.get(c)
            else:
                for c in ["splice_max_abs", "rna_lfc_abs", "rna_active_abs", "any_track_max_abs"]:
                    rec[f"ag2_{prefix}_{c}"] = None
        rows.append(rec)
    pivot = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "deep_intronic_v2_ag2_pivot.csv", pivot)
    print("AG2 summary rows", len(summary), "variants", len(pivot), flush=True)
    return summary


def _auroc(y: np.ndarray, x: np.ndarray) -> float | None:
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, x))
    except Exception:
        # Mann-Whitney fallback with ties.
        pos = x[y == 1]
        neg = x[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return None
        if len(np.unique(x)) < 2:
            return 0.5
        ranks = pd.Series(np.concatenate([pos, neg])).rank(method="average").to_numpy()
        rpos = ranks[: len(pos)].sum()
        return float((rpos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    cohort = pd.read_csv(V2_RESULTS / "deep_intronic_v2_cohort.csv")
    ext = pd.read_csv(V2_RESULTS / "deep_intronic_v2_external.csv", low_memory=False)
    # Drop duplicate annotation columns from external merge if any.
    base_cols = list(cohort.columns)
    ext_use = ext.copy()
    # Build pos-based key before selecting score columns.
    ext_use["pos_key"] = (
        ext_use["chrom"].astype(str).str.replace("chr", "", regex=False)
        + "_" + ext_use["pos"].astype(int).astype(str)
        + "_" + ext_use["ref"].astype(str) + "_" + ext_use["alt"].astype(str)
    )
    add_cols = [c for c in ext_use.columns if c not in base_cols and c not in ("pos_key", "variant_key")]
    ext_use = ext_use[["pos_key"] + add_cols].copy()
    cohort["pos_key"] = (
        cohort["chrom"].astype(str).str.replace("chr", "", regex=False)
        + "_" + cohort["pos"].astype(int).astype(str)
        + "_" + cohort["ref"].astype(str) + "_" + cohort["alt"].astype(str)
    )
    ext_use = ext_use.drop_duplicates("pos_key")
    scored = cohort.merge(ext_use.drop(columns=["variant_key"], errors="ignore"), on="pos_key", how="left", suffixes=("", "_ext"))
    ag2_path = V2_RESULTS / "deep_intronic_v2_ag2_pivot.csv"
    if ag2_path.exists():
        ag2 = pd.read_csv(ag2_path)
        ag2["pos_key"] = (
            ag2["chrom"].astype(str).str.replace("chr", "", regex=False)
            + "_" + ag2["pos"].astype(int).astype(str)
            + "_" + ag2["ref"].astype(str) + "_" + ag2["alt"].astype(str)
        )
        ag2 = ag2.drop_duplicates("pos_key").drop(columns=[c for c in ag2.columns if c in scored.columns and c != "pos_key"], errors="ignore")
        scored = scored.merge(ag2, on="pos_key", how="left", suffixes=("", "_ag2"))
    save_csv(V2_RESULTS / "deep_intronic_v2_scored.csv", scored)

    y = (scored["cohort_role"] == "deep_PLP").astype(int).to_numpy()
    predictors = [
        "spliceai_max", "pangolin_max", "cadd_phred", "avi_raw", "avi_phred",
        "atlas_splice_junctions_gene_max_abs", "atlas_splice_site_usage_gene_max_abs",
        "atlas_splice_sites_gene_max_abs", "atlas_rna_seq_gene_max_abs",
        "phylop100way", "phastcons100way",
        "ag2_disease_splice_max_abs", "ag2_hepatocyte_splice_max_abs",
        "ag2_disease_rna_lfc_abs", "ag2_hepatocyte_rna_lfc_abs",
        "ag2_disease_any_track_max_abs", "ag2_hepatocyte_any_track_max_abs",
    ]
    rows = []
    for p in predictors:
        if p not in scored.columns:
            continue
        vals = pd.to_numeric(scored[p], errors="coerce")
        mask = vals.notna().to_numpy()
        if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
            rows.append({"predictor": p, "n_scored": int(mask.sum()), "n_plp": int((y[mask] == 1).sum()),
                         "n_blb": int((y[mask] == 0).sum()), "auroc": None,
                         "median_plp": None, "median_blb": None, "source": p.split("_")[0]})
            continue
        auc = _auroc(y[mask], vals[mask].to_numpy(dtype=float))
        med_p = float(np.nanmedian(vals[mask & (y == 1)])) if (mask & (y == 1)).any() else None
        med_b = float(np.nanmedian(vals[mask & (y == 0)])) if (mask & (y == 0)).any() else None
        rows.append({
            "predictor": p, "n_scored": int(mask.sum()), "n_plp": int((y[mask] == 1).sum()),
            "n_blb": int((y[mask] == 0).sum()), "auroc": auc,
            "median_plp": med_p, "median_blb": med_b,
            "source": "AG2" if p.startswith("ag2_") else ("external" if not p.startswith("atlas_") else "Atlas"),
        })
    metrics = pd.DataFrame(rows).sort_values("auroc", ascending=False, na_position="last")
    save_csv(V2_RESULTS / "deep_intronic_v2_metrics.csv", metrics)

    # Disease vs hepatocyte paired AG2 comparison.
    paired = scored[["ag2_disease_splice_max_abs", "ag2_hepatocyte_splice_max_abs"]].apply(pd.to_numeric, errors="coerce").dropna() if "ag2_disease_splice_max_abs" in scored.columns else pd.DataFrame()
    ag2_pair = {}
    if len(paired):
        diff = paired["ag2_disease_splice_max_abs"] - paired["ag2_hepatocyte_splice_max_abs"]
        ag2_pair = {
            "n_paired": int(len(paired)),
            "median_disease_splice_abs": float(paired["ag2_disease_splice_max_abs"].median()),
            "median_hepatocyte_splice_abs": float(paired["ag2_hepatocyte_splice_max_abs"].median()),
            "n_disease_gt_hepatocyte": int((diff > 0).sum()),
            "median_difference_disease_minus_hepatocyte": float(diff.median()),
        }
    meta = {
        "n_cohort": int(len(scored)),
        "n_plp": int(y.sum()),
        "n_blb": int((1 - y).sum()),
        "external_pangolin_scored": int(pd.to_numeric(scored.get("pangolin_max"), errors="coerce").notna().sum()) if "pangolin_max" in scored else 0,
        "ag2_scored": int(pd.to_numeric(scored.get("ag2_disease_splice_max_abs"), errors="coerce").notna().sum()) if "ag2_disease_splice_max_abs" in scored else 0,
        "ag2_disease_vs_hepatocyte": ag2_pair,
        "top_predictors": metrics.head(10).to_dict("records"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "AUROCs are PLP vs matched rare B/LB deep-intronic SNVs in this selected cohort; not an independent clinical validation.",
            "Matched controls were chosen on gene/domain/distance; AUCs are exploratory and may be optimistic.",
            "External scores are SpliceAI/CADD (VEP), Pangolin, Atlas, Broad AVI lookup, and UCSC phyloP/phastCons.",
            "AlphaGenome scores are live v2 scores in the disease condition and hepatocyte control.",
        ],
    }
    save_json(V2_RESULTS / "deep_intronic_v2_summary.json", meta)

    # Candidate list for wider/cell-conditioned ISM: top by external splice + AG2 disease splice.
    cand = scored.copy()
    for c in ["spliceai_max", "pangolin_max", "atlas_splice_junctions_gene_max_abs", "ag2_disease_splice_max_abs"]:
        cand[c] = pd.to_numeric(cand.get(c), errors="coerce")
    # Rank within cohort; require AG2 disease score when present.
    cand["ism_priority"] = (
        cand["ag2_disease_splice_max_abs"].fillna(0) * 1.0
        + cand["spliceai_max"].fillna(0) * 3.0
        + cand["pangolin_max"].fillna(0) * 3.0
        + cand["atlas_splice_junctions_gene_max_abs"].fillna(0) * 0.25
    )
    top_plp = cand[cand["cohort_role"] == "deep_PLP"].sort_values("ism_priority", ascending=False).head(6)
    top_blb = cand[cand["cohort_role"] == "deep_BLB_control"].sort_values("ism_priority", ascending=False).head(3)
    top = pd.concat([top_plp, top_blb], ignore_index=True)
    save_csv(V2_RESULTS / "deep_intronic_v2_ism_candidates.csv", top)
    print(json.dumps(meta, indent=2, default=str), flush=True)
    return scored, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--retry-pangolin", action="store_true")
    ap.add_argument("--ag2", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-variants", type=int, default=None)
    ap.add_argument("--delay", type=float, default=10.0)
    args = ap.parse_args()
    if args.build:
        build_cohort()
    if args.external:
        run_external()
    if args.retry_pangolin:
        retry_pangolin(delay=args.delay, max_variants=args.max_variants)
    if args.ag2:
        run_ag2(workers=args.workers)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
