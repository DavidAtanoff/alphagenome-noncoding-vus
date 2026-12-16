"""VUS v2 prioritization: cheap AVI lookup for all VUS, then deep scoring of top VUS."""
from __future__ import annotations

import pandas as pd

from .common_v2 import V2_RESULTS, api_key_present, get_api_key, save_csv
from .external_v2 import avi_lookup_annotate, annotate_all
from .ag2_v2 import score_table


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "pos" not in df.columns:
        df["pos"] = pd.to_numeric(df["vcf_pos"], errors="coerce").fillna(df["affected_start"]).astype(int)
    if "variant_id" not in df.columns:
        df["variant_id"] = df["variant_id_vcf"]
    return df


def main() -> None:
    vus = normalize(pd.read_csv(V2_RESULTS / "cohort_v2_vus_snvs.csv"))
    rare = vus[vus["is_rare"] == True].copy()
    if len(rare) == 0:
        rare = vus.copy()
    print("VUS rows", len(vus), "rare", len(rare), flush=True)
    # Cheap lookup for every rare VUS (cached, 4 workers).
    all_scored = avi_lookup_annotate(rare, workers=5)
    save_csv(V2_RESULTS / "vus_v2_avi_lookup_all.csv", all_scored)
    # Pick top candidates per domain/class: 2 per class with highest AVI phred / review stars.
    picks = []
    all_scored["_rank_score"] = pd.to_numeric(all_scored.get("avi_phred_lookup"), errors="coerce").fillna(-1) + 0.05 * pd.to_numeric(all_scored.get("review_stars"), errors="coerce").fillna(0)
    for did in ["domain1", "domain2"]:
        for grp in ["near_splice", "deep_intronic", "utr", "canonical_splice"]:
            sub = all_scored[(all_scored["domain_id"] == did) & (all_scored["class_group"] == grp)]
            if sub.empty:
                continue
            picks.append(sub.sort_values("_rank_score", ascending=False).head(2))
    top = pd.concat(picks, ignore_index=True).drop_duplicates("variant_id_vcf").reset_index(drop=True)
    print("top VUS selected", len(top), top.groupby(["domain_id", "class_group"]).size().to_dict(), flush=True)
    # Full external annotation + live Atlas.
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for Atlas annotation.")
    full = annotate_all(top, workers=4)
    full = full.drop(columns=["_rank_score"], errors="ignore")
    save_csv(V2_RESULTS / "vus_v2_top_external.csv", full)
    # Live AG2 extended scoring for the top VUS.
    ag2 = score_table(full, extra_conditions=True, workers=6)
    save_csv(V2_RESULTS / "vus_v2_top_ag2_summary.csv", ag2)
    # Build wide summary and a simple prioritization rank (no trained classifier yet; uses AG2 splice_junction_abs and SpliceAI).
    if not ag2.empty:
        ag2 = ag2.copy()
        derived = ag2.apply(lambda r: f"{str(r['chrom']).replace('chr', '')}_{int(float(r['pos']))}_{r['ref']}_{r['alt']}", axis=1)
        if "variant_key" not in ag2.columns:
            ag2["variant_key"] = derived
        else:
            ag2["variant_key"] = ag2["variant_key"].where(ag2["variant_key"].notna() & (ag2["variant_key"].astype(str) != ""), derived)
        dis = ag2[ag2["condition_label"].isin(["heart regular cardiac myocyte", "retina"])].copy()
        liv = ag2[ag2["condition_label"] == "hepatocyte"].copy()
        cols = ["variant_key", "splice_junction_abs", "splice_usage_abs", "rna_lfc_abs", "splice_max_abs"]
        cols = [c for c in cols if c in dis.columns]
        d = dis[cols].drop_duplicates("variant_key").rename(columns={c: f"ag2_disease_{c}" for c in cols if c != "variant_key"})
        l = liv[cols].drop_duplicates("variant_key").rename(columns={c: f"ag2_liver_{c}" for c in cols if c != "variant_key"})
        wide = d.merge(l, on="variant_key", how="left")
        full["variant_key"] = full.apply(lambda r: f"{str(r['chrom']).replace('chr', '')}_{int(r['pos'])}_{r['ref']}_{r['alt']}", axis=1)
        merged = full.merge(wide, on="variant_key", how="left")
        # rank only for prioritization: splice + coding-neutral composite, clearly labeled exploratory
        merged["exploratory_priority_score"] = (
            pd.to_numeric(merged.get("atlas_splice_junctions_gene_max_abs"), errors="coerce").fillna(0)
            + pd.to_numeric(merged.get("spliceai_max"), errors="coerce").fillna(0)
            + pd.to_numeric(merged.get("ag2_disease_splice_junction_abs"), errors="coerce").fillna(0)
        )
        merged = merged.sort_values("exploratory_priority_score", ascending=False)
        save_csv(V2_RESULTS / "vus_v2_shortlist.csv", merged)
    print("VUS prioritization done", flush=True)


if __name__ == "__main__":
    main()
