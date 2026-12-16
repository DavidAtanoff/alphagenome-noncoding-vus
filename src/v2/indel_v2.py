"""Non-coding indel v2: VEP SpliceAI/CADD baseline and focused live AG2 scoring."""
from __future__ import annotations

import pandas as pd

from .common_v2 import V2_RESULTS, api_key_present, save_csv
from .external_v2 import vep_annotate
from .ag2_v2 import score_table


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "pos" not in df.columns:
        df["pos"] = pd.to_numeric(df["vcf_pos"], errors="coerce").fillna(df["affected_start"]).astype(int)
    if "variant_id" not in df.columns:
        df["variant_id"] = df["variant_id_vcf"]
    return df


def main() -> None:
    ind = normalize(pd.read_csv(V2_RESULTS / "cohort_v2_indels.csv"))
    print("indels", len(ind), ind["clinvar_class"].value_counts().to_dict(), flush=True)
    # VEP SpliceAI/CADD for all indels (cached by allele key, 75 per batch).
    ext = vep_annotate(ind, include_indels=True)
    save_csv(V2_RESULTS / "indel_v2_vep.csv", ext)
    # Focused live AG2 subset: up to 2 PLP per gene, 1 BLB per gene/class, 1 VUS per gene/class
    parts = []
    plp = ind[ind["clinvar_class"] == "PLP"].sort_values(["review_stars", "priority_hash"], ascending=[False, True]).groupby("gene", group_keys=False).head(1)
    plp = plp.sort_values(["review_stars", "priority_hash"], ascending=[False, True]).head(8)
    blb = ind[ind["clinvar_class"] == "BLB"].sort_values(["review_stars", "priority_hash"], ascending=[False, True]).groupby("class_group", group_keys=False).head(4)
    vus = ind[ind["clinvar_class"] == "VUS"].sort_values(["review_stars", "priority_hash"], ascending=[False, True]).groupby("class_group", group_keys=False).head(4)
    sub = pd.concat([plp.assign(ag2_indel_role="PLP"), blb.assign(ag2_indel_role="BLB"), vus.assign(ag2_indel_role="VUS")], ignore_index=True)
    sub = sub.drop_duplicates("variant_id_vcf").reset_index(drop=True)
    save_csv(V2_RESULTS / "cohort_v2_indels_ag2_subset.csv", sub)
    print("AG2 indel subset", len(sub), sub["ag2_indel_role"].value_counts().to_dict(), flush=True)
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live indel AG2 scoring.")
    ag2 = score_table(sub, extra_conditions=True, workers=8)
    save_csv(V2_RESULTS / "indel_v2_ag2_summary.csv", ag2)
    print("indel AG2 rows", len(ag2), flush=True)


if __name__ == "__main__":
    main()
