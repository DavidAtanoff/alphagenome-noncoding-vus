"""Select stratified v2 cohorts and annotate gnomAD v4 rarity (targeted, cached)."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .common_v2 import GENES, V1_DATA, V2_RESULTS, load_csv, save_csv, sha1_short
from .prep_clinvar_gnomad import annotate_gnomad

MECH_GROUPS = {
    "canonical_splice": "canonical_splice",
    "near_splice": "near_splice",
    "deep_intronic": "deep_intronic",
    "utr_5": "utr",
    "utr_3": "utr",
    "promoter_upstream_regulatory": "regulatory",
    "downstream_regulatory": "regulatory",
    "other_regulatory": "regulatory",
}


def add_group(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["class_group"] = df["mechanistic_class"].map(MECH_GROUPS).fillna("other")
    df["priority_hash"] = df.apply(lambda r: sha1_short(f"{r['gene']}|{r['clinvar_vcv']}|{r['spdi']}", 12), axis=1)
    return df


def v1_calibration_keys() -> set[str]:
    keys = set()
    for folder in ["domain1_cardiomyopathy", "domain2_retinal_dystrophy"]:
        c = pd.read_csv(V1_DATA / folder / "calibration_variants.csv")
        keys.update(c["variant_id"].astype(str).tolist())
    return keys


def select_targets(df: pd.DataFrame) -> pd.DataFrame:
    v1keys = v1_calibration_keys()
    out = []
    # PLP SNVs: up to 5 per gene/class_group
    plp = df[(df["clinvar_class"] == "PLP") & (df["variant_type"] == "SNV") & (df["mechanistic_class"] != "coding_exonic")].copy()
    plp["is_v1"] = plp["variant_id_vcf"].isin(v1keys)
    for (gene, grp), sub in plp.groupby(["gene", "class_group"]):
        keep = sub.sort_values(["is_v1", "review_stars", "priority_hash"], ascending=[False, False, True]).head(5)
        out.append(keep.assign(selection_reason="plp_stratified"))
    # extra v1 PLP
    out.append(plp[plp["is_v1"]].assign(selection_reason="v1_calibration"))
    # BLB candidate pool: up to 14 per gene/class_group
    blb = df[(df["clinvar_class"] == "BLB") & (df["variant_type"] == "SNV") & (df["mechanistic_class"] != "coding_exonic")].copy()
    blb["is_v1"] = blb["variant_id_vcf"].isin(v1keys)
    for (gene, grp), sub in blb.groupby(["gene", "class_group"]):
        if grp == "other":
            continue
        keep = sub.sort_values(["is_v1", "review_stars", "priority_hash"], ascending=[False, False, True]).head(14)
        out.append(keep.assign(selection_reason="blb_candidate_pool"))
    # VUS SNVs: all canonical + slog of near/deep/utr high review stars
    vus = df[(df["clinvar_class"] == "VUS") & (df["variant_type"] == "SNV") & (df["mechanistic_class"] != "coding_exonic")].copy()
    vus["is_v1"] = vus["variant_id_vcf"].isin(v1keys)
    for (gene, grp), sub in vus.groupby(["gene", "class_group"]):
        sub = sub.sort_values(["review_stars", "priority_hash"], ascending=[False, True])
        if grp == "canonical_splice":
            keep = sub.head(25)
        elif grp == "deep_intronic":
            keep = sub.head(15)
        elif grp == "near_splice":
            keep = sub.head(18)
        elif grp == "utr":
            keep = sub.head(8)
        else:
            continue
        out.append(keep.assign(selection_reason="vus_candidate"))
    # Indels: all VUS + up to 6 PLP per gene + up to 6 BLB per gene/class
    ind = df[(df["variant_type"] == "indel") & (df["mechanistic_class"] != "coding_exonic")].copy()
    vus_i = ind[ind["clinvar_class"] == "VUS"]
    out.append(vus_i.assign(selection_reason="vus_indel", is_v1=False))
    plp_i = ind[ind["clinvar_class"] == "PLP"]
    for gene, sub in plp_i.groupby("gene"):
        out.append(sub.sort_values(["review_stars", "priority_hash"], ascending=[False, True]).head(6).assign(selection_reason="plp_indel", is_v1=False))
    blb_i = ind[ind["clinvar_class"] == "BLB"]
    for (gene, grp), sub in blb_i.groupby(["gene", "class_group"]):
        if grp == "other":
            continue
        out.append(sub.sort_values(["review_stars", "priority_hash"], ascending=[False, True]).head(5).assign(selection_reason="blb_indel", is_v1=False))
    cols = list(out[0].columns)
    tgt = pd.concat([x.reindex(columns=cols) for x in out], ignore_index=True)
    tgt = tgt.drop_duplicates(["variant_id_vcf", "clinvar_class", "gene"]).reset_index(drop=True)
    return tgt


def main() -> None:
    df = pd.read_csv(V2_RESULTS / "clinvar_v2_reclassified.csv")
    df["variant_id_vcf"] = df["chrom"].astype(str) + ":" + pd.to_numeric(df["vcf_pos"], errors="coerce").fillna(df["affected_start"]).astype(int).astype(str) + ":" + df["ref"].fillna("").astype(str) + ">" + df["alt"].fillna("").astype(str)
    df = add_group(df)
    tgt = select_targets(df)
    print("target rows:", len(tgt), "unique variants:", tgt["variant_id_vcf"].nunique(), flush=True)
    print(tgt.groupby(["selection_reason", "variant_type"]).size().to_string(), flush=True)
    # gnomAD annotate only the targeted rows (existing cache reused; ~2000 max)
    tgt_g = annotate_gnomad(tgt, workers=4)
    save_csv(V2_RESULTS / "v2_cohort_targets_gnomad.csv", tgt_g)
    print("target gnomAD done", len(tgt_g), flush=True)

    # --- calibration SNV cohort ---
    snv = tgt_g[tgt_g["variant_type"] == "SNV"].copy()
    plp_sel = snv[(snv["selection_reason"].isin(["plp_stratified", "v1_calibration"])) & (snv["clinvar_class"] == "PLP")].copy()
    plp_sel["cohort_role"] = "PLP"
    blb_pool = snv[(snv["selection_reason"] == "blb_candidate_pool") & (snv["clinvar_class"] == "BLB")].copy()
    rare = blb_pool[blb_pool["is_rare"] == True].copy()
    common = blb_pool[blb_pool["is_rare"] == False].copy()
    # cap rare per gene/class_group to keep external scoring bounded
    rare_keep = rare.sort_values(["review_stars", "priority_hash"], ascending=[False, True]).groupby(["gene", "class_group"], group_keys=False).head(5)
    common_keep = common.sort_values(["review_stars", "priority_hash"], ascending=[False, True]).groupby(["gene", "class_group"], group_keys=False).head(2)
    rare_keep = rare_keep.assign(cohort_role="BLB_rare")
    common_keep = common_keep.assign(cohort_role="BLB_common")
    cal = pd.concat([plp_sel, rare_keep, common_keep], ignore_index=True)
    cal = cal.drop_duplicates(["variant_id_vcf", "clinvar_class", "gene"]).reset_index(drop=True)
    cal.to_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv", index=False)
    print("calibration SNV cohort:", len(cal), cal["cohort_role"].value_counts().to_dict(), flush=True)
    print(cal.groupby(["cohort_role", "class_group"]).size().unstack(fill_value=0).to_string(), flush=True)

    # --- AG2 live subset: all v1 calibration + up to 2 new PLP/rare BLB per gene/class ---
    v1keys = v1_calibration_keys()
    parts = []
    cal["is_v1"] = cal["variant_id_vcf"].isin(v1keys)
    parts.append(cal[cal["is_v1"]].assign(ag2_role="v1_cached"))
    for role in ["PLP", "BLB_rare"]:
        sub = cal[(cal["cohort_role"] == role) & (~cal["is_v1"])].copy()
        sub = sub.sort_values(["review_stars", "priority_hash"], ascending=[False, True]).groupby(["gene", "class_group"], group_keys=False).head(2)
        parts.append(sub.assign(ag2_role=f"v2_{role}"))
    ag2 = pd.concat(parts, ignore_index=True).drop_duplicates(["variant_id_vcf", "clinvar_class", "gene"]).reset_index(drop=True)
    ag2.to_csv(V2_RESULTS / "cohort_v2_ag2_subset.csv", index=False)
    print("AG2 subset:", len(ag2), ag2["ag2_role"].value_counts().to_dict(), flush=True)

    # --- VUS SNVs cohort ---
    vus = snv[snv["selection_reason"] == "vus_candidate"].copy()
    vus["cohort_role"] = "VUS"
    vus.to_csv(V2_RESULTS / "cohort_v2_vus_snvs.csv", index=False)
    print("VUS SNV cohort:", len(vus), "rare:", int((vus["is_rare"] == True).sum()), flush=True)

    # --- indels cohort ---
    ind = tgt_g[tgt_g["variant_type"] == "indel"].copy()
    ind.to_csv(V2_RESULTS / "cohort_v2_indels.csv", index=False)
    print("indel cohort:", len(ind), ind["clinvar_class"].value_counts().to_dict(), "rare:", int((ind["is_rare"] == True).sum()), flush=True)

    summary = {
        "n_target_rows": int(len(tgt_g)),
        "calibration_snv_rows": int(len(cal)),
        "calibration_snv_roles": {str(k): int(v) for k, v in cal["cohort_role"].value_counts().items()},
        "ag2_subset_rows": int(len(ag2)),
        "vus_snv_rows": int(len(vus)),
        "indel_rows": int(len(ind)),
    }
    import json
    (V2_RESULTS / "cohort_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
