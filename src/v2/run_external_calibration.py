"""Run external baseline scoring on the v2 calibration SNV cohort."""
from __future__ import annotations

import sys

import pandas as pd

from .common_v2 import V2_RESULTS, save_csv
from .external_v2 import annotate_all


def main() -> None:
    df = pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv")
    if "pos" not in df.columns:
        df["pos"] = pd.to_numeric(df["vcf_pos"], errors="coerce").fillna(df["affected_start"]).astype(int)
    if "variant_id" not in df.columns:
        df["variant_id"] = df.get("variant_id_vcf", df["chrom"].astype(str) + ":" + df["pos"].astype(str) + ":" + df["ref"].astype(str) + ">" + df["alt"].astype(str))
    print("calibration rows:", len(df), df["cohort_role"].value_counts().to_dict(), flush=True)
    out = annotate_all(df, include_pangolin=True, include_ucsc=True, workers=6)
    save_csv(V2_RESULTS / "calibration_v2_external_scores.csv", out)
    print("saved", out.shape, flush=True)
    for c in ["spliceai_max", "cadd_phred", "pangolin_max", "phylop100way", "avi_phred_lookup", "avi_phred", "atlas_v2_error", "vep_error", "pangolin_error"]:
        if c in out.columns:
            if c.endswith("error"):
                print(c, "nonempty:", int((out[c].fillna("").astype(str) != "").sum()), flush=True)
            else:
                print(c, "non-null:", int(out[c].notna().sum()), flush=True)


if __name__ == "__main__":
    main()
