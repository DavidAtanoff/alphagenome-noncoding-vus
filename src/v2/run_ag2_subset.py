"""Score the v2 AG2 calibration subset live (v1 cached variants are reused read-only)."""
from __future__ import annotations

import sys

import pandas as pd

from .common_v2 import V2_RESULTS, save_csv
from .ag2_v2 import score_table


def main() -> None:
    df = pd.read_csv(V2_RESULTS / "cohort_v2_ag2_subset.csv")
    print("AG2 subset:", len(df), df["ag2_role"].value_counts().to_dict(), flush=True)
    out = score_table(df, extra_conditions=True, workers=8)
    save_csv(V2_RESULTS / "calibration_v2_ag2_summary.csv", out)
    print("saved", out.shape, "errors:", int((out.get("ag2_error", "").fillna("").astype(str) != "").sum()) if "ag2_error" in out else "n/a", flush=True)
    print(out.groupby(["condition_label"]).size().to_dict(), flush=True)


if __name__ == "__main__":
    main()
