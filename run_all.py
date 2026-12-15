"""Reproduce the AlphaGenome rare-disease cardiomyopathy pipeline from cached or live data.

Usage (from this directory):
    export ALPHA_GENOME_API_KEY="..."   # required only when AlphaGenome caches are cold
    python run_all.py

Stages:
  1. ClinVar targeted slice -> calibration and VUS selection (with gnomAD/rsID annotations)
  2. AlphaGenome Atlas precomputed AVI -> calibration and VUS
  3. Live AlphaGenome 2 calibration scoring (heart cardiac myocyte vs hepatocyte)
  4. Calibration metrics and thresholds
  5. Atlas-ranked rare VUS shortlist
  6. Live AlphaGenome 2 shortlist scoring
  7. OpenTargets/DGIdb/ChEMBL/OMIM/HPO and PubMed annotations
  8. Triangulation, direction calls, and drug-lead matching
  9. Local REF/ALT track figures for top variants
 10. Figures and DISCOVERY_REPORT.md
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    from src import ag2_score, annotations, atlas_score, calibrate, clinvar, figures, report, tracks, triangulate

    print("[1/10] ClinVar selection", flush=True)
    all_df, cal, vus = clinvar.run(force=False)
    print(f"  parsed={len(all_df)} calibration={len(cal)} vus={len(vus)}", flush=True)

    print("[2/10] AlphaGenome Atlas scoring", flush=True)
    if not os.environ.get("ALPHA_GENOME_API_KEY") and not os.environ.get("ALPHAGENOME_API_KEY"):
        # Atlas stage still needs a client constructor; if results exist, reuse them.
        from pathlib import Path
        from src.common import RESULTS

        if not ((RESULTS / "calibration_atlas_scores.csv").exists() and (RESULTS / "vus_atlas_scores.csv").exists()):
            raise RuntimeError("ALPHA_GENOME_API_KEY is needed to score missing Atlas variants")
        print("  using cached Atlas result CSVs", flush=True)
    else:
        atlas_score.run(force=False)

    print("[3/10] Live AlphaGenome 2 calibration", flush=True)
    ag2_score.run_calibration(force=False)

    print("[4/10] Calibration metrics", flush=True)
    calibrate.run_calibration()

    print("[5/10] Atlas-ranked VUS shortlist", flush=True)
    calibrate.make_shortlist()

    print("[6/10] Live AlphaGenome 2 shortlist", flush=True)
    ag2_score.run_shortlist(force=False)

    print("[7/10] Gene/variant annotations", flush=True)
    annotations.run_annotations(cal, vus)

    print("[8/10] Triangulation and drug matching", flush=True)
    triangulate.run_triangulation()

    print("[9/10] Local track cache for top variants", flush=True)
    tracks.fetch_top_tracks(4)

    print("[10/10] Figures and report", flush=True)
    figures.run_all_figures()
    report.build_report()
    print("Pipeline complete. See results/ and DISCOVERY_REPORT.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
