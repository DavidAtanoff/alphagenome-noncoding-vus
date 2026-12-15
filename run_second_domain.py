"""Reproduce the second disease domain: inherited retinal dystrophies.

Genes: ABCA4 (Stargardt/cone-rod), CEP290 (LCA/Joubert/Meckel), USH2A (Usher 2A/RP39),
PRPH2 (pattern macular dystrophy/RP/Stargardt-like). Disease condition is retina
(UBERON:0000966); control is hepatocyte (CL:0000182).

Usage (from this directory):
    export ALPHA_GENOME_API_KEY="..."
    python run_second_domain.py

Requires network access for ClinVar, gnomAD, Ensembl, OpenTargets, DGIdb, HPO and
PubMed, and the AlphaGenome API key for live Atlas / AlphaGenome 2 calls. All calls
are cached under cache/ and cache/second_domain/; results go to results/second_domain/.
This is computational hypothesis generation only, not medical advice.
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    from src import second_domain as sd

    if not (os.environ.get("ALPHA_GENOME_API_KEY") or os.environ.get("ALPHAGENOME_API_KEY")):
        print("Note: set ALPHA_GENOME_API_KEY if live atlas/AlphaGenome 2 caches are cold.", flush=True)

    print("[1/8] Retinal ClinVar slice and calibration selection (gnomAD/rsID annotated)", flush=True)
    all_df, cal, vus = sd.run_clinvar(force=False)
    print(f"  parsed={len(all_df)} calibration={len(cal)} vus={len(vus)}", flush=True)

    print("[2/8] Atlas AVI scoring (calibration + VUS screen)", flush=True)
    sd.run_atlas(force=False)

    print("[3/8] Live AlphaGenome 2 calibration (retina vs hepatocyte)", flush=True)
    sd.run_ag2_calibration(force=False)

    print("[4/8] Calibration metrics, thresholds, composites", flush=True)
    sd.run_calibration_analysis()

    print("[5/8] Atlas-ranked rare/absent VUS shortlist", flush=True)
    sd.make_shortlist()

    print("[6/8] Live AlphaGenome 2 shortlist (retina vs hepatocyte)", flush=True)
    sd.run_ag2_shortlist(force=False)

    print("[7/8] Phenotype, literature novelty, and drug-direction triangulation", flush=True)
    sd.run_triangulation_retina()

    print("[8/8] Retinal figures", flush=True)
    sd.run_figures_retina()
    print("Second-domain pipeline complete. See results/second_domain/", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
