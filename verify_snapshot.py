#!/usr/bin/env python3
"""Offline integrity check for the frozen snapshot in data/.

This script needs no network access and no AlphaGenome API key.
It checks row counts, labels, rarity filters, calibration AUROCs,
figures, metadata, and credential patterns in the shipped files.

Usage (from the repository root):
    python verify_snapshot.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

DOMAINS = {
    "domain1_cardiomyopathy": {
        "cal": 28,
        "pos": 14,
        "neg": 14,
        "screen": 199,
        "scan": 50,
        "shortlist": 12,
        "absent": 9,
        "max_af": 1.3718663143713972e-06,
        "prob_map": {
            "atlas_composite_cv": "atlas_composite_prob_cv",
            "ag2_heart_composite_cv": "ag2_heart_prob_cv",
            "ag2_liver_composite_cv": "ag2_liver_prob_cv",
            "ag2_heart_minus_liver_composite_cv": "ag2_delta_prob_cv",
        },
        "directions": {"LOF": 12},
    },
    "domain2_retinal_dystrophy": {
        "cal": 16,
        "pos": 8,
        "neg": 8,
        "screen": 68,
        "scan": 30,
        "shortlist": 8,
        "absent": 5,
        "max_af": 6.5752271740988655e-06,
        "prob_map": {
            "atlas_composite_cv": "atlas_composite_prob_cv",
            "retina_composite_cv": "retina_prob_cv",
            "liver_composite_cv": "liver_prob_cv",
            "retina_minus_liver_composite_cv": "delta_prob_cv",
        },
        "directions": {"LOF": 7, "UNCERTAIN": 1},
    },
}

EXPECTED_FIGURES = [
    "calibration_roc_pr.png",
    "calibration_scores.png",
    "shortlist_heatmap.png",
    "top_variant_tracks.png",
    "retina_calibration_roc_pr.png",
    "retina_shortlist_heatmap.png",
]

ERRORS: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"[PASS] {msg}")
    else:
        print(f"[FAIL] {msg}")
        ERRORS.append(msg)


def check_domain(name: str, spec: dict) -> None:
    folder = DATA / name
    print(f"\n== {name} ==")
    cal = pd.read_csv(folder / "calibration_variants.csv")
    screen = pd.read_csv(folder / "vus_screen_variants.csv")
    scan = pd.read_csv(folder / "vus_atlas_ranked_annotated.csv")
    short = pd.read_csv(folder / "vus_shortlist.csv")
    final = pd.read_csv(folder / "vus_final_ranked.csv")
    scored = pd.read_csv(folder / "calibration_scored.csv")
    metrics = pd.read_csv(folder / "calibration_metrics.csv")
    lit = pd.read_csv(folder / "variant_literature_checks.csv")

    check(len(cal) == spec["cal"], f"{name}: calibration variants = {spec['cal']} (found {len(cal)})")
    counts = cal["clinvar_class"].value_counts().to_dict()
    check(counts.get("PLP", 0) == spec["pos"] and counts.get("BLB", 0) == spec["neg"],
          f"{name}: calibration classes PLP={spec['pos']}, BLB={spec['neg']} (found {counts})")
    check(len(screen) == spec["screen"], f"{name}: VUS screen = {spec['screen']} (found {len(screen)})")
    check(len(scan) == spec["scan"], f"{name}: Atlas-ranked annotated VUS = {spec['scan']} (found {len(scan)})")
    check(len(short) == spec["shortlist"] and len(final) == spec["shortlist"],
          f"{name}: shortlist = {spec['shortlist']} (found {len(short)} / {len(final)})")
    check(len(lit) == spec["shortlist"], f"{name}: literature check rows = {spec['shortlist']} (found {len(lit)})")

    check(set(final["clinvar_class"]) == {"VUS"}, f"{name}: all shortlisted variants are ClinVar VUS")
    check(set(final["clinvar_significance"].astype(str)) == {"Uncertain significance"},
          f"{name}: ClinVar significance text is Uncertain significance")
    check((final["pubmed_variant_count"] == 0).all(),
          f"{name}: all exact PubMed counts are 0")
    check(int((~final["gnomad_found"].astype(bool)).sum()) == spec["absent"],
          f"{name}: gnomAD-absent shortlist = {spec['absent']}")
    check(float(final["gnomad_af_max"].max()) <= spec["max_af"] + 1e-12,
          f"{name}: max gnomAD AF <= {spec['max_af']:.3e}")
    check((final["gnomad_af_max"] < 1e-4).all(), f"{name}: all shortlist AF < 1e-4")
    check(final["gene"].value_counts().max() <= 2, f"{name}: at most 2 shortlisted variants per gene")
    check(final["direction_class"].value_counts().to_dict() == spec["directions"],
          f"{name}: direction classes = {spec['directions']}")
    check(set(final["final_rank"].astype(int)) == set(range(1, spec["shortlist"] + 1)),
          f"{name}: final ranks are 1..{spec['shortlist']}")

    y = (scored["clinvar_class"] == "PLP").astype(int).to_numpy()
    for metric_name, col in spec["prob_map"].items():
        row = metrics.loc[metrics["metric"] == metric_name]
        if len(row) != 1:
            check(False, f"{name}: metric row {metric_name} exists")
            continue
        recomputed = float(roc_auc_score(y, scored[col].astype(float)))
        stored = float(row.iloc[0]["auroc"])
        check(abs(recomputed - stored) < 1e-6,
              f"{name}: {metric_name} AUROC recomputes from saved scores ({recomputed:.3f} vs {stored:.3f})")
    avi_row = metrics.loc[metrics["metric"] == "atlas_avi_phred"]
    recomputed_avi = float(roc_auc_score(y, scored["avi_phred"].astype(float)))
    check(len(avi_row) == 1 and abs(recomputed_avi - float(avi_row.iloc[0]["auroc"])) < 1e-6,
          f"{name}: Atlas AVI Phred AUROC recomputes from saved scores ({recomputed_avi:.3f})")


def main() -> int:
    print("== Snapshot files ==")
    csv_files = sorted(DATA.rglob("*.csv"))
    json_files = sorted(DATA.rglob("*.json"))
    check(len(csv_files) == 34, f"CSV file count = 34 (found {len(csv_files)})")
    check(len(json_files) == 865, f"JSON file count = 865 (found {len(json_files)})")
    bad_csv = []
    for path in csv_files:
        try:
            df = pd.read_csv(path)
            if any(str(c).startswith("Unnamed") for c in df.columns):
                bad_csv.append(path.name)
        except Exception:
            bad_csv.append(path.name)
    check(not bad_csv, f"all CSVs parse without duplicate/unnamed headers (bad: {bad_csv[:3]})")
    bad_json = []
    for path in json_files:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            bad_json.append(path.name)
    check(not bad_json, f"all JSON files parse (bad: {bad_json[:3]})")

    check((DATA / "README.md").exists(), "data/README.md exists")
    check("v1.0.1" in (DATA / "README.md").read_text(encoding="utf-8"),
          "data/README.md states version v1.0.1")

    for name, spec in DOMAINS.items():
        check_domain(name, spec)

    print("\n== Figures and metadata ==")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for fig in EXPECTED_FIGURES:
        path = ROOT / "figures" / fig
        check(path.exists() and path.stat().st_size > 10_000, f"figure exists and is non-empty: figures/{fig}")
        check(f"figures/{fig}" in readme, f"README references figures/{fig}")
    check("10.5281/zenodo.25263009" in readme, "README has the Zenodo DOI")
    check("v1.0.1" in readme, "README states version v1.0.1")
    check("10.5281/zenodo.25263009" in citation, "CITATION.cff has the Zenodo DOI")
    check('version: "1.0.1"' in citation, "CITATION.cff states version 1.0.1")

    print("\n== Credential scan ==")
    pattern = re.compile(r"AIzaSy[0-9A-Za-z_-]{30,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|Bearer [A-Za-z0-9._-]{20,}")
    text_ext = {".md", ".py", ".txt", ".cff", ".json", ".csv", ".yml", ".yaml", ".cfg", ".toml", ""}
    hits = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.suffix.lower() not in text_ext or path.name == ".gitignore":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if pattern.search(text):
            hits.append(str(path.relative_to(ROOT)))
    check(not hits, f"no key-like strings in repository text files (hits: {hits[:3]})")

    print("\n== Summary ==")
    if ERRORS:
        print(f"FAILED: {len(ERRORS)} check(s) did not pass.")
        for e in ERRORS:
            print(" -", e)
        return 1
    print("All snapshot checks passed. This verifies the shipped tables and figures offline.")
    print("A full live rerun needs network access and ALPHA_GENOME_API_KEY (see README section 8).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
