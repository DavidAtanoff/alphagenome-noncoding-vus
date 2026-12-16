"""Non-splicing regulatory MPRA benchmark for AlphaGenome v2.

Data: Kircher et al. 2019 (Nat Commun 10:3583) saturation mutagenesis of 21
disease-associated promoter and enhancer elements, variant-level log2
expression effects (Coefficient) and p-values (public kircherlab GitHub
processed table, GRCh38 release).

Design: fixed-seed subset of 200 SNVs (50 strong-effect and 50 neutral variants
in HepG2/liver elements, and 50 + 50 in non-liver elements). Strong effect is
defined as p < 1e-5 and |Coefficient| >= 0.1; neutral as p > 0.1 and
|Coefficient| < 0.05. Live AlphaGenome v2 scores are computed in heart cardiac
myocyte, retina and hepatocyte conditions for RNA_SEQ, RNA_SEQ_ACTIVE, ATAC,
CHIP_HISTONE, CAGE, DNASE and splice scorers. A 40-variant subset is also
scored with SC_GENE_EXPRESSION_DENOISED using the prepared heart and retina
single-cell references.

Outputs (results/v2/):
  mpra_v2_subset.csv
  mpra_v2_scores.csv
  mpra_v2_pivot.csv
  mpra_v2_metrics.csv
  mpra_v2_comparisons.csv
  mpra_v2_cell_conditioning_summary.csv
  mpra_v2_summary.json
  figures_v2/fig8_mpra_v2.png

Usage:
  python -m src.v2.mpra_v2 --build
  python -m src.v2.mpra_v2 --score --workers 3
  python -m src.v2.mpra_v2 --cell-cond --workers 2
  python -m src.v2.mpra_v2 --analyze
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    CONTROL_CONDITION, DISEASE_CONDITIONS, V2_CACHE, V2_FIGURES, V2_RESULTS,
    api_key_present, get_api_key, load_json, save_csv, save_json, slug, throttle,
)

MPRA_DIR = V2_CACHE / "mpra"
AG2_DIR = V2_CACHE / "ag2_mpra"
CELL_DIR = V2_CACHE / "ag2_mpra_cell"
for _p in (MPRA_DIR, AG2_DIR, CELL_DIR):
    _p.mkdir(parents=True, exist_ok=True)
SOURCE_URL = "https://raw.githubusercontent.com/kircherlab/MPRA_SaturationMutagenesis/master/data/elements.tsv.gz"
RNG_SEED = 20261216
N_PER_STRATUM = 50

HEART = (DISEASE_CONDITIONS["domain1"][0], "heart_cardiomyocyte")
RETINA = (DISEASE_CONDITIONS["domain2"][0], "retina")
HEPATOCYTE = (CONTROL_CONDITION[0], "hepatocyte")
CONDITIONS = [HEART, RETINA, HEPATOCYTE]
AG2_SCORER_KEYS = [
    "RNA_SEQ", "RNA_SEQ_ACTIVE", "ATAC", "CHIP_HISTONE", "CAGE", "DNASE",
    "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS",
]

# Element metadata from the Kircher et al. 2019 public portal tables.
ELEMENT_INFO: dict[str, dict[str, Any]] = {
    "F9": {"type": "promoter", "cell_line": "HepG2", "liver": True, "target_gene": "F9"},
    "FOXE1": {"type": "promoter", "cell_line": "HeLa", "liver": False, "target_gene": "FOXE1"},
    "GP1BA": {"type": "promoter", "cell_line": "HEL 92.1.7", "liver": False, "target_gene": "GP1BB"},
    "HBB": {"type": "promoter", "cell_line": "HEL 92.1.7", "liver": False, "target_gene": "HBB"},
    "HBG1": {"type": "promoter", "cell_line": "HEL 92.1.7", "liver": False, "target_gene": "HBG1"},
    "HNF4A": {"type": "promoter", "cell_line": "HEK293T", "liver": False, "target_gene": "HNF4A"},
    "LDLR": {"type": "promoter", "cell_line": "HepG2", "liver": True, "target_gene": "LDLR"},
    "LDLR.2": {"type": "promoter", "cell_line": "HepG2", "liver": True, "target_gene": "LDLR"},
    "MSMB": {"type": "promoter", "cell_line": "HEK293T", "liver": False, "target_gene": "MSMB"},
    "PKLR-24h": {"type": "promoter", "cell_line": "K562", "liver": False, "target_gene": "PKLR"},
    "PKLR-48h": {"type": "promoter", "cell_line": "K562", "liver": False, "target_gene": "PKLR"},
    "TERT-GAa": {"type": "promoter", "cell_line": "HEK293T/SF7996", "liver": False, "target_gene": "TERT"},
    "TERT-GBM": {"type": "promoter", "cell_line": "HEK293T/SF7996", "liver": False, "target_gene": "TERT"},
    "TERT-GSc": {"type": "promoter", "cell_line": "HEK293T/SF7996", "liver": False, "target_gene": "TERT"},
    "TERT-HEK": {"type": "promoter", "cell_line": "HEK293T/SF7996", "liver": False, "target_gene": "TERT"},
    "BCL11A": {"type": "enhancer", "cell_line": "HEL 92.1.7", "liver": False, "target_gene": "BCL11A"},
    "IRF4": {"type": "enhancer", "cell_line": "SK-MEL-28", "liver": False, "target_gene": "IRF4"},
    "IRF6": {"type": "enhancer", "cell_line": "HaCaT", "liver": False, "target_gene": "IRF6"},
    "MYCrs11986220": {"type": "enhancer", "cell_line": "LNCaP", "liver": False, "target_gene": "MYC"},
    "MYCrs6983267": {"type": "enhancer", "cell_line": "HEK293T", "liver": False, "target_gene": "MYC"},
    "RET": {"type": "enhancer", "cell_line": "Neuro-2a", "liver": False, "target_gene": "RET"},
    "SORT1": {"type": "enhancer", "cell_line": "HepG2", "liver": True, "target_gene": "SORT1"},
    "SORT1-flip": {"type": "enhancer", "cell_line": "HepG2", "liver": True, "target_gene": "SORT1"},
    "SORT1.2": {"type": "enhancer", "cell_line": "HepG2", "liver": True, "target_gene": "SORT1"},
    "TCF7L2": {"type": "enhancer", "cell_line": "MIN6", "liver": False, "target_gene": "TCF7L2"},
    "UC88": {"type": "enhancer", "cell_line": "Neuro-2a", "liver": False, "target_gene": ""},
    "ZFAND3": {"type": "enhancer", "cell_line": "MIN6", "liver": False, "target_gene": "ZFAND3"},
    "ZRSh-13": {"type": "enhancer", "cell_line": "NIH/3T3", "liver": False, "target_gene": ""},
    "ZRSh-13h2": {"type": "enhancer", "cell_line": "NIH/3T3", "liver": False, "target_gene": ""},
}

FEATURES = [
    "rna_lfc_max_abs", "rna_active_max_abs", "atac_max_abs", "chip_histone_max_abs",
    "cage_max_abs", "dnase_max_abs", "regulatory_max_abs", "splice_max_abs", "any_track_max_abs",
    "target_rna_lfc_max_abs", "target_regulatory_max_abs", "target_any_track_max_abs",
]


def _ensure_inputs() -> Path:
    import requests
    p = MPRA_DIR / "elements.tsv.gz"
    if p.exists() and p.stat().st_size > 0:
        return p
    r = requests.get(SOURCE_URL, timeout=120, headers={"User-Agent": "Freebuff-Research-v2/1.0"})
    r.raise_for_status()
    p.write_bytes(r.content)
    print(f"[mpra] downloaded elements.tsv.gz ({len(r.content)} bytes)", flush=True)
    return p


def build_subset() -> pd.DataFrame:
    p = _ensure_inputs()
    df = pd.read_csv(p, sep="\t", compression="gzip", dtype={"Chrom": str}, low_memory=False)
    df = df[df["Release"].astype(str) == "GRCh38"].copy()
    df["Chrom"] = df["Chrom"].astype(str).str.replace("chr", "", regex=False).str.strip()
    df["Pos"] = pd.to_numeric(df["Pos"], errors="coerce")
    df = df[df["Pos"].notna()].copy()
    df["Pos"] = df["Pos"].astype(int)
    for c in ("Ref", "Alt"):
        df[c] = df[c].astype(str).str.upper().str.strip()
    df = df[df["Ref"].str.len().eq(1) & df["Alt"].str.len().eq(1) & df["Ref"].isin(list("ACGT")) & df["Alt"].isin(list("ACGT"))].copy()
    df["Coefficient"] = pd.to_numeric(df["Coefficient"], errors="coerce")
    df["pValue"] = pd.to_numeric(df["pValue"], errors="coerce")
    df = df[df["Coefficient"].notna() & df["pValue"].notna()].copy()
    df = df.drop_duplicates(["Element", "Chrom", "Pos", "Ref", "Alt"])
    df["chrom"] = "chr" + df["Chrom"]
    df["pos"] = df["Pos"]
    df["ref"] = df["Ref"]
    df["alt"] = df["Alt"]
    df["variant_key"] = [slug(c, int(q), r, a) for c, q, r, a in zip(df["chrom"], df["pos"], df["ref"], df["alt"])]
    df["variant_id"] = df["chrom"] + ":" + df["pos"].astype(str) + ":" + df["ref"] + ">" + df["alt"]
    df["element_type"] = df["Element"].map(lambda e: ELEMENT_INFO.get(e, {}).get("type", ""))
    df["cell_line"] = df["Element"].map(lambda e: ELEMENT_INFO.get(e, {}).get("cell_line", ""))
    df["is_liver_element"] = df["Element"].map(lambda e: bool(ELEMENT_INFO.get(e, {}).get("liver", False)))
    df["target_gene"] = df["Element"].map(lambda e: ELEMENT_INFO.get(e, {}).get("target_gene", ""))
    df["abs_coefficient"] = df["Coefficient"].abs()
    strong_mask = (df["pValue"] < 1e-5) & (df["abs_coefficient"] >= 0.1)
    neutral_mask = (df["pValue"] > 0.1) & (df["abs_coefficient"] < 0.05)
    df["effect_class"] = np.where(strong_mask, "strong", np.where(neutral_mask, "neutral", "other"))
    df = df[df["effect_class"].isin(["strong", "neutral"])].copy()
    frames = []
    for liver in (True, False):
        for cls in ("strong", "neutral"):
            sub = df[(df["is_liver_element"] == liver) & (df["effect_class"] == cls)].sort_values(
                ["Element", "chrom", "pos", "ref", "alt"]
            )
            take = min(N_PER_STRATUM, len(sub))
            samp = sub.sample(n=take, random_state=RNG_SEED + (10 if liver else 0) + (1 if cls == "strong" else 2))
            frames.append(samp)
    subset = pd.concat(frames, ignore_index=True).sort_values(["Element", "pos"]).reset_index(drop=True)
    subset["selection_stratum"] = np.where(subset["is_liver_element"], "liver", "nonliver") + "_" + subset["effect_class"]
    # A few identical SNVs occur in two overlapping elements (e.g. SORT1 and SORT1-flip).
    # Keep one row per unique SNV and top up the affected stratum with a fixed-seed
    # replacement so the final subset has 200 unique variants (50 per stratum).
    subset = subset.drop_duplicates("variant_key", keep="first").reset_index(drop=True)
    df["selection_stratum"] = np.where(df["is_liver_element"], "liver", "nonliver") + "_" + df["effect_class"]
    for si, stratum in enumerate(["liver_strong", "liver_neutral", "nonliver_strong", "nonliver_neutral"]):
        have = int((subset["selection_stratum"] == stratum).sum())
        need = N_PER_STRATUM - have
        if need <= 0:
            continue
        pool = df[df["selection_stratum"] == stratum].sort_values(["Element", "chrom", "pos", "ref", "alt"])
        pool = pool[~pool["variant_key"].isin(set(subset["variant_key"]))].drop_duplicates("variant_key")
        if len(pool) < need:
            raise RuntimeError(f"Not enough unique variants to top up {stratum}: need {need}, have {len(pool)}")
        add = pool.sample(n=need, random_state=RNG_SEED + 100 + si)
        subset = pd.concat([subset, add], ignore_index=True)
    subset = subset.sort_values(["Element", "pos"]).reset_index(drop=True)
    keep = [
        "variant_key", "variant_id", "Element", "element_type", "cell_line", "is_liver_element", "target_gene",
        "chrom", "pos", "ref", "alt", "Coefficient", "abs_coefficient", "pValue", "Barcodes", "DNA", "RNA",
        "effect_class", "selection_stratum",
    ]
    subset = subset[[c for c in keep if c in subset.columns]]
    save_csv(V2_RESULTS / "mpra_v2_subset.csv", subset)
    info = {
        "source": SOURCE_URL,
        "source_citation": "Kircher et al. Nat Commun 2019;10:3583 (doi:10.1038/s41467-019-11526-w)",
        "n_all_grch38_snv": int(len(df)),
        "n_subset": int(len(subset)),
        "subset_pos": int((subset["effect_class"] == "strong").sum()),
        "subset_neg": int((subset["effect_class"] == "neutral").sum()),
        "strata": subset["selection_stratum"].value_counts().to_dict(),
        "n_elements": int(subset["Element"].nunique()),
        "n_liver_elements": int(subset.loc[subset["is_liver_element"], "Element"].nunique()),
        "label_definition": "strong = p<1e-5 and |Coefficient|>=0.1; neutral = p>0.1 and |Coefficient|<0.05",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json(V2_RESULTS / "mpra_v2_subset_summary.json", info)
    print(f"[mpra] built subset: {len(subset)} variants ({info['subset_pos']} strong, {info['subset_neg']} neutral), strata={info['strata']}", flush=True)
    return subset


def _summarize_mpra(tidy: pd.DataFrame, target_gene: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_score_rows": int(len(tidy)), "ag2_error": "",
        "rna_lfc_max_abs": None, "rna_active_max_abs": None, "atac_max_abs": None,
        "chip_histone_max_abs": None, "cage_max_abs": None, "dnase_max_abs": None,
        "splice_max_abs": None, "regulatory_max_abs": None, "any_track_max_abs": None,
        "target_rna_lfc_max_abs": None, "target_regulatory_max_abs": None, "target_any_track_max_abs": None,
    }
    if tidy.empty:
        out["ag2_error"] = "empty_tidy"
        return out
    df = tidy.copy()
    for c in ("gene_name", "variant_scorer", "output_type"):
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].astype(str)
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")
    df["_abs"] = df["raw_score"].abs()
    ot = df["output_type"].str.upper()
    vs = df["variant_scorer"]

    def mx(mask) -> float | None:
        sub = df.loc[mask, "_abs"]
        return float(sub.max()) if sub.notna().any() else None

    rna = mx(((vs.str.contains("GeneMaskLFCScorer", na=False)) & (ot == "RNA_SEQ")) | (ot == "RNA_SEQ"))
    rna_act = mx((vs.str.contains("GeneMaskActiveScorer", na=False)) & (ot == "RNA_SEQ"))
    atac = mx(ot.str.contains("ATAC", na=False) | vs.str.contains("ATAC", case=False, na=False))
    chip = mx(ot.str.contains("CHIP_HISTONE", na=False) | vs.str.contains("CHIP_HISTONE", case=False, na=False))
    cage = mx(ot.str.contains("CAGE", na=False))
    dnase = mx(ot.str.contains("DNASE", na=False))
    splice = mx(ot.isin(["SPLICE_JUNCTIONS", "SPLICE_SITE_USAGE", "SPLICE_SITES"]) | vs.str.contains("Splice", case=False, na=False))
    reg_vals = [v for v in (rna, rna_act, atac, chip, cage, dnase) if v is not None]
    out.update({
        "rna_lfc_max_abs": rna, "rna_active_max_abs": rna_act, "atac_max_abs": atac,
        "chip_histone_max_abs": chip, "cage_max_abs": cage, "dnase_max_abs": dnase,
        "splice_max_abs": splice, "regulatory_max_abs": max(reg_vals) if reg_vals else None,
        "any_track_max_abs": float(df["_abs"].max()) if df["_abs"].notna().any() else None,
    })
    tg = str(target_gene or "").upper()
    if tg:
        t = df[df["gene_name"].str.upper() == tg]
        if len(t):
            trna = t.loc[((t["variant_scorer"].str.contains("GeneMaskLFCScorer", na=False)) & (t["output_type"].str.upper() == "RNA_SEQ")) | (t["output_type"].str.upper() == "RNA_SEQ"), "_abs"]
            tout = t["_abs"]
            out["target_rna_lfc_max_abs"] = float(trna.max()) if trna.notna().any() else None
            out["target_any_track_max_abs"] = float(tout.max()) if tout.notna().any() else None
            t_ot = t["output_type"].str.upper()
            t_vs = t["variant_scorer"]
            treg = t.loc[
                t_ot.str.contains("ATAC|CHIP_HISTONE|CAGE|DNASE|RNA_SEQ", na=False, regex=True)
                | t_vs.str.contains("ATAC|CHIP_HISTONE|GeneMask", case=False, na=False, regex=True),
                "_abs",
            ]
            out["target_regulatory_max_abs"] = float(treg.max()) if treg.notna().any() else None
    return out


def _cond_paths(vkey: str, cond_slug: str) -> tuple[Path, Path]:
    return AG2_DIR / f"{vkey}__{cond_slug}.csv.gz", AG2_DIR / f"{vkey}__{cond_slug}.summary.json"


def _score_one(client: Any, rec: dict[str, Any], condition: str, cond_slug: str, force: bool = False) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    chrom = str(rec["chrom"])
    if not chrom.startswith("chr"):
        chrom = "chr" + chrom
    pos = int(rec["pos"])
    ref, alt = str(rec["ref"]).upper(), str(rec["alt"]).upper()
    vkey = slug(chrom, pos, ref, alt)
    tpath, spath = _cond_paths(vkey, cond_slug)
    cached = load_json(spath)
    if cached is not None and not force:
        return cached
    tidy = pd.DataFrame()
    last_exc = None
    if tpath.exists() and not force:
        try:
            tidy = pd.read_csv(tpath)
        except Exception:
            tidy = pd.DataFrame()
    if tidy.empty:
        v = genome.Variant(chromosome=chrom, position=pos, reference_bases=ref, alternate_bases=alt)
        interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
        scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in AG2_SCORER_KEYS]
        for attempt in range(5):
            try:
                throttle("ag2", 0.35)
                scores = client.score_variant(interval=interval, variant=v, variant_scorers=scorers, condition=condition)
                tidy = variant_scorers.tidy_scores(scores)
                tidy.to_csv(tpath, index=False, compression="gzip")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                wait = min(30.0 * (2 ** attempt), 240.0) if any(
                    k in msg for k in ("429", "503", "rate", "quota", "resource_exhausted", "unavailable", "deadline")
                ) else min(4.0 * (2 ** attempt), 60.0)
                print(f"[mpra-ag2] retry {attempt + 1}/5 in {wait:.0f}s ({type(exc).__name__})", flush=True)
                time.sleep(wait)
    out = _summarize_mpra(tidy, rec.get("target_gene", ""))
    out.update({
        "variant_key": vkey, "variant_id": rec.get("variant_id", ""), "Element": rec.get("Element", ""),
        "chrom": chrom, "pos": pos, "ref": ref, "alt": alt, "condition": condition,
        "condition_label": cond_slug, "target_gene": rec.get("target_gene", ""),
    })
    if last_exc is not None:
        out["ag2_error"] = f"{type(last_exc).__name__}: {str(last_exc)[:200]}"
    save_json(spath, out)
    return out


def score_subset(workers: int = 3, force: bool = False) -> pd.DataFrame:
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AlphaGenome v2 scoring.")
    from alphagenome.models.v2 import dna_client

    subset = pd.read_csv(V2_RESULTS / "mpra_v2_subset.csv", low_memory=False)
    client = dna_client.create(get_api_key(), timeout=240)
    tasks = []
    for rec in subset.to_dict("records"):
        for cond, cond_slug in CONDITIONS:
            tasks.append((rec, cond, cond_slug))

    def run(t):
        rec, cond, cond_slug = t
        try:
            return _score_one(client, rec, cond, cond_slug, force=force)
        except Exception as exc:
            return {
                "variant_key": t[0].get("variant_key", ""), "variant_id": t[0].get("variant_id", ""),
                "Element": t[0].get("Element", ""), "chrom": t[0].get("chrom", ""), "pos": t[0].get("pos"),
                "ref": t[0].get("ref", ""), "alt": t[0].get("alt", ""), "condition": cond,
                "condition_label": cond_slug, "target_gene": t[0].get("target_gene", ""),
                "ag2_error": f"{type(exc).__name__}: {str(exc)[:200]}",
            }

    rows: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run, t) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            rows.append(fut.result())
            if i % 20 == 0 or i == len(futs):
                print(f"[mpra-ag2] {i}/{len(futs)}", flush=True)
    summary = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "mpra_v2_scores.csv", summary)
    # Pivot per variant-condition into one row per variant.
    pivot_rows: list[dict[str, Any]] = []
    for vk, g in summary.groupby("variant_key", dropna=False):
        rec: dict[str, Any] = {"variant_key": vk}
        base = subset[subset["variant_key"] == vk]
        if len(base):
            b = base.iloc[0]
            for c in ("variant_id", "Element", "element_type", "cell_line", "is_liver_element", "target_gene",
                      "chrom", "pos", "ref", "alt", "Coefficient", "abs_coefficient", "pValue", "effect_class",
                      "selection_stratum"):
                rec[c] = b.get(c)
        for _cond, slug_ in CONDITIONS:
            sub = g[g["condition_label"] == slug_]
            if len(sub):
                r = sub.iloc[0]
                for f in FEATURES + ["ag2_error"]:
                    rec[f"{slug_}_{f}"] = r.get(f)
            else:
                for f in FEATURES:
                    rec[f"{slug_}_{f}"] = None
                rec[f"{slug_}_ag2_error"] = "missing_condition"
        pivot_rows.append(rec)
    pivot = pd.DataFrame(pivot_rows)
    save_csv(V2_RESULTS / "mpra_v2_pivot.csv", pivot)
    print(f"[mpra-ag2] rows={len(summary)} variants={len(pivot)} errors={int((summary.get('ag2_error', pd.Series(dtype=str)).fillna('') != '').sum())}", flush=True)
    return summary


def _cell_summarize(tidy: pd.DataFrame, target_gene: str) -> dict[str, Any]:
    out = {"n_score_rows": int(len(tidy)), "ag2_error": "", "cell_any_max_abs": None,
           "cell_target_max_abs": None, "cell_n_genes": 0}
    if tidy.empty:
        out["ag2_error"] = "empty_tidy"
        return out
    df = tidy.copy()
    for c in ("gene_name", "variant_scorer", "output_type"):
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].astype(str)
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")
    df["_abs"] = df["raw_score"].abs()
    out["cell_n_genes"] = int(df["gene_name"].nunique())
    out["cell_any_max_abs"] = float(df["_abs"].max()) if df["_abs"].notna().any() else None
    tg = str(target_gene or "").upper()
    if tg:
        t = df[df["gene_name"].str.upper() == tg]["_abs"]
        if t.notna().any():
            out["cell_target_max_abs"] = float(t.max())
    return out


def score_cell_conditioning(workers: int = 2, n_per_stratum: int = 10) -> pd.DataFrame:
    """Score a 40-variant subset with SC_GENE_EXPRESSION_DENOISED in heart and retina."""
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live cell-conditioning scoring.")
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers
    from .cell_conditioning_v2 import _load_condition

    subset = pd.read_csv(V2_RESULTS / "mpra_v2_subset.csv", low_memory=False)
    picks = []
    for stratum, g in subset.sort_values(["Element", "pos"]).groupby("selection_stratum"):
        picks.append(g.sample(n=min(n_per_stratum, len(g)), random_state=RNG_SEED + 31))
    sub = pd.concat(picks, ignore_index=True).sort_values(["Element", "pos"]).reset_index(drop=True)
    save_csv(V2_RESULTS / "mpra_v2_cell_subset.csv", sub)
    client = dna_client.create(get_api_key(), timeout=240)
    scorer = [variant_scorers.RECOMMENDED_VARIANT_SCORERS["SC_GENE_EXPRESSION_DENOISED"]]
    tasks = []
    for rec in sub.to_dict("records"):
        for cond in ("heart_cardiomyocyte", "retina_photoreceptor"):
            tasks.append((rec, cond))

    def run(t):
        rec, cond = t
        chrom = str(rec["chrom"])
        if not chrom.startswith("chr"):
            chrom = "chr" + chrom
        vkey = slug(chrom, int(rec["pos"]), str(rec["ref"]), str(rec["alt"]))
        cpath = CELL_DIR / f"{vkey}__{cond}.summary.json"
        cached = load_json(cpath)
        if cached is not None:
            return cached
        adata = _load_condition(cond)
        v = genome.Variant(chromosome=chrom, position=int(rec["pos"]),
                           reference_bases=str(rec["ref"]), alternate_bases=str(rec["alt"]))
        interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
        tidy = pd.DataFrame()
        last_exc = None
        for attempt in range(5):
            try:
                throttle("ag2", 0.35)
                scores = client.score_variant(interval=interval, variant=v, variant_scorers=scorer,
                                              cell_conditioning=adata, cell_condition_name=cond)
                tidy = variant_scorers.tidy_scores(scores)
                tidy.to_csv(CELL_DIR / f"{vkey}__{cond}.csv.gz", index=False, compression="gzip")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                wait = min(30.0 * (2 ** attempt), 240.0) if any(
                    k in msg for k in ("429", "503", "rate", "quota", "resource_exhausted", "unavailable", "deadline")
                ) else min(4.0 * (2 ** attempt), 60.0)
                print(f"[mpra-cell] retry {attempt + 1}/5 in {wait:.0f}s ({type(exc).__name__})", flush=True)
                time.sleep(wait)
        out = _cell_summarize(tidy, rec.get("target_gene", ""))
        out.update({
            "variant_key": vkey, "Element": rec.get("Element", ""), "chrom": chrom,
            "pos": int(rec["pos"]), "ref": str(rec["ref"]), "alt": str(rec["alt"]),
            "target_gene": rec.get("target_gene", ""), "effect_class": rec.get("effect_class", ""),
            "is_liver_element": bool(rec.get("is_liver_element", False)),
            "selection_stratum": rec.get("selection_stratum", ""), "condition": cond,
        })
        if last_exc is not None:
            out["ag2_error"] = f"{type(last_exc).__name__}: {str(last_exc)[:200]}"
        save_json(cpath, out)
        return out

    rows: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run, t) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            rows.append(fut.result())
            if i % 10 == 0 or i == len(futs):
                print(f"[mpra-cell] {i}/{len(futs)}", flush=True)
    summ = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "mpra_v2_cell_conditioning_summary.csv", summ)
    print(f"[mpra-cell] rows={len(summ)} errors={int((summ.get('ag2_error', pd.Series(dtype=str)).fillna('') != '').sum())}", flush=True)
    return summ


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _auroc(y: np.ndarray, x: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    mask = np.isfinite(x) & np.isfinite(y)
    y, x = y[mask], x[mask]
    if len(y) < 4 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, x))


def _pr_auc(y: np.ndarray, x: np.ndarray) -> float | None:
    from sklearn.metrics import average_precision_score
    mask = np.isfinite(x) & np.isfinite(y)
    y, x = y[mask], x[mask]
    if len(y) < 4 or len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, x))


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    from scipy.stats import spearmanr
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 4:
        return None, None
    r, p = spearmanr(x[mask], y[mask])
    return (float(r), float(p))


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (fast for bootstrap loops)."""
    from scipy.stats import rankdata
    pos = y == 1
    n1 = int(pos.sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _paired_delta_auroc(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, n_boot: int = 500, seed: int = RNG_SEED) -> dict[str, Any]:
    mask = np.isfinite(y) & np.isfinite(s1) & np.isfinite(s2)
    y, a, b = y[mask].astype(int), s1[mask], s2[mask]
    out: dict[str, Any] = {"n": int(len(y)), "delta_auroc": None, "ci_lo": None, "ci_hi": None, "p_two_sided": None}
    if len(y) < 8 or len(np.unique(y)) < 2:
        return out
    d = float(_fast_auc(y, a) - _fast_auc(y, b))
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        pi = rng.choice(pos, len(pos), replace=True)
        ni = rng.choice(neg, len(neg), replace=True)
        idx = np.concatenate([pi, ni])
        yy = np.concatenate([np.ones(len(pi), dtype=int), np.zeros(len(ni), dtype=int)])
        try:
            vals.append(float(_fast_auc(yy, a[idx]) - _fast_auc(yy, b[idx])))
        except Exception:
            pass
    out["delta_auroc"] = d
    if vals:
        arr = np.asarray(vals)
        out["ci_lo"], out["ci_hi"] = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        out["p_two_sided"] = float(2 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
    return out


def analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    pivot = pd.read_csv(V2_RESULTS / "mpra_v2_pivot.csv", low_memory=False)
    pivot["y"] = (pivot["effect_class"] == "strong").astype(int)
    pivot["abs_coefficient"] = pd.to_numeric(pivot["abs_coefficient"], errors="coerce")
    pivot["pValue"] = pd.to_numeric(pivot["pValue"], errors="coerce")
    HEART_COL, RETINA_COL, HEP_COL = "heart_cardiomyocyte", "retina", "hepatocyte"

    # Within-condition z normalization across the 200-variant subset.
    for cond in (HEART_COL, RETINA_COL, HEP_COL):
        for f in FEATURES:
            col = f"{cond}_{f}"
            if col in pivot.columns:
                v = pd.to_numeric(pivot[col], errors="coerce")
                mu, sd = v.mean(), v.std(ddof=0)
                pivot[f"{col}__z"] = (v - mu) / sd if np.isfinite(sd) and sd > 0 else np.nan
    # Disease representation: max across heart and retina within-condition z (or raw).
    for f in FEATURES:
        raw_vals = []
        z_vals = []
        for cond in (HEART_COL, RETINA_COL):
            col = f"{cond}_{f}"
            raw_vals.append(pd.to_numeric(pivot[col], errors="coerce") if col in pivot else pd.Series(np.nan, index=pivot.index))
            z_col = f"{col}__z"
            z_vals.append(pd.to_numeric(pivot[z_col], errors="coerce") if z_col in pivot else pd.Series(np.nan, index=pivot.index))
        raw_max = pd.concat(raw_vals, axis=1).max(axis=1)
        z_max = pd.concat(z_vals, axis=1).max(axis=1)
        pivot[f"disease_{f}"] = raw_max
        pivot[f"disease_{f}__z"] = z_max
        if f"{f}_hepatocyte" in pivot.columns:
            pass
        # Disease minus hepatocyte deltas on raw and z scales.
        hcol = f"{HEP_COL}_{f}"
        hz = f"{hcol}__z"
        if hcol in pivot.columns:
            pivot[f"delta_{f}"] = raw_max - pd.to_numeric(pivot[hcol], errors="coerce")
        if hz in pivot.columns:
            pivot[f"delta_{f}__z"] = z_max - pd.to_numeric(pivot[hz], errors="coerce")

    sets = {
        "all_elements": pivot,
        "liver_HepG2_elements": pivot[pivot["is_liver_element"].astype(bool)],
        "nonliver_elements": pivot[~pivot["is_liver_element"].astype(bool)],
    }
    cond_prefixes = [(HEART_COL, HEART_COL), (RETINA_COL, RETINA_COL), (HEP_COL, HEP_COL),
                     ("disease_max", "disease"), ("disease_minus_hepatocyte", "delta")]
    metrics: list[dict[str, Any]] = []
    for set_name, sub in sets.items():
        y = sub["y"].to_numpy().astype(int)
        abs_coef = pd.to_numeric(sub["abs_coefficient"], errors="coerce").to_numpy(dtype=float)
        for label, prefix in cond_prefixes:
            for f in FEATURES:
                for norm in ("raw", "within_condition_z"):
                    col = f"{prefix}_{f}" if label not in ("disease_minus_hepatocyte",) else f"delta_{f}"
                    if norm == "within_condition_z":
                        col = col + "__z"
                    if col not in sub.columns:
                        continue
                    x = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
                    auroc = _auroc(y, x)
                    pr = _pr_auc(y, x)
                    rho, p = _spearman(x, abs_coef)
                    signed_rho, signed_p = _spearman(x, pd.to_numeric(sub["Coefficient"], errors="coerce").abs().to_numpy(dtype=float) * np.sign(pd.to_numeric(sub["Coefficient"], errors="coerce").to_numpy(dtype=float)))
                    metrics.append({
                        "analysis_set": set_name, "condition": label, "feature": f, "normalization": norm,
                        "column": col, "n": int(np.isfinite(x).sum()),
                        "n_pos": int(np.sum(y[np.isfinite(x)] == 1)), "n_neg": int(np.sum(y[np.isfinite(x)] == 0)),
                        "auroc": auroc, "pr_auc": pr,
                        "spearman_r_vs_abs_coef": rho, "spearman_p_vs_abs_coef": p,
                    })
    metrics_df = pd.DataFrame(metrics)
    save_csv(V2_RESULTS / "mpra_v2_metrics.csv", metrics_df)

    # Direct tissue-specificity comparisons: hepatocyte vs heart/retina, paired bootstrap on the same variants.
    comps: list[dict[str, Any]] = []
    for set_name, sub in sets.items():
        y = sub["y"].to_numpy().astype(int)
        for f in ("regulatory_max_abs", "rna_lfc_max_abs", "atac_max_abs", "chip_histone_max_abs", "any_track_max_abs"):
            h = pd.to_numeric(sub.get(f"{HEP_COL}_{f}"), errors="coerce").to_numpy(dtype=float)
            for dis_name, prefix in (("heart", HEART_COL), ("retina", RETINA_COL), ("disease", "disease")):
                d_col = f"disease_{f}" if dis_name == "disease" else f"{prefix}_{f}"
                d = pd.to_numeric(sub.get(d_col), errors="coerce").to_numpy(dtype=float)
                res = _paired_delta_auroc(y, h, d)
                res.update({"analysis_set": set_name, "feature": f, "contrast": f"hepatocyte_minus_{dis_name}",
                            "condition_a": "hepatocyte", "condition_b": dis_name})
                comps.append(res)
    comp_df = pd.DataFrame(comps)
    save_csv(V2_RESULTS / "mpra_v2_comparisons.csv", comp_df)

    # Cell-conditioned subset metrics (n=40).
    cell_metrics: list[dict[str, Any]] = []
    cell_path = V2_RESULTS / "mpra_v2_cell_conditioning_summary.csv"
    cell_summary: dict[str, Any] = {}
    if cell_path.exists():
        cell = pd.read_csv(cell_path)
        if "abs_coefficient" not in cell.columns:
            cell = cell.merge(pivot[["variant_key", "abs_coefficient"]].drop_duplicates("variant_key"),
                              on="variant_key", how="left")
        cell["y"] = (cell["effect_class"] == "strong").astype(int)
        for cond in ("heart_cardiomyocyte", "retina_photoreceptor"):
            for liver_flag in (None, True, False):
                sub = cell[cell["condition"] == cond]
                tag = "all"
                if liver_flag is not None:
                    sub = sub[sub["is_liver_element"].astype(bool) == liver_flag]
                    tag = "liver_elements" if liver_flag else "nonliver_elements"
                if len(sub) < 6:
                    continue
                y = sub["y"].to_numpy().astype(int)
                for feat in ("cell_any_max_abs", "cell_target_max_abs"):
                    x = pd.to_numeric(sub.get(feat), errors="coerce").to_numpy(dtype=float)
                    rho, p = _spearman(x, pd.to_numeric(sub.get("abs_coefficient"), errors="coerce").to_numpy(dtype=float))
                    cell_metrics.append({
                        "condition": cond, "analysis_set": tag, "feature": feat, "n": int(np.isfinite(x).sum()),
                        "n_pos": int(np.sum(y[np.isfinite(x)] == 1)), "n_neg": int(np.sum(y[np.isfinite(x)] == 0)),
                        "auroc": _auroc(y, x), "pr_auc": _pr_auc(y, x),
                        "spearman_r_vs_abs_coef": rho, "spearman_p_vs_abs_coef": p,
                    })
        cell_summary = {
            "n_variants": int(cell["variant_key"].nunique()),
            "n_rows": int(len(cell)),
            "n_errors": int((cell.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()),
            "metrics_file": "mpra_v2_cell_conditioning_metrics.csv",
            "notes": "SC_GENE_EXPRESSION_DENOISED cell-conditioned scoring on a 40-variant subset in heart and retina single-cell references only (no hepatocyte reference).",
        }
        save_csv(V2_RESULTS / "mpra_v2_cell_conditioning_metrics.csv", pd.DataFrame(cell_metrics))

    # Headline lookup from metrics.
    def pick(set_name: str, cond: str, feature: str, norm: str = "raw") -> dict[str, Any] | None:
        q = metrics_df[(metrics_df["analysis_set"] == set_name) & (metrics_df["condition"] == cond)
                       & (metrics_df["feature"] == feature) & (metrics_df["normalization"] == norm)]
        return q.iloc[0].to_dict() if len(q) else None

    meta = json.loads((V2_RESULTS / "mpra_v2_subset_summary.json").read_text(encoding="utf-8")) if (V2_RESULTS / "mpra_v2_subset_summary.json").exists() else {}
    headline = {
        "liver_hepatocyte_regulatory_raw": pick("liver_HepG2_elements", HEP_COL, "regulatory_max_abs", "raw"),
        "liver_heart_regulatory_raw": pick("liver_HepG2_elements", HEART_COL, "regulatory_max_abs", "raw"),
        "liver_retina_regulatory_raw": pick("liver_HepG2_elements", RETINA_COL, "regulatory_max_abs", "raw"),
        "liver_hepatocyte_regulatory_z": pick("liver_HepG2_elements", HEP_COL, "regulatory_max_abs", "within_condition_z"),
        "liver_heart_regulatory_z": pick("liver_HepG2_elements", HEART_COL, "regulatory_max_abs", "within_condition_z"),
        "nonliver_hepatocyte_regulatory_raw": pick("nonliver_elements", HEP_COL, "regulatory_max_abs", "raw"),
        "nonliver_heart_regulatory_raw": pick("nonliver_elements", HEART_COL, "regulatory_max_abs", "raw"),
        "all_hepatocyte_rna_raw": pick("all_elements", HEP_COL, "rna_lfc_max_abs", "raw"),
        "all_hepatocyte_regulatory_raw": pick("all_elements", HEP_COL, "regulatory_max_abs", "raw"),
        "all_hepatocyte_splice_raw": pick("all_elements", HEP_COL, "splice_max_abs", "raw"),
        "all_heart_regulatory_raw": pick("all_elements", HEART_COL, "regulatory_max_abs", "raw"),
        "all_retina_regulatory_raw": pick("all_elements", RETINA_COL, "regulatory_max_abs", "raw"),
        "all_disease_z_regulatory": pick("all_elements", "disease_max", "regulatory_max_abs", "within_condition_z"),
        "all_hepatocyte_z_regulatory": pick("all_elements", "hepatocyte", "regulatory_max_abs", "within_condition_z"),
        "liver_hepatocyte_atac_raw": pick("liver_HepG2_elements", HEP_COL, "atac_max_abs", "raw"),
        "liver_heart_atac_raw": pick("liver_HepG2_elements", HEART_COL, "atac_max_abs", "raw"),
        "liver_retina_atac_raw": pick("liver_HepG2_elements", RETINA_COL, "atac_max_abs", "raw"),
        "nonliver_hepatocyte_atac_raw": pick("nonliver_elements", HEP_COL, "atac_max_abs", "raw"),
        "nonliver_heart_atac_raw": pick("nonliver_elements", HEART_COL, "atac_max_abs", "raw"),
        "all_hepatocyte_atac_raw": pick("all_elements", HEP_COL, "atac_max_abs", "raw"),
        "all_hepatocyte_chip_raw": pick("all_elements", HEP_COL, "chip_histone_max_abs", "raw"),
        "all_hepatocyte_dnase_raw": pick("all_elements", HEP_COL, "dnase_max_abs", "raw"),
        "all_hepatocyte_cage_raw": pick("all_elements", HEP_COL, "cage_max_abs", "raw"),
        "all_disease_z_atac": pick("all_elements", "disease_max", "atac_max_abs", "within_condition_z"),
    }
    meta.update({
        "metrics_file": "mpra_v2_metrics.csv",
        "comparisons_file": "mpra_v2_comparisons.csv",
        "scores_file": "mpra_v2_scores.csv",
        "pivot_file": "mpra_v2_pivot.csv",
        "headline": headline,
        "cell_conditioning": cell_summary,
        "n_conditions": 3,
        "conditions": {"heart": HEART[0], "retina": RETINA[0], "hepatocyte": HEPATOCYTE[0]},
        "notes": [
            "Kircher et al. 2019 saturation-mutagenesis MPRA of disease-associated regulatory elements; non-splicing regulatory benchmark.",
            "200-variant fixed-seed subset: 50 strong + 50 neutral in HepG2/liver elements and 50 + 50 in non-liver elements.",
            "Strong = p<1e-5 and |Coefficient|>=0.1; neutral = p>0.1 and |Coefficient|<0.05. AUROC/PR-AUC classify strong vs neutral; Spearman uses |Coefficient|.",
            "Within-condition z normalization is computed per condition across the 200-variant subset; per-condition AUROC/Spearman are invariant to z scaling, so cross-condition comparisons also use pooled disease-max z and paired bootstrap comparisons.",
            "AG2 heart/retina/hepatocyte conditions are not matched to the MPRA cell lines (HepG2, HEL, HeLa, HEK293T, K562, HaCaT, SK-MEL-28, LNCaP, Neuro-2a, MIN6, NIH/3T3); this is a tissue-context test, not an exact cell-line match.",
            "Hepatocyte has no prepared single-cell reference; SC_GENE_EXPRESSION_DENOISED cell conditioning is heart/retina only on a 40-variant subset.",
        ],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    save_json(V2_RESULTS / "mpra_v2_summary.json", meta)
    try:
        from .figures_polish_v2 import _style as _polish_style, fig8 as _polish_fig8
        _polish_style()
        _polish_fig8()
    except Exception:
        make_figure(pivot, metrics_df)
    print(f"[mpra] metrics rows={len(metrics_df)} comparisons={len(comp_df)}", flush=True)
    for k in ("liver_hepatocyte_regulatory_raw", "liver_heart_regulatory_raw", "nonliver_hepatocyte_regulatory_raw", "nonliver_heart_regulatory_raw", "liver_hepatocyte_atac_raw", "liver_heart_atac_raw", "all_hepatocyte_atac_raw", "all_hepatocyte_chip_raw"):
        v = headline.get(k) or {}
        print(f"[mpra] {k}: AUROC={v.get('auroc')} PR={v.get('pr_auc')} rho={v.get('spearman_r_vs_abs_coef')} n={v.get('n')}", flush=True)
    return metrics_df, meta


def make_figure(pivot: pd.DataFrame, metrics_df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), dpi=160)
    colors = {"hepatocyte": "#1b9e77", "heart_cardiomyocyte": "#d95f02", "retina": "#7570b3"}
    cond_label = {"hepatocyte": "hepatocyte", "heart_cardiomyocyte": "heart", "retina": "retina"}
    panel_specs = [
        (axes[0, 0], pivot[pivot["is_liver_element"].astype(bool)], "Liver/HepG2 MPRA elements (n=100)", "regulatory_max_abs"),
        (axes[0, 1], pivot[~pivot["is_liver_element"].astype(bool)], "Non-liver MPRA elements (n=100)", "regulatory_max_abs"),
    ]
    for ax, sub, title, feat in panel_specs:
        y = sub["y"].to_numpy().astype(int)
        for cond in ("hepatocyte", "heart_cardiomyocyte", "retina"):
            x = pd.to_numeric(sub[f"{cond}_{feat}"], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 4 or len(np.unique(y[mask])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y[mask], x[mask])
            q = metrics_df[(metrics_df["analysis_set"] == ("liver_HepG2_elements" if "Liver" in title else "nonliver_elements"))
                           & (metrics_df["condition"] == cond) & (metrics_df["feature"] == feat)
                           & (metrics_df["normalization"] == "raw")]
            auc = float(q.iloc[0]["auroc"]) if len(q) and pd.notna(q.iloc[0]["auroc"]) else float("nan")
            ax.plot(fpr, tpr, drawstyle="steps-post", lw=2, color=colors[cond], label=f"{cond_label[cond]} (AUROC {auc:.3f})")
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="grey")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(title)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", frameon=True)
        ax.grid(alpha=0.25)

    ax = axes[1, 0]
    sets = ["liver_HepG2_elements", "nonliver_elements"]
    labels = ["Liver elements", "Non-liver elements"]
    conds = ["hepatocyte", "heart_cardiomyocyte", "retina"]
    width = 0.24
    xpos = np.arange(len(sets))
    for j, cond in enumerate(conds):
        vals = []
        for s in sets:
            q = metrics_df[(metrics_df["analysis_set"] == s) & (metrics_df["condition"] == cond)
                           & (metrics_df["feature"] == "regulatory_max_abs") & (metrics_df["normalization"] == "raw")]
            vals.append(float(q.iloc[0]["auroc"]) if len(q) and pd.notna(q.iloc[0]["auroc"]) else np.nan)
        bars = ax.bar(xpos + (j - 1) * width, vals, width=width, color=colors[cond], label=cond_label[cond])
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.5, ls="--", lw=1, color="grey")
    ax.set_xticks(xpos); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08); ax.set_ylabel("AUROC (strong vs neutral)")
    ax.set_title("Regulatory effect discrimination by condition")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    sub = pivot[pivot["is_liver_element"].astype(bool)].copy()
    xv = pd.to_numeric(sub["hepatocyte_regulatory_max_abs"], errors="coerce")
    yv = pd.to_numeric(sub["abs_coefficient"], errors="coerce")
    m = xv.notna() & yv.notna()
    col = np.where(sub.loc[m, "effect_class"] == "strong", "#d95f02", "#7570b3")
    eps = 1e-4
    ax.scatter(np.log10(xv[m] + eps), yv[m], s=18, c=col, alpha=0.75, edgecolors="none")
    q = metrics_df[(metrics_df["analysis_set"] == "liver_HepG2_elements") & (metrics_df["condition"] == "hepatocyte")
                   & (metrics_df["feature"] == "regulatory_max_abs") & (metrics_df["normalization"] == "raw")]
    rho = float(q.iloc[0]["spearman_r_vs_abs_coef"]) if len(q) and pd.notna(q.iloc[0]["spearman_r_vs_abs_coef"]) else np.nan
    ax.set_xlabel("log10 hepatocyte AG2 regulatory max |score| + 1e-4")
    ax.set_ylabel("Experimental |MPRA log2 coefficient|")
    ax.set_title(f"Liver elements: hepatocyte score vs MPRA effect (rho={rho:.2f})")
    ax.grid(alpha=0.25)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#d95f02", markersize=6, label="strong effect"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="#7570b3", markersize=6, label="neutral")]
    ax.legend(handles=handles, loc="upper left", frameon=True)

    fig.suptitle("AlphaGenome v2 on a non-splicing regulatory MPRA benchmark (Kircher et al. 2019)", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = V2_FIGURES / "fig8_mpra_v2.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[mpra] wrote {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--cell-cond", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.build:
        build_subset()
    if args.score:
        score_subset(workers=args.workers, force=args.force)
    if args.cell_cond:
        score_cell_conditioning(workers=min(args.workers, 2))
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
