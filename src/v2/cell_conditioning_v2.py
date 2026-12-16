"""Cell-type conditioning experiment for AlphaGenome v2.

The v2 SDK supports `cell_conditioning=` on score_variant, predict_variant,
score_ism_variants, and gradients. Conditioning requires human single-cell raw
UMI counts in an AnnData with Ensembl gene IDs in `.var_names`, up to 256 cells.
Cell-conditioning scoring unlocks `OutputType.SC_GENE_EXPRESSION_DENOISED`
(denoised single-cell expression, CPM); it cannot be combined with a reference
`condition=` in the same call.

This workstation has no `cellxgene-census` package, but `cell_ref_v2.py`
prepares two small reference AnnData subsets directly from public CELLxGENE
Discover H5AD files (human heart cardiac muscle cells and human retinal
rod/cone cells). Live model scoring still requires ALPHA_GENOME_API_KEY.

Usage:
    python -m src.v2.cell_ref_v2
    python -m src.v2.cell_conditioning_v2 --dry-run
    ALPHA_GENOME_API_KEY='...' python -m src.v2.cell_conditioning_v2 --score --top 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .common_v2 import (
    GENES, V2_CACHE, V2_RESULTS, api_key_present, get_api_key, load_json, save_csv, save_json,
)
from .cell_ref_v2 import REF_DIR, SOURCES

CONDITION_FILES = {
    "heart_cardiomyocyte": "heart_cardiomyocyte_256.h5ad",
    "retina_photoreceptor": "retina_photoreceptor_256.h5ad",
}


def check_environment() -> dict[str, Any]:
    status: dict[str, Any] = {
        "python": sys.version.split()[0],
        "cellxgene_census": False,
        "anndata": False,
        "api_key_present": api_key_present(),
        "reference_files": {},
        "notes": [],
    }
    for mod, key in [("cellxgene_census", "cellxgene_census"), ("anndata", "anndata")]:
        try:
            __import__(mod)
            status[key] = True
        except Exception as exc:
            status["notes"].append(f"{mod} import failed: {type(exc).__name__}: {exc}")
    for cond, fname in CONDITION_FILES.items():
        p = REF_DIR / fname
        status["reference_files"][cond] = {"path": str(p.relative_to(V2_CACHE.parent)), "exists": p.exists(),
                                           "bytes": p.stat().st_size if p.exists() else 0}
    status["notes"].append(
        "cellxgene-census is not installed; direct public CELLxGENE H5AD reference subsets are used instead."
    )
    return status


def _load_condition(condition: str) -> ad.AnnData:
    p = REF_DIR / CONDITION_FILES[condition]
    if not p.exists():
        raise FileNotFoundError(f"Prepared reference not found: {p}. Run python -m src.v2.cell_ref_v2 first.")
    a = ad.read_h5ad(p)
    if a.n_obs > 256:
        raise ValueError(f"Reference has {a.n_obs} cells; maximum is 256.")
    if not all(str(v).startswith("ENSG") for v in list(a.var_names)[:20]):
        raise ValueError("Reference var_names do not look like Ensembl gene IDs.")
    return a


def _summarize_tidy(tidy: pd.DataFrame, gene: str) -> dict[str, Any]:
    out: dict[str, Any] = {"n_score_rows": int(len(tidy)), "target_gene_rows": 0,
                           "target_max_abs_lfc": None, "target_signed_lfc": None,
                           "target_output_type": "", "n_genes_scored": 0, "error": ""}
    if tidy.empty:
        return out
    df = tidy.copy()
    for c in ["gene_name", "gene_id", "output_type", "variant_scorer", "track_name"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].astype(str)
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")
    out["n_genes_scored"] = int(df["gene_name"].nunique()) if "gene_name" in df else 0
    ens = GENES.get(gene, {}).get("ensembl", "")
    t = df[(df["gene_name"].str.upper() == gene.upper()) | ((ens != "") & df["gene_id"].str.startswith(ens))]
    out["target_gene_rows"] = int(len(t))
    if not t.empty and t["raw_score"].notna().any():
        idx = t["raw_score"].abs().idxmax()
        row = t.loc[idx]
        v = float(row["raw_score"])
        out.update({
            "target_max_abs_lfc": abs(v), "target_signed_lfc": v,
            "target_output_type": str(row.get("output_type", "")),
            "target_track_name": str(row.get("track_name", "")),
        })
    return out


def score_variants(conditions: list[str], top_n: int = 6, variants: pd.DataFrame | None = None,
                   force: bool = False) -> pd.DataFrame:
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live cell-conditioning scoring.")
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    if variants is None:
        vs = pd.read_csv(V2_RESULTS / "vus_v2_shortlist.csv")
        sort_col = "exploratory_priority_score" if "exploratory_priority_score" in vs.columns else "variant_id"
        vs = vs.sort_values(sort_col, ascending=False).head(top_n)
        variants = vs.copy()
    if "pos" not in variants.columns:
        variants["pos"] = pd.to_numeric(variants.get("vcf_pos"), errors="coerce").fillna(
            pd.to_numeric(variants.get("affected_start"), errors="coerce"))
    variants["pos"] = pd.to_numeric(variants["pos"], errors="coerce").astype(int)
    if "domain_id" not in variants.columns:
        variants["domain_id"] = variants["gene"].map(
            lambda g: "domain1" if g in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2")

    client = dna_client.create(get_api_key(), timeout=240)
    scorer = [variant_scorers.RECOMMENDED_VARIANT_SCORERS["SC_GENE_EXPRESSION_DENOISED"]]
    cache_dir = V2_CACHE / "cell_conditioning"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for _, r in variants.iterrows():
        gene = str(r["gene"])
        domain_id = str(r.get("domain_id", ""))
        vkey = f"{str(r['chrom']).replace('chr', '')}_{int(r['pos'])}_{r['ref']}_{r['alt']}"
        for cond in conditions:
            # Run both conditions for top candidates so heart vs retina can be compared,
            # even when the gene's primary domain is only one of them.
            adata = _load_condition(cond)
            cpath = cache_dir / f"{vkey}__{cond}.json"
            spath = cache_dir / f"{vkey}__{cond}.summary.json"
            cached = load_json(spath)
            if cached is not None and not force:
                rows.append(cached)
                continue
            v = genome.Variant(chromosome=r["chrom"], position=int(r["pos"]),
                               reference_bases=r["ref"], alternate_bases=r["alt"])
            interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
            rec: dict[str, Any] = {
                "variant_key": vkey, "variant_id": r.get("variant_id", ""), "gene": gene,
                "chrom": r["chrom"], "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"],
                "condition": cond, "cell_condition_name": cond,
                "api_key_present": True, "error": "",
            }
            last_exc = None
            for attempt in range(3):
                try:
                    scores = client.score_variant(
                        interval=interval, variant=v, variant_scorers=scorer,
                        cell_conditioning=adata, cell_condition_name=cond,
                    )
                    tidy = variant_scorers.tidy_scores(scores)
                    tpath = cache_dir / f"{vkey}__{cond}.csv.gz"
                    tidy.to_csv(tpath, index=False, compression="gzip")
                    rec.update(_summarize_tidy(tidy, gene))
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    time.sleep(4.0 * (attempt + 1))
            if last_exc is not None:
                rec["error"] = f"{type(last_exc).__name__}: {last_exc}"[:300]
            save_json(spath, rec)
            rows.append(rec)
            print(f"[cell_cond] {vkey} {gene} {cond}: error={rec['error'][:80]} target_rows={rec.get('target_gene_rows')}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--conditions", type=str, default="heart_cardiomyocyte,retina_photoreceptor")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    status = check_environment()
    refs = []
    ref_json = V2_RESULTS / "cell_conditioning_references.json"
    if ref_json.exists():
        refs = load_json(ref_json, [])
    status["prepared_references"] = refs
    if args.score and api_key_present():
        conds = [x.strip() for x in args.conditions.split(",") if x.strip()]
        result = score_variants(conditions=conds, top_n=args.top, force=args.force)
        save_csv(V2_RESULTS / "cell_conditioning_v2_summary.csv", result)
        status["status"] = "scored"
        status["scored_rows"] = int(len(result))
        status["scored_errors"] = int((result["error"].fillna("") != "").sum()) if "error" in result.columns else None
    elif args.dry_run or not args.score:
        ready = all(v.get("exists") for v in status["reference_files"].values())
        if ready and api_key_present():
            status["status"] = "references_ready_api_key_present_not_scored"
        elif ready:
            status["status"] = "references_ready_needs_api_key"
            status["blocked_reason"] = (
                "Human heart cardiomyocyte and retina photoreceptor reference subsets are prepared, "
                "but live cell-conditioning scoring needs ALPHA_GENOME_API_KEY. No cell-type-specific claim is made."
            )
        else:
            status["status"] = "references_missing"
            status["blocked_reason"] = "Run python -m src.v2.cell_ref_v2 to prepare reference subsets."
    else:
        status["status"] = "blocked_no_api_key"
        status["blocked_reason"] = "ALPHA_GENOME_API_KEY is required for live cell-conditioning scoring."
    save_json(V2_RESULTS / "cell_conditioning_status.json", status)
    print(json.dumps(status, indent=2)[:4000])


if __name__ == "__main__":
    main()
