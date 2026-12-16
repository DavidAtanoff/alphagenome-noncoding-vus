"""Prepare small human single-cell AnnData references for cell conditioning.

Uses two public CZ CELLxGENE Discover human H5AD datasets cached under
cache/v2/cell_ref/:
- Single-cell RNA-seq of normal human hearts (PMID: 31915373), Smart-seq2,
  normal left atrium/left ventricle, 7,495 cells.
- Cell Atlas of The Human Fovea and Peripheral Retina (rods and cones),
  10x, normal retina, 9,070 cells.

For each condition we select at most 256 normal human cells with raw integer
UMI counts and Ensembl gene IDs, matching the AlphaGenome v2 cell-conditioning
input format. Subsets are saved under cache/v2/cell_ref/ and metadata under
results/v2/cell_conditioning_references.csv. No model API call is made here.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .common_v2 import V2_CACHE, V2_RESULTS, save_csv, save_json

REF_DIR = V2_CACHE / "cell_ref"
REF_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261216
MAX_CELLS = 256

SOURCES = {
    "heart_cardiomyocyte": {
        "raw_file": "heart_normal_7495.h5ad",
        "cell_type": "cardiac muscle cell",
        "dataset_id": "07e6773a-6c01-47aa-ac14-fbc1965edf33",
        "dataset_url": "https://cellxgene.cziscience.com/e/07e6773a-6c01-47aa-ac14-fbc1965edf33.cxg/",
        "title": "Single-cell RNA-seq of normal human hearts (PMID: 31915373)",
        "tissue_note": "left atrium auricular region and heart left ventricle; normal",
        "out_file": "heart_cardiomyocyte_256.h5ad",
    },
    "retina_photoreceptor": {
        "raw_file": "retina_rods_cones_9070.h5ad",
        "cell_type": None,
        "allowed_cell_types": ["retinal rod cell", "retinal cone cell"],
        "dataset_id": "7b75b2c4-6d99-40be-9a61-391455d859e6",
        "dataset_url": "https://cellxgene.cziscience.com/e/7b75b2c4-6d99-40be-9a61-391455d859e6.cxg/",
        "title": "Cell Atlas of The Human Fovea and Peripheral Retina (rods and cones)",
        "tissue_note": "fovea centralis and peripheral retina; normal",
        "out_file": "retina_photoreceptor_256.h5ad",
    },
}


def _select_cells(a: ad.AnnData, spec: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    obs = a.obs.copy()
    if spec.get("allowed_cell_types"):
        mask = obs["cell_type"].astype(str).isin(spec["allowed_cell_types"])
    else:
        mask = obs["cell_type"].astype(str) == str(spec["cell_type"])
    if "disease" in obs.columns:
        mask &= obs["disease"].astype(str).str.lower() == "normal"
    candidates = obs.loc[mask].copy()
    if len(candidates) == 0:
        return np.array([], dtype=int), candidates
    # Proportional stratified sample across donor and cell type, capped at 256 cells.
    rng = np.random.default_rng(SEED)
    strata = []
    group_cols = [c for c in ["donor_id", "cell_type"] if c in candidates.columns]
    if not group_cols:
        chosen = candidates.sample(n=min(MAX_CELLS, len(candidates)), random_state=SEED).index.tolist()
    else:
        for _, grp in candidates.groupby(group_cols, sort=True):
            strata.append(grp)
        total = len(candidates)
        quotas = []
        for grp in strata:
            q = int(np.floor(MAX_CELLS * len(grp) / total))
            quotas.append(max(1, min(len(grp), q)))
        # Adjust quotas up/down to not exceed MAX_CELLS and use available cells.
        while sum(quotas) > MAX_CELLS:
            i = int(np.argmax(quotas))
            quotas[i] -= 1
        while sum(quotas) < min(MAX_CELLS, total):
            added = False
            for i, grp in enumerate(strata):
                if quotas[i] < len(grp) and sum(quotas) < MAX_CELLS:
                    quotas[i] += 1
                    added = True
            if not added:
                break
        chosen = []
        for grp, q in zip(strata, quotas):
            if q > 0:
                chosen.extend(grp.sample(n=q, random_state=SEED).index.tolist())
    # Preserve an order that matches the original AnnData index positions.
    index_pos = pd.Series(np.arange(a.n_obs), index=a.obs_names)
    idx = np.array([int(index_pos.loc[x]) for x in chosen], dtype=int)
    return idx, candidates.loc[chosen].copy()


def prepare_one(condition: str, spec: dict[str, Any]) -> dict[str, Any]:
    src = REF_DIR / spec["raw_file"]
    if not src.exists():
        return {"condition": condition, "status": "missing_source_h5ad", "source": str(src)}
    a = ad.read_h5ad(src)
    idx, selected_obs = _select_cells(a, spec)
    out_path = REF_DIR / spec["out_file"]
    rec: dict[str, Any] = {
        "condition": condition, "status": "ok", "source_file": spec["raw_file"],
        "source_dataset_id": spec["dataset_id"], "source_url": spec["dataset_url"],
        "source_title": spec["title"], "source_tissue_note": spec["tissue_note"],
        "n_source_cells": int(a.n_obs), "n_source_genes": int(a.n_vars),
        "n_selected_cells": int(len(idx)), "out_file": str(out_path.relative_to(V2_CACHE.parent)),
        "cell_types": ";".join(sorted(selected_obs.get("cell_type", pd.Series(dtype=str)).astype(str).unique())),
        "donors": ";".join(sorted(selected_obs.get("donor_id", pd.Series(dtype=str)).astype(str).unique())),
        "assays": ";".join(sorted(selected_obs.get("assay", pd.Series(dtype=str)).astype(str).unique())),
    }
    if len(idx) == 0:
        rec["status"] = "no_matching_cells"
        return rec
    raw = a.raw if a.raw is not None else a
    X = raw.X[idx].copy()
    from scipy import sparse
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()
    # Confirm integer raw counts and convert to int32 for the conditioning input.
    vals = X.data
    is_int = bool(np.allclose(vals, np.round(vals))) if len(vals) else True
    rec["raw_counts_integer"] = is_int
    rec["raw_max"] = float(vals.max()) if len(vals) else 0.0
    if not is_int:
        rec["status"] = "non_integer_raw_counts"
        return rec
    X = X.astype(np.int32)
    var = raw.var.copy()
    obs = selected_obs.copy()
    sub = ad.AnnData(X=X, obs=obs, var=var)
    sub.var_names = pd.Index([str(x) for x in raw.var_names])
    sub.obs_names = [str(x) for x in selected_obs.index]
    # Basic metadata expected by the SDK.
    sub.uns["condition_source"] = {
        "dataset_id": spec["dataset_id"], "dataset_url": spec["dataset_url"],
        "title": spec["title"], "source_file": spec["raw_file"],
    }
    sub.write_h5ad(out_path)
    rec["out_bytes"] = int(out_path.stat().st_size)
    # Quick validation of the saved subset.
    check = ad.read_h5ad(out_path)
    rec["validated_shape"] = [int(check.n_obs), int(check.n_vars)]
    rec["validated_var_names_ensg"] = bool(all(str(v).startswith("ENSG") for v in check.var_names[:20]))
    rec["validated_x_integer"] = bool(np.allclose(check.X.data, np.round(check.X.data))) if hasattr(check.X, "data") and len(check.X.data) else True
    return rec


def prepare_all() -> pd.DataFrame:
    rows = []
    for cond, spec in SOURCES.items():
        rec = prepare_one(cond, spec)
        print(f"[cell_ref] {cond}: {rec.get('status')} n={rec.get('n_selected_cells')} shape={rec.get('validated_shape')}", flush=True)
        rows.append(rec)
    out = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "cell_conditioning_references.csv", out)
    save_json(V2_RESULTS / "cell_conditioning_references.json", rows)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.parse_args()
    prepare_all()
