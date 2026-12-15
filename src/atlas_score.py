"""AlphaGenome Atlas scoring with per-variant JSON cache."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    ATLAS_CACHE,
    ATLAS_SCORERS,
    DISEASE_CONDITION,
    RESULTS,
    get_api_key,
    load_json,
    save_json,
    variant_slug,
)

ATLAS_METADATA_CACHE = ATLAS_CACHE / "_metadata_scorers.json"


def _to_dense(x: Any) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x)


def _heart_mask(var: pd.DataFrame) -> np.ndarray:
    mask = np.zeros(len(var), dtype=bool)
    for col in ("ontology_curie", "biosample_curie", "biosample_name"):
        if col in var.columns:
            vals = var[col].astype(str)
            mask |= vals.str.contains(DISEASE_CONDITION.replace(":", r"\:"), regex=True, na=False).to_numpy()
            mask |= vals.str.contains("heart regular cardiac myocyte", case=False, na=False).to_numpy()
    return mask


def _best_abs(values: np.ndarray, var: pd.DataFrame, mask: np.ndarray | None = None) -> tuple[float | None, int | None]:
    vals = values.copy()
    if mask is not None:
        if not mask.any():
            return None, None
        idxs = np.where(mask)[0]
    else:
        idxs = np.arange(len(vals))
    if len(idxs) == 0:
        return None, None
    av = np.abs(vals[idxs])
    j = int(np.nanargmax(av)) if np.isfinite(av).any() else 0
    return float(vals[idxs[j]]), int(idxs[j])


def _track_info(var: pd.DataFrame, idx: int | None) -> dict[str, Any]:
    if idx is None:
        return {}
    row = var.iloc[idx]
    out = {}
    for col in ("name", "ontology_curie", "biosample_name", "biosample_type", "Assay title", "nonzero_mean", "histone_mark", "data_source"):
        if col in var.columns:
            v = row[col]
            out[col] = None if (isinstance(v, float) and math.isnan(v)) else (v.item() if hasattr(v, "item") else v)
    return out


def _summarize_atlas(res: dict[str, Any], gene: str) -> dict[str, Any]:
    out: dict[str, Any] = {"gene": gene}
    # AVI score and quantile
    s = res.get("AVI_SCORE")
    if s is not None:
        x = _to_dense(s.X)
        out["avi_raw"] = float(x.ravel()[0])
        try:
            q = float(_to_dense(s.layers["quantiles"]).ravel()[0])
            out["avi_quantile"] = q
            tail = max(1.0 - q, 1e-12)
            out["avi_phred"] = float(-10.0 * math.log10(tail))
            out["avi_top_percent"] = float(100.0 * tail)
        except Exception:
            out["avi_quantile"] = None
            out["avi_phred"] = None
            out["avi_top_percent"] = None
    fi = res.get("AVI_SCORE_FEATURE_IMPORTANCE")
    if fi is not None:
        names = fi.var["name"].astype(str).tolist() if "name" in fi.var.columns else []
        vals = _to_dense(fi.X).ravel()
        for name, val in zip(names, vals):
            out[f"fi_{name}"] = float(val)
        if names:
            j = int(np.nanargmax(np.abs(vals)))
            out["top_feature"] = names[j]
            out["top_feature_value"] = float(vals[j])

    # Gene-centric track summaries
    for key in ("RNA_SEQ", "SPLICE_JUNCTIONS", "SPLICE_SITE_USAGE", "SPLICE_SITES"):
        s = res.get(key)
        if s is None:
            continue
        obs = s.obs
        if "gene_name" not in obs.columns:
            continue
        rows = np.where(obs["gene_name"].astype(str).to_numpy() == gene)[0]
        if len(rows) == 0:
            out[f"atlas_{key.lower()}_gene_max_abs"] = None
            continue
        x = _to_dense(s.X)
        if x.ndim == 1:
            x = x[None, :]
        sub = x[rows, :]
        flat_idx = int(np.nanargmax(np.abs(sub))) if np.isfinite(sub).any() else 0
        ri, ci = np.unravel_index(flat_idx, sub.shape)
        signed_val = float(sub[ri, ci])
        out[f"atlas_{key.lower()}_gene_max_abs"] = abs(signed_val)
        out[f"atlas_{key.lower()}_gene_signed"] = signed_val
        out[f"atlas_{key.lower()}_gene_observed_row"] = int(obs.iloc[rows[ri]].name) if hasattr(obs.iloc[rows[ri]], "name") else None
        # track metadata
        var = s.var
        tidx = int(ci)
        if key == "SPLICE_SITES":
            out["atlas_splice_sites_best_type"] = str(var.iloc[tidx].get("name", "")) if tidx < len(var) else ""
        else:
            ti = _track_info(var, tidx)
            out[f"atlas_{key.lower()}_best_track"] = " | ".join(f"{k}={v}" for k, v in ti.items() if v is not None)
            if "ontology_curie" in var.columns:
                out[f"atlas_{key.lower()}_best_curie"] = str(var.iloc[tidx].get("ontology_curie", ""))
            if "biosample_name" in var.columns:
                out[f"atlas_{key.lower()}_best_biosample"] = str(var.iloc[tidx].get("biosample_name", ""))
            if key == "SPLICE_JUNCTIONS":
                for col in ("junction_Start", "junction_End"):
                    if col in obs.columns:
                        val = obs.iloc[rows[ri]].get(col)
                        if hasattr(val, "item"):
                            val = val.item()
                        out[f"atlas_splice_junctions_{col}"] = val
        # Heart-subset max for RNA_SEQ
        if key == "RNA_SEQ":
            hm = _heart_mask(var)
            vals_h, idx_h = _best_abs(sub, var, hm)
            out["atlas_rna_seq_heart_max_abs"] = abs(vals_h) if vals_h is not None else None
            out["atlas_rna_seq_heart_signed"] = vals_h
            if idx_h is not None:
                ti = _track_info(var, idx_h)
                out["atlas_rna_seq_heart_track"] = " | ".join(f"{k}={v}" for k, v in ti.items() if v is not None)

    # Variant-centered track summaries
    for key in ("ATAC", "CHIP_HISTONE", "CONTACT_MAPS"):
        s = res.get(key)
        if s is None:
            continue
        x = _to_dense(s.X)
        if x.ndim == 1:
            x = x[None, :]
        # one variant row, one value per track
        vals = x[0, :]
        var = s.var
        val, idx = _best_abs(vals, var)
        out[f"atlas_{key.lower()}_max_abs"] = abs(val) if val is not None else None
        out[f"atlas_{key.lower()}_signed"] = val
        if idx is not None:
            ti = _track_info(var, idx)
            out[f"atlas_{key.lower()}_best_track"] = " | ".join(f"{k}={v}" for k, v in ti.items() if v is not None)
            if "ontology_curie" in var.columns:
                out[f"atlas_{key.lower()}_best_curie"] = str(var.iloc[idx].get("ontology_curie", ""))
        hm = _heart_mask(var)
        valh, idxh = _best_abs(vals, var, hm)
        out[f"atlas_{key.lower()}_heart_max_abs"] = abs(valh) if valh is not None else None
        out[f"atlas_{key.lower()}_heart_signed"] = valh
        if idxh is not None:
            ti = _track_info(var, idxh)
            out[f"atlas_{key.lower()}_heart_track"] = " | ".join(f"{k}={v}" for k, v in ti.items() if v is not None)
    return out


def score_one(client: Any, row: Any) -> dict[str, Any]:
    slug = variant_slug(row.chrom, row.pos, row.ref, row.alt)
    path = ATLAS_CACHE / f"{slug}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    from alphagenome.data import genome

    variant = genome.Variant(chromosome=row.chrom, position=int(row.pos), reference_bases=row.ref, alternate_bases=row.alt)
    last_exc = None
    for attempt in range(3):
        try:
            res = client.query_variant(variant, requested_scorers=ATLAS_SCORERS)
            summary = _summarize_atlas(res, row.gene)
            summary.update({"variant_id": row.variant_id, "chrom": row.chrom, "pos": int(row.pos), "ref": row.ref, "alt": row.alt, "atlas_error": ""})
            save_json(path, summary)
            return summary
        except Exception as exc:
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    summary = {
        "variant_id": row.variant_id,
        "chrom": row.chrom,
        "pos": int(row.pos),
        "ref": row.ref,
        "alt": row.alt,
        "gene": row.gene,
        "atlas_error": f"{type(last_exc).__name__}: {last_exc}",
    }
    # Do not cache transient failures permanently; still return for progress.
    return summary


def score_table(df: pd.DataFrame, label: str, force: bool = False) -> pd.DataFrame:
    from alphagenome.atlas import atlas

    client = atlas.create(get_api_key(), timeout=90)
    records = []
    total = len(df)
    for i, row in enumerate(df.itertuples(index=False), start=1):
        if force:
            path = ATLAS_CACHE / f"{variant_slug(row.chrom, row.pos, row.ref, row.alt)}.json"
            if path.exists():
                path.unlink()
        rec = score_one(client, row)
        records.append(rec)
        if i % 20 == 0 or i == total:
            print(f"[atlas:{label}] {i}/{total}", flush=True)
    out = pd.DataFrame(records)
    if not out.empty:
        out = out.merge(
            df[["variant_id", "gene", "clinvar_class", "consequence_category", "clinvar_vcv", "title", "review_stars", "condition"]],
            on="variant_id",
            how="left",
            suffixes=("", "_clinvar"),
        )
    return out


def run(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    cal = pd.read_csv(RESULTS / "calibration_variants.csv")
    vus = pd.read_csv(RESULTS / "vus_screen_variants.csv")
    # Deduplicate across tables while preserving order.
    allv = pd.concat([cal.assign(_table="cal"), vus.assign(_table="vus")], ignore_index=True).drop_duplicates("variant_id")
    scored = score_table(allv, "all", force=force)
    cal_ids = set(cal["variant_id"].astype(str))
    is_cal = scored["variant_id"].astype(str).isin(cal_ids)
    cal_out = scored[is_cal].reset_index(drop=True)
    vus_out = scored[~is_cal].reset_index(drop=True)
    cal_out.to_csv(RESULTS / "calibration_atlas_scores.csv", index=False)
    vus_out.to_csv(RESULTS / "vus_atlas_scores.csv", index=False)
    return cal_out, vus_out


if __name__ == "__main__":
    cal, vus = run(force=False)
    print("calibration atlas rows:", len(cal), "VUS atlas rows:", len(vus))
