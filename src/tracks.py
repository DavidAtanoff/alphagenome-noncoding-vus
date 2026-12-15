"""Fetch and cache local REF/ALT AlphaGenome 2 tracks for top variants."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import DISEASE_CONDITION, DISEASE_LABEL, RESULTS, get_api_key, load_json, parse_variant_id, save_json, variant_slug

TRACK_DIR = RESULTS / "track_cache"
TRACK_DIR.mkdir(parents=True, exist_ok=True)


def _junction_map(jd: Any) -> dict[tuple[int, int, str], float]:
    out: dict[tuple[int, int, str], float] = {}
    if jd is None:
        return out
    vals = np.asarray(jd.values, dtype=float)
    if vals.ndim == 1:
        vals = vals[:, None]
    agg = np.nanmean(vals, axis=1)
    for i, j in enumerate(jd.junctions):
        key = (int(j.start), int(j.end), str(getattr(j, "strand", ".")))
        out[key] = float(agg[i])
    return out


def fetch_variant_tracks(row: pd.Series, force: bool = False) -> Path:
    slug = variant_slug(row["chrom"], int(row["pos"]), row["ref"], row["alt"])
    path = TRACK_DIR / f"{slug}.json"
    if path.exists() and not force:
        return path
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, dna_output

    client = dna_client.create(get_api_key(), timeout=120)
    variant = genome.Variant(chromosome=row["chrom"], position=int(row["pos"]), reference_bases=row["ref"], alternate_bases=row["alt"])
    interval = variant.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
    out = client.predict_variant(
        interval=interval,
        variant=variant,
        requested_outputs=[dna_output.OutputType.RNA_SEQ, dna_output.OutputType.SPLICE_JUNCTIONS],
        condition=DISEASE_CONDITION,
    )
    ref_rna = out.reference.rna_seq
    alt_rna = out.alternate.rna_seq
    if ref_rna is None or alt_rna is None:
        raise RuntimeError("predict_variant returned no RNA_SEQ track")
    ref_vals = np.asarray(ref_rna.values, dtype=float)
    alt_vals = np.asarray(alt_rna.values, dtype=float)
    if ref_vals.ndim == 1:
        ref_vals = ref_vals[:, None]
        alt_vals = alt_vals[:, None]
    n_bins = ref_vals.shape[0]
    center_idx = int(variant.position - interval.start)
    half_window = 100_000
    lo = max(0, center_idx - half_window)
    hi = min(n_bins, center_idx + half_window)
    step = 250
    ref_mean = np.nanmean(ref_vals[lo:hi, :], axis=1)
    alt_mean = np.nanmean(alt_vals[lo:hi, :], axis=1)
    n_keep = (hi - lo) // step
    ref_b = ref_mean[: n_keep * step].reshape(n_keep, step).mean(axis=1)
    alt_b = alt_mean[: n_keep * step].reshape(n_keep, step).mean(axis=1)
    bin_pos = interval.start + lo + (np.arange(n_keep) + 0.5) * step

    ref_j = _junction_map(out.reference.splice_junctions)
    alt_j = _junction_map(out.alternate.splice_junctions)
    rows = []
    for key in set(ref_j) | set(alt_j):
        start, end, strand = key
        if abs(start - int(row["pos"])) > half_window and abs(end - int(row["pos"])) > half_window:
            continue
        rv = ref_j.get(key, 0.0)
        av = alt_j.get(key, 0.0)
        rows.append({"start": int(start), "end": int(end), "strand": strand, "ref": float(rv), "alt": float(av), "delta": float(av - rv)})
    rows.sort(key=lambda x: abs(x["delta"]), reverse=True)
    top_j = rows[:10]
    raw_vals = ref_rna.metadata
    names = raw_vals.get("name", pd.Series([], dtype=str)).astype(str).tolist() if hasattr(raw_vals, "get") else []
    meta = {
        "variant_id": row["variant_id"],
        "gene": row["gene"],
        "rsid": None if pd.isna(row.get("rsid")) else str(row.get("rsid")),
        "condition": DISEASE_CONDITION,
        "condition_label": DISEASE_LABEL,
        "variant_pos": int(row["pos"]),
        "interval": str(interval),
        "bin_positions": [int(x) for x in bin_pos],
        "ref_rna": [float(x) for x in ref_b],
        "alt_rna": [float(x) for x in alt_b],
        "rna_n_tracks": int(ref_vals.shape[1]),
        "rna_track_names": names[:12],
        "junctions": top_j,
        "junction_positions": [int(x["start"]) for x in top_j],
        "junction_alt_minus_ref": [float(x["delta"]) for x in top_j],
        "note": "Predicted heart-cardiac-myocyte RNA-seq mean across tracks; junction values averaged across tracks. Research visualization only.",
    }
    # convert key for figure convenience
    meta["bins"] = meta["bin_positions"]
    save_json(path, meta)
    return path


def fetch_top_tracks(n: int = 4, force: bool = False) -> list[str]:
    final_path = RESULTS / "vus_final_ranked.csv"
    short_path = RESULTS / "vus_shortlist.csv"
    df = pd.read_csv(final_path if final_path.exists() else short_path)
    sort_col = "final_rank" if "final_rank" in df.columns else "atlas_rank"
    df = df.sort_values(sort_col).head(n)
    out = []
    for _, row in df.iterrows():
        p = fetch_variant_tracks(row, force=force)
        out.append(str(p))
        print("track saved", p, flush=True)
    return out


if __name__ == "__main__":
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    fetch_top_tracks(n)
