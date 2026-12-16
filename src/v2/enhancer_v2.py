"""Input-gradient enhancer maps for the 12 genes (disease vs hepatocyte)."""
from __future__ import annotations

import concurrent.futures as cf
import time
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    CONTROL_CONDITION, DISEASE_CONDITIONS, GENES, V2_CACHE, V2_FIGURES,
    V2_RESULTS, api_key_present, get_api_key, load_json, save_csv, save_json,
)
from .transcripts_v2 import fetch_transcript_models

GRAD_DIR = V2_CACHE / "gradients"
GRAD_DIR.mkdir(parents=True, exist_ok=True)


def _one(client: Any, gene: str, model: dict[str, Any], cond: str, label: str, seq_len: int, length_name: str) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.interpretation import enhancer_scoring
    p = GRAD_DIR / f"{gene}_{cond.replace(':', '_')}_{length_name}.json"
    c = load_json(p)
    if c is not None:
        return c
    g = client.predict_interval_gradients(model["ensembl_id"], requested_output=dna_client_output(), sequence_length=seq_len, condition=cond)
    arr = np.asarray(g.gradients, dtype=float)
    per_pos = np.abs(np.nansum(arr, axis=-1))
    iv = g.interval
    tss = int(model["tss"])
    chrom = model["chrom"]
    # Top gradient peaks, spaced by at least 2 kb.
    order = np.argsort(per_pos)[::-1]
    peaks = []
    used = []
    for idx in order:
        pos = int(iv.start) + int(idx)
        if any(abs(pos - u) < 2000 for u in used):
            continue
        used.append(pos)
        peaks.append({"pos": pos, "gradient_score": float(per_pos[idx]), "distance_to_tss": int(pos - tss)})
        if len(peaks) >= 25:
            break
    # Tile candidates across the gradient interval, 1 kb tiles, every 1 kb.
    tiles = []
    tile_size = 1000
    start = int(iv.start) + 1000
    end = int(iv.end) - 1000
    for s in range(start, end - tile_size + 1, 1000):
        try:
            tiles.append(genome.Interval(chromosome=chrom, start=s, end=s + tile_size))
        except Exception:
            break
    top_tiles = []
    if tiles:
        try:
            scored = enhancer_scoring.score_enhancers(g, tiles, window_size=2400, sigma=300.0)
            cols = list(scored.columns)
            if "is_scored" in cols:
                scored = scored[scored["is_scored"] == True]
            scored = scored.dropna(subset=["gradient_score"]).sort_values("gradient_score", ascending=False).head(25)
            for _, row in scored.iterrows():
                s = int(row.get("start", row.get("interval_start", 0))); e = int(row.get("end", row.get("interval_end", 0)))
                if s == 0 and e == 0:
                    # fall back to interval objects if names differ
                    iv_obj = row.get("interval")
                    if iv_obj is not None:
                        s, e = int(iv_obj.start), int(iv_obj.end)
                mid = (s + e) // 2
                top_tiles.append({"start": s, "end": e, "gradient_score": float(row["gradient_score"]), "distance_to_tss": int(mid - tss), "columns": ";".join(cols)})
        except Exception as exc:
            top_tiles = [{"error": str(exc)[:200]}]
    out = {
        "gene": gene, "ensembl_id": model["ensembl_id"], "condition": cond, "condition_label": label,
        "sequence_length": int(seq_len), "length_name": length_name,
        "interval_start": int(iv.start), "interval_end": int(iv.end), "tss": tss,
        "scalar_score": float(g.scalar_score) if g.scalar_score is not None else None,
        "n_positions": int(len(per_pos)),
        "peak_score_max": float(per_pos.max()), "peak_score_mean": float(per_pos.mean()),
        "top_peaks": peaks, "top_tiles": top_tiles,
    }
    save_json(p, out)
    return out


def dna_client_output():
    from alphagenome.models.v2 import dna_client
    return dna_client.OutputType.RNA_SEQ


def main() -> None:
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for input gradients.")
    from alphagenome.models.v2 import dna_client
    models = fetch_transcript_models()
    client = dna_client.create(get_api_key(), timeout=240)
    tasks = []
    for gene, meta in GENES.items():
        m = models.get(gene)
        if not m:
            continue
        did = meta["domain_id"]
        dcond, dlabel = DISEASE_CONDITIONS[did]
        tasks.append((gene, m, dcond, dlabel, dna_client.SEQUENCE_LENGTH_100KB, "100kb"))
        tasks.append((gene, m, CONTROL_CONDITION[0], CONTROL_CONDITION[1], dna_client.SEQUENCE_LENGTH_100KB, "100kb"))
    results = []
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_one, client, *t): t for t in tasks}
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            t = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                print(f"[gradients] {t[0]} {t[3]} failed: {exc}", flush=True)
            if i % 4 == 0 or i == len(futs):
                print(f"[gradients] {i}/{len(futs)}", flush=True)
    rows = []
    tile_rows = []
    for r in results:
        tiles = r.get("top_tiles") or []
        valid_tiles = [t for t in tiles if "gradient_score" in t]
        top = valid_tiles[0] if valid_tiles else {}
        rows.append({
            "gene": r["gene"], "condition": r["condition"], "condition_label": r["condition_label"],
            "length": r["length_name"], "scalar_score": r["scalar_score"],
            "peak_score_max": r["peak_score_max"], "peak_score_mean": r["peak_score_mean"],
            "top_tile_start": top.get("start"), "top_tile_end": top.get("end"),
            "top_tile_score": top.get("gradient_score"), "top_tile_distance_to_tss": top.get("distance_to_tss"),
            "n_valued_tiles": len(valid_tiles),
        })
        for t in valid_tiles:
            tile_rows.append({"gene": r["gene"], "condition_label": r["condition_label"], "length": r["length_name"], **t})
    save_csv(V2_RESULTS / "enhancer_v2_summary.csv", pd.DataFrame(rows))
    save_csv(V2_RESULTS / "enhancer_v2_top_tiles.csv", pd.DataFrame(tile_rows))
    # Distance decay bucket summary across top tiles
    if tile_rows:
        td = pd.DataFrame(tile_rows)
        td["distance_bp"] = td["distance_to_tss"].abs()
        td["distance_bucket"] = pd.cut(td["distance_bp"], bins=[-1, 35000, 100000, 10**9], labels=["<35kb", "35-100kb", ">100kb"])
        dec = td.groupby(["condition_label", "distance_bucket"], observed=True)["gradient_score"].agg(["count", "median", "max"]).reset_index()
        save_csv(V2_RESULTS / "enhancer_v2_distance_decay.csv", dec)
    print("gradient rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
