"""Local motif in-silico mutagenesis and PWM attribution for v2 candidate SNVs.

This module does a sequence-level ISM experiment with JASPAR 2024 CORE vertebrate
non-redundant PFMs. It does NOT call AlphaGenome. For every candidate SNV it:
- fetches a +-30 bp GRCh38 reference window from the UCSC API,
- scores all JASPAR motifs on both strands as log-odds against a uniform background,
- computes the reference-vs-alternate motif score change at the variant,
- performs a local saturation ISM over +-10 bp and all three alternate bases,
- records the strongest motif changes and selected motif-level saturation scores.

PWM motif changes are computational predictions of motif affinity changes, not
experimental binding or splicing measurements. They do not establish causality.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from numpy.lib.stride_tricks import sliding_window_view

from .common_v2 import V1_DATA, V2_CACHE, V2_RESULTS, load_json, save_csv, save_json, slug

MOTIF_DIR = V2_CACHE / "motifs"
SEQ_DIR = V2_CACHE / "ism_seq"
for _p in (MOTIF_DIR, SEQ_DIR):
    _p.mkdir(parents=True, exist_ok=True)
JASPAR_URL = "https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
BASES = "ACGT"
BASE_IDX = {b: i for i, b in enumerate(BASES)}


def fetch_pfms(force: bool = False) -> list[dict[str, Any]]:
    path = MOTIF_DIR / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
    if force or not path.exists():
        r = requests.get(JASPAR_URL, timeout=60, headers={"User-Agent": "Freebuff-Research-v2/1.0"})
        r.raise_for_status()
        path.write_text(r.text, encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    raw: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in text.splitlines():
        if line.startswith(">"):
            if cur is not None:
                raw.append(cur)
            hdr = line[1:].split("\t")
            cur = {"matrix_id": hdr[0].strip(), "name": hdr[1].strip() if len(hdr) > 1 else hdr[0].strip(), "counts": {}}
        elif cur is not None:
            parts = line.strip().split()
            if not parts or parts[0].upper() not in BASES:
                continue
            nums = [int(x) for x in re.findall(r"-?\d+", line)]
            if nums:
                cur["counts"][parts[0].upper()] = nums
    if cur is not None:
        raw.append(cur)
    motifs: list[dict[str, Any]] = []
    for m in raw:
        if not all(b in m["counts"] for b in BASES):
            continue
        lens = {len(m["counts"][b]) for b in BASES}
        if len(lens) != 1:
            continue
        L = next(iter(lens))
        if L < 4:
            continue
        counts = np.array([m["counts"][b] for b in BASES], dtype=float)
        # JASPAR counts come from mixed sources with column depths from ~100 to >100k.
        # Normalise each column to frequencies first, then apply a probability-scale
        # pseudocount (0.05) so zero-count bases do not get absurd 15-20 bit penalties.
        colsum = counts.sum(axis=0, keepdims=True)
        freq = np.divide(counts, np.maximum(colsum, 1.0), out=np.full_like(counts, 0.25), where=colsum > 0)
        pseudo = 0.05
        ppm = (freq + pseudo) / (1.0 + 4.0 * pseudo)
        lo = np.log2(ppm / 0.25)
        rc = lo[::-1, ::-1]
        motifs.append({"matrix_id": m["matrix_id"], "name": m["name"], "strand": "+", "matrix": lo})
        motifs.append({"matrix_id": m["matrix_id"], "name": m["name"], "strand": "-", "matrix": rc})
    return motifs


def load_motifs() -> list[dict[str, Any]]:
    cache_path = MOTIF_DIR / "pfms_parsed_v2.json"
    sig = MOTIF_DIR / "JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
    if cache_path.exists() and sig.exists() and cache_path.stat().st_mtime >= sig.stat().st_mtime:
        cached = load_json(cache_path)
        if cached:
            return [{**m, "matrix": np.asarray(m["matrix"], dtype=float)} for m in cached]
    motifs = fetch_pfms()
    save_json(cache_path, [{**m, "matrix": m["matrix"].tolist()} for m in motifs])
    return motifs


def build_candidates() -> pd.DataFrame:
    rows = []
    for folder in ["domain1_cardiomyopathy", "domain2_retinal_dystrophy"]:
        d = pd.read_csv(V1_DATA / folder / "vus_shortlist.csv")
        for _, r in d.iterrows():
            rows.append({
                "variant_id": r["variant_id"], "gene": r["gene"], "chrom": r["chrom"],
                "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"], "title": r.get("title", ""),
                "source": "v1_shortlist",
            })
    v2 = pd.read_csv(V2_RESULTS / "vus_v2_shortlist.csv")
    for _, r in v2.iterrows():
        rows.append({
            "variant_id": r["variant_id"], "gene": r["gene"], "chrom": r["chrom"],
            "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"], "title": r.get("title", ""),
            "source": "v2_vus_shortlist",
        })
    df = pd.DataFrame(rows)
    df["chrom"] = df["chrom"].astype(str).map(lambda x: x if x.startswith("chr") else "chr" + x)
    df["variant_key"] = df["chrom"] + ":" + df["pos"].astype(str) + ":" + df["ref"] + ">" + df["alt"]
    df = df[df["ref"].str.len() == 1]
    df = df[df["alt"].str.len() == 1]
    agg = df.groupby("variant_key", as_index=False).agg({
        "variant_id": "first", "gene": "first", "chrom": "first", "pos": "first",
        "ref": "first", "alt": "first", "title": "first", "source": lambda s: ";".join(sorted(set(s))),
    })
    return agg


def fetch_sequence(chrom: str, pos: int, ref: str, flank: int = 30) -> dict[str, Any]:
    key = slug(chrom, pos, ref, "seq")
    path = SEQ_DIR / f"{key}.json"
    cached = load_json(path)
    if cached is not None and cached.get("dna"):
        return cached
    start0 = int(pos) - 1 - flank
    end0 = int(pos) - 1 + flank + 1
    out: dict[str, Any] = {"chrom": chrom, "start0": start0, "end0": end0}
    last = ""
    for attempt in range(4):
        try:
            r = requests.get(
                "https://api.genome.ucsc.edu/getData/sequence",
                params={"genome": "hg38", "chrom": chrom, "start": start0, "end": end0},
                timeout=30, headers={"User-Agent": "Freebuff-Research-v2/1.0"},
            )
            if r.status_code == 200:
                d = r.json()
                out["dna"] = str(d.get("dna", "")).upper()
                out["source"] = "UCSC hg38 getData/sequence"
                out["error"] = ""
                save_json(path, out)
                return out
            last = f"HTTP {r.status_code}: {r.text[:120]}"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5 * (attempt + 1))
    out["dna"] = ""
    out["error"] = last[:200]
    return out


def _score_variant_motifs(seq: str, v_idx: int, alt_base: str, motifs: list[dict[str, Any]], local_flank: int = 10) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seq_idx = np.array([BASE_IDX.get(b, -1) for b in seq], dtype=int)
    if (seq_idx < 0).any():
        return [], []
    N = len(seq)
    ref_base = seq_idx[v_idx]
    alt_idx = BASE_IDX[alt_base.upper()]
    local_positions = list(range(max(0, v_idx - local_flank), min(N - 1, v_idx + local_flank) + 1))
    local_arr = np.asarray(local_positions, dtype=int)
    pos_to_row = {p: i for i, p in enumerate(local_positions)}
    P = len(local_positions)
    best_abs = np.full((P, 4), -1.0, dtype=float)
    best_delta = np.zeros((P, 4), dtype=float)
    best_mid = np.empty((P, 4), dtype=object)
    best_name = np.empty((P, 4), dtype=object)
    best_strand = np.empty((P, 4), dtype=object)
    best_offset = np.full((P, 4), -1, dtype=int)
    rel_threshold = 0.8
    direct_hits: list[dict[str, Any]] = []
    for motif in motifs:
        mat = motif["matrix"]
        L = mat.shape[1]
        if L > N:
            continue
        # Precompute window scores for this motif once.
        windows = sliding_window_view(seq_idx, L)
        scores = np.zeros(windows.shape[0], dtype=float)
        for o in range(L):
            scores += mat[windows[:, o], o]
        min_score = float(mat.min(axis=0).sum())
        max_score = float(mat.max(axis=0).sum())
        span = max(max_score - min_score, 1e-9)
        # Direct variant effect on motifs that actually match the local sequence
        # in the reference or alternate state (relative-score threshold 0.8).
        best_m = None
        for o in range(L):
            w = v_idx - o
            if w < 0 or w > N - L:
                continue
            delta = float(mat[alt_idx, o] - mat[ref_base, o])
            ref_score = float(scores[w])
            alt_score = ref_score + delta
            ref_rel = (ref_score - min_score) / span
            alt_rel = (alt_score - min_score) / span
            match_rel = max(ref_rel, alt_rel)
            if match_rel < rel_threshold:
                continue
            if best_m is None or match_rel > best_m["_match_rel"] + 1e-12 or (
                abs(match_rel - best_m["_match_rel"]) <= 1e-12 and abs(delta) > abs(best_m["delta_bits"])
            ):
                best_m = {
                    "motif_id": motif["matrix_id"], "motif_name": motif["name"], "strand": motif["strand"],
                    "delta_bits": delta, "ref_score_bits": ref_score, "alt_score_bits": alt_score,
                    "ref_relative_score": ref_rel, "alt_relative_score": alt_rel,
                    "match_relative_score": match_rel, "variant_offset_in_motif": o, "_match_rel": match_rel,
                }
        if best_m is not None:
            best_m.pop("_match_rel", None)
            direct_hits.append(best_m)
        # Local saturation ISM: only motif windows that pass the same match threshold.
        for o in range(L):
            ps = local_arr[(local_arr >= o) & (local_arr <= N - L + o)]
            if len(ps) == 0:
                continue
            w = ps - o
            rs = scores[w]
            ref_rel_w = (rs - min_score) / span
            rbs = seq_idx[ps]
            deltas = mat[:, o][None, :] - mat[rbs, o][:, None]
            absd = np.abs(deltas)
            alt_rel_w = (rs[:, None] + deltas - min_score) / span
            ok = np.maximum(ref_rel_w[:, None], alt_rel_w) >= rel_threshold
            rows = np.asarray([pos_to_row[int(p)] for p in ps], dtype=int)
            for ab in range(4):
                valid = (rbs != ab) & ok[:, ab] & (absd[:, ab] > best_abs[rows, ab])
                if not valid.any():
                    continue
                rr = rows[valid]
                best_abs[rr, ab] = absd[valid, ab]
                best_delta[rr, ab] = deltas[valid, ab]
                best_mid[rr, ab] = motif["matrix_id"]
                best_name[rr, ab] = motif["name"]
                best_strand[rr, ab] = motif["strand"]
                best_offset[rr, ab] = o
    # Sort direct motif hits by absolute change, then by match quality.
    direct_hits.sort(key=lambda x: (abs(x["delta_bits"]), x.get("match_relative_score", 0.0)), reverse=True)
    sat_rows = []
    for i, p in enumerate(local_positions):
        rb = seq_idx[p]
        for ab in range(4):
            if ab == rb:
                continue
            if best_abs[i, ab] < 0:
                continue
            sat_rows.append({
                "position_offset_from_variant": int(p - v_idx),
                "position": int(p), "ref_base": BASES[rb], "alt_base": BASES[ab],
                "max_abs_delta_bits": float(best_abs[i, ab]), "best_delta_bits": float(best_delta[i, ab]),
                "best_motif_id": best_mid[i, ab], "best_motif_name": best_name[i, ab],
                "best_motif_strand": best_strand[i, ab], "variant_offset_in_motif": int(best_offset[i, ab]),
            })
    return direct_hits, sat_rows


def run(flank: int = 30, local_flank: int = 10) -> pd.DataFrame:
    candidates = build_candidates()
    motifs = load_motifs()
    print(f"[motif] candidates={len(candidates)} motifs_both_strands={len(motifs)}", flush=True)
    summary_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    sat_all: list[dict[str, Any]] = []
    for i, r in candidates.iterrows():
        seqinfo = fetch_sequence(r["chrom"], int(r["pos"]), r["ref"], flank=flank)
        rec = {
            "variant_key": r["variant_key"], "variant_id": r["variant_id"], "gene": r["gene"],
            "source": r["source"], "chrom": r["chrom"], "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"],
            "title": r["title"], "sequence_ok": False, "ref_matches_genome": False, "sequence_error": seqinfo.get("error", ""),
            "top_motif_id": None, "top_motif_name": None, "top_motif_strand": None,
            "top_delta_bits": None, "top_abs_delta_bits": None, "top_direction": None,
            "top_ref_score_bits": None, "top_alt_score_bits": None,
            "top_ref_relative_score": None, "top_alt_relative_score": None,
            "n_motif_hits_abs_ge2": 0, "n_motif_hits_abs_ge3": 0, "n_matched_motifs": 0,
            "local_ism_best_abs_delta_bits": None, "local_ism_best_position_offset": None,
            "local_ism_best_alt_base": None, "local_ism_best_motif_id": None,
        }
        seq = seqinfo.get("dna", "")
        v_idx = flank
        if seq and len(seq) == 2 * flank + 1 and seq[v_idx] == str(r["ref"]).upper():
            rec["sequence_ok"] = True
            rec["ref_matches_genome"] = True
            hits, sat = _score_variant_motifs(seq, v_idx, str(r["alt"]).upper(), motifs, local_flank=local_flank)
            if hits:
                top = hits[0]
                rec["top_motif_id"] = top["motif_id"]
                rec["top_motif_name"] = top["motif_name"]
                rec["top_motif_strand"] = top["strand"]
                rec["top_delta_bits"] = top["delta_bits"]
                rec["top_abs_delta_bits"] = abs(top["delta_bits"])
                rec["top_direction"] = "gain" if top["delta_bits"] > 0 else ("loss" if top["delta_bits"] < 0 else "none")
                rec["top_ref_score_bits"] = top.get("ref_score_bits")
                rec["top_alt_score_bits"] = top.get("alt_score_bits")
                rec["top_ref_relative_score"] = top.get("ref_relative_score")
                rec["top_alt_relative_score"] = top.get("alt_relative_score")
                rec["n_matched_motifs"] = int(len(hits))
                rec["n_motif_hits_abs_ge2"] = int(sum(1 for x in hits if abs(x["delta_bits"]) >= 2.0))
                rec["n_motif_hits_abs_ge3"] = int(sum(1 for x in hits if abs(x["delta_bits"]) >= 3.0))
                for h in hits[:10]:
                    top_rows.append({
                        "variant_key": r["variant_key"], "variant_id": r["variant_id"], "gene": r["gene"],
                        "source": r["source"], "title": r["title"], **h,
                        "abs_delta_bits": abs(h["delta_bits"]),
                        "direction": "gain" if h["delta_bits"] > 0 else ("loss" if h["delta_bits"] < 0 else "none"),
                    })
            if sat:
                best_s = max(sat, key=lambda x: x["max_abs_delta_bits"])
                rec["local_ism_best_abs_delta_bits"] = best_s["max_abs_delta_bits"]
                rec["local_ism_best_position_offset"] = best_s["position_offset_from_variant"]
                rec["local_ism_best_alt_base"] = best_s["alt_base"]
                rec["local_ism_best_motif_id"] = best_s["best_motif_id"]
                for s in sat:
                    sat_all.append({
                        "variant_key": r["variant_key"], "variant_id": r["variant_id"], "gene": r["gene"],
                        "source": r["source"], **s,
                    })
        elif seq:
            rec["sequence_error"] = f"ref_mismatch_at_center:{seq[v_idx]}!={str(r['ref']).upper()}"
        summary_rows.append(rec)
        if (i + 1) % 8 == 0 or i + 1 == len(candidates):
            print(f"[motif] {i + 1}/{len(candidates)}", flush=True)
    summary = pd.DataFrame(summary_rows)
    top = pd.DataFrame(top_rows)
    sat_df = pd.DataFrame(sat_all)
    save_csv(V2_RESULTS / "ism_motif_summary.csv", summary)
    save_csv(V2_RESULTS / "ism_motif_top_hits.csv", top)
    save_csv(V2_RESULTS / "ism_motif_saturation.csv", sat_df)
    out_summary = {
        "n_candidates": int(len(summary)),
        "n_sequence_ok": int(summary["sequence_ok"].sum()),
        "n_ref_matches_genome": int(summary["ref_matches_genome"].sum()),
        "n_motifs_both_strands": int(len(motifs)),
        "n_unique_motif_ids": int(len({m["matrix_id"] for m in motifs})),
        "flank_bp": flank,
        "local_ism_flank_bp": local_flank,
        "database": "JASPAR 2024 CORE vertebrates non-redundant PFMs",
        "ppm_pseudocount_probability": 0.05,
        "background": "uniform 0.25",
        "relative_score_hit_threshold": 0.8,
        "n_top_delta_at_pseudocount_cap": int((pd.to_numeric(summary["top_abs_delta_bits"], errors="coerce") >= 4.3923).sum()),
        "n_local_ism_at_pseudocount_cap": int((pd.to_numeric(summary.get("local_ism_best_abs_delta_bits"), errors="coerce") >= 4.3923).sum()),
        "notes": [
            "Sequence-level PWM in-silico mutagenesis, not AlphaGenome ISM and not experimental binding data.",
            "Delta bits are alt minus ref log-odds motif score for the strongest overlapping window.",
            "Many top deltas hit the pseudocount cap (~4.392 bits); treat motif rankings as exploratory, not quantitative affinity estimates.",
            "Motif affinity changes do not establish splicing or regulatory causality.",
        ],
    }
    save_json(V2_RESULTS / "ism_motif_summary.json", out_summary)
    print(out_summary, flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flank", type=int, default=30)
    ap.add_argument("--local-flank", type=int, default=10)
    args = ap.parse_args()
    run(flank=args.flank, local_flank=args.local_flank)
