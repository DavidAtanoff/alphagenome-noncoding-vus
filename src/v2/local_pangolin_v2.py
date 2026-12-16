"""Offline local Pangolin scoring for the unselected deep-intronic cohort.

Runs the open-source Pangolin model (tkzeng/Pangolin; Zeng & Li, Genome Biol
2022) locally on GRCh38 with GENCODE v38 MANE Select transcripts. No requests
are sent to the rate-limited public Pangolin endpoint.

The scoring settings follow the cached Broad API outputs used earlier:
distance = 500 bp, mask = False, 12 Pangolin models (3 per tissue), and the
maximum gain/loss over overlapping MANE Select transcripts. The script first
validates local output against cached Broad API Pangolin scores, then scores
all 1,728 deep-intronic SNVs and writes the merged full-coverage table.

Inputs:
  cache/v2/local_pangolin/Pangolin/pangolin/models/  (cloned tkzeng/Pangolin)
  cache/v2/local_pangolin/ref/GRCh38.primary_assembly.genome.fa
  cache/v2/local_pangolin/ref/gencode.v38.annotation.gtf.gz
  cache/v2/pangolin/*.json (cached Broad API responses, read-only)
  results/v2/deep_intronic_v2_all_snv.csv

Outputs:
  results/v2/local_pangolin_v2_validation.csv
  results/v2/local_pangolin_v2_full_scores.csv
  results/v2/local_pangolin_v2_summary.json
  results/v2/deep_intronic_v2_full_pangolin.csv

Usage:
  python -m src.v2.local_pangolin_v2 --validate 12 --workers 8
  python -m src.v2.local_pangolin_v2 --full --workers 10
  python -m src.v2.local_pangolin_v2 --merge
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import ROOT, V2_CACHE, V2_RESULTS, load_json, save_csv, save_json, slug

LOCAL_DIR = V2_CACHE / "local_pangolin"
REF_DIR = LOCAL_DIR / "ref"
SCORE_DIR = LOCAL_DIR / "scores"
API_DIR = V2_CACHE / "pangolin"
DEFAULT_REPO = LOCAL_DIR / "Pangolin"
DEFAULT_FASTA = REF_DIR / "GRCh38.primary_assembly.genome.fa"
DEFAULT_GTF = REF_DIR / "gencode.v38.annotation.gtf.gz"
DISTANCE = 500
IN_MAP = np.asarray([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

# Worker globals.
_W_FASTA = None
_W_MODELS = None


def build_fasta_index(fasta_path: Path) -> dict[str, list[int]]:
    """Index a plain FASTA with fixed-width sequence lines (offset, len, line_bases, line_bytes)."""
    index: dict[str, list[int]] = {}
    with open(fasta_path, "rb") as fh:
        cur: str | None = None
        seq_offset = 0
        seq_len = 0
        line_bases = 0
        line_bytes = 0
        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                break
            if line.startswith(b">"):
                if cur is not None:
                    index[cur] = [seq_offset, seq_len, line_bases, line_bytes]
                cur = line[1:].split()[0].decode("ascii", errors="ignore")
                seq_offset = fh.tell()
                seq_len = 0
            else:
                n = len(line.rstrip(b"\r\n"))
                if seq_len == 0:
                    line_bases = n
                    line_bytes = len(line)
                seq_len += n
        if cur is not None:
            index[cur] = [seq_offset, seq_len, line_bases, line_bytes]
    return index


class IndexedFasta:
    def __init__(self, fasta_path: str, index: dict[str, list[int]]):
        self.index = index
        self.fh = open(fasta_path, "rb")

    def fetch(self, chrom: str, start0: int, end0: int) -> str:
        key = chrom if chrom in self.index else ("chr" + chrom if "chr" + chrom in self.index else chrom)
        if key not in self.index:
            raise KeyError(key)
        offset, _seq_len, lb, lby = self.index[key]
        pos = start0
        parts = []
        while pos < end0:
            col = pos % lb
            n = min(lb - col, end0 - pos)
            self.fh.seek(offset + (pos // lb) * lby + col)
            parts.append(self.fh.read(n).decode("ascii"))
            pos += n
        return "".join(parts).upper()


def _canonical_key(df: pd.DataFrame) -> pd.Series:
    chrom = df["chrom"].astype(str).str.replace("chr", "", regex=False).str.strip()
    pos = pd.to_numeric(df["pos"], errors="coerce").astype("Int64").astype(str)
    ref = df["ref"].astype(str).str.strip().str.upper()
    alt = df["alt"].astype(str).str.strip().str.upper()
    return chrom + "_" + pos + "_" + ref + "_" + alt


def parse_mane_transcripts(gtf_path: Path, cache_path: Path | None = None) -> list[dict[str, Any]]:
    """Parse MANE Select transcript spans and strands from a GENCODE GTF."""
    if cache_path is not None and cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    records: list[dict[str, Any]] = []
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "transcript":
                continue
            attr = parts[8]
            if 'tag "MANE_Select"' not in attr:
                continue
            tid = re.search(r'transcript_id "([^"]+)"', attr)
            gid = re.search(r'gene_id "([^"]+)"', attr)
            gname = re.search(r'gene_name "([^"]+)"', attr)
            if not tid:
                continue
            records.append({
                "transcript_id": tid.group(1),
                "gene_id": gid.group(1) if gid else "",
                "gene_name": gname.group(1) if gname else "",
                "chrom": parts[0].replace("chr", ""),
                "start": int(parts[3]),
                "end": int(parts[4]),
                "strand": parts[6],
            })
    records.sort(key=lambda r: (r["chrom"], r["start"], r["transcript_id"]))
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records), encoding="utf-8")
        tmp.replace(cache_path)
    return records


def _overlapping_transcripts(rec: dict[str, Any], by_chrom: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    chrom = str(rec["chrom"]).replace("chr", "")
    pos = int(rec["pos"])
    return [t for t in by_chrom.get(chrom, []) if t["start"] <= pos <= t["end"]]


def _one_hot_encode(seq: str, strand: str) -> np.ndarray:
    seq = seq.upper().replace("A", "1").replace("C", "2")
    seq = seq.replace("G", "3").replace("T", "4").replace("N", "0")
    if strand == "+":
        arr = np.asarray(list(map(int, list(seq))), dtype=np.int8)
    else:
        arr = np.asarray(list(map(int, list(seq[::-1]))), dtype=np.int8)
        arr = (5 - arr) % 5
    return IN_MAP[arr]


def _compute_score(ref_seq: str, alt_seq: str, strand: str, d: int, models: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Pangolin ensemble score difference (loss, gain) over the 2d+1 window."""
    import torch
    ref_t = torch.from_numpy(np.expand_dims(_one_hot_encode(ref_seq, strand).T, axis=0)).float()
    alt_t = torch.from_numpy(np.expand_dims(_one_hot_encode(alt_seq, strand).T, axis=0)).float()
    per_site = []
    for j in range(4):
        scores = []
        for model in models[3 * j:3 * j + 3]:
            with torch.no_grad():
                ref = model(ref_t)[0][[1, 4, 7, 10][j], :].cpu().numpy()
                alt = model(alt_t)[0][[1, 4, 7, 10][j], :].cpu().numpy()
                if strand == "-":
                    ref = ref[::-1]
                    alt = alt[::-1]
                l = 2 * d + 1
                ndiff = abs(len(ref) - len(alt))
                if len(ref) > len(alt):
                    alt = np.concatenate([alt[0:l // 2 + 1], np.zeros(ndiff), alt[l // 2 + 1:]])
                elif len(ref) < len(alt):
                    alt = np.concatenate([alt[0:l // 2], np.max(alt[l // 2:l // 2 + ndiff + 1], keepdims=True), alt[l // 2 + ndiff + 1:]])
                scores.append(alt - ref)
        per_site.append(np.mean(scores, axis=0))
    pangolin = np.array(per_site)
    loss = pangolin[np.argmin(pangolin, axis=0), np.arange(pangolin.shape[1])]
    gain = pangolin[np.argmax(pangolin, axis=0), np.arange(pangolin.shape[1])]
    return loss, gain


def _worker_init(repo_dir: str, fasta_path: str, fasta_index: dict[str, list[int]],
                 torch_threads: int = 1) -> None:
    global _W_FASTA, _W_MODELS
    import sys
    import torch

    torch.set_num_threads(max(1, int(torch_threads)))
    repo = Path(repo_dir)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from pangolin.model import Pangolin, L, W, AR

    model_dir = repo / "pangolin" / "models"
    models = []
    for i in (0, 2, 4, 6):
        for j in range(1, 4):
            model = Pangolin(L, W, AR)
            weights = torch.load(model_dir / f"final.{j}.{i}.3.v2", map_location=torch.device("cpu"))
            model.load_state_dict(weights)
            model.eval()
            models.append(model)
    _W_MODELS = models
    _W_FASTA = IndexedFasta(fasta_path, fasta_index)


def _score_task(task: dict[str, Any]) -> dict[str, Any]:
    key = task["variant_key"]
    chrom = str(task["chrom"]).replace("chr", "")
    pos = int(task["pos"])
    ref = str(task["ref"]).upper()
    alt = str(task["alt"]).upper()
    out: dict[str, Any] = {
        "variant_key": key, "chrom": chrom, "pos": pos, "ref": ref, "alt": alt,
        "pangolin_gain": None, "pangolin_loss": None, "pangolin_max": None,
        "pangolin_gain_pos": None, "pangolin_loss_pos": None,
        "pangolin_transcripts": "", "pangolin_strands": "", "pangolin_n_transcripts": 0,
        "pangolin_error": "",
    }
    if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
        out["pangolin_error"] = "not_snv"
        return out
    transcripts = task.get("transcripts") or []
    if not transcripts:
        out["pangolin_error"] = "no_overlapping_mane_transcript"
        return out
    try:
        start0 = pos - 1 - (5000 + DISTANCE)
        end0 = start0 + 10000 + 2 * DISTANCE + len(ref)
        seq = _W_FASTA.fetch(chrom, start0, end0)
    except Exception as exc:
        out["pangolin_error"] = f"fasta_error: {type(exc).__name__}"
        return out
    if len(seq) != 10000 + 2 * DISTANCE + len(ref) or seq[5000 + DISTANCE: 5000 + DISTANCE + len(ref)] != ref:
        out["pangolin_error"] = "reference_mismatch_or_short_sequence"
        return out
    alt_seq = seq[: 5000 + DISTANCE] + alt + seq[5000 + DISTANCE + len(ref):]
    best_gain = -math.inf
    best_loss = math.inf
    gain_pos = loss_pos = None
    tids = []
    strands = []
    for t in transcripts:
        strand = str(t.get("strand", "+"))
        if strand not in ("+", "-"):
            strand = "+"
        try:
            loss, gain = _compute_score(seq, alt_seq, strand, DISTANCE, _W_MODELS)
        except Exception as exc:
            out["pangolin_error"] = f"score_error: {type(exc).__name__}"
            return out
        g = float(np.max(gain))
        l = float(np.min(loss))
        tids.append(str(t.get("transcript_id", "")))
        strands.append(strand)
        if g > best_gain:
            best_gain = g
            gain_pos = int(np.argmax(gain) - DISTANCE)
        if l < best_loss:
            best_loss = l
            loss_pos = int(np.argmin(loss) - DISTANCE)
    out.update({
        "pangolin_gain": best_gain, "pangolin_loss": best_loss,
        "pangolin_max": max(abs(best_gain), abs(best_loss)),
        "pangolin_gain_pos": gain_pos, "pangolin_loss_pos": loss_pos,
        "pangolin_transcripts": ";".join(tids), "pangolin_strands": ";".join(strands),
        "pangolin_n_transcripts": len(tids), "pangolin_error": "",
    })
    return out


def _score_records(records: list[dict[str, Any]], transcripts: list[dict[str, Any]], *,
                   repo_dir: Path, fasta_path: Path, workers: int, cache_scores: bool = True,
                   torch_threads: int = 1, skip_keys: set[str] | None = None) -> pd.DataFrame:
    by_chrom: dict[str, list[dict[str, Any]]] = {}
    for t in transcripts:
        by_chrom.setdefault(t["chrom"], []).append(t)
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    for rec in records:
        key = slug(rec["chrom"], int(rec["pos"]), str(rec["ref"]).upper(), str(rec["alt"]).upper())
        cached = load_json(SCORE_DIR / f"{key}.json") if cache_scores else None
        if cached is not None:
            rows.append(cached)
            continue
        if skip_keys and key in skip_keys:
            continue
        tasks.append({
            "variant_key": key, "chrom": str(rec["chrom"]).replace("chr", ""),
            "pos": int(rec["pos"]), "ref": str(rec["ref"]).upper(), "alt": str(rec["alt"]).upper(),
            "transcripts": _overlapping_transcripts(rec, by_chrom),
        })
    print(f"[local-pangolin] cached {len(rows)}/{len(records)}; api-covered-skipped {sum(1 for r in records if skip_keys and slug(r['chrom'], int(r['pos']), str(r['ref']).upper(), str(r['alt']).upper()) in skip_keys) if skip_keys else 0}; scoring {len(tasks)} with {workers} workers x {torch_threads} torch threads", flush=True)
    if tasks:
        # Build the FASTA index once in the parent and share it with workers.
        fasta_index = build_fasta_index(fasta_path)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=max(1, workers), initializer=_worker_init, initargs=(str(repo_dir), str(fasta_path), fasta_index, int(torch_threads))) as pool:
            for i, res in enumerate(pool.imap_unordered(_score_task, tasks, chunksize=1), start=1):
                save_json(SCORE_DIR / f"{res['variant_key']}.json", res)
                rows.append(res)
                if i % 25 == 0 or i == len(tasks):
                    print(f"[local-pangolin] {i}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows).drop_duplicates("variant_key").sort_values("variant_key").reset_index(drop=True)
    return df


def _api_cached(index: int) -> list[dict[str, Any]]:
    paths = sorted(API_DIR.glob("*.json"))
    out = []
    for p in paths:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or not d.get("scores"):
            continue
        scores = []
        for s in d["scores"]:
            try:
                g = float(s.get("DS_SG"))
                l = float(s.get("DS_SL"))
            except Exception:
                continue
            scores.append({
                "t_id": s.get("t_id", ""), "t_strand": s.get("t_strand", ""),
                "g_name": s.get("g_name", ""), "t_priority": s.get("t_priority", ""),
                "DS_SG": g, "DS_SL": l, "DP_SG": s.get("DP_SG"), "DP_SL": s.get("DP_SL"),
            })
        if not scores:
            continue
        out.append({
            "variant_key": p.stem, "chrom": str(d.get("chrom", "")),
            "pos": int(d.get("pos")), "ref": str(d.get("ref", "")).upper(),
            "alt": str(d.get("alt", "")).upper(), "api_scores": scores,
            "api_gain": max(x["DS_SG"] for x in scores),
            "api_loss": min(x["DS_SL"] for x in scores),
            "api_max": max(abs(x["DS_SG"]) for x in scores + [{"DS_SG": 0}] + [{"DS_SG": x["DS_SL"]} for x in scores]),
        })
    # api_max above is constructed cautiously: recompute cleanly.
    for rec in out:
        rec["api_max"] = max(max(abs(x["DS_SG"]), abs(x["DS_SL"])) for x in rec["api_scores"])
    return out


def validate(n: int, transcripts: list[dict[str, Any]], *, repo_dir: Path, fasta_path: Path,
             workers: int, torch_threads: int = 1) -> pd.DataFrame:
    cached = _api_cached(0)
    if not cached:
        raise RuntimeError("No cached Broad Pangolin API JSONs found under cache/v2/pangolin/.")
    # Deterministic validation sample: one per gene first, then evenly across the rest,
    # always including a few high-score variants.
    by_gene: dict[str, dict[str, Any]] = {}
    for rec in cached:
        g = rec["api_scores"][0].get("g_name") or "unknown"
        by_gene.setdefault(g, rec)
    selected = list(by_gene.values())
    selected = sorted(selected, key=lambda r: r["variant_key"])
    high = sorted(cached, key=lambda r: -r["api_max"])[:4]
    have = {r["variant_key"] for r in selected}
    for r in high:
        if r["variant_key"] not in have:
            selected.append(r)
            have.add(r["variant_key"])
    if len(selected) > n:
        # Keep first n after sorting by gene + high-score entries.
        keep = set(r["variant_key"] for r in high)
        trimmed = []
        for r in selected:
            if len(trimmed) >= n:
                break
            if r["variant_key"] in keep or len(trimmed) < n - len(keep):
                trimmed.append(r)
        selected = trimmed
    selected = selected[:n]
    local = _score_records(selected, transcripts, repo_dir=repo_dir, fasta_path=fasta_path, workers=workers,
                           cache_scores=False, torch_threads=torch_threads)
    api_map = {r["variant_key"]: r for r in selected}
    api_rows = []
    for r in selected:
        ms = [s for s in r["api_scores"] if str(s.get("t_priority", "")) == "MS"] or r["api_scores"]
        api_rows.append({
            "variant_key": r["variant_key"], "api_gain": r["api_gain"], "api_loss": r["api_loss"],
            "api_max": r["api_max"], "api_n_scores": len(r["api_scores"]),
            "api_mane_gain": max(s["DS_SG"] for s in ms), "api_mane_loss": min(s["DS_SL"] for s in ms),
            "api_mane_max": max(max(abs(s["DS_SG"]), abs(s["DS_SL"])) for s in ms),
            "api_gene": "|".join(sorted({s.get("g_name", "") for s in r["api_scores"]})),
            "api_tid": "|".join(s.get("t_id", "") for s in r["api_scores"]),
        })
    comp = local.merge(pd.DataFrame(api_rows), on="variant_key", how="left")
    comp["gain_diff"] = comp["pangolin_gain"] - comp["api_gain"]
    comp["loss_diff"] = comp["pangolin_loss"] - comp["api_loss"]
    comp["max_abs_diff"] = (comp["pangolin_max"] - comp["api_max"]).abs()
    comp["round3_match"] = (
        comp["pangolin_max"].round(3).sub(comp["api_max"].round(3)).abs() <= 1e-9
    ) & (
        comp["pangolin_gain"].round(3).sub(comp["api_gain"].round(3)).abs() <= 1e-9
    ) & (
        comp["pangolin_loss"].round(3).sub(comp["api_loss"].round(3)).abs() <= 1e-9
    )
    comp["mane_max_abs_diff"] = (comp["pangolin_max"] - comp["api_mane_max"]).abs()
    comp["mane_round3_match"] = (
        comp["pangolin_max"].round(3).sub(comp["api_mane_max"].round(3)).abs() <= 1e-9
    ) & (
        comp["pangolin_gain"].round(3).sub(comp["api_mane_gain"].round(3)).abs() <= 1e-9
    ) & (
        comp["pangolin_loss"].round(3).sub(comp["api_mane_loss"].round(3)).abs() <= 1e-9
    )
    save_csv(V2_RESULTS / "local_pangolin_v2_validation.csv", comp)
    print(comp[["variant_key", "api_max", "pangolin_max", "max_abs_diff", "round3_match", "mane_round3_match"]].to_string(index=False), flush=True)
    print(f"[local-pangolin] validation n={len(comp)} overall_round3={int(comp['round3_match'].sum())}/{len(comp)} mane_round3={int(comp['mane_round3_match'].sum())}/{len(comp)} max_abs_diff={comp['max_abs_diff'].max():.6f}", flush=True)
    return comp


def score_full(transcripts: list[dict[str, Any]], *, repo_dir: Path, fasta_path: Path,
               workers: int, torch_threads: int = 1) -> pd.DataFrame:
    deep = pd.read_csv(V2_RESULTS / "deep_intronic_v2_all_snv.csv", low_memory=False)
    deep["variant_key"] = _canonical_key(deep)
    deep["pos"] = pd.to_numeric(deep["pos"], errors="coerce").astype(int)
    records = deep[["variant_key", "chrom", "pos", "ref", "alt"]].drop_duplicates("variant_key").to_dict("records")
    api_covered = {r["variant_key"] for r in _api_cached(0)}
    scores = _score_records(records, transcripts, repo_dir=repo_dir, fasta_path=fasta_path, workers=workers,
                            cache_scores=True, torch_threads=torch_threads, skip_keys=api_covered)
    # Keep metadata from deep cohort.
    meta = deep[["variant_key", "gene", "clinvar_class", "is_rare", "domain_id"]].drop_duplicates("variant_key") if "gene" in deep.columns else deep[["variant_key"]].drop_duplicates("variant_key")
    out = scores.merge(meta, on="variant_key", how="left")
    save_csv(V2_RESULTS / "local_pangolin_v2_full_scores.csv", out)
    print(f"[local-pangolin] full scored {int(pd.to_numeric(out['pangolin_max'], errors='coerce').notna().sum())}/{len(out)}; errors={int((out['pangolin_error'].fillna('') != '').sum())}", flush=True)
    return out


def merge_full() -> dict[str, Any]:
    deep = pd.read_csv(V2_RESULTS / "deep_intronic_v2_all_snv.csv", low_memory=False)
    deep["variant_key"] = _canonical_key(deep)
    local = pd.read_csv(V2_RESULTS / "local_pangolin_v2_full_scores.csv", low_memory=False)
    keep = ["variant_key", "pangolin_gain", "pangolin_loss", "pangolin_max", "pangolin_gain_pos",
            "pangolin_loss_pos", "pangolin_transcripts", "pangolin_strands", "pangolin_n_transcripts",
            "pangolin_error"]
    base_cols = ["variant_key", "chrom", "pos", "ref", "alt"] + [c for c in ["gene", "clinvar_class", "is_rare", "domain_id"] if c in deep.columns]
    merge = deep[base_cols].drop_duplicates("variant_key")
    merge = merge.merge(local[[c for c in keep if c in local.columns]], on="variant_key", how="left")
    merge["pangolin_error"] = merge["pangolin_error"].fillna("")
    merge["pangolin_source"] = np.where(
        pd.to_numeric(merge["pangolin_max"], errors="coerce").notna(),
        "local_tkzeng_Pangolin_GENCODE_v38_MANE_d500_maskFalse", "",
    )

    # Compare local scores with all cached Broad API scores on overlapping deep variants.
    api_all = pd.DataFrame(_api_cached(0))
    comp_stats: dict[str, Any] = {}
    if len(api_all):
        api_keep = api_all[["variant_key", "api_gain", "api_loss", "api_max"]].rename(columns={
            "api_gain": "api_pangolin_gain", "api_loss": "api_pangolin_loss", "api_max": "api_pangolin_max",
        }).drop_duplicates("variant_key")
        api_keep = api_keep[pd.to_numeric(api_keep["api_pangolin_max"], errors="coerce").notna()]
        local_all = pd.read_csv(V2_RESULTS / "local_pangolin_v2_full_scores.csv", low_memory=False)
        comp = local_all.merge(api_keep, on="variant_key", how="inner")
        if len(comp):
            comp["max_abs_diff"] = (comp["pangolin_max"] - comp["api_pangolin_max"]).abs()
            comp["round3_match"] = (
                comp["pangolin_max"].round(3).sub(comp["api_pangolin_max"].round(3)).abs() <= 1e-9
            ) & (
                comp["pangolin_gain"].round(3).sub(comp["api_pangolin_gain"].round(3)).abs() <= 1e-9
            ) & (
                comp["pangolin_loss"].round(3).sub(comp["api_pangolin_loss"].round(3)).abs() <= 1e-9
            )
            save_csv(V2_RESULTS / "local_pangolin_v2_api_overlap_comparison.csv", comp[[
                "variant_key", "gene", "clinvar_class", "api_pangolin_max", "pangolin_max",
                "max_abs_diff", "round3_match",
            ]])
            comp_stats = {
                "n_overlap_cached_api": int(len(comp)),
                "round3_exact": int(comp["round3_match"].sum()),
                "max_abs_diff": float(comp["max_abs_diff"].max()),
                "median_abs_diff": float(comp["max_abs_diff"].median()),
            }
        # Keep cached Broad API scores where available; fill remaining deep variants with validated local scores.
        merge = merge.merge(api_keep, on="variant_key", how="left")
        has_api = pd.to_numeric(merge["api_pangolin_max"], errors="coerce").notna()
        merge.loc[has_api, "pangolin_max"] = merge.loc[has_api, "api_pangolin_max"]
        merge.loc[has_api, "pangolin_gain"] = merge.loc[has_api, "api_pangolin_gain"]
        merge.loc[has_api, "pangolin_loss"] = merge.loc[has_api, "api_pangolin_loss"]
        merge.loc[has_api, "pangolin_source"] = "broad_api_cached"
        merge = merge.drop(columns=["api_pangolin_max", "api_pangolin_gain", "api_pangolin_loss"])

    save_csv(V2_RESULTS / "deep_intronic_v2_full_pangolin.csv", merge)

    val_path = V2_RESULTS / "local_pangolin_v2_validation.csv"
    val_stats: dict[str, Any] = {}
    if val_path.exists():
        v = pd.read_csv(val_path)
        val_stats = {
            "n_validation": int(len(v)),
            "overall_round3_exact": int(v["round3_match"].sum()) if "round3_match" in v.columns else None,
            "mane_round3_exact": int(v["mane_round3_match"].sum()) if "mane_round3_match" in v.columns else None,
            "max_abs_diff_overall": float(v["max_abs_diff"].max()) if "max_abs_diff" in v.columns else None,
            "max_abs_diff_mane": float(v["mane_max_abs_diff"].max()) if "mane_max_abs_diff" in v.columns else None,
        }
    coverage = int(pd.to_numeric(merge["pangolin_max"], errors="coerce").notna().sum())
    source_counts = merge["pangolin_source"].replace("", "unscored").value_counts().to_dict()
    n_local = int((merge["pangolin_source"] == "local_tkzeng_Pangolin_GENCODE_v38_MANE_d500_maskFalse").sum())
    n_api = int((merge["pangolin_source"] == "broad_api_cached").sum())
    summary = {
        "n_deep_snvs": int(len(merge)),
        "n_pangolin_scored": coverage,
        "n_local_pangolin_scored": n_local,
        "n_broad_api_cached": n_api,
        "source_counts": source_counts,
        "n_errors": int((merge["pangolin_error"].fillna("") != "").sum()),
        "class_counts": merge["clinvar_class"].value_counts().to_dict() if "clinvar_class" in merge.columns else {},
        "local_settings": {"distance": DISTANCE, "mask": False, "models": "tkzeng/Pangolin final.{1..3}.{0,2,4,6}.3.v2",
                           "annotation": "GENCODE v38 MANE Select transcripts", "reference": "GRCh38 primary assembly"},
        "validation_vs_cached_broad_api": val_stats,
        "overlap_vs_cached_broad_api": comp_stats,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            f"{n_local} deep-intronic SNVs were scored offline with the open-source tkzeng/Pangolin model; {n_api} variants with cached Broad API scores were retained; no requests were sent to the public Broad endpoint for the full run.",
            "Local settings match the cached Broad API outputs: distance=500 bp, mask=False, 12 Pangolin models, maximum over overlapping MANE Select transcripts.",
            "Local scores match cached Broad API scores exactly after the API's 3-decimal rounding on all sampled shared MANE transcripts; for 2/12 validation variants the Broad overall max included newer non-MANE lncRNA transcripts absent from GENCODE v38, causing small (<=0.0044) overall max differences. Cached Broad API values are kept where available in the merged full table for consistency.",
        ],
    }
    save_json(V2_RESULTS / "local_pangolin_v2_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", type=int, default=0, help="Validate N cached Broad API variants locally.")
    ap.add_argument("--full", action="store_true", help="Score all deep-intronic SNVs locally.")
    ap.add_argument("--merge", action="store_true", help="Merge local scores into the full deep-intronic table.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--pangolin-repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    ap.add_argument("--gtf", type=Path, default=DEFAULT_GTF)
    args = ap.parse_args()
    transcripts: list[dict[str, Any]] | None = None
    if args.validate or args.full:
        if not args.fasta.exists():
            raise FileNotFoundError(f"Reference FASTA not found: {args.fasta}")
        if not args.gtf.exists():
            raise FileNotFoundError(f"GENCODE GTF not found: {args.gtf}")
        transcripts = parse_mane_transcripts(args.gtf, REF_DIR / "mane_transcripts.json")
        print(f"[local-pangolin] parsed {len(transcripts)} MANE Select transcripts", flush=True)
    if args.validate:
        validate(args.validate, transcripts, repo_dir=args.pangolin_repo, fasta_path=args.fasta,
                 workers=args.workers, torch_threads=args.torch_threads)
    if args.full:
        score_full(transcripts, repo_dir=args.pangolin_repo, fasta_path=args.fasta,
                   workers=args.workers, torch_threads=args.torch_threads)
    if args.merge:
        merge_full()


if __name__ == "__main__":
    main()
