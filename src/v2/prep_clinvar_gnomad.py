"""Reclassify ClinVar v2 records, anchor indels, and batch-annotate gnomAD v4.

Run: python -m src.v2.prep_clinvar_gnomad
"""
from __future__ import annotations

import concurrent.futures as cf
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .common_v2 import (
    GENES, V2_CACHE, V2_RESULTS, load_json, request_json, save_csv, save_json,
    sha1_short, throttle,
)
from .transcripts_v2 import classify_variant, fetch_transcript_models

SEQ_DIR = V2_CACHE / "ucsc" / "seq"
GNOMAD_DIR = V2_CACHE / "gnomad"
for _p in (SEQ_DIR, GNOMAD_DIR):
    _p.mkdir(parents=True, exist_ok=True)


def _seq_base(chrom: str, pos: int) -> str | None:
    p = SEQ_DIR / f"{chrom}_{pos}.json"
    c = load_json(p)
    if c is None:
        try:
            c, _ = request_json(
                "GET", "https://api.genome.ucsc.edu/getData/sequence",
                params={"genome": "hg38", "chrom": chrom, "start": pos - 1, "end": pos},
                cache_path=p, timeout=30, validate=lambda d: isinstance(d, dict) and "dna" in d,
            )
        except Exception:
            return None
    dna = str(c.get("dna", "")).upper()
    return dna if len(dna) == 1 and dna in "ACGT" else None


def reclassify(df: pd.DataFrame) -> pd.DataFrame:
    models = fetch_transcript_models()
    out_rows = []
    for _, r in df.iterrows():
        m = models.get(r["gene"])
        if m is None:
            ann = {"mechanistic_class": "other", "transcript_id": ""}
        else:
            ann = classify_variant(m, int(r["affected_start"]), int(r["affected_end"]))
        out_rows.append(ann)
    ann_df = pd.DataFrame(out_rows)
    for c in ann_df.columns:
        if c in df.columns and c not in ("mechanistic_class",):
            df = df.drop(columns=[c])
        if c == "mechanistic_class" and c in df.columns:
            df = df.drop(columns=[c])
    return pd.concat([df.reset_index(drop=True), ann_df.reset_index(drop=True)], axis=1)


def anchor_indels(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    df = df.copy()
    # Only fetch anchors for pure insertions/deletions.
    need = df[(df["variant_type"] == "indel") & (df["kind"].isin(["insertion", "deletion"])) & (df["needs_anchor"].astype(str).str.lower() == "true")]
    anchors = sorted({(str(r["chrom"]), int(r["anchor_pos"])) for _, r in need.iterrows() if pd.notna(r["anchor_pos"])})
    print(f"[anchor] fetching {len(anchors)} reference bases", flush=True)
    base_map: dict[tuple[str, int], str | None] = {}
    def one(a):
        chrom, pos = a
        return a, _seq_base(chrom, int(pos))
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for a, b in ex.map(one, anchors):
            base_map[a] = b
    missing = 0
    for idx, r in df.iterrows():
        if not (r["variant_type"] == "indel" and r["kind"] in ("insertion", "deletion") and str(r.get("needs_anchor", "")).lower() == "true"):
            continue
        b = base_map.get((str(r["chrom"]), int(r["anchor_pos"])))
        if b is None:
            missing += 1
            continue
        if r["kind"] == "insertion":
            df.at[idx, "vcf_pos"] = int(r["anchor_pos"])
            df.at[idx, "ref"] = b
            df.at[idx, "alt"] = b + str(r["alt"])
        else:  # deletion
            df.at[idx, "vcf_pos"] = int(r["anchor_pos"])
            df.at[idx, "ref"] = b + str(r["ref"])
            df.at[idx, "alt"] = b
    df["vcf_pos"] = pd.to_numeric(df["vcf_pos"], errors="coerce").fillna(df["affected_start"])
    df["ref"] = df["ref"].fillna("").astype(str).str.upper()
    df["alt"] = df["alt"].fillna("").astype(str).str.upper()
    print(f"[anchor] missing anchors: {missing}", flush=True)
    return df


def _gid(r: Any) -> str | None:
    chrom = str(r["chrom"]).replace("chr", "")
    pos = int(r["vcf_pos"]) if pd.notna(r["vcf_pos"]) else int(r["affected_start"])
    ref, alt = str(r["ref"]), str(r["alt"])
    if not ref or not alt or ref == "NAN" or alt == "NAN":
        return None
    return f"{chrom}-{pos}-{ref}-{alt}"


def _gnomad_batch_ids(batch: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cache_paths = {vid: GNOMAD_DIR / f"{vid.replace(':', '_').replace('/', '_')}.json" for vid in batch}
    todo = []
    for vid, p in cache_paths.items():
        c = load_json(p)
        if c is not None:
            out[vid] = c
        else:
            todo.append(vid)
    if not todo:
        return out
    bkey = sha1_short("|".join(todo), 20)
    bpath = GNOMAD_DIR / f"_batch_{bkey}.json"
    q = "query { " + " ".join(
        f'v{i}: variant(variantId:"{vid}", dataset:gnomad_r4) {{ variantId rsids joint {{ ac an }} }}'
        for i, vid in enumerate(todo)
    ) + " }"
    for attempt in range(7):
        try:
            throttle("gnomad", 0.55)
            r = requests.post("https://gnomad.broadinstitute.org/api", json={"query": q}, timeout=90,
                              headers={"User-Agent": "Freebuff-Research-v2/1.0"})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(8 * (1.7 ** attempt), 50))
                continue
            if r.status_code != 200:
                time.sleep(min(4 * (1.5 ** attempt), 30))
                continue
            data = r.json()
            dd = data.get("data") or {}
            for i, vid in enumerate(todo):
                rec = dd.get(f"v{i}")
                save_json(cache_paths[vid], rec if rec is not None else {"_not_found": True})
                out[vid] = rec if rec is not None else {"_not_found": True}
            save_json(bpath, data)
            return out
        except Exception:
            time.sleep(min(6 * (1.6 ** attempt), 40))
    for vid in todo:
        out[vid] = {"_error": "gnomad_batch_failed"}
    return out


def annotate_gnomad(df: pd.DataFrame, workers: int = 4) -> pd.DataFrame:
    df = df.copy()
    df["gnomad_variant_id"] = [_gid(r) for _, r in df.iterrows()]
    ids = sorted({x for x in df["gnomad_variant_id"].dropna().tolist()})
    print(f"[gnomad] unique variant ids: {len(ids)}", flush=True)
    batches = [ids[i : i + 25] for i in range(0, len(ids), 25)]
    res: dict[str, Any] = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_gnomad_batch_ids, b): b for b in batches}
        for k, fut in enumerate(cf.as_completed(futs), start=1):
            try:
                res.update(fut.result())
            except Exception as exc:
                print(f"[gnomad] batch error: {exc}", flush=True)
            if k % 25 == 0 or k == len(futs):
                print(f"[gnomad] batches {k}/{len(futs)} elapsed={round(time.time() - t0, 1)}s", flush=True)
    rows = []
    for vid in df["gnomad_variant_id"].tolist():
        rec = res.get(vid) if vid else None
        if rec is None or rec.get("_not_found"):
            rows.append({"gnomad_found": False, "gnomad_af_max": 0.0, "gnomad_joint_af": 0.0, "gnomad_rsids": "", "gnomad_note": "not_found_or_no_id"})
            continue
        if rec.get("_error"):
            rows.append({"gnomad_found": None, "gnomad_af_max": None, "gnomad_joint_af": None, "gnomad_rsids": "", "gnomad_note": rec["_error"]})
            continue
        jo = rec.get("joint") or {}
        af = (jo.get("ac") / jo.get("an")) if (jo.get("ac") is not None and jo.get("an")) else None
        rows.append({"gnomad_found": True, "gnomad_af_max": af, "gnomad_joint_af": af,
                     "gnomad_rsids": ";".join(rec.get("rsids") or []), "gnomad_note": ""})
    ann = pd.DataFrame(rows)
    for c in ann.columns:
        if c in df.columns:
            df = df.drop(columns=[c])
    df = pd.concat([df.reset_index(drop=True), ann.reset_index(drop=True)], axis=1)
    df["is_rare"] = df.apply(lambda r: bool(pd.isna(r["gnomad_found"]) is False and (bool(r["gnomad_found"]) is False or (pd.notna(r["gnomad_af_max"]) and float(r["gnomad_af_max"]) < 1e-4))), axis=1)
    return df


def main() -> None:
    path = V2_RESULTS / "clinvar_v2_all_noncoding.csv"
    df = pd.read_csv(path)
    print("loaded", len(df), flush=True)
    df = reclassify(df)
    df = anchor_indels(df)
    df.to_csv(V2_RESULTS / "clinvar_v2_reclassified.csv", index=False)
    summary = df.groupby(["domain_id", "domain", "gene", "clinvar_class", "variant_type", "consequence_category", "mechanistic_class"], dropna=False).size().reset_index(name="count")
    save_csv(V2_RESULTS / "clinvar_v2_class_summary.csv", summary)
    df = annotate_gnomad(df, workers=4)
    save_csv(V2_RESULTS / "clinvar_v2_all_noncoding_annotated.csv", df)
    print("done", len(df), "rare counts:", df.groupby(["clinvar_class", "variant_type"])["is_rare"].sum().to_dict(), flush=True)


if __name__ == "__main__":
    main()
