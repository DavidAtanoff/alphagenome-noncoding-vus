"""External scoring for v2 cohorts: VEP SpliceAI/CADD, Atlas raw features,
Broad AVI lookup, UCSC conservation, and Pangolin."""
from __future__ import annotations

import concurrent.futures as cf
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    V2_CACHE, V2_RESULTS, api_key_present, get_api_key, load_json,
    parse_vep_record, save_csv, save_json, request_json, sha1_short, slug, throttle,
)

VEP_DIR = V2_CACHE / "vep"
AVI_DIR = V2_CACHE / "score_lookup"
ATLAS_DIR = V2_CACHE / "atlas"
UCSC_DIR = V2_CACHE / "ucsc"
PANGOLIN_DIR = V2_CACHE / "pangolin"
for _p in (VEP_DIR, AVI_DIR, ATLAS_DIR, UCSC_DIR, PANGOLIN_DIR):
    _p.mkdir(parents=True, exist_ok=True)


def _var_key(r: Any) -> str:
    return slug(r["chrom"], int(r["pos"]), r["ref"], r["alt"])


def vep_annotate(df: pd.DataFrame, gene_col: str = "gene", include_indels: bool = False) -> pd.DataFrame:
    """Annotate variants with Ensembl VEP SpliceAI and CADD. SNVs only unless include_indels=True."""
    rows = []
    snv_mask = df.apply(lambda r: len(str(r["ref"])) == 1 and len(str(r["alt"])) == 1, axis=1)
    sub = df.copy() if include_indels else df[snv_mask].copy()
    todo = []
    results: dict[str, Any] = {}
    for _, r in sub.iterrows():
        key = _var_key(r)
        comp = VEP_DIR / f"{key}.json"
        cached = load_json(comp)
        if cached is not None:
            results[key] = cached
        else:
            todo.append({"key": key, **{c: r[c] for c in ["chrom", "pos", "ref", "alt", "gene"]}})
    chunk_size = 75
    for i in range(0, len(todo), chunk_size):
        chunk = todo[i : i + chunk_size]
        lines = []
        for j, x in enumerate(chunk):
            chrom = str(x["chrom"]).replace("chr", "")
            lines.append(f"{chrom} {int(x['pos'])} v2_{j} {x['ref']} {x['alt']} . . .")
        cache_path = VEP_DIR / f"_batch_{sha1_short('|'.join(lines), 20)}.json"
        payload = {"variants": lines, "assembly_name": "GRCh38"}
        throttle("ensembl", 0.12)
        try:
            data, _ = request_json(
                "POST", "https://rest.ensembl.org/vep/human/region",
                params={"SpliceAI": 1, "CADD": 1}, payload=payload,
                cache_path=cache_path, timeout=260,
                validate=lambda d: isinstance(d, list),
            )
        except Exception as exc:
            print(f"[vep] chunk {i} failed: {exc}", flush=True)
            continue
        by_id = {str(rec.get("id", "")): rec for rec in data}
        for j, x in enumerate(chunk):
            rec = by_id.get(f"v2_{j}")
            if rec is None:
                for rr in data:
                    if str(rr.get("seq_region_name")) == str(x["chrom"]).replace("chr", "") and int(rr.get("start", -1)) == int(x["pos"]):
                        rec = rr
                        break
            if rec is None:
                rec = {"error": "vep_missing_result"}
            rec = dict(rec)
            rec["key"] = x["key"]
            save_json(VEP_DIR / f"{x['key']}.json", rec)
            results[x["key"]] = rec
        print(f"[vep] {min(i + chunk_size, len(todo))}/{len(todo)}", flush=True)
        time.sleep(0.4)
    out_rows = []
    for _, r in df.iterrows():
        key = _var_key(r)
        rec = results.get(key)
        if rec is None:
            if len(str(r["ref"])) == 1 and len(str(r["alt"])) == 1:
                rec = {"error": "vep_not_done"}
            else:
                rec = {"error": "vep_not_done_indel"}
        parsed = parse_vep_record(rec, r.get(gene_col))
        parsed["variant_key"] = key
        out_rows.append(parsed)
    ann = pd.DataFrame(out_rows)
    base_cols = [c for c in df.columns if c not in ann.columns or c == "variant_key"]
    out = pd.concat([df.reset_index(drop=True), ann.drop(columns=["variant_key"]).reset_index(drop=True)], axis=1)
    return out


def avi_lookup_annotate(df: pd.DataFrame, workers: int = 4) -> pd.DataFrame:
    """AlphaGenome AVI from Broad's public precomputed lookup (SNVs only)."""
    def one(r: dict[str, Any]) -> dict[str, Any]:
        key = _var_key(r)
        if len(str(r["ref"])) != 1 or len(str(r["alt"])) != 1:
            return {"variant_key": key, "avi_raw_lookup": None, "avi_phred_lookup": None, "avi_lookup_error": "indel_not_supported"}
        p = AVI_DIR / f"{key}.json"
        c = load_json(p)
        if c is None:
            throttle("broad", 0.08)
            try:
                c, _ = request_json(
                    "GET", "https://score-lookup-xwkwwwxdwq-uc.a.run.app/",
                    params={"hg": "38", "chrom": str(r["chrom"]).replace("chr", ""), "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"]},
                    cache_path=p, timeout=40,
                    validate=lambda d: isinstance(d, dict) and "scores" in d and not d.get("error"),
                )
            except Exception as exc:
                return {"variant_key": key, "avi_raw_lookup": None, "avi_phred_lookup": None, "avi_lookup_error": str(exc)[:100]}
        avi = (c.get("scores") or {}).get("alphagenome_avi") or {}
        return {"variant_key": key, "avi_raw_lookup": avi.get("rawScore"), "avi_phred_lookup": avi.get("phredScore"), "avi_lookup_error": ""}
    recs = list(df.to_dict("records"))
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(one, recs))
    ann = pd.DataFrame(out)
    return pd.concat([df.reset_index(drop=True), ann.drop(columns=["variant_key"]).reset_index(drop=True)], axis=1)


def _atlas_one(ac: Any, r: dict[str, Any]) -> dict[str, Any]:
    from alphagenome.data import genome
    from src.atlas_score import _summarize_atlas, _to_dense
    key = _var_key(r)
    p = ATLAS_DIR / f"{key}.json"
    cached = load_json(p)
    if cached is not None:
        return cached
    if len(str(r["ref"])) != 1 or len(str(r["alt"])) != 1:
        rec = {"variant_key": key, "atlas_v2_error": "indel_atlas_query_not_run"}
        save_json(p, rec)
        return rec
    v = genome.Variant(chromosome=r["chrom"], position=int(r["pos"]), reference_bases=r["ref"], alternate_bases=r["alt"])
    try:
        res = ac.query_variant(v, requested_scorers=[
            "AVI_SCORE", "AVI_SCORE_MODEL_FEATURES", "AVI_SCORE_FEATURE_IMPORTANCE",
            "SPLICE_JUNCTIONS", "SPLICE_SITE_USAGE", "SPLICE_SITES", "RNA_SEQ",
        ])
        summary = _summarize_atlas(res, r["gene"])
        mf = res.get("AVI_SCORE_MODEL_FEATURES")
        if mf is not None:
            names = mf.var["name"].astype(str).tolist() if "name" in mf.var.columns else []
            vals = _to_dense(mf.X).ravel()
            for name, val in zip(names, vals):
                try:
                    summary[f"mf_{name}"] = float(val) if np.isfinite(float(val)) else None
                except Exception:
                    summary[f"mf_{name}"] = None
        fi = res.get("AVI_SCORE_FEATURE_IMPORTANCE")
        if fi is not None:
            names = fi.var["name"].astype(str).tolist() if "name" in fi.var.columns else []
            vals = _to_dense(fi.X).ravel()
            for name, val in zip(names, vals):
                try:
                    summary[f"fi_{name}"] = float(val) if np.isfinite(float(val)) else None
                except Exception:
                    pass
        summary.update({"variant_key": key, "atlas_v2_error": ""})
        save_json(p, summary)
        return summary
    except Exception as exc:
        return {"variant_key": key, "atlas_v2_error": f"{type(exc).__name__}: {exc}"[:250]}


def atlas_annotate(df: pd.DataFrame, workers: int = 6, force: bool = False) -> pd.DataFrame:
    """Live Atlas query including AVI_SCORE_MODEL_FEATURES. Requires API key."""
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live Atlas queries.")
    from alphagenome.atlas import atlas
    ac = atlas.create(get_api_key(), timeout=120)
    recs = list(df.to_dict("records"))
    if force:
        for r in recs:
            p = ATLAS_DIR / f"{_var_key(r)}.json"
            if p.exists():
                p.unlink()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(lambda r: _atlas_one(ac, r), recs))
    ann = pd.DataFrame(out)
    # Merge all atlas columns not already present.
    drop = [c for c in ann.columns if c in df.columns and c != "variant_key"]
    ann = ann.drop(columns=drop) if drop else ann
    return pd.concat([df.reset_index(drop=True), ann.drop(columns=["variant_key"]).reset_index(drop=True)], axis=1)


def _ucsc_one(r: dict[str, Any]) -> dict[str, Any]:
    key = _var_key(r)
    out = {"variant_key": key, "phylop100way": None, "phastcons100way": None, "ucsc_error": ""}
    if len(str(r["ref"])) != 1 or len(str(r["alt"])) != 1:
        out["ucsc_error"] = "indel"
        return out
    chrom = str(r["chrom"])
    pos = int(r["pos"])
    for track, col in [("phyloP100way", "phylop100way"), ("phastCons100way", "phastcons100way")]:
        p = UCSC_DIR / f"{key}__{track}.json"
        c = load_json(p)
        if c is None:
            try:
                c, _ = request_json(
                    "GET", "https://api.genome.ucsc.edu/getData/track",
                    params={"genome": "hg38", "track": track, "chrom": chrom, "start": pos - 1, "end": pos},
                    cache_path=p, timeout=30, validate=lambda d: isinstance(d, dict) and track in d,
                )
            except Exception as exc:
                out["ucsc_error"] = str(exc)[:120]
                continue
        vals = c.get(track) or []
        if isinstance(vals, dict):
            vals = vals.get("data") or []
        val = None
        if isinstance(vals, list) and vals:
            v = vals[0].get("value") if isinstance(vals[0], dict) else None
            try:
                val = float(v) if v is not None and np.isfinite(float(v)) else None
            except Exception:
                val = None
        out[col] = val
    return out


def ucsc_annotate(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    recs = list(df.to_dict("records"))
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_ucsc_one, recs))
    ann = pd.DataFrame(out)
    return pd.concat([df.reset_index(drop=True), ann.drop(columns=["variant_key"]).reset_index(drop=True)], axis=1)


def _parse_pangolin_payload(c: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"pangolin_max": None, "pangolin_gain": None, "pangolin_loss": None, "pangolin_error": ""}
    if not isinstance(c, dict):
        out["pangolin_error"] = "invalid_response"
        return out
    if c.get("error"):
        out["pangolin_error"] = str(c.get("error"))[:120]
        return out
    scores = c.get("scores") or []
    gains, losses = [], []
    for s in scores:
        try:
            gains.append(abs(float(s.get("DS_SG", 0) or 0)))
            losses.append(abs(float(s.get("DS_SL", 0) or 0)))
        except Exception:
            pass
    if gains or losses:
        out["pangolin_gain"] = max(gains) if gains else None
        out["pangolin_loss"] = max(losses) if losses else None
        out["pangolin_max"] = max(gains + losses)
        out["pangolin_error"] = ""
    else:
        out["pangolin_error"] = "no_scores_in_payload"
    return out


def _pangolin_one(r: dict[str, Any]) -> dict[str, Any]:
    key = _var_key(r)
    out = {"variant_key": key, "pangolin_max": None, "pangolin_gain": None, "pangolin_loss": None, "pangolin_error": ""}
    if len(str(r["ref"])) != 1 or len(str(r["alt"])) != 1:
        out["pangolin_error"] = "indel_not_run"
        return out
    p = PANGOLIN_DIR / f"{key}.json"
    c = load_json(p)
    if c is None:
        variant = f"{r['chrom']}-{int(r['pos'])}-{r['ref']}-{r['alt']}"
        throttle("broad", 0.25)
        try:
            r = __import__("requests").get(
                "https://pangolin-38-xwkwwwxdwq-uc.a.run.app/pangolin/",
                params={"hg": "38", "variant": variant}, timeout=30,
                headers={"Accept": "application/json", "User-Agent": "Freebuff-Research-v2/1.0"},
            )
            if r.status_code == 429:
                out["pangolin_error"] = "HTTP 429 rate_limited_interactive_endpoint"
                return out
            if r.status_code != 200:
                out["pangolin_error"] = f"HTTP {r.status_code}"
                return out
            c = r.json()
            if not isinstance(c, dict) or "scores" not in c or c.get("error"):
                out["pangolin_error"] = str((c or {}).get("error", "invalid_response"))[:120]
                return out
            save_json(p, c)
        except Exception as exc:
            out["pangolin_error"] = str(exc)[:120]
            return out
    out.update(_parse_pangolin_payload(c))
    return out


def apply_pangolin_cache(df: pd.DataFrame) -> pd.DataFrame:
    """Fill Pangolin columns from existing cache only; preserve prior errors for misses."""
    out = df.copy()
    for c in ["pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"]:
        if c not in out.columns:
            out[c] = None
    for idx, r in out.iterrows():
        key = _var_key(r)
        p = PANGOLIN_DIR / f"{key}.json"
        if not p.exists():
            continue
        parsed = _parse_pangolin_payload(load_json(p))
        if parsed.get("pangolin_max") is not None:
            for c in ["pangolin_max", "pangolin_gain", "pangolin_loss"]:
                out.at[idx, c] = parsed.get(c)
            out.at[idx, "pangolin_error"] = ""
    return out


def retry_pangolin_missing(
    df: pd.DataFrame,
    delay: float = 10.0,
    cooldown: float = 300.0,
    max_attempts: int = 4,
    max_variants: int | None = None,
    progress_path: Path | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Slowly retry uncached variant scores on the public Pangolin endpoint.

    The endpoint is for interactive use. We use one request at a time, a long
    delay between variants, and a longer cooldown after HTTP 429. Valid payloads
    are cached immediately, so reruns resume from the cache.
    """
    df = apply_pangolin_cache(df)
    missing = df[df["pangolin_max"].isna()].copy()
    if max_variants is not None:
        missing = missing.head(int(max_variants))
    recs = missing.to_dict("records")
    log: list[dict[str, Any]] = []
    for i, rec in enumerate(recs, start=1):
        key = _var_key(rec)
        filled = False
        for attempt in range(1, max_attempts + 1):
            try:
                res = _pangolin_one(rec)
            except Exception as exc:
                res = {"pangolin_max": None, "pangolin_error": f"{type(exc).__name__}: {exc}"}
            ok = res.get("pangolin_max") is not None
            err = str(res.get("pangolin_error") or "")
            log.append({
                "n": i, "variant_key": key, "gene": rec.get("gene", ""),
                "attempt": attempt, "pangolin_max": res.get("pangolin_max"),
                "error": err, "ok": ok,
            })
            if progress_path is not None:
                save_csv(progress_path, pd.DataFrame(log))
            if ok:
                filled = True
                break
            if "429" in err or "rate" in err.lower():
                time.sleep(cooldown)
            else:
                time.sleep(delay * 2)
        print(f"[pangolin] {i}/{len(recs)} {key} {'OK' if filled else 'MISS'} {err[:80]}", flush=True)
        time.sleep(delay)
    updated = apply_pangolin_cache(df)
    return updated, log


def pangolin_annotate(df: pd.DataFrame, workers: int = 3) -> pd.DataFrame:
    recs = list(df.to_dict("records"))
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(_pangolin_one, recs))
    ann = pd.DataFrame(out)
    return pd.concat([df.reset_index(drop=True), ann.drop(columns=["variant_key"]).reset_index(drop=True)], axis=1)


def annotate_all(df: pd.DataFrame, include_pangolin: bool = True, include_ucsc: bool = True, workers: int = 6, pangolin_workers: int = 10) -> pd.DataFrame:
    out = vep_annotate(df)
    out = avi_lookup_annotate(out, workers=4)
    out = atlas_annotate(out, workers=workers)
    if include_ucsc:
        out = ucsc_annotate(out, workers=8)
    if include_pangolin:
        out = pangolin_annotate(out, workers=pangolin_workers)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Pangolin slow retry for cached v2 calibration scores.")
    ap.add_argument("--retry-pangolin", action="store_true")
    ap.add_argument("--retry-pangolin-vus", action="store_true")
    ap.add_argument("--delay", type=float, default=10.0)
    ap.add_argument("--cooldown", type=float, default=300.0)
    ap.add_argument("--max-attempts", type=int, default=4)
    ap.add_argument("--max-variants", type=int, default=None)
    args = ap.parse_args()
    if args.retry_pangolin:
        path = V2_RESULTS / "calibration_v2_external_scores.csv"
        ext = pd.read_csv(path)
        before = int(ext["pangolin_max"].notna().sum()) if "pangolin_max" in ext.columns else 0
        updated, log = retry_pangolin_missing(
            ext, delay=args.delay, cooldown=args.cooldown,
            max_attempts=args.max_attempts, max_variants=args.max_variants,
            progress_path=V2_RESULTS / "pangolin_retry_log.csv",
        )
        save_csv(path, updated)
        after = int(updated["pangolin_max"].notna().sum())
        summary = {
            "before_scored": before, "after_scored": after, "total": int(len(updated)),
            "newly_scored": after - before, "attempts": len(log),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_json(V2_RESULTS / "pangolin_retry_status.json", summary)
        print(summary, flush=True)
    elif args.retry_pangolin_vus:
        path = V2_RESULTS / "vus_v2_shortlist.csv"
        df = pd.read_csv(path)
        before = int(df["pangolin_max"].notna().sum()) if "pangolin_max" in df.columns else 0
        updated, log = retry_pangolin_missing(
            df, delay=args.delay, cooldown=args.cooldown,
            max_attempts=args.max_attempts, max_variants=args.max_variants,
            progress_path=V2_RESULTS / "pangolin_vus_retry_log.csv",
        )
        save_csv(path, updated)
        top_path = V2_RESULTS / "vus_v2_top_external.csv"
        if top_path.exists() and "variant_id" in updated.columns:
            top = pd.read_csv(top_path)
            m = updated.set_index("variant_id")[[
                c for c in ["pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"]
                if c in updated.columns
            ]]
            for c in m.columns:
                if "variant_id" in top.columns:
                    top[c] = top["variant_id"].map(m[c])
            save_csv(top_path, top)
        after = int(updated["pangolin_max"].notna().sum())
        summary = {
            "before_scored": before, "after_scored": after, "total": int(len(updated)),
            "newly_scored": after - before, "attempts": len(log),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        save_json(V2_RESULTS / "pangolin_vus_retry_status.json", summary)
        print(summary, flush=True)
