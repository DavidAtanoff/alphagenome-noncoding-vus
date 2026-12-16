"""Live AlphaGenome v2 in-silico mutagenesis around motif-ISM candidates.

For each candidate SNV, score a 7 bp window centered on the variant (all SNVs,
including the candidate) with `score_ism_variants`.  Runs in the gene's disease
condition and the hepatocyte control condition.  Uses SPLICE_SITE_USAGE,
SPLICE_JUNCTIONS, and RNA_SEQ scorers and caches raw tidy tables plus compact
summaries under cache/v2/ag2_ism/.

This is the live AlphaGenome ISM counterpart to the keyless JASPAR PWM motif
ISM in `ism_motif_v2.py`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    CONTROL_CONDITION, DISEASE_CONDITIONS, GENES, V2_CACHE, V2_RESULTS,
    api_key_present, get_api_key, load_json, save_csv, save_json,
)

ISM_DIR = V2_CACHE / "ag2_ism"
ISM_DIR.mkdir(parents=True, exist_ok=True)
SCORER_KEYS = ["SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "RNA_SEQ"]


def _cond_slug(condition: str) -> str:
    return condition.replace(":", "_").replace("/", "_")


def _domain_id(gene: str) -> str:
    info = GENES.get(gene, {})
    did = info.get("domain_id") if isinstance(info, dict) else None
    if did in ("domain1", "domain2"):
        return did
    return "domain1" if gene in {
        "MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2",
    } else "domain2"


def _parse_variant(vid: str) -> tuple[str, int, str, str] | None:
    m = re.match(r"^(chr[^:]+):(\d+):([ACGT]+)>([ACGT]+)$", str(vid).strip())
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3), m.group(4)


def _summarize_group(tidy: pd.DataFrame, gene: str, candidate_id: str,
                     candidate_pos: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if tidy.empty:
        return rows
    df = tidy.copy()
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")
    df["variant_id"] = df.get("variant_id", "").astype(str)
    df["gene_name"] = df.get("gene_name", "").astype(str)
    df["output_type"] = df.get("output_type", "").astype(str)
    # Group by variant id in this ISM window.
    for vid, sub in df.groupby("variant_id", dropna=False):
        parsed = _parse_variant(str(vid))
        if parsed is None:
            continue
        _chrom, pos, ref, alt = parsed
        g = sub[sub["gene_name"].str.upper() == gene.upper()]
        rec: dict[str, Any] = {
            "candidate_id": candidate_id,
            "candidate_pos": int(candidate_pos),
            "ism_variant_id": str(vid),
            "ism_chrom": _chrom,
            "ism_pos": int(pos),
            "ism_ref": ref,
            "ism_alt": alt,
            "position_offset": int(pos) - int(candidate_pos),
            "is_candidate": bool(str(vid) == str(candidate_id)),
            "n_rows": int(len(sub)),
            "n_target_gene_rows": int(len(g)),
        }
        for out_type, prefix in [
            ("SPLICE_SITE_USAGE", "splice_site_usage"),
            ("SPLICE_JUNCTIONS", "splice_junctions"),
            ("RNA_SEQ", "rna_seq"),
        ]:
            s = g.loc[g["output_type"] == out_type, "raw_score"].dropna()
            rec[f"target_max_abs_{prefix}"] = float(s.abs().max()) if len(s) else None
            if len(s):
                idx = s.abs().idxmax()
                rec[f"target_signed_{prefix}"] = float(s.loc[idx])
        vals = [v for k, v in rec.items() if k.startswith("target_max_abs_") and v is not None]
        rec["target_max_abs_any"] = max(vals) if vals else None
        av = sub["raw_score"].dropna()
        rec["all_gene_max_abs_any"] = float(av.abs().max()) if len(av) else None
        rows.append(rec)
    return rows


def _score_one(client: Any, rec: dict[str, Any], condition: str, label: str,
               force: bool = False) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    candidate_id = str(rec.get("variant_id") or rec.get("variant_key") or "")
    parsed = _parse_variant(candidate_id)
    if parsed is None:
        return {"candidate_id": candidate_id, "condition": condition, "error": "bad_variant_id",
                "variant_rows": [], "summary": {}}
    chrom, pos, ref, alt = parsed
    gene = str(rec.get("gene", ""))
    key = f"{chrom.replace('chr', '')}_{pos}_{ref}_{alt}"
    stem = f"{key}__{_cond_slug(condition)}"
    spath = ISM_DIR / f"{stem}.summary.json"
    tpath = ISM_DIR / f"{stem}.csv.gz"
    cached = load_json(spath)
    if cached is not None and not force:
        return cached
    out: dict[str, Any] = {
        "candidate_id": candidate_id, "candidate_key": key, "gene": gene,
        "chrom": chrom, "pos": int(pos), "ref": ref, "alt": alt,
        "condition": condition, "condition_label": label, "error": "",
        "is_candidate": True, "ism_interval_width": 7,
        "variant_rows": [], "summary": {},
    }
    last_exc = None
    for attempt in range(3):
        try:
            v = genome.Variant(chromosome=chrom, position=int(pos),
                               reference_bases=ref, alternate_bases=alt)
            interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
            core = v.reference_interval
            ism_interval = genome.Interval(core.chromosome, core.start - 3, core.end + 3)
            scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in SCORER_KEYS]
            scores = client.score_ism_variants(
                interval=interval, ism_interval=ism_interval, condition=condition,
                variant_scorers=scorers, progress_bar=False, max_workers=1,
            )
            frames = []
            for group in scores:
                if not group:
                    continue
                tidy = variant_scorers.tidy_scores(group)
                if tidy is not None and not tidy.empty:
                    tidy["ism_candidate_id"] = candidate_id
                    frames.append(tidy)
            tidy_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if not tidy_all.empty:
                tidy_all["variant_id"] = tidy_all["variant_id"].astype(str)
                tidy_all.to_csv(tpath, index=False, compression="gzip")
            rows = _summarize_group(tidy_all, gene, candidate_id, int(pos))
            out["variant_rows"] = rows
            cand_row = next((r for r in rows if r.get("is_candidate")), None)
            local_max = {}
            for metric in ["target_max_abs_splice_site_usage", "target_max_abs_splice_junctions",
                           "target_max_abs_rna_seq", "target_max_abs_any", "all_gene_max_abs_any"]:
                vals = [r.get(metric) for r in rows if r.get(metric) is not None]
                local_max[metric] = max(vals) if vals else None
            summary: dict[str, Any] = {
                "n_ism_variants": int(len(rows)),
                "n_tidy_rows": int(len(tidy_all)),
                "condition": condition, "condition_label": label,
                "target_gene": gene,
            }
            for metric in ["target_max_abs_splice_site_usage", "target_max_abs_splice_junctions",
                           "target_max_abs_rna_seq", "target_max_abs_any", "all_gene_max_abs_any"]:
                cval = cand_row.get(metric) if cand_row else None
                lval = local_max.get(metric)
                summary[f"candidate_{metric}"] = cval
                summary[f"window_max_{metric}"] = lval
                summary[f"candidate_is_local_max_{metric}"] = bool(
                    cval is not None and lval is not None and cval >= lval - 1e-12 and cval > 0
                )
                vals = [r.get(metric) for r in rows if r.get(metric) is not None]
                if cval is not None and vals:
                    summary[f"candidate_percentile_{metric}"] = float(
                        np.mean([v <= cval for v in vals])
                    )
                else:
                    summary[f"candidate_percentile_{metric}"] = None
            out["summary"] = summary
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(4.0 * (attempt + 1))
    if last_exc is not None:
        out["error"] = f"{type(last_exc).__name__}: {last_exc}"[:300]
    save_json(spath, out)
    return out


def _candidates(limit: int | None = None) -> pd.DataFrame:
    p = V2_RESULTS / "ism_motif_summary.csv"
    if p.exists():
        df = pd.read_csv(p)
    else:
        df = pd.read_csv(V2_RESULTS / "vus_v2_shortlist.csv")
    if "variant_id" not in df.columns:
        df["variant_id"] = df.get("variant_key")
    if "variant_key" not in df.columns:
        df["variant_key"] = df["variant_id"].astype(str).str.replace(">", ">", regex=False)
    df = df.drop_duplicates("variant_id").reset_index(drop=True)
    if limit is not None:
        df = df.head(int(limit))
    return df


def run(workers: int = 3, limit: int | None = None, force: bool = False,
        include_control: bool = True) -> pd.DataFrame:
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AlphaGenome ISM.")
    from alphagenome.models.v2 import dna_client
    client = dna_client.create(get_api_key(), timeout=240)
    cand = _candidates(limit)
    tasks: list[tuple[dict[str, Any], str, str]] = []
    for rec in cand.to_dict("records"):
        gene = str(rec.get("gene", ""))
        did = _domain_id(gene)
        cond, label = DISEASE_CONDITIONS[did]
        tasks.append((rec, cond, label))
        if include_control:
            tasks.append((rec, CONTROL_CONDITION[0], CONTROL_CONDITION[1]))

    results: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_score_one, client, rec, cond, label, force): (rec, cond)
                for rec, cond, label in tasks}
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            rec, cond = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {"candidate_id": rec.get("variant_id", ""), "gene": rec.get("gene", ""),
                       "condition": cond, "error": f"{type(exc).__name__}: {exc}"[:300],
                       "variant_rows": [], "summary": {}}
            results.append(res)
            print(f"[ag2_ism] {i}/{len(futs)} {res.get('candidate_id')} {cond} "
                  f"rows={len(res.get('variant_rows', []))} err={str(res.get('error',''))[:50]}",
                  flush=True)

    variant_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for res in results:
        base = {k: res.get(k) for k in ["candidate_id", "candidate_key", "gene", "chrom", "pos",
                                        "ref", "alt", "condition", "condition_label", "error"]}
        for vr in res.get("variant_rows", []):
            variant_rows.append({**base, **vr})
        sm = {**base, **res.get("summary", {})}
        summary_rows.append(sm)
    sum_df = pd.DataFrame(summary_rows)
    var_df = pd.DataFrame(variant_rows)
    if len(sum_df):
        sum_df = sum_df.sort_values(["gene", "candidate_id", "condition", "candidate_id"],
                                    na_position="last")
        save_csv(V2_RESULTS / "ag2_ism_summary.csv", sum_df)
    if len(var_df):
        var_df = var_df.sort_values(["candidate_id", "condition", "ism_pos", "ism_alt"],
                                    na_position="last")
        save_csv(V2_RESULTS / "ag2_ism_variants.csv", var_df)
    n_err = int((sum_df["error"].fillna("") != "").sum()) if "error" in sum_df.columns else 0
    meta = {
        "n_candidates": int(cand["variant_id"].nunique()),
        "n_conditions": 2 if include_control else 1,
        "n_summary_rows": int(len(sum_df)),
        "n_ism_variant_rows": int(len(var_df)),
        "n_errors": n_err,
        "scorers": SCORER_KEYS,
        "window_bp": 7,
        "conditions": sorted(set(sum_df["condition"].dropna().astype(str))) if len(sum_df) else [],
        "notes": [
            "7 bp window centered on each candidate SNV; all SNVs include the candidate itself.",
            "Disease condition is heart regular cardiac myocyte for domain1 genes and retina for domain2 genes; hepatocyte is the control.",
            "Effect values are maximum absolute AlphaGenome v2 raw scores for the target gene (or all genes for all_gene_max_abs_any).",
            "Exploratory live AlphaGenome ISM; not experimental validation or clinical evidence.",
        ],
    }
    save_json(V2_RESULTS / "ag2_ism_summary.json", meta)
    print(meta, flush=True)
    return sum_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--disease-only", action="store_true")
    args = ap.parse_args()
    run(workers=args.workers, limit=args.limit, force=args.force,
        include_control=not args.disease_only)
