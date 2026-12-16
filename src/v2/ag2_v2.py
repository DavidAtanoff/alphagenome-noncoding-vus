"""Cached live AlphaGenome 2 scoring for v2 variants (reads v1 cache read-only)."""
from __future__ import annotations

import concurrent.futures as cf
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    CONTROL_CONDITION, DISEASE_CONDITIONS, ROOT, V2_CACHE, api_key_present,
    get_api_key, load_json, save_csv, save_json, slug, throttle,
)

AG2_ROOT = V2_CACHE / "ag2"
V1_AG2 = ROOT.parent / "cache" / "ag2"
AG2_ROOT.mkdir(parents=True, exist_ok=True)

# Basic keys match v1 so v1 and v2 summaries are comparable.
BASE_SCORER_KEYS = [
    "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "RNA_SEQ",
    "RNA_SEQ_ACTIVE", "ATAC", "CHIP_HISTONE", "CONTACT_MAPS",
]
EXTENDED_SCORER_KEYS = BASE_SCORER_KEYS + [
    "CAGE", "POLYADENYLATION", "METHYLATION", "DNASE", "ATAC_ACTIVE", "CHIP_HISTONE_ACTIVE",
]


def _cond_slug(condition: str) -> str:
    return condition.replace(":", "_")


def _paths(key: str, condition: str) -> tuple[Path, Path]:
    stem = f"{key}__{_cond_slug(condition)}"
    return AG2_ROOT / f"{stem}.csv.gz", AG2_ROOT / f"{stem}.summary.json"


def _find_v1(key: str, condition: str) -> tuple[Path | None, Path | None]:
    # v1 cache filenames include the chr prefix even though v2 slugs strip it.
    for prefix in ("", "chr"):
        stem = f"{prefix}{key}__{_cond_slug(condition)}"
        t = V1_AG2 / f"{stem}.csv.gz"
        s = V1_AG2 / f"{stem}.summary.json"
        if t.exists() or s.exists():
            return (t if t.exists() else None, s if s.exists() else None)
    return (None, None)


def _f(x: Any) -> float | None:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def summarize_extended(tidy: pd.DataFrame, gene: str, condition: str, label: str) -> dict[str, Any]:
    """Summarize tidy scores, including CAGE/POLYADENYLATION/METHYLATION when present."""
    out: dict[str, Any] = {
        "condition": condition, "condition_label": label, "target_gene": gene,
        "ag2_error": "", "n_score_rows": int(len(tidy)),
    }
    if tidy.empty:
        out["ag2_error"] = "empty tidy table"
        return out
    df = tidy.copy()
    for c in ["gene_name", "variant_scorer", "output_type", "imputation_mode", "track_name", "splice_site_type"]:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].astype(str)
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")

    def best(sub: pd.DataFrame, absval: bool = True):
        if sub.empty or "raw_score" not in sub.columns:
            return None
        s = sub["raw_score"]
        if s.notna().sum() == 0:
            return None
        idx = s.abs().idxmax() if absval else s.idxmax()
        return sub.loc[idx]

    def add(prefix: str, row: Any, extra_cols: list[str] | None = None):
        if row is None:
            out[f"{prefix}_raw"] = None
            out[f"{prefix}_abs"] = None
            return
        v = _f(row.get("raw_score"))
        out[f"{prefix}_raw"] = v
        out[f"{prefix}_abs"] = abs(v) if v is not None else None
        for col, key in [("track_name", "track"), ("imputation_mode", "imputation"),
                         ("splice_site_type", "site_type"), ("junction_Start", "junction_start"),
                         ("junction_End", "junction_end")]:
            if col in row.index:
                val = row.get(col)
                if isinstance(val, float) and np.isnan(val):
                    val = None
                if hasattr(val, "item"):
                    val = val.item()
                out[f"{prefix}_{key}"] = val
        if extra_cols:
            for c in extra_cols:
                out[f"{prefix}_{c}"] = row.get(c)
    g = df[df["gene_name"] == gene]
    rna = g[df["variant_scorer"].str.contains("GeneMaskLFCScorer", na=False) & (df["output_type"] == "RNA_SEQ")]
    rna_act = g[df["variant_scorer"].str.contains("GeneMaskActiveScorer", na=False) & (df["output_type"] == "RNA_SEQ")]
    add("rna_lfc", best(rna))
    r = out.get("rna_lfc_raw")
    out["rna_lfc_direction"] = "up" if (r is not None and r > 0) else ("down" if (r is not None and r < 0) else "none")
    obs = rna[rna["imputation_mode"].str.lower() == "observed"]
    add("rna_lfc_observed", best(obs))
    add("rna_active", best(rna_act, absval=False))
    out["rna_expressed"] = bool(out.get("rna_active_raw") is not None and out["rna_active_raw"] > 1.25)

    sj = g[df["variant_scorer"].str.contains("SpliceJunctionScorer", na=False)]
    add("splice_junction", best(sj))
    su = g[df["variant_scorer"].str.contains("GeneMaskSplicingScorer", na=False) & (df["output_type"] == "SPLICE_SITE_USAGE")]
    add("splice_usage", best(su))
    ss = g[df["variant_scorer"].str.contains("GeneMaskSplicingScorer", na=False) & (df["output_type"] == "SPLICE_SITES")]
    add("splice_site", best(ss))
    sj_obs = sj[sj["imputation_mode"].str.lower() == "observed"]
    add("splice_junction_observed", best(sj_obs))

    # Variant-centered tracks + extra modalities.
    for key, prefix in [
        ("ATAC", "atac"), ("CHIP_HISTONE", "chip_histone"), ("CONTACT_MAPS", "contact_maps"),
        ("CAGE", "cage"), ("POLYADENYLATION", "polyadenylation"), ("METHYLATION", "methylation"),
        ("DNASE", "dnase"), ("CHIP_TF", "chip_tf"),
    ]:
        sub = df[df["output_type"] == key]
        if sub.empty:
            # Some scorers report under variant_scorer name rather than output_type.
            sub = df[df["variant_scorer"].str.contains(key, case=False, na=False)]
        add(prefix, best(sub))
        obs_sub = sub[sub["imputation_mode"].str.lower() == "observed"] if len(sub) else sub
        add(f"{prefix}_observed", best(obs_sub))

    out["splice_max_abs"] = max([v for v in [out.get("splice_junction_abs"), out.get("splice_usage_abs"), out.get("splice_site_abs")] if v is not None], default=None)
    out["chromatin_max_abs"] = max([v for v in [out.get("atac_abs"), out.get("chip_histone_abs")] if v is not None], default=None)
    out["any_track_max_abs"] = max([v for v in [out.get("splice_max_abs"), out.get("rna_lfc_abs"), out.get("chromatin_max_abs"), out.get("contact_maps_abs"), out.get("cage_abs"), out.get("polyadenylation_abs"), out.get("methylation_abs")] if v is not None], default=None)
    out["n_splice_junction_rows"] = int(len(sj))
    return out


def _score_one(client: Any, rec: dict[str, Any], condition: str, label: str, scorer_keys: list[str], force: bool = False) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers
    key = slug(rec["chrom"], int(rec["pos"]), rec["ref"], rec["alt"])
    tpath, spath = _paths(key, condition)
    cached = load_json(spath)
    if cached is not None and not force:
        return cached
    v1t, v1s = _find_v1(key, condition)
    if v1s is not None and not force:
        v1sum = load_json(v1s)
        if v1sum is not None:
            # V1 summary is kept; extra keys are simply absent.
            save_json(spath, v1sum)
            return v1sum
    if tpath.exists() and not force:
        tidy = pd.read_csv(tpath)
    else:
        v = genome.Variant(chromosome=rec["chrom"], position=int(rec["pos"]), reference_bases=rec["ref"], alternate_bases=rec["alt"])
        interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
        scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in scorer_keys]
        last_exc = None
        tidy = pd.DataFrame()
        for attempt in range(5):
            try:
                throttle("ag2", 0.35)
                scores = client.score_variant(interval=interval, variant=v, variant_scorers=scorers, condition=condition)
                tidy = variant_scorers.tidy_scores(scores)
                tpath.parent.mkdir(parents=True, exist_ok=True)
                tidy.to_csv(tpath, index=False, compression="gzip")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("429", "503", "rate", "quota", "resource_exhausted", "unavailable", "deadline")):
                    wait = min(30.0 * (2 ** attempt), 240.0)
                else:
                    wait = min(4.0 * (2 ** attempt), 60.0)
                print(f"[ag2] retry {attempt + 1}/5 in {wait:.0f}s ({type(exc).__name__})", flush=True)
                time.sleep(wait)
        if last_exc is not None:
            summary = summarize_extended(pd.DataFrame(), rec.get("gene", ""), condition, label)
            summary.update({"variant_key": key, "variant_id": rec.get("variant_id_vcf", rec.get("variant_id", "")), "gene": rec.get("gene", ""), "chrom": rec["chrom"], "pos": int(rec["pos"]), "ref": rec["ref"], "alt": rec["alt"], "ag2_error": f"{type(last_exc).__name__}: {last_exc}"[:300]})
            return summary
    summary = summarize_extended(tidy, rec.get("gene", ""), condition, label)
    summary.update({"variant_key": key, "variant_id": rec.get("variant_id_vcf", rec.get("variant_id", "")), "gene": rec.get("gene", ""), "chrom": rec["chrom"], "pos": int(rec["pos"]), "ref": rec["ref"], "alt": rec["alt"]})
    save_json(spath, summary)
    return summary


def score_table(df: pd.DataFrame, extra_conditions: bool = True, force: bool = False, workers: int = 6,
                scorer_keys: list[str] | None = None) -> pd.DataFrame:
    """Score a table with disease (per domain_id) + hepatocyte conditions.

    df needs: variant_id, gene, chrom, pos, ref, alt, domain_id.
    """
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AlphaGenome scoring.")
    from alphagenome.models.v2 import dna_client
    client = dna_client.create(get_api_key(), timeout=180)
    keys = scorer_keys or EXTENDED_SCORER_KEYS
    df = df.copy()
    if "pos" not in df.columns:
        df["pos"] = pd.to_numeric(df.get("vcf_pos", df.get("affected_start")), errors="coerce").astype(int)
    if "variant_id" not in df.columns:
        df["variant_id"] = df.get("variant_id_vcf", df["chrom"].astype(str) + ":" + df["pos"].astype(str) + ":" + df["ref"].astype(str) + ">" + df["alt"].astype(str))
    tasks = []
    recs = df.to_dict("records")
    for rec in recs:
        did = rec.get("domain_id") or ("domain1" if rec.get("gene") in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2")
        cond, label = DISEASE_CONDITIONS[did]
        tasks.append((rec, cond, label))
        if extra_conditions:
            tasks.append((rec, CONTROL_CONDITION[0], CONTROL_CONDITION[1]))
    def run(task):
        rec, cond, label = task
        return _score_one(client, rec, cond, label, keys, force=force)
    rows = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run, t) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            try:
                rows.append(fut.result())
            except Exception as exc:
                print(f"[ag2] task failed: {exc}", flush=True)
            if i % 8 == 0 or i == len(futs):
                print(f"[ag2] {i}/{len(futs)}", flush=True)
    out = pd.DataFrame(rows)
    return out
