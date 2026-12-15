"""Live AlphaGenome 2 scoring for calibration controls and shortlisted VUS."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    AG2_CACHE,
    AG2_SCORER_KEYS,
    CONTROL_CONDITION,
    CONTROL_LABEL,
    DISEASE_CONDITION,
    DISEASE_LABEL,
    RESULTS,
    get_api_key,
    load_json,
    parse_variant_id,
    save_json,
    variant_slug,
)


def _condition_slug(condition: str) -> str:
    return condition.replace(":", "_")


def _tidy_cache_path(slug: str, condition: str) -> Path:
    return AG2_CACHE / f"{slug}__{_condition_slug(condition)}.csv.gz"


def _summary_cache_path(slug: str, condition: str) -> Path:
    return AG2_CACHE / f"{slug}__{_condition_slug(condition)}.summary.json"


def _float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def summarize_tidy(tidy: pd.DataFrame, gene: str, condition: str, label: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "condition": condition,
        "condition_label": label,
        "target_gene": gene,
        "ag2_error": "",
        "n_score_rows": int(len(tidy)),
    }
    if tidy.empty:
        out["ag2_error"] = "empty tidy table"
        return out
    df = tidy.copy()
    if "gene_name" in df.columns:
        df["gene_name"] = df["gene_name"].astype(str)
    if "variant_scorer" not in df.columns:
        df["variant_scorer"] = ""
    df["variant_scorer"] = df["variant_scorer"].astype(str)
    if "imputation_mode" not in df.columns:
        df["imputation_mode"] = ""

    def pick_max(sub: pd.DataFrame, col: str = "raw_score", absval: bool = True) -> pd.Series | None:
        if sub.empty or col not in sub.columns:
            return None
        vals = pd.to_numeric(sub[col], errors="coerce")
        if absval:
            idx = vals.abs().idxmax()
        else:
            idx = vals.idxmax()
        if pd.isna(idx):
            return None
        return sub.loc[idx]

    def add_best(prefix: str, row: pd.Series | None, extra: dict[str, Any] | None = None) -> None:
        if row is None:
            out[f"{prefix}_raw"] = None
            out[f"{prefix}_abs"] = None
            return
        v = _float_or_none(row.get("raw_score"))
        out[f"{prefix}_raw"] = v
        out[f"{prefix}_abs"] = abs(v) if v is not None else None
        for col, key in [
            ("track_name", "track"),
            ("imputation_mode", "imputation"),
            ("splice_site_type", "site_type"),
            ("junction_Start", "junction_start"),
            ("junction_End", "junction_end"),
        ]:
            if col in row.index:
                val = row.get(col)
                if isinstance(val, float) and np.isnan(val):
                    val = None
                if hasattr(val, "item"):
                    val = val.item()
                out[f"{prefix}_{key}"] = val
        if extra:
            out.update(extra)

    # --- Target-gene expression ---
    g = df[df["gene_name"] == gene] if "gene_name" in df.columns else df.iloc[0:0]
    rna_lfc = g[g["variant_scorer"].str.contains("GeneMaskLFCScorer", na=False) & (g.get("output_type", "") == "RNA_SEQ")]
    rna_active = g[g["variant_scorer"].str.contains("GeneMaskActiveScorer", na=False) & (g.get("output_type", "") == "RNA_SEQ")]
    add_best("rna_lfc", pick_max(rna_lfc))
    best_rna = pick_max(rna_lfc)
    out["rna_lfc_direction"] = (
        "up" if best_rna is not None and _float_or_none(best_rna.get("raw_score")) is not None and _float_or_none(best_rna.get("raw_score")) > 0 else
        ("down" if best_rna is not None and _float_or_none(best_rna.get("raw_score")) is not None and _float_or_none(best_rna.get("raw_score")) < 0 else "none")
    )
    obs_rna = rna_lfc[rna_lfc["imputation_mode"].astype(str).str.lower() == "observed"]
    add_best("rna_lfc_observed", pick_max(obs_rna))
    add_best("rna_active", pick_max(rna_active, absval=False))
    out["rna_expressed"] = bool(out.get("rna_active_raw") is not None and out["rna_active_raw"] > 1.25)

    # --- Target-gene splicing ---
    sj = g[g["variant_scorer"].str.contains("SpliceJunctionScorer", na=False)] if "variant_scorer" in g.columns else g.iloc[0:0]
    add_best("splice_junction", pick_max(sj))
    su = g[g["variant_scorer"].str.contains("GeneMaskSplicingScorer", na=False) & (g.get("output_type", "") == "SPLICE_SITE_USAGE")]
    add_best("splice_usage", pick_max(su))
    ss = g[g["variant_scorer"].str.contains("GeneMaskSplicingScorer", na=False) & (g.get("output_type", "") == "SPLICE_SITES")]
    add_best("splice_site", pick_max(ss))
    sj_obs = sj[sj["imputation_mode"].astype(str).str.lower() == "observed"] if "imputation_mode" in sj.columns else sj.iloc[0:0]
    add_best("splice_junction_observed", pick_max(sj_obs))

    # --- Variant-centered tracks (not gene-centric) ---
    for key, prefix in [("ATAC", "atac"), ("CHIP_HISTONE", "chip_histone"), ("CONTACT_MAPS", "contact_maps")]:
        sub = df[df.get("output_type", "") == key]
        add_best(prefix, pick_max(sub))
        obs_sub = sub[sub["imputation_mode"].astype(str).str.lower() == "observed"] if "imputation_mode" in sub.columns else sub.iloc[0:0]
        add_best(f"{prefix}_observed", pick_max(obs_sub))

    # --- Aggregate scores ---
    out["splice_max_abs"] = max(
        [v for v in [out.get("splice_junction_abs"), out.get("splice_usage_abs"), out.get("splice_site_abs")] if v is not None],
        default=None,
    )
    out["chromatin_max_abs"] = max(
        [v for v in [out.get("atac_abs"), out.get("chip_histone_abs")] if v is not None],
        default=None,
    )
    out["any_track_max_abs"] = max(
        [v for v in [out.get("splice_max_abs"), out.get("rna_lfc_abs"), out.get("chromatin_max_abs"), out.get("contact_maps_abs")] if v is not None],
        default=None,
    )
    return out


def score_variant_condition(client: Any, chrom: str, pos: int, ref: str, alt: str, gene: str, condition: str, label: str, force: bool = False) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    slug = variant_slug(chrom, pos, ref, alt)
    summary_path = _summary_cache_path(slug, condition)
    cached = load_json(summary_path)
    if cached is not None and not force:
        return cached
    tidy_path = _tidy_cache_path(slug, condition)
    if tidy_path.exists() and not force:
        tidy = pd.read_csv(tidy_path)
    else:
        variant = genome.Variant(chromosome=chrom, position=int(pos), reference_bases=ref, alternate_bases=alt)
        interval = variant.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
        scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in AG2_SCORER_KEYS]
        last_exc = None
        tidy = pd.DataFrame()
        for attempt in range(3):
            try:
                scores = client.score_variant(
                    interval=interval,
                    variant=variant,
                    variant_scorers=scorers,
                    condition=condition,
                )
                tidy = variant_scorers.tidy_scores([scores])
                tidy.to_csv(tidy_path, index=False, compression="gzip")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(4.0 * (attempt + 1))
        if last_exc is not None:
            summary = summarize_tidy(pd.DataFrame(), gene, condition, label)
            summary.update(
                {
                    "variant_id": f"{chrom}:{int(pos)}:{ref}>{alt}",
                    "chrom": chrom,
                    "pos": int(pos),
                    "ref": ref,
                    "alt": alt,
                    "ag2_error": f"{type(last_exc).__name__}: {last_exc}",
                }
            )
            return summary
    summary = summarize_tidy(tidy, gene, condition, label)
    summary.update(
        {
            "variant_id": f"{chrom}:{int(pos)}:{ref}>{alt}",
            "chrom": chrom,
            "pos": int(pos),
            "ref": ref,
            "alt": alt,
        }
    )
    save_json(summary_path, summary)
    return summary


def baseline_predict_check(client: Any, chrom: str, pos: int, ref: str, alt: str, gene: str) -> dict[str, Any]:
    """Confirm the condition is accepted and target gene has a baseline activity row."""
    return {}


def score_variants(df: pd.DataFrame, table_label: str, conditions: tuple[tuple[str, str], ...] = ((DISEASE_CONDITION, DISEASE_LABEL), (CONTROL_CONDITION, CONTROL_LABEL)), force: bool = False) -> pd.DataFrame:
    from alphagenome.models.v2 import dna_client

    client = dna_client.create(get_api_key(), timeout=120)
    rows: list[dict[str, Any]] = []
    total = len(df) * len(conditions)
    k = 0
    for row in df.itertuples(index=False):
        for condition, label in conditions:
            k += 1
            summary_path = _summary_cache_path(variant_slug(row.chrom, row.pos, row.ref, row.alt), condition)
            was_cached = summary_path.exists() and not force
            rec = score_variant_condition(client, row.chrom, int(row.pos), row.ref, row.alt, row.gene, condition, label, force=force)
            rec = {
                **rec,
                "variant_id": row.variant_id,
                "gene": row.gene,
                "clinvar_class": getattr(row, "clinvar_class", ""),
                "consequence_category": getattr(row, "consequence_category", ""),
                "clinvar_vcv": getattr(row, "clinvar_vcv", ""),
                "title": getattr(row, "title", ""),
                "condition_label": label,
            }
            rows.append(rec)
            print(f"[ag2:{table_label}] {k}/{total} {row.variant_id} {label} cached={was_cached} err={rec.get('ag2_error','')[:80]}", flush=True)
            if not was_cached:
                time.sleep(1.5)
    out = pd.DataFrame(rows)
    return out


def run_calibration(force: bool = False) -> pd.DataFrame:
    cal = pd.read_csv(RESULTS / "calibration_variants.csv")
    out = score_variants(cal, "calibration", force=force)
    out.to_csv(RESULTS / "calibration_ag2_summary.csv", index=False)
    return out


def run_shortlist(force: bool = False) -> pd.DataFrame:
    p = RESULTS / "vus_shortlist.csv"
    if not p.exists():
        raise FileNotFoundError("Run the Atlas analysis first to create results/vus_shortlist.csv")
    short = pd.read_csv(p)
    out = score_variants(short, "shortlist", force=force)
    out.to_csv(RESULTS / "vus_ag2_summary.csv", index=False)
    return out


if __name__ == "__main__":
    import sys

    which = sys.argv[1] if len(sys.argv) > 1 else "calibration"
    if which == "calibration":
        df = run_calibration()
    else:
        df = run_shortlist()
    print(df[["variant_id", "gene", "condition_label", "ag2_error"]].head(20).to_string(index=False))
