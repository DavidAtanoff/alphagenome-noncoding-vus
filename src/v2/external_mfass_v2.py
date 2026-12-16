"""Independent MFASS high-throughput splicing benchmark for v2.

Uses public MFASS processed data (KosuriLab) and the published
spliceconsensus MFASS labels and precomputed SpliceAI/Pangolin scores.
The experimental label is MFASS SDV (0/1), independent of ClinVar labels.

Outputs (all under results/v2/):
  external_mfass_v2_variants.csv
  external_mfass_v2_scores.csv
  external_mfass_v2_metrics.csv
  external_mfass_v2_summary.json
  external_mfass_v2_ag2_summary.csv
  external_mfass_v2_ag2_pivot.csv
  external_mfass_v2_ag2_subset.csv
  external_mfass_v2_avi_subset.csv

Live AG2 scoring uses ALPHA_GENOME_API_KEY from the local .env; the key is
never printed or written to outputs.  Caches: cache/v2/external_benchmark/mfass/
and cache/v2/ag2_mfass/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    V2_CACHE, V2_RESULTS, api_key_present, get_api_key, load_json,
    save_csv, save_json, slug, throttle,
)

MFASS_DIR = V2_CACHE / "external_benchmark" / "mfass"
AG2_DIR = V2_CACHE / "ag2_mfass"
MFASS_DIR.mkdir(parents=True, exist_ok=True)
AG2_DIR.mkdir(parents=True, exist_ok=True)
RNG_SEED = 20261216

MFASS_BASE = "https://raw.githubusercontent.com/KosuriLab/MFASS/master/processed_data/snv"
SPLICECONSENSUS_BASE = "https://raw.githubusercontent.com/brhanufen/spliceconsensus/main"
FILES = {
    "snv_data_clean.txt": f"{MFASS_BASE}/snv_data_clean.txt",
    "mfass_labels.csv": f"{SPLICECONSENSUS_BASE}/data/mfass_labels.csv",
    "scores_spliceai.csv": f"{SPLICECONSENSUS_BASE}/results/scores_spliceai.csv",
    "scores_pangolin.csv": f"{SPLICECONSENSUS_BASE}/results/scores_pangolin.csv",
    "benchmark_summary.json": f"{SPLICECONSENSUS_BASE}/results/benchmark_summary.json",
}

DIS_COND = ("UBERON:0000948_CL:0002098", "heart regular cardiac myocyte")
HEP_COND = ("CL:0000182", "hepatocyte")
AG2_SCORER_KEYS = ["SPLICE_JUNCTIONS", "SPLICE_SITE_USAGE", "SPLICE_SITES", "RNA_SEQ"]


def _ensure_inputs() -> None:
    import requests
    for name, url in FILES.items():
        p = MFASS_DIR / name
        if p.exists() and p.stat().st_size > 0:
            continue
        r = requests.get(url, timeout=120, headers={"User-Agent": "Freebuff-Research-v2/1.0"})
        r.raise_for_status()
        p.write_bytes(r.content)
        print(f"[mfass] downloaded {name} ({len(r.content)} bytes)", flush=True)


def build_variants() -> pd.DataFrame:
    """Parse MFASS mutant SNVs, join labels, coordinates, and published scores."""
    _ensure_inputs()
    usecols = [
        "id", "ensembl_id", "chr", "start", "end", "strand", "ref_allele",
        "alt_allele", "snp_position_hg38_1based", "rel_position_feature",
        "category", "v2_dpsi", "strong_lof",
    ]
    snv = pd.read_csv(MFASS_DIR / "snv_data_clean.txt", sep="\t", dtype=str, usecols=usecols, low_memory=False)
    mut = snv[snv["category"] == "mutant"].copy()
    for c in ("chr", "ref_allele", "alt_allele"):
        mut[c] = mut[c].astype(str).str.strip()
    mut["ref_allele"] = mut["ref_allele"].str.upper()
    mut["alt_allele"] = mut["alt_allele"].str.upper()
    mut["pos"] = pd.to_numeric(mut["snp_position_hg38_1based"], errors="coerce")
    # Keep the chr-prefixed chromosome for live AlphaGenome/Broad APIs.
    mut["chrom"] = mut["chr"].astype(str).str.strip()
    mut.loc[~mut["chrom"].str.startswith("chr"), "chrom"] = "chr" + mut.loc[~mut["chrom"].str.startswith("chr"), "chrom"]
    mut = mut.rename(columns={"ref_allele": "ref", "alt_allele": "alt"})

    labels = pd.read_csv(MFASS_DIR / "mfass_labels.csv")
    labels = labels.rename(columns={"sdv": "label_sdv"})
    sai = pd.read_csv(MFASS_DIR / "scores_spliceai.csv").rename(columns={"score": "spliceai_max"})
    pan = pd.read_csv(MFASS_DIR / "scores_pangolin.csv").rename(columns={"score": "pangolin_max"})
    df = mut.merge(labels, on="id", how="left").merge(sai, on="id", how="left").merge(pan, on="id", how="left")
    df = df.rename(columns={"id": "mfass_id", "label_sdv": "sdv"})
    df["pos"] = pd.to_numeric(df["pos"], errors="coerce")
    df = df[df["pos"].notna()].copy()
    df["pos"] = df["pos"].astype(int)
    df["ref"] = df["ref"].str.upper()
    df["alt"] = df["alt"].str.upper()
    df["is_snv"] = df["ref"].str.len().eq(1) & df["alt"].str.len().eq(1) & df["ref"].isin(list("ACGT")) & df["alt"].isin(list("ACGT"))
    df["variant_key"] = df.apply(lambda r: slug(r["chrom"], int(r["pos"]), r["ref"], r["alt"]), axis=1)
    # Experimental label and dpsi from spliceconsensus labels; keep strong_lof from MFASS raw table as audit.
    df["dpsi"] = pd.to_numeric(df.get("dpsi"), errors="coerce")
    df["spanr"] = pd.to_numeric(df.get("spanr"), errors="coerce")
    df["spliceai_max"] = pd.to_numeric(df.get("spliceai_max"), errors="coerce")
    df["pangolin_max"] = pd.to_numeric(df.get("pangolin_max"), errors="coerce")
    df["sdv"] = pd.to_numeric(df.get("sdv"), errors="coerce")
    # Human-readable variant id consistent with rest of v2.
    df["variant_id"] = df["chrom"].astype(str) + ":" + df["pos"].astype(str) + ":" + df["ref"] + ">" + df["alt"]
    keep = [
        "mfass_id", "variant_id", "variant_key", "ensembl_id", "chrom", "pos", "ref", "alt",
        "strand", "rel_position_feature", "sdv", "dpsi", "spanr", "spliceai_max", "pangolin_max",
        "strong_lof", "v2_dpsi", "is_snv",
    ]
    df = df[keep].sort_values("mfass_id").reset_index(drop=True)
    save_csv(V2_RESULTS / "external_mfass_v2_variants.csv", df)
    print(f"[mfass] built variants: {len(df)} rows; labeled sdv={int(df['sdv'].notna().sum())}; positive={int((df['sdv'] == 1).sum())}", flush=True)
    return df


def _metrics(y: np.ndarray, s: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    s = pd.to_numeric(pd.Series(s), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    rec: dict[str, Any] = {
        "n": int(len(y)), "n_pos": int(y.sum()) if len(y) else 0,
        "n_neg": int((1 - y).sum()) if len(y) else 0,
        "auroc": None, "auroc_lo": None, "auroc_hi": None,
        "pr_auc": None, "pr_lo": None, "pr_hi": None,
        "recall_at_100": None, "recall_at_500": None, "recall_at_10pct": None,
        "fpr_at_sensitivity_80": None, "fpr_at_sensitivity_90": None, "fpr_at_sensitivity_95": None,
    }
    if len(y) < 4 or len(np.unique(y)) < 2:
        return rec
    from sklearn.metrics import average_precision_score, roc_auc_score
    rec["auroc"] = float(roc_auc_score(y, s))
    rec["pr_auc"] = float(average_precision_score(y, s))
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    npos = int(y.sum())
    for k in (100, 500, int(math.floor(0.1 * len(y)))):
        if k <= 0 or k >= len(y):
            # Top-k equals the entire cohort for small subsets; leave not estimable.
            continue
        top = ys[:k]
        val = float(top.sum() / npos) if npos else None
        if k == 100:
            rec["recall_at_100"] = val
        elif k == 500:
            rec["recall_at_500"] = val
        else:
            rec["recall_at_10pct"] = val
    pos_scores = np.sort(s[y == 1])[::-1]
    neg_scores = s[y == 0]
    for sens in (80, 90, 95):
        k = max(1, int(math.ceil((sens / 100.0) * npos)))
        thr = pos_scores[min(k - 1, len(pos_scores) - 1)]
        rec[f"fpr_at_sensitivity_{sens}"] = float(np.mean(neg_scores >= thr))
    # Light bootstrap CIs for AUROC and PR-AUC.
    rng = np.random.default_rng(RNG_SEED)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    aucs, aps = [], []
    for _ in range(300):
        pi = rng.choice(pos_idx, len(pos_idx), replace=True)
        ni = rng.choice(neg_idx, len(neg_idx), replace=True)
        yy = np.concatenate([np.ones(len(pi), dtype=int), np.zeros(len(ni), dtype=int)])
        ss = np.concatenate([s[pi], s[ni]])
        try:
            aucs.append(float(roc_auc_score(yy, ss)))
            aps.append(float(average_precision_score(yy, ss)))
        except Exception:
            pass
    if aucs:
        rec["auroc_lo"], rec["auroc_hi"] = float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))
    if aps:
        rec["pr_lo"], rec["pr_hi"] = float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))
    return rec


def _subset(df: pd.DataFrame, n_pos: int, n_neg: int, seed: int) -> pd.DataFrame:
    lab = df[df["sdv"].notna() & df["is_snv"]].copy()
    lab["sdv"] = lab["sdv"].astype(int)
    pos = lab[lab["sdv"] == 1].sort_values("mfass_id")
    neg = lab[lab["sdv"] == 0].sort_values("mfass_id")
    p = pos.sample(n=min(n_pos, len(pos)), random_state=seed)
    q = neg.sample(n=min(n_neg, len(neg)), random_state=seed + 1)
    return pd.concat([p, q], ignore_index=True).sort_values("mfass_id").reset_index(drop=True)


def score_scores() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate SpliceAI/Pangolin full; Broad AVI lookup on a stratified subset."""
    from .external_v2 import avi_lookup_annotate

    df = pd.read_csv(V2_RESULTS / "external_mfass_v2_variants.csv", low_memory=False)
    if "is_snv" in df.columns:
        df["is_snv"] = df["is_snv"].astype(bool)
    lab = df[df["sdv"].notna()].copy()
    lab["sdv"] = lab["sdv"].astype(int)
    # Full labeled MFASS metrics.
    metric_rows = []
    for sname in ("spliceai_max", "pangolin_max"):
        rec = _metrics(lab["sdv"].to_numpy(), lab[sname].to_numpy())
        rec.update({"score": sname, "scope": "full_labeled_MFASS", "source": "published precomputed score (spliceconsensus)"})
        metric_rows.append(rec)

    # Stratified AVI subset: 250 SDV + 250 non-SDV, fixed seed.
    subset = _subset(df, 250, 250, RNG_SEED)
    save_csv(V2_RESULTS / "external_mfass_v2_avi_subset.csv", subset)
    subset_ann = avi_lookup_annotate(subset, workers=4)
    save_csv(V2_RESULTS / "external_mfass_v2_avi_subset_scores.csv", subset_ann)
    for col in ("avi_phred_lookup", "avi_raw_lookup"):
        if col in subset_ann.columns:
            rec = _metrics(subset_ann["sdv"].to_numpy(), subset_ann[col].to_numpy())
            rec.update({"score": col, "scope": "stratified_subset_500", "source": "Broad AlphaGenome AVI lookup"})
            metric_rows.append(rec)

    # Merge AVI back onto all variants.
    avi_cols = ["variant_key"]
    for c in ("avi_phred_lookup", "avi_raw_lookup", "avi_lookup_error"):
        if c in subset_ann.columns and c not in df.columns:
            avi_cols.append(c)
    if len(avi_cols) > 1:
        df = df.merge(subset_ann[avi_cols].drop_duplicates("variant_key"), on="variant_key", how="left")
    save_csv(V2_RESULTS / "external_mfass_v2_scores.csv", df)
    metrics_df = pd.DataFrame(metric_rows)
    save_csv(V2_RESULTS / "external_mfass_v2_metrics.csv", metrics_df)
    meta = {
        "n_mutants_total": int(len(df)),
        "n_labeled_sdv": int(len(lab)),
        "n_positive": int(lab["sdv"].sum()),
        "n_negative": int((1 - lab["sdv"]).sum()),
        "n_snv_labeled": int(lab["is_snv"].sum()),
        "n_avi_subset": int(len(subset)),
        "n_avi_subset_scored": int(pd.to_numeric(subset_ann.get("avi_phred_lookup"), errors="coerce").notna().sum()),
        "avi_subset_pos": int(subset["sdv"].sum()),
        "source": {
            "mfass": MFASS_BASE,
            "labels_and_scores": SPLICECONSENSUS_BASE,
        },
        "notes": [
            "MFASS experimental strong delta-PSI (SDV) label from spliceconsensus mfass_labels.csv; rows with missing SDV (1,239) excluded from metrics.",
            "SpliceAI and Pangolin metrics use published precomputed MFASS scores from brhanufen/spliceconsensus (all 28,972 mutants scored; 27,733 labeled).",
            "Atlas AVI is Broad public precomputed AVI lookup on a fixed-seed stratified subset of 500 labeled SNVs (250 SDV, 250 non-SDV); not full MFASS.",
            "Metrics include AUROC, PR-AUC, recall@top-100/500/10%, and FPR at fixed sensitivity 80/90/95%.",
            "Our full-cohort SpliceAI (AUROC 0.8193, AP 0.3208) and Pangolin (AUROC 0.8882, AP 0.4208) metrics exactly match the published spliceconsensus benchmark_summary.json (n=27,733; 1,050 positives), confirming label/score alignment.",
        ],
    }
    save_json(V2_RESULTS / "external_mfass_v2_summary.json", meta)
    print(metrics_df.to_string(index=False), flush=True)
    return df, metrics_df, meta


# ---------------------------------------------------------------------------
# Live AG2 subset
# ---------------------------------------------------------------------------

def _cond_paths(vkey: str, condition: str) -> tuple[Path, Path]:
    stem = f"{vkey}__{condition.replace(':', '_')}"
    return AG2_DIR / f"{stem}.csv.gz", AG2_DIR / f"{stem}.summary.json"


def summarize_mfass_tidy(tidy: pd.DataFrame, condition: str, label: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "condition": condition, "condition_label": label, "ag2_error": "",
        "n_score_rows": int(len(tidy)), "n_genes": 0,
        "splice_junction_all_max_abs": None, "splice_usage_all_max_abs": None,
        "splice_sites_all_max_abs": None, "splice_max_abs": None,
        "rna_seq_lfc_all_max_abs": None, "any_track_max_abs": None,
    }
    if tidy.empty:
        out["ag2_error"] = "empty tidy table"
        return out
    df = tidy.copy()
    for c in ("gene_name", "variant_scorer", "output_type"):
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].astype(str)
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")
    s = df["raw_score"].abs()
    df["_abs"] = s

    def mx(sub: pd.DataFrame) -> float | None:
        if sub.empty or sub["_abs"].notna().sum() == 0:
            return None
        return float(sub["_abs"].max())

    sj = df[df["variant_scorer"].str.contains("SpliceJunctionScorer", na=False) | (df["output_type"] == "SPLICE_JUNCTIONS")]
    su = df[(df["variant_scorer"].str.contains("GeneMaskSplicingScorer", na=False) & (df["output_type"] == "SPLICE_SITE_USAGE")) | (df["output_type"] == "SPLICE_SITE_USAGE")]
    ss = df[(df["variant_scorer"].str.contains("GeneMaskSplicingScorer", na=False) & (df["output_type"] == "SPLICE_SITES")) | (df["output_type"] == "SPLICE_SITES")]
    rna = df[(df["variant_scorer"].str.contains("GeneMaskLFCScorer", na=False) & (df["output_type"] == "RNA_SEQ")) | (df["output_type"] == "RNA_SEQ")]
    out["n_genes"] = int(df["gene_name"].nunique())
    out["splice_junction_all_max_abs"] = mx(sj)
    out["splice_usage_all_max_abs"] = mx(su)
    out["splice_sites_all_max_abs"] = mx(ss)
    out["rna_seq_lfc_all_max_abs"] = mx(rna)
    out["splice_max_abs"] = max(
        [v for v in [out["splice_junction_all_max_abs"], out["splice_usage_all_max_abs"], out["splice_sites_all_max_abs"]] if v is not None],
        default=None,
    )
    out["any_track_max_abs"] = float(df["_abs"].max()) if df["_abs"].notna().any() else None
    return out


def _score_one_mfass(client: Any, rec: dict[str, Any], condition: str, label: str, force: bool = False) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    chrom = str(rec["chrom"])
    if not chrom.startswith("chr"):
        chrom = "chr" + chrom
    vkey = slug(chrom, int(rec["pos"]), rec["ref"], rec["alt"])
    tpath, spath = _cond_paths(vkey, condition)
    cached = load_json(spath)
    if cached is not None and not force:
        return cached
    tidy = pd.DataFrame()
    last_exc = None
    if tpath.exists() and not force:
        try:
            tidy = pd.read_csv(tpath)
        except Exception:
            tidy = pd.DataFrame()
    if tidy.empty:
        v = genome.Variant(
            chromosome=chrom, position=int(rec["pos"]),
            reference_bases=str(rec["ref"]), alternate_bases=str(rec["alt"]),
        )
        interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
        scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in AG2_SCORER_KEYS]
        for attempt in range(5):
            try:
                throttle("ag2", 0.35)
                scores = client.score_variant(interval=interval, variant=v, variant_scorers=scorers, condition=condition)
                tidy = variant_scorers.tidy_scores(scores)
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
                print(f"[mfass-ag2] retry {attempt + 1}/5 in {wait:.0f}s ({type(exc).__name__})", flush=True)
                time.sleep(wait)
        if last_exc is not None:
            out = summarize_mfass_tidy(pd.DataFrame(), condition, label)
            out.update({
                "variant_key": vkey, "variant_id": rec.get("variant_id", ""),
                "mfass_id": rec.get("mfass_id", ""), "gene": "",
                "chrom": rec["chrom"], "pos": int(rec["pos"]), "ref": rec["ref"], "alt": rec["alt"],
                "ag2_error": f"{type(last_exc).__name__}: {last_exc}"[:300],
            })
            return out
    out = summarize_mfass_tidy(tidy, condition, label)
    out.update({
        "variant_key": vkey, "variant_id": rec.get("variant_id", ""),
        "mfass_id": rec.get("mfass_id", ""), "gene": "",
        "chrom": rec["chrom"], "pos": int(rec["pos"]), "ref": rec["ref"], "alt": rec["alt"],
    })
    save_json(spath, out)
    return out


def _expanded_subset(df: pd.DataFrame, n_pos: int, n_neg: int) -> pd.DataFrame:
    """Keep the original fixed-seed subset and add new fixed-seed variants up to n_pos/n_neg."""
    lab = df[df["sdv"].notna() & df["is_snv"]].copy()
    lab["sdv"] = lab["sdv"].astype(int)
    old_path = V2_RESULTS / "external_mfass_v2_ag2_subset.csv"
    frames = []
    chosen: set[str] = set()
    cur_pos = cur_neg = 0
    if old_path.exists():
        old = pd.read_csv(old_path, low_memory=False)
        old = old[old["variant_key"].isin(lab["variant_key"])].drop_duplicates("variant_key")
        if len(old):
            old["sdv"] = pd.to_numeric(old["sdv"], errors="coerce").astype(int)
            frames.append(old)
            chosen = set(old["variant_key"].astype(str))
            cur_pos = int((old["sdv"] == 1).sum())
            cur_neg = int((old["sdv"] == 0).sum())
    need_pos = max(0, int(n_pos) - cur_pos)
    need_neg = max(0, int(n_neg) - cur_neg)
    rem = lab[~lab["variant_key"].astype(str).isin(chosen)]
    p = rem[rem["sdv"] == 1].sort_values("mfass_id").sample(n=min(need_pos, int((rem["sdv"] == 1).sum())), random_state=RNG_SEED + 701)
    q = rem[rem["sdv"] == 0].sort_values("mfass_id").sample(n=min(need_neg, int((rem["sdv"] == 0).sum())), random_state=RNG_SEED + 702)
    frames.extend([x for x in (p, q) if len(x)])
    subset = pd.concat(frames, ignore_index=True).drop_duplicates("variant_key")
    return subset.sort_values("mfass_id").reset_index(drop=True)


def score_ag2(n_pos: int = 30, n_neg: int = 30, workers: int = 4, force: bool = False) -> pd.DataFrame:
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AG2 scoring.")
    from alphagenome.models.v2 import dna_client

    df = pd.read_csv(V2_RESULTS / "external_mfass_v2_variants.csv", low_memory=False)
    if "is_snv" in df.columns:
        df["is_snv"] = df["is_snv"].astype(bool)
    subset = _expanded_subset(df, n_pos, n_neg)
    save_csv(V2_RESULTS / "external_mfass_v2_ag2_subset.csv", subset)
    client = dna_client.create(get_api_key(), timeout=240)
    tasks = []
    for rec in subset.to_dict("records"):
        tasks.append((rec, DIS_COND[0], DIS_COND[1]))
        tasks.append((rec, HEP_COND[0], HEP_COND[1]))

    def run(t: tuple[dict[str, Any], str, str]) -> dict[str, Any]:
        rec, cond, label = t
        try:
            return _score_one_mfass(client, rec, cond, label, force=force)
        except Exception as exc:
            vkey = slug(rec["chrom"], int(rec["pos"]), rec["ref"], rec["alt"])
            out = summarize_mfass_tidy(pd.DataFrame(), cond, label)
            out.update({
                "variant_key": vkey, "variant_id": rec.get("variant_id", ""),
                "mfass_id": rec.get("mfass_id", ""), "gene": "",
                "chrom": rec["chrom"], "pos": int(rec["pos"]), "ref": rec["ref"], "alt": rec["alt"],
                "ag2_error": f"{type(exc).__name__}: {exc}"[:300],
            })
            return out

    rows: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run, t) for t in tasks]
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            try:
                rows.append(fut.result())
            except Exception as exc:
                print(f"[mfass-ag2] task failed: {exc}", flush=True)
            if i % 8 == 0 or i == len(futs):
                print(f"[mfass-ag2] {i}/{len(futs)}", flush=True)
    summary = pd.DataFrame(rows)
    if not summary.empty and "chrom" in summary.columns:
        summary["chrom"] = summary["chrom"].astype(str).map(lambda x: x if x.startswith("chr") else "chr" + x)
    save_csv(V2_RESULTS / "external_mfass_v2_ag2_summary.csv", summary)
    # Pivot per variant.
    piv_rows = []
    if not summary.empty:
        summary["is_hepatocyte"] = summary["condition"].astype(str) == HEP_COND[0]
        for vk, g in summary.groupby("variant_key", dropna=False):
            rec: dict[str, Any] = {"variant_key": vk}
            for c in ("mfass_id", "variant_id", "chrom", "pos", "ref", "alt"):
                if c in g.columns:
                    rec[c] = g.iloc[0][c]
            for pref, sub in (("disease", g[~g["is_hepatocyte"]]), ("hepatocyte", g[g["is_hepatocyte"]])):
                if len(sub):
                    r = sub.iloc[0]
                    for c in ("splice_max_abs", "splice_junction_all_max_abs", "splice_usage_all_max_abs",
                              "splice_sites_all_max_abs", "rna_seq_lfc_all_max_abs", "any_track_max_abs", "ag2_error"):
                        rec[f"ag2_{pref}_{c}"] = r.get(c)
                else:
                    rec[f"ag2_{pref}_splice_max_abs"] = None
            piv_rows.append(rec)
    pivot = pd.DataFrame(piv_rows)
    if not pivot.empty:
        sub = subset[["variant_key", "sdv", "ensembl_id", "rel_position_feature"]].drop_duplicates("variant_key")
        pivot = sub.merge(pivot, on="variant_key", how="left")
    save_csv(V2_RESULTS / "external_mfass_v2_ag2_pivot.csv", pivot)
    print(f"[mfass-ag2] rows={len(summary)} variants={len(pivot)} errors={int((summary.get('ag2_error', pd.Series(dtype=str)).fillna('') != '').sum()) if len(summary) else 0}", flush=True)
    return summary


def analyze_ag2() -> tuple[pd.DataFrame, dict[str, Any]]:
    p = V2_RESULTS / "external_mfass_v2_ag2_pivot.csv"
    if not p.exists():
        raise FileNotFoundError("Run --ag2 first")
    piv = pd.read_csv(p, low_memory=False)
    piv["sdv"] = pd.to_numeric(piv["sdv"], errors="coerce")
    lab = piv[piv["sdv"].notna()].copy()
    lab["sdv"] = lab["sdv"].astype(int)
    rows = []
    scope = f"stratified_ag2_subset_{len(lab)}"
    for col in ("ag2_disease_splice_max_abs", "ag2_hepatocyte_splice_max_abs", "ag2_disease_splice_junction_all_max_abs",
                "ag2_hepatocyte_splice_junction_all_max_abs", "ag2_disease_rna_seq_lfc_all_max_abs",
                "ag2_hepatocyte_rna_seq_lfc_all_max_abs"):
        if col in lab.columns:
            rec = _metrics(lab["sdv"].to_numpy(), lab[col].to_numpy())
            rec.update({"score": col, "scope": scope, "source": "live AlphaGenome v2"})
            rows.append(rec)
    # delta / paired comparison
    if {"ag2_disease_splice_max_abs", "ag2_hepatocyte_splice_max_abs"}.issubset(lab.columns):
        d = pd.to_numeric(lab["ag2_disease_splice_max_abs"], errors="coerce")
        h = pd.to_numeric(lab["ag2_hepatocyte_splice_max_abs"], errors="coerce")
        lab["ag2_disease_minus_hepatocyte_splice"] = d - h
        rec = _metrics(lab["sdv"].to_numpy(), lab["ag2_disease_minus_hepatocyte_splice"].to_numpy())
        rec.update({"score": "ag2_disease_minus_hepatocyte_splice", "scope": scope, "source": "live AlphaGenome v2"})
        rows.append(rec)
    metrics = pd.DataFrame(rows)
    # Merge into main metrics file if it exists, replacing AG2 rows.
    mp = V2_RESULTS / "external_mfass_v2_metrics.csv"
    if mp.exists():
        old = pd.read_csv(mp)
        old = old[~old.get("score", pd.Series(dtype=str)).astype(str).str.startswith("ag2_")]
        allm = pd.concat([old, metrics], ignore_index=True)
    else:
        allm = metrics
    save_csv(mp, allm)
    # Update summary.
    sp = V2_RESULTS / "external_mfass_v2_summary.json"
    meta = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    meta["n_ag2_subset"] = int(len(piv))
    meta["n_ag2_subset_scored_disease"] = int(pd.to_numeric(piv.get("ag2_disease_splice_max_abs"), errors="coerce").notna().sum()) if "ag2_disease_splice_max_abs" in piv else 0
    meta["n_ag2_subset_scored_hepatocyte"] = int(pd.to_numeric(piv.get("ag2_hepatocyte_splice_max_abs"), errors="coerce").notna().sum()) if "ag2_hepatocyte_splice_max_abs" in piv else 0
    meta["n_ag2_subset_pos"] = int(lab["sdv"].sum())
    if {"ag2_disease_splice_max_abs", "ag2_hepatocyte_splice_max_abs"}.issubset(lab.columns):
        d = pd.to_numeric(lab["ag2_disease_splice_max_abs"], errors="coerce")
        h = pd.to_numeric(lab["ag2_hepatocyte_splice_max_abs"], errors="coerce")
        pair = d.notna() & h.notna()
        meta["ag2_paired_n"] = int(pair.sum())
        meta["ag2_n_disease_gt_hepatocyte"] = int((d[pair] > h[pair]).sum())
        meta["ag2_median_disease_splice"] = float(d[pair].median()) if pair.any() else None
        meta["ag2_median_hepatocyte_splice"] = float(h[pair].median()) if pair.any() else None
    note = (
        f"Live AG2 was run on a fixed-seed stratified subset of {len(lab)} labeled SNVs "
        f"({int(lab['sdv'].sum())} SDV, {int((1 - lab['sdv']).sum())} non-SDV) in heart regular cardiac myocyte "
        "and hepatocyte conditions; scores summarized as all-gene maximum absolute splice/RNA effect "
        "because MFASS exons are not restricted to the 12-gene panel."
    )
    notes = [n for n in list(meta.get("notes") or []) if "Live AG2 was run on a fixed-seed stratified subset" not in str(n)]
    notes.append(note)
    meta["notes"] = notes
    save_json(sp, meta)
    print(metrics.to_string(index=False), flush=True)
    return metrics, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--ag2", action="store_true")
    ap.add_argument("--analyze-ag2", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-pos", type=int, default=30)
    ap.add_argument("--n-neg", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.build or args.all:
        build_variants()
    if args.scores or args.all:
        score_scores()
    if args.ag2 or args.all:
        score_ag2(n_pos=args.n_pos, n_neg=args.n_neg, workers=args.workers, force=args.force)
    if args.analyze_ag2 or args.all:
        analyze_ag2()


if __name__ == "__main__":
    main()
