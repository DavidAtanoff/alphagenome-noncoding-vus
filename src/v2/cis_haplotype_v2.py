"""Cis-haplotype analysis using phased 1000 Genomes genotypes from Ensembl REST.

For calibration SNVs and prioritized VUS candidates we:
1. choose a dbSNP rsID from the cohort tables,
2. fetch phased individual genotypes from Ensembl Variation
   (/variation/human/:rsid?genotypes=1, 1000 Genomes phase 3; GRCh38),
3. for same-gene variant pairs within a window (default 10 kb) count samples
   heterozygous for both variants where the two alternate alleles are phased
   on the same (cis) or opposite (trans) haplotype.

Limitations:
- 1000 Genomes phase 3 contains common variants mostly; rare ClinVar variants are
  often absent and are explicitly labelled not evaluable.
- Population phase is not patient phasing and does not establish a clinical
  haplotype or phase with an untyped causal variant.
- gnomAD v4 does not support variant co-occurrence; gnomAD v2.1 co-occurrence is
  restricted to coding/UTR variants, so it was not used for these non-coding SNVs.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .common_v2 import V1_DATA, V2_CACHE, V2_RESULTS, load_json, save_csv, save_json

HAP_DIR = V2_CACHE / "haplotype"
HAP_DIR.mkdir(parents=True, exist_ok=True)
LOCK = threading.Lock()
LAST = {"t": 0.0}


def _throttle(min_interval: float = 0.12) -> None:
    with LOCK:
        wait = min_interval - (time.time() - LAST["t"])
        if wait > 0:
            time.sleep(wait)
        LAST["t"] = time.time()


def _norm(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.copy()
    if "pos" not in out.columns:
        out["pos"] = pd.to_numeric(out.get("vcf_pos"), errors="coerce")
        if "affected_start" in out.columns:
            out["pos"] = out["pos"].fillna(pd.to_numeric(out["affected_start"], errors="coerce"))
    out["pos"] = pd.to_numeric(out["pos"], errors="coerce").astype("Int64")
    out["chrom"] = out["chrom"].astype(str).map(lambda x: x if x.startswith("chr") else "chr" + x)
    out["variant_key"] = (
        out["chrom"].astype(str) + ":" + out["pos"].astype(str) + ":"
        + out["ref"].astype(str) + ">" + out["alt"].astype(str)
    )
    if "variant_id" not in out.columns:
        out["variant_id"] = out["variant_key"]
    rsid_candidates = []
    for c in ["gnomad_rsids", "rsid", "rsid_clinvar"]:
        if c in out.columns:
            rsid_candidates.append(out[c].astype(str).where(out[c].notna(), ""))
    if rsid_candidates:
        comb = rsid_candidates[0]
        for s in rsid_candidates[1:]:
            comb = comb.str.cat(s, sep=";")
        out["rsid_raw"] = comb
        out["rsid"] = out["rsid_raw"].map(lambda s: (re.findall(r"rs\d+", str(s)) or [""])[0])
    else:
        out["rsid_raw"] = ""
        out["rsid"] = ""
    keep = [c for c in ["variant_key", "variant_id", "gene", "domain_id", "chrom", "pos", "ref", "alt",
                        "clinvar_class", "cohort_role", "mechanistic_class", "title", "rsid", "rsid_raw"]
            if c in out.columns]
    out = out[keep].copy()
    out["source"] = source
    return out


def build_variants() -> pd.DataFrame:
    frames = []
    frames.append(_norm(pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv"), "calibration"))
    for folder in ["domain1_cardiomyopathy", "domain2_retinal_dystrophy"]:
        frames.append(_norm(pd.read_csv(V1_DATA / folder / "vus_shortlist.csv"), "v1_shortlist"))
    frames.append(_norm(pd.read_csv(V2_RESULTS / "vus_v2_shortlist.csv"), "v2_vus_shortlist"))
    allv = pd.concat(frames, ignore_index=True)
    grouped = allv.groupby("variant_key", as_index=False).agg({
        "variant_id": "first", "gene": "first", "domain_id": "first", "chrom": "first",
        "pos": "first", "ref": "first", "alt": "first", "title": "first",
        "clinvar_class": lambda s: ";".join(sorted({str(x) for x in s.dropna()})),
        "cohort_role": lambda s: ";".join(sorted({str(x) for x in s.dropna()})),
        "mechanistic_class": lambda s: ";".join(sorted({str(x) for x in s.dropna()})),
        "rsid": lambda s: next((str(x) for x in s if str(x)), ""),
        "rsid_raw": lambda s: ";".join(sorted({str(x) for x in s if str(x)})),
        "source": lambda s: ";".join(sorted(set(s))),
    })
    for src in ["calibration", "v1_shortlist", "v2_vus_shortlist"]:
        grouped[f"is_{src}"] = grouped["source"].str.contains(src, regex=False)
    return grouped


def _fetch_one(row: dict[str, Any]) -> dict[str, Any]:
    rsid = str(row.get("rsid") or "")
    rec: dict[str, Any] = {
        "variant_key": row["variant_key"], "rsid": rsid, "chrom": row["chrom"], "pos": int(row["pos"]),
        "ref": str(row["ref"]).upper(), "alt": str(row["alt"]).upper(),
        "status": "no_rsid", "error": "", "n_genotypes": 0, "n_phased": 0,
    }
    if not rsid:
        return rec
    path = HAP_DIR / f"ens_genotypes_{rsid}.json"
    d = load_json(path)
    if d is None:
        _throttle()
        last = ""
        for attempt in range(2):
            try:
                r = requests.get(
                    f"https://rest.ensembl.org/variation/human/{rsid}",
                    params={"genotypes": 1, "content-type": "application/json"},
                    timeout=120, headers={"User-Agent": "Freebuff-Research-v2/1.0"},
                )
                if r.status_code == 200:
                    d = r.json()
                    save_json(path, d)
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}"
                    if attempt == 0:
                        time.sleep(2.0)
                        continue
                    break
                if r.status_code in (400, 404):
                    rec.update({"status": f"ensembl_http_{r.status_code}", "error": r.text[:120]})
                    return rec
                last = f"HTTP {r.status_code}: {r.text[:120]}"
                break
            except Exception as exc:
                last = f"{type(exc).__name__}: {exc}"
                if attempt == 0:
                    time.sleep(2.0)
                    continue
        if d is None:
            rec.update({"status": "fetch_error", "error": last[:200]})
            return rec
    if isinstance(d, dict) and d.get("_error"):
        rec.update({"status": "fetch_error", "error": str(d["_error"])[:200]})
        return rec
    mappings = d.get("mappings") or []
    chrom_num = str(row["chrom"]).replace("chr", "")
    pos = int(row["pos"])
    chosen = None
    for m in mappings:
        if str(m.get("seq_region_name")) == chrom_num and int(m.get("start", -1)) == pos:
            chosen = m
            break
    if chosen is None:
        rec.update({"status": "mapping_not_at_grch38_position",
                    "error": ";".join(str(m.get("location")) for m in mappings[:3])[:160]})
        return rec
    alleles = str(chosen.get("allele_string", "")).upper().split("/")
    rec["ensembl_alleles"] = "/".join(alleles)
    if rec["ref"] not in alleles or rec["alt"] not in alleles:
        rec.update({"status": "allele_mismatch", "error": f"variant {rec['ref']}>{rec['alt']} not in {alleles}"})
        return rec
    gts = d.get("genotypes") or []
    rec["n_genotypes"] = len(gts)
    rec["n_phased"] = 0
    rec["n_het_ref_alt"] = 0
    rec["n_hom_alt"] = 0
    rec["n_other_allele"] = 0
    phased: dict[str, int] = {}
    for g in gts:
        gt = str(g.get("genotype", "")).upper()
        sample = str(g.get("sample", "")).split(":")[-1]
        if "|" in gt:
            h = gt.split("|")
        elif "/" in gt:
            h = gt.split("/")
        else:
            continue
        if len(h) != 2:
            continue
        rec["n_phased"] += int("|" in gt)
        if h[0] == rec["alt"] and h[1] == rec["alt"]:
            rec["n_hom_alt"] += 1
        if {h[0], h[1]} == {rec["ref"], rec["alt"]}:
            rec["n_het_ref_alt"] += 1
            if "|" in gt and sample:
                phased[sample] = 0 if h[0] == rec["alt"] else 1
        elif any(x not in {rec["ref"], rec["alt"]} for x in h):
            rec["n_other_allele"] += 1
    rec["status"] = "ok" if phased else ("no_phased_ref_alt_heterozygotes" if rec["n_genotypes"] else "no_genotypes")
    rec["_phase_map"] = phased
    return rec


def fetch_all(variants: pd.DataFrame, workers: int = 3) -> list[dict[str, Any]]:
    recs = variants.to_dict("records")
    out: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, r): r for r in recs}
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            try:
                out.append(fut.result())
            except Exception as exc:
                r = futs[fut]
                out.append({"variant_key": r["variant_key"], "rsid": r.get("rsid", ""),
                            "status": "fetch_exception", "error": f"{type(exc).__name__}: {exc}"[:200]})
            if i % 10 == 0 or i == len(futs):
                print(f"[haplotype] fetched {i}/{len(futs)}", flush=True)
    return out


def analyze(variants: pd.DataFrame, fetched: list[dict[str, Any]], max_distance: int = 10000) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_key = {r["variant_key"]: dict(r) for r in fetched}
    phase_maps = {r["variant_key"]: r.get("_phase_map", {}) for r in fetched}
    coverage_rows = []
    for _, v in variants.iterrows():
        r = by_key.get(v["variant_key"], {})
        cov = {**v.to_dict(), **{k: val for k, val in r.items() if k != "_phase_map"}}
        cov["in_1000g_phased_with_alt_het"] = bool(r.get("status") == "ok")
        coverage_rows.append(cov)
    coverage = pd.DataFrame(coverage_rows)

    pair_rows = []
    for gene, sub in variants.groupby("gene"):
        sub = sub.sort_values("pos")
        recs = sub.to_dict("records")
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                a, b = recs[i], recs[j]
                dist = int(b["pos"]) - int(a["pos"])
                if dist > max_distance:
                    break
                pa = phase_maps.get(a["variant_key"], {})
                pb = phase_maps.get(b["variant_key"], {})
                common = sorted(set(pa) & set(pb))
                cis = sum(1 for s in common if pa[s] == pb[s])
                trans = len(common) - cis
                informative = cis + trans
                if informative == 0:
                    pattern = "not_evaluable_no_double_het"
                elif cis > 0 and trans == 0:
                    pattern = "cis_only"
                elif trans > 0 and cis == 0:
                    pattern = "trans_only"
                else:
                    pattern = "both_cis_and_trans"
                ra = by_key.get(a["variant_key"], {})
                rb = by_key.get(b["variant_key"], {})
                pair_rows.append({
                    "gene": gene, "variant_a": a["variant_key"], "variant_b": b["variant_key"],
                    "rsid_a": a.get("rsid", ""), "rsid_b": b.get("rsid", ""),
                    "pos_a": int(a["pos"]), "pos_b": int(b["pos"]), "distance_bp": dist,
                    "source_a": a.get("source", ""), "source_b": b.get("source", ""),
                    "clinvar_class_a": a.get("clinvar_class", ""), "clinvar_class_b": b.get("clinvar_class", ""),
                    "cohort_role_a": a.get("cohort_role", ""), "cohort_role_b": b.get("cohort_role", ""),
                    "a_in_1000g": ra.get("status") == "ok", "b_in_1000g": rb.get("status") == "ok",
                    "n_double_het": informative, "cis_n": cis, "trans_n": trans,
                    "cis_fraction": (cis / informative) if informative else None,
                    "phase_pattern": pattern,
                })
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pair_cols = ["gene", "variant_a", "variant_b", "rsid_a", "rsid_b", "pos_a", "pos_b", "distance_bp",
                     "source_a", "source_b", "clinvar_class_a", "clinvar_class_b", "cohort_role_a", "cohort_role_b",
                     "a_in_1000g", "b_in_1000g", "n_double_het", "cis_n", "trans_n", "cis_fraction", "phase_pattern"]
        pairs = pairs[pair_cols]
    cand_rows = []
    cand = coverage[coverage.get("source", "").str.contains("v1_shortlist|v2_vus_shortlist", regex=True)]
    for _, c in cand.iterrows():
        key = c["variant_key"]
        rel = pairs[(pairs["variant_a"] == key) | (pairs["variant_b"] == key)] if not pairs.empty else pd.DataFrame()
        informative = rel[rel["n_double_het"] > 0] if not rel.empty else rel
        cis_only = rel[rel["phase_pattern"] == "cis_only"] if not rel.empty else rel
        trans_only = rel[rel["phase_pattern"] == "trans_only"] if not rel.empty else rel
        both = rel[rel["phase_pattern"] == "both_cis_and_trans"] if not rel.empty else rel
        not_eval = rel[rel["phase_pattern"] == "not_evaluable_no_double_het"] if not rel.empty else rel

        def partner(row):
            if row["variant_a"] == key:
                return row["variant_b"], row["clinvar_class_b"], row["cohort_role_b"], row["distance_bp"], row["cis_n"], row["trans_n"], row["n_double_het"], row["cis_fraction"]
            return row["variant_a"], row["clinvar_class_a"], row["cohort_role_a"], row["distance_bp"], row["cis_n"], row["trans_n"], row["n_double_het"], row["cis_fraction"]

        best = None
        if not informative.empty:
            # Prefer largest cis+trans evidence, then cis sharing.
            rr = informative.sort_values(["n_double_het", "cis_n"], ascending=False).iloc[0]
            best = partner(rr)
        cand_rows.append({
            "variant_key": key, "variant_id": c.get("variant_id", ""), "gene": c["gene"], "source": c["source"],
            "title": c.get("title", ""), "rsid": c.get("rsid", ""), "status": c.get("status", ""),
            "in_1000g_phased_with_alt_het": bool(c.get("in_1000g_phased_with_alt_het", False)),
            "n_het_samples": int(c.get("n_het_ref_alt") or 0) if pd.notna(c.get("n_het_ref_alt", np.nan)) else 0,
            "n_same_gene_pairs": int(len(rel)),
            "n_pairs_informative": int(len(informative)),
            "n_cis_only_pairs": int(len(cis_only)),
            "n_trans_only_pairs": int(len(trans_only)),
            "n_both_cis_and_trans_pairs": int(len(both)),
            "n_not_evaluable_pairs": int(len(not_eval)),
            "best_pair_partner": best[0] if best else None,
            "best_pair_partner_class": best[1] if best else None,
            "best_pair_distance_bp": best[3] if best else None,
            "best_pair_cis_n": best[4] if best else None,
            "best_pair_trans_n": best[5] if best else None,
            "best_pair_n_double_het": best[6] if best else None,
            "best_pair_cis_fraction": best[7] if best else None,
        })
    cand_df = pd.DataFrame(cand_rows)
    return coverage, pairs, cand_df


def run(workers: int = 3, max_distance: int = 10000, max_variants: int | None = None) -> None:
    variants = build_variants()
    if max_variants is not None:
        variants = variants.head(int(max_variants))
    with_rsid = variants[variants["rsid"].astype(str) != ""].copy()
    print(f"[haplotype] variants={len(variants)} with_rsid={len(with_rsid)}", flush=True)
    fetched = fetch_all(with_rsid, workers=workers)
    # Keep rows for variants without rsID as well.
    fetched_keys = {r["variant_key"] for r in fetched}
    for _, v in variants.iterrows():
        if v["variant_key"] not in fetched_keys:
            fetched.append({"variant_key": v["variant_key"], "rsid": "", "status": "no_rsid", "error": "",
                            "n_genotypes": 0, "n_phased": 0, "n_het_ref_alt": 0, "n_hom_alt": 0, "_phase_map": {}})
    coverage, pairs, cand = analyze(variants, fetched, max_distance=max_distance)
    save_csv(V2_RESULTS / "cis_haplotype_variants.csv", coverage.drop(columns=["rsid_raw"], errors="ignore"))
    save_csv(V2_RESULTS / "cis_haplotype_pairs.csv", pairs)
    save_csv(V2_RESULTS / "cis_haplotype_candidate_summary.csv", cand)
    status_counts = coverage.get("status", pd.Series(dtype=str)).astype(str).value_counts().to_dict()
    pattern_counts = pairs.get("phase_pattern", pd.Series(dtype=str)).astype(str).value_counts().to_dict() if not pairs.empty else {}
    summary = {
        "n_variants": int(len(coverage)),
        "n_with_rsid": int(len(with_rsid)),
        "n_in_1000g_phased_with_alt_het": int(coverage.get("in_1000g_phased_with_alt_het", pd.Series(dtype=bool)).sum()),
        "status_counts": status_counts,
        "max_pair_distance_bp": int(max_distance),
        "n_same_gene_pairs": int(len(pairs)),
        "phase_pattern_counts": pattern_counts,
        "n_phase_informative_pairs": int((pairs["n_double_het"] > 0).sum()) if not pairs.empty else 0,
        "n_cis_only_pairs": int((pairs["phase_pattern"] == "cis_only").sum()) if not pairs.empty else 0,
        "n_trans_only_pairs": int((pairs["phase_pattern"] == "trans_only").sum()) if not pairs.empty else 0,
        "n_both_phase_pairs": int((pairs["phase_pattern"] == "both_cis_and_trans").sum()) if not pairs.empty else 0,
        "n_candidates": int(len(cand)),
        "n_candidates_in_1000g": int(cand["in_1000g_phased_with_alt_het"].sum()) if not cand.empty else 0,
        "n_candidates_with_informative_pair": int((cand["n_pairs_informative"] > 0).sum()) if not cand.empty else 0,
        "reference": "Ensembl Variation REST individual genotypes; 1000 Genomes phase 3 (GRCh38 mappings)",
        "notes": [
            "1000 Genomes phase 3 is a common-variant reference panel; many rare ClinVar variants are absent and labelled not evaluable.",
            "Population-level phased genotypes are not patient phasing and do not prove a clinical cis haplotype.",
            "gnomAD v4 does not support variant_cooccurrence; gnomAD v2.1 co-occurrence is restricted to coding/UTR variants and was not used.",
            "Pairs are restricted to the same gene and within the specified distance window; cis/trans counts use samples heterozygous for both variants.",
        ],
    }
    save_json(V2_RESULTS / "cis_haplotype_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-distance", type=int, default=10000)
    ap.add_argument("--max-variants", type=int, default=None)
    args = ap.parse_args()
    run(workers=args.workers, max_distance=args.max_distance, max_variants=args.max_variants)
