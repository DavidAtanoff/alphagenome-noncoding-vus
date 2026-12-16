"""Systematic GTEx v10 eQTL and sQTL lookup for v2 variants.

Queries the public GTEx Portal API (dataset gtex_v10):
- /dataset/variant: map GRCh38 chr/pos/ref/alt to GTEx variant IDs.
- /association/singleTissueEqtl: significant eQTL associations across all tissues.
- /association/singleTissueSqtl: significant sQTL associations across all tissues.

The API returns precomputed *significant* associations only. Absence of a hit is
therefore not evidence that a variant has no effect. GTEx v10 has no retina tissue;
retinal genes can only be checked in non-retinal tissues. All responses are cached
under cache/v2/gtex/ and writes go only to results/v2/.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .common_v2 import V1_DATA, V2_CACHE, V2_RESULTS, load_json, save_csv, save_json, sha1_short

GTEX_DIR = V2_CACHE / "gtex"
GTEX_DIR.mkdir(parents=True, exist_ok=True)
BASE = "https://gtexportal.org/api/v2"
DATASET = "gtex_v10"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Freebuff-Research-v2/1.0", "Accept": "application/json"})


def _get_json(cache_path: Path, url: str, params: list[tuple[str, str]], timeout: int = 90, retries: int = 4) -> Any:
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    last = ""
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(min(3.0 * (attempt + 1), 30.0))
                continue
            if r.status_code != 200:
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                break
            data = r.json()
            if isinstance(data, dict) and "data" in data:
                save_json(cache_path, data)
                return data
            last = f"invalid JSON payload: {str(data)[:150]}"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2.0 * (attempt + 1), 20.0))
    return {"_error": last, "data": []}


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
    keep = [c for c in ["variant_key", "variant_id", "gene", "domain_id", "chrom", "pos", "ref", "alt",
                         "clinvar_class", "cohort_role", "mechanistic_class", "title"] if c in out.columns]
    out = out[keep].copy()
    out["source"] = source
    return out


def build_input_table() -> pd.DataFrame:
    frames = []
    cal = pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv")
    frames.append(_norm(cal, "calibration"))
    vus = pd.read_csv(V2_RESULTS / "cohort_v2_vus_snvs.csv")
    frames.append(_norm(vus, "vus_cohort"))
    for folder in ["domain1_cardiomyopathy", "domain2_retinal_dystrophy"]:
        v1 = pd.read_csv(V1_DATA / folder / "vus_shortlist.csv")
        frames.append(_norm(v1, "v1_shortlist"))
    vs = pd.read_csv(V2_RESULTS / "vus_v2_shortlist.csv")
    frames.append(_norm(vs, "v2_vus_shortlist"))
    allv = pd.concat(frames, ignore_index=True)
    # Collapse duplicate variant rows while keeping source membership.
    grouped = allv.groupby("variant_key", as_index=False).agg({
        "variant_id": "first", "gene": "first", "domain_id": "first", "chrom": "first",
        "pos": "first", "ref": "first", "alt": "first", "title": "first",
        "clinvar_class": lambda s: ";".join(sorted({str(x) for x in s.dropna()})),
        "cohort_role": lambda s: ";".join(sorted({str(x) for x in s.dropna()})),
        "mechanistic_class": lambda s: ";".join(sorted({str(x) for x in s.dropna()})),
        "source": lambda s: ";".join(sorted(set(s))),
    })
    for src in ["calibration", "vus_cohort", "v1_shortlist", "v2_vus_shortlist"]:
        grouped[f"is_{src}"] = grouped["source"].str.contains(src, regex=False)
    return grouped


def map_gtex_variants(variants: pd.DataFrame) -> pd.DataFrame:
    out = variants.copy()
    out["gtex_in_variant_table"] = False
    out["gtex_variant_id"] = None
    out["gtex_snp_id"] = None
    out["gtex_maf01"] = None
    out["gtex_map_error"] = ""
    found: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for chrom, sub in out.groupby("chrom"):
        positions = sorted({int(x) for x in sub["pos"].dropna().tolist()})
        # GTEx accepts repeated pos query parameters.
        cache_path = GTEX_DIR / f"variant_map_{chrom.replace('chr', '')}_{sha1_short('_'.join(map(str, positions)), 16)}.json"
        params = [("datasetId", DATASET), ("chromosome", str(chrom)), ("itemsPerPage", "100000")]
        params += [("pos", str(p)) for p in positions]
        data = _get_json(cache_path, f"{BASE}/dataset/variant", params, timeout=90)
        if isinstance(data, dict) and data.get("_error"):
            out.loc[sub.index, "gtex_map_error"] = str(data["_error"])[:200]
            continue
        for rec in (data.get("data") or []) if isinstance(data, dict) else []:
            key = (str(rec.get("chromosome", "")), int(rec.get("pos", -1)), str(rec.get("ref", "")), str(rec.get("alt", "")))
            found[key] = rec
        print(f"[gtex] mapped positions for {chrom}: {len(positions)} queried, {len(data.get('data') or [])} table rows", flush=True)
    for idx, r in out.iterrows():
        key = (str(r["chrom"]), int(r["pos"]), str(r["ref"]), str(r["alt"]))
        rec = found.get(key)
        if rec is not None:
            out.at[idx, "gtex_in_variant_table"] = True
            out.at[idx, "gtex_variant_id"] = rec.get("variantId")
            out.at[idx, "gtex_snp_id"] = rec.get("snpId")
            out.at[idx, "gtex_maf01"] = rec.get("maf01")
        else:
            # Try rsID lookup fallback for rsIDs embedded in fields (rare but useful).
            pass
    return out


def query_associations(variant_ids: list[str], endpoint: str, batch_size: int = 20) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    ids = sorted(set(str(x) for x in variant_ids if isinstance(x, str) and x))
    for i in range(0, len(ids), batch_size):
        batch = ids[i:i + batch_size]
        cache_path = GTEX_DIR / f"{endpoint}_{sha1_short('|'.join(batch), 20)}.json"
        page = 0
        while True:
            params = [("datasetId", DATASET), ("itemsPerPage", "100000"), ("page", str(page))]
            params += [("variantId", v) for v in batch]
            data = _get_json(cache_path.with_name(cache_path.stem + f"_p{page}.json"), f"{BASE}/association/{endpoint}", params, timeout=120)
            if isinstance(data, dict) and data.get("_error"):
                errors.append({"endpoint": endpoint, "batch_start": i, "error": str(data["_error"])[:250]})
                break
            for rec in data.get("data") or []:
                rows.append({"association_type": endpoint, **rec})
            paging = data.get("paging_info") or {}
            pages = int(paging.get("numberOfPages") or 0)
            if page + 1 >= pages:
                break
            page += 1
            if page > 20:
                break
        print(f"[gtex] {endpoint} batch {min(i + batch_size, len(ids))}/{len(ids)} -> rows so far {len(rows)}", flush=True)
    return pd.DataFrame(rows), errors


def summarize(variants: pd.DataFrame, hits: pd.DataFrame) -> pd.DataFrame:
    out = variants.copy()
    hit_cols = [
        "eqtl_hits_total", "eqtl_tissues", "eqtl_any_gene_heart", "eqtl_any_gene_liver",
        "eqtl_target_hits", "eqtl_target_tissues", "eqtl_target_min_p", "eqtl_target_max_abs_nes",
        "eqtl_target_heart", "eqtl_target_liver", "sqtl_hits_total", "sqtl_tissues",
        "sqtl_any_gene_heart", "sqtl_any_gene_liver", "sqtl_target_hits", "sqtl_target_tissues",
        "sqtl_target_min_p", "sqtl_target_max_abs_nes", "sqtl_target_heart", "sqtl_target_liver",
    ]
    for c in hit_cols:
        if c.endswith("_hits_total") or c.endswith("_target_hits"):
            out[c] = 0
        elif c.endswith("_heart") or c.endswith("_liver"):
            out[c] = False
        else:
            out[c] = None
    if hits.empty:
        return out
    hits = hits.copy()
    hits["query_gtex_id"] = hits.get("variantId")
    # query_gtex_id maps through variant_id; map back via variants.
    vid_to_key = {str(r["gtex_variant_id"]): r["variant_key"] for _, r in out.iterrows() if pd.notna(r.get("gtex_variant_id"))}
    hits["variant_key"] = hits["variantId"].astype(str).map(vid_to_key)
    hits["query_variant_key"] = hits["variant_key"].fillna("")
    hits["geneSymbol"] = hits.get("geneSymbol", "").astype(str)
    hits["tissueSiteDetailId"] = hits.get("tissueSiteDetailId", "").astype(str)
    hits["pValue"] = pd.to_numeric(hits.get("pValue"), errors="coerce")
    hits["nes"] = pd.to_numeric(hits.get("nes"), errors="coerce")
    for _, r in out.iterrows():
        key = r["variant_key"]; gene = str(r.get("gene", "")).upper()
        idx = out.index[out["variant_key"] == key][0]
        for endpoint, prefix in [("singleTissueEqtl", "eqtl"), ("singleTissueSqtl", "sqtl")]:
            h = hits[(hits["association_type"] == endpoint) & (hits["query_variant_key"] == key)]
            out.at[idx, f"{prefix}_hits_total"] = int(len(h))
            if h.empty:
                continue
            tissues = sorted(set(h["tissueSiteDetailId"].dropna().astype(str)))
            out.at[idx, f"{prefix}_tissues"] = ";".join(tissues)
            out.at[idx, f"{prefix}_any_gene_heart"] = any("Heart" in t for t in tissues)
            out.at[idx, f"{prefix}_any_gene_liver"] = any("Liver" in t for t in tissues)
            th = h[h["geneSymbol"].str.upper() == gene]
            out.at[idx, f"{prefix}_target_hits"] = int(len(th))
            if not th.empty:
                tt = sorted(set(th["tissueSiteDetailId"].dropna().astype(str)))
                out.at[idx, f"{prefix}_target_tissues"] = ";".join(tt)
                out.at[idx, f"{prefix}_target_min_p"] = float(th["pValue"].min()) if th["pValue"].notna().any() else None
                out.at[idx, f"{prefix}_target_max_abs_nes"] = float(th["nes"].abs().max()) if th["nes"].notna().any() else None
                out.at[idx, f"{prefix}_target_heart"] = any("Heart" in t for t in tt)
                out.at[idx, f"{prefix}_target_liver"] = any("Liver" in t for t in tt)
    return out


def run() -> pd.DataFrame:
    variants = build_input_table()
    print(f"[gtex] input variants: {len(variants)}", flush=True)
    mapped = map_gtex_variants(variants)
    mapped_ids = mapped.loc[mapped["gtex_in_variant_table"], "gtex_variant_id"].dropna().astype(str).unique().tolist()
    print(f"[gtex] in GTEx v10 variant table: {len(mapped_ids)}/{len(mapped)}", flush=True)
    eqtl, e_err = query_associations(mapped_ids, "singleTissueEqtl", batch_size=20)
    sqtl, s_err = query_associations(mapped_ids, "singleTissueSqtl", batch_size=20)
    hits = pd.concat([eqtl, sqtl], ignore_index=True)
    if not hits.empty:
        # Map GTEx variant IDs back to input variant keys before saving and summarizing.
        vid_to_key = {str(r["gtex_variant_id"]): r["variant_key"] for _, r in mapped.iterrows() if pd.notna(r.get("gtex_variant_id"))}
        hits["query_variant_key"] = hits["variantId"].astype(str).map(vid_to_key)
        gene_map = {str(r["variant_key"]): str(r.get("gene", "")).upper() for _, r in mapped.iterrows()}
        hits["is_target_gene"] = [
            str(g).upper() == gene_map.get(str(k), "")
            for g, k in zip(hits.get("geneSymbol", ""), hits["query_variant_key"])
        ]
        # Normalize common columns for output.
        output_cols = ["association_type", "variantId", "query_variant_key", "snpId", "pos", "chromosome",
                       "geneSymbol", "gencodeId", "tissueSiteDetailId", "ontologyId", "pValue", "nes", "phenotypeId",
                       "is_target_gene"]
        for c in output_cols:
            if c not in hits.columns:
                hits[c] = None
        hits = hits[output_cols].copy()
        hits["abs_nes"] = pd.to_numeric(hits["nes"], errors="coerce").abs()
        hits = hits.sort_values(["query_variant_key", "association_type", "pValue"], na_position="last")
        save_csv(V2_RESULTS / "gtex_v2_hits.csv", hits)
    else:
        save_csv(V2_RESULTS / "gtex_v2_hits.csv", pd.DataFrame(columns=["association_type", "variantId", "query_variant_key"]))
    summary_df = summarize(mapped, hits)
    summary_df.to_csv(V2_RESULTS / "gtex_v2_variant_coverage.csv", index=False)
    summary = {
        "dataset": DATASET,
        "n_input_variants": int(len(summary_df)),
        "n_in_gtex_variant_table": int(summary_df["gtex_in_variant_table"].sum()),
        "n_with_any_eqtl": int((pd.to_numeric(summary_df["eqtl_hits_total"], errors="coerce").fillna(0) > 0).sum()),
        "n_with_any_sqtl": int((pd.to_numeric(summary_df["sqtl_hits_total"], errors="coerce").fillna(0) > 0).sum()),
        "n_with_target_gene_eqtl": int((pd.to_numeric(summary_df["eqtl_target_hits"], errors="coerce").fillna(0) > 0).sum()),
        "n_with_target_gene_sqtl": int((pd.to_numeric(summary_df["sqtl_target_hits"], errors="coerce").fillna(0) > 0).sum()),
        "n_target_gene_eqtl_in_heart": int(summary_df["eqtl_target_heart"].fillna(False).astype(bool).sum()),
        "n_target_gene_sqtl_in_heart": int(summary_df["sqtl_target_heart"].fillna(False).astype(bool).sum()),
        "n_target_gene_eqtl_in_liver": int(summary_df["eqtl_target_liver"].fillna(False).astype(bool).sum()),
        "n_target_gene_sqtl_in_liver": int(summary_df["sqtl_target_liver"].fillna(False).astype(bool).sum()),
        "target_gene_eqtl_by_cohort_role": {
            str(k): int((pd.to_numeric(v, errors="coerce").fillna(0) > 0).sum())
            for k, v in summary_df.groupby("cohort_role")["eqtl_target_hits"]
        },
        "target_gene_sqtl_by_cohort_role": {
            str(k): int((pd.to_numeric(v, errors="coerce").fillna(0) > 0).sum())
            for k, v in summary_df.groupby("cohort_role")["sqtl_target_hits"]
        },
        "n_total_hit_rows": int(len(hits)),
        "n_eqtl_hit_rows": int((hits["association_type"] == "singleTissueEqtl").sum()) if not hits.empty else 0,
        "n_sqtl_hit_rows": int((hits["association_type"] == "singleTissueSqtl").sum()) if not hits.empty else 0,
        "errors": e_err + s_err,
        "retina_in_gtex_v10": False,
        "notes": [
            "GTEx v10 precomputed significant single-tissue eQTL/sQTL associations only; null means not significant or not tested, not evidence of no effect.",
            "GTEx v10 has no retina tissue; retinal dystrophy genes were checked in non-retinal tissues only.",
            "sQTL associations are intron-cluster splicing QTLs; phenotypeId identifies the sQTL phenotype.",
        ],
    }
    save_json(V2_RESULTS / "gtex_v2_summary.json", summary)
    print(summary, flush=True)
    return summary_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.parse_args()
    run()
