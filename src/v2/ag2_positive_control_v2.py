"""Positive-control tissue-specificity benchmark for AlphaGenome v2.

Selects real GTEx v10 tissue-specific eQTL SNVs (heart vs liver) and scores
them with live AG2 (heart condition vs hepatocyte control), plus optional
SC_GENE_EXPRESSION_DENOISED cell-conditioning in prepared heart/retina
references. Writes only new files under results/v2/ag2_positive_control_v2_*
and cache/v2/ag2_positive_control/.

Usage:
  python -m src.v2.ag2_positive_control_v2 --select
  python -m src.v2.ag2_positive_control_v2 --standard
  python -m src.v2.ag2_positive_control_v2 --cell
  python -m src.v2.ag2_positive_control_v2 --analyze
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import V2_CACHE, V2_RESULTS, api_key_present, get_api_key, load_json, save_csv, save_json

CACHE = V2_CACHE / "ag2_positive_control"
CACHE.mkdir(parents=True, exist_ok=True)
GTEX_DIR = CACHE / "gtex"
GTEX_DIR.mkdir(parents=True, exist_ok=True)
CELL_DIR = CACHE / "cell_conditioning"
CELL_DIR.mkdir(parents=True, exist_ok=True)
BASE = "https://gtexportal.org/api/v2"
DATASET = "gtex_v10"
HEADERS = {"User-Agent": "Freebuff-Research-v2/1.0", "Accept": "application/json"}


def _get_json(cache_path: Path, url: str, params: list[tuple[str, str]], timeout: int = 60, retries: int = 3) -> Any:
    if cache_path.exists():
        c = load_json(cache_path)
        if c is not None:
            return c
    import requests
    last = ""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=HEADERS)
            if r.status_code == 200:
                d = r.json()
                if isinstance(d, dict) and "data" in d:
                    save_json(cache_path, d)
                    return d
                last = f"invalid payload {str(d)[:100]}"
            elif r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(3.0 * (attempt + 1))
            else:
                last = f"HTTP {r.status_code}: {r.text[:150]}"
                break
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0 * (attempt + 1))
    return {"_error": last, "data": []}


def _parse_variant_id(vid: str) -> dict[str, Any] | None:
    parts = str(vid).split("_")
    if len(parts) < 5 or not parts[-1].startswith("b"):
        return None
    chrom, pos, ref, alt = parts[0], parts[1], parts[2], parts[3]
    if not str(pos).isdigit():
        return None
    if len(ref) != 1 or len(alt) != 1:
        return None
    if not chrom.startswith("chr"):
        chrom = "chr" + chrom
    return {"chrom": chrom, "pos": int(pos), "ref": ref.upper(), "alt": alt.upper()}


def _query_tissue_rows(genes: pd.DataFrame, tissues: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for sym, gid in genes.itertuples(index=False):
        for tissue, group in tissues:
            safe = str(sym).replace("/", "_")
            p = GTEX_DIR / f"{safe}__{gid}__{tissue}.json"
            data = _get_json(p, f"{BASE}/association/singleTissueEqtl", [
                ("datasetId", DATASET), ("gencodeId", str(gid)),
                ("tissueSiteDetailId", tissue), ("itemsPerPage", "200"),
            ], timeout=45)
            for rec in (data.get("data") or []) if isinstance(data, dict) else []:
                if str(rec.get("geneSymbol", "")).upper() != str(sym).upper():
                    continue
                rec = dict(rec)
                rec["query_gene"] = sym
                rec["query_gencode"] = gid
                rec["target_tissue_group"] = group
                rows.append(rec)
            time.sleep(0.04)
    return pd.DataFrame(rows)


def _variant_cross_tissue(variant_ids: list[str]) -> pd.DataFrame:
    rows = []
    ids = sorted(set(variant_ids))
    for i in range(0, len(ids), 20):
        batch = ids[i:i + 20]
        key = "_".join(batch)
        # use hash for file name
        import hashlib
        h = hashlib.sha1(key.encode()).hexdigest()[:20]
        data = _get_json(GTEX_DIR / f"cross_{h}.json", f"{BASE}/association/singleTissueEqtl", [
            ("datasetId", DATASET), ("itemsPerPage", "100000"),
        ] + [("variantId", v) for v in batch], timeout=90)
        for rec in (data.get("data") or []) if isinstance(data, dict) else []:
            rows.append(rec)
        time.sleep(0.1)
    return pd.DataFrame(rows)


def select_variants(n_per_group: int = 8) -> pd.DataFrame:
    hits_path = V2_RESULTS / "gtex_v2_hits.csv"
    hits = pd.read_csv(hits_path, low_memory=False)
    genes = hits[["geneSymbol", "gencodeId"]].drop_duplicates().dropna()
    # Keep only plausible target genes from existing GTEx lookups.
    genes = genes[genes["geneSymbol"].astype(str).str.len() > 0]
    tissue_rows = _query_tissue_rows(genes, [
        ("Heart_Left_Ventricle", "heart"),
        ("Heart_Atrial_Appendage", "heart"),
        ("Liver", "liver"),
    ])
    if tissue_rows.empty:
        raise RuntimeError("No GTEx tissue-specific eQTL rows found from cached API.")
    tissue_rows["pValue"] = pd.to_numeric(tissue_rows["pValue"], errors="coerce")
    tissue_rows["nes"] = pd.to_numeric(tissue_rows["nes"], errors="coerce")
    tissue_rows["abs_nes"] = tissue_rows["nes"].abs()
    # Candidate pool: top rows per group (keep more for cross-tissue checking).
    cand = []
    for grp in ["heart", "liver"]:
        sub = tissue_rows[tissue_rows["target_tissue_group"] == grp].copy()
        sub = sub.sort_values(["pValue", "abs_nes"], ascending=[True, False])
        sub = sub.drop_duplicates(["variantId", "query_gene"])
        cand.append(sub.head(max(60, n_per_group * 6)))
    cand_df = pd.concat(cand, ignore_index=True)
    cand_df = cand_df.drop_duplicates(["variantId", "query_gene"])
    # Cross-tissue associations for candidate variants.
    cross = _variant_cross_tissue(cand_df["variantId"].astype(str).unique().tolist())
    if cross.empty:
        raise RuntimeError("GTEx cross-tissue query returned no rows.")
    cross["nes"] = pd.to_numeric(cross["nes"], errors="coerce")
    cross["abs_nes"] = cross["nes"].abs()
    cross["tissue_group"] = np.where(
        cross["tissueSiteDetailId"].astype(str).str.contains("Heart", case=False, na=False), "heart",
        np.where(cross["tissueSiteDetailId"].astype(str).str.contains("Liver", case=False, na=False), "liver", "other")
    )
    # Per variant/gene max abs NES in heart and liver across all returned genes.
    agg = cross.groupby(["variantId", "geneSymbol", "tissue_group"], as_index=False).agg(
        max_abs_nes=("abs_nes", "max"), min_p=("pValue", "min")
    )
    piv = agg.pivot_table(index=["variantId", "geneSymbol"], columns="tissue_group", values="max_abs_nes", aggfunc="max").reset_index()
    for col in ["heart", "liver", "other"]:
        if col not in piv.columns:
            piv[col] = 0.0
    piv = piv.fillna(0.0)
    selected = []
    for grp in ["heart", "liver"]:
        sub = cand_df[cand_df["target_tissue_group"] == grp].copy()
        sub = sub.merge(piv, left_on=["variantId", "geneSymbol"], right_on=["variantId", "geneSymbol"], how="left")
        sub[["heart", "liver", "other"]] = sub[["heart", "liver", "other"]].fillna(0.0)
        if grp == "heart":
            sub["target_max_abs_nes"] = sub["heart"]
            sub["other_max_abs_nes"] = sub["liver"]
            sub["specificity_margin"] = sub["heart"] - sub["liver"]
        else:
            sub["target_max_abs_nes"] = sub["liver"]
            sub["other_max_abs_nes"] = sub["heart"]
            sub["specificity_margin"] = sub["liver"] - sub["heart"]
        # Keep SNV and ensure positive specificity margin. Relax if not enough.
        parsed = sub["variantId"].map(_parse_variant_id)
        sub = sub[parsed.notna()].copy()
        sub["_parse"] = parsed[parsed.notna()]
        sub["chrom"] = sub["_parse"].map(lambda x: x["chrom"])
        sub["pos"] = sub["_parse"].map(lambda x: x["pos"])
        sub["ref"] = sub["_parse"].map(lambda x: x["ref"])
        sub["alt"] = sub["_parse"].map(lambda x: x["alt"])
        sub["positive_control_group"] = grp + "_specific"
        sub = sub.sort_values(["specificity_margin", "pValue", "target_max_abs_nes"], ascending=[False, True, False])
        # Prefer margin > 0.15 and target abs NES >= 0.25; if fewer than n, relax margin.
        strict = sub[(sub["specificity_margin"] > 0.15) & (sub["target_max_abs_nes"] >= 0.25)]
        pick = strict.drop_duplicates("variantId").head(n_per_group)
        if len(pick) < n_per_group:
            extra = sub.drop(pick.index).drop_duplicates("variantId").head(n_per_group - len(pick))
            pick = pd.concat([pick, extra], ignore_index=False)
        selected.append(pick)
    sel = pd.concat(selected, ignore_index=True)
    sel = sel.drop_duplicates(["variantId", "positive_control_group"])
    sel = sel.rename(columns={"variantId": "gtex_variant_id", "snpId": "gtex_snp_id", "geneSymbol": "target_gene"})
    sel["variant_id"] = sel["chrom"].astype(str) + ":" + sel["pos"].astype(int).astype(str) + ":" + sel["ref"].astype(str) + ">" + sel["alt"].astype(str)
    sel["gene"] = sel["target_gene"]
    sel["domain_id"] = "domain1"  # force standard heart condition for all positive controls
    sel["source"] = "GTEx_v10_singleTissueEqtl"
    sel["target_tissue_group"] = sel["positive_control_group"].str.replace("_specific", "", regex=False)
    cols = ["variant_id", "gene", "target_gene", "chrom", "pos", "ref", "alt", "domain_id",
            "positive_control_group", "target_tissue_group", "gtex_variant_id", "gtex_snp_id",
            "tissueSiteDetailId", "pValue", "nes", "target_max_abs_nes", "other_max_abs_nes",
            "specificity_margin", "heart", "liver", "other", "source"]
    cols = [c for c in cols if c in sel.columns]
    sel = sel[cols].copy()
    save_csv(V2_RESULTS / "ag2_positive_control_v2_variants.csv", sel)
    print("selected", len(sel), sel["positive_control_group"].value_counts().to_dict(), flush=True)
    return sel


def run_standard(workers: int = 4) -> pd.DataFrame:
    from .ag2_v2 import score_table

    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AG2 positive-control scoring.")
    variants = pd.read_csv(V2_RESULTS / "ag2_positive_control_v2_variants.csv")
    variants["pos"] = pd.to_numeric(variants["pos"], errors="coerce").astype(int)
    summary = score_table(variants, extra_conditions=True, workers=workers)
    save_csv(V2_RESULTS / "ag2_positive_control_v2_scores.csv", summary)
    print("standard score rows", len(summary), "errors", int((summary.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()), flush=True)
    return summary


def run_cell(workers: int = 1) -> pd.DataFrame:
    """Cell-conditioned SC_GENE_EXPRESSION_DENOISED for positive controls.

    Uses prepared heart/retina references from cell_conditioning_v2 and writes
    caches/outputs only under the positive-control namespace.
    """
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live cell-conditioning.")
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers
    from .cell_conditioning_v2 import _load_condition, _summarize_tidy

    variants = pd.read_csv(V2_RESULTS / "ag2_positive_control_v2_variants.csv")
    variants["pos"] = pd.to_numeric(variants["pos"], errors="coerce").astype(int)
    client = dna_client.create(get_api_key(), timeout=240)
    scorer = [variant_scorers.RECOMMENDED_VARIANT_SCORERS["SC_GENE_EXPRESSION_DENOISED"]]
    conds = ["heart_cardiomyocyte", "retina_photoreceptor"]
    rows = []
    for i, r in variants.reset_index(drop=True).iterrows():
        gene = str(r["gene"])
        vkey = f"{str(r['chrom']).replace('chr', '')}_{int(r['pos'])}_{r['ref']}_{r['alt']}"
        for cond in conds:
            spath = CELL_DIR / f"{vkey}__{cond}.summary.json"
            cached = load_json(spath)
            if cached is not None:
                rows.append(cached)
                continue
            adata = _load_condition(cond)
            v = genome.Variant(chromosome=r["chrom"], position=int(r["pos"]),
                               reference_bases=r["ref"], alternate_bases=r["alt"])
            interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
            rec: dict[str, Any] = {
                "variant_key": vkey, "variant_id": r["variant_id"], "gene": gene,
                "positive_control_group": r.get("positive_control_group", ""),
                "chrom": r["chrom"], "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"],
                "condition": cond, "error": "",
            }
            last_exc = None
            for attempt in range(3):
                try:
                    scores = client.score_variant(
                        interval=interval, variant=v, variant_scorers=scorer,
                        cell_conditioning=adata, cell_condition_name=cond,
                    )
                    tidy = variant_scorers.tidy_scores(scores)
                    tpath = CELL_DIR / f"{vkey}__{cond}.csv.gz"
                    tidy.to_csv(tpath, index=False, compression="gzip")
                    rec.update(_summarize_tidy(tidy, gene))
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    time.sleep(4.0 * (attempt + 1))
            if last_exc is not None:
                rec["error"] = f"{type(last_exc).__name__}: {last_exc}"[:300]
            save_json(spath, rec)
            rows.append(rec)
            print(f"[pc-cell] {i+1}/{len(variants)} {vkey} {gene} {cond} err={rec['error'][:60]} target_rows={rec.get('target_gene_rows')}", flush=True)
    out = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "ag2_positive_control_v2_cell_summary.csv", out)
    return out


def _paired_stat(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) == 0:
        return {"n": 0, "median_difference": None, "p_two_sided": None}
    d = a - b
    p = None
    try:
        from scipy.stats import wilcoxon
        if len(d) >= 1 and np.any(d != 0):
            p = float(wilcoxon(d, alternative="two-sided").pvalue)
    except Exception:
        p = None
    return {"n": int(len(d)), "median_difference": float(np.median(d)),
            "mean_difference": float(np.mean(d)), "n_gt_zero": int((d > 0).sum()),
            "n_lt_zero": int((d < 0).sum()), "p_two_sided": p}


def analyze() -> dict[str, Any]:
    variants = pd.read_csv(V2_RESULTS / "ag2_positive_control_v2_variants.csv")
    scores = pd.read_csv(V2_RESULTS / "ag2_positive_control_v2_scores.csv")
    scores["is_hepatocyte"] = scores["condition"].astype(str).str.contains("CL:0000182") | scores["condition_label"].astype(str).str.lower().eq("hepatocyte")
    # Pivot per variant using variant_id + target gene; scores has gene field.
    score_cols = [c for c in ["splice_junction_abs", "splice_usage_abs", "splice_site_abs", "splice_max_abs",
                               "rna_lfc_abs", "any_track_max_abs", "ag2_error"] if c in scores.columns]
    rows = []
    for (vid, gene), g in scores.groupby(["variant_id", "gene"], dropna=False):
        meta = variants[(variants["variant_id"] == vid) & (variants["gene"] == gene)].iloc[0].to_dict()
        rec = {k: meta.get(k) for k in ["variant_id", "gene", "target_gene", "chrom", "pos", "ref", "alt",
                                        "positive_control_group", "gtex_variant_id", "tissueSiteDetailId",
                                        "pValue", "nes", "target_max_abs_nes", "other_max_abs_nes", "specificity_margin"]}
        d = g[~g["is_hepatocyte"]]; h = g[g["is_hepatocyte"]]
        for prefix, sub in [("disease", d), ("hepatocyte", h)]:
            if len(sub):
                rr = sub.iloc[0]
                for c in score_cols:
                    rec[f"{prefix}_{c}"] = rr.get(c)
            else:
                for c in score_cols:
                    rec[f"{prefix}_{c}"] = None
        rows.append(rec)
    pivot = pd.DataFrame(rows)
    # Within-condition z and rank normalization across all positive-control variants.
    for feat in ["splice_max_abs", "any_track_max_abs", "splice_junction_abs", "rna_lfc_abs"]:
        for prefix in ["disease", "hepatocyte"]:
            col = f"{prefix}_{feat}"
            if col not in pivot.columns:
                continue
            v = pd.to_numeric(pivot[col], errors="coerce")
            sd = v.std(ddof=0)
            pivot[f"{prefix}_{feat}_z"] = (v - v.mean()) / sd if sd and np.isfinite(sd) else np.nan
            pivot[f"{prefix}_{feat}_rankpct"] = v.rank(method="average", pct=True)
    save_csv(V2_RESULTS / "ag2_positive_control_v2_pivot.csv", pivot)

    group_stats = {}
    for grp, sub in pivot.groupby("positive_control_group"):
        st = {"n": int(len(sub))}
        for feat in ["splice_max_abs", "any_track_max_abs", "splice_junction_abs", "rna_lfc_abs"]:
            if f"disease_{feat}" in sub.columns and f"hepatocyte_{feat}" in sub.columns:
                d = pd.to_numeric(sub[f"disease_{feat}"], errors="coerce").to_numpy()
                h = pd.to_numeric(sub[f"hepatocyte_{feat}"], errors="coerce").to_numpy()
                st[feat] = {
                    "disease_median": float(np.nanmedian(d)) if np.isfinite(d).any() else None,
                    "hepatocyte_median": float(np.nanmedian(h)) if np.isfinite(h).any() else None,
                    "paired_disease_minus_hepatocyte": _paired_stat(d, h),
                    "n_disease_gt_hepatocyte": int(np.nansum(d > h)),
                }
                if f"disease_{feat}_z" in sub.columns and f"hepatocyte_{feat}_z" in sub.columns:
                    dz = pd.to_numeric(sub[f"disease_{feat}_z"], errors="coerce").to_numpy()
                    hz = pd.to_numeric(sub[f"hepatocyte_{feat}_z"], errors="coerce").to_numpy()
                    st[feat]["paired_z_disease_minus_hepatocyte"] = _paired_stat(dz, hz)
        group_stats[str(grp)] = st

    # Directional accuracy: heart_specific should have disease > hepatocyte; liver_specific should have disease < hepatocyte.
    direction = {}
    for feat in ["splice_max_abs", "any_track_max_abs", "splice_junction_abs", "rna_lfc_abs"]:
        if f"disease_{feat}" not in pivot.columns:
            continue
        d = pd.to_numeric(pivot[f"disease_{feat}"], errors="coerce")
        h = pd.to_numeric(pivot[f"hepatocyte_{feat}"], errors="coerce")
        delta = d - h
        heart = pivot["positive_control_group"] == "heart_specific"
        liver = pivot["positive_control_group"] == "liver_specific"
        direction[feat] = {
            "n_heart": int(heart.sum()), "n_liver": int(liver.sum()),
            "heart_disease_gt_hepatocyte": int((delta[heart] > 0).sum()),
            "liver_disease_lt_hepatocyte": int((delta[liver] < 0).sum()),
            "directional_accuracy": float(((delta[heart] > 0).sum() + (delta[liver] < 0).sum()) / max(1, heart.sum() + liver.sum())),
            "median_delta_heart": float(np.nanmedian(delta[heart])) if heart.any() else None,
            "median_delta_liver": float(np.nanmedian(delta[liver])) if liver.any() else None,
        }
        if f"disease_{feat}_z" in pivot.columns:
            dz = pd.to_numeric(pivot[f"disease_{feat}_z"], errors="coerce") - pd.to_numeric(pivot[f"hepatocyte_{feat}_z"], errors="coerce")
            direction[feat]["z_directional_accuracy"] = float(((dz[heart] > 0).sum() + (dz[liver] < 0).sum()) / max(1, heart.sum() + liver.sum()))
            direction[feat]["z_median_delta_heart"] = float(np.nanmedian(dz[heart])) if heart.any() else None
            direction[feat]["z_median_delta_liver"] = float(np.nanmedian(dz[liver])) if liver.any() else None

    cell_summary = {}
    cell_path = V2_RESULTS / "ag2_positive_control_v2_cell_summary.csv"
    if cell_path.exists():
        cs = pd.read_csv(cell_path)
        cs["error"] = cs.get("error", "").fillna("")
        cell_summary = {
            "n_rows": int(len(cs)),
            "n_errors": int((cs["error"] != "").sum()),
            "n_target_rows_present": int((pd.to_numeric(cs.get("target_gene_rows"), errors="coerce").fillna(0) > 0).sum()),
            "conditions": cs.get("condition", pd.Series(dtype=str)).value_counts().to_dict(),
            "by_group_condition": cs.groupby(["positive_control_group", "condition"], dropna=False).agg(
                n=("variant_id", "count"),
                n_target_present=("target_gene_rows", lambda s: int((pd.to_numeric(s, errors="coerce").fillna(0) > 0).sum())),
                median_target_max_abs_lfc=("target_max_abs_lfc", "median"),
            ).reset_index().to_dict("records") if "target_max_abs_lfc" in cs.columns else [],
        }

    meta = {
        "n_variants": int(len(variants)),
        "group_counts": variants["positive_control_group"].value_counts().to_dict(),
        "scores_rows": int(len(scores)),
        "score_errors": int((scores.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()),
        "standard_scoring": group_stats,
        "directional_accuracy": direction,
        "cell_conditioning": cell_summary,
        "source": "GTEx v10 singleTissueEqtl significant associations; real variant IDs parsed from variantId",
        "notes": [
            "Positive controls are GTEx v10 tissue-specific eQTL SNVs selected from genes with available GTEx v10 single-tissue eQTL results; selection is based on target-tissue effect size and cross-tissue specificity.",
            "AG2 was scored in heart regular cardiac myocyte (disease condition; all controls forced to domain1) and hepatocyte control. Heart-specific eQTLs should show a larger AG2 effect in heart than hepatocyte; liver-specific eQTLs should show the reverse.",
            "Cell conditioning uses SC_GENE_EXPRESSION_DENOISED with prepared heart cardiomyocyte and retina photoreceptor references; no hepatocyte cell-conditioned reference was available, and many positive-control genes may not be expressed in heart/retina references.",
            "For these selected non-coding eQTL SNVs, target-gene splice scorers were absent/NaN in AG2 summaries, so splice_max_abs is not evaluable; any_track_max_abs is dominated by chromatin/contact magnitudes and is not a clean regulatory effect size.",
            "These are computational positive controls, not experimental validation of candidate VUS.",
        ],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj
    save_json(V2_RESULTS / "ag2_positive_control_v2_summary.json", _clean(meta))
    print(json.dumps(meta, indent=2, default=str)[:6000], flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--standard", action="store_true")
    ap.add_argument("--cell", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.select:
        select_variants()
    if args.standard:
        run_standard(workers=args.workers)
    if args.cell:
        run_cell()
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
