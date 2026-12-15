"""Second disease domain: inherited retinal dystrophies (ABCA4, CEP290, USH2A, PRPH2).

Reuses the same calibrated pipeline design as the cardiomyopathy domain:
ClinVar slice -> Atlas AVI screening -> gnomAD rarity -> live AlphaGenome 2
retina (UBERON:0000966) vs hepatocyte (CL:0000182) scoring -> calibration ->
shortlist -> phenotype/drug/literature triangulation.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .annotations import annotate_gnomad, annotate_rsid, dgidb_annotations, gene_literature, hpo_omim_gene, ot_drug, ot_extra, ot_target, variant_literature
from .atlas_score import _summarize_atlas
from .calibrate import AG2_FEATURES, _matrix, fit_model, model_scores, youden_threshold, high_specificity_threshold
from .clinvar import is_rare, normalize_class, parse_summary, review_stars
from .common import (
    ATLAS_SCORERS,
    CONTROL_CONDITION,
    CONTROL_LABEL,
    CACHE,
    RESULTS,
    get_api_key,
    gnomad_id,
    load_json,
    save_json,
    sha1_short,
    throttle_ensembl,
    throttle_ncbi,
    variant_slug,
)

RETINA_GENES = {
    "ABCA4": "ENSG00000198691",
    "CEP290": "ENSG00000198707",
    "USH2A": "ENSG00000042781",
    "PRPH2": "ENSG00000112619",
}
RETINA_CONDITION = "UBERON:0000966"
RETINA_LABEL = "retina"
RETINA_DIR = RESULTS / "second_domain"
RETINA_CHECK = CACHE / "second_domain"
CLINVAR_DIR = RETINA_CHECK / "clinvar"
ATLAS_DIR = RETINA_CHECK / "atlas"
GNOMAD_DIR = CACHE / "gnomad"
ENSEMBL_DIR = CACHE / "ensembl"
for _p in (RETINA_DIR, RETINA_DIR / "figures", RETINA_CHECK, CLINVAR_DIR, ATLAS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
NC_CLAUSE = (
    '("intron variant"[molcon] OR "5 prime UTR variant"[molcon] OR "3 prime UTR variant"[molcon] OR '
    '"splice donor variant"[molcon] OR "splice acceptor variant"[molcon] OR "regulatory region variant"[molcon])'
)
CLASS_TERMS = {
    "VUS": "uncertain_significance[clinsig]",
    "PLP": "(pathogenic[clinsig] OR likely_pathogenic[clinsig])",
    "BLB": "(benign[clinsig] OR likely_benign[clinsig])",
}
RETMAX = {"VUS": 110, "PLP": 90, "BLB": 90}


def _eutils_get(endpoint: str, params: dict[str, Any], cache_path: Path) -> Any:
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    throttle_ncbi()
    import requests

    r = requests.get(EUTILS + endpoint, params={**params, "tool": "alphagenome_retina_research"}, timeout=45)
    r.raise_for_status()
    data = r.json()
    save_json(cache_path, data)
    return data


def _esearch_ids(term: str, retmax: int, cache_path: Path) -> list[str]:
    data = _eutils_get("esearch.fcgi", {"db": "clinvar", "term": term, "retmode": "json", "retmax": retmax}, cache_path)
    return list(data.get("esearchresult", {}).get("idlist", []))


def _fetch_summaries(gene: str, cls: str) -> list[dict[str, Any]]:
    cache_path = CLINVAR_DIR / f"raw_{cls}_{gene}.json"
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    term = f"({gene}[gene]) AND {CLASS_TERMS[cls]} AND single_gene[prop] AND {NC_CLAUSE}"
    ids = _esearch_ids(term, RETMAX[cls], CLINVAR_DIR / f"ids_{cls}_{gene}.json")
    summaries: list[dict[str, Any]] = []
    for i in range(0, len(ids), 90):
        chunk = ids[i : i + 90]
        data = _eutils_get(
            "esummary.fcgi",
            {"db": "clinvar", "id": ",".join(chunk), "retmode": "json"},
            CLINVAR_DIR / f"sum_{cls}_{gene}_{i}.json",
        )
        result = data.get("result", {})
        for uid in chunk:
            if uid in result:
                summaries.append(result[uid])
    save_json(cache_path, summaries)
    return summaries


def collect_records(force: bool = False) -> pd.DataFrame:
    parsed_path = RETINA_CHECK / "clinvar_parsed_all.csv"
    if parsed_path.exists() and not force:
        return pd.read_csv(parsed_path)
    rows = []
    for gi, gene in enumerate(RETINA_GENES):
        for cls in ("VUS", "PLP", "BLB"):
            for x in _fetch_summaries(gene, cls):
                rec = parse_summary(x, cls)
                if rec is None:
                    continue
                rec["gene"] = gene
                rec["gene_order"] = gi
                rows.append(rec)
    df = pd.DataFrame(rows).drop_duplicates(subset=["variant_id", "clinvar_class"])
    if not df.empty:
        df.to_csv(parsed_path, index=False)
    return df


def scout_counts(force: bool = False) -> pd.DataFrame:
    path = RETINA_DIR / "scout_gene_counts.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rows = []
    for gene in RETINA_GENES:
        for cls in ("VUS", "PLP", "BLB"):
            data = _eutils_get(
                "esearch.fcgi",
                {"db": "clinvar", "term": f"({gene}[gene]) AND {CLASS_TERMS[cls]} AND single_gene[prop] AND {NC_CLAUSE}", "retmode": "json", "retmax": 0},
                CLINVAR_DIR / f"count_{cls}_{gene}.json",
            )
            rows.append({"gene": gene, "class": cls, "count": int(data.get("esearchresult", {}).get("count", 0))})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def _annotate_gnomad_columns(df: pd.DataFrame) -> pd.DataFrame:
    anns = []
    for r in df.itertuples(index=False):
        a = annotate_gnomad(r.chrom, int(r.pos), r.ref, r.alt)
        anns.append(
            {
                "gnomad_found": a["gnomad_found"],
                "gnomad_af_max": a["af_max"],
                "gnomad_exome_af": a["exome_af"],
                "gnomad_genome_af": a["genome_af"],
                "gnomad_joint_af": a["joint_af"],
                "gnomad_rsids": ";".join(a["rsids"]),
                "lookup_note": a.get("lookup_note", ""),
            }
        )
    ann_df = pd.DataFrame(anns)
    base = df.drop(columns=[c for c in ann_df.columns if c in df.columns], errors="ignore").reset_index(drop=True)
    return pd.concat([base, ann_df], axis=1)


def _add_rsids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rs = []
    for r in out.itertuples(index=False):
        rid = str(getattr(r, "gnomad_rsids", "") or "").split(";")[0]
        if not rid.startswith("rs"):
            rid = annotate_rsid(r.chrom, int(r.pos), r.ref, r.alt)
        rs.append(rid)
    out["rsid"] = rs
    return out


def select_calibration(all_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    log = []
    positives, benign = [], []
    for gene in RETINA_GENES:
        g = all_df[(all_df.gene == gene) & (all_df.clinvar_class == "PLP")].copy()
        if g.empty:
            log.append({"gene": gene, "stage": "positive", "note": "no parsed P/LP noncoding SNV"})
            continue
        g["hash"] = g.variant_id.map(sha1_short)
        g = g.sort_values(["review_stars", "hash"], ascending=[False, True])
        # Prefer one canonical splice and one intronic P/LP per gene when available,
        # so the retinal benchmark includes deep/near-intronic positives too.
        spl = g[g.consequence_category == "splice"].head(1)
        intr = g[g.consequence_category == "intron"].head(1)
        pick = pd.concat([spl, intr], ignore_index=True)
        if len(pick) < 2:
            rest = g[~g.variant_id.isin(pick.variant_id)].head(2 - len(pick))
            pick = pd.concat([pick, rest], ignore_index=True)
        if pick.empty:
            continue
        pick = _annotate_gnomad_columns(pick)
        pick = _add_rsids(pick)
        pick["calibration_set"] = "PLP"
        positives.append(pick)
        log.append({"gene": gene, "stage": "positive", "parsed": int(len(g)), "selected": int(len(pick))})

        n_need = len(pick)
        gb = all_df[(all_df.gene == gene) & (all_df.clinvar_class == "BLB")].copy()
        if gb.empty:
            log.append({"gene": gene, "stage": "benign", "note": "no parsed B/LB intronic control"})
            continue
        gb["hash"] = gb.variant_id.map(sha1_short)
        gb = gb.sort_values(["review_stars", "hash"], ascending=[False, True])
        pool = _annotate_gnomad_columns(gb.head(10).copy())
        rare = pool[pool.apply(lambda r: is_rare(r["gnomad_af_max"], r["gnomad_found"]), axis=1)].copy()
        picks = rare.head(n_need).copy()
        if len(picks) < n_need:
            extra = _annotate_gnomad_columns(gb.iloc[10:30].copy())
            extra = extra[extra.apply(lambda r: is_rare(r["gnomad_af_max"], r["gnomad_found"]), axis=1)]
            picks = pd.concat([picks, extra.head(n_need - len(picks))], ignore_index=True)
        picks = _add_rsids(picks)
        picks["calibration_set"] = "BLB"
        benign.append(picks)
        log.append({"gene": gene, "stage": "benign", "pool_queried": int(len(pool)), "rare_pool": int(len(rare)), "selected": int(len(picks))})
    cal = pd.concat(positives + benign, ignore_index=True) if (positives or benign) else pd.DataFrame()
    # Balance exactly: keep same number of benign as positive; trim excess per gene if needed.
    if not cal.empty:
        n_pos = int((cal.clinvar_class == "PLP").sum())
        bl = cal[cal.clinvar_class == "BLB"].copy()
        if len(bl) > n_pos:
            # deterministic trim across genes
            bl["hash"] = bl.variant_id.map(sha1_short)
            plp_genes = cal[cal.clinvar_class == "PLP"].gene.value_counts().to_dict()
            keep_idx = []
            for gene, cnt in plp_genes.items():
                keep_idx.extend(bl[bl.gene == gene].sort_values("hash").head(cnt).index.tolist())
            bl = bl.loc[keep_idx]
        cal = pd.concat([cal[cal.clinvar_class == "PLP"], bl.drop(columns=["hash"], errors="ignore")], ignore_index=True)
    return cal, log


def select_vus(all_df: pd.DataFrame, per_gene: int = 20) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    log, selected = [], []
    for gene in RETINA_GENES:
        g = all_df[(all_df.gene == gene) & (all_df.clinvar_class == "VUS")].copy()
        if g.empty:
            log.append({"gene": gene, "parsed_total": 0, "selected": 0})
            continue
        g["hash"] = g.variant_id.map(sha1_short)
        pick = g.sort_values("hash").head(per_gene).copy()
        selected.append(pick)
        log.append({"gene": gene, "parsed_total": int(len(g)), "selected": int(len(pick))})
    vus = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    return vus, log


def run_clinvar(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_df = collect_records(force=force)
    scout_counts(force=force)
    cal, cal_log = select_calibration(all_df)
    vus, vus_log = select_vus(all_df)
    cal.to_csv(RETINA_DIR / "calibration_variants.csv", index=False)
    vus.to_csv(RETINA_DIR / "vus_screen_variants.csv", index=False)
    save_json(RETINA_DIR / "selection_design.json", {"calibration": cal_log, "vus": vus_log, "genes": RETINA_GENES})
    print(f"[retina:clinvar] parsed={len(all_df)} calibration={len(cal)} vus={len(vus)}", flush=True)
    return all_df, cal, vus


def _atlas_one(client: Any, row: Any) -> dict[str, Any]:
    slug = variant_slug(row.chrom, int(row.pos), row.ref, row.alt)
    path = ATLAS_DIR / f"{slug}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    from alphagenome.data import genome

    variant = genome.Variant(chromosome=row.chrom, position=int(row.pos), reference_bases=row.ref, alternate_bases=row.alt)
    last_exc = None
    for attempt in range(3):
        try:
            res = client.query_variant(variant, requested_scorers=ATLAS_SCORERS)
            summary = _summarize_atlas(res, row.gene)
            summary.update({"variant_id": row.variant_id, "chrom": row.chrom, "pos": int(row.pos), "ref": row.ref, "alt": row.alt, "atlas_error": ""})
            save_json(path, summary)
            return summary
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    return {
        "variant_id": row.variant_id, "chrom": row.chrom, "pos": int(row.pos), "ref": row.ref, "alt": row.alt,
        "gene": row.gene, "atlas_error": f"{type(last_exc).__name__}: {last_exc}",
    }


def run_atlas(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    from alphagenome.atlas import atlas

    cal = pd.read_csv(RETINA_DIR / "calibration_variants.csv")
    vus = pd.read_csv(RETINA_DIR / "vus_screen_variants.csv")
    allv = pd.concat([cal.assign(_table="cal"), vus.assign(_table="vus")], ignore_index=True).drop_duplicates("variant_id")
    client = atlas.create(get_api_key(), timeout=90)
    records = []
    for i, row in enumerate(allv.itertuples(index=False), start=1):
        if force:
            p = ATLAS_DIR / f"{variant_slug(row.chrom, row.pos, row.ref, row.alt)}.json"
            if p.exists():
                p.unlink()
        records.append(_atlas_one(client, row))
        if i % 20 == 0 or i == len(allv):
            print(f"[retina:atlas] {i}/{len(allv)}", flush=True)
    scored = pd.DataFrame(records)
    merge_cols = ["variant_id", "gene", "clinvar_class", "consequence_category", "clinvar_vcv", "title", "review_stars", "condition"]
    scored = scored.merge(allv[merge_cols], on="variant_id", how="left", suffixes=("", "_clinvar"))
    cal_ids = set(cal.variant_id.astype(str))
    is_cal = scored.variant_id.astype(str).isin(cal_ids)
    cal_out = scored[is_cal].reset_index(drop=True)
    vus_out = scored[~is_cal].reset_index(drop=True)
    cal_out.to_csv(RETINA_DIR / "calibration_atlas_scores.csv", index=False)
    vus_out.to_csv(RETINA_DIR / "vus_atlas_scores.csv", index=False)
    return cal_out, vus_out


def _load_ag2_wide(path: Path) -> pd.DataFrame:
    ag2 = pd.read_csv(path)
    keep = ["variant_id"] + [c for c in AG2_FEATURES + ["rna_active_raw", "rna_lfc_raw", "rna_lfc_direction", "rna_expressed", "splice_junction_raw", "splice_usage_raw", "splice_site_raw", "splice_max_abs", "any_track_max_abs", "ag2_error"] if c in ag2.columns]
    retina = ag2[ag2.condition_label == RETINA_LABEL][keep].copy()
    retina = retina.rename(columns={c: f"retina_{c}" for c in keep if c not in ("variant_id",)})
    liver = ag2[ag2.condition_label == CONTROL_LABEL][keep].copy()
    liver = liver.rename(columns={c: f"liver_{c}" for c in keep if c not in ("variant_id",)})
    return retina.merge(liver, on="variant_id", how="outer")


def run_ag2_calibration(force: bool = False) -> pd.DataFrame:
    from . import ag2_score

    cal = pd.read_csv(RETINA_DIR / "calibration_variants.csv")
    out = ag2_score.score_variants(cal, "retina_calibration", conditions=((RETINA_CONDITION, RETINA_LABEL), (CONTROL_CONDITION, CONTROL_LABEL)), force=force)
    out.to_csv(RETINA_DIR / "calibration_ag2_summary.csv", index=False)
    return out


def run_ag2_shortlist(force: bool = False) -> pd.DataFrame:
    from . import ag2_score

    short = pd.read_csv(RETINA_DIR / "vus_shortlist.csv")
    out = ag2_score.score_variants(short, "retina_shortlist", conditions=((RETINA_CONDITION, RETINA_LABEL), (CONTROL_CONDITION, CONTROL_LABEL)), force=force)
    out.to_csv(RETINA_DIR / "vus_ag2_summary.csv", index=False)
    return out


def _eval_metric(name: str, y: np.ndarray, score: np.ndarray, n_boot: int = 300) -> dict[str, Any]:
    s = pd.to_numeric(pd.Series(score), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        return {"metric": name, "n": int(len(y)), "auroc": None, "auroc_lo": None, "auroc_hi": None, "pr_auc": None, "pr_lo": None, "pr_hi": None}
    auroc = float(roc_auc_score(y, s))
    pr = float(average_precision_score(y, s))
    rng = np.random.default_rng(42)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    av, pv = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        try:
            av.append(roc_auc_score(y[idx], s[idx]))
            pv.append(average_precision_score(y[idx], s[idx]))
        except Exception:
            pass
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a else (None, None)
    alo, ahi = q(av)
    plo, phi = q(pv)
    return {"metric": name, "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "auroc": auroc, "auroc_lo": alo, "auroc_hi": ahi, "pr_auc": pr, "pr_lo": plo, "pr_hi": phi}


def run_calibration_analysis() -> tuple[pd.DataFrame, dict[str, Any]]:
    cal = pd.read_csv(RETINA_DIR / "calibration_variants.csv").loc[:, lambda d: ~d.columns.duplicated()]
    atlas = pd.read_csv(RETINA_DIR / "calibration_atlas_scores.csv").loc[:, lambda d: ~d.columns.duplicated()]
    atlas_keep = ["variant_id"] + [c for c in atlas.columns if c.startswith(("avi_", "fi_", "atlas_"))]
    atlas = atlas[list(dict.fromkeys(atlas_keep))].copy()
    ag2 = _load_ag2_wide(RETINA_DIR / "calibration_ag2_summary.csv")
    df = cal.merge(atlas, on="variant_id", how="left").merge(ag2, on="variant_id", how="left")
    df = df.loc[:, ~df.columns.duplicated()].copy()
    y = (df.clinvar_class == "PLP").astype(int).to_numpy()
    metrics = []
    metrics.append(_eval_metric("atlas_avi_phred", y, pd.to_numeric(df.get("avi_phred"), errors="coerce").fillna(0).to_numpy()))
    metrics.append(_eval_metric("atlas_avi_raw", y, pd.to_numeric(df.get("avi_raw"), errors="coerce").fillna(0).to_numpy()))
    if "fi_MERGED_SPLICING" in df.columns:
        metrics.append(_eval_metric("atlas_merged_splicing_fi_abs", y, pd.to_numeric(df["fi_MERGED_SPLICING"], errors="coerce").abs().fillna(0).to_numpy()))
    for cond in ("retina", "liver"):
        for feat in AG2_FEATURES:
            col = f"{cond}_{feat}"
            if col in df.columns:
                metrics.append(_eval_metric(col, y, pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy()))
    atlas_cols = ["avi_phred", "fi_MERGED_SPLICING", "atlas_splice_junctions_gene_max_abs", "atlas_rna_seq_gene_max_abs"]
    for c in atlas_cols:
        if c not in df.columns:
            df[c] = 0.0
    Xa = _matrix(df, atlas_cols)
    Xa[:, 0] = pd.to_numeric(df["avi_phred"], errors="coerce").fillna(0).to_numpy()
    r_atlas = model_scores(Xa, y, "atlas_composite")
    df["atlas_composite_prob_apparent"] = r_atlas["atlas_composite_apparent"]
    df["atlas_composite_prob_cv"] = r_atlas["atlas_composite_cv"]
    metrics.append(_eval_metric("atlas_composite_cv", y, r_atlas["atlas_composite_cv"]))
    ret_cols = [f"retina_{c}" for c in AG2_FEATURES]
    liv_cols = [f"liver_{c}" for c in AG2_FEATURES]
    for c in ret_cols + liv_cols:
        if c not in df.columns:
            df[c] = 0.0
    r_ret = model_scores(_matrix(df, ret_cols), y, "retina_composite")
    r_liv = model_scores(_matrix(df, liv_cols), y, "liver_composite")
    df["retina_prob_apparent"] = r_ret["retina_composite_apparent"]
    df["retina_prob_cv"] = r_ret["retina_composite_cv"]
    df["liver_prob_apparent"] = r_liv["liver_composite_apparent"]
    df["liver_prob_cv"] = r_liv["liver_composite_cv"]
    for nm, arr in [("retina_composite_apparent", r_ret["retina_composite_apparent"]), ("retina_composite_cv", r_ret["retina_composite_cv"]), ("liver_composite_apparent", r_liv["liver_composite_apparent"]), ("liver_composite_cv", r_liv["liver_composite_cv"])]:
        metrics.append(_eval_metric(nm, y, arr))
    delta_cols = ["splice_junction_abs", "splice_usage_abs", "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs"]
    Xd = np.column_stack([pd.to_numeric(df[f"retina_{c}"], errors="coerce").fillna(0).to_numpy(float) - pd.to_numeric(df[f"liver_{c}"], errors="coerce").fillna(0).to_numpy(float) for c in delta_cols])
    r_del = model_scores(Xd, y, "retina_minus_liver_composite")
    df["delta_prob_apparent"] = r_del["retina_minus_liver_composite_apparent"]
    df["delta_prob_cv"] = r_del["retina_minus_liver_composite_cv"]
    metrics.append(_eval_metric("retina_minus_liver_composite_cv", y, r_del["retina_minus_liver_composite_cv"]))
    thresholds = {
        "retina_youden": youden_threshold(y, df["retina_prob_apparent"].to_numpy()),
        "retina_spec90": high_specificity_threshold(y, df["retina_prob_apparent"].to_numpy(), 0.90),
        "atlas_avi_phred_youden": youden_threshold(y, pd.to_numeric(df["avi_phred"], errors="coerce").fillna(0).to_numpy()),
    }
    df.to_csv(RETINA_DIR / "calibration_scored.csv", index=False)
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(RETINA_DIR / "calibration_metrics.csv", index=False)
    summary = {
        "disease": "inherited retinal dystrophies",
        "genes": RETINA_GENES,
        "disease_condition": RETINA_CONDITION,
        "disease_label": RETINA_LABEL,
        "control_condition": CONTROL_CONDITION,
        "control_label": CONTROL_LABEL,
        "n_total": int(len(df)),
        "n_pathogenic": int((df.clinvar_class == "PLP").sum()),
        "n_benign": int((df.clinvar_class == "BLB").sum()),
        "consequence_counts": {str(k): int(v) for k, v in df.groupby(["clinvar_class", "consequence_category"]).size().items()},
        "thresholds": thresholds,
        "metrics": metrics,
    }
    save_json(RETINA_DIR / "calibration_summary.json", summary)
    print("[retina:calibration]", pd.DataFrame(metrics)[["metric", "auroc", "pr_auc"]].to_string(index=False), flush=True)
    return df, summary


def make_shortlist(n_shortlist: int = 8, max_per_gene: int = 2, scan_n: int = 30) -> pd.DataFrame:
    vus = pd.read_csv(RETINA_DIR / "vus_screen_variants.csv").loc[:, lambda d: ~d.columns.duplicated()]
    atlas = pd.read_csv(RETINA_DIR / "vus_atlas_scores.csv").loc[:, lambda d: ~d.columns.duplicated()]
    acols = ["variant_id"] + [c for c in atlas.columns if c.startswith(("avi_", "fi_", "atlas_"))]
    df = vus.merge(atlas[list(dict.fromkeys(acols))], on="variant_id", how="left")
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df["avi_phred"] = pd.to_numeric(df.get("avi_phred"), errors="coerce").fillna(0.0)
    df["atlas_error"] = df.get("atlas_error", "").fillna("")
    df = df[df.atlas_error == ""].sort_values(["avi_phred", "avi_raw"], ascending=[False, False]).reset_index(drop=True)
    df["atlas_rank"] = np.arange(1, len(df) + 1)
    scan = df.head(scan_n).drop(columns=[c for c in df.columns if c.startswith("gnomad_")], errors="ignore").copy()
    ann_rows = []
    for r in scan.itertuples(index=False):
        a = annotate_gnomad(r.chrom, int(r.pos), r.ref, r.alt)
        ann_rows.append({"gnomad_found": a["gnomad_found"], "gnomad_af_max": a["af_max"], "gnomad_exome_af": a["exome_af"], "gnomad_genome_af": a["genome_af"], "gnomad_joint_af": a["joint_af"], "gnomad_rsids": ";".join(a["rsids"])})
    scan = pd.concat([scan.reset_index(drop=True), pd.DataFrame(ann_rows)], axis=1)
    scan["is_rare_or_absent"] = scan.apply(lambda r: is_rare(r["gnomad_af_max"], r["gnomad_found"]), axis=1)
    scan.to_csv(RETINA_DIR / "vus_atlas_ranked_annotated.csv", index=False)
    rare = scan[scan.is_rare_or_absent].copy().sort_values("atlas_rank")
    chosen, per_gene = [], {}
    for _, r in rare.iterrows():
        if per_gene.get(r["gene"], 0) < max_per_gene:
            chosen.append(r)
            per_gene[r["gene"]] = per_gene.get(r["gene"], 0) + 1
        if len(chosen) >= n_shortlist:
            break
    if len(chosen) < n_shortlist:
        ids = {r["variant_id"] for r in chosen}
        for _, r in rare.iterrows():
            if r["variant_id"] in ids:
                continue
            chosen.append(r)
            ids.add(r["variant_id"])
            if len(chosen) >= n_shortlist:
                break
    short = pd.DataFrame(chosen).sort_values("atlas_rank").reset_index(drop=True)
    short = _add_rsids(short)
    short.to_csv(RETINA_DIR / "vus_shortlist.csv", index=False)
    print("[retina:shortlist] saved", len(short), short[["gene", "variant_id", "avi_phred"]].to_string(index=False), flush=True)
    return short


# ---------------- annotation and triangulation ----------------

def gene_annotations_retina() -> pd.DataFrame:
    path = RETINA_DIR / "gene_annotations.csv"
    if path.exists():
        return pd.read_csv(path)
    dg = dgidb_annotations(list(RETINA_GENES))
    rows = []
    for gene, ensg in RETINA_GENES.items():
        t = ot_target(gene, ensg)
        extra = ot_extra(gene, ensg)
        hp = hpo_omim_gene(gene)
        drug_rows, seen = [], set()
        for cand in t.get("drug_candidates", [])[:12]:
            did = cand.get("drug_id", "")
            if not did or did in seen:
                continue
            seen.add(did)
            drug_rows.append({**cand, **ot_drug(did)})
        lit = gene_literature(gene, disease_terms='retinal OR retina OR Stargardt OR "cone-rod" OR retinitis OR Usher OR Leber OR macular OR ocular')
        rows.append(
            {
                "gene": gene,
                "ensembl_id": ensg,
                "approved_name": t.get("approved_name", ""),
                "omim_xrefs": hp.get("omim_ids", "") or extra.get("omim_xrefs", ""),
                "omim_diseases": "; ".join(f"{d.get('id','')} {d.get('name','')}" for d in hp.get("omim_diseases", [])),
                "hpo_n_phenotypes": len(hp.get("phenotypes", [])),
                "hpo_phenotypes": "; ".join(f"{p.get('id','')} {p.get('name','')}" for p in hp.get("phenotypes", [])[:30]),
                "hgnc_id": extra.get("hgnc_id", ""),
                "lof_oe": extra.get("lof_oe"),
                "lof_rank": extra.get("lof_rank"),
                "top_diseases": "; ".join(f"{d['name']} ({d['score']:.2f})" for d in t.get("top_diseases", [])[:5]),
                "drug_candidate_count": t.get("drug_count", 0),
                "drug_candidates_json": json.dumps(drug_rows),
                "dgidb_approved_drugs": "; ".join(f"{r['drug_name']} ({r['interaction_score']:.2f})" for r in dg.get(gene, []) if r.get("approved"))[:800],
                "pubmed_gene_noncoding_count": lit.get("count", 0),
                "pubmed_gene_top_titles": " | ".join(lit.get("titles", [])[:3]),
            }
        )
        time.sleep(0.05)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def _classify_action(action_type: str, moa: str = "") -> str:
    text = f"{action_type} {moa}".lower()
    if any(w in text for w in ("inhibitor", "blocker", "antagonist", "negative")):
        return "inhibitor-like"
    if any(w in text for w in ("activator", "agonist", "opener", "potentiator", "restorer", "splice", "readthrough", "antisense", "positive modulator", "positive allosteric")):
        return "activator-like"
    return "other"


def _direction_class(mech: str) -> str:
    m = (mech or "").lower()
    if "loss" in m or "reduced" in m or "splicing" in m:
        return "LOF"
    if "gain" in m or "increased" in m:
        return "GOF"
    return "UNCERTAIN"


def _direction_fit(action_class: str, dclass: str) -> str:
    if action_class == "other" or dclass == "UNCERTAIN":
        return "requires direction confirmation"
    if dclass == "LOF":
        return "direction-compatible (activator/restorer-like)" if action_class == "activator-like" else "opposite direction (inhibitor-like in predicted LOF)"
    if dclass == "GOF":
        return "direction-compatible (inhibitor-like)" if action_class == "inhibitor-like" else "opposite direction (activator-like in predicted GOF)"
    return "requires direction confirmation"


def run_triangulation_retina() -> pd.DataFrame:
    cal = pd.read_csv(RETINA_DIR / "calibration_scored.csv").loc[:, lambda d: ~d.columns.duplicated()]
    short = pd.read_csv(RETINA_DIR / "vus_shortlist.csv").loc[:, lambda d: ~d.columns.duplicated()]
    ag2 = pd.read_csv(RETINA_DIR / "vus_ag2_summary.csv")
    wide = _load_ag2_wide(RETINA_DIR / "vus_ag2_summary.csv")
    df = short.merge(wide, on="variant_id", how="left")
    df = df.loc[:, ~df.columns.duplicated()].copy()
    y = (cal.clinvar_class == "PLP").astype(int).to_numpy()

    def fill(d, cols):
        for c in cols:
            if c not in d.columns:
                d[c] = 0.0

    atlas_cols = ["avi_phred", "fi_MERGED_SPLICING", "atlas_splice_junctions_gene_max_abs", "atlas_rna_seq_gene_max_abs"]
    fill(cal, atlas_cols); fill(df, atlas_cols)
    Xa = _matrix(cal, atlas_cols); Xa[:, 0] = pd.to_numeric(cal["avi_phred"], errors="coerce").fillna(0).to_numpy()
    Xsa = _matrix(df, atlas_cols); Xsa[:, 0] = pd.to_numeric(df["avi_phred"], errors="coerce").fillna(0).to_numpy()
    m_atlas = fit_model(Xa, y)
    df["atlas_composite_prob"] = m_atlas.predict_proba(Xsa)[:, 1]
    rcols = [f"retina_{c}" for c in AG2_FEATURES]
    lcols = [f"liver_{c}" for c in AG2_FEATURES]
    fill(cal, rcols + lcols); fill(df, rcols + lcols)
    m_ret = fit_model(_matrix(cal, rcols), y)
    m_liv = fit_model(_matrix(cal, lcols), y)
    df["retina_prob"] = m_ret.predict_proba(_matrix(df, rcols))[:, 1]
    df["liver_prob"] = m_liv.predict_proba(_matrix(df, lcols))[:, 1]
    dcols = ["splice_junction_abs", "splice_usage_abs", "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs"]
    Xd = np.column_stack([pd.to_numeric(cal[f"retina_{c}"], errors="coerce").fillna(0).to_numpy(float) - pd.to_numeric(cal[f"liver_{c}"], errors="coerce").fillna(0).to_numpy(float) for c in dcols])
    m_del = fit_model(Xd, y)
    Xsd = np.column_stack([pd.to_numeric(df[f"retina_{c}"], errors="coerce").fillna(0).to_numpy(float) - pd.to_numeric(df[f"liver_{c}"], errors="coerce").fillna(0).to_numpy(float) for c in dcols])
    df["delta_prob"] = m_del.predict_proba(Xsd)[:, 1]
    df["integrated_score"] = 0.55 * df.retina_prob + 0.20 * df.delta_prob + 0.25 * df.atlas_composite_prob
    df = df.sort_values(["integrated_score", "retina_prob", "avi_phred"], ascending=[False, False, False]).reset_index(drop=True)
    df["final_rank"] = np.arange(1, len(df) + 1)

    sj = pd.to_numeric(df.get("retina_splice_junction_abs"), errors="coerce").fillna(0).to_numpy()
    ra = pd.to_numeric(df.get("retina_rna_lfc_abs"), errors="coerce").fillna(0).to_numpy()
    rr = pd.to_numeric(df.get("retina_rna_lfc_raw"), errors="coerce").fillna(0).to_numpy()
    ch = pd.to_numeric(df.get("retina_chromatin_max_abs"), errors="coerce").fillna(0).to_numpy()
    co = pd.to_numeric(df.get("retina_contact_maps_abs"), errors="coerce").fillna(0).to_numpy()
    dirs = []
    for i in range(len(df)):
        if sj[i] >= 0.5 and ra[i] >= 0.05:
            dirs.append("Splicing disruption with reduced RNA (loss-of-function)" if rr[i] < 0 else "Splicing disruption with increased RNA (complex/gain-of-expression)")
        elif sj[i] >= 0.5:
            dirs.append("Splicing disruption (putative loss-of-function)")
        elif ra[i] >= 0.10:
            dirs.append("Reduced RNA expression (putative loss-of-function)" if rr[i] < 0 else "Increased RNA expression (putative gain-of-function)")
        elif ch[i] >= 0.05 or co[i] >= 0.001:
            dirs.append("Chromatin/contact effect only (direction uncertain)")
        else:
            dirs.append("Weak/no effect at call threshold (direction uncertain)")
    df["mechanism_direction"] = dirs
    df["direction_class"] = df["mechanism_direction"].map(_direction_class)

    ga = gene_annotations_retina()
    keepg = [c for c in ["gene", "omim_xrefs", "omim_diseases", "hpo_n_phenotypes", "hpo_phenotypes", "lof_oe", "lof_rank", "top_diseases", "dgidb_approved_drugs", "drug_candidates_json"] if c in ga.columns]
    df = df.merge(ga[keepg], on="gene", how="left")
    df["omim_xrefs"] = df.get("omim_xrefs", "").fillna("")

    terms = {
        "stargardt": "Stargardt disease", "cone-rod": "cone-rod dystrophy", "retinitis pigmentosa": "retinitis pigmentosa",
        "leber": "Leber congenital amaurosis", "congenital amaurosis": "Leber congenital amaurosis", "macular": "macular dystrophy",
        "usher": "Usher syndrome", "pattern": "pattern dystrophy", "fundus": "fundus dystrophy",
        "vitelliform": "vitelliform macular dystrophy", "cone dystrophy": "cone dystrophy",
    }

    def pheno_match(row):
        cond = str(row.get("condition", "") or "").lower()
        omim = str(row.get("omim_diseases", "") or "").lower()
        hits = [label for key, label in terms.items() if key in cond and (key in omim or label.lower() in omim)]
        if hits:
            return "specific phenotype match: " + "; ".join(sorted(set(hits)))
        if cond.strip() in ("", "not provided", "not specified", "abca4-related disorder", "retinal dystrophy"):
            return "gene-level only (non-specific ClinVar condition)"
        return "gene-level only (condition not matched by keyword; review ClinVar/OMIM)"

    df["phenotype_match"] = df.apply(pheno_match, axis=1)

    lit_rows = []
    for _, r in df.iterrows():
        rsid = "" if pd.isna(r.get("rsid")) else str(r.get("rsid"))
        lit = variant_literature(rsid, r["variant_id"], str(r.get("title", "")), r["gene"])
        lit_rows.append({
            "gene": r["gene"], "variant_id": r["variant_id"], "rsid": rsid, "clinvar_vcv": r.get("clinvar_vcv", ""), "title": r.get("title", ""),
            "query_type": lit.get("query_type", ""), "pubmed_query": lit.get("query", ""), "pubmed_count": lit.get("count", 0),
            "pmids": ";".join(lit.get("pmids", [])), "titles": " | ".join(lit.get("titles", [])), "dates": ";".join(str(x) for x in lit.get("dates", [])),
            "europepmc_count": lit.get("europepmc_count"), "europepmc_note": lit.get("europepmc_note", ""),
            "novelty_note": (f"no exact PubMed hit ({lit.get('query_type','')}); ClinVar VCV uncertain significance; EuropePMC=" + (str(lit.get("europepmc_count")) if lit.get("europepmc_count") is not None else lit.get("europepmc_note", "unavailable")) if int(lit.get("count", 0) or 0) == 0 else "exact-term PubMed hits exist; inspect titles"),
        })
    lit_df = pd.DataFrame(lit_rows)
    lit_df.to_csv(RETINA_DIR / "variant_literature_checks.csv", index=False)
    df["pubmed_variant_count"] = df["variant_id"].map(dict(zip(lit_df.variant_id, lit_df.pubmed_count))).fillna(0).astype(int)

    drug_rows = []
    for gene in sorted(df.gene.unique()):
        ga_row = ga[ga.gene == gene]
        cands = []
        if not ga_row.empty and isinstance(ga_row.iloc[0].get("drug_candidates_json"), str):
            try:
                cands = json.loads(ga_row.iloc[0]["drug_candidates_json"])
            except Exception:
                cands = []
        for c in cands[:10]:
            mechs = c.get("mechanisms", []) or []
            primary = mechs[0] if mechs else {}
            action = primary.get("actionType", "") or ""
            moa = primary.get("mechanismOfAction", "") or ""
            note = ""
            if "SEPOFARSEN" in str(c.get("drug_name", "")).upper():
                note = "Investigational ASO for the CEP290 c.2991+1655A>G deep-intronic mutation; not approved and does not target the VUS in this table."
            drug_rows.append({"gene": gene, "drug_name": c.get("drug_name", ""), "chembl_id": c.get("chembl_id", c.get("drug_id", "")), "max_stage": c.get("maximum_clinical_stage", c.get("drug_max_stage", "")), "action_type": action, "mechanism_of_action": moa, "action_class": _classify_action(action, moa), "source": "OpenTargets / ChEMBL", "note": note})
    curated = {
        "ABCA4": [{"drug_name": "NONE IDENTIFIED", "action_type": "NONE", "mechanism_of_action": "No FDA-approved direct ABCA4 splicing/expression modulator returned; investigational gene/ASO approaches are not approved drugs", "max_stage": "--", "source": "curated / OpenTargets query", "note": "No direction-matched approved drug hypothesis."}],
        "USH2A": [{"drug_name": "NONE IDENTIFIED", "action_type": "NONE", "mechanism_of_action": "No FDA-approved direct USH2A modulator returned", "max_stage": "--", "source": "curated / OpenTargets query", "note": "No direction-matched approved drug hypothesis."}],
        "PRPH2": [{"drug_name": "NONE IDENTIFIED", "action_type": "NONE", "mechanism_of_action": "No FDA-approved direct PRPH2 modulator returned", "max_stage": "--", "source": "curated / OpenTargets query", "note": "No direction-matched approved drug hypothesis."}],
        "CEP290": [{"drug_name": "SEPOFARSEN (investigational)", "action_type": "SPLICING_RESTORER", "mechanism_of_action": "Antisense oligonucleotide restoring normal splicing for CEP290 c.2991+1655A>G (mutation-specific; not FDA-approved)", "max_stage": "INVESTIGATIONAL", "source": "curated pharmacology (not approved; mutation-specific)", "note": "Only matches a CEP290 deep-intronic splice variant; not a general CEP290 drug."}],
    }
    for gene, rows in curated.items():
        if gene in set(df.gene):
            for c in rows:
                drug_rows.append({"gene": gene, **c, "chembl_id": "", "action_class": _classify_action(c["action_type"], c["mechanism_of_action"])})
    drugs = pd.DataFrame(drug_rows)
    if not drugs.empty:
        dir_by_gene = df.groupby("gene")["direction_class"].agg(lambda s: s.mode().iloc[0]).to_dict()
        drugs["variant_direction_class"] = drugs.gene.map(dir_by_gene)
        drugs["direction_fit"] = ""
        for idx, r in drugs.iterrows():
            if r["action_class"] == "other":
                fit = "requires direction confirmation"
            else:
                fit = _direction_fit(r["action_class"], r.get("variant_direction_class", "UNCERTAIN"))
            if r["source"] != "OpenTargets / ChEMBL":
                fit = "phenotype/mechanism-level only; " + fit
            if r.get("note", ""):
                fit = fit + "; " + str(r.get("note"))
            drugs.at[idx, "direction_fit"] = fit.strip("; ")
    drugs.to_csv(RETINA_DIR / "drug_leads.csv", index=False)

    summ = []
    for _, r in df.iterrows():
        sub = drugs[drugs.gene == r.gene] if not drugs.empty else pd.DataFrame()
        direct = sub[sub.direction_fit.astype(str).str.startswith("direction-compatible")].drug_name.tolist() if not sub.empty else []
        pheno = sub[sub.source.astype(str) != "OpenTargets / ChEMBL"].drug_name.tolist() if not sub.empty else []
        summ.append({"direction_matched_drugs": "; ".join(direct[:6]), "phenotype_level_drugs": "; ".join(dict.fromkeys(pheno))[:300]})
    for c in ("direction_matched_drugs", "phenotype_level_drugs"):
        df[c] = [x.get(c, "") for x in summ]
    df.to_csv(RETINA_DIR / "vus_final_ranked.csv", index=False)
    compact_cols = ["final_rank", "gene", "variant_id", "rsid", "clinvar_vcv", "title", "condition", "gnomad_found", "gnomad_af_max", "avi_raw", "avi_phred", "atlas_rank", "atlas_composite_prob", "retina_prob", "liver_prob", "delta_prob", "integrated_score", "mechanism_direction", "direction_class", "retina_splice_junction_raw", "retina_rna_lfc_raw", "retina_rna_expressed", "phenotype_match", "omim_xrefs", "pubmed_variant_count", "direction_matched_drugs", "phenotype_level_drugs"]
    df[[c for c in compact_cols if c in df.columns]].to_csv(RETINA_DIR / "top_variants_triangulation.csv", index=False)
    print("[retina:triangulate] saved", len(df), "rows", flush=True)
    return df


def run_figures_retina() -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    out_paths = []
    cal = pd.read_csv(RETINA_DIR / "calibration_scored.csv").loc[:, lambda d: ~d.columns.duplicated()]
    lit = RETINA_DIR / "variant_literature_checks.csv"
    summary = json.loads((RETINA_DIR / "calibration_summary.json").read_text())
    y = (cal.clinvar_class == "PLP").astype(int).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for name, col, color in [("Atlas AVI Phred", "avi_phred", "#1f77b4"), ("Retina composite (CV)", "retina_prob_cv", "#d62728"), ("Liver composite (CV)", "liver_prob_cv", "#7f7f7f")]:
        if col not in cal.columns:
            continue
        s = pd.to_numeric(cal[col], errors="coerce").fillna(0).to_numpy()
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, lw=2, color=color, label=f"{name}: AUROC {roc_auc_score(y, s):.3f}")
        prec, rec, _ = precision_recall_curve(y, s)
        axes[1].plot(rec, prec, lw=2, color=color, label=f"{name}: PR-AUC {average_precision_score(y, s):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="black", lw=1, alpha=0.5)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("Retina calibration ROC")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Retina calibration precision-recall")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    p1 = RETINA_DIR / "figures" / "retina_calibration_roc_pr.png"
    fig.savefig(p1, dpi=180); plt.close(fig); out_paths.append(str(p1))

    # shortlist heatmap
    final = RETINA_DIR / "vus_final_ranked.csv"
    if final.exists():
        df = pd.read_csv(final).loc[:, lambda d: ~d.columns.duplicated()].sort_values("final_rank").head(8)
        ag2 = pd.read_csv(RETINA_DIR / "vus_ag2_summary.csv")
        metrics = [("splice_junction_abs", "Splice junction"), ("rna_lfc_abs", "RNA LFC"), ("chromatin_max_abs", "Chromatin"), ("contact_maps_abs", "Contact")]
        cols, labels = [pd.to_numeric(df.get("avi_phred"), errors="coerce").fillna(0).to_numpy()], ["AVI Phred"]
        for cond, short in [("retina", "Retina"), ("liver", "Liver")]:
            sub = ag2[ag2.condition_label == short].set_index("variant_id")
            for m, ml in metrics:
                cols.append(pd.to_numeric(sub.reindex(df.variant_id).get(m), errors="coerce").fillna(0).to_numpy())
                labels.append(f"{short} {ml}")
        mat = np.column_stack(cols)
        disp = mat.copy(); disp[:, 1:] = np.log1p(np.clip(disp[:, 1:], 0, None))
        z = np.zeros_like(disp)
        for j in range(disp.shape[1]):
            lo, hi = np.nanpercentile(disp[:, j], 5), np.nanpercentile(disp[:, j], 95)
            z[:, j] = np.clip((disp[:, j] - lo) / (hi - lo if hi > lo else 1e-9), 0, 1)
        rows = [f"{r.gene} {r.variant_id}\n{int(r.final_rank)}" for _, r in df.iterrows()]
        fig, ax = plt.subplots(figsize=(9, max(4.2, 0.5 * len(rows) + 1.5)))
        im = ax.imshow(z, aspect="auto", cmap="magma", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=7)
        ax.set_yticks(range(len(rows)), rows, fontsize=7)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i,j]:.2g}", ha="center", va="center", fontsize=6, color=("white" if z[i, j] < 0.55 else "black"))
        ax.set_title("Retinal dystrophy shortlist: Atlas and AlphaGenome 2 retina vs liver")
        ax.axvline(0.5, color="white", lw=2); ax.axvline(4.5, color="white", lw=2)
        fig.colorbar(im, ax=ax, shrink=0.5)
        fig.tight_layout()
        p2 = RETINA_DIR / "figures" / "retina_shortlist_heatmap.png"
        fig.savefig(p2, dpi=180); plt.close(fig); out_paths.append(str(p2))
    print("[retina:figures] saved", out_paths, flush=True)
    return out_paths


def run_all(force: bool = False) -> dict[str, Any]:
    run_clinvar(force=force)
    run_atlas(force=force)
    run_ag2_calibration(force=force)
    run_calibration_analysis()
    make_shortlist()
    run_ag2_shortlist(force=force)
    run_triangulation_retina()
    run_figures_retina()
    return {"status": "ok"}


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "clinvar"
    if stage == "clinvar":
        run_clinvar(force=True)
    elif stage == "atlas":
        run_atlas()
    elif stage == "ag2_cal":
        run_ag2_calibration()
    elif stage == "cal":
        run_calibration_analysis()
    elif stage == "shortlist":
        make_shortlist()
    elif stage == "ag2_short":
        run_ag2_shortlist()
    elif stage == "tri":
        run_triangulation_retina()
    elif stage == "fig":
        run_figures_retina()
    else:
        run_all()
