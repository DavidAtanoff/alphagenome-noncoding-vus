"""Curated independent experimental splicing outcomes from minigene/RT-PCR papers.

Primary source: Fadaie et al., Hum Mutat 2019 (PMID 31397521, PMC6899986),
Tables 1-2: 19 ABCA4 variants tested by in vitro splice assay in HEK293T cells
(12 with splicing defects, 7 with no effect). Additional positive-only
experimental variants: USH2A c.1551-5T>G (PMID 41007806, PMC12467345, minigene
assay, aberrant splicing) and CEP290 c.2991+1655A>G (PMID 30114557,
PMC6092551, deep-intronic pseudoexon). Labels are experimental RNA outcomes,
not ClinVar P/LP labels.

Outputs:
  literature_experimental_v2_curated.csv
  literature_experimental_v2_scores.csv
  literature_experimental_v2_metrics.csv
  literature_experimental_v2_summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import requests

from .common_v2 import V2_CACHE, V2_RESULTS, api_key_present, load_json, save_csv, save_json

LIT_CACHE = V2_CACHE / "literature_experimental"
CLIN_XML = LIT_CACHE / "clinvar_xml"
for _p in (LIT_CACHE, CLIN_XML):
    _p.mkdir(parents=True, exist_ok=True)

# Curated experimental labels from PMC6899986 Tables 1-2 (PMID 31397521).
# 'altered' = splice defect observed; 'neutral' = r.= / no splice defect.
ABCA4_31397521 = [
    # Table 1 NCSS variants
    ("c.161G>A", "altered", "Exon 3 skipping; moderate effect", "Table 1"),
    ("c.1937+5G>A", "altered", "132-nt exon 13 deletion; severe", "Table 1"),
    ("c.2161-8G>A", "altered", "Exon 15 skipping; severe", "Table 1"),
    ("c.3608-7G>A", "neutral", "r.=; no splice defect", "Table 1"),
    ("c.4667G>A", "altered", "Exon 32 skipping; severe", "Table 1"),
    ("c.5018+5G>A", "altered", "Exon 35 skipping; severe", "Table 1"),
    ("c.5715-5T>G", "altered", "Exon 39/40 skipping; severe", "Table 1"),
    ("c.6147G>A", "altered", "Exon 44 skipping; severe", "Table 1"),
    ("c.6385A>G", "altered", "47-nt exon 46 deletion; severe", "Table 1"),
    # Table 2 near-exon and deep-intronic variants
    ("c.768+358C>T", "neutral", "r.=; no splice defect", "Table 2"),
    ("c.769-1778T>C", "neutral", "r.=; no splice defect", "Table 2"),
    ("c.1938-619A>G", "altered", "174-nt and 308-nt pseudoexons; severe", "Table 2"),
    ("c.2160+584A>G", "neutral", "r.=; no splice defect", "Table 2"),
    ("c.2919-826T>A", "altered", "133-nt pseudoexon; severe", "Table 2"),
    ("c.3050+370C>T", "altered", "205-nt pseudoexon; severe", "Table 2"),
    ("c.4352+61G>A", "altered", "57-nt exon 29 elongation; severe", "Table 2"),
    # Table typo prints c.4539+172>T; results text names c.4539+1729G>T.
    ("c.4539+1729G>T", "neutral", "r.=; no splice defect", "Table 2"),
    ("c.5461-1389C>A", "neutral", "r.=; no splice defect", "Table 2"),
    ("c.6148-471C>T", "neutral", "r.=; no splice defect", "Table 2"),
]


def _curated() -> pd.DataFrame:
    rows = []
    for tok, outcome, detail, table in ABCA4_31397521:
        rows.append({
            "gene": "ABCA4", "transcript": "NM_000350.3", "hgvs_c": tok,
            "experimental_outcome": outcome, "y": 1 if outcome == "altered" else 0,
            "outcome_detail": detail, "source_pmid": "31397521", "source_pmcid": "PMC6899986",
            "source_table": table, "assay": "in vitro splice assay in HEK293T cells; RT-PCR/Sanger",
            "series": "ABCA4_Fadaie2019_19",
        })
    rows.append({
        "gene": "USH2A", "transcript": "NM_206933.4", "hgvs_c": "c.1551-5T>G",
        "experimental_outcome": "altered", "y": 1,
        "outcome_detail": "Minigene assay showed aberrant splicing (exon skipping/cryptic splice site); all 7 tested variants were aberrant",
        "source_pmid": "41007806", "source_pmcid": "PMC12467345", "source_table": "Table 2",
        "assay": "minigene splicing assay; RT-PCR", "series": "USH2A_minigene_positive_only",
    })
    rows.append({
        "gene": "CEP290", "transcript": "NM_025114.4", "hgvs_c": "c.2991+1655A>G",
        "experimental_outcome": "altered", "y": 1,
        "outcome_detail": "Deep-intronic variant creates a cryptic splice donor and inserts a 128-bp pseudoexon; experimental splicing defect",
        "source_pmid": "30114557", "source_pmcid": "PMC6092551", "source_table": "abstract/text",
        "assay": "patient cells/iPSC retinal organoids; RT-PCR; ASO correction", "series": "CEP290_positive_only",
    })
    return pd.DataFrame(rows)


def _parse_clinvar_xml(text: str, token: str) -> dict[str, Any] | None:
    try:
        root = ET.fromstring(text)
    except Exception:
        return None
    va = root.find(".//VariationArchive")
    vname = va.attrib.get("VariationName", "") if va is not None else ""
    title = vname or (root.findtext(".//Title") or "")
    # Find the variation-level SequenceLocation with positionVCF.
    for sl in root.iter("SequenceLocation"):
        if sl.attrib.get("Assembly") == "GRCh38" and sl.attrib.get("positionVCF"):
            return {
                "chrom": "chr" + str(sl.attrib.get("Chr", "")),
                "pos": int(sl.attrib["positionVCF"]),
                "ref": str(sl.attrib.get("referenceAlleleVCF", "")).upper(),
                "alt": str(sl.attrib.get("alternateAlleleVCF", "")).upper(),
                "clinvar_title": title,
            }
    return None


def _lookup_missing(row: pd.Series) -> dict[str, Any]:
    gene = str(row["gene"]); token = str(row["hgvs_c"])
    # First try local v2 noncoding ClinVar table with exact title token.
    local_path = V2_RESULTS / "clinvar_v2_all_noncoding.csv"
    if local_path.exists():
        clin = pd.read_csv(local_path, low_memory=False)
        m = clin[clin["gene"].astype(str) == gene]
        m = m[m["title"].astype(str).str.contains(token.split(">")[0] if ">" in token else token, regex=False)]
        m = m[m["title"].astype(str).str.contains(token, regex=False)]
        if len(m):
            r = m.iloc[0]
            pos = int(r["affected_start"])
            ref = str(r["ref"]).upper(); alt = str(r["alt"]).upper()
            return {"chrom": str(r["chrom"]), "pos": pos, "ref": ref, "alt": alt, "clinvar_title": str(r["title"])}
    # NCBI ClinVar exact-token search + VCV XML.
    term = f'{gene}[gene] AND "{token}"'
    try:
        r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                         params={"db": "clinvar", "term": term, "retmode": "json", "retmax": 5},
                         timeout=30, headers={"User-Agent": "Freebuff-Research-v2/1.0"})
        ids = r.json().get("esearchresult", {}).get("idlist", [])
    except Exception as exc:
        return {"lookup_error": f"esearch: {type(exc).__name__}: {exc}"}
    time.sleep(0.35)
    for uid in ids:
        cache_path = CLIN_XML / f"{uid}.xml"
        txt = None
        if cache_path.exists():
            try:
                txt = cache_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                txt = None
        if txt is None:
            try:
                x = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                                 params={"db": "clinvar", "id": uid, "is_variationid": 1, "rettype": "vcv", "retmode": "xml"},
                                 timeout=45, headers={"User-Agent": "Freebuff-Research-v2/1.0"})
                txt = x.text
                cache_path.write_text(txt, encoding="utf-8")
            except Exception as exc:
                continue
            time.sleep(0.35)
        parsed = _parse_clinvar_xml(txt, token)
        if parsed and parsed.get("ref") and parsed.get("alt"):
            # XML escapes '>' as &gt;; compare against the parsed title after unescaping.
            if token in str(parsed.get("clinvar_title", "")) or token.split(">")[0] in str(parsed.get("clinvar_title", "")):
                return parsed
    return {"lookup_error": f"not found in ClinVar for {gene} {token}"}


def _lookup_vep_hgvs(row: pd.Series) -> dict[str, Any]:
    """Map an HGVS cDNA token to GRCh38 using Ensembl VEP HGVS (fallback)."""
    transcript = str(row.get("transcript", ""))
    token = str(row["hgvs_c"])
    hgvs = f"{transcript}:{token}"
    cache_path = LIT_CACHE / "hgvs" / (hgvs.replace(":", "_").replace(">", "_").replace("+", "p") + ".json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data = load_json(cache_path)
    if data is None:
        try:
            url = "https://rest.ensembl.org/vep/human/hgvs/" + requests.utils.quote(hgvs, safe=":>+_-")
            r = requests.get(url, params={"SpliceAI": 1}, timeout=60,
                             headers={"Accept": "application/json", "User-Agent": "Freebuff-Research-v2/1.0"})
            if r.status_code != 200:
                return {"lookup_error": f"VEP HGVS HTTP {r.status_code}"}
            data = r.json()
            cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as exc:
            return {"lookup_error": f"VEP HGVS: {type(exc).__name__}: {exc}"}
    if not isinstance(data, list) or not data:
        return {"lookup_error": f"VEP HGVS no record for {hgvs}"}
    rec = data[0]
    allele = str(rec.get("allele_string", ""))
    if "/" not in allele:
        return {"lookup_error": f"VEP HGVS allele_string missing for {hgvs}"}
    ref, alt = allele.split("/", 1)
    strand = int(rec.get("strand", 1) or 1)
    if strand == -1:
        comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
        ref = comp.get(ref.upper(), ref.upper())
        alt = comp.get(alt.upper(), alt.upper())
    return {
        "chrom": "chr" + str(rec.get("seq_region_name", "")),
        "pos": int(rec.get("start")),
        "ref": ref.upper(),
        "alt": alt.upper(),
        "clinvar_title": f"VEP_HGVS:{hgvs}",
    }


def build_curated() -> pd.DataFrame:
    df = _curated()
    maps = []
    for _, r in df.iterrows():
        m = _lookup_missing(r)
        if m.get("lookup_error") and str(r.get("transcript", "")):
            v = _lookup_vep_hgvs(r)
            if v.get("ref") and v.get("alt"):
                m = v
        maps.append(m)
    mapdf = pd.DataFrame(maps)
    out = pd.concat([df.reset_index(drop=True), mapdf.reset_index(drop=True)], axis=1)
    out["variant_id"] = out["chrom"].astype(str) + ":" + out["pos"].astype(str) + ":" + out["ref"].astype(str) + ">" + out["alt"].astype(str)
    out["variant_key"] = out["chrom"].astype(str).str.replace("chr", "", regex=False) + "_" + out["pos"].astype(str) + "_" + out["ref"].astype(str) + "_" + out["alt"].astype(str)
    out["domain_id"] = out["gene"].map(lambda g: "domain1" if g in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2")
    out["pos"] = pd.to_numeric(out["pos"], errors="coerce")
    save_csv(V2_RESULTS / "literature_experimental_v2_curated.csv", out)
    print("curated", len(out), "mapped", int(out["pos"].notna().sum()), "labels", out["experimental_outcome"].value_counts().to_dict(), flush=True)
    if "lookup_error" in out.columns and out["lookup_error"].notna().any():
        print(out[out["lookup_error"].notna()][["gene", "hgvs_c", "lookup_error"]].to_string(index=False), flush=True)
    return out


def score_all(workers: int = 2) -> pd.DataFrame:
    from .external_v2 import apply_pangolin_cache, avi_lookup_annotate, _pangolin_one, vep_annotate
    from .ag2_v2 import score_table

    cur = pd.read_csv(V2_RESULTS / "literature_experimental_v2_curated.csv", low_memory=False)
    cur = cur[cur["pos"].notna()].copy()
    cur["pos"] = cur["pos"].astype(int)
    cur["ref"] = cur["ref"].astype(str).str.upper()
    cur["alt"] = cur["alt"].astype(str).str.upper()
    # External: VEP SpliceAI/CADD, Broad AVI lookup, Pangolin.
    out = vep_annotate(cur, gene_col="gene")
    out = avi_lookup_annotate(out, workers=2)
    out = apply_pangolin_cache(out)
    missing = out[out["pangolin_max"].isna()].copy()
    print(f"[lit] Pangolin cached {int(out['pangolin_max'].notna().sum())}/{len(out)}; querying {len(missing)}", flush=True)
    if len(missing):
        import concurrent.futures as cf
        recs = missing.to_dict("records")
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_pangolin_one, recs))
        ann = pd.DataFrame(res)
        if len(ann):
            ann = ann.drop_duplicates("variant_key")
            out = out.merge(ann[["variant_key", "pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"]],
                            on="variant_key", how="left", suffixes=("", "_new"))
            for c in ["pangolin_max", "pangolin_gain", "pangolin_loss"]:
                cn = f"{c}_new"
                if cn in out.columns:
                    out[c] = pd.to_numeric(out[c], errors="coerce").combine_first(pd.to_numeric(out[cn], errors="coerce"))
                    out = out.drop(columns=[cn])
            if "pangolin_error_new" in out.columns:
                out["pangolin_error"] = out.get("pangolin_error").fillna(out["pangolin_error_new"])
                out = out.drop(columns=["pangolin_error_new"])
    out = apply_pangolin_cache(out)
    save_csv(V2_RESULTS / "literature_experimental_v2_external.csv", out)
    # Live AG2: disease (retina for these genes) + hepatocyte.
    if api_key_present():
        ag = score_table(out, extra_conditions=True, workers=4)
        ag = ag.drop_duplicates(subset=["variant_key", "condition"], keep="last")
        save_csv(V2_RESULTS / "literature_experimental_v2_ag2_summary.csv", ag)
        ag["is_hep"] = ag["condition"].astype(str) == "CL:0000182"
        rows = []
        for vk, g in ag.groupby("variant_key", dropna=False):
            rec: dict[str, Any] = {"variant_key": vk}
            for c in ["gene", "chrom", "pos", "ref", "alt"]:
                if c in g.columns and g[c].notna().any():
                    rec[c] = g[c].dropna().iloc[0]
            for prefix, sub in [("disease", g[~g["is_hep"]]), ("hepatocyte", g[g["is_hep"]])]:
                if len(sub):
                    r = sub.iloc[0]
                    for c in ["splice_max_abs", "splice_junction_abs", "splice_usage_abs", "splice_site_abs",
                              "rna_lfc_abs", "any_track_max_abs", "ag2_error"]:
                        if c in sub.columns:
                            rec[f"ag2_{prefix}_{c}"] = r.get(c)
            rows.append(rec)
        pivot = pd.DataFrame(rows)
        out = out.merge(pivot.drop(columns=[c for c in pivot.columns if c in out.columns and c != "variant_key"], errors="ignore"),
                        on="variant_key", how="left")
        save_csv(V2_RESULTS / "literature_experimental_v2_scores.csv", out)
    else:
        save_csv(V2_RESULTS / "literature_experimental_v2_scores.csv", out)
    return out


def _eval(name: str, sub: pd.DataFrame, col: str, set_name: str) -> dict[str, Any]:
    from .calibration_v2 import fast_ap, fast_auc
    from .full_deep_intronic_v2 import _metrics_fpr

    rec: dict[str, Any] = {"analysis_set": set_name, "predictor": name, "column": col,
                           "n_total": int(len(sub)), "n_scored": 0, "n_pos": 0, "n_neg": 0,
                           "auroc": None, "pr_auc": None, "recall_top_npos": None,
                           "fpr_top_npos": None, "precision_top_npos": None,
                           "fpr_at_80pct_sensitivity": None, "fpr_at_90pct_sensitivity": None,
                           "fpr_at_95pct_sensitivity": None, "median_pos": None, "median_neg": None}
    if col not in sub.columns:
        return rec
    s = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=float)
    y = sub["y"].to_numpy(dtype=int)
    mask = np.isfinite(s) & np.isfinite(y)
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
        rec["n_scored"] = int(mask.sum())
        return rec
    yy, ss = y[mask], s[mask]
    npos = int(yy.sum()); nneg = int(len(yy) - npos)
    rec.update({"n_scored": int(mask.sum()), "n_pos": npos, "n_neg": nneg})
    rec["auroc"] = float(fast_auc(yy, ss))
    rec["pr_auc"] = float(fast_ap(yy, ss))
    order = np.argsort(-ss, kind="mergesort"); ysort = yy[order]
    k = min(npos, len(ysort)); top = ysort[:k]
    rec["recall_top_npos"] = float(top.sum() / npos) if npos else None
    rec["precision_top_npos"] = float(top.sum() / k) if k else None
    rec["fpr_top_npos"] = float((1 - top).sum() / nneg) if nneg else None
    rec.update(_metrics_fpr(yy, ss))
    rec["median_pos"] = float(np.median(ss[yy == 1]))
    rec["median_neg"] = float(np.median(ss[yy == 0]))
    return rec


def analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    path = V2_RESULTS / "literature_experimental_v2_scores.csv"
    if not path.exists():
        path = V2_RESULTS / "literature_experimental_v2_external.csv"
    df = pd.read_csv(path, low_memory=False)
    if "ag2_disease_splice_max_abs" not in df.columns:
        # fall back to external-only file if needed.
        ext = pd.read_csv(V2_RESULTS / "literature_experimental_v2_external.csv", low_memory=False)
        df = ext
    predictors = [
        ("SpliceAI max delta", "spliceai_max"),
        ("Pangolin max", "pangolin_max"),
        ("Atlas AVI raw (Broad lookup)", "avi_raw_lookup"),
        ("Atlas AVI Phred (Broad lookup)", "avi_phred_lookup"),
        ("CADD v1.7 PHRED", "cadd_phred"),
        ("AG2 disease splice max", "ag2_disease_splice_max_abs"),
        ("AG2 hepatocyte splice max", "ag2_hepatocyte_splice_max_abs"),
        ("AG2 disease RNA |LFC|", "ag2_disease_rna_lfc_abs"),
        ("AG2 hepatocyte RNA |LFC|", "ag2_hepatocyte_rna_lfc_abs"),
    ]
    rows = []
    sets = {
        "ABCA4_minigene_balanced_n19": df[df["series"] == "ABCA4_Fadaie2019_19"].copy(),
        "all_curated_experimental_labeled": df[df["y"].notna()].copy(),
    }
    for sname, sub in sets.items():
        for name, col in predictors:
            if col in sub.columns and pd.to_numeric(sub[col], errors="coerce").notna().sum() > 0:
                rows.append(_eval(name, sub, col, sname))
    metrics = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "literature_experimental_v2_metrics.csv", metrics)
    cur = pd.read_csv(V2_RESULTS / "literature_experimental_v2_curated.csv", low_memory=False)
    summary = {
        "n_curated_rows": int(len(cur)),
        "n_mapped_variants": int(cur["pos"].notna().sum()),
        "series_counts": cur["series"].value_counts().to_dict(),
        "outcome_counts": cur["experimental_outcome"].value_counts().to_dict(),
        "sources": cur[["gene", "hgvs_c", "experimental_outcome", "source_pmid", "source_pmcid", "source_table"]].to_dict("records"),
        "coverage": {
            "spliceai": int(pd.to_numeric(df.get("spliceai_max"), errors="coerce").notna().sum()),
            "pangolin": int(pd.to_numeric(df.get("pangolin_max"), errors="coerce").notna().sum()),
            "atlas_avi_lookup": int(pd.to_numeric(df.get("avi_raw_lookup"), errors="coerce").notna().sum()),
            "ag2": int(pd.to_numeric(df.get("ag2_disease_splice_max_abs"), errors="coerce").notna().sum()),
        },
        "metrics_note": (
            "Primary experimental discrimination uses the balanced ABCA4 19-variant in vitro splice-assay series (12 splicing-defect, 7 neutral; PMID 31397521). "
            "Additional USH2A/CEP290 variants are positive-only and are included only in the all-curated secondary summary, so their AUROC is not independent of gene/class composition."
        ),
        "metrics": metrics.to_dict("records") if len(metrics) else [],
        "n_negative_in_literature_search": {
            "RYR2": 0,
            "notes": "No eligible RYR2 minigene/RT-PCR variant-level splicing series was found; RYR2 literature hits were RYR1/RBM20/other genes. LMNA/MYBPC3 paper PMID 28679633 reports 13 LMNA and 35 MYBPC3 splice-altering variants but variant-level tables were not available in the PMC XML; not curated here.",
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json(V2_RESULTS / "literature_experimental_v2_summary.json", summary)
    print(json.dumps(summary, indent=2, default=str)[:6000], flush=True)
    return metrics, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.build:
        build_curated()
    if args.score:
        score_all(workers=args.workers)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
