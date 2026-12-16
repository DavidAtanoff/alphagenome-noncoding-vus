"""Out-of-panel ClinGen expert-panel noncoding SNV validation.

Uses the cached ClinVar ESummary records for related cardiomyopathy/retinal
VCEP genes (not in the 12-gene calibration panel), fetches VCV XML for
noncoding/splice/UTR candidates, extracts GRCh38 alleles and ACMG evidence
codes (including PP3/BP4 mentions), scores external predictors where feasible,
and reports AUROC/PR-AUC/recall/FPR honestly, including partial coverage.

Outputs (results/v2/):
  expanded_expert_panel_v2_cohort.csv
  expanded_expert_panel_v2_external.csv
  expanded_expert_panel_v2_scored.csv
  expanded_expert_panel_v2_metrics.csv
  expanded_expert_panel_v2_summary.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .common_v2 import V2_CACHE, V2_RESULTS, load_json, save_csv, save_json

RAW_SUMMARY = V2_CACHE / "expanded_expert_panel_summary_raw.csv"
XML_DIR = V2_CACHE / "clinvar_xml"
CACHE_DIR = V2_CACHE / "expanded_expert_panel"
for _p in (XML_DIR, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)

GENES = ["MYL2", "MYL3", "TNNI3", "TNNT2", "TPM1", "ACTC1",
         "RPE65", "RPGR", "GUCY2D", "AIPL1", "RS1"]
CODING_TERMS = ["missense", "frameshift", "nonsense", "synonymous", "inframe",
                "initiator", "stop"]
NONCODING_TERMS = ["intron", "splice", "UTR", "regulatory"]
ACMG_RE = re.compile(
    r"(?<![A-Z0-9])(PVS1|PS[1-4]|PM[1-6]|PP[1-5]|BA1|BS[1-4]|BP[1-6])"
    r"(?:_(?:VeryStrong|Strong|Moderate|Supporting|[A-Za-z]+))?(?![A-Z0-9])"
)
PP3_BP4_RE = re.compile(r"(?<![A-Z0-9])(PP3|BP4)(?![0-9])")


def _acmg_codes(text: str) -> set[str]:
    return {m.group(1).upper() for m in ACMG_RE.finditer(text.upper())}


def _norm_class(desc: str) -> str:
    d = (desc or "").strip().lower()
    if d in {"pathogenic", "likely pathogenic"}:
        return "PLP"
    if d in {"benign", "likely benign"}:
        return "BLB"
    if d == "uncertain significance":
        return "VUS"
    return "OTHER"


def _select_candidates() -> pd.DataFrame:
    raw = pd.read_csv(RAW_SUMMARY, low_memory=False)
    raw["molecular_consequence"] = raw.get("molecular_consequence", "").fillna("").astype(str)
    raw["title"] = raw.get("title", "").fillna("").astype(str)
    noncoding = raw[
        ~raw["molecular_consequence"].str.contains("|".join(CODING_TERMS), case=False, na=False)
        & raw["molecular_consequence"].str.contains("|".join(NONCODING_TERMS), case=False, na=False)
    ].copy().reset_index(drop=True)
    return noncoding


def _fetch_xml(uid: str, session: requests.Session) -> tuple[Path, str]:
    p = XML_DIR / f"{uid}.xml"
    if p.exists() and p.stat().st_size > 100:
        return p, ""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {"db": "clinvar", "id": str(uid), "is_variationid": 1,
              "rettype": "vcv", "retmode": "xml"}
    last = ""
    for attempt in range(4):
        try:
            r = session.get(url, params=params, timeout=90)
            if r.status_code == 200 and len(r.text) > 100 and "<ClinVarResult-Set" in r.text:
                p.write_text(r.text, encoding="utf-8")
                time.sleep(0.36)
                return p, ""
            last = f"HTTP {r.status_code} len={len(r.text)}"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5 * (attempt + 1))
    return p, last[:200]


def _parse_xml(p: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not p.exists() or p.stat().st_size == 0:
        return {"xml_error": "missing_xml"}
    try:
        root = ET.fromstring(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"xml_error": f"parse_error: {type(exc).__name__}: {exc}"[:200]}
    va = root.find("VariationArchive")
    if va is None:
        return {"xml_error": "no_VariationArchive"}
    out.update({
        "variation_id_xml": va.attrib.get("VariationID", ""),
        "variation_name_xml": va.attrib.get("VariationName", ""),
        "variation_type_xml": va.attrib.get("VariationType", ""),
        "vcv_accession": va.attrib.get("Accession", ""),
        "vcv_version": va.attrib.get("Version", ""),
        "record_status": (va.findtext("RecordStatus") or "").strip(),
        "date_last_updated_xml": va.attrib.get("DateLastUpdated", ""),
        "most_recent_submission_xml": va.attrib.get("MostRecentSubmission", ""),
        "number_of_submissions_xml": va.attrib.get("NumberOfSubmissions", ""),
    })
    cr = va.find("ClassifiedRecord")
    if cr is None:
        out["xml_error"] = "no_ClassifiedRecord"
        return out
    sa = cr.find("SimpleAllele")
    if sa is not None:
        out["allele_id"] = sa.attrib.get("AlleleID", "")
        out["simple_allele_type"] = (sa.findtext("VariantType") or "").strip()
        out["canonical_spdi"] = (sa.findtext("CanonicalSPDI") or "").strip()
        names = [x.text.strip() for x in sa.findall("Name") if x.text]
        out["simple_allele_name"] = names[0] if names else ""
        # Gene symbol(s) in XML.
        gl = sa.find("GeneList")
        if gl is not None:
            gs = []
            for g in gl.findall("Gene"):
                sym = g.attrib.get("Symbol") or (g.findtext("Symbol") or "")
                if sym:
                    gs.append(sym)
            out["genes_xml"] = ";".join(gs)
        # GRCh38 current SequenceLocation with VCF alleles.
        locs = []
        loc = sa.find("Location")
        if loc is not None:
            locs = list(loc.findall("SequenceLocation"))
        if not locs:
            locs = list(sa.iter("SequenceLocation"))
        chosen = None
        for sl in locs:
            if sl.attrib.get("Assembly") == "GRCh38" and sl.attrib.get("AssemblyStatus") == "current" and sl.attrib.get("positionVCF"):
                chosen = sl
                break
        if chosen is None:
            for sl in locs:
                if sl.attrib.get("positionVCF"):
                    chosen = sl
                    break
        if chosen is not None:
            out.update({
                "chrom_xml": chosen.attrib.get("Chr", ""),
                "pos_xml": chosen.attrib.get("positionVCF", ""),
                "ref_xml": chosen.attrib.get("referenceAlleleVCF", ""),
                "alt_xml": chosen.attrib.get("alternateAlleleVCF", ""),
                "location_assembly": chosen.attrib.get("Assembly", ""),
                "location_start": chosen.attrib.get("start", ""),
                "location_stop": chosen.attrib.get("stop", ""),
                "location_strand": chosen.attrib.get("Strand", ""),
            })
        else:
            out.update({"chrom_xml": "", "pos_xml": "", "ref_xml": "", "alt_xml": "",
                        "location_assembly": "", "location_start": "", "location_stop": "", "location_strand": ""})
    cls = cr.find("Classifications")
    if cls is not None:
        gc = cls.find("GermlineClassification")
        if gc is not None:
            out["germline_classification"] = (gc.findtext("Description") or "").strip()
            out["review_status"] = (gc.findtext("ReviewStatus") or "").strip()
            out["date_last_evaluated"] = gc.attrib.get("DateLastEvaluated", "")
            out["gc_submissions"] = gc.attrib.get("NumberOfSubmissions", "")
            out["gc_submitters"] = gc.attrib.get("NumberOfSubmitters", "")
    # Submission-level classifications and comments/attributes.
    all_texts: list[str] = []
    ep_texts: list[str] = []
    n_ca = 0
    n_ca_criteria = 0
    n_ca_pp3bp4 = 0
    n_ep = 0
    ep_codes: set[str] = set()
    all_codes: set[str] = set()
    ca_rows = []
    for ca in root.iter("ClinicalAssertion"):
        n_ca += 1
        c = ca.find("Classification")
        rev = (c.findtext("ReviewStatus") if c is not None else "") or ""
        desc = (c.findtext("GermlineClassification") if c is not None else "") or ""
        texts = []
        for el in ca.iter():
            if el.text and el.text.strip():
                texts.append(el.text.strip())
            for v in el.attrib.values():
                if isinstance(v, str) and v.strip():
                    texts.append(v.strip())
        joined = " ".join(texts)
        codes = _acmg_codes(joined)
        pp3bp4 = bool(PP3_BP4_RE.search(joined.upper()))
        all_texts.append(joined)
        all_codes |= codes
        if codes:
            n_ca_criteria += 1
        if pp3bp4:
            n_ca_pp3bp4 += 1
        is_ep = "expert panel" in rev.lower()
        if is_ep:
            n_ep += 1
            ep_texts.append(joined)
            ep_codes |= codes
        ca_rows.append({"review_status": rev, "classification": desc,
                        "is_expert_panel": is_ep, "has_criteria": bool(codes),
                        "has_pp3_bp4": pp3bp4,
                        "comments": " || ".join(x for x in texts if len(x) > 20)[:2000]})
    # Also aggregate-level comments/attributes (outside CA), e.g. expert panel explanation.
    agg_texts = []
    for tag in ("Comment", "Explanation"):
        for el in root.iter(tag):
            if el.text and el.text.strip():
                agg_texts.append(el.text.strip())
    agg_joined = " ".join(agg_texts)
    agg_codes = _acmg_codes(agg_joined)
    agg_pp3bp4 = bool(PP3_BP4_RE.search(agg_joined.upper()))
    ep_joined = " ".join(ep_texts)
    ep_all_joined = ep_joined + " " + " ".join(
        x for x in agg_texts if "expert panel" in agg_joined.lower()
    ) if ep_texts else ep_joined
    out.update({
        "n_clinical_assertions": n_ca,
        "n_assertions_with_criteria": n_ca_criteria,
        "n_assertions_with_pp3_bp4": n_ca_pp3bp4,
        "n_expert_panel_assertions": n_ep,
        "any_assertion_criteria_mentioned": bool(all_codes),
        "any_assertion_pp3_bp4_mentioned": any("PP3" in _acmg_codes(t) or "BP4" in _acmg_codes(t) or PP3_BP4_RE.search(t.upper()) for t in all_texts),
        "expert_panel_comment_criteria_mentioned": bool(ep_codes),
        "expert_panel_comment_pp3_bp4_mentioned": any(PP3_BP4_RE.search(t.upper()) for t in ep_texts),
        "aggregate_comment_pp3_bp4_mentioned": agg_pp3bp4,
        "acmg_codes_all": ";".join(sorted(all_codes)),
        "acmg_codes_expert_panel_comments": ";".join(sorted(ep_codes)),
        "n_xml_comments": int(len(agg_texts)),
        "xml_error": "",
    })
    # Store a compact assertion summary in a sidecar cache, not a huge column in cohort.
    try:
        save_json(CACHE_DIR / f"uid_{p.stem}_assertions.json",
                  {"uid": p.stem, "assertions": ca_rows})
    except Exception:
        pass
    return out


def fetch_xml_and_build(limit: int | None = None) -> pd.DataFrame:
    cand = _select_candidates()
    if limit is not None:
        cand = cand.head(int(limit)).copy()
    session = requests.Session()
    session.headers.update({"User-Agent": "Freebuff-Research-v2/1.0", "Accept": "application/xml"})
    t0 = time.time()
    rows = []
    for i, r in cand.iterrows():
        uid = str(r["uid"])
        p, err = _fetch_xml(uid, session)
        rec = r.to_dict()
        if err:
            rec["xml_fetch_error"] = err
        parsed = _parse_xml(p)
        rec.update(parsed)
        rows.append(rec)
        if (i + 1) % 20 == 0 or i == len(cand) - 1:
            print(f"[expert-xml] {i + 1}/{len(cand)} fetched in {time.time() - t0:.1f}s", flush=True)
    out = pd.DataFrame(rows)
    # Keep only noncoding SNVs for scoring; retain all with clear flags in cohort table.
    out["is_noncoding_candidate"] = True
    out["is_snv_xml"] = (
        out.get("variation_type_xml", pd.Series("", index=out.index)).astype(str).str.lower().eq("single nucleotide variant")
        | out.get("simple_allele_type", pd.Series("", index=out.index)).astype(str).str.lower().eq("single nucleotide variant")
    )
    out["ref_xml"] = out.get("ref_xml", "").astype(str).str.upper()
    out["alt_xml"] = out.get("alt_xml", "").astype(str).str.upper()
    out["is_snv_alleles"] = out["ref_xml"].str.len().eq(1) & out["alt_xml"].str.len().eq(1)
    out["is_keep_snv"] = out["is_noncoding_candidate"] & out["is_snv_xml"] & out["is_snv_alleles"] & out["pos_xml"].astype(str).str.len().gt(0)
    out["clinvar_class_parsed"] = out.get("germline_classification", out.get("clinvar_class", "")).map(_norm_class)
    # Ensure a consistent gene column.
    out["gene"] = out.get("gene_query", "").astype(str)
    out["chrom"] = out.get("chrom_xml", "").astype(str)
    out["pos"] = pd.to_numeric(out.get("pos_xml", ""), errors="coerce")
    out["ref"] = out["ref_xml"]
    out["alt"] = out["alt_xml"]
    out["variant_key"] = np.where(
        out["pos"].notna(),
        out["chrom"].astype(str).str.replace("chr", "", regex=False) + "_" + out["pos"].fillna(-1).astype(int).astype(str) + "_" + out["ref"].astype(str) + "_" + out["alt"].astype(str),
        "",
    )
    out["variant_id"] = np.where(
        out["pos"].notna(),
        out["chrom"].astype(str) + ":" + out["pos"].fillna(-1).astype(int).astype(str) + ":" + out["ref"].astype(str) + ">" + out["alt"].astype(str),
        "",
    )
    # Overlap with 12-gene calibration set.
    cal_keys = set()
    try:
        cal = pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv", low_memory=False)
        cal_keys = set((cal["chrom"].astype(str).str.replace("chr", "", regex=False) + "_" + pd.to_numeric(cal["affected_start"], errors="coerce").fillna(-1).astype(int).astype(str) + "_" + cal["ref"].astype(str).str.upper() + "_" + cal["alt"].astype(str).str.upper()))
    except Exception:
        pass
    out["in_12gene_calibration"] = out["variant_key"].isin(cal_keys)
    save_csv(V2_RESULTS / "expanded_expert_panel_v2_cohort.csv", out)
    return out


def score_external(run_pangolin: bool = True, vep_limit: int | None = None) -> pd.DataFrame:
    from .external_v2 import vep_annotate, avi_lookup_annotate, pangolin_annotate

    coh = pd.read_csv(V2_RESULTS / "expanded_expert_panel_v2_cohort.csv", low_memory=False)
    keep = coh[coh["is_keep_snv"] == True].copy().reset_index(drop=True)  # noqa: E712
    # Standardize fields for external_v2.
    keep["chrom"] = keep["chrom"].astype(str).str.replace("chr", "", regex=False)
    keep["pos"] = pd.to_numeric(keep["pos"], errors="coerce").astype(int)
    keep["ref"] = keep["ref"].astype(str).str.upper()
    keep["alt"] = keep["alt"].astype(str).str.upper()
    keep["gene"] = keep["gene"].astype(str)
    save_csv(CACHE_DIR / "scoring_input.csv", keep)
    print(f"[expert-ext] scoring {len(keep)} noncoding SNVs", flush=True)
    out = keep.copy()
    # VEP (SpliceAI + CADD). Ensembl can be slow; allow optional limit for debugging.
    vep_in = out if vep_limit is None else out.head(int(vep_limit)).copy()
    try:
        v = vep_annotate(vep_in)
        add_cols = [c for c in v.columns if c not in out.columns or c == "variant_key"]
        # Merge by variant_key avoiding duplicate columns.
        v_use = v[["variant_key"] + [c for c in ["spliceai_max", "spliceai_ag", "spliceai_al", "spliceai_dg", "spliceai_dl",
                                                 "spliceai_symbol", "cadd_raw", "cadd_phred", "vep_most_severe", "vep_error"] if c in v.columns]].copy()
        v_use = v_use.drop_duplicates("variant_key")
        out = out.drop(columns=[c for c in v_use.columns if c != "variant_key" and c in out.columns], errors="ignore")
        out = out.merge(v_use, on="variant_key", how="left")
        if vep_limit is not None and len(vep_in) < len(out):
            out.loc[~out["variant_key"].isin(v_use["variant_key"]), "vep_error"] = "vep_not_run_limit"
    except Exception as exc:
        print(f"[expert-ext] VEP failed: {exc}", flush=True)
        for c, val in [("spliceai_max", None), ("cadd_phred", None), ("vep_error", f"VEP_FAILED: {exc}"[:200])]:
            out[c] = val
    # Broad AVI lookup.
    try:
        av = avi_lookup_annotate(out, workers=4)
        av_use = av[["variant_key"] + [c for c in ["avi_raw_lookup", "avi_phred_lookup", "avi_lookup_error"] if c in av.columns]].drop_duplicates("variant_key")
        out = out.drop(columns=[c for c in av_use.columns if c != "variant_key" and c in out.columns], errors="ignore")
        out = out.merge(av_use, on="variant_key", how="left")
    except Exception as exc:
        print(f"[expert-ext] AVI failed: {exc}", flush=True)
        out["avi_raw_lookup"] = None; out["avi_phred_lookup"] = None; out["avi_lookup_error"] = str(exc)[:200]
    # Pangolin (public endpoint; may be rate-limited; report coverage honestly).
    if run_pangolin:
        try:
            pg = pangolin_annotate(out, workers=3)
            pg_use = pg[["variant_key"] + [c for c in ["pangolin_max", "pangolin_gain", "pangolin_loss", "pangolin_error"] if c in pg.columns]].drop_duplicates("variant_key")
            out = out.drop(columns=[c for c in pg_use.columns if c != "variant_key" and c in out.columns], errors="ignore")
            out = out.merge(pg_use, on="variant_key", how="left")
        except Exception as exc:
            print(f"[expert-ext] Pangolin failed: {exc}", flush=True)
            out["pangolin_max"] = None; out["pangolin_error"] = str(exc)[:200]
    else:
        # Preserve any already-cached Pangolin scores without new endpoint calls.
        try:
            from .external_v2 import apply_pangolin_cache
            out = apply_pangolin_cache(out)
            for c in ["pangolin_max", "pangolin_gain", "pangolin_loss"]:
                if c not in out.columns:
                    out[c] = None
            if "pangolin_error" not in out.columns:
                out["pangolin_error"] = ""
            out["pangolin_error"] = out["pangolin_error"].fillna("not_cached_or_rate_limited")
        except Exception as exc:
            print(f"[expert-ext] Pangolin cache apply failed: {exc}", flush=True)
            out["pangolin_max"] = None; out["pangolin_error"] = str(exc)[:200]
    save_csv(V2_RESULTS / "expanded_expert_panel_v2_external.csv", out)
    print("external coverage:",
          {c: int(pd.to_numeric(out.get(c), errors="coerce").notna().sum()) if c in out.columns else 0 for c in ["spliceai_max", "cadd_phred", "avi_raw_lookup", "avi_phred_lookup", "pangolin_max"]},
          flush=True)
    return out


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def _pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def _recall_fpr_at_topk(y: np.ndarray, s: np.ndarray, k: int) -> tuple[float, float, float]:
    npos = int(y.sum()); nneg = int((1 - y).sum())
    if k <= 0:
        return (0.0, 0.0, 0.0)
    order = np.argsort(-s, kind="mergesort")
    top = order[: min(k, len(s))]
    tp = int(y[top].sum()); fp = len(top) - tp
    return (tp / npos if npos else float("nan"), fp / nneg if nneg else float("nan"), tp / len(top) if top.size else float("nan"))


def _fpr_at_sensitivity(y: np.ndarray, s: np.ndarray, target: float) -> tuple[float, float]:
    npos = int(y.sum()); nneg = int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return (float("nan"), float("nan"))
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]; ss = s[order]
    tp = np.cumsum(ys)
    recall = tp / npos
    idx = int(np.argmax(recall >= target)) if np.any(recall >= target) else len(s) - 1
    fp = int((1 - ys[: idx + 1]).sum())
    return float(recall[idx]), float(fp / nneg)


def _bootstrap_auc(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 20261216) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        pi = rng.choice(pos, len(pos), replace=True)
        ni = rng.choice(neg, len(neg), replace=True)
        yy = np.concatenate([np.ones(len(pi)), np.zeros(len(ni))])
        ss = np.concatenate([s[pi], s[ni]])
        try:
            vals.append(float(roc_auc_score(yy, ss)))
        except Exception:
            pass
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def _bootstrap_ap(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 20261217) -> tuple[float, float]:
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        pi = rng.choice(pos, len(pos), replace=True)
        ni = rng.choice(neg, len(neg), replace=True)
        yy = np.concatenate([np.ones(len(pi)), np.zeros(len(ni))])
        ss = np.concatenate([s[pi], s[ni]])
        try:
            vals.append(float(average_precision_score(yy, ss)))
        except Exception:
            pass
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def analyze() -> tuple[pd.DataFrame, dict[str, Any]]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    coh = pd.read_csv(V2_RESULTS / "expanded_expert_panel_v2_cohort.csv", low_memory=False)
    ext_path = V2_RESULTS / "expanded_expert_panel_v2_external.csv"
    if ext_path.exists():
        ext = pd.read_csv(ext_path, low_memory=False)
        add_cols = [c for c in ext.columns if c not in coh.columns]
        base_cols = ["variant_key"] + add_cols
        if "variant_key" not in base_cols:
            base_cols = ["variant_key"] + [c for c in ext.columns if c not in coh.columns]
        # Merge all external annotation columns by variant_key; keep existing metadata.
        keep = [c for c in ext.columns if c not in coh.columns or c == "variant_key"]
        coh = coh.drop(columns=[c for c in keep if c != "variant_key" and c in coh.columns], errors="ignore")
        coh = coh.merge(ext[keep].drop_duplicates("variant_key"), on="variant_key", how="left")
    save_csv(V2_RESULTS / "expanded_expert_panel_v2_scored.csv", coh)

    # Labeled noncoding SNV set: PLP vs BLB only.
    lab = coh[(coh["is_keep_snv"] == True) & coh["clinvar_class_parsed"].isin(["PLP", "BLB"])].copy()  # noqa: E712
    y = (lab["clinvar_class_parsed"] == "PLP").astype(int).to_numpy()
    preds = [
        ("SpliceAI max delta", "spliceai_max"),
        ("Pangolin max", "pangolin_max"),
        ("Atlas AVI raw (Broad lookup)", "avi_raw_lookup"),
        ("Atlas AVI Phred (Broad lookup)", "avi_phred_lookup"),
        ("CADD v1.7 PHRED", "cadd_phred"),
    ]
    rows = []
    for name, col in preds:
        if col not in lab.columns:
            continue
        vals = pd.to_numeric(lab[col], errors="coerce")
        mask = vals.notna().to_numpy()
        n = int(mask.sum()); npos = int(y[mask].sum()) if n else 0; nneg = int(n - npos)
        rec: dict[str, Any] = {"predictor": name, "column": col, "n_scored": n, "n_plp": npos, "n_blb": nneg,
                               "auroc": None, "auroc_lo": None, "auroc_hi": None, "pr_auc": None,
                               "pr_lo": None, "pr_hi": None, "recall_top_npos": None, "fpr_top_npos": None,
                               "precision_top_npos": None, "recall_top_10pct": None, "fpr_top_10pct": None,
                               "fpr_at_80pct_sensitivity": None, "fpr_at_90pct_sensitivity": None,
                               "median_plp": None, "median_blb": None}
        if n >= 2 and len(np.unique(y[mask])) == 2:
            yv = y[mask]; sv = vals[mask].to_numpy(dtype=float)
            rec["auroc"] = float(roc_auc_score(yv, sv))
            rec["pr_auc"] = float(average_precision_score(yv, sv))
            rec["auroc_lo"], rec["auroc_hi"] = _bootstrap_auc(yv, sv)
            rec["pr_lo"], rec["pr_hi"] = _bootstrap_ap(yv, sv)
            k1 = max(1, npos)
            rec["recall_top_npos"], rec["fpr_top_npos"], rec["precision_top_npos"] = _recall_fpr_at_topk(yv, sv, k1)
            k2 = max(1, int(round(0.1 * n)))
            rec["recall_top_10pct"], rec["fpr_top_10pct"], _ = _recall_fpr_at_topk(yv, sv, k2)
            _, rec["fpr_at_80pct_sensitivity"] = _fpr_at_sensitivity(yv, sv, 0.80)
            _, rec["fpr_at_90pct_sensitivity"] = _fpr_at_sensitivity(yv, sv, 0.90)
            rec["median_plp"] = float(np.median(sv[yv == 1]))
            rec["median_blb"] = float(np.median(sv[yv == 0]))
        rows.append(rec)
    metrics = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "expanded_expert_panel_v2_metrics.csv", metrics)

    # Evidence-code summary for selected noncoding SNVs.
    keep = coh[coh["is_keep_snv"] == True]  # noqa: E712
    lab_all = keep[keep["clinvar_class_parsed"].isin(["PLP", "BLB"])]
    def _bool_sum(df: pd.DataFrame, col: str) -> int:
        if col not in df.columns:
            return 0
        return int(df[col].fillna(False).astype(bool).sum())
    evidence = {
        "n_keep_noncoding_snv": int(len(keep)),
        "n_keep_plp": int((keep["clinvar_class_parsed"] == "PLP").sum()),
        "n_keep_blb": int((keep["clinvar_class_parsed"] == "BLB").sum()),
        "n_keep_vus": int((keep["clinvar_class_parsed"] == "VUS").sum()),
        "n_keep_other_class": int((keep["clinvar_class_parsed"] == "OTHER").sum()),
        "n_assertions_with_criteria": int(pd.to_numeric(keep.get("n_assertions_with_criteria"), errors="coerce").fillna(0).sum()) if "n_assertions_with_criteria" in keep else 0,
        "n_assertions_with_pp3_bp4": int(pd.to_numeric(keep.get("n_assertions_with_pp3_bp4"), errors="coerce").fillna(0).sum()) if "n_assertions_with_pp3_bp4" in keep else 0,
        "n_variants_any_assertion_criteria": _bool_sum(keep, "any_assertion_criteria_mentioned"),
        "n_variants_any_assertion_pp3_bp4": _bool_sum(keep, "any_assertion_pp3_bp4_mentioned"),
        "n_variants_expert_panel_comment_criteria": _bool_sum(keep, "expert_panel_comment_criteria_mentioned"),
        "n_variants_expert_panel_comment_pp3_bp4": _bool_sum(keep, "expert_panel_comment_pp3_bp4_mentioned"),
        "n_variants_aggregate_comment_pp3_bp4": _bool_sum(keep, "aggregate_comment_pp3_bp4_mentioned"),
        "top_acmg_codes": {},
    }
    code_counts: dict[str, int] = {}
    for s in keep.get("acmg_codes_all", pd.Series(dtype=str)).fillna("").astype(str):
        for g in [x for x in s.split(";") if x]:
            code_counts[g] = code_counts.get(g, 0) + 1
    evidence["top_acmg_codes"] = dict(sorted(code_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    # Subset comparison: PLP vs BLB with any assertion criteria mentioned and without PP3/BP4.
    subset_rows = []
    if len(lab_all):
        for label, mask in [
            ("all_plp_vs_blb", pd.Series(True, index=lab_all.index)),
            ("criteria_mentioned_any_assertion", lab_all.get("any_assertion_criteria_mentioned", pd.Series(False, index=lab_all.index)).fillna(False).astype(bool)),
            ("criteria_mentioned_with_pp3_bp4", lab_all.get("any_assertion_criteria_mentioned", pd.Series(False, index=lab_all.index)).fillna(False).astype(bool) & lab_all.get("any_assertion_pp3_bp4_mentioned", pd.Series(False, index=lab_all.index)).fillna(False).astype(bool)),
            ("criteria_mentioned_without_pp3_bp4", lab_all.get("any_assertion_criteria_mentioned", pd.Series(False, index=lab_all.index)).fillna(False).astype(bool) & ~lab_all.get("any_assertion_pp3_bp4_mentioned", pd.Series(False, index=lab_all.index)).fillna(False).astype(bool)),
            ("expert_panel_comment_no_pp3_bp4", lab_all.get("expert_panel_comment_criteria_mentioned", pd.Series(False, index=lab_all.index)).fillna(False).astype(bool) & ~lab_all.get("expert_panel_comment_pp3_bp4_mentioned", pd.Series(False, index=lab_all.index)).fillna(False).astype(bool)),
        ]:
            sub = lab_all[mask]
            yy = (sub["clinvar_class_parsed"] == "PLP").astype(int).to_numpy()
            for name, col in preds:
                if col not in sub.columns:
                    continue
                vv = pd.to_numeric(sub[col], errors="coerce")
                mm = vv.notna().to_numpy()
                auc = None
                if mm.sum() >= 2 and len(np.unique(yy[mm])) == 2:
                    auc = float(roc_auc_score(yy[mm], vv[mm].to_numpy(dtype=float)))
                subset_rows.append({"subset": label, "predictor": name, "n": int(mm.sum()),
                                    "n_plp": int(yy[mm].sum()) if mm.sum() else 0,
                                    "n_blb": int(mm.sum() - yy[mm].sum()) if mm.sum() else 0, "auroc": auc})
    save_csv(V2_RESULTS / "expanded_expert_panel_v2_evidence_metrics.csv", pd.DataFrame(subset_rows))

    raw = pd.read_csv(RAW_SUMMARY, low_memory=False)
    summary = {
        "raw_expert_panel_records": int(len(raw)),
        "raw_genes": {g: int((raw["gene_query"] == g).sum()) for g in GENES},
        "n_noncoding_candidates": int(coh["is_noncoding_candidate"].sum()) if "is_noncoding_candidate" in coh else int(len(coh)),
        "n_xml_fetched": int(coh["xml_error"].fillna("").eq("").sum()) if "xml_error" in coh else 0,
        "n_xml_errors": int((coh.get("xml_error", pd.Series("", index=coh.index)).fillna("") != "").sum()),
        "n_keep_noncoding_snv": int(len(keep)),
        "keep_by_gene": keep["gene"].value_counts().to_dict() if len(keep) else {},
        "keep_class_counts": keep["clinvar_class_parsed"].value_counts().to_dict() if len(keep) else {},
        "n_in_12gene_calibration": int(keep["in_12gene_calibration"].fillna(False).astype(bool).sum()) if "in_12gene_calibration" in keep else 0,
        "external_coverage": {c: int(pd.to_numeric(coh.get(c), errors="coerce").notna().sum()) for c in ["spliceai_max", "cadd_phred", "avi_raw_lookup", "avi_phred_lookup", "pangolin_max"]},
        "labeled_plp_blb_n": int(len(lab)),
        "labeled_plp_n": int(y.sum()) if len(y) else 0,
        "labeled_blb_n": int((1 - y).sum()) if len(y) else 0,
        "evidence": evidence,
        "metrics": metrics.to_dict("records"),
        "evidence_subset_metrics": subset_rows,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "Out-of-panel ClinGen expert-panel genes selected from related cardiomyopathy/retinal VCEP genes not in the 12-gene calibration panel: MYL2, MYL3, TNNI3, TNNT2, TPM1, ACTC1, RPE65, RPGR, GUCY2D, AIPL1, RS1.",
            "Noncoding/splice/UTR candidates were selected from ClinVar molecular consequences, then filtered to single-nucleotide variants with GRCh38 VCF alleles parsed from VCV XML.",
            "SpliceAI/CADD rely on Ensembl VEP REST; Pangolin uses the public interactive endpoint with partial coverage if rate-limited; Atlas AVI is Broad precomputed lookup. All coverage is reported.",
            "AUROC/PR-AUC are expert-panel PLP vs BLB noncoding SNV label discrimination only; these labels are expert-curated but not independent of ClinVar and coding variants were excluded.",
            "PP3/BP4 mentions are extracted from free-text ClinVar submission comments/attributes; absence of an explicit code does not prove computational evidence was not used. Expert-panel narrative comments may not list individual ACMG codes.",
        ],
    }
    save_json(V2_RESULTS / "expanded_expert_panel_v2_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ["raw_expert_panel_records", "n_noncoding_candidates", "n_xml_fetched", "n_keep_noncoding_snv", "keep_class_counts", "n_in_12gene_calibration", "external_coverage", "labeled_plp_blb_n", "labeled_plp_n", "labeled_blb_n"]}, indent=2), flush=True)
    print(metrics[["predictor", "n_scored", "n_plp", "n_blb", "auroc", "pr_auc"]].to_string(index=False), flush=True)
    return metrics, summary


def build(limit: int | None = None) -> pd.DataFrame:
    return fetch_xml_and_build(limit=limit)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--no-pangolin", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--vep-limit", type=int, default=None)
    args = ap.parse_args()
    if args.build:
        build(limit=args.limit)
    if args.external:
        score_external(run_pangolin=not args.no_pangolin, vep_limit=args.vep_limit)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
