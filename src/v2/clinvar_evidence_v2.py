"""ClinVar submission evidence-code audit for PP3/BP4 circularity.

Fetches VCV XML for the primary rare calibration SNVs (n=209), extracts ACMG
criteria codes from ClinicalAssertion comments/attributes, and compares splice
predictor discrimination for variants classified with versus without explicit
PP3/BP4 computational-splicing criteria.

Outputs:
  results/v2/clinvar_evidence_v2_criteria.csv
  results/v2/clinvar_evidence_v2_subset_metrics.csv
  results/v2/clinvar_evidence_v2_summary.json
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

from .common_v2 import V2_CACHE, V2_RESULTS, save_csv, save_json

XML_DIR = V2_CACHE / "clinvar_xml"
XML_DIR.mkdir(parents=True, exist_ok=True)

CRITERIA_RE = re.compile(r"\b(?:PVS1|PS[1-4]|PM[1-6]|PP[1-5]|BA1|BS[1-4]|BP[1-6])\b")
PP3_BP4_RE = re.compile(r"\b(?:PP3|BP4)\b")
COMPUTATIONAL_NARRATIVE_RE = re.compile(
    r"in\s+silico|computational|predicted\s+to\s+(?:cause|affect|disrupt|alter).{0,40}splic|"
    r"splice\s+prediction|splice\s+site\s+prediction",
    re.IGNORECASE,
)


def _fetch_xml(uid: str, timeout: int = 60, retries: int = 4) -> tuple[str | None, str]:
    """Fetch and cache one ClinVar VCV XML. Returns (xml_text, error)."""
    p = XML_DIR / f"{uid}.xml"
    if p.exists() and p.stat().st_size > 100:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "<ClinVarResult-Set" in txt or "<VariationArchive" in txt:
                return txt, ""
        except Exception:
            pass
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {
        "db": "clinvar",
        "id": str(uid),
        "is_variationid": "1",
        "rettype": "vcv",
        "retmode": "xml",
    }
    last = ""
    for attempt in range(retries):
        try:
            r = requests.get(
                url, params=params, timeout=timeout,
                headers={"User-Agent": "Freebuff-Research-v2/1.0"},
            )
            if r.status_code == 200 and ("<ClinVarResult-Set" in r.text or "<VariationArchive" in r.text):
                p.write_text(r.text, encoding="utf-8")
                return r.text, ""
            last = f"HTTP {r.status_code} len={len(r.text)}"
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2.0 * (attempt + 1), 20.0))
                continue
            break
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(2.0 * (attempt + 1), 20.0))
    return None, last[:250]


def _texts(el: ET.Element) -> list[str]:
    out: list[str] = []
    for c in el.iter():
        if c.tag in ("Comment", "Attribute"):
            if c.text and c.text.strip():
                out.append(c.text.strip())
            for k, v in c.attrib.items():
                if k in ("Type", "Description", "Value") and v and str(v).strip():
                    out.append(str(v).strip())
    return out


def parse_vcv(xml_text: str) -> dict[str, Any]:
    """Parse assertion-level evidence codes from a ClinVar VCV XML."""
    out: dict[str, Any] = {
        "xml_parse_ok": False,
        "n_assertions": 0,
        "n_expert_panel_assertions": 0,
        "n_assertions_with_comment": 0,
        "n_assertions_with_criteria": 0,
        "n_assertions_with_pp3_bp4": 0,
        "n_assertions_with_computational_narrative": 0,
        "n_comment_texts": 0,
        "any_criteria_mentioned": False,
        "pp3_bp4_mentioned": False,
        "expert_panel_assertion": False,
        "expert_panel_pp3_bp4_mentioned": False,
        "expert_panel_criteria_mentioned": False,
        "expert_panel_computational_narrative": False,
        "computational_narrative_mentioned": False,
        "criteria_codes_found": "",
        "pp3_bp4_codes_found": "",
        "comment_snippets": "",
        "parse_error": "",
    }
    try:
        root = ET.fromstring(xml_text)
    except Exception as exc:
        out["parse_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out
    out["xml_parse_ok"] = True
    assertions = [e for e in root.iter() if e.tag == "ClinicalAssertion"]
    out["n_assertions"] = len(assertions)
    all_codes: set[str] = set()
    all_pp: set[str] = set()
    snippets: list[str] = []
    for a in assertions:
        review = ""
        for e in a.iter():
            if e.tag == "ReviewStatus" and e.text:
                review = e.text.strip()
                break
        is_expert = "expert panel" in review.lower()
        texts = _texts(a)
        # Include the assertion's own classification/description text too.
        for e in a.iter():
            if e.tag in ("Description", "Assertion", "Classification") and e.text and e.text.strip():
                texts.append(e.text.strip())
        joined = " || ".join(texts)
        codes = set(CRITERIA_RE.findall(joined))
        pp = set(PP3_BP4_RE.findall(joined))
        has_comment = any(e.tag == "Comment" and (e.text or "").strip() for e in a.iter())
        comp_narr = bool(COMPUTATIONAL_NARRATIVE_RE.search(joined))
        if is_expert:
            out["n_expert_panel_assertions"] += 1
            out["expert_panel_assertion"] = True
            if pp:
                out["expert_panel_pp3_bp4_mentioned"] = True
            if codes:
                out["expert_panel_criteria_mentioned"] = True
            if comp_narr:
                out["expert_panel_computational_narrative"] = True
        if has_comment:
            out["n_assertions_with_comment"] += 1
        if codes:
            out["n_assertions_with_criteria"] += 1
            all_codes |= codes
        if pp:
            out["n_assertions_with_pp3_bp4"] += 1
            all_pp |= pp
        if comp_narr:
            out["n_assertions_with_computational_narrative"] += 1
        if has_comment and len(snippets) < 3:
            for e in a.iter():
                if e.tag == "Comment" and (e.text or "").strip():
                    snippets.append(e.text.strip()[:300])
                    break
    out["n_comment_texts"] = sum(1 for e in root.iter() if e.tag == "Comment" and (e.text or "").strip())
    out["any_criteria_mentioned"] = bool(all_codes)
    out["pp3_bp4_mentioned"] = bool(all_pp)
    out["computational_narrative_mentioned"] = bool(
        out["n_assertions_with_computational_narrative"] > 0
    )
    out["criteria_codes_found"] = ";".join(sorted(all_codes))
    out["pp3_bp4_codes_found"] = ";".join(sorted(all_pp))
    out["comment_snippets"] = " || ".join(snippets)[:900]
    return out


def fetch_all(primary: pd.DataFrame, workers: int = 2) -> pd.DataFrame:
    """Fetch/parse XML for each primary variant; uses a small thread pool."""
    import concurrent.futures as cf

    recs = primary.to_dict("records")
    # De-duplicate by uid; keep first row metadata.
    by_uid: dict[str, dict[str, Any]] = {}
    for r in recs:
        uid = str(r.get("clinvar_uid", "")).strip()
        if not uid or uid in by_uid:
            continue
        by_uid[uid] = r
    uids = list(by_uid.keys())
    print(f"[evidence] fetching {len(uids)} unique VCV XMLs", flush=True)

    def one(uid: str) -> dict[str, Any]:
        txt, err = _fetch_xml(uid)
        if txt is None:
            return {"clinvar_uid": uid, "xml_fetch_error": err, "xml_parse_ok": False}
        parsed = parse_vcv(txt)
        parsed["clinvar_uid"] = uid
        parsed["xml_fetch_error"] = ""
        return parsed

    rows: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(one, uid): uid for uid in uids}
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            try:
                rows.append(fut.result())
            except Exception as exc:
                rows.append({"clinvar_uid": futs[fut], "xml_fetch_error": f"{type(exc).__name__}: {exc}"[:200], "xml_parse_ok": False})
            if i % 20 == 0 or i == len(uids):
                print(f"[evidence] {i}/{len(uids)}", flush=True)
            time.sleep(0.35)
    parsed_df = pd.DataFrame(rows)
    # Join back to all primary rows by uid (preserve duplicates if any).
    primary = primary.copy()
    primary["clinvar_uid"] = primary["clinvar_uid"].astype(str)
    out = primary.merge(parsed_df, on="clinvar_uid", how="left", suffixes=("", "_xml"))
    return out


def _auroc(y: np.ndarray, x: np.ndarray) -> float | None:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, x))
    except Exception:
        return None


def _pr_auc(y: np.ndarray, x: np.ndarray) -> float | None:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(y, x))
    except Exception:
        return None


def analyze(criteria: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    merged = pd.read_csv(V2_RESULTS / "calibration_v2_merged.csv", low_memory=False)
    merged["variant_id_vcf"] = merged["variant_id_vcf"].astype(str)
    criteria = criteria.copy()
    criteria["variant_id_vcf"] = criteria["variant_id_vcf"].astype(str)
    # Keep only score columns from merged to avoid duplicate metadata.
    score_cols = [
        "variant_id_vcf", "spliceai_max", "pangolin_max", "avi_raw", "avi_phred",
        "atlas_splice_junctions_gene_max_abs", "atlas_splice_site_usage_gene_max_abs",
        "atlas_splice_sites_gene_max_abs", "atlas_rna_seq_gene_max_abs",
        "cadd_phred", "phylop100way", "phastcons100way",
        "ag2_disease_splice_max_abs", "ag2_liver_splice_max_abs",
        "ag2_disease_splice_junction_abs", "ag2_liver_splice_junction_abs",
    ]
    score_cols = [c for c in score_cols if c in merged.columns]
    scores = merged[score_cols].drop_duplicates("variant_id_vcf")
    df = criteria.merge(scores, on="variant_id_vcf", how="left", suffixes=("", "_score"))
    df["y"] = (df["cohort_role"] == "PLP").astype(int)
    save_csv(V2_RESULTS / "clinvar_evidence_v2_criteria.csv", df)

    predictors = [
        "spliceai_max", "pangolin_max", "avi_raw", "avi_phred",
        "atlas_splice_junctions_gene_max_abs", "atlas_splice_site_usage_gene_max_abs",
        "cadd_phred", "phylop100way",
        "ag2_disease_splice_max_abs", "ag2_liver_splice_max_abs",
    ]
    predictors = [p for p in predictors if p in df.columns]

    subsets: dict[str, pd.DataFrame] = {
        "all_primary": df,
        "criteria_mentioned": df[df["any_criteria_mentioned"] == True],
        "criteria_mentioned_pp3_bp4": df[(df["any_criteria_mentioned"] == True) & (df["pp3_bp4_mentioned"] == True)],
        "criteria_mentioned_no_pp3_bp4": df[(df["any_criteria_mentioned"] == True) & (df["pp3_bp4_mentioned"] == False)],
        "expert_panel_assertion": df[df["expert_panel_assertion"] == True],
        "expert_panel_no_pp3_bp4": df[(df["expert_panel_assertion"] == True) & (df["expert_panel_pp3_bp4_mentioned"] == False)],
        "any_comment": df[df["n_comment_texts"].fillna(0) > 0],
        "any_comment_no_pp3_bp4": df[(df["n_comment_texts"].fillna(0) > 0) & (df["pp3_bp4_mentioned"] == False)],
        "computational_narrative": df[df["computational_narrative_mentioned"] == True],
    }
    rows: list[dict[str, Any]] = []
    for sname, sub in subsets.items():
        y = sub["y"].to_numpy(dtype=int)
        for p in predictors:
            vals = pd.to_numeric(sub[p], errors="coerce")
            mask = vals.notna().to_numpy()
            if mask.sum() == 0:
                rows.append({
                    "subset": sname, "predictor": p, "n": 0, "n_plp": 0, "n_blb": 0,
                    "auroc": None, "pr_auc": None, "median_plp": None, "median_blb": None,
                })
                continue
            yy = y[mask]
            xx = vals[mask].to_numpy(dtype=float)
            rows.append({
                "subset": sname, "predictor": p, "n": int(mask.sum()),
                "n_plp": int((yy == 1).sum()), "n_blb": int((yy == 0).sum()),
                "auroc": _auroc(yy, xx), "pr_auc": _pr_auc(yy, xx),
                "median_plp": float(np.nanmedian(xx[yy == 1])) if (yy == 1).any() else None,
                "median_blb": float(np.nanmedian(xx[yy == 0])) if (yy == 0).any() else None,
            })
    metrics = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "clinvar_evidence_v2_subset_metrics.csv", metrics)

    def _counts(sub: pd.DataFrame) -> dict[str, int]:
        return {
            "n": int(len(sub)),
            "n_plp": int((sub["y"] == 1).sum()),
            "n_blb": int((sub["y"] == 0).sum()),
        }

    summary = {
        "n_primary_rare": int(len(df)),
        "n_unique_uids": int(df["clinvar_uid"].nunique()),
        "n_xml_fetched_ok": int((df["xml_parse_ok"] == True).sum()),
        "n_xml_fetch_errors": int((df["xml_fetch_error"].fillna("") != "").sum()),
        "n_any_criteria_mentioned": int((df["any_criteria_mentioned"] == True).sum()),
        "n_pp3_bp4_mentioned": int((df["pp3_bp4_mentioned"] == True).sum()),
        "n_criteria_without_pp3_bp4": int(((df["any_criteria_mentioned"] == True) & (df["pp3_bp4_mentioned"] == False)).sum()),
        "n_expert_panel_assertion": int((df["expert_panel_assertion"] == True).sum()),
        "n_expert_panel_pp3_bp4": int((df["expert_panel_pp3_bp4_mentioned"] == True).sum()),
        "n_expert_panel_without_pp3_bp4": int(((df["expert_panel_assertion"] == True) & (df["expert_panel_pp3_bp4_mentioned"] == False)).sum()),
        "n_computational_narrative": int((df["computational_narrative_mentioned"] == True).sum()),
        "n_assertions_total": int(df["n_assertions"].fillna(0).sum()),
        "n_assertions_with_criteria": int(df["n_assertions_with_criteria"].fillna(0).sum()),
        "n_assertions_with_pp3_bp4": int(df["n_assertions_with_pp3_bp4"].fillna(0).sum()),
        "n_assertions_with_comments": int(df["n_assertions_with_comment"].fillna(0).sum()),
        "subset_counts": {k: _counts(v) for k, v in subsets.items()},
        "criteria_codes_found": sorted({c for s in df["criteria_codes_found"].dropna().astype(str) for c in s.split(";") if c}),
        "pp3_bp4_codes_found": sorted({c for s in df["pp3_bp4_codes_found"].dropna().astype(str) for c in s.split(";") if c}),
        "top_metrics": metrics.sort_values(["subset", "auroc"], ascending=[True, False], na_position="last").head(40).to_dict("records"),
        "notes": [
            "Evidence codes were extracted from all ClinicalAssertion comments and attributes in ClinVar VCV XML; absence of PP3/BP4 means no explicit code was found in the submitted text, not that no computational evidence was used.",
            "Many ClinVar submissions provide no assertion criteria or narrative comments; the criteria-mentioned subset is therefore selected and small.",
            "Expert-panel assertion comments often describe splicing evidence in narrative form without listing ACMG criteria codes; narrative computational mentions are flagged separately.",
            "AUROC/PR-AUC on these subsets are descriptive circularity diagnostics, not independent validation.",
        ],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json(V2_RESULTS / "clinvar_evidence_v2_summary.json", summary)
    print(json.dumps({k: summary[k] for k in [
        "n_primary_rare", "n_xml_fetched_ok", "n_xml_fetch_errors",
        "n_any_criteria_mentioned", "n_pp3_bp4_mentioned", "n_criteria_without_pp3_bp4",
        "n_expert_panel_assertion", "n_expert_panel_pp3_bp4", "n_computational_narrative",
    ]}, indent=2), flush=True)
    print(metrics[metrics["subset"].isin(["criteria_mentioned_pp3_bp4", "criteria_mentioned_no_pp3_bp4", "all_primary"])]
          .sort_values(["subset", "predictor"]).to_string(index=False), flush=True)
    return metrics, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    cal = pd.read_csv(V2_RESULTS / "cohort_v2_calibration_snvs.csv", low_memory=False)
    primary = cal[cal["cohort_role"].isin(["PLP", "BLB_rare"])].copy()
    if args.analyze_only and (V2_RESULTS / "clinvar_evidence_v2_criteria.csv").exists():
        df = pd.read_csv(V2_RESULTS / "clinvar_evidence_v2_criteria.csv", low_memory=False)
    else:
        df = fetch_all(primary, workers=args.workers)
    analyze(df)


if __name__ == "__main__":
    main()
