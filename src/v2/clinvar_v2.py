"""v2 ClinVar non-coding pull: all eligible SNVs and 1-50 bp indels across 12 genes."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from .common_v2 import (
    CODING_MOLCONS, GENES, NONCODING_MOLCONS, V2_CACHE, V2_RESULTS,
    load_json, save_csv, save_json, sha1_short, throttle,
)
from .transcripts_v2 import classify_variant, fetch_transcript_models

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
CLINVAR_DIR = V2_CACHE / "clinvar"
CLINVAR_DIR.mkdir(parents=True, exist_ok=True)

NC_CLAUSE = (
    '("intron variant"[molcon] OR "5 prime UTR variant"[molcon] OR '
    '"3 prime UTR variant"[molcon] OR "splice donor variant"[molcon] OR '
    '"splice acceptor variant"[molcon] OR "regulatory region variant"[molcon] OR '
    '"splice donor region variant"[molcon] OR "splice acceptor region variant"[molcon] OR '
    '"splice polypyrimidine tract variant"[molcon])'
)
CLASS_TERMS = {
    "VUS": "uncertain_significance[clinsig]",
    "PLP": "(pathogenic[clinsig] OR likely_pathogenic[clinsig])",
    "BLB": "(benign[clinsig] OR likely_benign[clinsig])",
}
RETMAX = {"VUS": 3000, "PLP": 2000, "BLB": 4000}
SUMMARY_CHUNK = 100


def _eutils_get(endpoint: str, params: dict[str, Any], cache_path: Path) -> Any:
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    import requests
    throttle("ncbi", 0.42)
    last = ""
    for attempt in range(6):
        try:
            r = requests.get(
                EUTILS + endpoint,
                params={**params, "tool": "alphagenome_rare_disease_v2", "email": "research@example.org"},
                timeout=90,
            )
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(2.5 * (1.7 ** attempt))
                continue
            r.raise_for_status()
            data = r.json()
            save_json(cache_path, data)
            return data
        except Exception as exc:
            last = str(exc)
            time.sleep(2.5 * (1.7 ** attempt))
    raise RuntimeError(f"NCBI request failed: {endpoint} {last}")


def fetch_gene_class(gene: str, cls: str) -> list[dict[str, Any]]:
    raw_path = CLINVAR_DIR / f"raw_{cls}_{gene}.json"
    cached = load_json(raw_path)
    if cached is not None:
        return cached
    term = f"({gene}[gene]) AND {CLASS_TERMS[cls]} AND single_gene[prop] AND {NC_CLAUSE}"
    ids_path = CLINVAR_DIR / f"ids_{cls}_{gene}.json"
    data = _eutils_get(
        "esearch.fcgi",
        {"db": "clinvar", "term": term, "retmode": "json", "retmax": RETMAX[cls]},
        ids_path,
    )
    ids = list(data.get("esearchresult", {}).get("idlist", []))
    print(f"[clinvar] {gene} {cls}: {len(ids)} ids", flush=True)
    summaries: list[dict[str, Any]] = []
    for i in range(0, len(ids), SUMMARY_CHUNK):
        chunk = ids[i : i + SUMMARY_CHUNK]
        spath = CLINVAR_DIR / f"sum_{cls}_{gene}_{i}.json"
        data = _eutils_get(
            "esummary.fcgi",
            {"db": "clinvar", "id": ",".join(chunk), "retmode": "json"},
            spath,
        )
        result = data.get("result", {})
        for uid in chunk:
            if uid in result:
                summaries.append(result[uid])
        if i and i % 500 == 0:
            print(f"[clinvar] {gene} {cls}: {i}/{len(ids)}", flush=True)
    save_json(raw_path, summaries)
    return summaries


def review_stars(status: str) -> int:
    s = (status or "").lower()
    if "practice guideline" in s:
        return 4
    if "reviewed by expert panel" in s:
        return 3
    if "multiple submitters" in s and "no conflicts" in s:
        return 2
    if "criteria provided" in s:
        return 1
    return 0


def normalize_class(desc: str) -> str | None:
    d = (desc or "").strip().lower()
    if not d or "conflicting" in d:
        return None
    if d == "uncertain significance":
        return "VUS"
    if d in {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}:
        return "PLP"
    if d in {"benign", "likely benign", "benign/likely benign"}:
        return "BLB"
    if "pathogenic" in d and "uncertain" not in d:
        return "PLP"
    if "benign" in d:
        return "BLB"
    return None


def parse_spdi_any(spdi: str) -> dict[str, Any] | None:
    """Parse SPDI into SNV/indel coordinates. Returns None if unsupported."""
    if not spdi:
        return None
    parts = spdi.split(":")
    if len(parts) != 4:
        return None
    _seq, pos0_str, deleted, inserted = parts
    deleted = (deleted or "").upper()
    inserted = (inserted or "").upper()
    if deleted == inserted:
        return None
    if any(b not in "ACGT" for b in deleted + inserted):
        return None
    try:
        pos0 = int(pos0_str)
    except ValueError:
        return None
    ld, li = len(deleted), len(inserted)
    if ld == 0 and li == 0:
        return None
    if ld > 50 or li > 50:
        return None
    is_snv = ld == 1 and li == 1
    if is_snv:
        return {"kind": "snv", "spdi_pos0": pos0, "deleted": deleted, "inserted": inserted,
                "affected_start": pos0 + 1, "affected_end": pos0 + 1,
                "vcf_pos": pos0 + 1, "vcf_ref": deleted, "vcf_alt": inserted, "indel_len": 0}
    if ld > 0 and li == 0:  # deletion
        return {"kind": "deletion", "spdi_pos0": pos0, "deleted": deleted, "inserted": "",
                "affected_start": pos0 + 1, "affected_end": pos0 + ld,
                "vcf_pos": pos0 + 1, "vcf_ref": deleted, "vcf_alt": "", "indel_len": ld,
                "needs_anchor": True, "anchor_pos": pos0}
    if ld == 0 and li > 0:  # insertion
        return {"kind": "insertion", "spdi_pos0": pos0, "deleted": "", "inserted": inserted,
                "affected_start": pos0, "affected_end": pos0 + 1,
                "vcf_pos": pos0, "vcf_ref": "", "vcf_alt": inserted, "indel_len": li,
                "needs_anchor": True, "anchor_pos": pos0}
    # delins with lengths <= 50
    return {"kind": "delins", "spdi_pos0": pos0, "deleted": deleted, "inserted": inserted,
            "affected_start": pos0 + 1, "affected_end": pos0 + ld,
            "vcf_pos": pos0 + 1, "vcf_ref": deleted, "vcf_alt": inserted,
            "indel_len": max(ld, li), "needs_anchor": False}


def parse_summary(x: dict[str, Any], requested_class: str, gene: str) -> dict[str, Any] | None:
    obj_type = str(x.get("obj_type", "")).lower()
    accepted = ("single nucleotide variant", "deletion", "insertion", "indel", "duplication", "mnv")
    if not any(t in obj_type for t in accepted):
        return None
    vari = (x.get("variation_set") or [{}])[0]
    parsed = parse_spdi_any(vari.get("canonical_spdi", ""))
    if parsed is None:
        return None
    locs = vari.get("variation_loc") or []
    grch38 = next((l for l in locs if l.get("assembly_name") == "GRCh38"), None)
    if not grch38:
        return None
    chrom = "chr" + str(grch38.get("chr", "")).replace("chr", "")
    if chrom not in {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}:
        return None
    title = str(x.get("title", ""))
    if "(p." in title or "p.=" in title:
        return None
    mol = list(x.get("molecular_consequence_list") or [])
    mol_lower = {m.lower() for m in mol}
    if mol_lower & CODING_MOLCONS:
        return None
    # Keep non-coding splice/UTR/intron/regulatory; allow splice-region consequences.
    if not (mol_lower & NONCODING_MOLCONS) and not any("splice" in m for m in mol_lower):
        return None
    # For SNVs, verify GRCh38 position matches SPDI 1-based position.
    if parsed["kind"] == "snv" and int(grch38.get("start", 0)) != parsed["vcf_pos"]:
        return None
    gc = x.get("germline_classification") or {}
    cls = normalize_class(gc.get("description", ""))
    if cls != requested_class:
        return None
    traits = []
    for t in gc.get("trait_set") or []:
        name = t.get("trait_name")
        if name and name not in traits:
            traits.append(name)
    cat = "splice" if any("splice" in m for m in mol_lower) else (
        "intron" if "intron variant" in mol_lower else (
            "utr" if any("utr" in m for m in mol_lower) else "regulatory"))
    rsid = ""
    for l in locs:
        if l.get("assembly_name") == "GRCh38" and l.get("rsid"):
            rsid = str(l.get("rsid")); break
    return {
        "clinvar_uid": str(x.get("uid", "")), "clinvar_vcv": x.get("accession", ""),
        "measure_id": vari.get("measure_id", ""), "title": title, "gene": gene,
        "domain": GENES[gene]["domain"], "domain_id": GENES[gene]["domain_id"],
        "chrom": chrom, "clinvar_pos": grch38.get("start"), "ref": parsed["vcf_ref"],
        "alt": parsed["vcf_alt"], "spdi": vari.get("canonical_spdi", ""),
        "kind": parsed["kind"], "variant_type": "SNV" if parsed["kind"] == "snv" else "indel",
        "indel_len": parsed["indel_len"], "affected_start": parsed["affected_start"],
        "affected_end": parsed["affected_end"], "needs_anchor": parsed.get("needs_anchor", False),
        "anchor_pos": parsed.get("anchor_pos"),
        "molecular_consequences": "; ".join(mol),
        "consequence_category": cat, "clinvar_class": cls,
        "clinvar_significance": gc.get("description", ""),
        "review_status": gc.get("review_status", ""),
        "review_stars": review_stars(gc.get("review_status", "")),
        "condition": "; ".join(traits[:3]), "rsid_clinvar": rsid,
    }


def collect_all(force: bool = False) -> pd.DataFrame:
    cache_table = V2_RESULTS / "clinvar_v2_all_noncoding.csv"
    if cache_table.exists() and not force:
        return pd.read_csv(cache_table)
    models = fetch_transcript_models()
    rows: list[dict[str, Any]] = []
    for gene in GENES:
        for cls in ("PLP", "BLB", "VUS"):
            summaries = fetch_gene_class(gene, cls)
            kept = 0
            for x in summaries:
                rec = parse_summary(x, cls, gene)
                if rec is None:
                    continue
                m = models.get(gene)
                if m is None or m["chrom"] != rec["chrom"]:
                    continue
                ann = classify_variant(m, int(rec["affected_start"]), int(rec["affected_end"]))
                rec.update(ann)
                rows.append(rec)
                kept += 1
            print(f"[clinvar] parsed {gene} {cls}: kept {kept} of {len(summaries)}", flush=True)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No ClinVar records parsed.")
    # Deduplicate by variant+class but keep all genes/classes.
    df["variant_key"] = df.apply(lambda r: f"{r['chrom']}:{r['affected_start']}:{r['affected_end']}:{r['ref']}>{r['alt']}", axis=1)
    df = df.drop_duplicates(["variant_key", "clinvar_class", "gene"]).reset_index(drop=True)
    save_csv(cache_table, df)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    grp = df.groupby(["domain_id", "domain", "gene", "clinvar_class", "variant_type", "consequence_category", "mechanistic_class"], dropna=False).size().reset_index(name="count")
    return grp.sort_values(["domain_id", "gene", "clinvar_class", "mechanistic_class", "variant_type"])


def main() -> None:
    df = collect_all(force=True)
    summary = summarize(df)
    save_csv(V2_RESULTS / "clinvar_v2_class_summary.csv", summary)
    save_csv(V2_RESULTS / "clinvar_v2_all_noncoding.csv", df)
    indels = df[df["variant_type"] == "indel"].copy()
    indels.to_csv(V2_RESULTS / "clinvar_v2_indels.csv", index=False)
    print("total records:", len(df))
    print("by class:", df["clinvar_class"].value_counts().to_dict())
    print("by type:", df["variant_type"].value_counts().to_dict())
    print("by mechanistic class:", df["mechanistic_class"].value_counts().to_dict())
    print("indels:", len(indels))


if __name__ == "__main__":
    main()
