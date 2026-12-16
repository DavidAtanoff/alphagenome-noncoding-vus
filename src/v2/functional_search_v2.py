"""Public functional-data search for the 12 panel genes.

The search combines PubMed queries (minigene/MPRA/deep-intronic/RNA-seq) with
the already-cached MaveDB target-gene search. It records literature evidence
and makes no claim that a functional dataset exists for every gene.

Run: python -m src.v2.functional_search_v2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .common_v2 import GENES, V2_CACHE, V2_RESULTS, load_json, save_csv, save_json

SEARCH_DIR = V2_CACHE / "functional_search"
SEARCH_DIR.mkdir(parents=True, exist_ok=True)

QUERY_TYPES = {
    "minigene": '{gene}[gene] AND (minigene OR "minigene splicing" OR "splicing assay")',
    "mpra_reporter": '{gene}[gene] AND ("massively parallel reporter" OR MPRA OR "saturation genome editing" OR "splicing reporter" OR "reporter assay")',
    "deep_intronic": '{gene}[gene] AND ("deep intronic" OR "deep-intronic" OR "cryptic splice" OR "pseudoexon" OR "pseudo-exon")',
    "rna_seq_splicing": '{gene}[gene] AND ("RNA-seq" OR "RNA sequencing") AND splicing',
}
ASSAY_PATTERNS = [
    ("minigene", ["minigene", "mini-gene"]),
    ("mpra_reporter", ["mpra", "massively parallel reporter", "reporter", "saturation genome editing"]),
    ("deep_intronic", ["deep intronic", "deep-intronic", "cryptic splice", "pseudoexon", "pseudo-exon"]),
    ("rna_seq", ["rna-seq", "rna sequencing", "transcriptome"]),
    ("splicing", ["splic", "exon", "intron"]),
]


def _get(url: str, params: dict[str, Any], cache_path: Path, timeout: int = 30, retries: int = 4) -> Any:
    c = load_json(cache_path)
    if c is not None:
        return c
    last = ""
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout,
                             headers={"User-Agent": "Freebuff-Research-v2/1.0"})
            if r.status_code == 200:
                data = r.json()
                save_json(cache_path, data)
                return data
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (i + 1))
                continue
            last = f"HTTP {r.status_code}"
            break
        except Exception as exc:
            last = str(exc)[:100]
            time.sleep(1.5 * (i + 1))
    return {"_error": last}


def _assay_tags(title: str) -> str:
    t = title.lower()
    tags = [name for name, pats in ASSAY_PATTERNS if any(p in t for p in pats)]
    return ";".join(tags)


def pubmed_search(genes: list[str], retmax: int = 15) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counts: list[dict[str, Any]] = []
    for gene in genes:
        for qtype, template in QUERY_TYPES.items():
            term = template.format(gene=gene)
            key = f"{gene}_{qtype}".lower()
            es = _get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                {"db": "pubmed", "term": term, "retmode": "json", "retmax": retmax,
                 "sort": "relevance", "tool": "alphagenome_v2", "email": "research@example.org"},
                SEARCH_DIR / f"es_{key}.json", timeout=30,
            )
            result = (es or {}).get("esearchresult", {}) if isinstance(es, dict) else {}
            count = int(result.get("count", 0) or 0)
            ids = [str(x) for x in result.get("idlist", []) or []]
            counts.append({"gene": gene, "query_type": qtype, "query": term, "n_hits": count,
                           "n_returned": len(ids), "error": str((es or {}).get("_error", "")) if isinstance(es, dict) else "bad"})
            if not ids:
                time.sleep(0.35)
                continue
            ss = _get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                {"db": "pubmed", "id": ",".join(ids), "retmode": "json",
                 "tool": "alphagenome_v2", "email": "research@example.org"},
                SEARCH_DIR / f"sum_{key}.json", timeout=30,
            )
            ssres = (ss or {}).get("result", {}) if isinstance(ss, dict) else {}
            for uid in ids:
                rec = ssres.get(uid) or {}
                if not isinstance(rec, dict):
                    continue
                title = str(rec.get("title", "")).replace("\n", " ").strip()
                authors = rec.get("authors") or []
                first = ""
                if authors and isinstance(authors[0], dict):
                    first = str(authors[0].get("name", ""))
                rows.append({
                    "gene": gene, "query_type": qtype, "query": term, "pmid": uid,
                    "title": title, "pubdate": str(rec.get("pubdate", "")),
                    "journal": str(rec.get("source", "")), "first_author": first,
                    "assay_tags": _assay_tags(title),
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
                })
            time.sleep(0.35)
    hits = pd.DataFrame(rows)
    if len(hits):
        # Keep unique (gene, pmid), merging query types.
        agg = (hits.groupby(["gene", "pmid"], as_index=False)
               .agg({"query_type": lambda s: ";".join(sorted(set(s))),
                     "query": lambda s: ";".join(sorted(set(s))),
                     "title": "first", "pubdate": "first", "journal": "first",
                     "first_author": "first", "assay_tags": "first", "url": "first"}))
        hits = agg.sort_values(["gene", "query_type", "pubdate"], ascending=[True, True, False])
    return hits, {"counts": counts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retmax", type=int, default=15)
    args = ap.parse_args()
    genes = list(GENES.keys())
    hits, meta = pubmed_search(genes, retmax=args.retmax)
    save_csv(V2_RESULTS / "public_functional_v2_pubmed.csv", hits)

    mave_path = V2_RESULTS / "mavedb_target_gene_search.csv"
    mave = {"file_exists": bool(mave_path.exists()), "n_rows": 0, "noncoding_splice_or_minigene_sets": 0}
    if mave_path.exists():
        mdf = pd.read_csv(mave_path, low_memory=False)
        mave["n_rows"] = int(len(mdf))
        text_cols = [c for c in mdf.columns if mdf[c].dtype == object]
        if text_cols:
            blob = mdf[text_cols].astype(str).agg(" ".join, axis=1).str.lower()
            mave["noncoding_splice_or_minigene_sets"] = int(blob.str.contains("noncoding|non-coding|minigene|splice", regex=True).sum())
    summary = {
        "genes": genes,
        "n_query_types": len(QUERY_TYPES),
        "n_queries": len(meta["counts"]),
        "n_unique_gene_pmid_hits": int(len(hits)),
        "n_pubmed_queries_with_hits": int(sum(1 for c in meta["counts"] if c["n_hits"] > 0)),
        "hits_by_query_type": {},
        "hits_by_gene": {},
        "mavedb_existing_search": mave,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "PubMed searches are literature discovery, not a systematic functional-data repository.",
            "Query counts reflect PubMed indexing, not independent functional assays.",
            "No large noncoding MPRA/minigene dataset was identified by the pre-existing MaveDB target-gene search; protein-level score sets are not noncoding splice assays.",
            "PubMed hits are retained as links for manual review and are not used as labels.",
        ],
    }
    if len(hits):
        summary["hits_by_query_type"] = hits["query_type"].value_counts().to_dict()
        summary["hits_by_gene"] = hits["gene"].value_counts().to_dict()
    summary["pubmed_query_counts"] = meta["counts"]
    save_json(V2_RESULTS / "public_functional_v2_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ["n_unique_gene_pmid_hits", "hits_by_query_type", "hits_by_gene", "mavedb_existing_search"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
