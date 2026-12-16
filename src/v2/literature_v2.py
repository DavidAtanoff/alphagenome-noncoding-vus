"""Improved literature and MaveDB triage for v2."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .common_v2 import GENES, V1_DATA, V2_CACHE, V2_RESULTS, load_json, save_csv, save_json

LIT_DIR = V2_CACHE / "literature"
MAVE_DIR = V2_CACHE / "mavedb"
for _p in (LIT_DIR, MAVE_DIR):
    _p.mkdir(parents=True, exist_ok=True)


def _get_cached(url: str, params: dict[str, Any], cache_path: Path, timeout: int = 25, retries: int = 3) -> Any:
    c = load_json(cache_path)
    if c is not None:
        return c
    last = ""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "Freebuff-Research-v2/1.0"})
            if r.status_code == 200:
                data = r.json()
                save_json(cache_path, data)
                return data
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            last = f"HTTP {r.status_code}"
            break
        except Exception as exc:
            last = str(exc)[:100]
            time.sleep(1.5 * (attempt + 1))
    return {"_error": last}


def pubmed_count(term: str, key: str) -> int:
    p = LIT_DIR / f"pubmed_{key}.json"
    data = _get_cached("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                       {"db": "pubmed", "term": term, "retmode": "json", "retmax": 0, "tool": "alphagenome_v2", "email": "research@example.org"},
                       p, timeout=30)
    try:
        return int(data.get("esearchresult", {}).get("count", 0))
    except Exception:
        return -1


def europepmc_hits(query: str, key: str) -> dict[str, Any]:
    p = LIT_DIR / f"epmc_{key}.json"
    data = _get_cached("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                       {"query": query, "format": "json", "pageSize": 5, "resultType": "lite", "sort": "CITED desc"},
                       p, timeout=8, retries=1)
    if not isinstance(data, dict) or "_error" in data:
        return {"count": -1, "ids": "", "titles": "", "error": str(data.get("_error", "")) if isinstance(data, dict) else "bad"}
    try:
        count = int(data.get("hitCount", 0))
    except Exception:
        count = -1
    res = data.get("resultList", {}).get("result", []) or []
    ids = ";".join(str(x.get("pmid") or x.get("id") or "") for x in res)
    titles = " | ".join(str(x.get("title", ""))[:120] for x in res)
    return {"count": count, "ids": ids, "titles": titles, "error": ""}


def literature_triage(shortlist_paths: list[Path], out_name: str = "literature_v2_shortlist.csv", include_epmc: bool = False) -> pd.DataFrame:
    rows = []
    for sp in shortlist_paths:
        df = pd.read_csv(sp)
        for _, r in df.iterrows():
            vid = str(r["variant_id"])
            gene = str(r["gene"])
            title = str(r.get("title", ""))
            rsid = "" if pd.isna(r.get("rsid", "")) else str(r.get("rsid", ""))
            m = re.search(r"(c\.[^ )]+)", title)
            hgvs = m.group(1) if m else ""
            chrom, pos = r.get("chrom", ""), r.get("pos", r.get("pos", ""))
            coord = f"{chrom}:{int(pos)}" if str(chrom).startswith("chr") and str(pos).isdigit() else ""
            queries = {
                "pubmed_title_exact": f'"{title}"' if title else f'"{vid}"',
                "pubmed_hgvs": f'"{hgvs}" AND {gene}[gene]' if hgvs else "",
                "pubmed_rsid": f'{rsid}[rs]' if rsid else "",
                "epmc_title": f'"{title}"' if title else "",
                "epmc_hgvs": f'{gene} AND "{hgvs}"' if hgvs else "",
                "epmc_coord": f'"{coord}"' if coord else "",
                "epmc_rsid": f'{rsid}' if rsid else "",
            }
            rec: dict[str, Any] = {"variant_id": vid, "gene": gene, "title": title, "rsid": rsid,
                                   "hgvs_c": hgvs, "coord": coord}
            for qn, q in queries.items():
                if not q:
                    rec[f"{qn}_count"] = None
                    continue
                ck = f"{vid}_{qn}".replace(":", "_").replace(">", "_").replace("/", "_").replace(" ", "_")[:180]
                if qn.startswith("pubmed"):
                    rec[f"{qn}_count"] = pubmed_count(q, ck)
                elif include_epmc:
                    hits = europepmc_hits(q, ck)
                    rec[f"{qn}_count"] = hits["count"]
                    rec[f"{qn}_ids"] = hits["ids"]
                    rec[f"{qn}_titles"] = hits["titles"]
                    if hits["error"]:
                        rec[f"{qn}_error"] = hits["error"]
                else:
                    rec[f"{qn}_count"] = None
            count_cols = [c for c in rec if c.endswith("_count") and isinstance(rec[c], (int, float))]
            rec["max_pubmed_count"] = max([rec[c] for c in count_cols if c.startswith("pubmed")], default=0)
            rec["max_epmc_count"] = max([rec[c] for c in count_cols if c.startswith("epmc")], default=0)
            rows.append(rec)
    out = pd.DataFrame(rows)
    save_csv(V2_RESULTS / out_name, out)
    return out


def mavedb_triage() -> pd.DataFrame:
    rows = []
    for gene in GENES:
        p = MAVE_DIR / f"search_{gene}.json"
        if p.exists():
            data = load_json(p)
        else:
            try:
                r = requests.post("https://api.mavedb.org/api/v1/score-sets/search", json={"targets": [gene], "published": True}, timeout=45)
                data = r.json() if r.status_code == 200 else {"_error": f"HTTP {r.status_code}"}
            except Exception as exc:
                data = {"_error": str(exc)[:100]}
            save_json(p, data)
        sets = data.get("scoreSets", []) if isinstance(data, dict) else []
        if not sets:
            rows.append({"gene": gene, "n_score_sets": 0, "urns": "", "titles": "", "assay_keyword_flags": "none", "noncoding_splice_assay_found": False})
            continue
        titles = [str(s.get("title", "")) for s in sets]
        urns = [str(s.get("urn", "")) for s in sets]
        flags = sorted({kw for kw in ["splicing", "minigene", "splice", "UTR", "intronic", "regulatory", "luciferase", "abundance", "patch clamp", "localization", "imaging", "fitness"] for t in titles if kw.lower() in t.lower()})
        noncoding = any(any(k in t.lower() for k in ["minigene", "splicing assay", "splice assay", "utr", "intronic"]) for t in titles)
        rows.append({"gene": gene, "n_score_sets": len(sets), "urns": ";".join(urns), "titles": " | ".join(titles),
                     "assay_keyword_flags": ";".join(flags), "noncoding_splice_assay_found": bool(noncoding)})
    out = pd.DataFrame(rows)
    save_csv(V2_RESULTS / "mavedb_target_gene_search.csv", out)
    return out


if __name__ == "__main__":
    sp = [V1_DATA / "domain1_cardiomyopathy" / "vus_shortlist.csv", V1_DATA / "domain2_retinal_dystrophy" / "vus_shortlist.csv"]
    lit = literature_triage(sp, include_epmc=False)
    print("literature rows", len(lit), "max pubmed", lit["max_pubmed_count"].max() if len(lit) else None)
    mv = mavedb_triage()
    print(mv[["gene", "n_score_sets", "noncoding_splice_assay_found"]].to_string(index=False))
