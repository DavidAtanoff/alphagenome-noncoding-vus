"""External annotation helpers: gnomAD, Ensembl rsIDs, OpenTargets, DGIdb, ChEMBL, literature."""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from pathlib import Path
from typing import Any

import requests

from .common import (
    CACHE,
    GENES,
    RESULTS,
    get_json_cached,
    gnomad_id,
    load_json,
    post_json_cached,
    save_json,
    sha1_short,
    throttle_ensembl,
    throttle_ncbi,
    variant_slug,
)

GNOMAD_DIR = CACHE / "gnomad"
ENSEMBL_DIR = CACHE / "ensembl"
OT_DIR = CACHE / "opentargets"
DGIDB_DIR = CACHE / "dgidb"
CHEMBL_DIR = CACHE / "chembl"
LIT_DIR = CACHE / "literature"
HPO_DIR = CACHE / "hpo"
for _p in (GNOMAD_DIR, ENSEMBL_DIR, OT_DIR, DGIDB_DIR, CHEMBL_DIR, LIT_DIR, HPO_DIR):
    _p.mkdir(parents=True, exist_ok=True)

ENTREZ_FALLBACK = {
    "MYBPC3": "4607",
    "MYH7": "4625",
    "LMNA": "4000",
    "SCN5A": "6331",
    "KCNQ1": "3784",
    "KCNH2": "3757",
    "RYR2": "6262",
    "PKP2": "5318",
}

GNOMAD_URL = "https://gnomad.broadinstitute.org/api"
GNOMAD_QUERY = """
query V($id:String!){
  variant(variantId:$id, dataset:gnomad_r4){
    variantId rsids
    exome { ac an af }
    genome { ac an af }
    joint { ac an }
  }
}
"""
OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
DGIDB_URL = "https://dgidb.org/api/graphql"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
_GNOMAD_LOCK = threading.Lock()
_LAST_GNOMAD = 0.0


def _gnomad_post(payload: dict[str, Any]) -> dict[str, Any]:
    """Throttled gnomAD GraphQL POST with long backoff on HTTP 429."""
    global _LAST_GNOMAD
    with _GNOMAD_LOCK:
        wait = 1.35 - (time.time() - _LAST_GNOMAD)
        if wait > 0:
            time.sleep(wait)
        _LAST_GNOMAD = time.time()
    delays = [8, 20, 40, 60, 60, 90]
    last = ""
    for attempt in range(7):
        try:
            r = requests.post(GNOMAD_URL, json=payload, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                raise ValueError(f"gnomAD HTTP {r.status_code}: {r.text[:300]}")
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except ValueError:
            raise
        except Exception as exc:
            last = str(exc)
        if attempt < len(delays):
            time.sleep(delays[attempt] + random.uniform(0, 2))
    raise RuntimeError(f"gnomAD request failed after backoff: {last}")


def annotate_gnomad(chrom: str, pos: int, ref: str, alt: str) -> dict[str, Any]:
    slug = variant_slug(chrom, pos, ref, alt)
    path = GNOMAD_DIR / f"{slug}.json"
    raw = load_json(path)
    if raw is None:
        payload = {"query": GNOMAD_QUERY, "variables": {"id": gnomad_id(chrom, pos, ref, alt)}}
        try:
            raw = _gnomad_post(payload)
            save_json(path, raw)
        except Exception as exc:
            return {
                "gnomad_found": None,
                "rsids": [],
                "exome_af": None,
                "genome_af": None,
                "joint_af": None,
                "af_max": None,
                "exome_ac": None,
                "exome_an": None,
                "genome_ac": None,
                "genome_an": None,
                "joint_ac": None,
                "joint_an": None,
                "faf95_popmax": None,
                "faf95_popmax_pop": "",
                "lookup_note": f"request_failed: {exc}",
            }
    var = (raw.get("data") or {}).get("variant")
    if not var:
        msg = "; ".join(e.get("message", "") for e in raw.get("errors", []))
        if msg and "Variant not found" not in msg:
            return {
                "gnomad_found": None,
                "rsids": [],
                "exome_af": None,
                "genome_af": None,
                "joint_af": None,
                "af_max": None,
                "exome_ac": None,
                "exome_an": None,
                "genome_ac": None,
                "genome_an": None,
                "joint_ac": None,
                "joint_an": None,
                "faf95_popmax": None,
                "faf95_popmax_pop": "",
                "lookup_note": f"gnomad_error: {msg}",
            }
        return {
            "gnomad_found": False,
            "rsids": [],
            "exome_af": None,
            "genome_af": None,
            "joint_af": None,
            "af_max": 0.0,
            "exome_ac": None,
            "exome_an": None,
            "genome_ac": None,
            "genome_an": None,
            "joint_ac": None,
            "joint_an": None,
            "faf95_popmax": None,
            "faf95_popmax_pop": "",
            "lookup_note": msg,
        }
    ex = var.get("exome") or {}
    ge = var.get("genome") or {}
    jo = var.get("joint") or {}
    faf = var.get("faf95_joint") or {}
    joint_af = (jo.get("ac") / jo.get("an")) if jo.get("ac") is not None and jo.get("an") else None
    vals = [v for v in [ex.get("af"), ge.get("af"), joint_af, faf.get("popmax")] if v is not None]
    return {
        "gnomad_found": True,
        "rsids": var.get("rsids") or [],
        "exome_af": ex.get("af"),
        "genome_af": ge.get("af"),
        "joint_af": joint_af,
        "af_max": max(vals) if vals else 0.0,
        "exome_ac": ex.get("ac"),
        "exome_an": ex.get("an"),
        "genome_ac": ge.get("ac"),
        "genome_an": ge.get("an"),
        "joint_ac": jo.get("ac"),
        "joint_an": jo.get("an"),
        "faf95_popmax": faf.get("popmax"),
        "faf95_popmax_pop": faf.get("popmax_population") or "",
        "lookup_note": "",
    }


def annotate_rsid(chrom: str, pos: int, ref: str, alt: str) -> str:
    slug = variant_slug(chrom, pos, ref, alt)
    path = ENSEMBL_DIR / f"{slug}.json"
    raw = load_json(path)
    if raw is None:
        throttle_ensembl()
        url = f"https://rest.ensembl.org/overlap/region/human/{chrom.replace('chr', '')}:{pos}-{pos}"
        try:
            r = requests.get(
                url,
                params={"feature": "variation", "content-type": "application/json"},
                timeout=30,
                headers={"Accept": "application/json"},
            )
            if r.status_code == 429:
                time.sleep(3)
                r = requests.get(
                    url,
                    params={"feature": "variation"},
                    timeout=30,
                    headers={"Accept": "application/json"},
                )
            raw = r.json() if r.ok else []
            save_json(path, raw)
        except Exception:
            raw = []
    chosen = ""
    if isinstance(raw, list):
        for rec in raw:
            rid = str(rec.get("id", ""))
            alleles = rec.get("alleles") or []
            alleles_upper = {str(a).upper() for a in alleles}
            if rid.startswith("rs") and ref.upper() in alleles_upper and alt.upper() in alleles_upper:
                chosen = rid
                break
        if not chosen:
            for rec in raw:
                rid = str(rec.get("id", ""))
                if rid.startswith("rs"):
                    chosen = rid
                    break
    return chosen


def ot_target(gene: str, ensembl_id: str | None = None) -> dict[str, Any]:
    path = OT_DIR / f"target_{gene}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    ensg = ensembl_id or GENES[gene]
    query = """
    query T($id:String!){
      target(ensemblId:$id){
        id approvedSymbol approvedName biotype functionDescriptions
        associatedDiseases(page:{index:0,size:10}){ count rows{ score disease{ id name } } }
        drugAndClinicalCandidates { count rows { id maxClinicalStage drug { id name maximumClinicalStage } } }
      }
    }
    """
    payload = {"query": query, "variables": {"id": ensg}}
    try:
        raw = post_json_cached(OT_URL, payload=payload, cache_path=path, timeout=45)
    except Exception as exc:
        raw = {"errors": [{"message": str(exc)}], "data": None}
    target = ((raw.get("data") or {}).get("target")) or {}
    out = {
        "gene": gene,
        "ensembl_id": ensg,
        "approved_symbol": target.get("approvedSymbol", gene),
        "approved_name": target.get("approvedName", ""),
        "biotype": target.get("biotype", ""),
        "function": " ".join(target.get("functionDescriptions") or [])[:600],
        "disease_count": ((target.get("associatedDiseases") or {}).get("count", 0)),
        "top_diseases": [
            {"id": r["disease"]["id"], "name": r["disease"]["name"], "score": r["score"]}
            for r in ((target.get("associatedDiseases") or {}).get("rows") or [])
        ],
        "drug_count": ((target.get("drugAndClinicalCandidates") or {}).get("count", 0)),
        "drug_candidates": [
            {
                "drug_id": (r.get("drug") or {}).get("id", ""),
                "drug_name": (r.get("drug") or {}).get("name", ""),
                "drug_max_stage": (r.get("drug") or {}).get("maximumClinicalStage", ""),
                "target_max_stage": r.get("maxClinicalStage", ""),
            }
            for r in ((target.get("drugAndClinicalCandidates") or {}).get("rows") or [])
        ],
        "error": "; ".join(e.get("message", "") for e in raw.get("errors", [])),
    }
    save_json(path, out)
    return out


def ot_extra(gene: str, ensembl_id: str | None = None) -> dict[str, Any]:
    path = OT_DIR / f"extra_{gene}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    ensg = ensembl_id or GENES[gene]
    query = """
    query T($id:String!){
      target(ensemblId:$id){
        id approvedSymbol
        dbXrefs { id source }
        geneticConstraint { constraintType exp obs oe oeLower oeUpper score upperRank }
      }
    }
    """
    try:
        raw = post_json_cached(OT_URL, payload={"query": query, "variables": {"id": ensg}}, cache_path=path, timeout=45)
    except Exception as exc:
        raw = {"errors": [{"message": str(exc)}], "data": None}
    t = ((raw.get("data") or {}).get("target")) or {}
    xrefs = t.get("dbXrefs") or []
    cons = {c.get("constraintType"): c for c in (t.get("geneticConstraint") or [])}
    lof = cons.get("lof", {})
    mis = cons.get("mis", {})
    syn = cons.get("syn", {})
    out = {
        "gene": gene,
        "omim_xrefs": ";".join(str(x.get("id")) for x in xrefs if "omim" in str(x.get("source", "")).lower()),
        "hgnc_id": ";".join(str(x.get("id")) for x in xrefs if str(x.get("source", "")).upper() == "HGNC"),
        "lof_oe": lof.get("oe"),
        "lof_oe_lower": lof.get("oeLower"),
        "lof_oe_upper": lof.get("oeUpper"),
        "lof_rank": lof.get("upperRank"),
        "mis_oe": mis.get("oe"),
        "syn_oe": syn.get("oe"),
        "error": "; ".join(e.get("message", "") for e in raw.get("errors", [])),
    }
    save_json(path, out)
    return out


def hpo_omim_gene(gene: str) -> dict[str, Any]:
    """OMIM disease and HPO phenotype annotations via HPO JAX network API."""
    path = HPO_DIR / f"{gene}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    out: dict[str, Any] = {
        "gene": gene,
        "entrez_id": ENTREZ_FALLBACK.get(gene, ""),
        "omim_diseases": [],
        "phenotypes": [],
        "omim_ids": "",
        "hpo_ids": "",
        "error": "",
    }
    try:
        if not out["entrez_id"]:
            rq = requests.get(
                "https://mygene.info/v3/query",
                params={"q": f"symbol:{gene}", "species": "human", "fields": "entrezgene", "size": 1},
                timeout=30,
            )
            hits = rq.json().get("hits") or []
            if hits:
                out["entrez_id"] = str(hits[0].get("entrezgene", ""))
        if out["entrez_id"]:
            r = requests.get(
                f"https://ontology.jax.org/api/network/annotation/NCBIGene:{out['entrez_id']}",
                timeout=45,
            )
            if r.ok:
                js = r.json()
                out["omim_diseases"] = js.get("diseases") or []
                out["phenotypes"] = js.get("phenotypes") or []
                out["omim_ids"] = ";".join(str(d.get("id", "")) for d in out["omim_diseases"] if str(d.get("id", "")).startswith("OMIM:"))
                out["hpo_ids"] = ";".join(str(p.get("id", "")) for p in out["phenotypes"] if str(p.get("id", "")).startswith("HP:"))
            else:
                out["error"] = f"HTTP {r.status_code}"
    except Exception as exc:
        out["error"] = str(exc)
    save_json(path, out)
    return out


def ot_drug(chembl_id: str) -> dict[str, Any]:
    if not chembl_id:
        return {}
    path = OT_DIR / f"drug_{chembl_id}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    query = """
    query D($id:String!){
      drug(chemblId:$id){ id name maximumClinicalStage mechanismsOfAction { rows { mechanismOfAction actionType } } }
    }
    """
    try:
        raw = post_json_cached(OT_URL, payload={"query": query, "variables": {"id": chembl_id}}, cache_path=path, timeout=45)
    except Exception as exc:
        raw = {"errors": [{"message": str(exc)}], "data": None}
    d = ((raw.get("data") or {}).get("drug")) or {}
    out = {
        "drug_id": chembl_id,
        "name": d.get("name", ""),
        "maximum_clinical_stage": d.get("maximumClinicalStage", ""),
        "mechanisms": (d.get("mechanismsOfAction") or {}).get("rows", []) or [],
    }
    save_json(path, out)
    return out


def dgidb_annotations(genes: list[str] | None = None) -> dict[str, list[dict[str, Any]]]:
    names = list(genes) if genes is not None else list(GENES)
    cache_name = "interactions.json" if genes is None else f"interactions_{sha1_short(','.join(sorted(names)))}.json"
    path = DGIDB_DIR / cache_name
    cached = load_json(path)
    if cached is not None:
        return cached
    query = """
    { genes(names:%s){ nodes { name interactions { drug { name approved } interactionScore evidenceScore } } } }
    """ % (str(names).replace("'", '"'))
    try:
        raw = post_json_cached(DGIDB_URL, payload={"query": query}, cache_path=path, timeout=45)
    except Exception as exc:
        raw = {"errors": [{"message": str(exc)}], "data": None}
    out: dict[str, list[dict[str, Any]]] = {}
    nodes = (((raw.get("data") or {}).get("genes") or {}).get("nodes")) or []
    for node in nodes:
        gene = node.get("name", "")
        rows = []
        for inter in node.get("interactions") or []:
            rows.append(
                {
                    "drug_name": (inter.get("drug") or {}).get("name", ""),
                    "approved": bool((inter.get("drug") or {}).get("approved")),
                    "interaction_score": inter.get("interactionScore"),
                    "evidence_score": inter.get("evidenceScore"),
                }
            )
        rows.sort(key=lambda r: (not r["approved"], -(r["interaction_score"] or 0)))
        out[gene] = rows[:25]
    save_json(path, out)
    return out


def chembl_molecule(name: str) -> dict[str, Any]:
    key = hashlib.sha1(name.lower().encode()).hexdigest()[:12]
    path = CHEMBL_DIR / f"molecule_{key}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    base = "https://www.ebi.ac.uk/chembl/api/data/"
    out: dict[str, Any] = {"query_name": name, "found": False, "molecule_chembl_id": "", "pref_name": "", "max_phase": None, "first_approval": None, "mechanisms": []}
    try:
        r = requests.get(
            base + "molecule.json",
            params={"pref_name__icontains": name, "limit": 5},
            timeout=60,
            headers={"Accept": "application/json"},
        )
        if r.ok:
            mols = r.json().get("molecules", [])
            if mols:
                best = mols[0]
                out.update(
                    {
                        "found": True,
                        "molecule_chembl_id": best.get("molecule_chembl_id", ""),
                        "pref_name": best.get("pref_name", ""),
                        "max_phase": best.get("max_phase"),
                        "first_approval": best.get("first_approval"),
                    }
                )
                mid = out["molecule_chembl_id"]
                if mid:
                    rm = requests.get(
                        base + "mechanism.json",
                        params={"molecule_chembl_id": mid, "limit": 20},
                        timeout=60,
                        headers={"Accept": "application/json"},
                    )
                    if rm.ok:
                        out["mechanisms"] = [
                            {"mechanism_of_action": m.get("mechanism_of_action"), "action_type": m.get("action_type"), "target_chembl_id": m.get("target_chembl_id"), "max_phase": m.get("max_phase")}
                            for m in rm.json().get("mechanisms", [])
                        ]
    except Exception as exc:
        out["error"] = str(exc)
    save_json(path, out)
    return out


def _pubmed_search(query: str, retmax: int = 5) -> dict[str, Any]:
    key = sha1_short(query)
    path = LIT_DIR / f"pubmed_{key}.json"
    cached = load_json(path)
    if cached is not None:
        return cached
    out: dict[str, Any] = {"query": query, "count": 0, "pmids": [], "titles": [], "journals": [], "dates": []}
    try:
        throttle_ncbi()
        r = requests.get(
            EUTILS + "esearch.fcgi",
            params={"db": "pubmed", "term": query, "retmode": "json", "retmax": retmax, "tool": "alphagenome_rare_disease"},
            timeout=45,
        )
        r.raise_for_status()
        ids = r.json().get("esearchresult", {}).get("idlist", [])
        out["count"] = int(r.json().get("esearchresult", {}).get("count", 0))
        out["pmids"] = ids
        if ids:
            throttle_ncbi()
            rs = requests.get(
                EUTILS + "esummary.fcgi",
                params={"db": "pubmed", "id": ",".join(ids), "retmode": "json", "tool": "alphagenome_rare_disease"},
                timeout=45,
            )
            rs.raise_for_status()
            res = rs.json().get("result", {})
            for pid in ids:
                item = res.get(pid, {})
                out["titles"].append(item.get("title", ""))
                out["journals"].append(item.get("fulljournalname", item.get("source", "")))
                out["dates"].append(item.get("pubdate", ""))
    except Exception as exc:
        out["error"] = str(exc)
    save_json(path, out)
    return out


def variant_literature(rsid: str, variant: str, title: str, gene: str) -> dict[str, Any]:
    """Exact-match novelty check: rsID if present, otherwise literal HGVS c. notation."""
    rsid = str(rsid or "").strip()
    hgvs = title.split(":")[-1].strip() if "c." in title else ""
    if rsid.startswith("rs"):
        q = f'"{rsid}"'
        qtype = "rsid"
    elif hgvs:
        q = f'"{hgvs}"'
        qtype = "hgvs_literal"
    else:
        q = f'"{gene}" AND "{variant}"'
        qtype = "gene_variant"
    res = _pubmed_search(q, retmax=5)
    res["query_type"] = qtype
    res["gene"] = gene
    res["hgvs"] = hgvs
    res["europepmc_count"] = None
    res["europepmc_note"] = ""
    try:
        ep = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": q, "format": "json", "pageSize": 1},
            timeout=5,
        )
        if ep.ok:
            res["europepmc_count"] = ep.json().get("hitCount")
        else:
            res["europepmc_note"] = f"HTTP {ep.status_code}"
    except Exception as exc:
        res["europepmc_note"] = f"unavailable: {type(exc).__name__}"
    return res


def gene_literature(gene: str, disease_terms: str = "cardiomyopathy OR arrhythmia") -> dict[str, Any]:
    q = f'("{gene}"[Title/Abstract]) AND (noncoding OR intronic OR regulatory OR splice OR "variant of uncertain significance") AND ({disease_terms})'
    res = _pubmed_search(q, retmax=5)
    res["query_type"] = "gene"
    res["gene"] = gene
    return res


def run_annotations(cal_df, vus_df):
    """Fetch gene-level drug and literature annotations; variant-level are cached lazily."""
    gene_rows = []
    dg = dgidb_annotations()
    for gene in GENES:
        t = ot_target(gene)
        extra = ot_extra(gene)
        hp = hpo_omim_gene(gene)
        # Fetch mechanism details for top approved/clinical candidates.
        drug_rows = []
        seen = set()
        for cand in t.get("drug_candidates", [])[:12]:
            did = cand["drug_id"]
            if not did or did in seen:
                continue
            seen.add(did)
            mech = ot_drug(did)
            drug_rows.append({**cand, **mech})
        lit = gene_literature(gene)
        gene_rows.append(
            {
                "gene": gene,
                "ensembl_id": t["ensembl_id"],
                "approved_name": t["approved_name"],
                "omim_xrefs": hp.get("omim_ids") or extra.get("omim_xrefs", ""),
                "hgnc_id": extra.get("hgnc_id", ""),
                "entrez_id": hp.get("entrez_id", ""),
                "omim_diseases": "; ".join(f"{d.get('id','')} {d.get('name','')}" for d in hp.get("omim_diseases", [])),
                "hpo_phenotypes": "; ".join(f"{p.get('id','')} {p.get('name','')}" for p in hp.get("phenotypes", [])[:40]),
                "hpo_n_phenotypes": len(hp.get("phenotypes", [])),
                "lof_oe": extra.get("lof_oe"),
                "lof_oe_lower": extra.get("lof_oe_lower"),
                "lof_oe_upper": extra.get("lof_oe_upper"),
                "lof_rank": extra.get("lof_rank"),
                "disease_count": t["disease_count"],
                "top_diseases": "; ".join(f"{d['name']} ({d['score']:.2f})" for d in t["top_diseases"][:5]),
                "drug_candidate_count": t["drug_count"],
                "dgidb_approved_drugs": "; ".join(f"{r['drug_name']} ({r['interaction_score']:.2f})" for r in dg.get(gene, []) if r["approved"])[:800],
                "top_drug_candidates": "; ".join(
                    f"{r.get('drug_name','')} [{r.get('drug_max_stage','')}; {r.get('mechanisms',[{}])[0].get('actionType','') if r.get('mechanisms') else ''}]"
                    for r in drug_rows[:8]
                ),
                "pubmed_gene_noncing_count": lit.get("count", 0),
                "pubmed_gene_query": lit.get("query", ""),
                "pubmed_gene_top_titles": " | ".join(lit.get("titles", [])[:3]),
            }
        )
        time.sleep(0.05)
    import pandas as pd

    pd.DataFrame(gene_rows).to_csv(RESULTS / "gene_annotations.csv", index=False)
    return gene_rows
