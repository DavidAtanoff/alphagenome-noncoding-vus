"""Targeted ClinVar retrieval, parsing, and variant selection."""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .common import (
    ALL_SCOUT_GENES,
    CACHE,
    CLINVAR_CACHE,
    CODING_CONSEQUENCES,
    GENES,
    NONCODING_CONSEQUENCES,
    RESULTS,
    VALID_CHROMS,
    load_json,
    save_json,
    sha1_short,
    throttle_ncbi,
)
from .annotations import annotate_gnomad, annotate_rsid

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
NC_CLAUSE = (
    '("intron variant"[molcon] OR "5 prime UTR variant"[molcon] OR '
    '"3 prime UTR variant"[molcon] OR "splice donor variant"[molcon] OR '
    '"splice acceptor variant"[molcon] OR "regulatory region variant"[molcon])'
)
CLASS_TERMS = {
    "VUS": "uncertain_significance[clinsig]",
    "PLP": "(pathogenic[clinsig] OR likely_pathogenic[clinsig])",
    "BLB": "(benign[clinsig] OR likely_benign[clinsig])",
}
RETMAX = {"VUS": 180, "PLP": 120, "BLB": 160}


def _eutils_get(endpoint: str, params: dict[str, Any], cache_path: Path) -> Any:
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    throttle_ncbi()
    import requests

    r = requests.get(
        EUTILS + endpoint,
        params={**params, "tool": "alphagenome_rare_disease", "email": "research@example.org"},
        timeout=45,
    )
    r.raise_for_status()
    data = r.json()
    save_json(cache_path, data)
    return data


def esearch_ids(term: str, retmax: int, cache_path: Path) -> list[str]:
    data = _eutils_get(
        "esearch.fcgi",
        {"db": "clinvar", "term": term, "retmode": "json", "retmax": retmax},
        cache_path,
    )
    return list(data.get("esearchresult", {}).get("idlist", []))


def esearch_count(term: str, cache_path: Path) -> int:
    data = _eutils_get(
        "esearch.fcgi",
        {"db": "clinvar", "term": term, "retmode": "json", "retmax": 0},
        cache_path,
    )
    return int(data.get("esearchresult", {}).get("count", 0))


def fetch_summaries(gene: str, cls: str) -> list[dict[str, Any]]:
    cache_path = CLINVAR_CACHE / f"raw_{cls}_{gene}.json"
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    term = f"({gene}[gene]) AND {CLASS_TERMS[cls]} AND single_gene[prop] AND {NC_CLAUSE}"
    ids = esearch_ids(term, RETMAX[cls], CLINVAR_CACHE / f"ids_{cls}_{gene}.json")
    summaries: list[dict[str, Any]] = []
    for i in range(0, len(ids), 90):
        chunk = ids[i : i + 90]
        data = _eutils_get(
            "esummary.fcgi",
            {"db": "clinvar", "id": ",".join(chunk), "retmode": "json"},
            CLINVAR_CACHE / f"sum_{cls}_{gene}_{i}.json",
        )
        result = data.get("result", {})
        for uid in chunk:
            if uid in result:
                summaries.append(result[uid])
    save_json(cache_path, summaries)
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


def parse_spdi_snv(spdi: str) -> tuple[str, int, str, str] | None:
    if not spdi:
        return None
    parts = spdi.split(":")
    if len(parts) != 4:
        return None
    _, pos0_str, deleted, inserted = parts
    if len(deleted) != 1 or len(inserted) != 1:
        return None
    if deleted.upper() not in "ACGT" or inserted.upper() not in "ACGT":
        return None
    if deleted.upper() == inserted.upper():
        return None
    return "", int(pos0_str) + 1, deleted.upper(), inserted.upper()


def parse_summary(x: dict[str, Any], requested_class: str) -> dict[str, Any] | None:
    if x.get("obj_type") != "single nucleotide variant":
        return None
    vari = (x.get("variation_set") or [{}])[0]
    parsed = parse_spdi_snv(vari.get("canonical_spdi", ""))
    if parsed is None:
        return None
    _, pos, ref, alt = parsed
    locs = vari.get("variation_loc") or []
    grch38 = next((l for l in locs if l.get("assembly_name") == "GRCh38"), None)
    if not grch38:
        return None
    chrom = "chr" + str(grch38.get("chr", "")).replace("chr", "")
    if chrom not in VALID_CHROMS:
        return None
    if int(grch38.get("start", pos)) != pos or int(grch38.get("stop", pos)) != pos:
        return None
    title = str(x.get("title", ""))
    # Some ClinVar summaries carry a non-coding mol-consequence tag even when the
    # variant is a protein-changing coding variant (e.g. c.292G>T (p.Glu98Ter)).
    # Keep the benchmark strictly non-coding by title as well.
    if "(p." in title or "p.=" in title:
        return None
    mol = list(x.get("molecular_consequence_list") or [])
    mol_lower = {m.lower() for m in mol}
    if mol_lower & CODING_CONSEQUENCES:
        return None
    if not (mol_lower & set(NONCODING_CONSEQUENCES)):
        return None
    gc = x.get("germline_classification") or {}
    cls = normalize_class(gc.get("description", ""))
    if cls != requested_class:
        return None
    if cls == "PLP":
        cat = "splice" if ({"splice donor variant", "splice acceptor variant"} & mol_lower) else (
            "intron" if "intron variant" in mol_lower else ("utr" if any("utr" in m for m in mol_lower) else "regulatory")
        )
    else:
        cat = "splice" if ({"splice donor variant", "splice acceptor variant"} & mol_lower) else (
            "intron" if "intron variant" in mol_lower else ("utr" if any("utr" in m for m in mol_lower) else "regulatory")
        )
    traits = []
    for t in gc.get("trait_set") or []:
        name = t.get("trait_name")
        if name and name not in traits:
            traits.append(name)
    return {
        "clinvar_uid": str(x.get("uid", "")),
        "clinvar_vcv": x.get("accession", ""),
        "measure_id": vari.get("measure_id", ""),
        "title": x.get("title", ""),
        "gene": x.get("gene_sort", ""),
        "chrom": chrom,
        "pos": pos,
        "ref": ref,
        "alt": alt,
        "variant_id": f"{chrom}:{pos}:{ref}>{alt}",
        "gnomad_id": f"{chrom.replace('chr', '')}-{pos}-{ref}-{alt}",
        "spdi": vari.get("canonical_spdi", ""),
        "molecular_consequences": "; ".join(mol),
        "consequence_category": cat,
        "clinvar_class": cls,
        "clinvar_significance": gc.get("description", ""),
        "review_status": gc.get("review_status", ""),
        "review_stars": review_stars(gc.get("review_status", "")),
        "condition": "; ".join(traits[:3]),
        "rsid": "",
        "gnomad_found": None,
        "gnomad_af_max": None,
    }


def collect_records() -> pd.DataFrame:
    rows = []
    for gene in GENES:
        for cls in ("PLP", "BLB", "VUS"):
            summaries = fetch_summaries(gene, cls)
            for x in summaries:
                rec = parse_summary(x, cls)
                if rec is not None and rec["gene"] == gene:
                    rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No ClinVar records parsed.")
    df = df.drop_duplicates("variant_id").reset_index(drop=True)
    df["gene_order"] = df["gene"].map({g: i for i, g in enumerate(GENES)})
    return df


def scout_counts() -> pd.DataFrame:
    rows = []
    for gene in ALL_SCOUT_GENES:
        for cls in ("VUS", "PLP", "BLB"):
            term = f"({gene}[gene]) AND {CLASS_TERMS[cls]} AND single_gene[prop] AND {NC_CLAUSE}"
            count = esearch_count(term, CLINVAR_CACHE / f"count_{cls}_{gene}.json")
            rows.append({"gene": gene, "class": cls, "count": count})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "scout_gene_counts.csv", index=False)
    return out


def _annotate_gnomad_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    anns = []
    for row in df.itertuples(index=False):
        a = annotate_gnomad(row.chrom, row.pos, row.ref, row.alt)
        anns.append(
            {
                "gnomad_found": a["gnomad_found"],
                "gnomad_af_max": a["af_max"],
                "gnomad_exome_af": a["exome_af"],
                "gnomad_genome_af": a["genome_af"],
                "gnomad_joint_af": a["joint_af"],
                "gnomad_faf95_popmax": a["faf95_popmax"],
                "gnomad_popmax_pop": a["faf95_popmax_pop"],
                "gnomad_rsids": ";".join(a["rsids"]),
            }
        )
    ann_df = pd.DataFrame(anns)
    overlap = [c for c in ann_df.columns if c in df.columns]
    if overlap:
        df = df.drop(columns=overlap)
    return pd.concat([df.reset_index(drop=True), ann_df], axis=1)


def _add_rsids(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    rsids = []
    for row in df.itertuples(index=False):
        rsids.append(annotate_rsid(row.chrom, row.pos, row.ref, row.alt))
    df = df.copy()
    df["rsid"] = rsids
    return df


def is_rare(af: float | None, found: bool | None) -> bool:
    if found is None or (found is True and af is None):
        return False
    if found is False:
        return True
    return float(af) < 1e-4


def select_calibration(all_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    log: list[dict[str, Any]] = []
    positives = []
    for gene in GENES:
        g = all_df[(all_df.gene == gene) & (all_df.clinvar_class == "PLP")].copy()
        if g.empty:
            log.append({"gene": gene, "stage": "positive", "note": "no parsed P/LP noncoding SNV"})
            continue
        g["hash"] = g.variant_id.map(sha1_short)
        g["cat_priority"] = g.consequence_category.map({"splice": 0, "intron": 1, "utr": 2, "regulatory": 3}).fillna(9)
        g = g.sort_values(["cat_priority", "review_stars", "hash"], ascending=[True, False, True])
        first = g.iloc[0].to_dict()
        positives.append(first)
        rest = g[g.variant_id != first["variant_id"]]
        if not rest.empty:
            if first["consequence_category"] == "splice":
                non_splice = rest[rest.consequence_category != "splice"]
                pick = non_splice.iloc[0].to_dict() if not non_splice.empty else rest.iloc[0].to_dict()
            else:
                splice = rest[rest.consequence_category == "splice"]
                pick = splice.iloc[0].to_dict() if not splice.empty else rest.iloc[0].to_dict()
            positives.append(pick)
        log.append(
            {
                "gene": gene,
                "stage": "positive",
                "parsed": int(len(g)),
                "selected": sum(1 for p in positives if p["gene"] == gene),
            }
        )
    pos_df = pd.DataFrame(positives).drop_duplicates("variant_id") if positives else pd.DataFrame()
    if not pos_df.empty:
        pos_df = _annotate_gnomad_columns(pos_df)

    benign = []
    for gene in GENES:
        gene_pos = pos_df[pos_df.gene == gene] if not pos_df.empty else pd.DataFrame()
        if len(gene_pos) == 0:
            log.append({"gene": gene, "stage": "benign", "note": "skipped: no matched pathogenic controls"})
            continue
        pos_afs = [float(x) for x in gene_pos["gnomad_af_max"].tolist() if pd.notna(x)]
        if not pos_afs:
            pos_afs = [0.0]
        g = all_df[(all_df.gene == gene) & (all_df.clinvar_class == "BLB")].copy()
        if g.empty:
            log.append({"gene": gene, "stage": "benign", "note": "no parsed B/LB noncoding SNV"})
            continue
        g["hash"] = g.variant_id.map(sha1_short)
        g["is_splice"] = (g.consequence_category == "splice").astype(int)
        g = g.sort_values(["is_splice", "review_stars", "hash"], ascending=[True, False, True])
        # Query a small candidate pool per gene, then keep rare/absent variants.
        cand = g.head(12).copy()
        cand = _annotate_gnomad_columns(cand)
        rare = cand[cand.apply(lambda r: is_rare(r["gnomad_af_max"], r["gnomad_found"]), axis=1)].copy()
        if len(rare) < 2:
            # Expand the pool once if needed.
            extra = g.iloc[12:30].copy()
            if not extra.empty:
                extra = _annotate_gnomad_columns(extra)
                extra = extra[extra.apply(lambda r: is_rare(r["gnomad_af_max"], r["gnomad_found"]), axis=1)]
                rare = pd.concat([rare, extra], ignore_index=True)
        if rare.empty:
            log.append({"gene": gene, "stage": "benign", "note": "no rare B/LB candidate found"})
            continue
        rare["af_for_match"] = rare.apply(
            lambda r: 0.0 if (bool(r["gnomad_found"]) is False or pd.isna(r["gnomad_af_max"])) else float(r["gnomad_af_max"]),
            axis=1,
        )

        def cost(row: pd.Series) -> float:
            lc = math.log10(row["af_for_match"] + 1e-6)
            return min(abs(lc - math.log10(a + 1e-6)) for a in pos_afs)

        rare["match_cost"] = rare.apply(cost, axis=1)
        rare = rare.sort_values(["match_cost", "is_splice", "hash"], ascending=[True, True, True])
        n_need = min(2, len(gene_pos))
        picks = rare.head(n_need)
        for _, r in picks.iterrows():
            benign.append(r.to_dict())
        log.append(
            {
                "gene": gene,
                "stage": "benign",
                "pool_queried": int(len(cand)),
                "rare_pool": int(len(rare)),
                "selected": int(len(picks)),
                "selected_afs": [float(x) for x in picks["af_for_match"]],
            }
        )
    ben_df = pd.DataFrame(benign) if benign else pd.DataFrame()
    cal = pd.concat([pos_df, ben_df], ignore_index=True) if not ben_df.empty else pos_df.copy()
    cal["cohort"] = cal["clinvar_class"].map({"PLP": "pathogenic", "BLB": "benign"})
    cal = _add_rsids(cal)
    return cal, log


def select_vus(all_df: pd.DataFrame, per_gene: int = 30) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Select a deterministic Atlas screening slice. gnomAD/rsID are added after Atlas ranking."""
    log = []
    selected = []
    for gene in GENES:
        g = all_df[(all_df.gene == gene) & (all_df.clinvar_class == "VUS")].copy()
        if g.empty:
            log.append({"gene": gene, "parsed": 0, "selected": 0})
            continue
        g["hash"] = g.variant_id.map(sha1_short)
        g = g.sort_values("hash").head(per_gene).copy()
        pick = g.copy()
        selected.append(pick)
        log.append({"gene": gene, "parsed_total": int(len(g)), "selected": int(len(pick))})
    vus = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    return vus, log


def run(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts_path = RESULTS / "scout_gene_counts.csv"
    if force or not counts_path.exists():
        scout_counts()
    all_df = collect_records()
    all_df.to_csv(CACHE / "clinvar_parsed_all.csv", index=False)

    cal_path = RESULTS / "calibration_variants.csv"
    vus_path = RESULTS / "vus_screen_variants.csv"
    design_path = RESULTS / "selection_design.json"
    if force or not cal_path.exists() or not vus_path.exists():
        cal, cal_log = select_calibration(all_df)
        vus, vus_log = select_vus(all_df)
        cal.to_csv(cal_path, index=False)
        vus.to_csv(vus_path, index=False)
        save_json(design_path, {"calibration": cal_log, "vus": vus_log})
    else:
        cal = pd.read_csv(cal_path)
        vus = pd.read_csv(vus_path)
    return all_df, cal, vus


if __name__ == "__main__":
    all_df, cal, vus = run(force=True)
    print("parsed records:", len(all_df), "calibration:", len(cal), "vus:", len(vus))
    print(cal["clinvar_class"].value_counts().to_dict())
