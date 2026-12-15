"""Triangulate AlphaGenome predictions, genetics, phenotype, novelty, and drugs."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .annotations import ot_drug, ot_target, run_annotations, variant_literature
from .calibrate import AG2_FEATURES, fit_model, load_ag2_wide, _matrix, youden_threshold
from .common import DISEASE_LABEL, RESULTS

INHIBITOR_WORDS = ("inhibitor", "blocker", "antagonist", "inverse agonist", "degron", "degrader", "negative")
ACTIVATOR_WORDS = ("activator", "agonist", "opener", "positive allosteric", "potentiator", "stimulator", "stabilizer")

# Non-directional phenotype-level or literature-supported hypotheses. These are
# recorded explicitly as not being direct direction matches from OpenTargets.
CURATED_DRUGS: dict[str, list[dict[str, str]]] = {
    "RYR2": [
        {
            "drug_name": "FLECAINIDE",
            "action_type": "BLOCKER",
            "mechanism_of_action": "RyR2 channel open-probability reduction (class IC antiarrhythmic; CPVT literature)",
            "max_stage": "APPROVAL",
            "source": "curated pharmacology (not returned in OpenTargets target drug list)",
            "note": "Matches RYR2 GoF/leak CPVT mechanism; may be direction-opposite if the variant causes loss of RyR2 function.",
        },
        {
            "drug_name": "NADOLOL / PROPRANOLOL",
            "action_type": "BETA_BLOCKER",
            "mechanism_of_action": "Beta-adrenergic suppression of RyR2-mediated calcium leak (CPVT standard of care)",
            "max_stage": "APPROVAL",
            "source": "curated pharmacology (phenotype-level, not RyR2-selective)",
            "note": "Phenotype-level standard of care; not a gene-specific direction match.",
        },
    ],
    "MYBPC3": [
        {
            "drug_name": "NONE IDENTIFIED",
            "action_type": "NONE",
            "mechanism_of_action": "No FDA-approved direct MYBPC3 (or cardiac myosin-binding protein C) activator/splicing modulator found in OpenTargets/DGIdb/ChEMBL queries",
            "max_stage": "--",
            "source": "OpenTargets target query returned 0 drug candidates",
            "note": "No direction-matched repurposing hypothesis generated.",
        }
    ],
    "LMNA": [
        {
            "drug_name": "NONE IDENTIFIED",
            "action_type": "NONE",
            "mechanism_of_action": "No FDA-approved direct LMNA lamin A/C modulator found in OpenTargets/DGIdb/ChEMBL queries",
            "max_stage": "--",
            "source": "OpenTargets target query returned 0 drug candidates",
            "note": "No direction-matched repurposing hypothesis generated.",
        }
    ],
    "PKP2": [
        {
            "drug_name": "NONE IDENTIFIED",
            "action_type": "NONE",
            "mechanism_of_action": "No FDA-approved direct PKP2 plakophilin-2 modulator found in OpenTargets/DGIdb/ChEMBL queries",
            "max_stage": "--",
            "source": "OpenTargets target query returned 0 drug candidates",
            "note": "No direction-matched repurposing hypothesis generated.",
        }
    ],
}


def _action_class(action_type: str, mechanism: str = "") -> str:
    text = f"{action_type or ''} {mechanism or ''}".lower()
    if any(w in text for w in INHIBITOR_WORDS):
        return "inhibitor-like"
    if any(w in text for w in ACTIVATOR_WORDS):
        return "activator-like"
    return "other"


def _direction_class(mechanism: str) -> str:
    m = (mechanism or "").lower()
    if "loss" in m or "reduced" in m or "splicing" in m:
        return "LOF"
    if "gain" in m or "increased" in m or "up" in m:
        return "GOF"
    return "UNCERTAIN"


def _direction_fit(action_class: str, direction_class: str) -> str:
    if action_class == "other" or direction_class == "UNCERTAIN":
        return "requires direction confirmation"
    if direction_class == "LOF":
        return "direction-compatible (activator-like)" if action_class == "activator-like" else "opposite direction (inhibitor-like in predicted LOF)"
    if direction_class == "GOF":
        return "direction-compatible (inhibitor-like)" if action_class == "inhibitor-like" else "opposite direction (activator-like in predicted GOF)"
    return "requires direction confirmation"


def _fill_cols(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if c not in df.columns:
            df[c] = 0.0


def run_triangulation() -> pd.DataFrame:
    cal = pd.read_csv(RESULTS / "calibration_scored.csv").loc[:, lambda d: ~d.columns.duplicated()]
    short = pd.read_csv(RESULTS / "vus_shortlist.csv").loc[:, lambda d: ~d.columns.duplicated()]
    ag2 = pd.read_csv(RESULTS / "vus_ag2_summary.csv").loc[:, lambda d: ~d.columns.duplicated()]
    ag2_wide = load_ag2_wide(RESULTS / "vus_ag2_summary.csv")
    df = short.merge(ag2_wide, on="variant_id", how="left")
    df = df.loc[:, ~df.columns.duplicated()].copy()

    y = (cal["clinvar_class"] == "PLP").astype(int).to_numpy()

    # Atlas model
    atlas_cols = ["avi_phred", "fi_MERGED_SPLICING", "atlas_splice_junctions_gene_max_abs", "atlas_rna_seq_gene_max_abs"]
    _fill_cols(cal, atlas_cols)
    _fill_cols(df, atlas_cols)
    Xa = _matrix(cal, atlas_cols)
    Xa[:, 0] = pd.to_numeric(cal["avi_phred"], errors="coerce").fillna(0).to_numpy()
    m_atlas = fit_model(Xa, y)
    Xs_a = _matrix(df, atlas_cols)
    Xs_a[:, 0] = pd.to_numeric(df["avi_phred"], errors="coerce").fillna(0).to_numpy()
    df["atlas_composite_prob"] = m_atlas.predict_proba(Xs_a)[:, 1]

    # AG2 heart/liver models
    heart_cols = [f"heart_{c}" for c in AG2_FEATURES]
    liver_cols = [f"liver_{c}" for c in AG2_FEATURES]
    _fill_cols(cal, heart_cols + liver_cols)
    _fill_cols(df, heart_cols + liver_cols)
    m_heart = fit_model(_matrix(cal, heart_cols), y)
    m_liver = fit_model(_matrix(cal, liver_cols), y)
    df["ag2_heart_prob"] = m_heart.predict_proba(_matrix(df, heart_cols))[:, 1]
    df["ag2_liver_prob"] = m_liver.predict_proba(_matrix(df, liver_cols))[:, 1]

    delta_cols = ["splice_junction_abs", "splice_usage_abs", "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs"]
    Xd = np.column_stack([
        pd.to_numeric(cal[f"heart_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float)
        - pd.to_numeric(cal[f"liver_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float)
        for c in delta_cols
    ])
    m_delta = fit_model(Xd, y)
    Xsd = np.column_stack([
        pd.to_numeric(df[f"heart_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float)
        - pd.to_numeric(df[f"liver_{c}"], errors="coerce").fillna(0).to_numpy(dtype=float)
        for c in delta_cols
    ])
    df["ag2_delta_prob"] = m_delta.predict_proba(Xsd)[:, 1]

    # Integrated rank: AG2 heart evidence primary, plus cell-type delta and Atlas.
    df["integrated_score"] = 0.55 * df["ag2_heart_prob"] + 0.20 * df["ag2_delta_prob"] + 0.25 * df["atlas_composite_prob"]
    df = df.sort_values(["integrated_score", "ag2_heart_prob", "avi_phred"], ascending=[False, False, False]).reset_index(drop=True)
    df["final_rank"] = np.arange(1, len(df) + 1)

    # Direction call from AG2 heart effect signs.
    junctions = pd.to_numeric(df.get("heart_splice_junction_abs"), errors="coerce").fillna(0).to_numpy()
    rna_abs = pd.to_numeric(df.get("heart_rna_lfc_abs"), errors="coerce").fillna(0).to_numpy()
    rna_raw = pd.to_numeric(df.get("heart_rna_lfc_raw"), errors="coerce").fillna(0).to_numpy()
    chrom = pd.to_numeric(df.get("heart_chromatin_max_abs"), errors="coerce").fillna(0).to_numpy()
    contact = pd.to_numeric(df.get("heart_contact_maps_abs"), errors="coerce").fillna(0).to_numpy()
    directions: list[str] = []
    for i in range(len(df)):
        sj, ra, rr = junctions[i], rna_abs[i], rna_raw[i]
        if sj >= 0.5 and ra >= 0.05:
            directions.append("Splicing disruption with reduced RNA (loss-of-function)" if rr < 0 else "Splicing disruption with increased RNA (complex/gain-of-expression)")
        elif sj >= 0.5:
            directions.append("Splicing disruption (putative loss-of-function)")
        elif ra >= 0.10:
            directions.append("Reduced RNA expression (putative loss-of-function)" if rr < 0 else "Increased RNA expression (putative gain-of-function)")
        elif chrom[i] >= 0.05 or contact[i] >= 0.001:
            directions.append("Chromatin/contact effect only (direction uncertain)")
        else:
            directions.append("Weak/no effect at call threshold (direction uncertain)")
    df["mechanism_direction"] = directions
    df["direction_class"] = df["mechanism_direction"].map(_direction_class)

    # Gene annotation merge
    gene_ann = pd.read_csv(RESULTS / "gene_annotations.csv")
    keep_gene = [c for c in ["gene", "omim_xrefs", "omim_diseases", "hpo_n_phenotypes", "hpo_phenotypes", "lof_oe", "lof_rank", "top_diseases", "dgidb_approved_drugs"] if c in gene_ann.columns]
    ga = gene_ann[keep_gene].copy()
    ga["omim_diseases"] = ga.get("omim_diseases", "").fillna("").astype(str)
    ga["hpo_phenotypes"] = ga.get("hpo_phenotypes", "").fillna("").astype(str).str.slice(0, 800)
    ga["top_diseases"] = ga.get("top_diseases", "").fillna("").astype(str)
    ga["dgidb_approved_drugs"] = ga.get("dgidb_approved_drugs", "").fillna("").astype(str).str.slice(0, 300)
    df = df.merge(ga, on="gene", how="left")
    df["omim_xrefs"] = df.get("omim_xrefs", "").fillna("")

    # Phenotype match (specific vs generic ClinVar condition)
    pheno_terms = {
        "hypertrophic": "hypertrophic cardiomyopathy",
        "dilated": "dilated cardiomyopathy",
        "long qt": "long QT syndrome",
        "brugada": "Brugada syndrome",
        "arrhythmogenic": "arrhythmogenic right ventricular",
        "catecholaminergic": "catecholaminergic polymorphic",
        "sick sinus": "sick sinus",
        "sudden infant": "sudden infant death",
        "charcot": "Charcot-Marie-Tooth",
        "cardiomyopathy": "cardiomyopathy",
        "arrhythmia": "arrhythmia",
    }

    def pheno_match(row: Any) -> str:
        cond = str(row.get("condition", "") or "").lower()
        omim = str(row.get("omim_diseases", "") or "").lower()
        hits = [label for key, label in pheno_terms.items() if key in cond and key in omim]
        if hits:
            return "specific phenotype match: " + "; ".join(sorted(set(hits)))
        if cond.strip() in ("", "not provided", "not specified", "cardiovascular phenotype"):
            return "gene-level only (non-specific ClinVar condition)"
        return "gene-level only (condition not matched by keyword; review ClinVar/OMIM)"

    df["phenotype_match"] = df.apply(pheno_match, axis=1)

    # Literature novelty checks for each shortlisted variant
    lit_rows = []
    for _, r in df.iterrows():
        rsid = r.get("rsid")
        rsid = "" if pd.isna(rsid) else str(rsid)
        lit = variant_literature(rsid, r["variant_id"], str(r.get("title", "")), r["gene"])
        lit_rows.append(
            {
                "gene": r["gene"],
                "variant_id": r["variant_id"],
                "rsid": rsid,
                "clinvar_vcv": r.get("clinvar_vcv", ""),
                "title": r.get("title", ""),
                "query_type": lit.get("query_type", ""),
                "pubmed_query": lit.get("query", ""),
                "pubmed_count": lit.get("count", 0),
                "pmids": ";".join(lit.get("pmids", [])),
                "titles": " | ".join(lit.get("titles", [])),
                "dates": ";".join(str(x) for x in lit.get("dates", [])),
                "europepmc_count": lit.get("europepmc_count"),
                "europepmc_note": lit.get("europepmc_note", ""),
                "novelty_note": (
                    f"no exact PubMed hit ({lit.get('query_type','')}); ClinVar VCV shows uncertain significance; EuropePMC="
                    + (str(lit.get("europepmc_count")) if lit.get("europepmc_count") is not None else lit.get("europepmc_note", "unavailable"))
                    if int(lit.get("count", 0) or 0) == 0
                    else "exact-term PubMed hits exist; inspect titles for variant-specific evidence"
                ),
            }
        )
    lit_df = pd.DataFrame(lit_rows)
    lit_df.to_csv(RESULTS / "variant_literature_checks.csv", index=False)
    lit_count = dict(zip(lit_df["variant_id"], lit_df["pubmed_count"]))
    df["pubmed_variant_count"] = df["variant_id"].map(lit_count).fillna(0).astype(int)

    # Drug candidates and direction matching
    drug_rows: list[dict[str, Any]] = []
    genes = sorted(df["gene"].unique().tolist())
    for gene in genes:
        t = ot_target(gene)
        seen = set()
        idx = 0
        for cand in t.get("drug_candidates", []):
            did = cand.get("drug_id", "")
            if not did or did in seen:
                continue
            seen.add(did)
            idx += 1
            if idx > 10:
                break
            mech = ot_drug(did)
            mechs = mech.get("mechanisms", []) or []
            primary = mechs[0] if mechs else {}
            action_type = primary.get("actionType", "") or ""
            moa = primary.get("mechanismOfAction", "") or ""
            action_cls = _action_class(action_type, moa)
            drug_rows.append(
                {
                    "gene": gene,
                    "drug_name": cand.get("drug_name", ""),
                    "chembl_id": did,
                    "max_stage": mech.get("maximum_clinical_stage", "") or cand.get("drug_max_stage", ""),
                    "action_type": action_type,
                    "mechanism_of_action": moa,
                    "action_class": action_cls,
                    "source": "OpenTargets / ChEMBL",
                    "note": "",
                }
            )
        for c in CURATED_DRUGS.get(gene, []):
            drug_rows.append(
                {
                    "gene": gene,
                    "drug_name": c["drug_name"],
                    "chembl_id": "",
                    "max_stage": c["max_stage"],
                    "action_type": c["action_type"],
                    "mechanism_of_action": c["mechanism_of_action"],
                    "action_class": _action_class(c["action_type"], c["mechanism_of_action"]),
                    "source": c["source"],
                    "note": c["note"],
                }
            )
    drugs = pd.DataFrame(drug_rows)
    if not drugs.empty:
        dir_by_gene = df.groupby("gene")["direction_class"].agg(lambda s: s.mode().iloc[0]).to_dict()
        mech_by_gene = df.groupby("gene")["mechanism_direction"].agg(lambda s: s.mode().iloc[0]).to_dict()
        drugs["variant_direction_class"] = drugs["gene"].map(dir_by_gene)
        drugs["variant_mechanism_summary"] = drugs["gene"].map(mech_by_gene)
        drugs["direction_fit"] = [
            ("phenotype-level only; " + ("inhibitor-like" if r["action_class"] == "inhibitor-like" else "mechanism not direction-specific"))
            if r["source"] != "OpenTargets / ChEMBL"
            else _direction_fit(r["action_class"], r["variant_direction_class"])
            for _, r in drugs.iterrows()
        ]
        # For non-direct sources append explicit note
        drugs["direction_fit"] = drugs.apply(
            lambda r: (r["direction_fit"] + "; " + str(r.get("note", ""))).strip("; ") if r["source"] != "OpenTargets / ChEMBL" else r["direction_fit"],
            axis=1,
        )
    drugs.to_csv(RESULTS / "drug_leads.csv", index=False)

    # Build per-variant drug summary: only direction-compatible or phenotype-level candidates
    summary_rows = []
    for _, r in df.iterrows():
        g = r["gene"]
        sub = drugs[drugs["gene"] == g] if not drugs.empty else pd.DataFrame()
        if sub.empty:
            direct = []
            phenotype = []
            none_text = "none"
        else:
            direct = sub[sub["direction_fit"].astype(str).str.startswith("direction-compatible")]["drug_name"].tolist()
            phenotype = sub[sub["source"] != "OpenTargets / ChEMBL"]["drug_name"].tolist()
            none_text = "none" if not direct and not phenotype else ""
        summary_rows.append(
            {
                "direction_matched_drugs": "; ".join(direct[:6]) if direct else none_text,
                "phenotype_level_drugs": "; ".join(dict.fromkeys(phenotype))[:300] if phenotype else none_text,
            }
        )
    sdf = pd.DataFrame(summary_rows)
    for c in sdf.columns:
        df[c] = sdf[c].values

    # Add compact effect track names
    for c in [
        "heart_splice_junction_raw", "heart_splice_junction_track",
        "heart_rna_lfc_raw", "heart_rna_lfc_track", "heart_rna_expressed",
        "heart_chromatin_max_abs", "heart_contact_maps_abs",
        "liver_splice_junction_abs", "liver_rna_lfc_abs",
    ]:
        if c not in df.columns:
            df[c] = np.nan

    df.to_csv(RESULTS / "vus_final_ranked.csv", index=False)

    # Compact triangulation table for report
    compact_cols = [
        "final_rank", "gene", "variant_id", "rsid", "clinvar_vcv", "title", "condition",
        "gnomad_found", "gnomad_af_max", "avi_raw", "avi_phred", "atlas_rank",
        "atlas_composite_prob", "ag2_heart_prob", "ag2_liver_prob", "ag2_delta_prob",
        "integrated_score", "mechanism_direction", "direction_class",
        "heart_splice_junction_raw", "heart_rna_lfc_raw", "heart_rna_expressed",
        "heart_rna_lfc_track", "phenotype_match", "omim_xrefs", "pubmed_variant_count",
        "direction_matched_drugs", "phenotype_level_drugs",
    ]
    compact = df[[c for c in compact_cols if c in df.columns]].copy()
    compact.to_csv(RESULTS / "top_variants_triangulation.csv", index=False)
    print("[triangulate] saved", RESULTS / "vus_final_ranked.csv", "rows", len(df), flush=True)
    print(compact.to_string(index=False), flush=True)
    return df


if __name__ == "__main__":
    run_triangulation()
