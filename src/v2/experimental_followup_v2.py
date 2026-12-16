"""Focused experimental follow-up shortlist and minigene protocol draft.

Selects the six highest-ranked VUS from the v2 VUS shortlist using existing
SpliceAI/Pangolin/Atlas/AG2 evidence plus live AG2 ISM and cell-conditioning
results. No wet-lab work is performed; outputs are a prioritization table and
a protocol draft only.

Run: python -m src.v2.experimental_followup_v2
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from .common_v2 import V2_RESULTS, save_csv, save_json


def build() -> pd.DataFrame:
    short = pd.read_csv(V2_RESULTS / "vus_v2_shortlist.csv", low_memory=False)
    short["exploratory_priority_score"] = pd.to_numeric(short["exploratory_priority_score"], errors="coerce")
    short = short.sort_values("exploratory_priority_score", ascending=False).reset_index(drop=True)
    chosen = short.head(6).copy()

    ism = pd.read_csv(V2_RESULTS / "ag2_ism_summary.csv", low_memory=False)
    ism["is_hep"] = ism["condition"].astype(str) == "CL:0000182"
    ism_rows = []
    for _, r in chosen.iterrows():
        vid = r["variant_id"]
        sub = ism[ism["candidate_id"] == vid]
        d = sub[~sub["is_hep"]]
        h = sub[sub["is_hep"]]
        ism_rows.append({
            "variant_id": vid,
            "ism_disease_target_max_abs_any": float(d["candidate_target_max_abs_any"].max()) if len(d) else None,
            "ism_hepatocyte_target_max_abs_any": float(h["candidate_target_max_abs_any"].max()) if len(h) else None,
            "ism_disease_splice_junctions_abs": float(d["candidate_target_max_abs_splice_junctions"].max()) if len(d) else None,
            "ism_disease_splice_site_usage_abs": float(d["candidate_target_max_abs_splice_site_usage"].max()) if len(d) else None,
            "ism_disease_local_max": bool(d["candidate_is_local_max_target_max_abs_any"].max()) if len(d) else None,
        })
    ism_df = pd.DataFrame(ism_rows)

    cell_path = V2_RESULTS / "cell_conditioning_v2_summary.csv"
    if cell_path.exists():
        cell = pd.read_csv(cell_path, low_memory=False)
        cellp = cell.pivot_table(index="variant_id", columns="condition", values="target_max_abs_lfc", aggfunc="max").reset_index()
        cellp = cellp.rename(columns={"heart_cardiomyocyte": "cell_heart_max_abs_lfc",
                                      "retina_photoreceptor": "cell_retina_max_abs_lfc"})
    else:
        cellp = pd.DataFrame(columns=["variant_id"])

    out = chosen.merge(ism_df, on="variant_id", how="left").merge(cellp, on="variant_id", how="left")
    out.insert(0, "priority_rank", range(1, len(out) + 1))
    keep = [
        "priority_rank", "variant_id", "gene", "title", "clinvar_class", "mechanistic_class",
        "chrom", "pos", "ref", "alt", "distance_to_splice", "intron_number", "nearest_exon_number",
        "splice_side", "adjacent_exon_length_bp", "transcript_id", "spliceai_max", "spliceai_ag",
        "spliceai_al", "spliceai_dg", "spliceai_dl", "pangolin_max", "pangolin_gain", "pangolin_loss",
        "atlas_splice_junctions_gene_max_abs", "atlas_splice_site_usage_gene_max_abs",
        "ag2_disease_splice_max_abs", "ag2_liver_splice_max_abs",
        "ism_disease_target_max_abs_any", "ism_hepatocyte_target_max_abs_any",
        "ism_disease_splice_junctions_abs", "ism_disease_splice_site_usage_abs",
        "ism_disease_local_max", "cell_heart_max_abs_lfc", "cell_retina_max_abs_lfc",
        "exploratory_priority_score",
    ]
    out = out[[c for c in keep if c in out.columns]]
    save_csv(V2_RESULTS / "experimental_followup_v2_shortlist.csv", out)

    # Markdown protocol draft.
    lines = [
        "# Focused experimental follow-up (v2)",
        "",
        "**Status:** computational prioritization and protocol draft only. No minigene, RT-PCR, or reporter assay was performed in this environment.",
        "",
        "## Selection",
        "",
        "Top six VUS from `results/v2/vus_v2_shortlist.csv` ranked by the existing exploratory priority score (SpliceAI, Pangolin, Atlas, and live AG2 disease/control evidence). All six also have live AG2 ISM results (7 bp window, disease and hepatocyte conditions); the first four have cell-conditioning LFC results. Priority is exploratory and not clinical evidence.",
        "",
        "| Rank | Gene | Variant | Class | Region | SpliceAI | Pangolin | Atlas junction | AG2 disease splice | AG2 ISM disease max | Cell heart LFC | Cell retina LFC |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in out.iterrows():
        def fmt(v):
            try:
                if pd.isna(v):
                    return "NA"
                return f"{float(v):.3f}"
            except Exception:
                return str(v)
        lines.append(
            f"| {int(r['priority_rank'])} | {r['gene']} | {r['title']} (`{r['variant_id']}`) | "
            f"{r['mechanistic_class']} | {fmt(r.get('distance_to_splice'))} bp from splice | "
            f"{fmt(r.get('spliceai_max'))} | {fmt(r.get('pangolin_max'))} | "
            f"{fmt(r.get('atlas_splice_junctions_gene_max_abs'))} | "
            f"{fmt(r.get('ag2_disease_splice_max_abs'))} | "
            f"{fmt(r.get('ism_disease_target_max_abs_any'))} | "
            f"{fmt(r.get('cell_heart_max_abs_lfc'))} | {fmt(r.get('cell_retina_max_abs_lfc'))} |"
        )
    lines += [
        "",
        "## Recommended minigene assay design",
        "",
        "For each candidate, use a two-exon (or three-exon for intronic variants) minigene in a splicing reporter backbone (for example pSPL3 or a comparable vector) in HEK293T and HeLa cells; include the wild-type allele, the candidate allele, an empty-vector control, and a known splice-altering positive control from the same gene where available (for example an expert-panel canonical splice variant from ClinVar). For deep-intronic candidates, include the variant plus sufficient flanking intron and both adjacent exons so that any cryptic exon or pseudoexon can be detected; if the full intron is too large, tile the region in overlapping constructs and state the construct boundaries.",
        "",
        "Readout: extract total RNA at 48-72 h, DNase-treat, reverse-transcribe with vector-specific primers, and analyze RT-PCR products by capillary electrophoresis or sequencing. Report percent spliced in (PSI) for the target exon and any cryptic exon/pseudoexon, in at least three biological replicates, with primer sequences and construct coordinates. Confirm aberrant products by Sanger or amplicon sequencing. A candidate is supported only if the mutant construct reproducibly changes splicing relative to wild type and the effect is not seen with empty vector.",
        "",
        "## Candidate-specific notes",
        "",
    ]
    for _, r in out.iterrows():
        lines.append(f"- **{r['gene']} {r['title']}** (`{r['variant_id']}`): {r['mechanistic_class']}, distance-to-splice `{r.get('distance_to_splice')}` bp. SpliceAI `{r.get('spliceai_max')}`, Pangolin `{r.get('pangolin_max')}`, Atlas junction `{r.get('atlas_splice_junctions_gene_max_abs')}`, AG2 disease splice `{r.get('ag2_disease_splice_max_abs')}`, AG2 ISM disease max `{r.get('ism_disease_target_max_abs_any')}`. Use the candidate-specific construct and confirm the predominant transcript change by sequencing.")
    lines += [
        "",
        "## Limits",
        "",
        "- Minigene constructs can misrepresent native chromatin, splicing kinetics, and tissue-specific factors; a negative minigene result does not prove the variant is benign, and a positive result still requires clinical and segregation evidence.",
        "- Deep-intronic variants can act through cryptic splice sites or pseudoexons far from the variant; construct design should include the relevant intronic context and be validated with RNA from an appropriate disease-relevant cell model if available.",
        "- No experimental result is claimed here; this file is a plan for wet-lab follow-up.",
        "",
    ]
    (V2_RESULTS / "EXPERIMENTAL_FOLLOWUP_V2.md").write_text("\n".join(lines), encoding="utf-8")
    meta = {
        "n_candidates": int(len(out)),
        "selection": "top 6 VUS by existing exploratory_priority_score",
        "assay": "minigene / RT-PCR / junction sequencing; not performed",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json(V2_RESULTS / "experimental_followup_v2_summary.json", meta)
    print(meta, flush=True)
    return out


if __name__ == "__main__":
    build()
