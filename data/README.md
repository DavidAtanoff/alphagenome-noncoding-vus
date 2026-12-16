# Data dictionary

This directory contains the frozen, public-data analysis snapshot for v1.0.1 (2026-12-15). It contains no patient-level data, no personal identifiers, and no credentials. Total size is well below 100 MB.

## `domain1_cardiomyopathy/`

Result tables and parsed ClinVar working slice for the cardiomyopathy/arrhythmia domain.

| File | Contents |
|---|---|
| `calibration_variants.csv` | 28 calibration controls (14 P/LP, 14 rare B/LB) with gnomAD/rsID annotations |
| `calibration_atlas_scores.csv` | Atlas AVI, feature-importance, and track summaries |
| `calibration_ag2_summary.csv` | Live AlphaGenome 2 heart and hepatocyte summaries |
| `calibration_scored.csv` | Merged calibration table with composite probabilities and delta scores |
| `calibration_metrics.csv` | AUROC, PR-AUC, and 95% bootstrap intervals |
| `calibration_summary.json` | Calibration metrics/model summary |
| `vus_screen_variants.csv` | Non-coding VUS selected for Atlas screening |
| `vus_atlas_scores.csv` | Atlas scores for VUS |
| `vus_atlas_ranked_annotated.csv` | Top 30 Atlas-ranked VUS with gnomAD rarity annotations |
| `vus_shortlist.csv` | 12 rare/absent shortlisted VUS |
| `vus_ag2_summary.csv` | Live AlphaGenome 2 heart/hepatocyte summaries for the shortlist |
| `vus_final_ranked.csv` | Full final ranked shortlist with direction, phenotype, literature, drug fields |
| `top_variants_triangulation.csv` | Compact top-candidate table |
| `gene_annotations.csv` | OpenTargets, DGIdb, HPO/OMIM, and gene literature summaries |
| `variant_literature_checks.csv` | Exact PubMed/HGVS/rsID checks and EuropePMC notes |
| `drug_leads.csv` | OpenTargets/ChEMBL plus curated mechanism-level hypotheses and caveats |
| `selection_design.json` | ClinVar selection log |
| `scout_gene_counts.csv` | Raw ClinVar query counts per gene/class |
| `clinvar_parsed_all.csv` | Deduplicated parsed non-coding ClinVar working slice |

## `domain2_retinal_dystrophy/`

Result tables and parsed ClinVar working slice for the inherited retinal dystrophy domain (`ABCA4`, `CEP290`, `USH2A`, `PRPH2`). Files mirror domain 1, with retinal-specific fields (`retina_*`, `liver_*`, `retina_prob`, `liver_prob`, `delta_prob`, `direction_class`, `phenotype_match`). Key files:

- `calibration_variants.csv`, `calibration_scored.csv`, `calibration_metrics.csv`, `calibration_summary.json`
- `vus_screen_variants.csv`, `vus_atlas_ranked_annotated.csv`, `vus_shortlist.csv`, `vus_final_ranked.csv`, `top_variants_triangulation.csv`
- `vus_ag2_summary.csv`, `calibration_ag2_summary.csv`
- `gene_annotations.csv`, `variant_literature_checks.csv`, `drug_leads.csv`
- `clinvar_parsed_all.csv` (528 parsed variant-class records; VUS screen = 68)

## `api_cache/`

Selected raw or summary JSON caches from public APIs, included for provenance/inspection:

- `atlas/`, `second_domain_atlas/` — AlphaGenome Atlas per-variant JSON summaries
- `ag2_summaries/` — live AlphaGenome 2 per-variant/per-condition summary JSONs
- `gnomad/` — gnomAD variant queries
- `ensembl/` — Ensembl overlap/rsID queries
- `opentargets/`, `hpo/`, `literature/`, `dgidb/` — gene/drug/phenotype/literature query caches

These caches are **not** required to inspect the result tables. To rerun the code from scratch, use the environment variable `ALPHA_GENOME_API_KEY` and network access; the pipeline writes its runtime cache to `cache/` in the repository root.

## Notes and limitations

- Database content changes over time; these tables are a snapshot from 2026-12-15.
- `gnomad_found == False` means absent from the gnomAD query; `gnomad_af_max` is the maximum of available exome/genome/joint AF values. Rarity threshold used for selection: `<1e-4`.
- Empty/NaN rsID or drug fields mean no result was returned, not that a variant is absent from all literature or all pharmacology.
- `pubmed_variant_count == 0` is an exact-query result only. EuropePMC results were partly unavailable (`europepmc_note` records timeouts); novelty is not proven.
- These files are research hypotheses only and must never be used for clinical interpretation or medical decisions.
