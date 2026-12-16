# v2 computational research modules

Local upgrade of the v1.0.1 AlphaGenome non-coding VUS analysis. The published v1 snapshot in
`data/` and `figures/` is read-only; v2 writes only to `src/v2/`, `cache/v2/`, `results/v2/`,
and `figures_v2/`. v2 code, summary results, and figures are tracked in this repository; raw caches remain ignored.

## Environment
- Python 3.14, `alphagenome==2.1.0`, pandas 3.0.3, scikit-learn 1.9.0.
- `ALPHA_GENOME_API_KEY` (or `ALPHAGENOME_API_KEY`) is read from the environment only. It is
  never hardcoded, printed, or written to disk. Pass it inline per command.
- `cellxgene-census` is not installed; installing it into the global environment would downgrade
  pandas 3.0.3 to 2.3.3 and add numba/tiledbsoma. Instead, `cell_ref_v2.py` downloads two small
  public human CELLxGENE Discover H5AD datasets and prepares 256-cell AnnData references for heart
  cardiomyocytes and retinal photoreceptors. Live cell-conditioning scoring still needs
  `ALPHA_GENOME_API_KEY`; status is recorded in `results/v2/cell_conditioning_status.json`.

## Modules
| Module | Purpose |
|---|---|
| `common_v2.py` | Paths, 12-gene panel, conditions, cached HTTP helpers, VEP/gnomAD parsers. |
| `transcripts_v2.py` | Ensembl MANE Select transcript models and mechanistic geometry classifier. |
| `clinvar_v2.py` | Full ClinVar non-coding pull (SNVs and 1–50 bp indels). |
| `prep_clinvar_gnomad.py` | Reclassification, indel VCF anchoring via UCSC, targeted gnomAD v4 annotation. |
| `build_cohorts.py` | Stratified calibration, AG2 subset, VUS, and indel cohorts. |
| `external_v2.py` | Ensembl VEP SpliceAI/CADD, Broad AVI/Pangolin lookups, live Atlas raw features, UCSC conservation. |
| `run_external_calibration.py` | External baseline annotation for the calibration SNV cohort. |
| `ag2_v2.py` | Cached live AlphaGenome v2 extended scoring (`score_variant`; reuses v1 cache read-only). |
| `run_ag2_subset.py` | Scores the v2 AG2 calibration subset live. |
| `calibration_v2.py` | Stratified AUROC/PR-AUC with bootstrap CIs, paired bootstrap comparisons, nested-CV logistic models, calibration curves, figures. |
| `mechanistic_v2.py` | Track-based exon PSI reconstruction for the 20 v1 shortlisted VUS and deep-intronic hypothesis test. |
| `enhancer_v2.py` | 100 kb input-gradient enhancer maps and distance decay for all 12 genes (disease vs hepatocyte). |
| `vus_v2.py` | AVI lookup for all rare VUS, then SpliceAI/Atlas/AG2 deep scoring of selected VUS. |
| `indel_v2.py` | VEP SpliceAI/CADD for non-coding indels plus focused live AG2 scoring. |
| `literature_v2.py` | PubMed and MaveDB triage (EuropePMC endpoint timed out and is skipped by default). |
| `gtex_v2.py` | Systematic GTEx v10 eQTL/sQTL lookup for calibration, VUS, and shortlist variants. |
| `ism_motif_v2.py` | JASPAR 2024 PWM motif attribution and local sequence-level in-silico mutagenesis. |
| `cis_haplotype_v2.py` | Phased 1000 Genomes cis/trans haplotype counts for same-gene variant pairs (10 kb window). |
| `cell_ref_v2.py` | Prepares 256-cell human heart cardiomyocyte and retinal photoreceptor AnnData references from public CELLxGENE H5AD files. |
| `cell_conditioning_v2.py` | Live AlphaGenome v2 cell-conditioning scoring using the prepared references; needs API key. |
| `ag2_ism_v2.py` | Live AlphaGenome v2 in-silico mutagenesis (7 bp window, three scorers) around the 33 motif candidates in disease and hepatocyte conditions. |
| `independent_validation_v2.py` | Temporal reclassification check, ClinGen expert-panel validation cohort, external/live AG2 scoring, and AUROC metrics with overlap caveats. |
| `deep_intronic_v2.py` | Expanded deep-intronic SNV cohort with gnomAD rarity, 1:1 matched rare B/LB controls, external/live AG2 scores, and exploratory metrics. |
| `deep_intronic_ism_v2.py` | Wider 21 bp live AG2 ISM and cell-conditioned ISM on selected deep-intronic candidates plus a matched B/LB control. |
| `functional_search_v2.py` | PubMed public functional-data search (minigene/MPRA/deep-intronic/RNA-seq) plus MaveDB summary. |
| `experimental_followup_v2.py` | Top-six VUS minigene shortlist and experimental protocol draft (no wet-lab work). |
| `external_mfass_v2.py` | Independent MFASS high-throughput splicing benchmark: published SpliceAI/Pangolin scores on 27,733 labeled SNVs; Atlas AVI lookup and live AG2 disease vs hepatocyte on a 500-variant stratified subset (250 SDV/250 non-SDV). |
| `expanded_expert_panel_v2.py` | Out-of-panel ClinGen expert-panel noncoding SNVs from 11 related cardiomyopathy/retinal genes; XML evidence-code parsing; external scoring and metrics. |
| `clinvar_evidence_v2.py` | Parses ClinVar VCV submission comments/attributes for ACMG criteria (PP3/BP4) in the 209 primary calibration SNVs; tests circularity subsets. |
| `literature_experimental_v2.py` | Curated literature minigene/RT-PCR experimental labels (ABCA4 19-variant series plus USH2A/CEP290 positive controls) and external/live AG2 scoring. |
| `logo_cv_v2.py` | Leave-one-gene-out cross-validation for nested logistic composites. |
| `full_deep_intronic_v2.py` | Unselected full-cohort evaluation of all 1,728 deep-intronic SNVs (SpliceAI/CADD all, Broad AVI lookup all, Pangolin via local full-coverage merge, AG2 matched 78 plus 600 random B/LB expansion). |
| `local_pangolin_v2.py` | Offline open-source Pangolin (`tkzeng/Pangolin`, 12 models, GRCh38, GENCODE v38 MANE, distance 500, mask=False) validation against cached Broad API scores and full 1,728 deep-intronic scoring/merge. |
| `mpra_v2.py` | Kircher et al. 2019 non-splicing regulatory MPRA benchmark: 200-variant stratified subset (100 strong/100 neutral; liver/HepG2 vs non-liver), live AG2 heart/retina/hepatocyte scoring, raw and within-condition z AUROC/PR-AUC/Spearman, paired tissue comparisons, and 40-variant heart/retina single-cell conditioning. |
| `figures_polish_v2.py` | Publication-clean regeneration of `figures_v2/fig1`–`fig8` with shared palette, layout checks, and MPRA figure. |
| `audit_numbers_v2.py` | Automated numeric audit of `BENCHMARK_MANUSCRIPT_V2.md`, `RESULTS_V2.md`, `PUBLIC_FUNCTIONAL_V2.md`, and `EXPERIMENTAL_FOLLOWUP_V2.md` against `results/v2/*.csv` and `*.json`. |
| `ag2_scale_audit_v2.py` | Within-condition raw vs z/rank-normalized AG2 scale audit (disease vs hepatocyte). |
| `ag2_positive_control_v2.py` | GTEx v10 heart- and liver-specific eQTL positive controls scored with live AG2 disease vs hepatocyte and cell conditioning. |
| `calibration_ag2_full_v2.py` | Completes live AG2 scoring of all 209 primary rare calibration SNVs and recomputes paired comparisons/nested CV on full n=209. |
| `summary_fig_v2.py` | Builds `figures_v2/fig6_gtex_motif_cis.png` summarizing GTEx, motif ISM, and cis-haplotype results. |
| `live_fig_v2.py` | Builds `figures_v2/fig7_live_ag2.png` summarizing live cell conditioning and AG2 ISM. |
| `audit.py` | SDK, interpretation modules, and public endpoint audit. |

## Run order (with key inline where needed)
```bash
python -m src.v2.transcripts_v2
python -m src.v2.clinvar_v2
python -m src.v2.prep_clinvar_gnomad --reclassify-only
python -m src.v2.build_cohorts
ALPHA_GENOME_API_KEY='...' python -m src.v2.run_external_calibration
ALPHA_GENOME_API_KEY='...' python -m src.v2.run_ag2_subset
python -m src.v2.calibration_v2
ALPHA_GENOME_API_KEY='...' python -m src.v2.mechanistic_v2
ALPHA_GENOME_API_KEY='...' python -m src.v2.enhancer_v2
ALPHA_GENOME_API_KEY='...' python -m src.v2.vus_v2
ALPHA_GENOME_API_KEY='...' python -m src.v2.indel_v2
python -m src.v2.literature_v2
python -m src.v2.gtex_v2
python -m src.v2.ism_motif_v2
python -m src.v2.cis_haplotype_v2 --workers 8 --max-distance 10000
python -m src.v2.cell_ref_v2
python -m src.v2.cell_conditioning_v2 --dry-run
python -m src.v2.summary_fig_v2
python -m src.v2.live_fig_v2
# Optional slow Pangolin fill for rate-limited calibration variants and VUS shortlist:
python -m src.v2.external_v2 --retry-pangolin --delay 9 --cooldown 180 --max-attempts 2
python -m src.v2.external_v2 --retry-pangolin-vus --delay 6 --cooldown 120 --max-attempts 2
# Live cell conditioning and live AlphaGenome ISM (key loaded from ALPHA_GENOME_API_KEY):
python -m src.v2.cell_conditioning_v2 --score --top 6
python -m src.v2.ag2_ism_v2 --workers 3
# Follow-up analyses (independent validation, deep-intronic, public functional search, experimental plan):
python -m src.v2.independent_validation_v2 --build
python -m src.v2.independent_validation_v2 --external
python -m src.v2.independent_validation_v2 --ag2 --workers 4
python -m src.v2.independent_validation_v2 --analyze
# Follow-up fixes (independent experimental benchmark, full deep cohort, scale audit, full AG2 coverage):
python -m src.v2.external_mfass_v2
python -m src.v2.expanded_expert_panel_v2
python -m src.v2.clinvar_evidence_v2
python -m src.v2.literature_experimental_v2 --build
python -m src.v2.literature_experimental_v2 --score --analyze
python -m src.v2.logo_cv_v2
python -m src.v2.calibration_ag2_full_v2 --score --analyze --workers 4
python -m src.v2.ag2_scale_audit_v2
python -m src.v2.ag2_positive_control_v2
python -m src.v2.full_deep_intronic_v2 --external --workers 4
python -m src.v2.full_deep_intronic_v2 --pangolin-subset --n-pangolin 300
python -m src.v2.full_deep_intronic_v2 --ag2-extra --n-random 600 --workers 2
python -m src.v2.local_pangolin_v2 --validate 12 --workers 8
python -m src.v2.local_pangolin_v2 --full --workers 14 --torch-threads 1
python -m src.v2.local_pangolin_v2 --merge
python -m src.v2.full_deep_intronic_v2 --analyze
python -m src.v2.mpra_v2 --build
python -m src.v2.mpra_v2 --score --workers 2
python -m src.v2.mpra_v2 --cell-cond --workers 2
python -m src.v2.mpra_v2 --analyze
python -m src.v2.figures_polish_v2
python -m src.v2.audit_numbers_v2
python -m src.v2.deep_intronic_v2 --build
python -m src.v2.deep_intronic_v2 --external
python -m src.v2.deep_intronic_v2 --retry-pangolin --delay 9
python -m src.v2.deep_intronic_v2 --ag2 --workers 6
python -m src.v2.deep_intronic_v2 --analyze
python -m src.v2.deep_intronic_ism_v2 --run --n-plp 3 --n-blb 1 --workers 2
python -m src.v2.functional_search_v2
python -m src.v2.experimental_followup_v2
python -m src.v2.audit
python verify_v2.py
```

## Honest limits
- Not a clinical test; no wet-lab validation, patient data, or diagnostic use.
- External match cohorts are small and class-imbalanced; canonical P/LP dominates while canonical
  rare B/LB controls are nearly absent. Metrics are reported stratified, with caveats.
- CADD is unavailable for indels through the VEP endpoint used here.
- Raw Atlas `AVI_SCORE_MODEL_FEATURES` is available for SNVs via the live Atlas API, not indels.
- No alpha-fold or sequence-to-function model is trained on AlphaGenome outputs.
- EuropePMC was slow/timed out during this run; literature counts are PubMed-only.
- GTEx v10 has no retina tissue and the API returns only precomputed significant eQTL/sQTL
  associations; absence of a hit is not evidence of no effect.
- `ism_motif_v2.py` is a JASPAR PWM sequence-level ISM, not AlphaGenome `score_ism_variants`.
- `cis_haplotype_v2.py` uses 1000 Genomes phase 3 common variants; rare ClinVar variants are often
  absent and labelled not evaluable. Population phase is not patient phasing.
- Live cell-conditioning scoring (top 6 VUS, heart vs retina) and live AlphaGenome v2 ISM (33 candidates, disease vs hepatocyte) are run when `ALPHA_GENOME_API_KEY` is available. The local `.env` is read from the repo root, its parent, or the grandparent (`C:/CentorSystems/DataX/.env`); no key value is committed.
- `independent_validation_v2.py`: temporal holdout was empty (0 v1-v2 class changes; 0 post-snapshot evaluations). The expert-panel set has 40 rows, but 27/33 expert-panel SNVs overlap the calibration set and only 6 SNVs are new (2 P/LP, 4 VUS, 0 B/LB); it is not a fully independent validation.
- `deep_intronic_v2.py`: the 78-variant cohort (39 P/LP and 39 matched rare B/LB SNVs) is a selected, balanced exploratory cohort; three P/LP variants have gnomAD AF >= 1e-4 and were retained. AUROCs are not prospective clinical validity.
- `functional_search_v2.py`: PubMed/MaveDB literature discovery only; no gene-panel-wide noncoding MPRA/minigene dataset was identified, and public evidence is sparse and variant-specific.
- `experimental_followup_v2.py`: minigene priority list and protocol draft only; no wet-lab assay was performed.
- `external_mfass_v2.py`: MFASS SpliceAI/Pangolin metrics use published precomputed scores (not newly run models); Atlas AVI and live AG2 are on a fixed-seed stratified subset of 500 (250 SDV/250 non-SDV), not all 27,733 variants. AG2 all-gene splice maxima are used because MFASS exons span genes outside the 12-gene panel.
- `expanded_expert_panel_v2.py`: out-of-panel noncoding expert-panel cohort has 108 SNVs (75 P/LP, 28 B/LB, 5 VUS) from 6 genes; it is still ClinVar-derived, Pangolin coverage is partial (38/108), and the PP3/BP4-free subset has no B/LB controls (AUROC not estimable).
- `literature_experimental_v2.py`: curated literature labels are limited to papers with accessible variant-level outcomes; USH2A/CEP290 variants are positive-only; LMNA/MYBPC3 paper PMID 28679633 variant-level tables were not accessible in PMC XML; no eligible RYR2 series was found.
- `full_deep_intronic_v2.py`: unselected deep-intronic metrics cover all 1,728 SNVs for SpliceAI/CADD, Atlas AVI lookup, and Pangolin (368 cached Broad API + 1,360 validated local Pangolin scores); live AG2 covers 678 variants (39 P/LP + 639 B/LB: 78 matched + 600 random B/LB expansion). Exact coverage is in `deep_intronic_v2_full_summary.json` and `local_pangolin_v2_summary.json`.
- `local_pangolin_v2.py`: local Pangolin validation matched cached Broad API scores on 12/12 MANE round-3 comparisons (10/12 overall; two non-MANE lncRNA transcripts absent from GENCODE v38 gave max |difference| 0.004382). No requests were sent to the Broad Pangolin endpoint for the full run.
- `mpra_v2.py`: Kircher et al. 2019 MPRA subset has 200 unique variants (100 strong/100 neutral; 50 per liver/non-liver × strong/neutral stratum; 27 elements, 6 liver/HepG2). AG2 conditions are tissue-context proxies, not matched cell lines. Composite `regulatory_max_abs` is dominated by RNA |LFC| scale; chromatin features (ATAC, CHIP_HISTONE, DNase, CAGE) are reported separately. Cell conditioning used heart/retina single-cell references on a 40-variant subset; no hepatocyte single-cell reference was available.
- `ag2_scale_audit_v2.py`: the 3.5–8.6× hepatocyte-over-disease ratio applies only to splice features (splice junction/max 3.53×, usage 6.67×, site 8.59×). Non-splice features differ: RNA |LFC| 1.30× and any_track_max_abs 0.84×; `verify_v2.py` therefore checks paired ratio >1 only for `splice_*` rows.
- `ag2_positive_control_v2.py`: only 16 GTEx eQTL positive controls were scored; target-gene splice scorers were absent/NaN for these noncoding eQTLs, and no hepatocyte cell-conditioned reference was available. A null/weak tissue-specificity result is reported honestly.
