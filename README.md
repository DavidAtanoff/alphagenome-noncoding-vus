# Calibrated Prioritization of Non-Coding Variants of Uncertain Significance with AlphaGenome Atlas and AlphaGenome 2

**A two-domain computational pilot: inherited cardiomyopathy/arrhythmia and inherited retinal dystrophy**

[![GitHub repository](https://img.shields.io/badge/GitHub-alphagenome--noncoding--vus-181717?logo=github)](https://github.com/DavidAtanoff/alphagenome-noncoding-vus)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25263009.svg)](https://doi.org/10.5281/zenodo.25263009)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)

> **Author:** David Atanoff  
> **Status:** v1.0.1 research snapshot (data frozen 2026-12-15)  
> **DOI:** [10.5281/zenodo.25263009](https://doi.org/10.5281/zenodo.25263009)  
> **Code license:** MIT · **Documentation/data license:** CC BY 4.0 (see `LICENSE` and `CITATION.cff`)

---

## v2 computational extension (2026-12-16) — direct evidence

**Status:** local computational extension; the v1.0.1 snapshot (`data/`, `figures/`, tag `v1.0.1`) is unchanged. No wet-lab validation; not clinical. Full details: [`RESULTS_V2.md`](RESULTS_V2.md), [`BENCHMARK_MANUSCRIPT_V2.md`](BENCHMARK_MANUSCRIPT_V2.md), [`src/v2/README.md`](src/v2/README.md); tables in [`results/v2/`](results/v2/), figures in [`figures_v2/`](figures_v2/).

**Direct evidence**

- **No disease-condition advantage for AG2 on ClinVar labels.** Full primary rare calibration (n=209): AG2 disease splice max AUROC 0.9355 vs hepatocyte 0.9674; paired ΔAUROC −0.0319 (95% CI −0.0646 to −0.0041, p=0.030). Nested-CV composites: disease 0.9414 vs hepatocyte 0.9518; delta 0.8344. External SpliceAI 0.968, Pangolin 0.981, Atlas junction 0.979.
- **Unselected deep-intronic cohort (1,728 SNVs; 39 P/LP, 1,543 B/LB).** SpliceAI AUROC 0.929 (PR 0.766), Atlas AVI lookup 0.908 (PR 0.473), CADD 0.764. Pangolin coverage is complete (1,728/1,728: 368 cached Broad API + 1,360 local open-source Pangolin; validation 12/12 MANE round-3 exact, 10/12 overall, max |difference| 0.004382); full-cohort Pangolin AUROC is 0.976 (PR 0.751; recall@top-39 0.718; FPR@top-39 0.007; n=1,582 labeled). Live AG2 covers 678 variants (39 P/LP + 639 B/LB: 78 matched + 600 random B/LB): disease splice max AUROC 0.859 (PR 0.520) vs hepatocyte 0.922 (PR 0.752); disease RNA 0.742 vs hepatocyte 0.849.
- **MFASS independent splicing assay (500 live AG2 variants, 250 SDV/250 non-SDV).** Disease splice max AUROC 0.8308 (PR 0.8628) vs hepatocyte 0.8573 (PR 0.8717); disease > hepatocyte in 281/500; delta AUROC 0.5119. Published full MFASS: SpliceAI 0.8193, Pangolin 0.8882.
- **Non-splicing regulatory MPRA (Kircher et al. 2019; 200 variants: 100 strong/100 neutral; 27 elements, 6 liver/HepG2).** Chromatin features carry the signal: all 200 hepatocyte ATAC AUROC 0.7936 (PR 0.8242, Spearman ρ=0.5002), CHIP_HISTONE 0.7645, DNase 0.7460, CAGE 0.7241; RNA |LFC| max 0.6042; the raw composite `regulatory_max_abs` is RNA-scale-dominated (0.6042). Liver/HepG2 elements (n=100): hepatocyte ATAC 0.8416 vs heart 0.7828 vs retina 0.7908; hepatocyte−heart ΔAUROC +0.0588 (95% CI −0.0224 to 0.1554, p=0.196), hepatocyte−retina +0.0508 (p=0.292) — no significant tissue-specific advantage. Non-liver (n=100): hepatocyte ATAC 0.7532 vs heart 0.7484 vs retina 0.6756. Within-condition z normalization leaves per-condition AUROC/PR-AUC/Spearman unchanged (monotonic); disease-max z ATAC all 200 0.7717 vs hepatocyte 0.7936. Cell-conditioned `SC_GENE_EXPRESSION_DENOISED` (40 variants, 80 rows, 0 errors; heart/retina only, no hepatocyte reference): heart `cell_any_max_abs` AUROC 0.7125 (PR 0.7638; ρ=0.4520), `cell_target_max_abs` 0.7447 (PR 0.8167; ρ=0.4397); retina 0.5900/0.6421; weaker than bulk ATAC.
- **Scale-audit correction.** The 3.5–8.6× hepatocyte-over-disease ratio applies only to **splice features** (junction/max 3.53×, usage 6.67×, site 8.59×). Non-splice features differ: RNA |LFC| 1.30× and any_track_max_abs 0.84×. `verify_v2.py` checks paired ratio >1 only for `splice_*` rows.
- **Other negative/null checks.** GTEx tissue-specific eQTL positive controls (16) directional accuracy 0.25 raw/0.375 z; cell-conditioned top-6 VUS |LFC| ≤0.0268; live AG2 ISM median disease 2.68 vs hepatocyte 6.02 (disease larger 5/33); LOGO CV external 0.966 vs AG2 disease 0.927; ClinVar criteria circularity not cleanly removable.
- **Reproduce/verify.** `python -m py_compile src/v2/*.py verify_v2.py && python verify_snapshot.py && python verify_v2.py && python -m src.v2.audit_numbers_v2`. Figures 1–8 are in `figures_v2/` (fig8 = MPRA).

---

## ⚠️ Medical and research disclaimers (read first)

- **This is not medical advice and not a diagnostic test.** Nothing here can be used to diagnose, predict, prevent, or treat any person's disease. Variant interpretations must be performed by qualified clinical geneticists and genetic counselors in an accredited clinical laboratory.
- **All candidate variants are computational hypotheses only.** They have **not** been validated by minigene assays, RNA studies, cell models, animal models, or clinical data. A model score does not prove that a variant causes disease.
- **No patient contact or personal health data.** This project uses only public, de-identified aggregate databases. Do not contact patients or families, and do not send personal genetic information to the author.
- **Drug notes are not treatment recommendations.** No drug tested or listed here should be started, stopped, or changed based on this project.
- **The calibration sets are small.** Statistical uncertainty is wide, and the control cell type sometimes separated variants as well as or better than the disease-relevant cell type. Cell-type specificity was **not demonstrated**.
- **AlphaGenome outputs are for non-commercial research only**, are not validated for clinical use, and must not be used to train models. Follow all terms from Google DeepMind, ClinVar, gnomAD, OpenTargets, ChEMBL, DGIdb, HPO, and PubMed.
- **Novelty is not proven.** "Zero exact PubMed hits" only means the exact query used here returned zero hits. ClinVar already contains these VCV records, literature may use different notation, and EuropePMC checks were partly unavailable.
- **AI-use transparency.** AI agents assisted with coding, API orchestration, and drafting. The author defined the questions, directed the analysis, checked outputs, and is responsible for every claim. This is not wet-lab work and is not clinical genetics interpretation.

---

## 1. Project overview

Non-coding variants make up most of the human genome, but interpreting a non-coding variant of uncertain significance (VUS) is difficult. This project asks a narrow, testable question:

> **Can AlphaGenome Atlas and live AlphaGenome 2 separate known pathogenic non-coding splice/intronic variants from rare benign controls, and can calibrated scores prioritize unresolved ClinVar VUS in two disease domains?**

Two domains were analyzed with one consistent pipeline:

| Domain | Genes | Disease cell condition | Control cell condition | Calibration controls | Shortlisted VUS |
|---|---|---|---|---|---|
| **1. Inherited cardiomyopathy/arrhythmia** | MYBPC3, MYH7, LMNA, SCN5A, KCNQ1, KCNH2, RYR2, PKP2 | heart regular cardiac myocyte (`UBERON:0000948_CL:0002098`) | hepatocyte (`CL:0000182`) | 28 (14 P/LP vs 14 rare B/LB; 7 genes with eligible P/LP) | 12 across 7 genes |
| **2. Inherited retinal dystrophy** | ABCA4, CEP290, USH2A, PRPH2 | retina (`UBERON:0000966`) | hepatocyte (`CL:0000182`) | 16 (8 P/LP vs 8 rare B/LB; 4 genes) | 8 (2 per gene) |

The main findings are deliberately modest:

1. **Atlas AVI and AlphaGenome 2 strongly separate the small calibration sets** (AUROC 1.00 for Atlas AVI Phred in both domains; AlphaGenome 2 disease-cell composite cross-validated AUROC 0.929 in heart and 0.953 in retina).
2. **Cell-type specificity was not demonstrated.** The hepatocyte control performed as well as or better than the heart/retina model in both domains (liver composite CV AUROC 0.995 in domain 1; 0.984 in domain 2), and a disease-minus-control delta model did not outperform the liver model.
3. **After rarity filtering, 20 VUS were shortlisted** (12 cardiac, 8 retinal). All had **zero exact PubMed hits**, but this is weak novelty evidence, not proof of novelty.
4. **No approved, high-confidence direction-matched repurposing drug was identified.** A few weak target-level or phenotype-level hypotheses have serious caveats (Section 5).

---

## 2. Background: why non-coding VUS matter

A variant is **non-coding** when it lies outside the protein-coding sequence. Non-coding variants can still disrupt:

- **Canonical splice sites** at the first/last two intronic bases (`±1, ±2`), which usually abolish normal splicing.
- **Near-splice intronic positions** (`+3` to `+6`, `-3` to `-8`, etc.), which can weaken or create splice sites.
- **Deep-intronic regions**, which can create cryptic splice sites or regulatory elements. Deep-intronic variants are famous in *ABCA4* (Stargardt disease) and *CEP290* (Leber congenital amaurosis 10), for example.
- **Promoters, enhancers, UTRs, and chromatin contacts**, whose effects are harder to predict.

ClinVar contains many non-coding VUS. Standard calibration is essential: a model that assigns high damage scores to every rare variant is not useful. The benchmark here uses **rare benign/likely benign (B/LB) intronic controls** (gnomAD max allele frequency < 1×10⁻⁴, or absent from gnomAD) alongside **pathogenic/likely pathogenic (P/LP)** non-coding variants. This is a small, splice-enriched benchmark, not a clinical validation cohort.

---

## 3. Methods

### 3.1 Data pull and calibration design

1. **ClinVar E-utilities** queries were run for non-coding molecular consequences (intron, UTR, canonical splice, regulatory) in the selected genes. The working slice was capped per gene and class, parsed, and deduplicated by variant + class.
   - **Domain 1:** 8 cardiomyopathy/arrhythmia genes; calibration = 28 variants (14 P/LP: 8 canonical splice + 6 near-splice intronic; 14 B/LB intronic). *RYR2* had no eligible P/LP non-coding SNV and was excluded from calibration but included in VUS screening.
   - **Domain 2:** 4 retinal dystrophy genes; 528 parsed variant-class records; calibration = 16 variants (8 P/LP: 4 canonical splice + 4 intronic P/LP; 8 rare B/LB intronic), 2 per class per gene. VUS screen = 68 variants (ABCA4 20, CEP290 20, USH2A 20, PRPH2 8).
2. **gnomAD v4** rarity check: a variant is treated as rare/absent when gnomAD reports it absent (or lookup fails safely as not rare), or when the maximum available allele frequency is <1×10⁻⁴. Ensembl REST supplied rsIDs when gnomAD did not.
3. **AlphaGenome Atlas** precomputed variant effect query (`AVI_SCORE`, `AVI_SCORE_FEATURE_IMPORTANCE`, `RNA_SEQ`, `SPLICE_SITES`, `SPLICE_SITE_USAGE`, `SPLICE_JUNCTIONS`, `ATAC`, `CHIP_HISTONE`, `CONTACT_MAPS`). Atlas RNA-seq tracks contained camera-type eye (`UBERON:0000019`) but no retina-specific track; Atlas AVI, feature importance, and gene-level splice summaries were still used. All 84 retinal Atlas queries succeeded.
4. **Live AlphaGenome 2 scoring** (`score_variant`, 1 Mb reference interval, `RECOMMENDED_VARIANT_SCORERS` for splice sites, splice-site usage, splice junctions, RNA-seq, RNA-seq active, ATAC, ChIP-histone, and contact maps) was run on disease-relevant and control cell conditions:
   - Domain 1: heart regular cardiac myocyte vs hepatocyte.
   - Domain 2: retina (`UBERON:0000966`) vs hepatocyte.
   - Per-variant/track features were summarized as maximum absolute effects for splice junction, splice-site usage, splice-site, RNA log-fold-change, chromatin, and contact maps; target-gene RNA raw sign and expression were retained.
5. **Calibration / models:** logistic-regression composites (standardized log1p features, class-balanced, 5-fold stratified cross-validation where class size permits), single-feature AUROC/PR-AUC, and 95% bootstrap confidence intervals. Domain 1 used 1000 bootstrap resamples and domain 2 used 300. Integrated ranking weights were fixed a priori as 0.55 × disease-cell composite + 0.20 × disease-minus-liver delta composite + 0.25 × Atlas composite in both domains.
6. **Direction and triangulation:** predicted direction was called from AlphaGenome 2 disease-cell splice-junction, RNA log-fold-change sign, chromatin, and contact effects. Candidate variants were checked against gnomAD, OpenTargets, DGIdb, HPO/OMIM, and PubMed exact-match queries (rsID if available, otherwise literal HGVS `c.` notation); EuropePMC was attempted with a 5-second timeout. Drug candidates are from OpenTargets/ChEMBL plus a small set of explicitly curated mechanism-level notes, with action classes compared against predicted loss-of-function (LOF) / gain-of-function (GOF).

All calls are cached under `cache/` and `cache/second_domain/` at runtime. The repository includes the principal result CSVs/JSONs and selected API cache JSONs under `data/`.

### 3.2 Important caveats in the methodology

- The calibration sets are **small** (n=28 and n=16) and **splice/near-splice enriched**. Domain 2 positives are 4 canonical splice + 4 intronic P/LP; deep-intronic positives with weak RNA effects are harder for live scoring.
- **No independent test cohort** was available. AUROC values are resubstitution/cross-validated estimates on the same small slice.
- Atlas has no retina-specific track; live AlphaGenome 2 retina predictions were used instead for the retinal disease cell type.
- The liver control can respond to splicing variants too; a high liver score does not mean a variant is liver-specific.
- Variant direction depends on the simplified rules above and is not a clinical interpretation.

---

## 4. Calibration results

### 4.1 Domain 1: cardiomyopathy/arrhythmia (n=28; heart vs hepatocyte)

| Metric | AUROC | 95% CI | PR-AUC | 95% CI |
|---|---|---|---|---|
| Atlas AVI Phred | 1.000 | 1.000–1.000 | 1.000 | 1.000–1.000 |
| AlphaGenome 2 heart splice junction (abs) | 0.985 | 0.939–1.000 | 0.987 | 0.952–1.000 |
| AlphaGenome 2 heart RNA abs LFC | 0.903 | 0.776–1.000 | 0.933 | 0.850–1.000 |
| AlphaGenome 2 heart composite (CV) | 0.929 | 0.786–1.000 | 0.961 | 0.891–1.000 |
| AlphaGenome 2 liver composite (CV) | 0.995 | 0.969–1.000 | 0.995 | 0.975–1.000 |
| Heart-minus-liver delta composite (CV) | 0.755 | 0.500–0.939 | 0.864 | 0.725–0.964 |

**Interpretation:** All 14 P/LP vs 14 B/LB controls were separated by Atlas AVI Phred, and heart AlphaGenome 2 features had strong AUROC. However, the liver control composite was nearly perfect (CV AUROC 0.995), and the heart-minus-liver delta model was weaker (CV AUROC 0.755). **Cell-type specificity was not demonstrated**; the signal is largely general splicing disruption.

![Calibration score comparisons, domain 1](figures/calibration_scores.png)

### 4.2 Domain 2: inherited retinal dystrophy (n=16; retina vs hepatocyte)

| Metric | AUROC | 95% CI | PR-AUC | 95% CI |
|---|---|---|---|---|
| Atlas AVI Phred | 1.000 | 1.000–1.000 | 1.000 | 1.000–1.000 |
| AlphaGenome 2 retina splice junction (abs) | 0.953 | 0.812–1.000 | 0.953 | 0.830–1.000 |
| AlphaGenome 2 retina RNA abs LFC | 0.969 | 0.875–1.000 | 0.975 | 0.917–1.000 |
| AlphaGenome 2 retina composite (CV) | 0.953 | 0.812–1.000 | 0.959 | 0.859–1.000 |
| AlphaGenome 2 liver composite (CV) | 0.984 | 0.906–1.000 | 0.986 | 0.932–1.000 |
| Retina-minus-liver delta composite (CV) | 0.953 | 0.827–1.000 | 0.966 | 0.895–1.000 |

**Extra domain-2 thresholds:** retina composite Youden threshold 0.314 (sensitivity 1.00, specificity 0.875); 90%-specificity threshold 0.373 (sensitivity 0.75, specificity 1.00); Atlas AVI Phred Youden threshold 18.21 (sensitivity 1.00, specificity 1.00). No AlphaGenome 2 errors occurred in 32 calibration calls or 16 shortlist calls.

**Interpretation:** The retinal calibration also separated the 8 P/LP vs 8 B/LB controls (Atlas AVI 1.000; retina composite CV 0.953), but the liver control was again at least as good (CV 0.984) and the retina-minus-liver composite CV AUROC was 0.953. **Retina specificity was not demonstrated.** One intronic CEP290 P/LP (`c.2818-657T>G`) had a low retina effect and was reflected in the imperfect retina sensitivity.

![Calibration ROC and PR curves, domain 1](figures/calibration_roc_pr.png)
![Calibration ROC and PR curves, domain 2](figures/retina_calibration_roc_pr.png)

*Figures are programmatically generated; visually inspect them before reuse.*

---

## 5. Candidate tables (computational hypotheses only)

Screening rule: VUS were scored with Atlas (`AVI_SCORE`, feature importance, splice/RNA summaries); the top 50 (domain 1) or top 30 (domain 2) by Atlas AVI Phred were annotated with gnomAD; rare/absent variants (AF <1×10⁻⁴ or absent) were selected with a maximum of 2 per gene, then scored live with AlphaGenome 2 disease-relevant and hepatocyte cells, assigned a predicted direction, and ranked by the fixed integrated score. All shortlisted variants are **ClinVar VUS** (uncertain significance), not classified pathogenic.

### 5.1 Domain 1: cardiomyopathy/arrhythmia shortlist (12 VUS)

| Rank | Gene | Variant (HGVS) | GRCh38 + rsID | ClinVar VCV | gnomAD | AVI Phred | Integrated | AG2 direction | PubMed exact hits | Drug notes (see caveats) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PKP2 | c.1171-1G>C | chr12:32850974:C>G rs1266738446 | VCV004845113 | present (AF 6.84e-07) | 34.6 | 0.972 | Splicing disruption with reduced RNA (LOF) | 0 | none identified |
| 2 | LMNA | c.1488+5G>T | chr1:156137033:G>T rs267607543 | VCV004859233 | absent | 33.2 | 0.908 | Splicing disruption (putative LOF) | 0 | none identified |
| 3 | RYR2 | c.11402+2T>G | chr1:237759854:T>G | VCV003257516 | absent | 35.1 | 0.890 | Splicing disruption (putative LOF) | 0 | phenotype-level only: flecainide; nadolol/propranolol |
| 4 | LMNA | c.1969-1G>A | chr1:156139079:G>A rs1060499873 | VCV003723330 | absent | 34.3 | 0.884 | Splicing disruption (putative LOF) | 0 | none identified |
| 5 | RYR2 | c.6792+1G>A | chr1:237634993:G>A | VCV004757738 | absent | 34.6 | 0.862 | Splicing disruption (putative LOF) | 0 | phenotype-level only: flecainide; nadolol/propranolol |
| 6 | MYH7 | c.4169+1G>C | chr14:23418209:C>G | VCV004725299 | absent | 37.6 | 0.833 | Splicing disruption (putative LOF) | 0 | weak direction-compatible activators: danicamtiv; omecamtiv mecarbil |
| 7 | SCN5A | c.2787+2T>C | chr3:38585689:A>G rs2061653258 | VCV005019912 | absent | 29.8 | 0.807 | Splicing disruption with reduced RNA (LOF) | 0 | none identified |
| 8 | MYH7 | c.4169+2T>A | chr14:23418208:A>T | VCV004921188 | absent | 37.0 | 0.788 | Splicing disruption (putative LOF) | 0 | weak direction-compatible activators: danicamtiv; omecamtiv mecarbil |
| 9 | MYBPC3 | c.2413+5G>C | chr11:47337685:C>G rs1279089224 | VCV004911538 | absent | 33.2 | 0.664 | Splicing disruption (putative LOF) | 0 | none identified |
| 10 | KCNQ1 | c.604+5G>A | chr11:2570759:G>A rs1256534511 | VCV003072247 | present (AF 1.37e-06) | 31.3 | 0.643 | Splicing disruption (putative LOF) | 0 | weak direction-compatible opener: ezogabine (non-selective) |
| 11 | PKP2 | c.1840-6G>A | chr12:32821535:C>T rs757719317 | VCV003236122 | absent | 31.4 | 0.579 | Splicing disruption (putative LOF) | 0 | none identified |
| 12 | MYBPC3 | c.822-3C>A | chr11:47347683:G>T rs730880628 | VCV004820491 | present (exome/joint AF 0) | 29.1 | 0.567 | Splicing disruption (putative LOF) | 0 | none identified |

**Domain-1 notes:** 9/12 are gnomAD-absent; 3 are present with max AF ≤1.37×10⁻⁶ (one has exome/joint AF 0). All 12 have **zero exact PubMed hits**; EuropePMC returned 0 for 6 and timed out for 6. 7/12 are canonical splice and 5/12 near-splice intronic. **Drug caveats:** MYH7 activators (omecamtiv mecarbil, danicamtiv) are weak target-level hypotheses and may be direction-opposite to the typical HCM myosin-inhibition strategy; neither is presented as an approved repurposing candidate. Ezogabine is a non-selective KCNQ opener with CNS effects. RYR2 flecainide/beta-blockers are phenotype-level CPVT literature notes, not gene-specific direction matches. No direction-matched approved drug was found for MYBPC3, LMNA, PKP2, or SCN5A.

![Top variant local tracks, domain 1](figures/top_variant_tracks.png)

### 5.2 Domain 2: inherited retinal dystrophy shortlist (8 VUS, 2 per gene)

| Rank | Gene | Variant (HGVS) | GRCh38 + rsID | ClinVar VCV | gnomAD | AVI Phred | Retina prob | Liver prob | Integrated | Direction class | PubMed exact hits | Drug notes (see caveats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PRPH2 | c.581+5G>T | chr6:42721749:C>A rs2152010844 | VCV001345163 | absent | 29.1 | 1.000 | 0.496 | 0.992 | LOF | 0 | none identified |
| 2 | PRPH2 | c.581+6T>G | chr6:42721748:A>C rs1761904652 | VCV003663290 | absent | 26.0 | 0.999 | 0.522 | 0.985 | LOF | 0 | none identified |
| 3 | CEP290 | c.4437+1G>T | chr12:88086038:C>A rs760915898 | VCV005004497 | absent | 32.8 | 0.789 | 0.955 | 0.853 | LOF | 0 | sepofarsen (investigational; mutation-specific; does not match this VUS) |
| 4 | CEP290 | c.5855+5G>A | chr12:88071776:C>T rs2035393171 | VCV004917849 | present (AF 6.58e-06) | 33.6 | 0.772 | 0.968 | 0.848 | LOF | 0 | sepofarsen (investigational; mutation-specific; does not match this VUS) |
| 5 | ABCA4 | c.4635-9G>A | chr1:94023427:C>T rs1659954708 | VCV004897770 | absent | 23.8 | 0.511 | 0.911 | 0.695 | LOF | 0 | none identified |
| 6 | USH2A | c.9055+5G>A | chr1:215845819:C>T | VCV003780781 | present (AF 6.85e-07) | 27.1 | 0.566 | 0.803 | 0.688 | LOF | 0 | none identified |
| 7 | ABCA4 | c.6386+5G>A | chr1:94000997:C>T | VCV004896450 | absent | 25.3 | 0.490 | 0.772 | 0.569 | LOF | 0 | none identified |
| 8 | USH2A | c.14343+4A>G | chr1:215650588:T>C | VCV003726693 | present (AF 1.37e-06) | 25.2 | 0.485 | 0.525 | 0.531 | UNCERTAIN | 0 | none identified |

**Domain-2 notes:** 5/8 are gnomAD-absent; 3 are present with max AF ≤6.58×10⁻⁶. All 8 were absent from exact PubMed queries; EuropePMC returned 0 for 4/8 and timed out for 4/8. 7/8 were called putative LOF; USH2A c.14343+4A>G was below the direction-call threshold (weak/no effect, uncertain). **Deep-intronic ABCA4 example:** two ABCA4 deep-intronic VUS entered the top 30 Atlas screen but were excluded from the shortlist by the rarity filter: c.768+6435G>A (rank 18; gnomAD AF 9.99×10⁻⁴) and c.768+3237G>A (rank 26; AF 5.58×10⁻⁴). The shortlist is therefore enriched for rare near-splice/canonical-splice variants, not deep-intronic variants. **CEP290 drug caveat:** OpenTargets/ChEMBL returned sepofarsen as a positive modulator candidate for CEP290. Sepofarsen is an investigational antisense oligonucleotide for the specific deep-intronic mutation c.2991+1655A>G, is **not approved**, and **does not target** the CEP290 VUS listed here. It is not a treatment recommendation. No approved direct drugs were found for ABCA4, USH2A, or PRPH2.

**Phenotype matching:** ClinVar condition text was matched to gene-level OMIM/HPO terms where possible (for example, USH2A c.9055+5G>A matched "Usher syndrome"; PRPH2 c.581+5G>T and CEP290/ABCA4 entries were mostly generic gene-level conditions). Phenotype matching is keyword-based and not a clinical diagnosis.

![Shortlist heatmap, domain 1](figures/shortlist_heatmap.png)
![Shortlist heatmap, domain 2](figures/retina_shortlist_heatmap.png)

---

## 6. What is novel, what is weak, and what failed

**Supported by the data**

- Atlas AVI Phred and AlphaGenome 2 splice/RNA scores separate the small P/LP vs rare B/LB calibration sets in both domains.
- The pipeline prioritizes rare, predicted splice-disrupting VUS in both gene panels and provides a reproducible, cached, open workflow.
- The 20 shortlisted VUS have no exact PubMed hits under the exact rsID/HGVS query used; several are absent from gnomAD and all are ClinVar VUS.

**Not supported / negative results**

- **Cell-type specificity was not demonstrated.** Hepatocyte controls scored as high as or higher than heart/retina composites in both domains. Do not claim heart- or retina-specific predictions from these results.
- **The AUROC estimates are unstable** because n=28 and n=16; confidence intervals are wide, and the calibration positives are mostly splice/near-splice. These numbers do not prove clinical-grade performance.
- **Literature novelty is not established.** "Zero exact PubMed hits" can miss variants described under different HGVS/position/alias, and EuropePMC timed out for many variants. ClinVar already has VCV records for every candidate.
- **Drug repurposing is weak.** Relationship between predicted direction and drug action is simplified; no high-confidence approved direction-matched drug was found. Treat all drug notes as hypothesis-generating only.
- **No wet-lab validation** was performed. Minigene splicing assays (for example, for near-splice or deep-intronic VUS) are required before any functional claim.

---

## 7. Repository layout

```
alphagenome-noncoding-vus/
├── README.md                       # this file
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── verify_snapshot.py              # offline snapshot checks (no network, no key)
├── run_all.py                      # domain 1 pipeline entrypoint
├── run_second_domain.py            # domain 2 pipeline entrypoint
├── src/
│   ├── common.py                   # paths, constants, cache helpers, API key from env
│   ├── clinvar.py                  # domain 1 ClinVar pull/selection
│   ├── annotations.py              # gnomAD, Ensembl, OpenTargets, DGIdb, HPO, PubMed
│   ├── atlas_score.py              # domain 1 Atlas scoring
│   ├── ag2_score.py                # live AlphaGenome 2 scoring and tidy summaries
│   ├── calibrate.py                # metrics, thresholds, composites, domain 1 shortlist
│   ├── triangulate.py              # domain 1 direction/phenotype/drug triangulation
│   ├── figures.py                  # domain 1 figures
│   ├── report.py                   # domain 1 report generator
│   ├── tracks.py                   # domain 1 REF/ALT track cache
│   └── second_domain.py            # domain 2 pipeline (retina vs hepatocyte)
├── data/
│   ├── README.md                   # data dictionary
│   ├── domain1_cardiomyopathy/     # result CSVs/JSONs + parsed ClinVar slice
│   ├── domain2_retinal_dystrophy/  # result CSVs/JSONs + parsed ClinVar slice
│   └── api_cache/                  # selected public API cache JSONs (Atlas, AG2 summaries, gnomAD, etc.)
└── figures/                        # 6 generated figures
```

**Data size:** the entire `data/` directory is about 6.4 MB, well under the 100 MB limit. No API keys, environment files, personal credentials, raw probes, or logs are included.

### 7.1 Key data files

**Domain 1** (`data/domain1_cardiomyopathy/`):

- `calibration_variants.csv`, `calibration_scored.csv`, `calibration_metrics.csv`, `calibration_summary.json` — calibration controls, features, and metrics.
- `vus_screen_variants.csv`, `vus_atlas_scores.csv`, `vus_atlas_ranked_annotated.csv`, `vus_shortlist.csv`, `vus_final_ranked.csv`, `top_variants_triangulation.csv` — VUS screen and final rankings.
- `calibration_ag2_summary.csv`, `vus_ag2_summary.csv` — live AlphaGenome 2 per-condition summaries.
- `gene_annotations.csv`, `variant_literature_checks.csv`, `drug_leads.csv`, `selection_design.json`, `scout_gene_counts.csv`, `clinvar_parsed_all.csv`.

**Domain 2** (`data/domain2_retinal_dystrophy/`): the same structure, plus `calibration_atlas_scores.csv`, `vus_atlas_scores.csv`, and `selection_design.json` with retinal conditions and genes.

**Selected API caches** (`data/api_cache/`): parsed/summary JSONs for Atlas, second-domain Atlas, AlphaGenome 2 summaries, gnomAD, Ensembl, OpenTargets, HPO, PubMed/literature, and DGIdb. These are public query results, not patient data. They are provided for inspection and provenance; the code writes its own runtime cache under `cache/` when run.

### 7.2 Figures

- `figures/calibration_roc_pr.png` — domain 1 calibration ROC and PR curves.
- `figures/calibration_scores.png` — domain 1 calibration score comparisons.
- `figures/shortlist_heatmap.png` — domain 1 shortlist Atlas/AlphaGenome 2 heatmap.
- `figures/top_variant_tracks.png` — domain 1 local tracks for top variants.
- `figures/retina_calibration_roc_pr.png` — domain 2 calibration ROC and PR curves.
- `figures/retina_shortlist_heatmap.png` — domain 2 retina/liver shortlist heatmap.

Figures were generated by code and were **not visually verified** in this snapshot; inspect them before presentation.

---

## 8. Reproducing the analysis

### 8.1 Environment

Tested with Python 3.14.6 on Windows (Git Bash), with packages pinned in `requirements.txt`: `alphagenome==2.1.0`, `requests==2.34.2`, `scipy==1.18.0`, `matplotlib==3.11.1`, `pandas==3.0.3`, `numpy==2.5.1`, `scikit-learn==1.9.0`, `anndata==0.14.0`. Use a virtual environment if available.

```bash
cd alphagenome-noncoding-vus
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv/bin/activate on macOS/Linux
python -m pip install -r requirements.txt
export ALPHA_GENOME_API_KEY="your-key-from-google-ai-studio"
```

Never write the key into a file or commit it. `src/common.py` reads `ALPHA_GENOME_API_KEY` (or `ALPHAGENOME_API_KEY`) from the environment and fails with a clear message if it is missing.

### 8.2 Run

```bash
python run_all.py             # domain 1: cardiomyopathy/arrhythmia
python run_second_domain.py   # domain 2: inherited retinal dystrophy
```

A full live rerun requires network access to ClinVar, gnomAD, Ensembl, OpenTargets, DGIdb, HPO, and PubMed, plus a valid AlphaGenome API key for live Atlas/AlphaGenome 2 calls. The scripts create runtime `cache/` and `results/` directories and write fresh outputs to `results/` (domain 1) and `results/second_domain/` (domain 2). They do not overwrite the frozen files in `data/` and `figures/`; live database contents can change after the snapshot date. The caches in `data/api_cache/` are provided for inspection and provenance, not as a runtime cache, so a cold rerun fetches data again.

### 8.3 Offline snapshot verification (no network, no API key)

To check the shipped snapshot quickly, run:

```bash
python verify_snapshot.py
```

This parses every shipped CSV/JSON, checks calibration counts and shortlist rules, recomputes calibration AUROCs from the saved scores, checks the figures and metadata, and scans text files for key-like strings. A full live rerun is not needed to verify the frozen tables.

### 8.4 Quick integrity checks

```bash
python -m py_compile run_all.py run_second_domain.py verify_snapshot.py src/*.py
grep -R -E "AIzaSy[0-9A-Za-z_-]{30,}" . || echo "No API key strings found"
du -sh data
```

---

## 9. Ethics, authorship, and responsible AI use

- **No patient data were accessed, collected, or generated.** All analyses use public aggregate variant databases.
- **No medical advice.** Do not use this repository to interpret a real person's genetic result. Refer clinical questions to a certified genetic counselor or clinician.
- **AI assistance is disclosed clearly.** AI agents assisted with coding, API orchestration, and drafting. The author defined the questions, directed the analysis, verified every output, and is responsible for all claims and limitations.
- **Do not overstate results.** This is a computational hypothesis-generating project, not clinical validation.
- **No model training on AlphaGenome outputs.** AlphaGenome outputs are used only for non-commercial research analysis under the provider's terms.
- **Revoke a leaked API key immediately.** Keep local `.env` files out of Git; `.gitignore` excludes them.

---

## 10. Citation and license

A `CITATION.cff` is included. Cite the archived release as:

> David Atanoff. (2026). *Calibrated Prioritization of Non-Coding Variants of Uncertain Significance with AlphaGenome Atlas and AlphaGenome 2* (v1.0.1) [Computer software and dataset]. Zenodo. https://doi.org/10.5281/zenodo.25263009

- **GitHub:** https://github.com/DavidAtanoff/alphagenome-noncoding-vus
- **Zenodo DOI (v1.0.1):** https://doi.org/10.5281/zenodo.25263009

Code is released under the **MIT License**. Documentation, figures, and derived data tables are released under **CC BY 4.0**, subject to the terms of the original public databases (ClinVar, gnomAD, OpenTargets, ChEMBL, DGIdb, HPO, PubMed, and AlphaGenome). If you reuse this work, keep the limitations and disclaimers intact.
