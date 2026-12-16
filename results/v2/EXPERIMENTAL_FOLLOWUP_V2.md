# Focused experimental follow-up (v2)

**Status:** computational prioritization and protocol draft only. No minigene, RT-PCR, or reporter assay was performed in this environment.

## Selection

Top six VUS from `results/v2/vus_v2_shortlist.csv` ranked by the existing exploratory priority score (SpliceAI, Pangolin, Atlas, and live AG2 disease/control evidence). All six also have live AG2 ISM results (7 bp window, disease and hepatocyte conditions); the first four have cell-conditioning LFC results. Priority is exploratory and not clinical evidence.

| Rank | Gene | Variant | Class | Region | SpliceAI | Pangolin | Atlas junction | AG2 disease splice | AG2 ISM disease max | Cell heart LFC | Cell retina LFC |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | RYR2 | NM_001035.3(RYR2):c.11646+1G>T (`chr1:237772101:G>T`) | canonical_splice | 1.000 bp from splice | 0.990 | 0.870 | 9.867 | 4.148 | 4.160 | 0.003 | 0.001 |
| 2 | SCN5A | NM_000335.5(SCN5A):c.3837+5G>A (`chr3:38566404:C>T`) | near_splice | 5.000 bp from splice | 0.980 | 0.817 | 7.367 | 6.590 | 6.598 | 0.027 | 0.013 |
| 3 | PKP2 | NM_001005242.3(PKP2):c.1170+5G>A (`chr12:32868922:C>T`) | near_splice | 5.000 bp from splice | 0.430 | 0.500 | 8.367 | 5.711 | 5.711 | 0.012 | 0.018 |
| 4 | CEP290 | NM_025114.4(CEP290):c.5855+5G>A (`chr12:88071776:C>T`) | near_splice | 5.000 bp from splice | 0.950 | 0.839 | 7.273 | 5.441 | 5.449 | 0.009 | 0.003 |
| 5 | RYR2 | NM_001035.3(RYR2):c.6167-22A>G (`chr1:237627785:A>G`) | deep_intronic | 22.000 bp from splice | 1.000 | 0.852 | 8.211 | 3.859 | 3.879 | 0.001 | 0.005 |
| 6 | CEP290 | NM_025114.4(CEP290):c.4437+1G>T (`chr12:88086038:C>A`) | canonical_splice | 1.000 bp from splice | 1.000 | 0.895 | 6.719 | 5.133 | 5.113 | 0.011 | 0.005 |

## Recommended minigene assay design

For each candidate, use a two-exon (or three-exon for intronic variants) minigene in a splicing reporter backbone (for example pSPL3 or a comparable vector) in HEK293T and HeLa cells; include the wild-type allele, the candidate allele, an empty-vector control, and a known splice-altering positive control from the same gene where available (for example an expert-panel canonical splice variant from ClinVar). For deep-intronic candidates, include the variant plus sufficient flanking intron and both adjacent exons so that any cryptic exon or pseudoexon can be detected; if the full intron is too large, tile the region in overlapping constructs and state the construct boundaries.

Readout: extract total RNA at 48-72 h, DNase-treat, reverse-transcribe with vector-specific primers, and analyze RT-PCR products by capillary electrophoresis or sequencing. Report percent spliced in (PSI) for the target exon and any cryptic exon/pseudoexon, in at least three biological replicates, with primer sequences and construct coordinates. Confirm aberrant products by Sanger or amplicon sequencing. A candidate is supported only if the mutant construct reproducibly changes splicing relative to wild type and the effect is not seen with empty vector.

## Candidate-specific notes

- **RYR2 NM_001035.3(RYR2):c.11646+1G>T** (`chr1:237772101:G>T`): canonical_splice, distance-to-splice `1.0` bp. SpliceAI `0.99`, Pangolin `0.87`, Atlas junction `9.8671875`, AG2 disease splice `4.1484375`, AG2 ISM disease max `4.16015625`. Use the candidate-specific construct and confirm the predominant transcript change by sequencing.
- **SCN5A NM_000335.5(SCN5A):c.3837+5G>A** (`chr3:38566404:C>T`): near_splice, distance-to-splice `5.0` bp. SpliceAI `0.98`, Pangolin `0.817`, Atlas junction `7.3671875`, AG2 disease splice `6.58984375`, AG2 ISM disease max `6.59765625`. Use the candidate-specific construct and confirm the predominant transcript change by sequencing.
- **PKP2 NM_001005242.3(PKP2):c.1170+5G>A** (`chr12:32868922:C>T`): near_splice, distance-to-splice `5.0` bp. SpliceAI `0.43`, Pangolin `0.5`, Atlas junction `8.3671875`, AG2 disease splice `5.7109375`, AG2 ISM disease max `5.7109375`. Use the candidate-specific construct and confirm the predominant transcript change by sequencing.
- **CEP290 NM_025114.4(CEP290):c.5855+5G>A** (`chr12:88071776:C>T`): near_splice, distance-to-splice `5.0` bp. SpliceAI `0.95`, Pangolin `0.839`, Atlas junction `7.2734375`, AG2 disease splice `5.44140625`, AG2 ISM disease max `5.44921875`. Use the candidate-specific construct and confirm the predominant transcript change by sequencing.
- **RYR2 NM_001035.3(RYR2):c.6167-22A>G** (`chr1:237627785:A>G`): deep_intronic, distance-to-splice `22.0` bp. SpliceAI `1.0`, Pangolin `0.852`, Atlas junction `8.2109375`, AG2 disease splice `3.859375`, AG2 ISM disease max `3.87890625`. Use the candidate-specific construct and confirm the predominant transcript change by sequencing.
- **CEP290 NM_025114.4(CEP290):c.4437+1G>T** (`chr12:88086038:C>A`): canonical_splice, distance-to-splice `1.0` bp. SpliceAI `1.0`, Pangolin `0.895`, Atlas junction `6.71875`, AG2 disease splice `5.1328125`, AG2 ISM disease max `5.11328125`. Use the candidate-specific construct and confirm the predominant transcript change by sequencing.

## Limits

- Minigene constructs can misrepresent native chromatin, splicing kinetics, and tissue-specific factors; a negative minigene result does not prove the variant is benign, and a positive result still requires clinical and segregation evidence.
- Deep-intronic variants can act through cryptic splice sites or pseudoexons far from the variant; construct design should include the relevant intronic context and be validated with RNA from an appropriate disease-relevant cell model if available.
- No experimental result is claimed here; this file is a plan for wet-lab follow-up.
