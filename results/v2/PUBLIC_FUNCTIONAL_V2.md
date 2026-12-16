# Public functional data search (v2)

**Scope:** PubMed queries for the 12 panel genes plus the pre-existing MaveDB target-gene search. This is a literature discovery step, not a systematic functional-data repository and not experimental validation.

## Summary

- 12 genes × 4 query types (minigene, MPRA/reporter, deep-intronic, RNA-seq + splicing).
- 252 unique gene–PMID hits were returned by PubMed (top 15 per query, sorted by relevance); counts reflect PubMed indexing, not independent functional assays.
- Hits by gene: LMNA 40, ABCA4 33, MYBPC3 27, USH2A 25, CEP290 23, KCNQ1 23, RYR2 19, SCN5A 18, KCNH2 16, MYH7 14, PKP2 8, PRPH2 6.
- Query-type tags (not mutually exclusive): deep-intronic 73, minigene 68, RNA-seq+splicing 47, MPRA/reporter 40; 14 hits combined deep-intronic + minigene; 4 combined deep-intronic + minigene + reporter.
- Pre-existing MaveDB target-gene search: 12 rows, **0 noncoding splice/minigene score sets**. The protein-level score sets are not noncoding splice assays.

## What the search found

- Evidence is mostly **variant-specific minigene, RT-PCR, or case-level splicing studies**, not high-throughput noncoding functional maps for these 12 genes.
- Examples of relevant literature (for manual review; not used as labels):
  - `ABCA4`: deep-intronic and minigene/splicing studies (e.g., PMID 28118664); a benchmarking paper using functional splice assays (PMID 33942434) is not an ABCA4-only dataset.
  - `CEP290`: antisense-oligonucleotide and splicing-defect studies (e.g., PMID 29188506); deep-intronic CEP290 is a known splicing target, but this does not supply a general VUS map.
  - `USH2A`: minigene splicing assays (PMID 41007806) and targeted long-read RNA-seq studies (PMID 39120292); noncoding/antisense studies (PMID 39629117).
  - `KCNQ1`/`KCNH2`/`SCN5A`: functional splice-assay and case studies, including a channelopathy functional-assay paper (PMID 36197721) and SCN5A intron-retention/splice-correction reports (PMIDs 34422849, 41110957).
  - `MYH7`, `PRPH2`, `RYR2`: reports of deep-intronic or aberrant splicing (e.g., PMID 41199729, 41210588), but again variant-specific.
- Many `mpra_reporter` and `rna_seq_splicing` hits are unrelated biology (miRNA, cancer, or generic RNA-seq); they are retained in the CSV with query tags so they can be filtered.

## Bottom line

No public, gene-panel-wide MPRA/minigene dataset for these noncoding VUS was identified by this search. The available public functional evidence is sparse and variant-specific. A small external functional set would need to be assembled by manual curation of these papers (or generated experimentally); this search alone does not turn computational rankings into biological evidence.

## Files

- `results/v2/public_functional_v2_pubmed.csv`: deduplicated gene–PMID hits with query type, title, date, journal, assay tags, and URL.
- `results/v2/public_functional_v2_summary.json`: query counts and summary metadata.
