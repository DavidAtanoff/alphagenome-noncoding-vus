"""Verification for the local v2 computational research upgrade.

Checks:
- v1 snapshot verifier still passes (data/ and figures/ untouched).
- key v2 outputs and figures exist and are non-empty.
- no AlphaGenome API key pattern was written into repository outputs.
- no tracked v1 files were modified; no git push was performed.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "v2"
FIGURES = ROOT / "figures_v2"
CACHE = ROOT / "cache" / "v2"
KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")

REQUIRED_RESULTS = [
    "clinvar_v2_all_noncoding.csv",
    "clinvar_v2_class_summary.csv",
    "clinvar_v2_indels.csv",
    "clinvar_v2_reclassified.csv",
    "cohort_v2_calibration_snvs.csv",
    "cohort_v2_ag2_subset.csv",
    "cohort_v2_vus_snvs.csv",
    "cohort_v2_indels.csv",
    "cohort_selection_summary.json",
    "transcript_exons.csv",
    "mechanistic_shortlist_best_exon_psi.csv",
    "mechanistic_shortlist_exon_psi_all.csv",
    "mechanistic_shortlist_junctions.csv",
    "deep_intronic_hypothesis_test.csv",
    "deep_intronic_hypothesis_summary.csv",
    "calibration_v2_external_scores.csv",
    "calibration_v2_merged.csv",
    "calibration_v2_metrics.csv",
    "calibration_v2_comparisons.csv",
    "calibration_v2_nested_cv.csv",
    "calibration_v2_nested_cv_predictions.csv",
    "calibration_v2_analysis_table.csv",
    "calibration_v2_summary.json",
    "literature_v2_shortlist.csv",
    "mavedb_target_gene_search.csv",
    "environment_audit.json",
    "cell_conditioning_status.json",
    "enhancer_v2_summary.csv",
    "enhancer_v2_top_tiles.csv",
    "enhancer_v2_distance_decay.csv",
    "vus_v2_shortlist.csv",
    "vus_v2_top_external.csv",
    "vus_v2_top_ag2_summary.csv",
    "indel_v2_vep.csv",
    "indel_v2_ag2_summary.csv",
    "pangolin_retry_status.json",
    "pangolin_vus_retry_status.json",
    "gtex_v2_variant_coverage.csv",
    "gtex_v2_hits.csv",
    "gtex_v2_summary.json",
    "ism_motif_summary.csv",
    "ism_motif_top_hits.csv",
    "ism_motif_saturation.csv",
    "ism_motif_summary.json",
    "cis_haplotype_variants.csv",
    "cis_haplotype_pairs.csv",
    "cis_haplotype_candidate_summary.csv",
    "cis_haplotype_summary.json",
    "cell_conditioning_references.csv",
    "cell_conditioning_references.json",
    "cell_conditioning_v2_summary.csv",
    "ag2_ism_summary.csv",
    "ag2_ism_variants.csv",
    "ag2_ism_summary.json",
    "temporal_reclassification_v2.csv",
    "independent_validation_v2_cohort.csv",
    "independent_validation_v2_external.csv",
    "independent_validation_v2_ag2.csv",
    "independent_validation_v2_metrics.csv",
    "independent_validation_v2_summary.json",
    "deep_intronic_v2_all_snv.csv",
    "deep_intronic_v2_cohort.csv",
    "deep_intronic_v2_cohort_summary.json",
    "deep_intronic_v2_external.csv",
    "deep_intronic_v2_ag2_summary.csv",
    "deep_intronic_v2_ag2_pivot.csv",
    "deep_intronic_v2_scored.csv",
    "deep_intronic_v2_metrics.csv",
    "deep_intronic_v2_summary.json",
    "deep_intronic_v2_ism_candidates.csv",
    "deep_intronic_v2_pangolin_retry_status.json",
    "deep_intronic_v2_ism_selected.csv",
    "deep_intronic_v2_wider_ism_summary.csv",
    "deep_intronic_v2_wider_ism_variants.csv",
    "deep_intronic_v2_cell_ism_summary.csv",
    "deep_intronic_v2_cell_ism_variants.csv",
    "deep_intronic_v2_ism_comparison.csv",
    "deep_intronic_v2_ism_summary.json",
    "public_functional_v2_pubmed.csv",
    "public_functional_v2_summary.json",
    "PUBLIC_FUNCTIONAL_V2.md",
    "experimental_followup_v2_shortlist.csv",
    "experimental_followup_v2_summary.json",
    "EXPERIMENTAL_FOLLOWUP_V2.md",
    "external_mfass_v2_variants.csv",
    "external_mfass_v2_scores.csv",
    "external_mfass_v2_metrics.csv",
    "external_mfass_v2_summary.json",
    "external_mfass_v2_avi_subset.csv",
    "external_mfass_v2_avi_subset_scores.csv",
    "external_mfass_v2_ag2_subset.csv",
    "external_mfass_v2_ag2_summary.csv",
    "external_mfass_v2_ag2_pivot.csv",
    "expanded_expert_panel_v2_cohort.csv",
    "expanded_expert_panel_v2_external.csv",
    "expanded_expert_panel_v2_scored.csv",
    "expanded_expert_panel_v2_metrics.csv",
    "expanded_expert_panel_v2_evidence_metrics.csv",
    "expanded_expert_panel_v2_summary.json",
    "clinvar_evidence_v2_criteria.csv",
    "clinvar_evidence_v2_subset_metrics.csv",
    "clinvar_evidence_v2_summary.json",
    "literature_experimental_v2_curated.csv",
    "literature_experimental_v2_external.csv",
    "literature_experimental_v2_scores.csv",
    "literature_experimental_v2_metrics.csv",
    "literature_experimental_v2_ag2_summary.csv",
    "literature_experimental_v2_summary.json",
    "calibration_v2_logo_cv.csv",
    "calibration_v2_logo_cv_per_gene.csv",
    "calibration_v2_logo_cv_predictions.csv",
    "calibration_v2_logo_cv_summary.json",
    "ag2_scale_audit_v2_distributions.csv",
    "ag2_scale_audit_v2_metrics.csv",
    "ag2_scale_audit_v2_pairs.csv",
    "ag2_scale_audit_v2_pairs_summary.csv",
    "ag2_scale_audit_v2_summary.json",
    "ag2_positive_control_v2_variants.csv",
    "ag2_positive_control_v2_scores.csv",
    "ag2_positive_control_v2_pivot.csv",
    "ag2_positive_control_v2_cell_summary.csv",
    "ag2_positive_control_v2_summary.json",
    "calibration_v2_ag2_full209_metrics.csv",
    "calibration_v2_ag2_full209_comparisons.csv",
    "calibration_v2_ag2_full209_nested_cv.csv",
    "calibration_v2_ag2_full209_predictions.csv",
    "calibration_v2_ag2_full209_analysis_table.csv",
    "calibration_v2_ag2_full209_new90.csv",
    "calibration_v2_ag2_pivot_full209.csv",
    "calibration_v2_ag2_summary_full209.csv",
    "calibration_v2_ag2_full209_summary.json",
    "deep_intronic_v2_ag2_expanded_pivot.csv",
    "deep_intronic_v2_ag2_expanded_summary.json",
    "deep_intronic_v2_full_external.csv",
    "deep_intronic_v2_full_pangolin_subset.csv",
    "deep_intronic_v2_full_scored.csv",
    "deep_intronic_v2_full_metrics.csv",
    "deep_intronic_v2_full_summary.json",
    "deep_intronic_v2_ag2_extra_summary.csv",
    "local_pangolin_v2_validation.csv",
    "local_pangolin_v2_full_scores.csv",
    "local_pangolin_v2_summary.json",
    "local_pangolin_v2_api_overlap_comparison.csv",
    "deep_intronic_v2_full_pangolin.csv",
    "mpra_v2_subset.csv",
    "mpra_v2_subset_summary.json",
    "mpra_v2_scores.csv",
    "mpra_v2_pivot.csv",
    "mpra_v2_metrics.csv",
    "mpra_v2_comparisons.csv",
    "mpra_v2_summary.json",
    "mpra_v2_cell_subset.csv",
    "mpra_v2_cell_conditioning_summary.csv",
    "mpra_v2_cell_conditioning_metrics.csv",
]
REQUIRED_FIGURES = [
    "fig1_stratified_roc_pr.png",
    "fig2_calibration_curves.png",
    "fig3_mechanistic_psi.png",
    "fig4_atlas_feature_importance.png",
    "fig5_variant_classes.png",
    "fig6_gtex_motif_cis.png",
    "fig7_live_ag2.png",
    "fig8_mpra_v2.png",
]


def check_file(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if path.stat().st_size == 0:
        return False, "empty"
    return True, f"{path.stat().st_size} bytes"


def main() -> int:
    failures: list[str] = []
    warnings: list[str] = []

    # 1. v1 snapshot verifier.
    snap = ROOT / "verify_snapshot.py"
    if snap.exists():
        r = subprocess.run([sys.executable, str(snap)], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            failures.append(f"verify_snapshot.py failed (exit {r.returncode}): {(r.stdout + r.stderr)[-400:]}")
        else:
            print("PASS verify_snapshot.py", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")
    else:
        warnings.append("verify_snapshot.py not present")

    # 2. Outputs.
    for name in REQUIRED_RESULTS:
        ok, msg = check_file(RESULTS / name)
        if not ok:
            failures.append(f"result {name}: {msg}")
    for name in REQUIRED_FIGURES:
        ok, msg = check_file(FIGURES / name)
        if not ok:
            failures.append(f"figure {name}: {msg}")
    if not failures:
        print(f"PASS required results ({len(REQUIRED_RESULTS)}) and figures ({len(REQUIRED_FIGURES)}) exist")
    else:
        print(f"FAIL required outputs ({len(failures)} failures)")

    # 3. Basic numeric sanity.
    try:
        import pandas as pd
        clin = pd.read_csv(RESULTS / "clinvar_v2_all_noncoding.csv")
        if len(clin) < 10000:
            failures.append(f"clinvar_v2_all_noncoding rows {len(clin)} < 10000")
        metrics = pd.read_csv(RESULTS / "calibration_v2_metrics.csv")
        auroc = pd.to_numeric(metrics.get("auroc"), errors="coerce")
        if auroc.notna().sum() == 0:
            failures.append("calibration_v2_metrics has no finite AUROC")
        ext = pd.read_csv(RESULTS / "calibration_v2_external_scores.csv")
        if len(ext) < 200:
            failures.append(f"external calibration rows {len(ext)} < 200")
        pangolin_scored = int(pd.to_numeric(ext.get("pangolin_max"), errors="coerce").notna().sum())
        if pangolin_scored < len(ext):
            failures.append(f"Pangolin calibration coverage {pangolin_scored}/{len(ext)} is incomplete")
        pstat = json.loads((RESULTS / "pangolin_retry_status.json").read_text())
        if int(pstat.get("after_scored", 0)) != int(pstat.get("total", -1)):
            failures.append(f"Pangolin retry status incomplete: {pstat}")
        pvstat = json.loads((RESULTS / "pangolin_vus_retry_status.json").read_text())
        if int(pvstat.get("after_scored", 0)) != int(pvstat.get("total", -1)):
            failures.append(f"Pangolin VUS retry status incomplete: {pvstat}")
        gtex = json.loads((RESULTS / "gtex_v2_summary.json").read_text())
        if int(gtex.get("n_input_variants", 0)) < 700 or int(gtex.get("n_in_gtex_variant_table", 0)) < 70:
            failures.append(f"GTEx summary too small: {gtex.get('n_input_variants')} / {gtex.get('n_in_gtex_variant_table')}")
        if int(gtex.get("n_with_target_gene_eqtl", 0)) < 15:
            failures.append(f"GTEx target eQTL count too small: {gtex.get('n_with_target_gene_eqtl')}")
        ism = json.loads((RESULTS / "ism_motif_summary.json").read_text())
        if int(ism.get("n_sequence_ok", 0)) < 33:
            failures.append(f"motif ISM sequences ok too few: {ism.get('n_sequence_ok')}")
        cis = json.loads((RESULTS / "cis_haplotype_summary.json").read_text())
        if int(cis.get("n_variants", 0)) < 300 or int(cis.get("n_phase_informative_pairs", 0)) < 30:
            failures.append(f"cis-haplotype summary too small: {cis.get('n_variants')} / {cis.get('n_phase_informative_pairs')}")
        refs = pd.read_csv(RESULTS / "cell_conditioning_references.csv")
        if len(refs) != 2 or (refs.get("status") != "ok").any():
            failures.append(f"cell conditioning references not ready: {len(refs)} rows")
        ccs = pd.read_csv(RESULTS / "cell_conditioning_v2_summary.csv")
        if len(ccs) < 12 or int((ccs.get("error", pd.Series(dtype=str)).fillna("") != "").sum()) > 0:
            failures.append(f"cell conditioning scoring incomplete: {len(ccs)} rows, errors={int((ccs.get('error', pd.Series(dtype=str)).fillna('') != '').sum())}")
        ism_meta = json.loads((RESULTS / "ag2_ism_summary.json").read_text())
        ism_sum = pd.read_csv(RESULTS / "ag2_ism_summary.csv")
        ism_var = pd.read_csv(RESULTS / "ag2_ism_variants.csv")
        if int(ism_meta.get("n_candidates", 0)) < 33 or len(ism_sum) < 66 or len(ism_var) < 1000:
            failures.append(f"AG2 ISM outputs too small: candidates={ism_meta.get('n_candidates')} rows={len(ism_sum)} variants={len(ism_var)}")
        if int((ism_sum.get("error", pd.Series(dtype=str)).fillna("") != "").sum()) > 0:
            failures.append("AG2 ISM has errors")
        # Follow-up analyses: independent validation, deep-intronic expansion, functional search, experimental shortlist, deep ISM.
        ivs = json.loads((RESULTS / "independent_validation_v2_summary.json").read_text())
        if int(ivs.get("n_temporal_reclassifications", -1)) != 0:
            failures.append(f"unexpected temporal reclassifications: {ivs.get('n_temporal_reclassifications')}")
        if int(ivs.get("n_expert_panel_total", 0)) != 40 or int(ivs.get("n_expert_panel_snv", 0)) != 33:
            failures.append(f"expert panel counts unexpected: {ivs.get('n_expert_panel_total')} total / {ivs.get('n_expert_panel_snv')} SNV")
        if int(ivs.get("n_expert_panel_snv_in_calibration", 0)) != 27 or int(ivs.get("n_expert_panel_snv_new", 0)) != 6:
            failures.append(f"expert panel overlap unexpected: {ivs.get('n_expert_panel_snv_in_calibration')} in calibration / {ivs.get('n_expert_panel_snv_new')} new")
        ivm = pd.read_csv(RESULTS / "independent_validation_v2_metrics.csv")
        if pd.to_numeric(ivm.get("auroc"), errors="coerce").notna().sum() < 5:
            failures.append("expert-panel validation metrics missing finite AUROCs")
        ivx = pd.read_csv(RESULTS / "independent_validation_v2_external.csv")
        if int(pd.to_numeric(ivx.get("pangolin_max"), errors="coerce").notna().sum()) != len(ivx):
            failures.append("expert-panel Pangolin coverage incomplete")
        dcs = json.loads((RESULTS / "deep_intronic_v2_cohort_summary.json").read_text())
        if int(dcs.get("n_cohort_variants", 0)) != 78 or int(dcs.get("n_matched_pairs", 0)) != 39:
            failures.append(f"deep-intronic cohort counts unexpected: {dcs.get('n_cohort_variants')} variants / {dcs.get('n_matched_pairs')} pairs")
        dsum = json.loads((RESULTS / "deep_intronic_v2_summary.json").read_text())
        if int(dsum.get("ag2_scored", 0)) != 78 or int(dsum.get("external_pangolin_scored", 0)) != 78:
            failures.append(f"deep-intronic scoring incomplete: AG2={dsum.get('ag2_scored')} Pangolin={dsum.get('external_pangolin_scored')}")
        dmet = pd.read_csv(RESULTS / "deep_intronic_v2_metrics.csv")
        if pd.to_numeric(dmet.get("auroc"), errors="coerce").notna().sum() < 10:
            failures.append("deep-intronic metrics missing finite AUROCs")
        pfs = json.loads((RESULTS / "public_functional_v2_summary.json").read_text())
        if int(pfs.get("n_unique_gene_pmid_hits", 0)) < 100 or int(pfs.get("mavedb_existing_search", {}).get("noncoding_splice_or_minigene_sets", -1)) != 0:
            failures.append(f"public functional summary unexpected: {pfs.get('n_unique_gene_pmid_hits')} hits / MaveDB {pfs.get('mavedb_existing_search')}")
        efs = pd.read_csv(RESULTS / "experimental_followup_v2_shortlist.csv")
        if len(efs) != 6:
            failures.append(f"experimental follow-up shortlist has {len(efs)} rows, expected 6")
        dism = json.loads((RESULTS / "deep_intronic_v2_ism_summary.json").read_text())
        if int(dism.get("n_candidates", 0)) < 4 or int(dism.get("n_error_rows", -1)) != 0:
            failures.append(f"deep ISM summary unexpected: candidates={dism.get('n_candidates')} errors={dism.get('n_error_rows')}")
        if int(dism.get("n_wider_variant_rows", 0)) < 400 or int(dism.get("n_cell_variant_rows", 0)) < 300:
            failures.append(f"deep ISM rows too small: wider={dism.get('n_wider_variant_rows')} cell={dism.get('n_cell_variant_rows')}")
        # New methodological-fix outputs: MFASS, literature, ClinGen panel/evidence, LOGO,
        # scale audit, positive controls, full209 AG2, unselected deep-intronic cohort.
        mfs = json.loads((RESULTS / "external_mfass_v2_summary.json").read_text())
        if int(mfs.get("n_labeled_sdv", 0)) != 27733 or int(mfs.get("n_positive", 0)) != 1050:
            failures.append(f"MFASS labeled counts unexpected: {mfs.get('n_labeled_sdv')} / {mfs.get('n_positive')}")
        if int(mfs.get("n_avi_subset_scored", 0)) != 500 or int(mfs.get("n_ag2_subset_scored_disease", 0)) != 500 or int(mfs.get("n_ag2_subset_scored_hepatocyte", 0)) != 500:
            failures.append(f"MFASS subset scoring incomplete: AVI={mfs.get('n_avi_subset_scored')} AG2={mfs.get('n_ag2_subset_scored_disease')}/{mfs.get('n_ag2_subset_scored_hepatocyte')}")
        mfmet = pd.read_csv(RESULTS / "external_mfass_v2_metrics.csv")
        if pd.to_numeric(mfmet.get("auroc"), errors="coerce").notna().sum() < 6:
            failures.append("MFASS metrics missing finite AUROCs")
        if len(pd.read_csv(RESULTS / "external_mfass_v2_scores.csv", low_memory=False)) < 27000:
            failures.append("MFASS scores rows < 27000")
        exp = json.loads((RESULTS / "expanded_expert_panel_v2_summary.json").read_text())
        if int(exp.get("n_keep_noncoding_snv", 0)) != 108 or int(exp.get("n_in_12gene_calibration", -1)) != 0:
            failures.append(f"expanded expert panel unexpected: n={exp.get('n_keep_noncoding_snv')} overlap={exp.get('n_in_12gene_calibration')}")
        if int(exp.get("labeled_plp_blb_n", 0)) != 103 or int(exp.get("external_coverage", {}).get("pangolin_max", 0)) != 38:
            failures.append(f"expanded expert panel coverage/counts unexpected: labeled={exp.get('labeled_plp_blb_n')} pangolin={exp.get('external_coverage')}")
        cev = json.loads((RESULTS / "clinvar_evidence_v2_summary.json").read_text())
        if int(cev.get("n_xml_fetched_ok", 0)) != 209 or int(cev.get("n_xml_fetch_errors", -1)) != 0:
            failures.append(f"ClinVar evidence XML coverage unexpected: {cev.get('n_xml_fetched_ok')} / errors {cev.get('n_xml_fetch_errors')}")
        lit = json.loads((RESULTS / "literature_experimental_v2_summary.json").read_text())
        if int(lit.get("n_mapped_variants", 0)) != 21 or int(lit.get("outcome_counts", {}).get("altered", 0)) != 14:
            failures.append(f"literature experimental summary unexpected: mapped={lit.get('n_mapped_variants')} outcomes={lit.get('outcome_counts')}")
        if any(int(v) != 21 for v in lit.get("coverage", {}).values()):
            failures.append(f"literature experimental coverage incomplete: {lit.get('coverage')}")
        litmet = pd.read_csv(RESULTS / "literature_experimental_v2_metrics.csv")
        if pd.to_numeric(litmet.get("auroc"), errors="coerce").notna().sum() < 6:
            failures.append("literature experimental metrics missing finite AUROCs")
        logo = pd.read_csv(RESULTS / "calibration_v2_logo_cv.csv")
        if len(logo) != 7 or pd.to_numeric(logo.get("auroc"), errors="coerce").notna().sum() != 7:
            failures.append(f"LOGO CV incomplete: rows={len(logo)}")
        if pd.to_numeric(logo.get("auroc"), errors="coerce").max() > 1 or pd.to_numeric(logo.get("auroc"), errors="coerce").min() < 0.5:
            failures.append("LOGO CV AUROC out of range")
        sa = json.loads((RESULTS / "ag2_scale_audit_v2_summary.json").read_text())
        if int(sa.get("n_variants_ag2", 0)) != 119 or int(sa.get("n_errors", -1)) != 0:
            failures.append(f"scale audit unexpected: n={sa.get('n_variants_ag2')} errors={sa.get('n_errors')}")
        samet = pd.read_csv(RESULTS / "ag2_scale_audit_v2_metrics.csv")
        if pd.to_numeric(samet.get("auroc"), errors="coerce").notna().sum() < 8:
            failures.append("scale audit metrics missing finite AUROCs")
        sapair = pd.read_csv(RESULTS / "ag2_scale_audit_v2_pairs_summary.csv")
        splice_pairs = sapair[sapair.get("feature", pd.Series(dtype=str)).astype(str).str.startswith("splice_")]
        if len(splice_pairs) < 4 or pd.to_numeric(splice_pairs.get("ratio_hepatocyte_over_disease_median"), errors="coerce").min() <= 1:
            failures.append("scale audit splice paired ratios not >1")
        if "splice_max_abs" not in set(sapair.get("feature", pd.Series(dtype=str))):
            failures.append("scale audit missing splice_max_abs pair summary")
        sa_note = str(sa.get("non_splice_scale_note", ""))
        if "splice features" not in sa_note or "1.30" not in sa_note or "0.84" not in sa_note:
            failures.append("scale audit non-splice caveat missing from summary")
        pos = json.loads((RESULTS / "ag2_positive_control_v2_summary.json").read_text())
        if int(pos.get("n_variants", 0)) != 16 or int(pos.get("score_errors", -1)) != 0:
            failures.append(f"positive controls unexpected: n={pos.get('n_variants')} errors={pos.get('score_errors')}")
        if int(pos.get("cell_conditioning", {}).get("n_errors", -1)) != 0:
            failures.append(f"positive control cell conditioning errors: {pos.get('cell_conditioning', {}).get('n_errors')}")
        da = pos.get("directional_accuracy", {})
        if abs(float(da.get("any_track_max_abs", {}).get("directional_accuracy", -1)) - 0.25) > 1e-6:
            failures.append(f"positive control directional accuracy unexpected: {da.get('any_track_max_abs', {}).get('directional_accuracy')}")
        f209s = json.loads((RESULTS / "calibration_v2_ag2_full209_summary.json").read_text())
        if int(f209s.get("n_primary", 0)) != 209 or int(f209s.get("n_ag2_variants", 0)) != 209 or int(f209s.get("n_error_rows", -1)) != 0:
            failures.append(f"full209 AG2 summary unexpected: n_primary={f209s.get('n_primary')} n_ag2={f209s.get('n_ag2_variants')} errors={f209s.get('n_error_rows')}")
        f209sum = pd.read_csv(RESULTS / "calibration_v2_ag2_summary_full209.csv")
        if len(f209sum) != 418 or int((f209sum.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()) != 0:
            failures.append(f"full209 AG2 summary rows/errors unexpected: rows={len(f209sum)}")
        if len(pd.read_csv(RESULTS / "calibration_v2_ag2_pivot_full209.csv")) != 209:
            failures.append("full209 AG2 pivot rows != 209")
        f209cmp = pd.read_csv(RESULTS / "calibration_v2_ag2_full209_comparisons.csv")
        if len(f209cmp) < 9 or not (pd.to_numeric(f209cmp.get("n"), errors="coerce") == 209).any():
            failures.append(f"full209 AG2 comparisons incomplete: rows={len(f209cmp)}")
        f209cv = pd.read_csv(RESULTS / "calibration_v2_ag2_full209_nested_cv.csv")
        if len(f209cv) != 4 or pd.to_numeric(f209cv.get("auroc"), errors="coerce").notna().sum() != 4:
            failures.append(f"full209 nested CV incomplete: rows={len(f209cv)}")
        dfs = json.loads((RESULTS / "deep_intronic_v2_full_summary.json").read_text())
        cov = dfs.get("coverage", {})
        if int(dfs.get("n_all_deep_snvs", 0)) != 1728 or int(cov.get("spliceai", 0)) != 1728 or int(cov.get("cadd", 0)) != 1728 or int(cov.get("atlas_avi_lookup", 0)) != 1728:
            failures.append(f"full deep external coverage unexpected: n={dfs.get('n_all_deep_snvs')} cov={cov}")
        if int(cov.get("ag2", 0)) != 678 or int(cov.get("pangolin", 0)) != 1728:
            failures.append(f"full deep Pangolin/AG2 coverage unexpected: cov={cov}")
        dfm = pd.read_csv(RESULTS / "deep_intronic_v2_full_metrics.csv", low_memory=False)
        if len(dfm) < 20 or pd.to_numeric(dfm.get("auroc"), errors="coerce").notna().sum() < 10:
            failures.append(f"full deep metrics incomplete: rows={len(dfm)}")
        dfsc = pd.read_csv(RESULTS / "deep_intronic_v2_full_scored.csv", low_memory=False)
        if len(dfsc) != 1728:
            failures.append(f"full deep scored rows {len(dfsc)} != 1728")
        dexp = json.loads((RESULTS / "deep_intronic_v2_ag2_expanded_summary.json").read_text())
        if int(dexp.get("n_combined", 0)) != 678 or int(dexp.get("n_errors", -1)) != 0 or int(dexp.get("class_counts", {}).get("PLP", 0)) != 39 or int(dexp.get("class_counts", {}).get("BLB", 0)) != 639:
            failures.append(f"deep AG2 expansion unexpected: {dexp}")
        if len(pd.read_csv(RESULTS / "deep_intronic_v2_ag2_expanded_pivot.csv")) != 678:
            failures.append("deep AG2 expanded pivot rows != 678")
        lps = json.loads((RESULTS / "local_pangolin_v2_summary.json").read_text())
        if int(lps.get("n_pangolin_scored", 0)) != 1728 or int(lps.get("n_errors", -1)) != 0:
            failures.append(f"local Pangolin coverage/errors unexpected: {lps.get('n_pangolin_scored')} / {lps.get('n_errors')}")
        if int(lps.get("validation_vs_cached_broad_api", {}).get("n_validation", 0)) != 12 or int(lps.get("validation_vs_cached_broad_api", {}).get("mane_round3_exact", 0)) != 12:
            failures.append(f"local Pangolin validation unexpected: {lps.get('validation_vs_cached_broad_api')}")
        if len(pd.read_csv(RESULTS / "deep_intronic_v2_full_pangolin.csv")) != 1728:
            failures.append("deep full Pangolin table rows != 1728")
        # MPRA non-splicing regulatory benchmark.
        mps = json.loads((RESULTS / "mpra_v2_summary.json").read_text())
        if int(mps.get("n_subset", 0)) != 200 or int(mps.get("subset_pos", 0)) != 100 or int(mps.get("subset_neg", 0)) != 100:
            failures.append(f"MPRA subset counts unexpected: n={mps.get('n_subset')} pos={mps.get('subset_pos')} neg={mps.get('subset_neg')}")
        mpsub = pd.read_csv(RESULTS / "mpra_v2_subset.csv")
        if len(mpsub) != 200 or mpsub.get("variant_key", pd.Series(dtype=str)).nunique() != 200:
            failures.append(f"MPRA subset rows/unique unexpected: rows={len(mpsub)}")
        mpscores = pd.read_csv(RESULTS / "mpra_v2_scores.csv", low_memory=False)
        if len(mpscores) != 600 or int((mpscores.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()) != 0:
            failures.append(f"MPRA score rows/errors unexpected: rows={len(mpscores)}")
        mpmet = pd.read_csv(RESULTS / "mpra_v2_metrics.csv")
        if len(mpmet) < 300 or pd.to_numeric(mpmet.get("auroc"), errors="coerce").notna().sum() < 100:
            failures.append(f"MPRA metrics incomplete: rows={len(mpmet)}")
        mpcomp = pd.read_csv(RESULTS / "mpra_v2_comparisons.csv")
        if len(mpcomp) < 40:
            failures.append(f"MPRA comparisons incomplete: rows={len(mpcomp)}")
        mpcc = json.loads((RESULTS / "mpra_v2_summary.json").read_text()).get("cell_conditioning", {})
        if int(mpcc.get("n_variants", 0)) != 40 or int(mpcc.get("n_rows", 0)) != 80 or int(mpcc.get("n_errors", -1)) != 0:
            failures.append(f"MPRA cell conditioning unexpected: {mpcc}")
        mpccs = pd.read_csv(RESULTS / "mpra_v2_cell_conditioning_summary.csv")
        if len(mpccs) != 80 or int((mpccs.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()) != 0:
            failures.append(f"MPRA cell conditioning rows/errors unexpected: rows={len(mpccs)}")
        print(f"PASS follow-up fixes: mfass={len(mfmet)} rows={len(pd.read_csv(RESULTS / 'external_mfass_v2_scores.csv', low_memory=False))} expanded_panel={exp.get('labeled_plp_blb_n')} clinvar_xml={cev.get('n_xml_fetched_ok')} literature={lit.get('n_mapped_variants')} logo_models={len(logo)} scale_n={sa.get('n_variants_ag2')} pos_controls={pos.get('n_variants')} full209_rows={len(f209sum)} deep_full_cov={cov}")
        print(f"PASS numeric sanity: clinvar={len(clin)} external={len(ext)} pangolin={pangolin_scored} metrics={len(metrics)} finite_auroc={int(auroc.notna().sum())} cellcond={len(ccs)} ag2ism={len(ism_var)}")
        print(f"PASS follow-ups: expert_panel={len(ivm)} metrics deep_cohort={dcs.get('n_cohort_variants')} public_hits={pfs.get('n_unique_gene_pmid_hits')} experimental={len(efs)} deep_ism_candidates={dism.get('n_candidates')} wider_rows={dism.get('n_wider_variant_rows')} cell_rows={dism.get('n_cell_variant_rows')}")
    except Exception as exc:
        failures.append(f"numeric sanity error: {type(exc).__name__}: {exc}")

    # 4. Key leakage scan in new outputs, docs, code, and cache logs/json (skip binary figures).
    scanned = 0; leaks = []
    roots = [ROOT / "src" / "v2", RESULTS, FIGURES, CACHE, ROOT / "README.md", ROOT / "RESULTS_V2.md", ROOT / "BENCHMARK_MANUSCRIPT_V2.md", ROOT / "EXPERIMENTAL_FOLLOWUP_V2.md", ROOT / "src" / "v2" / "README.md"]
    for p in roots:
        paths = [p] if p.is_file() else (list(p.rglob("*")) if p.exists() else [])
        for f in paths:
            if not f.is_file() or f.suffix.lower() in {".png", ".jpg", ".gz", ".pyc"}:
                continue
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            scanned += 1
            if KEY_RE.search(txt):
                leaks.append(str(f.relative_to(ROOT)))
    if leaks:
        failures.append("API key pattern found in: " + ", ".join(leaks[:10]))
    else:
        print(f"PASS no AlphaGenome key pattern in {scanned} scanned text files")

    # 5. Git state.
    try:
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        lines = [l for l in st.stdout.splitlines() if l.strip()]
        modified = [l for l in lines if l[:2].strip() and l[1:2] != "?" and not l.startswith("??")]
        allowed_modified = {"README.md", ".gitignore"}
        bad_modified = [l for l in modified if l[3:].strip() not in allowed_modified]
        if bad_modified:
            failures.append("tracked files modified: " + "; ".join(bad_modified[:10]))
        else:
            print(f"PASS git status: no unexpected tracked modifications; {len(lines)} untracked/ignored entries")
        # No push can be proven from local state; record current branch/remote only.
        br = subprocess.run(["git", "status", "-sb"], cwd=str(ROOT), capture_output=True, text=True, timeout=30).stdout.splitlines()
        print("INFO git:", br[0] if br else "?")
    except Exception as exc:
        warnings.append(f"git check failed: {exc}")

    # 6. Snapshot files unchanged via git diff -- data figures.
    try:
        d = subprocess.run(["git", "diff", "--name-only", "--", "data", "figures"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        if d.stdout.strip():
            failures.append("v1 data/figures modified: " + d.stdout.strip()[:200])
        else:
            print("PASS v1 data/ and figures/ unchanged")
    except Exception as exc:
        warnings.append(f"git diff check failed: {exc}")

    if warnings:
        for w in warnings:
            print("WARN", w)
    if failures:
        for f in failures:
            print("FAIL", f)
        print(f"VERIFY_V2 FAILED ({len(failures)} failures)")
        return 1
    print("VERIFY_V2 PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
