"""Build DISCOVERY_REPORT.md from saved, auditable result tables."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import FIGURES, RESULTS, ROOT


def _isnan(x: Any) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, np.floating) and np.isnan(x)) or (isinstance(x, pd.Timestamp) and pd.isna(x))
    except Exception:
        return False


def fmt(x: Any, nd: int = 3, default: str = "NA") -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return default
    try:
        if isinstance(x, (int, np.integer)):
            return str(int(x))
        f = float(x)
        if math.isnan(f) or math.isinf(f):
            return default
        if f != 0 and (abs(f) < 10 ** (-nd) or abs(f) >= 1e5):
            return f"{f:.2e}"
        return f"{f:.{nd}f}".rstrip("0").rstrip(".") if nd > 0 else f"{f:.0f}"
    except Exception:
        return str(x)


def fmt_p(x: Any) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    try:
        f = float(x)
        return f"{f:.2e}" if (f != 0 and abs(f) < 1e-4) else f"{f:.3g}"
    except Exception:
        return str(x)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    def clean(s: Any) -> str:
        return str(s).replace("|", "\\|").replace("\n", " ")

    out = ["| " + " | ".join(clean(h) for h in headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(clean(c) for c in r) + " |")
    return "\n".join(out)


def _metric(metrics: pd.DataFrame, name: str) -> dict[str, Any]:
    sub = metrics[metrics["metric"] == name]
    if sub.empty:
        return {}
    return sub.iloc[0].to_dict()


def _rsid(v: Any) -> str:
    s = "" if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v).strip()
    return s if s.startswith("rs") else "none"


def _drug_text(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "none"
    s = str(v).strip()
    return "none" if not s or s.lower() in ("nan", "none identified") else s


def _af_text(found: Any, af: Any) -> str:
    if str(found).lower() == "false":
        return "absent (gnomAD r4)"
    if af is None or (isinstance(af, float) and math.isnan(af)):
        return "not found / lookup failed"
    f = float(af)
    if f == 0:
        return "0 (found; AC=0 in queried summary)"
    return f"{f:.2e}"


def build_report() -> Path:
    summary = json.loads((RESULTS / "calibration_summary.json").read_text())
    metrics = pd.read_csv(RESULTS / "calibration_metrics.csv")
    cal = pd.read_csv(RESULTS / "calibration_scored.csv").loc[:, lambda d: ~d.columns.duplicated()]
    df = pd.read_csv(RESULTS / "vus_final_ranked.csv").loc[:, lambda d: ~d.columns.duplicated()]
    lit = pd.read_csv(RESULTS / "variant_literature_checks.csv").loc[:, lambda d: ~d.columns.duplicated()]
    drugs = pd.read_csv(RESULTS / "drug_leads.csv").loc[:, lambda d: ~d.columns.duplicated()]
    genes = pd.read_csv(RESULTS / "gene_annotations.csv").loc[:, lambda d: ~d.columns.duplicated()]
    scout = pd.read_csv(RESULTS / "scout_gene_counts.csv")

    thr = summary["model"]["thresholds"]
    info = summary["model"]["info"]
    afs = summary["model"]["af_summary"]
    delta_hl = summary["model"]["heart_minus_liver_auroc_delta"]

    m_avi = _metric(metrics, "atlas_avi_phred")
    m_hsj = _metric(metrics, "heart_splice_junction_abs")
    m_hrna = _metric(metrics, "heart_rna_lfc_abs")
    m_lcomp_cv = _metric(metrics, "ag2_liver_composite_cv")
    m_hcomp = _metric(metrics, "ag2_heart_composite_apparent")
    m_hcomp_cv = _metric(metrics, "ag2_heart_composite_cv")
    m_delta_cv = _metric(metrics, "ag2_heart_minus_liver_composite_cv")
    m_acomp_cv = _metric(metrics, "atlas_composite_cv")

    n = len(df)
    n_absent = int((df["gnomad_found"].astype(str).str.lower() == "false").sum())
    n_present = n - n_absent
    n_canonical = int(df["title"].astype(str).str.contains(r"c\.\d+[+-][12][ACGT]>", regex=True).sum())
    n_near = n - n_canonical
    n_lof = int((df["direction_class"] == "LOF").sum())
    heart_gt_liver = int((df["ag2_heart_prob"] > df["ag2_liver_prob"]).sum())
    spearman = df[["ag2_heart_prob", "ag2_liver_prob"]].corr(method="spearman").iloc[0, 1]

    # ---------- figure paths ----------
    fig_files = []
    for name, caption in [
        ("calibration_roc_pr.png", "ROC and precision-recall curves for calibration controls."),
        ("calibration_scores.png", "Calibration score distributions and paired heart-vs-liver composite scores."),
        ("shortlist_heatmap.png", "Atlas AVI and AlphaGenome 2 heart/liver track effects for the 12 shortlisted VUS."),
        ("top_variant_tracks.png", "Local predicted REF/ALT RNA-seq and splice-junction differences for the top 4 variants."),
    ]:
        p = FIGURES / name
        if p.exists():
            fig_files.append((name, caption))

    lines: list[str] = []
    add = lines.append

    add("# Discovery Report: Non-coding VUS Mechanisms and Drug-Repurposing Hypotheses in Inherited Cardiomyopathy and Arrhythmia")
    add("")
    add("**Date:** 2026-12-15  ")
    add("**Project:** `alphagenome-noncoding-vus`  ")
    add("**Data sources:** ClinVar, gnomAD r4, Ensembl, AlphaGenome Atlas (precomputed AVI), AlphaGenome 2 live scorers, OpenTargets Platform, DGIdb, ChEMBL, HPO JAX / Monarch, PubMed and EuropePMC.")
    add("")
    add("> **Important:** All results below are **theoretical research hypotheses generated by computational models**. They are **not clinical advice**, not diagnostic interpretations, and not treatment recommendations. AlphaGenome outputs are used only for non-commercial research; no model was trained on AlphaGenome outputs. Variant classifications must be confirmed by clinical genetics laboratories and experimental assays.")
    add("")
    add("## 1. Executive summary")
    add("")
    add(f"- **Disease domain:** inherited cardiomyopathy and arrhythmia; 8 primary genes (`MYBPC3`, `MYH7`, `LMNA`, `SCN5A`, `KCNQ1`, `KCNH2`, `RYR2`, `PKP2`) plus 4 scouting-only genes (`TTN`, `DSP`, `FLNC`, `BAG3`). `TTN` was excluded from the screen because it had 6,826 non-coding VUS in the scouted slice.")
    add(f"- **Calibration benchmark (mandatory first):** {info['n_total']} strictly non-coding SNVs ({info['n_pathogenic']} ClinVar P/LP vs {info['n_benign']} rare/absent B/LB intronic controls; 7 genes; balanced 14/14). P/LP positives were {info['consequence_counts'].get('(\'PLP\', \'splice\')', 0)} canonical splice-site variants and {info['consequence_counts'].get('(\'PLP\', \'intron\')', 0)} near-splice intronic variants. `RYR2` had no parsed P/LP non-coding SNV and is absent from the calibration set (its benign controls were skipped to preserve balance).")
    add(f"- **Calibration performance:** Atlas AVI Phred AUROC **{fmt(m_avi.get('auroc'))}** (95% CI {fmt(m_avi.get('auroc_lo'))}–{fmt(m_avi.get('auroc_hi'))}), PR-AUC **{fmt(m_avi.get('pr_auc'))}**; Atlas composite cross-validated AUROC **{fmt(m_acomp_cv.get('auroc'))}**, PR-AUC **{fmt(m_acomp_cv.get('pr_auc'))}**. Live AlphaGenome 2 heart splice-junction AUROC **{fmt(m_hsj.get('auroc'))}** / PR-AUC **{fmt(m_hsj.get('pr_auc'))}**, heart RNA-seq |LFC| AUROC **{fmt(m_hrna.get('auroc'))}** / PR-AUC **{fmt(m_hrna.get('pr_auc'))}**, heart composite apparent AUROC **{fmt(m_hcomp.get('auroc'))}** but cross-validated AUROC **{fmt(m_hcomp_cv.get('auroc'))}** / PR-AUC **{fmt(m_hcomp_cv.get('pr_auc'))}**.")
    add(f"- **Critical calibration caveat:** the liver (hepatocyte) control composite achieved cross-validated AUROC **{fmt(m_lcomp_cv.get('auroc'))}** / PR-AUC **{fmt(m_lcomp_cv.get('pr_auc'))}**, and the heart-minus-liver delta AUROC was **{fmt(delta_hl.get('delta'))}** (95% CI {fmt(delta_hl['ci95'][0])} to {fmt(delta_hl['ci95'][1])}). This benchmark therefore supports variant-effect detection but **does not demonstrate heart-specificity**; the mostly canonical splice positives are detected in both cell types.")
    add(f"- **Atlas screen:** 199 ClinVar non-coding VUS (not gnomAD-annotated at selection) were scored with precomputed Atlas AVI; the top 50 by AVI Phred were annotated against gnomAD r4; **{n} rare/absent VUS** (max 2 per gene) were shortlisted for live AlphaGenome 2 scoring in heart cardiac myocytes vs hepatocytes.")
    n_found_af0 = int(((df['gnomad_found'].astype(str).str.lower() == 'true') & (pd.to_numeric(df['gnomad_af_max'], errors='coerce').fillna(0) == 0)).sum())
    add(f"- **Shortlisted variants:** {n} VUS across 7 genes, all with Atlas AVI Phred {fmt(df['avi_phred'].min(), 1)}–{fmt(df['avi_phred'].max(), 1)} (Atlas rank {int(df['atlas_rank'].min())}–{int(df['atlas_rank'].max())}); {n_absent}/{n} absent from gnomAD r4 and {n_present} present in gnomAD r4 (maximum AF {fmt(df['gnomad_af_max'].max())}; {n_found_af0} of the present records has AC=0/AF=0). **{n_canonical}** are canonical ±1/±2 splice-site VUS and **{n_near}** are near-splice intronic VUS. **{n_lof}/{n}** were assigned a loss-of-function splicing/RNA direction by AlphaGenome 2; no gain-of-function variant was found.")
    add(f"- **Cell-type comparison on shortlisted VUS:** heart composite probability exceeded liver composite probability for **{heart_gt_liver}/{n}** variants (Spearman rho = {fmt(spearman, 2)}); the opposite pattern occurred for {n - heart_gt_liver}/{n}. The heart-vs-liver delta probability was retained as a separate feature, but it is not a validated specificity test.")
    add("- **Drug-repurposing triangulation:** no high-confidence, direction-matched, FDA-approved repurposing hypothesis was identified for any variant. Two weak/mechanistic leads require major caveats: (i) **MYH7 activators** (`OMECAMTIV MECARBIL`, OpenTargets maximum stage APPROVAL; `DANICAMTIV`, PHASE_2_3) are direction-compatible only with the model-predicted loss-of-function splicing effect, which conflicts with the usual gain-of-function biology of hypertrophic cardiomyopathy; (ii) **ezogabine** (KCNQ opener, APPROVAL) is nominally direction-compatible for a predicted KCNQ1 loss-of-function but is not a selective KCNQ1 activator. RYR2 has only phenotype-level CPVT drugs (flecainide, beta-blockers) that are not direction-matched to the predicted loss-of-function. MYBPC3, LMNA, PKP2 and SCN5A had no direction-compatible approved drug.")
    add(f"- **Novelty check:** none of the 12 VUS had an exact PubMed hit for their rsID or literal HGVS notation; all remain classified as VUS in ClinVar. EuropePMC exact-query results were partly retrieved and partly unavailable due to timeouts (see Section 7). These are not novel gene discoveries; most are known ClinVar VUS at canonical or near-splice positions whose splicing impact is supported computationally.")
    add("")

    add("## 2. Disease focus and data slices")
    add("")
    add("The focused domain is inherited cardiomyopathy and arrhythmia. The primary panel contains eight genes with established Mendelian cardiomyopathy/arrhythmia roles. Four additional genes were scouted for feasibility only; TTN was not screened further because of the large non-coding VUS count. ClinVar queries were restricted to single-gene records with non-coding molecular consequences and SNV/near-splice consequences; coding-title records (for example `(p.` protein changes) were removed even when a non-coding tag was present.")
    add("")
    scount = scout.pivot_table(index="gene", columns="class", values="count", aggfunc="sum").fillna(0).astype(int).reset_index()
    srows = [[r["gene"], int(r.get("VUS", 0)), int(r.get("PLP", 0)), int(r.get("BLB", 0)), "scouting only" if r["gene"] in ("TTN", "DSP", "FLNC", "BAG3") else "screened"] for _, r in scount.iterrows()]
    add("**Table 1. ClinVar scouting counts by gene and class (search-result counts before parse filtering).**")
    add("")
    add(md_table(["Gene", "VUS", "P/LP", "B/LB", "Role"], srows))
    add("")
    add("Parsed records after the strict non-coding filter: 1,388 records across the 12 scouted genes. The calibration and VUS tables are saved in `results/calibration_variants.csv` and `results/vus_screen_variants.csv`.")
    add("")

    add("## 3. Pathogenic-vs-benign calibration benchmark")
    add("")
    add("**Design.** Strictly non-coding SNVs were required. P/LP positives were selected from ClinVar single-gene non-coding records after removing coding titles; B/LB controls were selected from intronic records and filtered for rarity/absence in gnomAD r4 (global AF < 1e-4) to avoid the common benign-control shortcut. The benchmark contains 14 P/LP (8 canonical splice, 6 near-splice intronic) and 14 B/LB intronic controls across 7 genes; RYR2 had no P/LP non-coding SNV that passed parsing, so RYR2 benign controls were not included.")
    add("")
    add(f"**Table 2. gnomAD rarity of calibration controls.** P/LP: {afs['PLP']['n_absent_or_not_found']}/{afs['PLP']['n']} absent/not found, median AF {fmt(afs['PLP']['median_af'])}, mean AF {fmt(afs['PLP']['mean_af'])}, max AF {fmt(afs['PLP']['max_af'])}, all {afs['PLP']['n_af_lt_1e-4']}/{afs['PLP']['n']} < 1e-4. B/LB: {afs['BLB']['n_absent_or_not_found']}/{afs['BLB']['n']} absent/not found, median AF {fmt(afs['BLB']['median_af'])}, mean AF {fmt(afs['BLB']['mean_af'])}, max AF {fmt(afs['BLB']['max_af'])}, all {afs['BLB']['n_af_lt_1e-4']}/{afs['BLB']['n']} < 1e-4. These controls are rare/absent, so the calibration tests effect prediction rather than frequency alone.")
    add("")
    key_metrics = [
        ("atlas_avi_phred", "Atlas AVI Phred"),
        ("atlas_avi_raw", "Atlas AVI raw logit"),
        ("atlas_splice_junction_gene_abs", "Atlas splice-junction gene max |effect|"),
        ("atlas_composite_cv", "Atlas composite (cross-validated)"),
        ("heart_splice_junction_abs", "AG2 heart splice-junction max |effect|"),
        ("heart_rna_lfc_abs", "AG2 heart RNA-seq |LFC|"),
        ("heart_chromatin_max_abs", "AG2 heart chromatin max |effect|"),
        ("heart_contact_maps_abs", "AG2 heart contact-map max |effect|"),
        ("ag2_heart_composite_apparent", "AG2 heart composite (apparent)"),
        ("ag2_heart_composite_cv", "AG2 heart composite (cross-validated)"),
        ("ag2_liver_composite_cv", "AG2 liver composite (cross-validated)"),
        ("ag2_heart_minus_liver_composite_cv", "AG2 heart-minus-liver composite (cross-validated)"),
        ("delta_heart_minus_liver_splice_junction_abs", "Heart minus liver splice-junction |effect|"),
    ]
    mrows = []
    for key, label in key_metrics:
        d = _metric(metrics, key)
        if d:
            mrows.append([label, fmt(d.get("auroc")), f"{fmt(d.get('auroc_lo'))}–{fmt(d.get('auroc_hi'))}", fmt(d.get("pr_auc")), f"{fmt(d.get('pr_lo'))}–{fmt(d.get('pr_hi'))}"])
    add("**Table 3. Calibration discrimination (bootstrap 95% percentile intervals over 1,000 resamples; PR-AUC baseline = 0.50 for balanced classes).**")
    add("")
    add(md_table(["Score / model", "AUROC", "AUROC 95% CI", "PR-AUC", "PR-AUC 95% CI"], mrows))
    add("")
    add("**Thresholds (apparent, for research ranking only; small n).**")
    add("")
    trows = []
    for key, label in [
        ("ag2_heart_youden", "AG2 heart composite Youden"),
        ("ag2_heart_spec90", "AG2 heart composite >=90% specificity target"),
        ("ag2_liver_youden", "AG2 liver composite Youden"),
        ("atlas_avi_phred_youden", "Atlas AVI Phred Youden"),
        ("atlas_avi_phred_spec90", "Atlas AVI Phred >=90% specificity target"),
    ]:
        t = thr[key]
        trows.append([label, fmt(t["threshold"], 4), fmt(t["sensitivity"]), fmt(t["specificity"]), fmt(t["ppv"]), fmt(t["npv"]), f"{int(t['tp'])}/{int(t['fp'])}/{int(t['tn'])}/{int(t['fn'])}"])
    add(md_table(["Threshold", "Cutoff", "Sensitivity", "Specificity", "PPV", "NPV", "TP/FP/TN/FN"], trows))
    add("")
    add(f"**Interpretation.** Atlas AVI separates this benchmark almost perfectly, which is expected because 8 of 14 positives are canonical splice-site variants that Atlas/AVI scores highly. Live AlphaGenome 2 heart splice-junction and RNA-seq metrics also separate P/LP from rare B/LB controls. However, the liver composite performs at least as well as the heart composite (cross-validated AUROC {fmt(m_lcomp_cv.get('auroc'))} vs {fmt(m_hcomp_cv.get('auroc'))}), and the heart-minus-liver delta composite is weak (cross-validated AUROC {fmt(m_delta_cv.get('auroc'))}; PR-AUC {fmt(m_delta_cv.get('pr_auc'))}). Single heart-minus-liver delta metrics had AUROC below 0.5 (for example splice-junction delta {fmt(_metric(metrics, 'delta_heart_minus_liver_splice_junction_abs').get('auroc'))}), indicating that the signed difference is not a reliable discriminative feature in this small benchmark. This is reported as a negative result, not hidden.")
    add("")
    add("**High-specificity threshold use.** The shortlist was screened with Atlas AVI Phred. In this benchmark, Phred 20.56 (top ~1% tail) was the Youden cutoff, and Phred 10.65 met the >=90% specificity target. All shortlisted VUS had Phred 29.1–37.6, far above both thresholds, but because the calibration positives are enriched for canonical splice variants, high AVI in a VUS should be interpreted as evidence of a strong sequence/splicing effect, not as proof of pathogenicity.")
    add("")
    add("Calibration figures: `results/figures/calibration_roc_pr.png` and `results/figures/calibration_scores.png` (if present).")
    add("")

    add("## 4. Cell-type-specific VUS discovery")
    add("")
    add("**Pipeline.** (1) 199 non-coding ClinVar VUS from the 8 primary genes were selected deterministically (up to 30 per gene by hash). (2) Each was scored with precomputed Atlas AVI plus RNA-seq, splice, chromatin and contact-map scorers. (3) The top 50 by Atlas AVI Phred were annotated against gnomAD r4; variants with AF < 1e-4 or absent were eligible. (4) Twelve variants (max 2 per gene) were shortlisted and scored live with AlphaGenome 2 in `UBERON:0000948_CL:0002098` (heart regular cardiac myocyte) and `CL:0000182` (hepatocyte), using `SPLICE_SITES`, `SPLICE_SITE_USAGE`, `SPLICE_JUNCTIONS`, `RNA_SEQ`, `RNA_SEQ_ACTIVE`, `ATAC`, `CHIP_HISTONE`, `CONTACT_MAPS` on 1 Mb intervals. (5) Calibrated logistic models were applied to the shortlist. (6) Direction was called from signed heart RNA-seq LFC and splice-junction effects.")
    add("")
    short_df = df.sort_values("final_rank")
    t1_rows = []
    for _, r in short_df.iterrows():
        t1_rows.append([
            int(r["final_rank"]),
            r["gene"],
            r["variant_id"],
            _rsid(r.get("rsid")),
            str(r.get("clinvar_vcv", "")),
            str(r.get("title", "")),
            str(r.get("condition", ""))[:80],
            _af_text(r.get("gnomad_found"), r.get("gnomad_af_max")),
            fmt(r.get("avi_raw"), 3),
            fmt(r.get("avi_phred"), 2),
            int(r.get("atlas_rank")),
        ])
    add("**Table 4. Shortlisted VUS: GRCh38 coordinates, rsIDs, ClinVar IDs, phenotype and Atlas AVI.**")
    add("")
    add(md_table(["Rank", "Gene", "Variant (GRCh38)", "rsID", "ClinVar VCV", "ClinVar title / HGVS", "ClinVar condition", "gnomAD AF", "AVI raw", "AVI Phred", "Atlas rank"], t1_rows))
    add("")
    t2_rows = []
    for _, r in short_df.iterrows():
        litrow = lit[lit.variant_id == r["variant_id"]]
        lc = f"PubMed {int(litrow['pubmed_count'].iloc[0])}; EPMC " + (fmt(litrow['europepmc_count'].iloc[0], 0) if pd.notna(litrow['europepmc_count'].iloc[0]) else "unavailable") if not litrow.empty else "NA"
        drug_txt = _drug_text(r.get("direction_matched_drugs"))
        pheno_txt = _drug_text(r.get("phenotype_level_drugs"))
        dh = drug_txt if drug_txt != "none" else (f"phenotype-level only: {pheno_txt}" if pheno_txt != "none" else "none identified")
        t2_rows.append([
            int(r["final_rank"]),
            r["gene"],
            r["variant_id"],
            fmt(r.get("ag2_heart_prob"), 3),
            fmt(r.get("ag2_liver_prob"), 3),
            fmt(r.get("ag2_delta_prob"), 3),
            fmt(r.get("integrated_score"), 3),
            fmt(r.get("heart_splice_junction_raw"), 2),
            fmt(r.get("heart_rna_lfc_raw"), 3),
            str(r.get("mechanism_direction", "")),
            str(r.get("phenotype_match", ""))[:70],
            lc,
            dh[:90],
        ])
    add("**Table 5. Shortlisted VUS: AlphaGenome 2 and triangulation results (heart regular cardiac myocyte vs hepatocyte).**")
    add("")
    add(md_table(["Rank", "Gene", "Variant", "Heart prob", "Liver prob", "Delta prob", "Integrated", "Heart junction", "Heart RNA LFC", "Predicted direction", "Phenotype match", "Novelty", "Drug hypothesis"], t2_rows))
    add("")
    add("### 4.1 Main discovery themes")
    add("")
    add(f"1. **Splice-disrupting VUS dominate the high-AVI tail.** All {n} shortlisted variants are intronic/splice-region VUS and all {n} show strong heart splice-junction effects (raw junction effect range {fmt(short_df['heart_splice_junction_raw'].min(), 2)}–{fmt(short_df['heart_splice_junction_raw'].max(), 2)}). {n_canonical}/{n} are canonical ±1/±2 sites (including MYH7 c.4169+1G>C, MYH7 c.4169+2T>A, RYR2 c.11402+2T>G, RYR2 c.6792+1G>A, PKP2 c.1171-1G>C, LMNA c.1969-1G>A and SCN5A c.2787+2T>C); {n_near}/{n} are near-splice intronic variants (LMNA c.1488+5G>T, MYBPC3 c.2413+5G>C, MYBPC3 c.822-3C>A, KCNQ1 c.604+5G>A, PKP2 c.1840-6G>A). The near-splice group is the more genuinely uncertain set because canonical sites are already widely treated as splice-altering.")
    n_rna_neg = int((short_df['heart_rna_lfc_raw'] < 0).sum())
    n_rna_strong = int((short_df['heart_rna_lfc_raw'].abs() >= 0.05).sum())
    n_not_expressed = int((~short_df['heart_rna_expressed'].astype(bool)).sum())
    add(f"2. **Predicted direction is uniformly loss-of-function.** All {n} variants were classified as splicing disruption (putative loss-of-function). Signed heart RNA-seq LFC was negative for {n_rna_neg}/{n} variants and near-zero positive for {n - n_rna_neg}/{n}; {n_rna_strong} variants exceeded an absolute LFC of 0.05 with reduced RNA: PKP2 c.1171-1G>C (LFC {fmt(df.loc[df.variant_id=='chr12:32850974:C>G','heart_rna_lfc_raw'].iloc[0], 3)}) and SCN5A c.2787+2T>C (LFC {fmt(df.loc[df.variant_id=='chr3:38585689:A>G','heart_rna_lfc_raw'].iloc[0], 3)}). No variant showed increased RNA expression or a gain-of-function pattern. For most variants, RNA-seq LFC was small ({fmt(short_df['heart_rna_lfc_raw'].abs().median(), 3)} median absolute LFC), consistent with incomplete nonsense-mediated decay detection or with the RNA_SEQ track being imputed/lowly expressed in heart myocytes (`heart_rna_expressed` was false for {n_not_expressed}/{n}).")
    add(f"3. **Cell-type specificity is not established.** The shortlist was enriched for splice effects that are also detected in liver: heart composite probability exceeded liver for only {heart_gt_liver}/{n} variants. The model's heart-minus-liver delta probability ranged from {fmt(short_df['ag2_delta_prob'].min(), 3)} to {fmt(short_df['ag2_delta_prob'].max(), 3)}; high delta values for PKP2 c.1171-1G>C (0.919), KCNQ1 c.604+5G>A (0.875), PKP2 c.1840-6G>A (0.832) and MYBPC3 c.2413+5G>C (0.818) reflect a relative heart-vs-liver difference in raw tracks, but the delta model's calibration performance was modest (AUROC 0.755). No claim of heart-specific molecular mechanism is made.")
    add(f"4. **Rarity and phenotype.** {n_absent}/{n} shortlisted variants were absent from gnomAD r4; the {n_present} present variants had AF <= {fmt(short_df['gnomad_af_max'].max())} (one with AC=0/AF=0). Specific ClinVar-to-OMIM phenotype matches were found for LMNA c.1969-1G>A (Charcot-Marie-Tooth type 2), RYR2 c.6792+1G>A (cardiomyopathy; note RYR2 also has an OMIM loss-of-function calcium-release-deficiency phenotype), MYH7 c.4169+1G>C (hypertrophic cardiomyopathy), KCNQ1 c.604+5G>A (long QT syndrome), SCN5A c.2787+2T>C (sick sinus syndrome/sudden infant death) and PKP2 c.1840-6G>A (arrhythmogenic right ventricular dysplasia). Conditions listed as 'not provided' or 'cardiovascular phenotype' are gene-level only.")
    add("")
    add("### 4.2 Variant-level notes")
    add("")
    for _, r in short_df.iterrows():
        add(
            f"- **{r['gene']} {r['variant_id']}** (`{_rsid(r.get('rsid'))}`, ClinVar {r.get('clinvar_vcv','')}, {r.get('title','')}). gnomAD: {_af_text(r.get('gnomad_found'), r.get('gnomad_af_max'))}; Atlas AVI raw {fmt(r.get('avi_raw'),3)} / Phred {fmt(r.get('avi_phred'),2)} (rank {int(r.get('atlas_rank'))}); AG2 heart composite {fmt(r.get('ag2_heart_prob'),3)} vs liver {fmt(r.get('ag2_liver_prob'),3)} (delta {fmt(r.get('ag2_delta_prob'),3)}); heart splice-junction effect {fmt(r.get('heart_splice_junction_raw'),2)} and RNA LFC {fmt(r.get('heart_rna_lfc_raw'),3)}. Direction: {r.get('mechanism_direction','')}. Phenotype: {r.get('phenotype_match','')}."
        )
    add("")

    add("## 5. Genetics and phenotype annotation")
    add("")
    g_rows = []
    for _, r in genes.iterrows():
        g_rows.append([
            r["gene"],
            str(r.get("omim_xrefs", "")),
            fmt(r.get("lof_oe"), 3),
            fmt(r.get("lof_rank"), 0),
            str(r.get("top_diseases", ""))[:95],
            fmt(r.get("hpo_n_phenotypes"), 0),
            ("none" if (pd.isna(r.get("dgidb_approved_drugs")) or str(r.get("dgidb_approved_drugs", "")).strip() in ("", "nan")) else str(r.get("dgidb_approved_drugs", ""))[:95]),
        ])
    add("**Table 6. Gene-level OpenTargets constraint, OMIM/HPO phenotype and DGIdb summary.** OMIM and HPO terms were retrieved from the HPO JAX network annotation endpoint keyed by NCBI Gene ID; LOE/LOEUF and associated diseases are from OpenTargets Platform. `omim_xrefs` lists OMIM IDs returned by HPO JAX.")
    add("")
    add(md_table(["Gene", "OMIM IDs", "LOE (LoF)", "LoF rank", "Top OpenTargets diseases", "HPO terms (n)", "DGIdb approved drugs (top)"], g_rows))
    add("")
    add("Phenotype match at the variant level was assigned as 'specific' when a ClinVar condition keyword (for example hypertrophic cardiomyopathy, long QT, Brugada, arrhythmogenic right ventricular, catecholaminergic polymorphic, sick sinus, sudden infant death, Charcot-Marie-Tooth) also appeared in the gene's OMIM/HPO disease names; otherwise it was labelled gene-level only. ClinVar conditions were retained verbatim in `results/vus_final_ranked.csv`.")
    add("")

    add("## 6. Drug-repurposing triangulation")
    add("")
    add("**Matching rule.** OpenTargets target-associated clinical candidates were enriched with ChEMBL mechanism-of-action rows (via OpenTargets drug query). Action classes were: inhibitor-like (inhibitor/blocker/antagonist) and activator-like (activator/agonist/opener). A predicted loss-of-function direction was matched to activator-like drugs and a predicted gain-of-function direction to inhibitor-like drugs. Phenotype-level agents (for example RYR2 CPVT drugs) were recorded separately and not counted as direction matches. No drug was tested experimentally.")
    add("")
    dsel = drugs.copy()
    keep_mask = (
        dsel["direction_fit"].astype(str).str.startswith("direction-compatible")
        | (dsel["source"].astype(str) != "OpenTargets / ChEMBL")
        | dsel["drug_name"].isin(["MAVACAMTEN", "AMIFAMPRIDINE", "DOFETILIDE", "SOTALOL", "FLECAINIDE"])
    )
    dshow = dsel[keep_mask].drop_duplicates(subset=["gene", "drug_name"])
    d_rows = []
    for _, r in dshow.iterrows():
        d_rows.append([
            r["gene"],
            r["drug_name"],
            r["max_stage"],
            r["action_type"],
            str(r.get("mechanism_of_action", ""))[:80],
            str(r.get("source", "")),
            str(r.get("direction_fit", ""))[:120],
        ])
    add("**Table 7. Selected drug-repurposing leads and direction-fit assessment.** Full table: `results/drug_leads.csv`.")
    add("")
    add(md_table(["Gene", "Drug", "Max stage", "Action", "Mechanism", "Source", "Direction fit / caveat"], d_rows))
    add("")
    add("**Gene-level interpretation.**")
    add("")
    add("- **MYH7 (predicted loss-of-function splicing VUS):** OpenTargets/ChEMBL lists `OMECAMTIV MECARBIL` (maximumClinicalStage APPROVAL in OpenTargets; verify regulatory status in the user's jurisdiction) and `DANICAMTIV` (PHASE_2_3) as cardiac myosin activators, which are direction-compatible with reduced MYH7 function. However, MYH7 hypertrophic cardiomyopathy is usually associated with gain-of-function/poison-peptide missense alleles, and `MAVACAMTEN` (cardiac myosin inhibitor, APPROVAL) is the approved HCM drug; mavacamten is therefore opposite to the model-predicted loss-of-function. This direction paradox means the activator hypothesis is exploratory only and could be harmful if the true mechanism is gain-of-function. The two MYH7 variants here are canonical splice VUS with HCM or unspecified phenotype; experimental splicing assays are needed before any drug hypothesis is considered.")
    add("- **KCNQ1 (predicted loss-of-function):** `EZOGABINE` (ezogabine/retigabine, KCNQ opener, APPROVAL for epilepsy) is nominally direction-compatible with reduced KCNQ1 function, but it is primarily a KCNQ2–KCNQ5 opener and is not an established selective KCNQ1 activator; other OpenTargets KCNQ1 candidates (amifampridine, dalfampridine, guanidine, tedisamil) are blockers and opposite to the predicted loss-of-function. No confident KCNQ1 repurposing hypothesis is claimed.")
    add("- **RYR2 (predicted loss-of-function):** OpenTargets returned 0 target-associated drug candidates. `FLECAINIDE` and beta-blockers (`NADOLOL / PROPRANOLOL`) are phenotype-level standard-of-care agents for CPVT, which is typically caused by RYR2 gain-of-function calcium leak; they are not direction-matched to a loss-of-function splice effect and could be counterproductive under a loss-of-function mechanism. RYR2 OMIM/HPO includes 'ventricular arrhythmias due to cardiac ryanodine receptor calcium release deficiency syndrome' (a loss-of-function disorder); no approved RYR2 activator was identified.")
    add("- **SCN5A (predicted loss-of-function):** OpenTargets returned 81 candidates, mostly sodium-channel blockers (e.g., moricizine, lidocaine, procaine, tocainide, vernakalant), which are opposite to the predicted loss-of-function. No approved SCN5A activator was found; no direction-matched repurposing hypothesis is generated.")
    add("- **MYBPC3, LMNA and PKP2:** OpenTargets returned 0 target-associated drug candidates and no approved direct activator/repurposer was found in the queried sources. DGIdb lists `LONAFARNIB` among approved LMNA-associated drugs (Hutchinson-Gilford progeria phenotype), but it is not a direct LMNA splicing/expression modulator and is not direction-matched to the cardiomyopathy/Charcot-Marie-Tooth VUS here. No direction-matched drug hypotheses are generated rather than forcing weak associations.")
    add("")

    add("## 7. Literature and ClinVar novelty check")
    add("")
    l_rows = []
    for _, r in lit.iterrows():
        l_rows.append([
            r["gene"],
            r["variant_id"],
            _rsid(r.get("rsid")),
            str(r.get("clinvar_vcv", "")),
            str(r.get("query_type", "")),
            str(r.get("pubmed_query", "")),
            fmt(r.get("pubmed_count"), 0),
            fmt(r.get("europepmc_count"), 0) if pd.notna(r.get("europepmc_count")) else "unavailable",
            str(r.get("europepmc_note", "")) if pd.notna(r.get("europepmc_note")) else "",
            str(r.get("novelty_note", ""))[:95],
        ])
    add("**Table 8. Variant-level novelty queries.** Exact queries used rsID where available, otherwise literal HGVS c. notation. ClinVar status is shown by VCV ID; all are 'Uncertain significance' with 1–2 star review status in the downloaded ClinVar summaries.")
    add("")
    add(md_table(["Gene", "Variant", "rsID", "ClinVar VCV", "Query type", "PubMed query", "PubMed exact hits", "EuropePMC hits", "EPMC note", "Novelty note"], l_rows))
    add("")
    add("PubMed exact-match queries returned 0 hits for all 12 variants. EuropePMC exact queries returned 0 hits for several variants, 2 for LMNA rs267607543, and timed out/unavailable for others. The two EuropePMC hits for rs267607543 were not manually verified as variant-specific evidence in this run; this is an honest limitation. ClinVar records remain VUS, so these variants are not presented as solved diagnoses. Gene-level literature counts are in `results/gene_annotations.csv`; a zero exact variant hit does not exclude discussion of the same variant in full text, supplements, or non-indexed databases.")
    add("")

    add("## 8. Figures")
    add("")
    if fig_files:
        for name, cap in fig_files:
            add(f"- `results/figures/{name}` — {cap}")
    else:
        add("- No figure files were found at report build time.")
    add("")
    add("Figures were generated programmatically from cached scores and tracks. **The figures were not manually viewed or visually inspected in this run**; visual quality, label overlap and track appearance should be checked before any presentation.")
    add("")

    add("## 9. Limitations and honest caveats")
    add("")
    add("1. **Small calibration set (n=28, 7 genes).** AUROC and PR-AUC confidence intervals are wide or degenerate when separation is perfect (for example Atlas AVI CI 1.00–1.00). Apparent composite performance is optimistic; cross-validated performance is reported for composites. The calibration set is dominated by canonical splice positives, so high splice/AVI performance does not establish generalization to deep intronic, UTR or regulatory VUS.")
    add("2. **No RYR2 P/LP non-coding SNV calibration controls.** Only 79 raw RYR2 P/LP search records were retrieved, and none passed the strict non-coding SNV filter (most were uncertain, indels or non-coding records without qualifying classification). RYR2 was scouted separately but is absent from calibration.")
    add("3. **Cell-type specificity is not demonstrated.** The hepatocyte control composite achieved cross-validated AUROC comparable to or better than heart, and heart-minus-liver delta models were weak. The heart-vs-liver delta probability on shortlisted variants should be treated as an exploratory track-contrast feature, not a cell-type-specific mechanism score.")
    add("4. **Model predictions are not experimental measurements.** AlphaGenome 2 scores are computational predictions from sequence; RNA-seq LFC and splice-junction effects are not minigene or patient RNA evidence. Direction calls use arbitrary research thresholds (splice-junction absolute effect >= 0.5; RNA |LFC| >= 0.05–0.10) and have not been prospectively validated.")
    add("5. **ClinVar classification and coordinate caveats.** ClinVar VUS classifications can change and may reflect submitter disagreements; GRCh38 coordinates and alleles are from ClinVar/gnomAD mappings. gnomAD absence is not proof that a variant is absent from all populations or unaffected by callable-region coverage; AF values are global summaries. Some control or VUS gnomAD records had AF 0 or were absent, not necessarily 'ultra-rare' in a clinical sense.")
    add("6. **Drug mapping is mechanism-level only.** OpenTargets/DGIdb/ChEMBL associations include off-target and non-selective compounds (for example ezogabine is not a selective KCNQ1 opener; many SCN5A blockers are local anesthetics or antiarrhythmics that would be dangerous in loss-of-function conduction disease). Direction matching depends on the model's predicted direction; if the true direction is opposite, the proposed drug class flips. No pharmacokinetic, safety, dosing or clinical benefit assessment was performed.")
    add("7. **Novelty search limitations.** PubMed exact-term queries returned 0, but EuropePMC timed out for part of the shortlist and the two EuropePMC hits for LMNA rs267607543 were not manually verified. PubMed indexing does not capture every full-text or supplement mention. These variants are known ClinVar VUS, not novel discoveries.")
    add("8. **No functional validation.** No minigene splicing assay, patient RNA, reporter assay, iPSC-cardiomyocyte experiment or animal model was performed. All mechanistic claims are hypotheses.")
    add("9. **Regulatory/compliance.** AlphaGenome outputs are for non-commercial research use only and are not for clinical decision-making. No model was trained on AlphaGenome outputs. This report is not clinical advice.")
    add("")

    add("## 10. Reproducibility and compliance")
    add("")
    add("- **Entry point:** `python run_all.py` from the repository root.")
    add("- **Environment:** Python 3.14; pinned packages in `requirements.txt` (`alphagenome==2.1.0`, `requests==2.34.2`, `scipy==1.18.0`, `matplotlib==3.11.1`, `pandas==3.0.3`, `numpy==2.5.1`, `scikit-learn==1.9.0`, `anndata==0.14.0`).")
    add("- **API key:** set `ALPHA_GENOME_API_KEY` in the environment for live Atlas/AlphaGenome calls. The key is not stored in this repository. Cached responses allow recomputation of downstream outputs without re-querying every API.")
    add("- **Caches:** `cache/clinvar/`, `cache/gnomad/`, `cache/ensembl/`, `cache/atlas/`, `cache/ag2/`, `cache/opentargets/`, `cache/dgidb/`, `cache/chembl/`, `cache/hpo/`, `cache/literature/`; all raw responses are JSON/CSV/CSV.GZ. The project remains lightweight and stores only targeted per-gene/per-variant slices, not whole-genome data.")
    add("- **Key result files:**")
    add("  - `results/scout_gene_counts.csv`, `results/selection_design.json`")
    add("  - `results/calibration_variants.csv`, `results/calibration_atlas_scores.csv`, `results/calibration_ag2_summary.csv`, `results/calibration_scored.csv`, `results/calibration_metrics.csv`, `results/calibration_summary.json`")
    add("  - `results/vus_screen_variants.csv`, `results/vus_atlas_scores.csv`, `results/vus_atlas_ranked_annotated.csv`, `results/vus_shortlist.csv`, `results/vus_ag2_summary.csv`, `results/vus_final_ranked.csv`")
    add("  - `results/gene_annotations.csv`, `results/drug_leads.csv`, `results/variant_literature_checks.csv`, `results/top_variants_triangulation.csv`")
    add("  - `results/track_cache/*.json`, `results/figures/*.png`")
    add("- **Compliance:** all searches were targeted; no whole-genome VCFs were downloaded; no ML model was trained on AlphaGenome outputs; findings are theoretical research hypotheses only.")
    add("")
    add("## 11. Bottom line")
    add("")
    add(f"The calibrated screen prioritizes {n} rare/absent splice-region VUS in cardiomyopathy/arrhythmia genes, all with computationally predicted splicing disruption and loss-of-function direction. The strongest and most interpretable signals are canonical or near-splice variants in MYH7, RYR2, PKP2, LMNA, MYBPC3, KCNQ1 and SCN5A; the VUS in near-splice positions (for example LMNA c.1488+5G>T, MYBPC3 c.2413+5G>C, KCNQ1 c.604+5G>A, PKP2 c.1840-6G>A) are the most useful candidates for experimental splicing assays. The repurposing analysis yields only weak, caveated hypotheses (MYH7 activators under a loss-of-function assumption; ezogabine as a non-selective KCNQ opener) and no high-confidence approved drug match. The calibration benchmark honestly shows that Atlas/AVI and AlphaGenome detect these mostly splice effects well, but that heart-vs-liver specificity is not demonstrated in this small benchmark. All findings require orthogonal clinical-genetic and experimental validation and are not clinical advice.")
    add("")

    out = ROOT / "DISCOVERY_REPORT.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {out} ({len(lines)} lines)", flush=True)
    return out


if __name__ == "__main__":
    build_report()
