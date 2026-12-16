"""Regenerate publication-clean figures_v2/fig1..fig8 from results/v2 outputs.

Each panel uses a consistent palette, readable fonts, shared/compact legends,
unique variant labels, and a programmatic layout check before saving.
"""
from __future__ import annotations

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .common_v2 import ROOT, V2_FIGURES, V2_RESULTS

# Shared palette
C_PLP = "#C44E52"
C_RARE = "#4C78A8"
C_TEAL = "#72B7B2"
C_ORANGE = "#F58518"
C_GREEN = "#1B9E77"
C_PURPLE = "#7570B3"
C_GREY = "#9D9D9D"
C_HEART = "#D95F02"
C_RETINA = "#7570B3"
MODEL_COLORS = {
    "Atlas AVI Phred (live)": "#1F4E79",
    "SpliceAI max delta": "#D55E00",
    "Pangolin max": "#009E73",
    "CADD v1.7 PHRED": "#CC79A7",
    "PhyloP 100-way": "#7F7F7F",
    "AG2 disease composite (CV)": "#6A3D9A",
}
MODEL_ABBR = {
    "Atlas AVI Phred (live)": "AVI",
    "SpliceAI max delta": "SpliceAI",
    "Pangolin max": "Pangolin",
    "CADD v1.7 PHRED": "CADD",
    "PhyloP 100-way": "PhyloP",
    "AG2 disease composite (CV)": "AG2",
}
COMPOSITE_COLORS = {
    "Atlas composite (AVI+features)": "#1F4E79",
    "External splicing/deleteriousness": "#D55E00",
    "External+Atlas (no AG2)": "#009E73",
    "AG2 disease composite (nested CV)": "#6A3D9A",
    "AG2 liver composite (nested CV)": "#E69F00",
    "AG2 disease-minus-liver delta (nested CV)": "#7F7F7F",
    "Combined external+Atlas+AG2": "#CC79A7",
    "AG2 disease composite (full209)": "#6A3D9A",
    "AG2 hepatocyte composite (full209)": "#E69F00",
    "AG2 disease-minus-hepatocyte delta (full209)": "#7F7F7F",
    "Combined external+Atlas+AG2 (full209)": "#CC79A7",
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
        "savefig.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.6,
    })


def _check_layout(fig: "plt.Figure") -> None:
    """Assert that every visible text/legend artist lies inside the canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox
    for ax in fig.axes:
        for txt in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if txt is None or not txt.get_visible() or not txt.get_text().strip():
                continue
            bb = txt.get_window_extent(renderer=renderer)
            if (bb.x0 < fig_bbox.x0 - 2 or bb.y0 < fig_bbox.y0 - 2
                    or bb.x1 > fig_bbox.x1 + 2 or bb.y1 > fig_bbox.y1 + 2):
                raise RuntimeError(f"Text outside figure canvas: {txt.get_text()!r}")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            if not lbl.get_visible() or not lbl.get_text().strip():
                continue
            fs = lbl.get_fontsize()
            if fs < 7.0:
                raise RuntimeError(f"Tick label too small ({fs} pt): {lbl.get_text()!r}")
    for lg in list(fig.legends) + [ax.get_legend() for ax in fig.axes]:
        if lg is None:
            continue
        for txt in lg.get_texts():
            if txt.get_fontsize() < 7.5:
                raise RuntimeError(f"Legend label too small ({txt.get_fontsize()} pt): {txt.get_text()!r}")


def _save(fig: "plt.Figure", name: str, rect: tuple[float, float, float, float] | None = None) -> None:
    if rect is not None:
        fig.tight_layout(rect=rect)
    _check_layout(fig)
    out = V2_FIGURES / name
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[figures] wrote {out}", flush=True)


def ece_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 8) -> tuple[float, list[tuple[float, float]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    curve = []
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            m = (p >= bins[i]) & (p < bins[i + 1])
        if not m.any():
            continue
        mp = float(p[m].mean())
        obs = float(y[m].mean())
        curve.append((mp, obs))
        ece += (m.sum() / len(y)) * abs(obs - mp)
    return ece, curve


def fig1() -> None:
    d = pd.read_csv(V2_RESULTS / "calibration_v2_analysis_table.csv", low_memory=False)
    score_plot = [
        ("Atlas AVI Phred (live)", "avi_phred"),
        ("SpliceAI max delta", "spliceai_max"),
        ("Pangolin max", "pangolin_max"),
        ("CADD v1.7 PHRED", "cadd_phred"),
        ("PhyloP 100-way", "phylop100way"),
        ("AG2 disease composite (CV)", "ag2_disease_composite_prob"),
    ]
    groups = [
        ("All rare variants", d, "all"),
        ("Near-splice", d[d["class_group"] == "near_splice"], "near"),
        ("Deep-intronic", d[d["class_group"] == "deep_intronic"], "deep"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.0))
    for j, (gname, sub, _key) in enumerate(groups):
        ax_roc, ax_pr = axes[0, j], axes[1, j]
        y = sub["y"].to_numpy(dtype=int)
        roc_lines, pr_lines = [], []
        for label, col in score_plot:
            if col not in sub.columns:
                continue
            s = pd.to_numeric(sub[col], errors="coerce")
            mask = np.isfinite(s)
            if mask.sum() < 4 or len(np.unique(y[mask])) < 2:
                continue
            color = MODEL_COLORS[label]
            fpr, tpr, _ = roc_curve(y[mask], s[mask])
            auroc = roc_auc_score(y[mask], s[mask])
            ax_roc.plot(fpr, tpr, lw=1.8, color=color)
            prec, rec, _ = precision_recall_curve(y[mask], s[mask])
            ap = average_precision_score(y[mask], s[mask])
            ax_pr.plot(rec, prec, lw=1.8, color=color)
            roc_lines.append((MODEL_ABBR[label], auroc))
            pr_lines.append((MODEL_ABBR[label], ap))
        ax_roc.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.02)
        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.set_title(f"{gname} (n={len(sub)}, PLP={int(y.sum())}, B/LB={int((1 - y).sum())})")
        txt = "\n".join(f"{a}: {v:.3f}" for a, v in roc_lines)
        ax_roc.text(0.97, 0.03, "AUROC\n" + txt, transform=ax_roc.transAxes, ha="right", va="bottom",
                    fontsize=7.8, linespacing=1.25,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d0d0d0", alpha=0.92))
        ax_pr.axhline(y.mean(), ls="--", color="grey", lw=0.8)
        ax_pr.set_xlim(0, 1)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"Precision–recall: {gname}")
        txt = "\n".join(f"{a}: {v:.3f}" for a, v in pr_lines)
        ax_pr.text(0.03, 0.03, "AP\n" + txt, transform=ax_pr.transAxes, ha="left", va="bottom",
                   fontsize=7.8, linespacing=1.25,
                   bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d0d0d0", alpha=0.92))
    handles = [Line2D([0], [0], color=MODEL_COLORS[l], lw=2.4, label=l) for l, _ in score_plot]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.008))
    fig.suptitle("v2 stratified calibration: PLP vs rare B/LB SNVs", fontsize=14, fontweight="bold")
    _save(fig, "fig1_stratified_roc_pr.png", rect=(0, 0.085, 1, 0.955))


def fig2() -> None:
    pred = pd.read_csv(V2_RESULTS / "calibration_v2_nested_cv_predictions.csv")
    meta = pd.read_csv(V2_RESULTS / "calibration_v2_nested_cv.csv")
    meta = meta.set_index("model")
    meta7 = pd.read_csv(V2_RESULTS / "calibration_v2_nested_cv.csv")
    meta_full = pd.read_csv(V2_RESULTS / "calibration_v2_ag2_full209_nested_cv.csv")
    fig = plt.figure(figsize=(16.8, 6.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.45], wspace=0.32)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    short = {
        "Atlas composite (AVI+features)": "Atlas composite",
        "External splicing/deleteriousness": "External splicing",
        "External+Atlas (no AG2)": "External+Atlas",
        "AG2 disease composite (nested CV)": "AG2 disease",
        "AG2 liver composite (nested CV)": "AG2 liver",
        "AG2 disease-minus-liver delta (nested CV)": "AG2 delta",
        "Combined external+Atlas+AG2": "Combined+AG2",
    }
    panels = [
        (ax_a, [m for m in meta7["model"] if m in short and not m.startswith("AG2") and m != "Combined external+Atlas+AG2"]),
        (ax_b, ["AG2 disease composite (nested CV)", "AG2 liver composite (nested CV)",
                "AG2 disease-minus-liver delta (nested CV)", "Combined external+Atlas+AG2"]),
    ]
    for ax, models in panels:
        for m in models:
            sub = pred[pred["model"] == m].dropna(subset=["prob"])
            y = sub["y"].to_numpy(dtype=int)
            p = sub["prob"].to_numpy(dtype=float)
            ece, curve = ece_curve(y, p, n_bins=min(8, max(3, len(sub) // 8)))
            row = meta.loc[m]
            ax.plot([c[0] for c in curve], [c[1] for c in curve], marker="o", ms=4, lw=1.8,
                    color=COMPOSITE_COLORS[m],
                    label=f"{short[m]} (n={len(sub)}; ECE {row['ece']:.2f}, Brier {row['brier']:.2f})")
        ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive fraction")
        scope = "n=209" if models is panels[0][1] else "n=119"
        ax.set_title(f"Nested-CV calibration ({scope})")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8.0,
                  frameon=False, handlelength=1.8, labelspacing=0.45)

    # Panel C: AUROC bars for all seven nested-CV composite models.
    bars = meta7.sort_values("auroc").reset_index(drop=True)
    ypos = np.arange(len(bars))
    colors = [COMPOSITE_COLORS.get(m, C_GREY) for m in bars["model"]]
    ax_c.barh(ypos, bars["auroc"], color=colors, height=0.68)
    for i, row in bars.iterrows():
        ax_c.text(row["auroc"] + 0.008, i, f"{row['auroc']:.3f}", va="center", fontsize=8.2)
    ax_c.set_yticks(ypos)
    ax_c.set_yticklabels([short.get(m, m) for m in bars["model"]], fontsize=8.6)
    ax_c.set_xlim(0.5, 1.05)
    ax_c.axvline(0.5, ls="--", c="grey", lw=0.8)
    ax_c.set_xlabel("AUROC (nested CV)")
    ax_c.set_title("Composite model discrimination")
    ax_c.grid(axis="x", alpha=0.22)
    ax_c.grid(axis="y", visible=False)
    fig.suptitle("Nested-CV calibration and discrimination (PLP vs rare B/LB SNVs)", fontsize=13.5, fontweight="bold")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.37, wspace=0.28)
    _save(fig, "fig2_calibration_curves.png", rect=None)


def fig3() -> None:
    psi = pd.read_csv(V2_RESULTS / "mechanistic_shortlist_best_exon_psi.csv")
    psi = psi.sort_values("delta_psi", ascending=True).reset_index(drop=True)
    cmap = {
        "in_frame_skip": "#4C78A8",
        "frameshift_skip_putative_NMD": "#C44E52",
        "frameshift_skip_last_exon_possible_escape": "#F58518",
        "noncoding_exon": "#72B7B2",
    }
    colors = [cmap.get(str(x), C_GREY) for x in psi["frame_consequence_if_skipped"]]
    labels = [f"{g} {str(v).replace(':', ' ')}" for g, v in zip(psi["gene"], psi["variant_id"])]
    fig, ax = plt.subplots(figsize=(10.6, 8.0))
    ypos = np.arange(len(psi))
    ax.barh(ypos, psi["delta_psi"].fillna(0).to_numpy(), color=colors, height=0.72)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.axvline(0, c="black", lw=0.8)
    ax.set_xlabel("AG2 predicted exon ΔPSI (alternate − reference)")
    ax.set_title(f"AG2 in silico exon ΔPSI for {len(psi)} shortlisted VUS")
    ax.grid(axis="x", alpha=0.22)
    ax.grid(axis="y", visible=False)
    handles = [
        Patch(color="#4C78A8", label="in-frame skip"),
        Patch(color="#C44E52", label="frameshift / putative NMD"),
        Patch(color="#F58518", label="terminal-exon frameshift"),
        Patch(color="#72B7B2", label="noncoding exon"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8.2, framealpha=0.95)
    _save(fig, "fig3_mechanistic_psi.png", rect=(0, 0, 1, 1))


def fig4() -> None:
    ext = pd.read_csv(V2_RESULTS / "calibration_v2_external_scores.csv", low_memory=False)
    d = ext[ext["cohort_role"].isin(["PLP", "BLB_rare"])].copy()
    d["_avi"] = pd.to_numeric(d["avi_phred"], errors="coerce")
    d["_splice"] = pd.to_numeric(d["mf_MERGED_SPLICING"], errors="coerce").abs()
    ficols = [c for c in ext.columns if c.startswith("fi_")]
    means = pd.DataFrame({
        "feature": ficols,
        "PLP": [pd.to_numeric(d[d["cohort_role"] == "PLP"][c], errors="coerce").abs().mean() for c in ficols],
        "rare": [pd.to_numeric(d[d["cohort_role"] == "BLB_rare"][c], errors="coerce").abs().mean() for c in ficols],
    })
    means["diff"] = (means["PLP"] - means["rare"]).abs()
    top = means.sort_values("diff", ascending=False).head(8).sort_values("PLP")
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})
    for role, color, marker in [("PLP", C_PLP, "o"), ("BLB_rare", C_RARE, "s")]:
        sub = d[d["cohort_role"] == role]
        axes[0].scatter(sub["_avi"], sub["_splice"], s=30, alpha=0.72, c=color, label=role,
                        edgecolors="none", marker=marker)
    axes[0].set_xlabel("Atlas AVI Phred (live)")
    axes[0].set_ylabel("|Atlas MERGED_SPLICING raw feature|")
    axes[0].set_title("AVI vs raw splicing-model feature")
    axes[0].legend(loc="upper left", framealpha=0.94)

    y = np.arange(len(top))
    h = 0.36
    axes[1].barh(y + h / 2, top["PLP"], height=h, color=C_PLP, label="PLP")
    axes[1].barh(y - h / 2, top["rare"], height=h, color=C_RARE, label="rare B/LB")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f.replace("fi_", "").replace("_", " ").title() for f in top["feature"]], fontsize=8.4)
    axes[1].set_xlabel("Mean |Atlas feature value|")
    axes[1].set_title("Top Atlas features by cohort difference")
    axes[1].legend(loc="lower right", framealpha=0.94)
    axes[1].grid(axis="x", alpha=0.22)
    axes[1].grid(axis="y", visible=False)
    fig.suptitle("Atlas raw features by cohort (n=209 rare SNVs)", fontsize=13.5, fontweight="bold")
    _save(fig, "fig4_atlas_feature_importance.png", rect=(0, 0, 1, 0.93))


def fig5() -> None:
    cls = pd.read_csv(V2_RESULTS / "clinvar_v2_reclassified.csv")
    mech = pd.crosstab(cls["mechanistic_class"], cls["variant_type"])
    mech = mech.drop(index=[i for i in mech.index if i == "coding_exonic"], errors="ignore")
    order_mech = ["near_splice", "deep_intronic", "canonical_splice", "utr_3", "utr_5", "promoter_upstream_regulatory"]
    mech = mech.reindex([m for m in order_mech if m in mech.index]).iloc[::-1]
    pretty = {
        "near_splice": "Near-splice",
        "deep_intronic": "Deep-intronic",
        "canonical_splice": "Canonical splice",
        "utr_3": "3′ UTR",
        "utr_5": "5′ UTR",
        "promoter_upstream_regulatory": "Promoter / upstream",
    }
    clin = pd.crosstab(cls["clinvar_class"], cls["variant_type"]).reindex(["PLP", "VUS", "BLB"])
    colors = {"SNV": C_RARE, "indel": C_ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    left = np.zeros(len(mech))
    for vt in ["SNV", "indel"]:
        if vt not in mech.columns:
            continue
        axes[0].barh(mech.index, mech[vt], left=left, color=colors[vt], label=vt, height=0.7)
        left = left + mech[vt].to_numpy()
    for i, total in enumerate(mech.sum(axis=1)):
        axes[0].text(total + max(mech.sum(axis=1)) * 0.012, i, f"{int(total):,}", va="center", fontsize=8.2)
    axes[0].set_yticks(np.arange(len(mech)))
    axes[0].set_yticklabels([pretty.get(m, m) for m in mech.index], fontsize=9)
    axes[0].set_xlabel("ClinVar v2 non-coding variants")
    axes[0].set_title("Non-coding pull by geometry and variant type")
    axes[0].set_xlim(0, max(mech.sum(axis=1)) * 1.16)
    axes[0].legend(title="Variant type", loc="lower right", framealpha=0.94, fontsize=8.4)
    axes[0].grid(axis="x", alpha=0.22)
    axes[0].grid(axis="y", visible=False)

    xpos = np.arange(len(clin))
    bottom = np.zeros(len(clin))
    for vt in ["SNV", "indel"]:
        if vt not in clin.columns:
            continue
        axes[1].bar(xpos, clin[vt], bottom=bottom, color=colors[vt], label=vt, width=0.62)
        bottom = bottom + clin[vt].to_numpy()
    for i, total in enumerate(clin.sum(axis=1)):
        axes[1].text(i, total + max(clin.sum(axis=1)) * 0.012, f"{int(total):,}", ha="center", va="bottom", fontsize=8.2)
    axes[1].set_xticks(xpos)
    axes[1].set_xticklabels(clin.index, fontsize=9.5)
    axes[1].set_ylabel("Variants")
    axes[1].set_title("Records by clinical class")
    axes[1].set_ylim(0, max(clin.sum(axis=1)) * 1.14)
    axes[1].legend(title="Variant type", loc="upper left", framealpha=0.94, fontsize=8.4)
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("ClinVar v2 non-coding reclassification (n=10,032 records)", fontsize=13.5, fontweight="bold")
    _save(fig, "fig5_variant_classes.png", rect=(0, 0, 1, 0.93))


def fig6() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.3, 0.9]})
    # Panel A: GTEx target-gene hits.
    cov_path = V2_RESULTS / "gtex_v2_variant_coverage.csv"
    if cov_path.exists():
        cov = pd.read_csv(cov_path)
        e = pd.to_numeric(cov.get("eqtl_target_hits"), errors="coerce").fillna(0)
        s = pd.to_numeric(cov.get("sqtl_target_hits"), errors="coerce").fillna(0)
        t = cov[(e > 0) | (s > 0)].copy()
        if len(t):
            t["eqtl_target_hits"] = e.loc[t.index]
            t["sqtl_target_hits"] = s.loc[t.index]
            g = t.groupby("gene")[["eqtl_target_hits", "sqtl_target_hits"]].sum().sort_values(
                ["eqtl_target_hits", "sqtl_target_hits"], ascending=True)
            y = np.arange(len(g))
            axes[0].barh(y, g["eqtl_target_hits"], color=C_RARE, label="target eQTL", height=0.62)
            axes[0].barh(y, g["sqtl_target_hits"], left=g["eqtl_target_hits"], color=C_ORANGE,
                         label="target sQTL", height=0.62)
            for i, (ev, sv) in enumerate(zip(g["eqtl_target_hits"], g["sqtl_target_hits"])):
                axes[0].text(ev + sv + 0.03, i, f"{int(ev)}+{int(sv)}", va="center", fontsize=8.2)
            axes[0].set_yticks(y)
            axes[0].set_yticklabels(g.index, fontsize=9)
            axes[0].set_xlim(0, max(g.sum(axis=1)) * 1.38)
            axes[0].set_xlabel("Variants with target-gene association")
            axes[0].set_title("GTEx v10 target-gene QTL hits")
            axes[0].legend(fontsize=8.2, loc="lower right", framealpha=0.94)
            axes[0].grid(axis="x", alpha=0.22)
            axes[0].grid(axis="y", visible=False)
        else:
            axes[0].text(0.5, 0.5, "No target-gene GTEx hits", ha="center", va="center", transform=axes[0].transAxes)
            axes[0].set_axis_off()
    else:
        axes[0].text(0.5, 0.5, "GTEx results missing", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_axis_off()

    # Panel B: top motif per variant in JASPAR PWM ISM.
    ism_path = V2_RESULTS / "ism_motif_summary.csv"
    if ism_path.exists():
        ism = pd.read_csv(ism_path)
        counts = ism["top_motif_name"].astype(str).value_counts().head(10).sort_values()
        y = np.arange(len(counts))
        axes[1].barh(y, counts.values, color=C_TEAL, height=0.64)
        for i, v in enumerate(counts.values):
            axes[1].text(v + max(counts.values) * 0.015, i, f"{int(v)}", va="center", fontsize=8.2)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels([textwrap.shorten(s, width=30, placeholder="…") for s in counts.index], fontsize=8.2)
        axes[1].set_xlim(0, max(counts.values) * 1.18)
        axes[1].set_xlabel("Variants where motif is top |Δ|")
        axes[1].set_title(f"JASPAR PWM motif ISM (n={len(ism)} SNVs)")
        axes[1].grid(axis="x", alpha=0.22)
        axes[1].grid(axis="y", visible=False)
    else:
        axes[1].text(0.5, 0.5, "Motif ISM results missing", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_axis_off()

    # Panel C: cis/trans phase patterns; omit the non-evaluable bar.
    pairs_path = V2_RESULTS / "cis_haplotype_pairs.csv"
    if pairs_path.exists():
        pairs = pd.read_csv(pairs_path)
        if len(pairs):
            order = ["cis_only", "trans_only", "both_cis_and_trans"]
            vc = pairs["phase_pattern"].astype(str).value_counts()
            vals = [int(vc.get(k, 0)) for k in order]
            labels = ["cis only", "trans only", "both"]
            colors = [C_RARE, C_PLP, C_PURPLE]
            x = np.arange(len(vals))
            axes[2].bar(x, vals, color=colors, width=0.62)
            for i, v in enumerate(vals):
                axes[2].text(i, v + max(vals + [1]) * 0.03, f"{int(v)}", ha="center", va="bottom", fontsize=9)
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(labels, fontsize=9)
            axes[2].set_ylabel("Same-gene pairs (≤10 kb)")
            axes[2].set_ylim(0, max(vals + [1]) * 1.28)
            ne = int(vc.get("not_evaluable_no_double_het", 0))
            axes[2].text(0.98, 0.94, f"Not evaluable\n(no double het): {ne:,}",
                         transform=axes[2].transAxes, ha="right", va="top", fontsize=8.4,
                         bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d0d0d0", alpha=0.94))
            axes[2].set_title(f"1000G phased cis/trans pairs (n={len(pairs):,})")
            axes[2].grid(axis="y", alpha=0.22)
            axes[2].grid(axis="x", visible=False)
        else:
            axes[2].text(0.5, 0.5, "No same-gene pairs", ha="center", va="center", transform=axes[2].transAxes)
            axes[2].set_axis_off()
    else:
        axes[2].text(0.5, 0.5, "Cis-haplotype results missing", ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set_axis_off()
    fig.suptitle("Variant-level functional evidence: GTEx, motif ISM, and cis/trans phasing", fontsize=13.5, fontweight="bold")
    _save(fig, "fig6_gtex_motif_cis.png", rect=(0, 0, 1, 0.93))


def fig7() -> None:
    cc = pd.read_csv(V2_RESULTS / "cell_conditioning_v2_summary.csv")
    ism = pd.read_csv(V2_RESULTS / "ag2_ism_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.8), gridspec_kw={"width_ratios": [0.95, 1.1, 1.25]})

    # Panel A: cell-conditioned target-gene LFC, heart vs retina.
    if len(cc):
        p = cc.pivot_table(index=["variant_id", "gene"], columns="condition",
                           values="target_signed_lfc", aggfunc="first").reset_index()
        x = p["heart_cardiomyocyte"].astype(float)
        y = p["retina_photoreceptor"].astype(float)
        axes[0].axhline(0, c="grey", lw=0.7)
        axes[0].axvline(0, c="grey", lw=0.7)
        axes[0].scatter(x, y, s=58, color=C_RARE, zorder=3, edgecolors="white", linewidths=0.8)
        lim = max(abs(x).max(), abs(y).max(), 0.01) * 1.45
        axes[0].plot([-lim, lim], [-lim, lim], ls="--", c="grey", lw=0.8)
        axes[0].set_xlim(-lim, lim)
        axes[0].set_ylim(-lim, lim)
        offsets = [(8, 6), (-8, -12), (8, -10), (-8, 8), (10, 4), (-10, 2), (8, 10)]
        for i, (_, r) in enumerate(p.iterrows()):
            vid = str(r["variant_id"])
            parts = vid.split(":")
            lab = f"{r['gene']} {parts[1] if len(parts) > 1 else vid}"
            dx, dy = offsets[i % len(offsets)]
            axes[0].annotate(lab, (r["heart_cardiomyocyte"], r["retina_photoreceptor"]),
                             fontsize=7.8, xytext=(dx, dy), textcoords="offset points",
                             ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top")
        axes[0].set_xlabel("Heart cardiomyocyte target-gene LFC")
        axes[0].set_ylabel("Retina photoreceptor target-gene LFC")
        axes[0].set_title(f"Live cell-conditioned expression\n({p['variant_id'].nunique()} VUS)")

    # Panel B: AG2 ISM candidate effect, disease vs hepatocyte.
    disease = ism[ism["condition_label"] != "hepatocyte"].copy()
    hep = ism[ism["condition_label"] == "hepatocyte"].copy()
    disease["_cond"] = np.where(disease["condition_label"].str.contains("heart"), "heart cardiomyocyte", "retina photoreceptor")
    merged = disease.merge(hep, on="candidate_id", suffixes=("_dis", "_hep"))
    if len(merged):
        xd = pd.to_numeric(merged["candidate_target_max_abs_any_dis"], errors="coerce").to_numpy()
        yh = pd.to_numeric(merged["candidate_target_max_abs_any_hep"], errors="coerce").to_numpy()
        cols = np.where(merged["_cond"].eq("heart cardiomyocyte"), C_HEART, C_RETINA)
        axes[1].scatter(xd, yh, s=44, c=cols, alpha=0.85, zorder=3, edgecolors="white", linewidths=0.6)
        lim = max(np.nanmax(xd), np.nanmax(yh), 1.0) * 1.22
        axes[1].plot([0, lim], [0, lim], ls="--", c="grey", lw=0.8)
        axes[1].set_xlim(0, lim)
        axes[1].set_ylim(0, lim)
        order = np.argsort(xd)[::-1][:5]
        offs = [(10, 6), (-10, -14), (8, 10), (-10, -16), (-10, 14)]
        for k, i in enumerate(order):
            g = merged.iloc[i]["gene_dis"]
            cid = str(merged.iloc[i]["candidate_id"])
            parts = cid.split(":")
            lab = f"{g} {parts[1] if len(parts) > 1 else cid}"
            dx, dy = offs[k]
            axes[1].annotate(lab, (xd[i], yh[i]), fontsize=7.6, xytext=(dx, dy),
                             textcoords="offset points", ha="left" if dx >= 0 else "right",
                             va="bottom" if dy >= 0 else "top",
                             arrowprops=dict(arrowstyle="-", lw=0.6, color="#888888"))
        handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=C_HEART, markersize=7,
                          label="heart cardiomyocyte"),
                   Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RETINA, markersize=7,
                          label="retina photoreceptor")]
        axes[1].legend(handles=handles, loc="lower right", framealpha=0.94)
        axes[1].set_xlabel("Disease-condition target max |score|")
        axes[1].set_ylabel("Hepatocyte target max |score|")
        axes[1].set_title(f"Live AG2 ISM candidate effect\n({merged['candidate_id'].nunique()} VUS, disease vs hepatocyte)")

    # Panel C: top disease-condition AG2 ISM splice-junction effects.
    if len(disease):
        d = disease.sort_values("candidate_target_max_abs_splice_junctions", ascending=False).head(10).iloc[::-1]
        y = np.arange(len(d))
        colors = [C_HEART if "heart" in str(c) else C_RETINA for c in d["condition_label"]]
        axes[2].barh(y, d["candidate_target_max_abs_splice_junctions"].astype(float).to_numpy(), color=colors, height=0.66)
        axes[2].set_yticks(y)
        labels = []
        for g, v in zip(d["gene"], d["candidate_id"]):
            parts = str(v).split(":")
            labels.append(f"{g} {parts[1] if len(parts) > 1 else v}")
        axes[2].set_yticklabels(labels, fontsize=8.0)
        axes[2].set_xlabel("Candidate target max |splice-junction score|")
        axes[2].set_title("Top disease-condition AG2 ISM splice effects")
        axes[2].grid(axis="x", alpha=0.22)
        axes[2].grid(axis="y", visible=False)
        handles = [Patch(color=C_HEART, label="heart"), Patch(color=C_RETINA, label="retina")]
        axes[2].legend(handles=handles, loc="lower right", framealpha=0.94)
    fig.suptitle("Live AlphaGenome v2 cell conditioning and in-silico mutagenesis", fontsize=13.5, fontweight="bold")
    _save(fig, "fig7_live_ag2.png", rect=(0, 0, 1, 0.93))


def fig8() -> None:
    pivot_path = V2_RESULTS / "mpra_v2_pivot.csv"
    metrics_path = V2_RESULTS / "mpra_v2_metrics.csv"
    if not (pivot_path.exists() and metrics_path.exists()):
        print("[figures] MPRA results not ready; skipping fig8", flush=True)
        return
    pivot = pd.read_csv(pivot_path)
    if "y" not in pivot.columns:
        pivot["y"] = (pivot["effect_class"] == "strong").astype(int)
    metrics = pd.read_csv(metrics_path)
    conds = ["hepatocyte", "heart_cardiomyocyte", "retina"]
    colors = {"hepatocyte": C_GREEN, "heart_cardiomyocyte": C_HEART, "retina": C_RETINA}
    cond_label = {"hepatocyte": "hepatocyte", "heart_cardiomyocyte": "heart", "retina": "retina"}
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2))
    panels = [
        (axes[0, 0], pivot[pivot["is_liver_element"].astype(bool)], "Liver/HepG2 elements (n=100): ATAC",
         "liver_HepG2_elements"),
        (axes[0, 1], pivot[~pivot["is_liver_element"].astype(bool)], "Non-liver elements (n=100): ATAC",
         "nonliver_elements"),
    ]
    for ax, sub, title, aset in panels:
        y = sub["y"].to_numpy().astype(int)
        for cond in conds:
            x = pd.to_numeric(sub[f"{cond}_atac_max_abs"], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 4 or len(np.unique(y[mask])) < 2:
                continue
            fpr, tpr, _ = roc_curve(y[mask], x[mask])
            q = metrics[(metrics["analysis_set"] == aset) & (metrics["condition"] == cond)
                        & (metrics["feature"] == "atac_max_abs") & (metrics["normalization"] == "raw")]
            auc = float(q.iloc[0]["auroc"]) if len(q) and pd.notna(q.iloc[0]["auroc"]) else float("nan")
            ax.plot(fpr, tpr, lw=2.0, color=colors[cond], label=f"{cond_label[cond]} (AUROC {auc:.3f})")
        ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="grey")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(title)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", frameon=True, framealpha=0.95)
        ax.grid(alpha=0.22)

    # Bottom-left: hepatocyte feature AUROC on all 200 variants.
    ax = axes[1, 0]
    feat_specs = [
        ("atac_max_abs", "ATAC"),
        ("chip_histone_max_abs", "CHIP_HISTONE"),
        ("dnase_max_abs", "DNase"),
        ("cage_max_abs", "CAGE"),
        ("rna_lfc_max_abs", "RNA_SEQ |LFC|"),
        ("regulatory_max_abs", "regulatory max\n(RNA-dominated)"),
    ]
    vals = []
    for feat, _lab in feat_specs:
        q = metrics[(metrics["analysis_set"] == "all_elements") & (metrics["condition"] == "hepatocyte")
                    & (metrics["feature"] == feat) & (metrics["normalization"] == "raw")]
        vals.append(float(q.iloc[0]["auroc"]) if len(q) and pd.notna(q.iloc[0]["auroc"]) else np.nan)
    xpos = np.arange(len(feat_specs))
    bar_colors = [C_GREEN, C_TEAL, C_RARE, C_ORANGE, C_PURPLE, C_GREY]
    bars = ax.bar(xpos, vals, color=bar_colors, width=0.64)
    for b, v in zip(bars, vals):
        if np.isfinite(v):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.axhline(0.5, ls="--", lw=0.9, color="grey")
    ax.set_xticks(xpos)
    ax.set_xticklabels([lab for _f, lab in feat_specs], fontsize=8.0)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("AUROC (strong vs neutral, n=200)")
    ax.set_title("Hepatocyte AG2 features (raw; z-normalized AUROC identical)")
    ax.grid(axis="y", alpha=0.22)
    ax.grid(axis="x", visible=False)

    # Bottom-right: hepatocyte ATAC score vs MPRA effect in liver elements.
    ax = axes[1, 1]
    sub = pivot[pivot["is_liver_element"].astype(bool)].copy()
    xv = pd.to_numeric(sub["hepatocyte_atac_max_abs"], errors="coerce")
    yv = pd.to_numeric(sub["abs_coefficient"], errors="coerce")
    m = xv.notna() & yv.notna()
    col = np.where(sub.loc[m, "effect_class"] == "strong", C_HEART, C_RETINA)
    ax.scatter(np.log10(xv[m] + 1e-5), yv[m], s=26, c=col, alpha=0.8, edgecolors="none")
    q = metrics[(metrics["analysis_set"] == "liver_HepG2_elements") & (metrics["condition"] == "hepatocyte")
                & (metrics["feature"] == "atac_max_abs") & (metrics["normalization"] == "raw")]
    rho = float(q.iloc[0]["spearman_r_vs_abs_coef"]) if len(q) and pd.notna(q.iloc[0]["spearman_r_vs_abs_coef"]) else np.nan
    ax.set_xlabel("log10 hepatocyte ATAC max |score| + 1e-5")
    ax.set_ylabel("Experimental |MPRA log2 coefficient|")
    ax.set_title(f"Liver elements: hepatocyte ATAC vs MPRA effect (ρ={rho:.2f})")
    ax.grid(alpha=0.22)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=C_HEART, markersize=6, label="strong effect"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RETINA, markersize=6, label="neutral")]
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.95)
    fig.suptitle("AlphaGenome v2 on a non-splicing regulatory MPRA benchmark (Kircher et al. 2019)",
                 fontsize=13.5, fontweight="bold")
    _save(fig, "fig8_mpra_v2.png", rect=(0, 0, 1, 0.95))


def main() -> None:
    _style()
    V2_FIGURES.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()


if __name__ == "__main__":
    main()
