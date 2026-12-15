"""Diagnostic figures for calibration, shortlist heatmap, and local variant tracks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .common import CONTROL_LABEL, DISEASE_LABEL, FIGURES, RESULTS


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
        }
    )


def plot_calibration_roc_pr() -> Path:
    _style()
    df = pd.read_csv(RESULTS / "calibration_scored.csv").loc[:, lambda d: ~d.columns.duplicated()]
    y = (df["clinvar_class"] == "PLP").astype(int).to_numpy()
    scores = {
        "Atlas AVI Phred": pd.to_numeric(df.get("avi_phred"), errors="coerce").fillna(0).to_numpy(),
        "Atlas composite (CV)": pd.to_numeric(df.get("atlas_composite_prob_cv"), errors="coerce").fillna(0).to_numpy(),
        "AG2 heart composite (CV)": pd.to_numeric(df.get("ag2_heart_prob_cv"), errors="coerce").fillna(0).to_numpy(),
        "AG2 liver composite (CV)": pd.to_numeric(df.get("ag2_liver_prob_cv"), errors="coerce").fillna(0).to_numpy(),
    }
    colors = ["#1f77b4", "#9467bd", "#d62728", "#7f7f7f"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    for (name, s), color in zip(scores.items(), colors):
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        axes[0].plot(fpr, tpr, lw=2, color=color, label=f"{name}: AUROC {auc:.3f}")
        prec, rec, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        axes[1].plot(rec, prec, lw=2, color=color, label=f"{name}: PR-AUC {ap:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="black", lw=1, alpha=0.5)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("Calibration ROC: P/LP vs rare B/LB")
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    prev = y.mean()
    axes[1].axhline(prev, ls="--", color="black", lw=1, alpha=0.5, label=f"Prevalence {prev:.2f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Calibration precision-recall")
    axes[1].legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    out = FIGURES / "calibration_roc_pr.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_calibration_distributions() -> Path:
    _style()
    df = pd.read_csv(RESULTS / "calibration_scored.csv").loc[:, lambda d: ~d.columns.duplicated()]
    summary = json.loads((RESULTS / "calibration_summary.json").read_text())
    thr = summary["model"]["thresholds"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    rng = np.random.default_rng(7)
    groups = [("Pathogenic", df[df.clinvar_class == "PLP"]), ("Benign", df[df.clinvar_class == "BLB"])]
    for ax, col, title, tkey in [
        (axes[0], "avi_phred", "Atlas AVI Phred", "atlas_avi_phred_youden"),
        (axes[1], "ag2_heart_prob_apparent", "AG2 heart composite score", "ag2_heart_youden"),
    ]:
        vals = []
        for i, (label, sub) in enumerate(groups):
            v = pd.to_numeric(sub.get(col), errors="coerce").fillna(0).to_numpy(dtype=float)
            vals.append(v)
            jitter = rng.uniform(-0.12, 0.12, len(v))
            ax.scatter(np.full(len(v), i) + jitter, v, s=30, alpha=0.85, color=("#c62828" if i == 0 else "#2e7d32"), zorder=3)
            ax.hlines(np.median(v), i - 0.22, i + 0.22, color="black", lw=1.5, zorder=4)
        ax.set_xticks([0, 1], ["Pathogenic", "Benign"])
        ax.set_title(title)
        ax.set_ylabel("Score")
        t = thr.get(tkey, {}).get("threshold")
        if t is not None:
            ax.axhline(t, ls="--", color="#1565c0", lw=1.2, label=f"Youden cutoff {t:.3g}")
            ax.legend(fontsize=7, frameon=False)
    # Paired heart vs liver
    ax = axes[2]
    for label, sub, color in [("Pathogenic", df[df.clinvar_class == "PLP"], "#c62828"), ("Benign", df[df.clinvar_class == "BLB"], "#2e7d32")]:
        x = pd.to_numeric(sub.get("ag2_liver_prob_apparent"), errors="coerce").fillna(0).to_numpy()
        yv = pd.to_numeric(sub.get("ag2_heart_prob_apparent"), errors="coerce").fillna(0).to_numpy()
        ax.scatter(x, yv, s=34, alpha=0.85, color=color, label=label)
    ax.plot([0, 1], [0, 1], "--", color="black", lw=1, alpha=0.5)
    ax.set_xlabel("AG2 liver composite score")
    ax.set_ylabel("AG2 heart composite score")
    ax.set_title("Disease vs control cell type")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    out = FIGURES / "calibration_scores.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_shortlist_heatmap() -> Path:
    _style()
    final_path = RESULTS / "vus_final_ranked.csv"
    short_path = RESULTS / "vus_shortlist.csv"
    ag2_path = RESULTS / "vus_ag2_summary.csv"
    if not ag2_path.exists():
        raise FileNotFoundError("vus_ag2_summary.csv not found; run live AG2 shortlist scoring first.")
    base = pd.read_csv(final_path) if final_path.exists() else pd.read_csv(short_path)
    ag2 = pd.read_csv(ag2_path)
    base = base.loc[:, lambda d: ~d.columns.duplicated()]
    short_ids = base["variant_id"].tolist()[:12]
    base = base[base.variant_id.isin(short_ids)].copy()
    order_col = "final_rank" if "final_rank" in base.columns else "atlas_rank"
    base = base.sort_values(order_col).head(12)

    metrics = [
        ("splice_junction_abs", "Splice junction"),
        ("splice_usage_abs", "Splice usage"),
        ("rna_lfc_abs", "RNA LFC |abs|"),
        ("chromatin_max_abs", "Chromatin max"),
        ("contact_maps_abs", "Contact max"),
    ]
    cols = []
    labels = []
    for cond, cond_label, short in [(DISEASE_LABEL, "Heart", "H"), (CONTROL_LABEL, "Liver", "L")]:
        sub = ag2[ag2.condition_label == cond].set_index("variant_id")
        for m, ml in metrics:
            s = pd.to_numeric(sub.reindex(base.variant_id).get(m), errors="coerce").fillna(0).to_numpy()
            cols.append(s)
            labels.append(f"{short} {ml}")
    # add AVI phred from base
    avi = pd.to_numeric(base.get("avi_phred"), errors="coerce").fillna(0).to_numpy()
    cols.insert(0, avi)
    labels.insert(0, "Atlas AVI Phred")
    mat = np.column_stack(cols)
    # log-scale transform for heatmap color except AVI column
    disp = mat.copy()
    for j in range(1, disp.shape[1]):
        disp[:, j] = np.log1p(np.clip(disp[:, j], 0, None))
    # column-wise robust scaling for color
    z = np.zeros_like(disp, dtype=float)
    for j in range(disp.shape[1]):
        col = disp[:, j]
        lo, hi = np.nanpercentile(col, 5), np.nanpercentile(col, 95)
        if hi <= lo:
            hi = lo + 1e-9
        z[:, j] = np.clip((col - lo) / (hi - lo), 0, 1)

    rows = []
    for _, r in base.iterrows():
        rid = r.get("rsid", "")
        rid = rid if isinstance(rid, str) and rid.startswith("rs") else "no rsID"
        rows.append(f"{r['gene']} {r['variant_id']}\n{r.get('clinvar_vcv','')} {rid}")
    fig_h = max(5.8, 0.52 * len(rows) + 1.8)
    fig, ax = plt.subplots(figsize=(12.8, fig_h))
    im = ax.imshow(z, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rows)), rows, fontsize=7.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if j == 0:
                txt = f"{val:.1f}"
            elif val >= 100:
                txt = f"{val:.0f}"
            elif val >= 1:
                txt = f"{val:.2f}"
            else:
                txt = f"{val:.3g}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.1, color=("white" if z[i, j] < 0.55 else "black"))
    ax.set_title("Shortlisted VUS: Atlas impact and AlphaGenome 2 heart vs liver tracks (raw values, log-color)")
    ax.axvline(0.5, color="white", lw=2)
    ax.axvline(5.5, color="white", lw=2)
    fig.colorbar(im, ax=ax, shrink=0.45, label="Within-column scaled log effect")
    fig.tight_layout()
    out = FIGURES / "shortlist_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_local_tracks() -> Path | None:
    """Plot cached local REF/ALT tracks if track cache exists."""
    track_dir = RESULTS / "track_cache"
    if not track_dir.exists():
        return None
    files = sorted(track_dir.glob("*.json"))
    if not files:
        return None
    _style()
    n = min(4, len(files))
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.6 * n), squeeze=False)
    for i in range(n):
        d = json.loads(files[i].read_text())
        ax_rna, ax_sj = axes[i, 0], axes[i, 1]
        x = np.array(d.get("bins", []))
        ref_rna = np.array(d.get("ref_rna", []), dtype=float)
        alt_rna = np.array(d.get("alt_rna", []), dtype=float)
        if len(x) and len(ref_rna) == len(x):
            ax_rna.plot(x / 1000.0, ref_rna, color="#1565c0", lw=1.2, label="REF")
            ax_rna.plot(x / 1000.0, alt_rna, color="#c62828", lw=1.2, label="ALT")
            ax_rna.axvline(d.get("variant_pos", 0) / 1000.0, color="black", ls="--", lw=1)
        ax_rna.set_title(f"{d.get('gene','')} {d.get('variant_id','')}: local RNA-seq", fontsize=8.5)
        ax_rna.set_ylabel("Predicted signal")
        ax_rna.legend(fontsize=6.5, frameon=False, loc="upper right")
        jx = np.array(d.get("junction_positions", []), dtype=float)
        jdiff = np.array(d.get("junction_alt_minus_ref", []), dtype=float)
        if len(jx):
            colors = ["#c62828" if v < 0 else "#2e7d32" for v in jdiff]
            ax_sj.bar(np.arange(len(jx)), jdiff, color=colors)
            ax_sj.axhline(0, color="black", lw=0.8)
            ax_sj.set_xticks(np.arange(len(jx)), [f"{int(p/1000)}kb" for p in jx], rotation=45, ha="right", fontsize=6.5)
        ax_sj.set_title("Splice junction ALT - REF (log-count difference)", fontsize=8.5)
        ax_sj.set_ylabel("Delta")
    fig.tight_layout()
    out = FIGURES / "top_variant_tracks.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def run_all_figures() -> list[str]:
    paths = []
    for fn in (plot_calibration_roc_pr, plot_calibration_distributions, plot_shortlist_heatmap, plot_local_tracks):
        try:
            p = fn()
            if p:
                paths.append(str(p))
                print("saved", p, flush=True)
        except Exception as exc:
            print(f"figure {fn.__name__} failed: {type(exc).__name__}: {exc}", flush=True)
    return paths


if __name__ == "__main__":
    run_all_figures()
