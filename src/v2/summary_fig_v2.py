"""Summary figure for v2 GTEx, motif ISM, and cis-haplotype analyses."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common_v2 import V2_FIGURES, V2_RESULTS


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: GTEx v10 target-gene eQTL/sQTL hits by gene.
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
                ["eqtl_target_hits", "sqtl_target_hits"], ascending=True
            )
            y = np.arange(len(g))
            axes[0].barh(y, g["eqtl_target_hits"], color="#4C78A8", label="target eQTL")
            axes[0].barh(
                y, g["sqtl_target_hits"], left=g["eqtl_target_hits"],
                color="#F58518", label="target sQTL",
            )
            axes[0].set_yticks(y)
            axes[0].set_yticklabels(g.index, fontsize=8)
            axes[0].set_xlabel("Variants with target-gene association")
            axes[0].set_title("GTEx v10 target-gene hits\n(all in common B/LB calibration)")
            axes[0].legend(fontsize=7, loc="lower right")
        else:
            axes[0].text(0.5, 0.5, "No target-gene GTEx hits", ha="center", va="center")
            axes[0].set_axis_off()
    else:
        axes[0].text(0.5, 0.5, "GTEx results missing", ha="center", va="center")
        axes[0].set_axis_off()

    # Panel B: top motif per variant in JASPAR PWM ISM.
    ism_path = V2_RESULTS / "ism_motif_summary.csv"
    if ism_path.exists():
        ism = pd.read_csv(ism_path)
        counts = ism["top_motif_name"].astype(str).value_counts().head(10).sort_values()
        y = np.arange(len(counts))
        axes[1].barh(y, counts.values, color="#72B7B2")
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(counts.index, fontsize=8)
        axes[1].set_xlabel("Variants where motif is top |delta|")
        axes[1].set_title(f"JASPAR PWM motif ISM (n={len(ism)} SNVs)")
    else:
        axes[1].text(0.5, 0.5, "Motif ISM results missing", ha="center", va="center")
        axes[1].set_axis_off()

    # Panel C: cis/trans phase patterns for same-gene pairs.
    pairs_path = V2_RESULTS / "cis_haplotype_pairs.csv"
    if pairs_path.exists():
        pairs = pd.read_csv(pairs_path)
        if len(pairs):
            order = [
                "cis_only", "trans_only", "both_cis_and_trans",
                "not_evaluable_no_double_het",
            ]
            vc = pairs["phase_pattern"].astype(str).value_counts()
            vals = [int(vc.get(k, 0)) for k in order]
            labels = ["cis only", "trans only", "both", "not evaluable"]
            colors = ["#4C78A8", "#E45756", "#B279A2", "#9D9D9D"]
            axes[2].bar(np.arange(len(vals)), vals, color=colors)
            axes[2].set_xticks(np.arange(len(vals)))
            axes[2].set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
            axes[2].set_ylabel("Same-gene pairs (<=10 kb)")
            axes[2].set_title(f"1000G phased cis/trans pairs (n={len(pairs)})")
        else:
            axes[2].text(0.5, 0.5, "No same-gene pairs", ha="center", va="center")
            axes[2].set_axis_off()
    else:
        axes[2].text(0.5, 0.5, "Cis-haplotype results missing", ha="center", va="center")
        axes[2].set_axis_off()

    fig.tight_layout()
    V2_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(V2_FIGURES / "fig6_gtex_motif_cis.png", dpi=150)
    plt.close(fig)
    print("wrote figures_v2/fig6_gtex_motif_cis.png", flush=True)


if __name__ == "__main__":
    main()
