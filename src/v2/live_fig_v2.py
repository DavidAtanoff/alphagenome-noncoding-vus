"""Summary figure for live AlphaGenome v2 cell conditioning and ISM."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common_v2 import V2_FIGURES, V2_RESULTS


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: cell-conditioned target-gene LFC, heart vs retina.
    cc_path = V2_RESULTS / "cell_conditioning_v2_summary.csv"
    if cc_path.exists():
        cc = pd.read_csv(cc_path)
        if len(cc):
            p = cc.pivot_table(
                index=["variant_id", "gene"], columns="condition",
                values="target_signed_lfc", aggfunc="first",
            ).reset_index()
            x = p["heart_cardiomyocyte"].astype(float)
            y = p["retina_photoreceptor"].astype(float)
            axes[0].axhline(0, c="grey", lw=0.6)
            axes[0].axvline(0, c="grey", lw=0.6)
            axes[0].scatter(x, y, s=45, color="#4C78A8", zorder=3)
            lim = max(abs(x).max(), abs(y).max(), 0.01) * 1.35
            axes[0].plot([-lim, lim], [-lim, lim], ls="--", c="grey", lw=0.7)
            axes[0].set_xlim(-lim, lim)
            axes[0].set_ylim(-lim, lim)
            for _, r in p.iterrows():
                axes[0].annotate(
                    f"{r['gene']} {str(r['variant_id']).split(':')[-1]}",
                    (r["heart_cardiomyocyte"], r["retina_photoreceptor"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points",
                )
            axes[0].set_xlabel("Heart cardiomyocyte target-gene LFC")
            axes[0].set_ylabel("Retina photoreceptor target-gene LFC")
            axes[0].set_title(f"Live cell-conditioned expression\n(top {p['variant_id'].nunique()} VUS)")
        else:
            axes[0].text(0.5, 0.5, "No cell-conditioning rows", ha="center", va="center")
            axes[0].set_axis_off()
    else:
        axes[0].text(0.5, 0.5, "Cell-conditioning results missing", ha="center", va="center")
        axes[0].set_axis_off()

    # Panel B: AG2 ISM candidate effect, disease vs hepatocyte.
    ism_path = V2_RESULTS / "ag2_ism_summary.csv"
    if ism_path.exists():
        s = pd.read_csv(ism_path)
        heart_genes = {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"}
        s["is_disease"] = np.where(
            s["gene"].isin(heart_genes),
            s["condition_label"].eq("heart regular cardiac myocyte"),
            s["condition_label"].eq("retina"),
        )
        d = s[s["is_disease"]].set_index("candidate_id")
        h = s[s["condition_label"].eq("hepatocyte")].set_index("candidate_id")
        common = sorted(set(d.index) & set(h.index))
        if common:
            xd = d.loc[common, "candidate_target_max_abs_any"].astype(float).to_numpy()
            yh = h.loc[common, "candidate_target_max_abs_any"].astype(float).to_numpy()
            axes[1].scatter(xd, yh, s=38, color="#E45756", alpha=0.8, zorder=3)
            lim = max(xd.max(), yh.max(), 1.0) * 1.15
            axes[1].plot([0, lim], [0, lim], ls="--", c="grey", lw=0.7)
            axes[1].set_xlim(0, lim)
            axes[1].set_ylim(0, lim)
            # Label the largest disease condition effects.
            order = np.argsort(xd)[::-1][:5]
            for i in order:
                g = d.loc[common[i], "gene"]
                axes[1].annotate(
                    f"{g} {common[i].split(':')[-1]}", (xd[i], yh[i]),
                    fontsize=6.5, xytext=(3, 2), textcoords="offset points",
                )
            axes[1].set_xlabel("Disease-condition target max |score|")
            axes[1].set_ylabel("Hepatocyte target max |score|")
            axes[1].set_title("Live AlphaGenome ISM candidate effect\n(33 candidates, 7 bp window)")
        else:
            axes[1].text(0.5, 0.5, "No AG2 ISM rows", ha="center", va="center")
            axes[1].set_axis_off()
    else:
        axes[1].text(0.5, 0.5, "AG2 ISM results missing", ha="center", va="center")
        axes[1].set_axis_off()

    # Panel C: top disease-condition AG2 ISM candidate effects.
    if ism_path.exists() and len(s):
        d = s[s["is_disease"]].copy()
        d = d.sort_values("candidate_target_max_abs_splice_junctions", ascending=True).tail(10)
        y = np.arange(len(d))
        axes[2].barh(y, d["candidate_target_max_abs_splice_junctions"].astype(float).to_numpy(), color="#72B7B2")
        axes[2].set_yticks(y)
        axes[2].set_yticklabels(
            [f"{g} {str(v).split(':')[-1]}" for g, v in zip(d["gene"], d["candidate_id"])],
            fontsize=7,
        )
        axes[2].set_xlabel("Candidate target max |splice-junction score|")
        axes[2].set_title("Top disease-condition AG2 ISM effects")
    else:
        axes[2].text(0.5, 0.5, "AG2 ISM results missing", ha="center", va="center")
        axes[2].set_axis_off()

    fig.tight_layout()
    V2_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(V2_FIGURES / "fig7_live_ag2.png", dpi=150)
    plt.close(fig)
    print("wrote figures_v2/fig7_live_ag2.png", flush=True)


if __name__ == "__main__":
    main()
