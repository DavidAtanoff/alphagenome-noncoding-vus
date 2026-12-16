"""Leave-one-gene-out (LOGO) cross-validation for v2 nested logistic composites.

Uses the existing primary rare-control calibration table (n=209) and the
previously scored AG2 subset (n=119). For each model, one gene is held out at a
time; median imputation, scaling, and inner-CV logistic C selection are fit only
on the training genes, then predictions are made for the held-out gene.

Outputs:
  results/v2/calibration_v2_logo_cv_predictions.csv
  results/v2/calibration_v2_logo_cv.csv
  results/v2/calibration_v2_logo_cv_per_gene.csv
  results/v2/calibration_v2_logo_cv_summary.json
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common_v2 import V2_RESULTS, save_csv, save_json
from .calibration_v2 import bootstrap_ci, ece_score

warnings.filterwarnings("ignore")
RNG_SEED = 20261216
C_GRID = [0.01, 0.1, 1.0, 10.0]


def _nan_to_none(value: Any) -> Any:
    try:
        if value is None:
            return None
        if isinstance(value, (float, np.floating)) and not np.isfinite(float(value)):
            return None
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
    except Exception:
        return None
    return value


def _make_pipe(c_value: float | None = None):
    kwargs: dict[str, Any] = {
        "max_iter": 5000,
        "class_weight": "balanced",
        "solver": "liblinear",
        "random_state": RNG_SEED,
    }
    if c_value is not None:
        kwargs["C"] = float(c_value)
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(**kwargs),
    )


def _fit_predict_logo_gene(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, float | None, int]:
    """Fit on training genes and predict held-out gene.

    Returns predictions, selected C (if inner CV ran), and inner folds.
    """
    X_tr = train[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y_tr = train["y"].to_numpy(dtype=int)
    X_te = test[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n_min = int(min(np.sum(y_tr == 1), np.sum(y_tr == 0)))
    inner_k = max(2, min(4, n_min))
    chosen_c: float | None = None
    if n_min >= 2 and inner_k >= 2:
        cv = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=RNG_SEED)
        grid = GridSearchCV(
            _make_pipe(),
            {"logisticregression__C": C_GRID},
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        )
        try:
            grid.fit(X_tr, y_tr)
            pipe = grid.best_estimator_
            chosen_c = float(grid.best_params_.get("logisticregression__C"))
            pred = pipe.predict_proba(X_te)[:, 1]
            return np.asarray(pred, dtype=float), chosen_c, inner_k
        except Exception:
            pass
    # Fallback: fixed C=0.5 if inner CV is impossible.
    pipe = _make_pipe(c_value=0.5)
    try:
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict_proba(X_te)[:, 1]
    except Exception:
        # Degenerate training set: use a neutral probability.
        pred = np.full(len(test), 0.5, dtype=float)
    return np.asarray(pred, dtype=float), chosen_c, inner_k


def _pooled_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "auroc": None,
        "pr_auc": None,
        "brier": None,
        "ece": None,
        "auroc_lo": None,
        "auroc_hi": None,
        "pr_lo": None,
        "pr_hi": None,
    }
    if len(y) < 2 or len(np.unique(y)) < 2:
        return out
    out["auroc"] = float(roc_auc_score(y, p))
    out["pr_auc"] = float(average_precision_score(y, p))
    out["brier"] = float(brier_score_loss(y, p))
    out["ece"] = float(ece_score(y, p, n_bins=min(10, max(3, len(y) // 10)))[0])
    lo, hi = bootstrap_ci(y, p, "auroc")
    plo, phi = bootstrap_ci(y, p, "ap")
    out["auroc_lo"], out["auroc_hi"] = _nan_to_none(lo), _nan_to_none(hi)
    out["pr_lo"], out["pr_hi"] = _nan_to_none(plo), _nan_to_none(phi)
    return out


def main() -> None:
    in_path = V2_RESULTS / "calibration_v2_analysis_table.csv"
    if not in_path.exists():
        raise FileNotFoundError(f"Missing input table: {in_path}")
    df = pd.read_csv(in_path, low_memory=False)
    df["y"] = pd.to_numeric(df["y"], errors="coerce").astype(int)
    df["gene"] = df["gene"].astype(str)

    ag2_mask = pd.to_numeric(df.get("ag2_disease_splice_junction_abs"), errors="coerce").notna()
    ag2_feats = [
        "splice_junction_abs", "splice_usage_abs", "splice_site_abs",
        "rna_lfc_abs", "chromatin_max_abs", "contact_maps_abs",
    ]
    ag2_d_cols = [f"ag2log_disease_{f}" for f in ag2_feats if f"ag2log_disease_{f}" in df.columns]
    ag2_l_cols = [f"ag2log_liver_{f}" for f in ag2_feats if f"ag2log_liver_{f}" in df.columns]
    ag2_delta_cols = [f"ag2delta_{f}" for f in ag2_feats if f"ag2delta_{f}" in df.columns]
    external_atlas_cols = [
        "spliceai_max", "pangolin_max", "cadd_phred", "phylop100way",
        "avi_phred", "fi_MERGED_SPLICING",
    ]
    feature_sets: dict[str, list[str]] = {
        "Atlas composite (AVI+features)": [
            "avi_phred", "fi_MERGED_SPLICING",
            "atlas_splice_junctions_gene_max_abs", "atlas_rna_seq_gene_max_abs",
        ],
        "External splicing/deleteriousness": [
            "spliceai_max", "pangolin_max", "cadd_phred", "phylop100way",
        ],
        "External+Atlas (no AG2)": [
            "spliceai_max", "pangolin_max", "cadd_phred", "phylop100way",
            "avi_phred", "fi_MERGED_SPLICING",
        ],
    }
    if ag2_d_cols:
        feature_sets["AG2 disease composite (nested CV)"] = ag2_d_cols
    if ag2_l_cols:
        feature_sets["AG2 liver composite (nested CV)"] = ag2_l_cols
    if ag2_delta_cols:
        feature_sets["AG2 disease-minus-liver delta (nested CV)"] = ag2_delta_cols
    if ag2_d_cols:
        feature_sets["Combined external+Atlas+AG2"] = [
            c for c in external_atlas_cols + ag2_d_cols if c in df.columns
        ]

    pred_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    per_gene_rows: list[dict[str, Any]] = []

    for model_name, raw_cols in feature_sets.items():
        cols = [c for c in raw_cols if c in df.columns]
        if not cols:
            continue
        is_ag2_model = model_name.startswith("AG2 ") or model_name.startswith("Combined")
        scope = df[ag2_mask].copy() if is_ag2_model else df.copy()
        scope_label = "AG2_subset_n119" if is_ag2_model else "primary_rare_n209"
        genes = sorted(scope["gene"].unique().tolist())
        print(f"[logo] {model_name} scope={scope_label} n={len(scope)} genes={len(genes)}", flush=True)

        model_preds: list[pd.DataFrame] = []
        gene_info: dict[str, dict[str, Any]] = {}
        for gene in genes:
            test = scope[scope["gene"] == gene].copy()
            train = scope[scope["gene"] != gene].copy()
            if len(test) == 0:
                continue
            pred, selected_c, inner_k = _fit_predict_logo_gene(train, test, cols)
            test["model"] = model_name
            test["scope"] = scope_label
            test["holdout_gene"] = gene
            test["prob"] = pred
            test["selected_C"] = selected_c
            test["inner_k"] = inner_k
            model_preds.append(test)
            gene_info[gene] = {
                "model": model_name,
                "scope": scope_label,
                "holdout_gene": gene,
                "n": int(len(test)),
                "n_pos": int(test["y"].sum()),
                "n_neg": int((1 - test["y"]).sum()),
                "train_n": int(len(train)),
                "train_pos": int(train["y"].sum()),
                "train_neg": int((1 - train["y"]).sum()),
                "selected_C": selected_c,
                "inner_k": int(inner_k),
            }
            if test["y"].nunique() == 2:
                gene_info[gene]["log_auroc"] = float(roc_auc_score(test["y"], pred))
                gene_info[gene]["log_pr_auc"] = float(average_precision_score(test["y"], pred))
                gene_info[gene]["log_brier"] = float(brier_score_loss(test["y"], pred))
            else:
                gene_info[gene]["log_auroc"] = None
                gene_info[gene]["log_pr_auc"] = None
                gene_info[gene]["log_brier"] = None
            per_gene_rows.append(gene_info[gene])

        if not model_preds:
            continue
        all_pred = pd.concat(model_preds, ignore_index=True)
        y_pool = all_pred["y"].to_numpy(dtype=int)
        p_pool = all_pred["prob"].to_numpy(dtype=float)
        pooled = _pooled_metrics(y_pool, p_pool)
        model_rows.append({
            "model": model_name,
            "scope": scope_label,
            "features": ";".join(cols),
            "n_genes": int(all_pred["holdout_gene"].nunique()),
            **pooled,
        })
        keep_cols = [
            c for c in [
                "variant_id_vcf", "gene", "class_group", "cohort_role", "y",
                "model", "scope", "holdout_gene", "prob", "selected_C", "inner_k",
            ] if c in all_pred.columns
        ]
        pred_rows.append(all_pred[keep_cols].copy())
        print(
            f"[logo] {model_name}: n={pooled['n']} AUROC={pooled['auroc']} "
            f"PR-AUC={pooled['pr_auc']} Brier={pooled['brier']} ECE={pooled['ece']}",
            flush=True,
        )

    pred_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    model_df = pd.DataFrame(model_rows)
    per_gene_df = pd.DataFrame(per_gene_rows)
    save_csv(V2_RESULTS / "calibration_v2_logo_cv_predictions.csv", pred_df)
    save_csv(V2_RESULTS / "calibration_v2_logo_cv.csv", model_df)
    save_csv(V2_RESULTS / "calibration_v2_logo_cv_per_gene.csv", per_gene_df)

    summary = {
        "input_table": "results/v2/calibration_v2_analysis_table.csv",
        "input_rows": int(len(df)),
        "primary_n": int((~ag2_mask).sum() + ag2_mask.sum()),
        "ag2_scored_rows": int(ag2_mask.sum()),
        "genes": sorted(df["gene"].unique().tolist()),
        "gene_positive_counts": {str(k): int(v) for k, v in df.groupby("gene")["y"].sum().items()},
        "models": model_df.to_dict("records"),
        "per_gene": per_gene_df.to_dict("records"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "LOGO CV holds out one gene at a time and fits imputation, scaling, and inner-CV C selection only on training genes.",
            "AG2 models use only the existing 119-variant AG2-scored subset; RYR2 has 0 positive labels in this primary rare table, so its per-gene AUROC is not estimable.",
            "AUROC/PR-AUC are retrospective ClinVar label discrimination, not prospective clinical validation.",
        ],
    }
    save_json(V2_RESULTS / "calibration_v2_logo_cv_summary.json", summary)
    print("saved LOGO outputs", flush=True)


if __name__ == "__main__":
    main()
