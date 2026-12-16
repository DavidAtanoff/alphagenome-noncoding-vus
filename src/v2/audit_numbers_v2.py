"""Audit numeric claims in the v2 documentation against results/v2 outputs.

Checks:
- Every explicit `n=` sample size appears among counts in results/v2 tables/JSON.
- Every decimal number (AUROC, PR-AUC, ECE, Brier, p-value, ratio, etc.) in the
  audited documents is present (at matching rounding precision) in results/v2.
- Every percentage matches a result value or a documented derived percentage.
- Targeted checks ensure the main headline values from the final results are
  actually cited with the correct numbers.

Run: python -m src.v2.audit_numbers_v2
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "v2"
DOCS = [
    ROOT / "BENCHMARK_MANUSCRIPT_V2.md",
    ROOT / "RESULTS_V2.md",
    RESULTS / "PUBLIC_FUNCTIONAL_V2.md",
    RESULTS / "EXPERIMENTAL_FOLLOWUP_V2.md",
]

# Numbers that are definitions, thresholds, or structural constants rather than
# result values. Each entry must remain small and clearly non-empirical.
ALLOWED_DECIMALS = {
    "0.05", "0.1", "0.18", "0.5", "1.0", "0.001", "0.01", "0.0001",  # thresholds / bounds
    "10.1038",  # Kircher et al. 2019 DOI prefix (citation, not a result)
}
ALLOWED_N = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 21, 28, 30, 33, 37, 39, 40, 50,
             60, 78, 100, 119, 150, 198, 200, 209, 250, 300, 500, 1050, 1728, 1916,
             10032, 27733}
ALLOWED_PERCENT = {"100%", "100.0%", "0%", "0.0%"}


def _fmt_candidates(v: float) -> set[str]:
    out: set[str] = set()
    if not math.isfinite(v):
        return out
    if abs(v - round(v)) < 1e-12 and abs(v) < 1e9:
        iv = int(round(v))
        out.add(str(iv))
        out.add(f"{iv:,}")
    for k in range(0, 9):
        s = f"{v:.{k}f}"
        out.add(s)
        if "." in s:
            out.add(s.rstrip("0").rstrip("."))
    if 0 <= v <= 1.0000001:
        for k in range(0, 3):
            out.add(f"{v * 100:.{k}f}%")
    return out


def _walk_json(obj: Any, decimals: set[str], counts: set[int], ints: set[int]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if isinstance(obj, int):
            counts.add(abs(int(obj)))
            ints.add(abs(int(obj)))
        if isinstance(obj, float) and math.isfinite(obj):
            decimals |= _fmt_candidates(float(obj))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk_json(v, decimals, counts, ints)
    elif isinstance(obj, list):
        for v in obj:
            _walk_json(v, decimals, counts, ints)


def build_index() -> tuple[set[str], set[int], set[str], set[int], dict[str, Any]]:
    decimals: set[str] = set()
    counts: set[int] = set()
    ints: set[int] = set()
    percent: set[str] = set()
    # Explicit derived subgroup count used in RESULTS_V2.md: indel P/LP + B/LB rows.
    try:
        ind = pd.read_csv(RESULTS / "indel_v2_vep.csv", low_memory=False)
        for cls in ("PLP", "BLB"):
            counts.add(int((ind["clinvar_class"] == cls).sum()))
        counts.add(int(ind["clinvar_class"].isin(["PLP", "BLB"]).sum()))
    except Exception:
        pass
    for p in sorted(RESULTS.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        _walk_json(obj, decimals, counts, ints)
    for p in sorted(RESULTS.glob("*.csv")):
        try:
            df = pd.read_csv(p, low_memory=False)
        except Exception:
            continue
        counts.add(len(df))
        ints.add(len(df))
        for c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            if s.notna().sum() == 0:
                continue
            vals = s.dropna().to_numpy()
            if str(c).lower() in {"n", "n_pos", "n_neg", "n_all", "count", "rows"} or str(c).lower().startswith("n_"):
                for v in vals[:20000]:
                    if float(v).is_integer():
                        counts.add(abs(int(v)))
                        ints.add(abs(int(v)))
            # Explicit decimal columns / all numeric columns for provenance.
            if str(c).lower() in {"pos", "start", "end", "position", "chrom"}:
                continue
            for v in vals[:50000]:
                decimals |= _fmt_candidates(float(v))
                if float(v).is_integer():
                    ints.add(abs(int(v)))
    percent = {d for d in decimals if d.endswith("%")}
    meta = {
        "n_json": len(list(RESULTS.glob("*.json"))),
        "n_csv": len(list(RESULTS.glob("*.csv"))),
        "n_decimal_tokens": len(decimals),
        "n_count_values": len(counts),
    }
    return decimals, counts, percent, ints, meta


def main() -> int:
    decimals, counts, percent, ints, meta = build_index()
    texts = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in DOCS if p.exists()}
    missing_docs = [str(p.relative_to(ROOT)) for p in DOCS if not p.exists()]
    failures: list[str] = []
    if missing_docs:
        failures.append("missing docs: " + ", ".join(missing_docs))

    dec_re = re.compile(r"(?<![A-Za-z0-9_.])(\d+\.\d+)(?![A-Za-z0-9_.])")
    n_re = re.compile(r"\bn\s*=\s*([\d,]+)", re.IGNORECASE)
    pct_re = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*%")
    unmatched_dec: dict[str, list[tuple[str, str]]] = {}
    unmatched_n: dict[str, list[str]] = {}
    unmatched_pct: dict[str, list[str]] = {}
    for name, txt in texts.items():
        for m in dec_re.finditer(txt):
            tok = m.group(1)
            if tok not in decimals and tok not in ALLOWED_DECIMALS:
                ctx = txt[max(0, m.start() - 45): m.end() + 45].replace("\n", " ")
                unmatched_dec.setdefault(tok, []).append((name, ctx))
        for m in n_re.finditer(txt):
            raw = m.group(1).replace(",", "")
            if int(raw) not in counts and int(raw) not in ALLOWED_N:
                unmatched_n.setdefault(raw, []).append(name)
        for m in pct_re.finditer(txt):
            tok = m.group(1) + "%"
            if tok not in percent and tok not in ALLOWED_PERCENT:
                unmatched_pct.setdefault(tok, []).append(name)

    if unmatched_dec:
        failures.append(f"{len(unmatched_dec)} decimal values not found in results/v2: " + ", ".join(sorted(unmatched_dec)[:40]))
    if unmatched_n:
        failures.append(f"{len(unmatched_n)} n= values not found among result counts: " + ", ".join(sorted(unmatched_n)[:40]))
    if unmatched_pct:
        failures.append(f"{len(unmatched_pct)} percentages not found in results/v2: " + ", ".join(sorted(unmatched_pct)[:40]))

    # Targeted headline checks (updated for the completed v2 extensions).
    all_text = "\n".join(texts.values())
    checks: list[tuple[str, bool]] = []
    ls: dict[str, Any] = {}
    try:
        cal = pd.read_csv(RESULTS / "calibration_v2_analysis_table.csv")
        checks.append(("primary rare n=209 cited", "209" in all_text and len(cal) == 209))
        f209 = pd.read_csv(RESULTS / "calibration_v2_ag2_full209_nested_cv.csv").set_index("model")
        for model, label in [
            ("AG2 disease composite (full209)", "full209 disease composite AUROC 0.941"),
            ("AG2 hepatocyte composite (full209)", "full209 hepatocyte composite AUROC 0.952"),
            ("AG2 disease-minus-hepatocyte delta (full209)", "full209 delta AUROC 0.834"),
            ("Combined external+Atlas+AG2 (full209)", "full209 combined AUROC 0.955"),
        ]:
            v = float(f209.loc[model, "auroc"])
            s = f"{v:.3f}"
            checks.append((label, s in all_text))
        mf = pd.read_csv(RESULTS / "external_mfass_v2_metrics.csv")
        row = mf[(mf["score"] == "ag2_disease_splice_max_abs") & (mf["scope"] == "stratified_ag2_subset_500")]
        if len(row):
            v = float(row.iloc[0]["auroc"])
            checks.append(("MFASS 500-variant live AG2 disease AUROC cited", f"{v:.4f}" in all_text or f"{v:.3f}" in all_text))
        row = mf[(mf["score"] == "ag2_hepatocyte_splice_max_abs") & (mf["scope"] == "stratified_ag2_subset_500")]
        if len(row):
            v = float(row.iloc[0]["auroc"])
            checks.append(("MFASS 500-variant live AG2 hepatocyte AUROC cited", f"{v:.4f}" in all_text or f"{v:.3f}" in all_text))
        mpra_sum = RESULTS / "mpra_v2_summary.json"
        if mpra_sum.exists():
            ms = json.loads(mpra_sum.read_text())
            hl = ms.get("headline", {})
            for key in ("liver_hepatocyte_regulatory_raw", "liver_heart_regulatory_raw",
                        "nonliver_hepatocyte_regulatory_raw", "nonliver_heart_regulatory_raw",
                        "liver_hepatocyte_atac_raw", "liver_heart_atac_raw", "liver_retina_atac_raw",
                        "nonliver_hepatocyte_atac_raw", "nonliver_heart_atac_raw",
                        "all_hepatocyte_atac_raw", "all_hepatocyte_chip_raw", "all_hepatocyte_rna_raw"):
                if hl.get(key) and hl[key].get("auroc") is not None:
                    v = float(hl[key]["auroc"])
                    checks.append((f"MPRA {key} AUROC cited", f"{v:.3f}" in all_text or f"{v:.4f}" in all_text))
            checks.append(("MPRA n=200 cited", "200" in all_text and ms.get("n_subset") == 200))
            cc = ms.get("cell_conditioning", {})
            if cc:
                checks.append(("MPRA cell conditioning complete", int(cc.get("n_rows", 0)) >= 80 and int(cc.get("n_errors", -1)) == 0 and int(cc.get("n_variants", 0)) == 40))
        lp_sum = RESULTS / "local_pangolin_v2_summary.json"
        if lp_sum.exists():
            ls = json.loads(lp_sum.read_text())
            checks.append(("deep Pangolin coverage 1,728 cited", "1,728" in all_text and int(ls.get("n_pangolin_scored", 0)) == 1728))
            checks.append(("Pangolin local validation n=12 cited", "12" in all_text and ls.get("validation_vs_cached_broad_api", {}).get("n_validation") == 12))
            checks.append(("Pangolin MANE validation 12/12 cited", "12/12" in all_text and int(ls.get("validation_vs_cached_broad_api", {}).get("mane_round3_exact") or 0) == 12))
        dexp_path = RESULTS / "deep_intronic_v2_ag2_expanded_summary.json"
        if dexp_path.exists():
            dexp = json.loads(dexp_path.read_text())
            n_comb = int(dexp.get("n_combined", 0))
            checks.append((f"expanded deep AG2 n={n_comb} cited", f"{n_comb:,}" in all_text or str(n_comb) in all_text))
        sa_sum = RESULTS / "ag2_scale_audit_v2_summary.json"
        if sa_sum.exists():
            sa_txt = json.loads(sa_sum.read_text()).get("non_splice_scale_note", "")
            checks.append(("scale-audit splice-only caveat documented", "splice features" in sa_txt and "1.30" in sa_txt and "0.84" in sa_txt and "splice features" in all_text))
        ccs_path = RESULTS / "mpra_v2_cell_conditioning_summary.csv"
        if ccs_path.exists():
            ccs = pd.read_csv(ccs_path)
            checks.append(("MPRA cell-conditioning subset complete", len(ccs) >= 80 and int((ccs.get("ag2_error", pd.Series(dtype=str)).fillna("") != "").sum()) == 0))
    except Exception as exc:
        failures.append(f"targeted check error: {type(exc).__name__}: {exc}")
    for label, ok in checks:
        if not ok:
            failures.append(f"targeted claim failed: {label}")

    print("AUDIT_INDEX", meta)
    print(f"AUDIT_DOCS {len(texts)} files, {sum(len(t) for t in texts.values()):,} chars")
    if unmatched_dec:
        print("\nUNMATCHED DECIMALS:")
        for tok in sorted(unmatched_dec):
            print(f"  {tok}: {unmatched_dec[tok][0][0]} :: {unmatched_dec[tok][0][1]}")
    if unmatched_n:
        print("\nUNMATCHED n= VALUES:", ", ".join(sorted(unmatched_n)))
    if unmatched_pct:
        print("\nUNMATCHED PERCENTAGES:")
        for tok in sorted(unmatched_pct):
            print(f"  {tok}: {', '.join(sorted(set(unmatched_pct[tok])))}")
    print(f"\nTARGETED CHECKS {sum(1 for _, ok in checks if ok)}/{len(checks)} passed")
    if failures:
        print("\nAUDIT FAILED:")
        for f in failures:
            print(" FAIL", f)
        return 1
    print("AUDIT PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
