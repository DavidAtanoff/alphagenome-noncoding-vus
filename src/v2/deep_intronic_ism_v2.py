"""Wider (21 bp) and cell-conditioned AlphaGenome ISM for top deep-intronic variants.

The module takes the highest-priority deep-intronic P/LP candidates and a
matched B/LB control from deep_intronic_v2_ism_candidates.csv, then runs:
  * 21 bp ISM in the disease condition and hepatocyte control using
    SPLICE_SITE_USAGE, SPLICE_JUNCTIONS, and RNA_SEQ scorers;
  * 21 bp cell-conditioned ISM with the prepared heart cardiomyocyte and
    retina photoreceptor reference subsets using SC_GENE_EXPRESSION_DENOISED.

Run: python -m src.v2.deep_intronic_ism_v2 --run --n-plp 3 --n-blb 1 --workers 2
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    CONTROL_CONDITION, DISEASE_CONDITIONS, V2_CACHE, V2_RESULTS,
    api_key_present, get_api_key, load_json, save_csv, save_json,
)

ISM_DIR = V2_CACHE / "ag2_ism_deep"
ISM_DIR.mkdir(parents=True, exist_ok=True)
SCORER_KEYS = ["SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "RNA_SEQ"]
CELL_SCORER_KEYS = ["SC_GENE_EXPRESSION_DENOISED"]
WINDOW_HALF = 10  # 21 bp total


def _cond_slug(condition: str) -> str:
    return condition.replace(":", "_").replace("/", "_")


def _parse_variant(vid: str) -> tuple[str, int, str, str] | None:
    m = re.match(r"^(chr[^:]+):(\d+):([ACGT]+)>([ACGT]+)$", str(vid).strip())
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3), m.group(4)


def _summarize_standard(tidy: pd.DataFrame, gene: str, candidate_id: str,
                        candidate_pos: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if tidy.empty:
        return rows
    df = tidy.copy()
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")
    df["variant_id"] = df.get("variant_id", "").astype(str)
    df["gene_name"] = df.get("gene_name", "").astype(str)
    df["output_type"] = df.get("output_type", "").astype(str)
    for vid, sub in df.groupby("variant_id", dropna=False):
        parsed = _parse_variant(str(vid))
        if parsed is None:
            continue
        chrom, pos, ref, alt = parsed
        g = sub[sub["gene_name"].str.upper() == gene.upper()]
        rec: dict[str, Any] = {
            "candidate_id": candidate_id, "candidate_pos": int(candidate_pos),
            "ism_variant_id": str(vid), "ism_chrom": chrom, "ism_pos": int(pos),
            "ism_ref": ref, "ism_alt": alt, "position_offset": int(pos) - int(candidate_pos),
            "is_candidate": bool(str(vid) == str(candidate_id)),
            "n_rows": int(len(sub)), "n_target_gene_rows": int(len(g)),
        }
        for out_type, prefix in [
            ("SPLICE_SITE_USAGE", "splice_site_usage"),
            ("SPLICE_JUNCTIONS", "splice_junctions"),
            ("RNA_SEQ", "rna_seq"),
        ]:
            s = g.loc[g["output_type"] == out_type, "raw_score"].dropna()
            rec[f"target_max_abs_{prefix}"] = float(s.abs().max()) if len(s) else None
            if len(s):
                idx = s.abs().idxmax()
                rec[f"target_signed_{prefix}"] = float(s.loc[idx])
        vals = [v for k, v in rec.items() if k.startswith("target_max_abs_") and v is not None]
        rec["target_max_abs_any"] = max(vals) if vals else None
        av = sub["raw_score"].dropna()
        rec["all_gene_max_abs_any"] = float(av.abs().max()) if len(av) else None
        rows.append(rec)
    return rows


def _summarize_cell(tidy: pd.DataFrame, gene: str, candidate_id: str,
                    candidate_pos: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if tidy.empty:
        return rows
    df = tidy.copy()
    df["raw_score"] = pd.to_numeric(df.get("raw_score"), errors="coerce")
    df["variant_id"] = df.get("variant_id", "").astype(str)
    df["gene_name"] = df.get("gene_name", "").astype(str)
    for vid, sub in df.groupby("variant_id", dropna=False):
        parsed = _parse_variant(str(vid))
        if parsed is None:
            continue
        chrom, pos, ref, alt = parsed
        g = sub[sub["gene_name"].str.upper() == gene.upper()]
        rec: dict[str, Any] = {
            "candidate_id": candidate_id, "candidate_pos": int(candidate_pos),
            "ism_variant_id": str(vid), "ism_chrom": chrom, "ism_pos": int(pos),
            "ism_ref": ref, "ism_alt": alt, "position_offset": int(pos) - int(candidate_pos),
            "is_candidate": bool(str(vid) == str(candidate_id)),
            "n_rows": int(len(sub)), "n_target_gene_rows": int(len(g)),
        }
        s = g["raw_score"].dropna()
        rec["target_max_abs_lfc"] = float(s.abs().max()) if len(s) else None
        if len(s):
            idx = s.abs().idxmax()
            rec["target_signed_lfc"] = float(s.loc[idx])
        av = sub["raw_score"].dropna()
        rec["all_gene_max_abs_lfc"] = float(av.abs().max()) if len(av) else None
        rows.append(rec)
    return rows


def _score_one(client: Any, rec: dict[str, Any], mode: str, condition: str,
               label: str, cell_adata: Any | None = None, force: bool = False) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, variant_scorers

    candidate_id = str(rec.get("variant_id") or rec.get("variant_id_vcf") or "")
    parsed = _parse_variant(candidate_id)
    if parsed is None:
        return {"candidate_id": candidate_id, "mode": mode, "condition": condition,
                "error": "bad_variant_id", "variant_rows": [], "summary": {}}
    chrom, pos, ref, alt = parsed
    gene = str(rec.get("gene", ""))
    key = f"{chrom.replace('chr', '')}_{pos}_{ref}_{alt}"
    stem = f"{key}__{mode}__{_cond_slug(condition)}"
    spath = ISM_DIR / f"{stem}.summary.json"
    tpath = ISM_DIR / f"{stem}.csv.gz"
    cached = load_json(spath)
    if cached is not None and not force:
        return cached
    out: dict[str, Any] = {
        "candidate_id": candidate_id, "candidate_key": key, "gene": gene,
        "chrom": chrom, "pos": int(pos), "ref": ref, "alt": alt,
        "mode": mode, "condition": condition, "condition_label": label,
        "cohort_role": rec.get("cohort_role", ""),
        "match_pair_id": rec.get("match_pair_id", ""),
        "error": "", "ism_interval_width": 2 * WINDOW_HALF + 1,
        "variant_rows": [], "summary": {},
    }
    last_exc = None
    for attempt in range(3):
        try:
            v = genome.Variant(chromosome=chrom, position=int(pos),
                               reference_bases=ref, alternate_bases=alt)
            interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
            core = v.reference_interval
            ism_interval = genome.Interval(core.chromosome, core.start - WINDOW_HALF, core.end + WINDOW_HALF)
            if mode == "wider_splicing":
                scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in SCORER_KEYS]
                scores = client.score_ism_variants(
                    interval=interval, ism_interval=ism_interval, condition=condition,
                    variant_scorers=scorers, progress_bar=False, max_workers=1,
                )
            else:
                scorers = [variant_scorers.RECOMMENDED_VARIANT_SCORERS[k] for k in CELL_SCORER_KEYS]
                scores = client.score_ism_variants(
                    interval=interval, ism_interval=ism_interval,
                    variant_scorers=scorers, cell_conditioning=cell_adata,
                    cell_condition_name=condition, progress_bar=False, max_workers=1,
                )
            frames = []
            for group in scores:
                if not group:
                    continue
                tidy = variant_scorers.tidy_scores(group)
                if tidy is not None and not tidy.empty:
                    tidy["ism_candidate_id"] = candidate_id
                    frames.append(tidy)
            tidy_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            if not tidy_all.empty:
                tidy_all["variant_id"] = tidy_all["variant_id"].astype(str)
                tidy_all.to_csv(tpath, index=False, compression="gzip")
            if mode == "wider_splicing":
                rows = _summarize_standard(tidy_all, gene, candidate_id, int(pos))
                metrics = ["target_max_abs_splice_site_usage", "target_max_abs_splice_junctions",
                           "target_max_abs_rna_seq", "target_max_abs_any", "all_gene_max_abs_any"]
            else:
                rows = _summarize_cell(tidy_all, gene, candidate_id, int(pos))
                metrics = ["target_max_abs_lfc", "all_gene_max_abs_lfc"]
            out["variant_rows"] = rows
            cand_row = next((r for r in rows if r.get("is_candidate")), None)
            summary: dict[str, Any] = {
                "n_ism_variants": int(len(rows)), "n_tidy_rows": int(len(tidy_all)),
            }
            for metric in metrics:
                vals = [r.get(metric) for r in rows if r.get(metric) is not None]
                cval = cand_row.get(metric) if cand_row else None
                lval = max(vals) if vals else None
                summary[f"candidate_{metric}"] = cval
                summary[f"window_max_{metric}"] = lval
                summary[f"candidate_is_local_max_{metric}"] = bool(
                    cval is not None and lval is not None and cval >= lval - 1e-12 and cval > 0)
                summary[f"candidate_percentile_{metric}"] = (
                    float(np.mean([v <= cval for v in vals])) if (cval is not None and vals) else None)
            out["summary"] = summary
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(4.0 * (attempt + 1))
    if last_exc is not None:
        out["error"] = f"{type(last_exc).__name__}: {last_exc}"[:300]
    save_json(spath, out)
    return out


def _select_candidates(n_plp: int, n_blb: int) -> pd.DataFrame:
    path = V2_RESULTS / "deep_intronic_v2_ism_candidates.csv"
    if not path.exists():
        raise FileNotFoundError("Run deep_intronic_v2 --analyze first.")
    cand = pd.read_csv(path, low_memory=False)
    plp = cand[cand["cohort_role"] == "deep_PLP"].head(n_plp)
    blb = cand[cand["cohort_role"] == "deep_BLB_control"].head(n_blb)
    chosen = pd.concat([plp, blb], ignore_index=True)
    if len(chosen) < n_plp + n_blb:
        extra = cand[~cand["variant_id"].isin(set(chosen["variant_id"]))].head(n_plp + n_blb - len(chosen))
        chosen = pd.concat([chosen, extra], ignore_index=True)
    return chosen.drop_duplicates("variant_id").reset_index(drop=True)


def run(n_plp: int = 3, n_blb: int = 1, workers: int = 2, force: bool = False,
        skip_cell: bool = False) -> None:
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live AlphaGenome ISM.")
    from alphagenome.models.v2 import dna_client
    from .cell_conditioning_v2 import _load_condition

    chosen = _select_candidates(n_plp, n_blb)
    save_csv(V2_RESULTS / "deep_intronic_v2_ism_selected.csv", chosen)
    client = dna_client.create(get_api_key(), timeout=240)
    tasks: list[tuple[dict[str, Any], str, str, str, Any]] = []
    for rec in chosen.to_dict("records"):
        gene = str(rec.get("gene", ""))
        did = str(rec.get("domain_id", ""))
        if did not in DISEASE_CONDITIONS:
            did = "domain1" if gene in {"MYBPC3", "MYH7", "LMNA", "SCN5A", "KCNQ1", "KCNH2", "RYR2", "PKP2"} else "domain2"
        dcond, dlabel = DISEASE_CONDITIONS[did]
        tasks.append((rec, "wider_splicing", dcond, dlabel, None))
        tasks.append((rec, "wider_splicing", CONTROL_CONDITION[0], CONTROL_CONDITION[1], None))
        if not skip_cell:
            for cell_cond in ["heart_cardiomyocyte", "retina_photoreceptor"]:
                # Load inside the worker below for memory safety; sentinel here.
                tasks.append((rec, "cell_conditioned", cell_cond, cell_cond, None))

    def run_task(task):
        rec, mode, cond, label, _ = task
        adata = _load_condition(cond) if mode == "cell_conditioned" else None
        return _score_one(client, rec, mode, cond, label, cell_adata=adata, force=force)

    results: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_task, t): t for t in tasks}
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            t = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {"candidate_id": t[0].get("variant_id", ""), "gene": t[0].get("gene", ""),
                       "mode": t[1], "condition": t[2], "error": f"{type(exc).__name__}: {exc}"[:300],
                       "variant_rows": [], "summary": {}}
            results.append(res)
            print(f"[deep_ism] {i}/{len(tasks)} {res.get('candidate_id')} {t[1]} {t[2]} "
                  f"rows={len(res.get('variant_rows', []))} err={str(res.get('error',''))[:60]}", flush=True)

    variant_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for res in results:
        base = {k: res.get(k) for k in ["candidate_id", "candidate_key", "gene", "chrom", "pos", "ref", "alt",
                                        "cohort_role", "match_pair_id", "mode", "condition", "condition_label", "error"]}
        for vr in res.get("variant_rows", []):
            variant_rows.append({**base, **vr})
        summary_rows.append({**base, **res.get("summary", {})})
    sum_df = pd.DataFrame(summary_rows)
    var_df = pd.DataFrame(variant_rows)
    # Separate wider and cell outputs.
    for mode, stem in [("wider_splicing", "deep_intronic_v2_wider_ism"), ("cell_conditioned", "deep_intronic_v2_cell_ism")]:
        s = sum_df[sum_df["mode"] == mode].copy()
        v = var_df[var_df["mode"] == mode].copy() if len(var_df) else pd.DataFrame()
        if len(s):
            save_csv(V2_RESULTS / f"{stem}_summary.csv", s)
        if len(v):
            save_csv(V2_RESULTS / f"{stem}_variants.csv", v)

    # Merge external predictor values for the selected candidates into a compact comparison table.
    ext_path = V2_RESULTS / "deep_intronic_v2_external.csv"
    comp_rows = []
    if ext_path.exists():
        ext = pd.read_csv(ext_path, low_memory=False)
        for _, r in chosen.iterrows():
            key = (
                str(r["chrom"]).replace("chr", "") + "_" + str(int(r["pos"])) + "_" + str(r["ref"]) + "_" + str(r["alt"])
            )
            er = ext[(ext["chrom"].astype(str).str.replace("chr", "", regex=False) == str(r["chrom"]).replace("chr", ""))
                     & (pd.to_numeric(ext["pos"], errors="coerce").astype("Int64") == int(r["pos"]))
                     & (ext["ref"].astype(str) == str(r["ref"])) & (ext["alt"].astype(str) == str(r["alt"]))]
            e = er.iloc[0] if len(er) else {}
            row = {
                "variant_id": r.get("variant_id"), "gene": r.get("gene"), "cohort_role": r.get("cohort_role"),
                "title": r.get("title", ""), "distance_to_splice": r.get("distance_to_splice"),
                "spliceai_max": e.get("spliceai_max") if len(er) else None,
                "pangolin_max": e.get("pangolin_max") if len(er) else None,
                "atlas_splice_junctions_gene_max_abs": e.get("atlas_splice_junctions_gene_max_abs") if len(er) else None,
                "atlas_splice_site_usage_gene_max_abs": e.get("atlas_splice_site_usage_gene_max_abs") if len(er) else None,
            }
            w = sum_df[(sum_df["candidate_id"] == r.get("variant_id")) & (sum_df["mode"] == "wider_splicing")]
            if len(w):
                # Disease row vs hepatocyte row; take max candidate target any and disease-specific value.
                row["wider_ism_disease_candidate_target_max_abs_any"] = w.loc[
                    w["condition"] != "CL:0000182", "candidate_target_max_abs_any"
                ].max()
                row["wider_ism_hepatocyte_candidate_target_max_abs_any"] = w.loc[
                    w["condition"] == "CL:0000182", "candidate_target_max_abs_any"
                ].max()
            c = sum_df[(sum_df["candidate_id"] == r.get("variant_id")) & (sum_df["mode"] == "cell_conditioned")]
            if len(c):
                row["cell_ism_heart_candidate_target_max_abs_lfc"] = c.loc[
                    c["condition"] == "heart_cardiomyocyte", "candidate_target_max_abs_lfc"
                ].max()
                row["cell_ism_retina_candidate_target_max_abs_lfc"] = c.loc[
                    c["condition"] == "retina_photoreceptor", "candidate_target_max_abs_lfc"
                ].max()
            comp_rows.append(row)
    if comp_rows:
        save_csv(V2_RESULTS / "deep_intronic_v2_ism_comparison.csv", pd.DataFrame(comp_rows))

    n_err = int((sum_df.get("error", pd.Series(dtype=str)).fillna("") != "").sum())
    meta = {
        "n_candidates": int(len(chosen)),
        "n_plp": int((chosen["cohort_role"] == "deep_PLP").sum()),
        "n_blb": int((chosen["cohort_role"] == "deep_BLB_control").sum()),
        "window_half_bp": WINDOW_HALF,
        "window_bp": 2 * WINDOW_HALF + 1,
        "n_summary_rows": int(len(sum_df)),
        "n_error_rows": n_err,
        "n_wider_variant_rows": int((var_df["mode"] == "wider_splicing").sum()) if len(var_df) else 0,
        "n_cell_variant_rows": int((var_df["mode"] == "cell_conditioned").sum()) if len(var_df) else 0,
        "conditions": sorted(set(sum_df["condition"].dropna().astype(str))) if len(sum_df) else [],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "21 bp windows centered on top-priority deep-intronic P/LP variants plus a matched rare B/LB control.",
            "Wider splicing ISM uses disease (heart/retina) and hepatocyte conditions with SPLICE_SITE_USAGE, SPLICE_JUNCTIONS, RNA_SEQ.",
            "Cell-conditioned ISM uses SC_GENE_EXPRESSION_DENOISED with heart cardiomyocyte and retina photoreceptor references; this is exploratory and not experimental validation.",
            "External SpliceAI, Pangolin, and Atlas values are included side by side for the selected candidates.",
        ],
    }
    save_json(V2_RESULTS / "deep_intronic_v2_ism_summary.json", meta)
    print(meta, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--n-plp", type=int, default=3)
    ap.add_argument("--n-blb", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-cell", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.run:
        run(n_plp=args.n_plp, n_blb=args.n_blb, workers=args.workers, force=args.force,
            skip_cell=args.skip_cell)


if __name__ == "__main__":
    main()
