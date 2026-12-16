"""Mechanistic splicing analysis for v2 using cached and live AG2 tracks.

- Exon-level PSI reconstruction from live predict_variant SPLICE_JUNCTIONS for the
  20 v1.0.1 shortlisted VUS (disease condition).
- Deep-intronic hypothesis test using cached v1 calibration tidy outputs.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common_v2 import (
    DISEASE_CONDITIONS, ROOT, V1_DATA, V2_CACHE, V2_RESULTS, api_key_present,
    get_api_key, load_json, save_csv, save_json, slug,
)
from .transcripts_v2 import classify_variant, fetch_transcript_models

TRACK_DIR = V2_CACHE / "ag2_tracks"
TRACK_DIR.mkdir(parents=True, exist_ok=True)
V1_AG2 = ROOT.parent / "cache" / "ag2"


def _junction_map(jd: Any) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    if jd is None:
        return out
    vals = np.asarray(jd.values, dtype=float)
    if vals.ndim == 1:
        vals = vals[:, None]
    with np.errstate(all="ignore"):
        agg = np.nanmean(vals, axis=1)
    for i, j in enumerate(jd.junctions):
        s, e = int(j.start), int(j.end)
        key = (min(s, e), max(s, e))
        out[key] = float(agg[i]) if np.isfinite(agg[i]) else 0.0
    return out


def _fetch_one(client: Any, rec: dict[str, Any], force: bool = False) -> dict[str, Any]:
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, dna_output
    key = slug(rec["chrom"], int(rec["pos"]), rec["ref"], rec["alt"])
    p = TRACK_DIR / f"{key}.json"
    cached = load_json(p)
    if cached is not None and not force:
        return cached
    v = genome.Variant(chromosome=rec["chrom"], position=int(rec["pos"]), reference_bases=rec["ref"], alternate_bases=rec["alt"])
    interval = v.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
    out = client.predict_variant(
        interval=interval, variant=v,
        requested_outputs=[dna_output.OutputType.SPLICE_JUNCTIONS],
        condition=rec["condition"],
    )
    ref_j = _junction_map(out.reference.splice_junctions)
    alt_j = _junction_map(out.alternate.splice_junctions)
    meta = {
        "variant_id": rec.get("variant_id", ""), "gene": rec["gene"], "domain_id": rec.get("domain_id", ""),
        "chrom": rec["chrom"], "pos": int(rec["pos"]), "ref": rec["ref"], "alt": rec["alt"],
        "condition": rec["condition"], "condition_label": rec["condition_label"],
        "ref_junctions": {f"{k[0]}:{k[1]}": v for k, v in ref_j.items()},
        "alt_junctions": {f"{k[0]}:{k[1]}": v for k, v in alt_j.items()},
        "n_ref_junctions": len(ref_j), "n_alt_junctions": len(alt_j),
    }
    save_json(p, meta)
    return meta


def _pair_key(a: dict[str, Any], b: dict[str, Any], strand: int) -> tuple[int, int]:
    # AlphaGenome splice-junction coordinates use the last exonic base on the
    # donor side and the last intronic base on the acceptor side for + strand
    # (the mirrored convention holds on - strand).
    donor = int(a["end"]) if strand > 0 else int(a["start"]) - 1
    acceptor = int(b["start"]) - 1 if strand > 0 else int(b["end"])
    return (min(donor, acceptor), max(donor, acceptor))


def reconstruct_exon_psi(meta: dict[str, Any], model: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ref = {tuple(map(int, k.split(":"))): float(v) for k, v in meta["ref_junctions"].items()}
    alt = {tuple(map(int, k.split(":"))): float(v) for k, v in meta["alt_junctions"].items()}
    allkeys = set(ref) | set(alt)
    strand = model["strand"]
    exons = model["exons"]
    canonical_pairs = set()
    for i in range(len(exons) - 1):
        canonical_pairs.add(_pair_key(exons[i], exons[i + 1], strand))
    psi_rows = []
    for k in range(1, len(exons) - 1):
        e = exons[k]
        j_up = _pair_key(exons[k - 1], exons[k], strand)
        j_dn = _pair_key(exons[k], exons[k + 1], strand)
        j_skip = _pair_key(exons[k - 1], exons[k + 1], strand)
        def psi(jm):
            inc = (jm.get(j_up, 0.0) + jm.get(j_dn, 0.0)) / 2.0
            skip = jm.get(j_skip, 0.0)
            denom = inc + skip
            return inc / denom if denom > 1e-9 else np.nan, inc, skip
        r_psi, r_inc, r_skip = psi(ref)
        a_psi, a_inc, a_skip = psi(alt)
        delta = a_psi - r_psi if np.isfinite(r_psi) and np.isfinite(a_psi) else np.nan
        coding_len = int(e.get("coding_length") or 0)
        frame = "noncoding_exon" if coding_len == 0 else ("in_frame_skip" if coding_len % 3 == 0 else "frameshift_skip_putative_NMD")
        if k == len(exons) - 2 and coding_len % 3 != 0:
            frame = "frameshift_skip_last_exon_possible_escape"
        psi_rows.append({
            "variant_id": meta["variant_id"], "gene": meta["gene"], "domain_id": meta.get("domain_id", ""),
            "condition": meta["condition"], "exon_number": e["exon_number"], "exon_start": e["start"], "exon_end": e["end"],
            "exon_length_bp": e["length"], "exon_coding_bp": coding_len, "frame_consequence_if_skipped": frame,
            "ref_psi": r_psi, "alt_psi": a_psi, "delta_psi": delta,
            "ref_inclusion_junctions": r_inc, "ref_skipping_junction": r_skip,
            "alt_inclusion_junctions": a_inc, "alt_skipping_junction": a_skip,
            "junction_up": f"{j_up[0]}:{j_up[1]}", "junction_down": f"{j_dn[0]}:{j_dn[1]}", "junction_skip": f"{j_skip[0]}:{j_skip[1]}",
        })
    jrows = []
    intr = model.get("introns") or []
    canonical_boundary_coords = set()
    for (s, e) in canonical_pairs:
        canonical_boundary_coords.add(s); canonical_boundary_coords.add(e)

    def locate(pos: int) -> str:
        if any(int(e["start"]) <= pos <= int(e["end"]) for e in exons):
            return "exon"
        if any(int(i["start"]) <= pos <= int(i["end"]) for i in intr):
            return "intron"
        return "outside"

    for key in allkeys:
        rv, av = ref.get(key, 0.0), alt.get(key, 0.0)
        delta = av - rv
        if abs(delta) < 1e-6 and max(abs(rv), abs(av)) < 1e-6:
            continue
        s, e = key
        if key in canonical_pairs:
            etype = "canonical_exon_junction"
        else:
            ls, le = locate(s), locate(e)
            both_intronic = ls == "intron" and le == "intron" and any(
                int(i["start"]) <= s <= int(i["end"]) and int(i["start"]) <= e <= int(i["end"]) for i in intr)
            one_intronic = (ls == "intron") != (le == "intron")
            has_boundary = (s in canonical_boundary_coords) or (e in canonical_boundary_coords)
            if both_intronic:
                etype = "cryptic_exon_or_pseudoexon"
            elif one_intronic and has_boundary:
                etype = "cryptic_splice_site_from_canonical_boundary"
            elif one_intronic:
                etype = "cryptic_splice_site"
            elif ls == "exon" and le == "exon" and has_boundary:
                etype = "cryptic_splice_site_exonic"
            elif ls == "exon" and le == "exon":
                etype = "exon_exon_noncanonical"
            else:
                etype = "other_noncanonical"
        # For cryptic exonic donor/acceptor, compute frame effect of exon truncation/extension.
        frame_effect = ""
        if etype in ("cryptic_splice_site_exonic", "cryptic_splice_site_from_canonical_boundary") and key not in canonical_pairs:
            # Find nearest exon boundary coordinate to the non-boundary endpoint.
            non_b = s if s not in canonical_boundary_coords else e
            for (cs, ce) in canonical_pairs:
                for bcoord in (cs, ce):
                    d = abs(non_b - bcoord)
                    if 0 < d <= 100 and (etype == "cryptic_splice_site_exonic" or d <= 100):
                        frame_effect = "in_frame" if d % 3 == 0 else "frameshift"
                        break
                if frame_effect:
                    break
        jrows.append({
            "variant_id": meta["variant_id"], "gene": meta["gene"], "junction_start": s, "junction_end": e,
            "ref_value": rv, "alt_value": av, "delta": delta, "abs_delta": abs(delta),
            "event_type": etype, "is_canonical_exon_junction": key in canonical_pairs,
            "cryptic_frame_effect": frame_effect,
        })
    jrows.sort(key=lambda x: x["abs_delta"], reverse=True)
    return psi_rows, jrows


def run_shortlist(workers: int = 4, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not api_key_present():
        raise RuntimeError("ALPHA_GENOME_API_KEY is required for live predict_variant.")
    from alphagenome.models.v2 import dna_client
    models = fetch_transcript_models()
    rows = []
    for did, folder in [("domain1", "domain1_cardiomyopathy"), ("domain2", "domain2_retinal_dystrophy")]:
        s = pd.read_csv(V1_DATA / folder / "vus_shortlist.csv")
        cond, label = DISEASE_CONDITIONS[did]
        for _, r in s.iterrows():
            rows.append({"variant_id": r["variant_id"], "gene": r["gene"], "domain_id": did,
                         "chrom": r["chrom"], "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"],
                         "condition": cond, "condition_label": label, "title": r.get("title", "")})
    client = dna_client.create(get_api_key(), timeout=180)
    metas = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one, client, rec, force): rec for rec in rows}
        for i, fut in enumerate(cf.as_completed(futs), start=1):
            rec = futs[fut]
            try:
                metas.append(fut.result())
            except Exception as exc:
                print(f"[mechanistic] {rec['variant_id']} failed: {exc}", flush=True)
            if i % 4 == 0 or i == len(futs):
                print(f"[mechanistic] tracks {i}/{len(futs)}", flush=True)
    psi_all, j_all = [], []
    for meta in metas:
        model = models.get(meta["gene"])
        if model is None:
            continue
        psi_rows, jrows = reconstruct_exon_psi(meta, model)
        # annotate top junction event per variant
        top_evt = jrows[0]["event_type"] if jrows else "none"
        max_abs_dpsi = max([abs(x["delta_psi"]) for x in psi_rows if pd.notna(x["delta_psi"])], default=np.nan)
        for row in psi_rows:
            row["top_junction_event"] = top_evt
        psi_all.extend(psi_rows)
        j_all.extend(jrows[:25])
    psi_df = pd.DataFrame(psi_all)
    j_df = pd.DataFrame(j_all)
    if not psi_df.empty:
        # Keep strongest exon with a finite delta-PSI per variant; otherwise keep
        # the exon nearest the variant by exon number 2 placeholder.
        psi_df["abs_dpsi"] = psi_df["delta_psi"].abs()
        best_rows = []
        for vid, sub in psi_df.groupby("variant_id"):
            valid = sub[sub["delta_psi"].notna()].sort_values("abs_dpsi", ascending=False)
            best_rows.append(valid.iloc[0] if len(valid) else sub.iloc[0])
        best = pd.DataFrame(best_rows).reset_index(drop=True)
        best.to_csv(V2_RESULTS / "mechanistic_shortlist_best_exon_psi.csv", index=False)
    psi_df.to_csv(V2_RESULTS / "mechanistic_shortlist_exon_psi_all.csv", index=False)
    j_df.to_csv(V2_RESULTS / "mechanistic_shortlist_junctions.csv", index=False)
    return psi_df, j_df


def deep_intronic_test() -> pd.DataFrame:
    """Compare cached v1 AG2 splice-junction deltas across variant classes."""
    models = fetch_transcript_models()
    rows = []
    for did, folder in [("domain1", "domain1_cardiomyopathy"), ("domain2", "domain2_retinal_dystrophy")]:
        cal = pd.read_csv(V1_DATA / folder / "calibration_variants.csv")
        for _, r in cal.iterrows():
            m = models.get(r["gene"])
            if m is None:
                continue
            ann = classify_variant(m, int(r["pos"]), int(r["pos"]))
            for cond, label in [DISEASE_CONDITIONS[did], ("CL:0000182", "hepatocyte")]:
                key = f"{r['chrom']}_{int(r['pos'])}_{r['ref']}_{r['alt']}"
                tp = ROOT.parent / "cache" / "ag2" / f"{key}__{cond.replace(':', '_')}.csv.gz"
                if not tp.exists():
                    continue
                tidy = pd.read_csv(tp)
                sj = tidy[(tidy.get("output_type") == "SPLICE_JUNCTIONS") & (tidy.get("gene_name").astype(str) == str(r["gene"]))]
                su = tidy[(tidy.get("output_type") == "SPLICE_SITE_USAGE") & (tidy.get("gene_name").astype(str) == str(r["gene"]))]
                rna = tidy[(tidy.get("variant_scorer", "").astype(str).str.contains("GeneMaskLFCScorer", na=False)) & (tidy.get("gene_name").astype(str) == str(r["gene"])) & (tidy.get("output_type") == "RNA_SEQ")]
                def mx(df):
                    if df.empty:
                        return None, None, None
                    vals = pd.to_numeric(df["raw_score"], errors="coerce")
                    if vals.notna().sum() == 0:
                        return None, None, None
                    idx = vals.abs().idxmax()
                    row = df.loc[idx]
                    js = row.get("junction_Start"); je = row.get("junction_End")
                    return float(vals.loc[idx]), (None if pd.isna(js) else int(js)), (None if pd.isna(je) else int(je))
                sj_max, js, je = mx(sj)
                su_max, _, _ = mx(su)
                rna_max, _, _ = mx(rna)
                rows.append({
                    "domain_id": did, "gene": r["gene"], "clinvar_class": r["clinvar_class"],
                    "title": r.get("title", ""), "variant_id": r["variant_id"], "condition_label": label,
                    "mechanistic_class": ann["mechanistic_class"], "distance_to_splice": ann.get("distance_to_splice"),
                    "deep_gt50": ann.get("deep_gt50"),
                    "splice_junction_max_abs": None if sj_max is None else abs(sj_max),
                    "splice_junction_signed": sj_max, "junction_start": js, "junction_end": je,
                    "splice_usage_max_abs": None if su_max is None else abs(su_max),
                    "rna_lfc_abs": None if rna_max is None else abs(rna_max),
                })
    df = pd.DataFrame(rows)
    df.to_csv(V2_RESULTS / "deep_intronic_hypothesis_test.csv", index=False)
    if not df.empty:
        summary = df.groupby(["mechanistic_class", "clinvar_class", "condition_label"]).agg(
            n=("splice_junction_max_abs", "count"),
            sj_median=("splice_junction_max_abs", "median"),
            sj_mean=("splice_junction_max_abs", "mean"),
            sj_max=("splice_junction_max_abs", "max"),
            usage_median=("splice_usage_max_abs", "median"),
        ).reset_index()
        summary.to_csv(V2_RESULTS / "deep_intronic_hypothesis_summary.csv", index=False)
    return df


if __name__ == "__main__":
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "tracks"):
        run_shortlist(workers=4)
    if what in ("all", "deep"):
        deep_intronic_test()
        print("deep intronic test done")
