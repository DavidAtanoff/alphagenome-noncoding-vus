"""Fetch MANE/canonical transcript models and classify non-coding variants."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from .common_v2 import GENES, MANE_REFSEQ, V2_CACHE, V2_RESULTS, load_json, request_json, save_csv, save_json, throttle

ENSEMBL_DIR = V2_CACHE / "ensembl"


def fetch_transcript_models(force: bool = False) -> dict[str, Any]:
    models: dict[str, Any] = {}
    out_path = ENSEMBL_DIR / "transcript_models.json"
    cached = load_json(out_path)
    if cached is not None and not force:
        return cached
    for gene, meta in GENES.items():
        ens = meta["ensembl"]
        gpath = ENSEMBL_DIR / f"gene_{gene}.json"
        throttle("ensembl", 0.12)
        try:
            gene_data, _ = request_json(
                "GET", f"https://rest.ensembl.org/lookup/id/{ens}",
                params={"expand": 1, "content-type": "application/json"},
                cache_path=gpath, timeout=60,
                validate=lambda d: isinstance(d, dict) and "Transcript" in d,
            )
        except Exception as exc:
            print(f"[transcripts] {gene} gene lookup failed: {exc}", flush=True)
            continue
        transcripts = gene_data.get("Transcript") or []
        canonical_id = gene_data.get("canonical_transcript", "").split(".")[0]
        chosen = next((t for t in transcripts if str(t.get("id")) == canonical_id), None)
        if chosen is None:
            chosen = next((t for t in transcripts if t.get("is_canonical")), None)
        if chosen is None and transcripts:
            chosen = transcripts[0]
        if chosen is None:
            continue
        tx_id = chosen.get("id")
        tpath = ENSEMBL_DIR / f"transcript_{gene}_{tx_id}.json"
        throttle("ensembl", 0.12)
        try:
            tx_data, _ = request_json(
                "GET", f"https://rest.ensembl.org/lookup/id/{tx_id}",
                params={"expand": 1, "content-type": "application/json"},
                cache_path=tpath, timeout=60,
                validate=lambda d: isinstance(d, dict) and "Exon" in d,
            )
        except Exception as exc:
            print(f"[transcripts] {gene} transcript lookup failed: {exc}", flush=True)
            continue
        exons = tx_data.get("Exon") or chosen.get("Exon") or []
        if not exons:
            continue
        strand = int(tx_data.get("strand", chosen.get("strand", 1)))
        chrom = "chr" + str(tx_data.get("seq_region_name", gene_data.get("seq_region_name", ""))).replace("chr", "")
        exons_sorted = sorted(exons, key=lambda e: int(e["start"]), reverse=(strand < 0))
        trans = tx_data.get("Translation") or chosen.get("Translation") or {}
        cds_start = int(trans["start"]) if trans.get("start") else None
        cds_end = int(trans["end"]) if trans.get("end") else None
        exon_rows = []
        for i, e in enumerate(exons_sorted, start=1):
            es, ee = int(e["start"]), int(e["end"])
            cs = ce = None
            c_len = 0
            if cds_start is not None and cds_end is not None:
                cs, ce = max(es, cds_start), min(ee, cds_end)
                if cs <= ce:
                    c_len = ce - cs + 1
            exon_rows.append({
                "exon_number": i, "exon_id": e.get("id", ""), "start": es, "end": ee,
                "length": ee - es + 1, "coding_start": cs, "coding_end": ce,
                "coding_length": c_len, "is_coding": c_len > 0,
                "phase": e.get("phase"), "end_phase": e.get("end_phase"),
            })
        tss = exon_rows[0]["start"] if strand > 0 else exon_rows[0]["end"]
        model = {
            "gene": gene, "ensembl_id": ens, "domain": meta["domain"], "domain_id": meta["domain_id"],
            "chrom": chrom, "strand": strand, "transcript_id": tx_id,
            "transcript_name": chosen.get("display_name", tx_id),
            "mane_refseq_expected": MANE_REFSEQ.get(gene, ""),
            "tx_start": int(tx_data.get("start", min(e["start"] for e in exon_rows))),
            "tx_end": int(tx_data.get("end", max(e["end"] for e in exon_rows))),
            "tss": tss, "cds_start": cds_start, "cds_end": cds_end,
            "exons": exon_rows,
            "introns": [],
        }
        # Introns in transcript order (between exon i and i+1).
        for i in range(len(exon_rows) - 1):
            e1, e2 = exon_rows[i], exon_rows[i + 1]
            if strand > 0:
                istart, iend = e1["end"] + 1, e2["start"] - 1
                donor_boundary, acceptor_boundary = e1["end"], e2["start"]
            else:
                istart, iend = e2["end"] + 1, e1["start"] - 1
                donor_boundary, acceptor_boundary = e1["start"], e2["end"]
            if istart <= iend:
                model["introns"].append({
                    "intron_number": i + 1, "start": istart, "end": iend,
                    "donor_boundary": donor_boundary, "acceptor_boundary": acceptor_boundary,
                    "upstream_exon_number": e1["exon_number"], "downstream_exon_number": e2["exon_number"],
                })
        models[gene] = model
        print(f"[transcripts] {gene}: {tx_id} strand={strand} exons={len(exon_rows)} tss={tss}", flush=True)
    save_json(out_path, models)
    rows = []
    for g, m in models.items():
        for e in m["exons"]:
            rows.append({"gene": g, **e})
    save_csv(V2_RESULTS / "transcript_exons.csv", pd.DataFrame(rows))
    return models


def _exon_skip_info(model: dict[str, Any], exon_number: int) -> dict[str, Any]:
    ex = next((e for e in model["exons"] if e["exon_number"] == exon_number), None)
    if ex is None:
        return {"adjacent_exon_number": None, "adjacent_exon_length_bp": None,
                "adjacent_exon_coding_bp": None, "in_frame_skip_possible": None}
    clen = int(ex["coding_length"] or 0)
    return {
        "adjacent_exon_number": exon_number,
        "adjacent_exon_length_bp": int(ex["length"]),
        "adjacent_exon_coding_bp": clen,
        "in_frame_skip_possible": bool(clen > 0 and clen % 3 == 0),
    }


def classify_variant(model: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """Classify a non-coding variant against one transcript model.

    start/end are 1-based inclusive affected genomic coordinates. For insertions,
    start=end is the base before the insertion (the anchored VCF position).
    """
    strand = model["strand"]
    out: dict[str, Any] = {
        "transcript_id": model["transcript_id"], "transcript_strand": strand,
        "transcript_start": model["tx_start"], "transcript_end": model["tx_end"],
        "mechanistic_class": "other", "intron_number": None, "nearest_exon_number": None,
        "splice_side": "", "distance_to_splice": None, "deep_gt50": False,
        "exon_overlap": False, "overlaps_cds": False, "utr_context": "",
        "upstream_of_tss_bp": None,
        "adjacent_exon_number": None, "adjacent_exon_length_bp": None,
        "adjacent_exon_coding_bp": None, "in_frame_skip_possible": None,
    }
    exons = model["exons"]
    # nearest exon overlap
    overlapping = [e for e in exons if not (end < e["start"] or start > e["end"])]
    if overlapping:
        ex = overlapping[0]
        out["exon_overlap"] = True
        out["nearest_exon_number"] = ex["exon_number"]
        out.update(_exon_skip_info(model, ex["exon_number"]))
        within_single_exon = any(int(e["start"]) <= int(start) and int(end) <= int(e["end"]) for e in exons)
        cds_start, cds_end = model.get("cds_start"), model.get("cds_end")
        if cds_start is not None and cds_end is not None and not (end < cds_start or start > cds_end):
            out["overlaps_cds"] = True
            if within_single_exon:
                out["mechanistic_class"] = "coding_exonic"
                return out
            # An indel spanning an exon-intron boundary: classify by splice geometry below.
        elif within_single_exon:
            # UTR assignment
            if cds_start is not None and cds_end is not None:
                if strand > 0:
                    utr5 = end < cds_start
                    utr3 = start > cds_end
                else:
                    utr5 = start > cds_end
                    utr3 = end < cds_start
                if utr5:
                    out["utr_context"] = "5utr"
                    out["mechanistic_class"] = "utr_5"
                elif utr3:
                    out["utr_context"] = "3utr"
                    out["mechanistic_class"] = "utr_3"
                else:
                    out["utr_context"] = "utr_overlap_cds"
                    out["mechanistic_class"] = "utr_overlap_cds"
            else:
                out["mechanistic_class"] = "noncoding_exonic"
            return out
        # Otherwise an indel crosses an exon boundary into an intron; test splice distance.
    # intron overlap
    for intr in model["introns"]:
        if end < intr["start"] or start > intr["end"]:
            continue
        if strand > 0:
            d_donor = int(start - intr["donor_boundary"]) if start > intr["donor_boundary"] else 0
            d_acceptor = int(intr["acceptor_boundary"] - end) if end < intr["acceptor_boundary"] else 0
        else:
            d_donor = int(intr["donor_boundary"] - end) if end < intr["donor_boundary"] else 0
            d_acceptor = int(start - intr["acceptor_boundary"]) if start > intr["acceptor_boundary"] else 0
        d_donor = max(d_donor, 0)
        d_acceptor = max(d_acceptor, 0)
        if d_donor <= d_acceptor:
            side, dist = "donor", d_donor
            adj_exon = intr["upstream_exon_number"]
        else:
            side, dist = "acceptor", d_acceptor
            adj_exon = intr["downstream_exon_number"]
        if dist <= 2:
            cls = "canonical_splice"
        elif dist <= 20:
            cls = "near_splice"
        else:
            cls = "deep_intronic"
        out.update({
            "mechanistic_class": cls, "intron_number": intr["intron_number"],
            "splice_side": side, "distance_to_splice": int(dist),
            "deep_gt50": bool(dist > 50),
        })
        if out["nearest_exon_number"] is None:
            out["nearest_exon_number"] = adj_exon
            out.update(_exon_skip_info(model, adj_exon))
        return out
    # outside transcript: promoter/upstream if within 5 kb of TSS, else other_regulatory
    tss = model["tss"]
    if strand > 0:
        if start < tss and end >= tss - 5000:
            out["mechanistic_class"] = "promoter_upstream_regulatory"
            out["upstream_of_tss_bp"] = int(tss - end)
    else:
        if start > tss and end <= tss + 5000:
            out["mechanistic_class"] = "promoter_upstream_regulatory"
            out["upstream_of_tss_bp"] = int(start - tss)
    if out["mechanistic_class"] == "other":
        # downstream or distal regulatory region
        if strand > 0 and start > model["tx_end"]:
            out["mechanistic_class"] = "downstream_regulatory"
            out["upstream_of_tss_bp"] = -int(start - model["tx_end"])
        elif strand < 0 and end < model["tx_start"]:
            out["mechanistic_class"] = "downstream_regulatory"
            out["upstream_of_tss_bp"] = -int(model["tx_start"] - end)
        else:
            out["mechanistic_class"] = "other_regulatory"
    return out


if __name__ == "__main__":
    m = fetch_transcript_models(force=True)
    print("models:", sorted(m.keys()))
