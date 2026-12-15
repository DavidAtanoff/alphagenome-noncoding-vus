"""Shared constants, cache paths, and polite HTTP helpers."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
ATLAS_CACHE = CACHE / "atlas"
AG2_CACHE = CACHE / "ag2"
CLINVAR_CACHE = CACHE / "clinvar"

for _p in (CACHE, RESULTS, FIGURES, ATLAS_CACHE, AG2_CACHE, CLINVAR_CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# Focused disease panel. Ensembl IDs are used for OpenTargets target lookup.
GENES: dict[str, str] = {
    "MYBPC3": "ENSG00000134571",
    "MYH7": "ENSG00000092054",
    "LMNA": "ENSG00000160789",
    "SCN5A": "ENSG00000183873",
    "KCNQ1": "ENSG00000053918",
    "KCNH2": "ENSG00000055118",
    "RYR2": "ENSG00000198626",
    "PKP2": "ENSG00000057294",
}
EXTENDED_GENES = ["TTN", "DSP", "FLNC", "BAG3"]
ALL_SCOUT_GENES = list(GENES) + EXTENDED_GENES

DISEASE_CONDITION = "UBERON:0000948_CL:0002098"
DISEASE_LABEL = "heart regular cardiac myocyte"
CONTROL_CONDITION = "CL:0000182"
CONTROL_LABEL = "hepatocyte"

# AlphaGenome 2 scorers used throughout.
AG2_SCORER_KEYS = [
    "SPLICE_SITES",
    "SPLICE_SITE_USAGE",
    "SPLICE_JUNCTIONS",
    "RNA_SEQ",
    "RNA_SEQ_ACTIVE",
    "ATAC",
    "CHIP_HISTONE",
    "CONTACT_MAPS",
]
ATLAS_SCORERS = [
    "AVI_SCORE",
    "AVI_SCORE_FEATURE_IMPORTANCE",
    "RNA_SEQ",
    "SPLICE_SITES",
    "SPLICE_SITE_USAGE",
    "SPLICE_JUNCTIONS",
    "ATAC",
    "CHIP_HISTONE",
    "CONTACT_MAPS",
]

NONCODING_CONSEQUENCES = [
    "intron variant",
    "5 prime UTR variant",
    "3 prime UTR variant",
    "splice donor variant",
    "splice acceptor variant",
    "regulatory region variant",
]
CODING_CONSEQUENCES = {
    "missense variant",
    "synonymous variant",
    "nonsense variant",
    "frameshift variant",
    "inframe deletion",
    "inframe insertion",
    "start lost",
    "stop lost",
    "stop gained",
    "protein altering variant",
}

VALID_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
_NCBI_LOCK = threading.Lock()
_LAST_NCBI = 0.0
_LAST_ENSEMBL = 0.0


def get_api_key() -> str:
    key = os.environ.get("ALPHA_GENOME_API_KEY") or os.environ.get("ALPHAGENOME_API_KEY")
    if not key:
        raise RuntimeError(
            "Set ALPHA_GENOME_API_KEY (or ALPHAGENOME_API_KEY) before running AlphaGenome calls."
        )
    return key


def sha1_short(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:n]


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=True, default=_json_default)
    tmp.replace(path)


def throttle_ncbi(min_interval: float = 0.45) -> None:
    global _LAST_NCBI
    with _NCBI_LOCK:
        wait = min_interval - (time.time() - _LAST_NCBI)
        if wait > 0:
            time.sleep(wait)
        _LAST_NCBI = time.time()


def throttle_ensembl(min_interval: float = 0.08) -> None:
    global _LAST_ENSEMBL
    wait = min_interval - (time.time() - _LAST_ENSEMBL)
    if wait > 0:
        time.sleep(wait)
    _LAST_ENSEMBL = time.time()


def _request(method: str, url: str, **kwargs: Any) -> requests.Response:
    kwargs.setdefault("timeout", 45)
    last_exc: Exception | None = None
    for attempt in range(6):
        try:
            r = requests.request(method, url, **kwargs)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code} for {url}")
            return r
        except (requests.RequestException, requests.HTTPError) as exc:
            last_exc = exc
            if attempt == 5:
                break
            time.sleep(min(2.0 * (1.6 ** attempt), 25.0))
    raise RuntimeError(f"Request failed after retries: {url}: {last_exc}")


def get_json_cached(
    url: str,
    *,
    params: dict[str, Any] | None,
    cache_path: Path,
    timeout: int = 45,
    headers: dict[str, str] | None = None,
    sleep_before: float = 0.0,
) -> Any:
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    if sleep_before:
        time.sleep(sleep_before)
    r = _request("GET", url, params=params, timeout=timeout, headers=headers or {})
    r.raise_for_status()
    data = r.json()
    save_json(cache_path, data)
    return data


def post_json_cached(
    url: str,
    *,
    payload: dict[str, Any],
    cache_path: Path,
    timeout: int = 45,
    headers: dict[str, str] | None = None,
    sleep_before: float = 0.0,
) -> Any:
    cached = load_json(cache_path)
    if cached is not None:
        return cached
    if sleep_before:
        time.sleep(sleep_before)
    hdr = {"Content-Type": "application/json"}
    if headers:
        hdr.update(headers)
    r = _request("POST", url, json=payload, timeout=timeout, headers=hdr)
    r.raise_for_status()
    data = r.json()
    save_json(cache_path, data)
    return data


def variant_id(chrom: str, pos: int, ref: str, alt: str) -> str:
    return f"{chrom}:{int(pos)}:{ref}>{alt}"


def gnomad_id(chrom: str, pos: int, ref: str, alt: str) -> str:
    return f"{chrom.replace('chr', '')}-{int(pos)}-{ref}-{alt}"


def variant_slug(chrom: str, pos: int, ref: str, alt: str) -> str:
    return f"{chrom}_{int(pos)}_{ref}_{alt}"


def parse_variant_id(v: str) -> tuple[str, int, str, str]:
    chrom, pos, alleles = v.split(":")
    ref, alt = alleles.split(">")
    return chrom, int(pos), ref, alt
