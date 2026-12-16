"""Shared paths, genes, cache helpers, and polite HTTP clients for v2.

The v1 snapshot in data/ and figures/ is read-only for this module.
All new runtime caches go to cache/v2/ and outputs to results/v2/.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests

ROOT = Path(__file__).resolve().parents[2]
V1_DATA = ROOT / "data"
V1_FIGURES = ROOT / "figures"
V2_CACHE = ROOT / "cache" / "v2"
V2_RESULTS = ROOT / "results" / "v2"
V2_FIGURES = ROOT / "figures_v2"
for _p in (V2_CACHE, V2_RESULTS, V2_FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# 12-gene v1 panel, kept separable by domain.
GENES: dict[str, dict[str, str]] = {
    "MYBPC3": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000134571"},
    "MYH7": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000092054"},
    "LMNA": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000160789"},
    "SCN5A": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000183873"},
    "KCNQ1": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000053918"},
    "KCNH2": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000055118"},
    "RYR2": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000198626"},
    "PKP2": {"domain": "cardiomyopathy_arrhythmia", "domain_id": "domain1", "ensembl": "ENSG00000057294"},
    "ABCA4": {"domain": "retinal_dystrophy", "domain_id": "domain2", "ensembl": "ENSG00000198691"},
    "CEP290": {"domain": "retinal_dystrophy", "domain_id": "domain2", "ensembl": "ENSG00000198707"},
    "USH2A": {"domain": "retinal_dystrophy", "domain_id": "domain2", "ensembl": "ENSG00000042781"},
    "PRPH2": {"domain": "retinal_dystrophy", "domain_id": "domain2", "ensembl": "ENSG00000112619"},
}

DISEASE_CONDITIONS = {
    "domain1": ("UBERON:0000948_CL:0002098", "heart regular cardiac myocyte"),
    "domain2": ("UBERON:0000966", "retina"),
}
CONTROL_CONDITION = ("CL:0000182", "hepatocyte")

# RefSeq MANE Select transcripts are checked against Ensembl canonical transcripts.
MANE_REFSEQ = {
    "MYBPC3": "NM_000256.3", "MYH7": "NM_000257.4", "LMNA": "NM_170707.4",
    "SCN5A": "NM_000335.5", "KCNQ1": "NM_000218.3", "KCNH2": "NM_000238.4",
    "RYR2": "NM_001035.3", "PKP2": "NM_001005242.3", "ABCA4": "NM_000350.3",
    "CEP290": "NM_025114.4", "USH2A": "NM_206933.4", "PRPH2": "NM_000322.5",
}

NONCODING_MOLCONS = {
    "intron variant", "5 prime utr variant", "3 prime utr variant",
    "splice donor variant", "splice acceptor variant", "regulatory region variant",
    "splice donor region variant", "splice acceptor region variant",
    "splice polypyrimidine tract variant", "splice donor 5th base variant",
    "splice branch site variant", "initiator codon variant",
}
CODING_MOLCONS = {
    "missense variant", "synonymous variant", "nonsense variant", "frameshift variant",
    "inframe deletion", "inframe insertion", "start lost", "stop lost", "stop gained",
    "protein altering variant",
}

_ENSEMBL_LOCK = threading.Lock()
_NCBI_LOCK = threading.Lock()
_GNOMAD_LOCK = threading.Lock()
_BROAD_LOCK = threading.Lock()
_AG2_LOCK = threading.Lock()
_LAST = {"ensembl": 0.0, "ncbi": 0.0, "gnomad": 0.0, "broad": 0.0, "ag2": 0.0}


def _load_dotenv() -> None:
    """Load ALPHA_GENOME_API_KEY from a local .env without overriding env vars."""
    for path in (ROOT / ".env", ROOT.parent / ".env", ROOT.parent.parent / ".env"):
        if not path.exists():
            continue
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k in ("ALPHA_GENOME_API_KEY", "ALPHAGENOME_API_KEY") and v:
                    os.environ.setdefault(k, v)
        except Exception:
            continue


def get_api_key() -> str:
    _load_dotenv()
    key = os.environ.get("ALPHA_GENOME_API_KEY") or os.environ.get("ALPHAGENOME_API_KEY")
    if not key:
        raise RuntimeError("Set ALPHA_GENOME_API_KEY (or ALPHAGENOME_API_KEY) in the environment.")
    return key


def api_key_present() -> bool:
    _load_dotenv()
    return bool(os.environ.get("ALPHA_GENOME_API_KEY") or os.environ.get("ALPHAGENOME_API_KEY"))


def sha1_short(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def slug(chrom: str, pos: int, ref: str, alt: str) -> str:
    return f"{str(chrom).replace('chr', '')}_{int(pos)}_{ref}_{alt}".replace("/", "_")


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True, default=_default), encoding="utf-8")
    tmp.replace(path)


def load_csv(path: Path):
    import pandas as pd
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def save_csv(path: Path, df) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def throttle(kind: str, min_interval: float) -> None:
    lock = {"ensembl": _ENSEMBL_LOCK, "ncbi": _NCBI_LOCK, "gnomad": _GNOMAD_LOCK, "broad": _BROAD_LOCK, "ag2": _AG2_LOCK}[kind]
    with lock:
        wait = min_interval - (time.time() - _LAST[kind])
        if wait > 0:
            time.sleep(wait)
        _LAST[kind] = time.time()


def request_json(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    cache_path: Path | None = None,
    timeout: int = 60,
    retries: int = 6,
    base_wait: float = 2.0,
    max_wait: float = 40.0,
    validate: Callable[[Any], bool] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[Any, bool]:
    """Return (json, from_cache). Cache is only written after validation."""
    if cache_path is not None:
        cached = load_json(cache_path)
        if cached is not None and (validate is None or validate(cached)):
            return cached, True
    hdr = {"Accept": "application/json", "User-Agent": "Freebuff-Research-v2/1.0"}
    if payload is not None:
        hdr["Content-Type"] = "application/json"
    if headers:
        hdr.update(headers)
    last = ""
    for attempt in range(retries):
        try:
            r = requests.request(method, url, params=params, json=payload, timeout=timeout, headers=hdr)
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(min(base_wait * (1.7 ** attempt), max_wait))
                continue
            if r.status_code >= 400:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (400, 404, 422):
                    # Cache explicit negative responses when a validator accepts them.
                    try:
                        data = r.json()
                    except Exception:
                        raise RuntimeError(f"{url} -> {last}")
                    if cache_path is not None and validate is not None and validate(data):
                        save_json(cache_path, data)
                        return data, False
                    raise RuntimeError(f"{url} -> {last}")
                time.sleep(min(base_wait * (1.7 ** attempt), max_wait))
                continue
            data = r.json()
            if validate is not None and not validate(data):
                last = f"invalid payload: {str(data)[:300]}"
                time.sleep(min(base_wait * (1.5 ** attempt), max_wait))
                continue
            if cache_path is not None:
                save_json(cache_path, data)
            return data, False
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(base_wait * (1.7 ** attempt), max_wait))
    raise RuntimeError(f"Request failed after retries: {url}: {last}")


def valid_no_error(data: Any) -> bool:
    return isinstance(data, (dict, list)) and not (isinstance(data, dict) and data.get("error"))


def vep_variants_batch(variants: list[dict[str, Any]], cache_dir: Path) -> dict[str, Any]:
    """Annotate variants with Ensembl VEP REST (SpliceAI + CADD). Returns dict keyed by id."""
    out: dict[str, Any] = {}
    if not variants:
        return out
    pending = []
    for v in variants:
        key = v["key"]
        p = cache_dir / f"{key}.json"
        c = load_json(p)
        if c is not None:
            out[key] = c
        else:
            pending.append(v)
    # VEP accepts up to 200 variants per POST. Use chunks of 75 for stable latency.
    chunk_size = 75
    for i in range(0, len(pending), chunk_size):
        chunk = pending[i : i + chunk_size]
        chunk_key = sha1_short("|".join(x["vep_line"] for x in chunk), 20)
        cache_path = cache_dir / f"_batch_{chunk_key}.json"
        payload = {"variants": [x["vep_line"] for x in chunk], "assembly_name": "GRCh38"}
        throttle("ensembl", 0.15)
        try:
            data, _ = request_json(
                "POST", "https://rest.ensembl.org/vep/human/region",
                params={"SpliceAI": 1, "CADD": 1}, payload=payload,
                cache_path=cache_path, timeout=240,
                validate=lambda d: isinstance(d, list),
            )
        except Exception as exc:
            for x in chunk:
                out[x["key"]] = {"error": f"vep_batch_failed: {exc}", "key": x["key"]}
            continue
        by_index = {}
        # Prefer explicit IDs; fall back to (chrom,start,ref/alt).
        for rec in data:
            rid = str(rec.get("id", ""))
            by_index[rid] = rec
        for j, x in enumerate(chunk):
            rid = f"v2_{j}"
            rec = by_index.get(rid)
            if rec is None:
                # Match on position/allele string if ID was dropped.
                for rr in data:
                    if str(rr.get("seq_region_name")) == str(x["chrom"]).replace("chr", "") and int(rr.get("start", -1)) == int(x["pos"]):
                        rec = rr
                        break
            if rec is None:
                rec = {"error": "vep_missing_result", "key": x["key"]}
            rec = dict(rec)
            rec["key"] = x["key"]
            save_json(cache_dir / f"{x['key']}.json", rec)
            out[x["key"]] = rec
        time.sleep(0.4)
    return out


def parse_vep_record(rec: dict[str, Any], gene: str | None = None) -> dict[str, Any]:
    """Extract SpliceAI max deltas and CADD from a VEP record."""
    res = {
        "spliceai_max": None, "spliceai_ag": None, "spliceai_al": None,
        "spliceai_dg": None, "spliceai_dl": None, "spliceai_symbol": "",
        "spliceai_pos_ag": None, "spliceai_pos_al": None, "spliceai_pos_dg": None, "spliceai_pos_dl": None,
        "cadd_raw": None, "cadd_phred": None, "vep_most_severe": rec.get("most_severe_consequence", ""),
        "vep_error": rec.get("error", ""),
    }
    tcs = rec.get("transcript_consequences") or []
    if gene:
        g = [t for t in tcs if str(t.get("gene_symbol", "")).upper() == gene.upper()]
        if g:
            tcs = g
    best = None
    for t in tcs:
        sa = t.get("spliceai") or {}
        vals = [abs(float(sa.get(k, 0) or 0)) for k in ("DS_AG", "DS_AL", "DS_DG", "DS_DL")]
        mx = max(vals) if vals else 0.0
        if best is None or mx > best[0]:
            best = (mx, sa)
        if res["cadd_raw"] is None and t.get("cadd_raw") is not None:
            res["cadd_raw"] = float(t["cadd_raw"])
        if res["cadd_phred"] is None and t.get("cadd_phred") is not None:
            res["cadd_phred"] = float(t["cadd_phred"])
    if best is not None:
        mx, sa = best
        res["spliceai_max"] = float(mx)
        res["spliceai_ag"] = _f(sa.get("DS_AG")); res["spliceai_al"] = _f(sa.get("DS_AL"))
        res["spliceai_dg"] = _f(sa.get("DS_DG")); res["spliceai_dl"] = _f(sa.get("DS_DL"))
        res["spliceai_pos_ag"] = _f(sa.get("DP_AG")); res["spliceai_pos_al"] = _f(sa.get("DP_AL"))
        res["spliceai_pos_dg"] = _f(sa.get("DP_DG")); res["spliceai_pos_dl"] = _f(sa.get("DP_DL"))
        res["spliceai_symbol"] = str(sa.get("SYMBOL", ""))
    return res


def _f(x: Any) -> float | None:
    try:
        return float(x) if x is not None else None
    except Exception:
        return None


def gnomad_batch(ids: list[str], cache_dir: Path, batch_size: int = 25) -> dict[str, Any]:
    """Query gnomAD v4 GraphQL for many variant IDs (cost-bounded batch).

    Uses the minimal joint ac/an payload because the gnomAD API caps query cost
    at 25; this permits 25 variants per request. Joint AF is used for rarity.
    """
    out: dict[str, Any] = {}
    pending = []
    for vid in ids:
        p = cache_dir / f"{vid.replace(':', '_').replace('/', '_')}.json"
        c = load_json(p)
        if c is not None:
            out[vid] = c
        else:
            pending.append(vid)
    query_head = "query { "
    fields = "variantId rsids joint { ac an }"
    for i in range(0, len(pending), batch_size):
        chunk = pending[i : i + batch_size]
        bkey = sha1_short("|".join(chunk), 20)
        cache_path = cache_dir / f"_gnomad_batch_{bkey}.json"
        parts = []
        for j, vid in enumerate(chunk):
            parts.append(f'v{j}: variant(variantId:"{vid}", dataset:gnomad_r4) {{ {fields} }}')
        payload = {"query": query_head + " ".join(parts) + " }"}
        throttle("gnomad", 0.75)
        try:
            data, _ = request_json(
                "POST", "https://gnomad.broadinstitute.org/api", payload=payload,
                cache_path=cache_path, timeout=60,
                validate=lambda d: isinstance(d, dict) and ("data" in d),
                base_wait=8.0, max_wait=60.0, retries=5,
            )
            for j, vid in enumerate(chunk):
                rec = (data.get("data") or {}).get(f"v{j}")
                out[vid] = rec
                save_json(cache_dir / f"{vid.replace(':', '_').replace('/', '_')}.json", rec if rec is not None else {"_not_found": True})
        except Exception as exc:
            for vid in chunk:
                out[vid] = {"_error": str(exc)}
        time.sleep(0.3)
    return out


def parse_gnomad_record(rec: dict[str, Any] | None) -> dict[str, Any]:
    out = {"gnomad_found": None, "gnomad_af_max": None, "gnomad_exome_af": None,
           "gnomad_genome_af": None, "gnomad_joint_af": None, "gnomad_rsids": "", "gnomad_note": ""}
    if rec is None or rec.get("_not_found"):
        out.update({"gnomad_found": False, "gnomad_af_max": 0.0, "gnomad_note": "variant_not_found"})
        return out
    if rec.get("_error"):
        out.update({"gnomad_found": None, "gnomad_note": rec["_error"]})
        return out
    ex = rec.get("exome") or {}
    ge = rec.get("genome") or {}
    jo = rec.get("joint") or {}
    joint_af = (jo.get("ac") / jo.get("an")) if (jo.get("ac") is not None and jo.get("an")) else None
    vals = [v for v in [ex.get("af"), ge.get("af"), joint_af] if v is not None]
    out.update({
        "gnomad_found": True,
        "gnomad_exome_af": ex.get("af"),
        "gnomad_genome_af": ge.get("af"),
        "gnomad_joint_af": joint_af,
        "gnomad_af_max": max(vals) if vals else 0.0,
        "gnomad_rsids": ";".join(rec.get("rsids") or []),
    })
    return out
