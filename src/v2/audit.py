"""Environment, SDK, cache, and endpoint audit for v2. Never prints API keys."""
from __future__ import annotations

import importlib.metadata as md
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import requests

from .common_v2 import V2_RESULTS, api_key_present, load_json, save_json

ENDPOINTS = {
    "vep_rest": ("POST", "https://rest.ensembl.org/vep/human/region"),
    "gnomad_graphql": ("POST", "https://gnomad.broadinstitute.org/api"),
    "ucsc_api": ("GET", "https://api.genome.ucsc.edu/getData/track"),
    "mavedb_api": ("POST", "https://api.mavedb.org/api/v1/score-sets/search"),
    "gtex_api": ("GET", "https://gtexportal.org/api/v2/association/singleTissueEqtl"),
    "spliceai_lookup": ("GET", "https://spliceai-38-xwkwwwxdwq-uc.a.run.app/spliceai/"),
    "pangolin_lookup": ("GET", "https://pangolin-38-xwkwwwxdwq-uc.a.run.app/pangolin/"),
    "score_lookup": ("GET", "https://score-lookup-xwkwwwxdwq-uc.a.run.app/"),
}


def _pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except Exception:
        return None


def audit_sdk() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version, "platform": platform.platform(), "packages": {}}
    for pkg in ["alphagenome", "anndata", "pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "requests", "cellxgene-census", "tiledbsoma", "statsmodels", "pysam"]:
        info["packages"][pkg] = _pkg_version(pkg)
    try:
        from alphagenome.models.v2 import dna_client, variant_scorers
        from alphagenome.atlas import atlas
        from alphagenome.data import genome
        info["alphagenome_models_v2"] = {
            "dna_client_class": "DnaClient",
            "constants": {k: getattr(dna_client, k) for k in ["MAX_CONDITIONING_CELLS", "MAX_ENCODE_CELLS_PER_REQUEST", "MAX_ISM_INTERVAL_WIDTH", "MAX_VARIANT_SCORERS_PER_REQUEST", "SUPPORTED_SEQUENCE_LENGTHS"]},
            "output_types": [x for x in dir(dna_client.OutputType) if not x.startswith("_")],
            "recommended_scorers": list(variant_scorers.RECOMMENDED_VARIANT_SCORERS.keys()),
            "cell_conditioning_only_output_types": sorted([str(x) for x in variant_scorers.CELL_CONDITIONING_ONLY_OUTPUT_TYPES]),
        }
        methods = {}
        for name in ["score_variant", "predict_variant", "predict_sequence", "score_ism_variants", "predict_interval_gradients", "predict_interval_gradients_batch", "predict_variants", "supported_conditions", "encode_cells"]:
            obj = getattr(dna_client.DnaClient, name, None)
            if obj is not None:
                methods[name] = {"signature": str(inspect.signature(obj)), "doc_summary": (obj.__doc__ or "").strip().split("\n")[0]}
        info["alphagenome_models_v2"]["methods"] = methods
        info["atlas_methods"] = [x for x in dir(atlas.AtlasClient) if not x.startswith("_")]
        info["alphagenome_api_key_present"] = api_key_present()
        info["interpretation_modules"] = {}
        try:
            from alphagenome.interpretation import enhancer_scoring, ism
            info["interpretation_modules"]["enhancer_scoring"] = [x for x in dir(enhancer_scoring) if not x.startswith("_")]
            info["interpretation_modules"]["ism"] = [x for x in dir(ism) if not x.startswith("_")]
        except Exception as exc:
            info["interpretation_modules"]["error"] = str(exc)
    except Exception as exc:
        info["sdk_error"] = f"{type(exc).__name__}: {exc}"
    return info


def probe_endpoints() -> dict[str, Any]:
    probes: dict[str, Any] = {}
    # Public API probes (no AlphaGenome key needed).
    checks = {
        "vep_rest": ("POST", ENDPOINTS["vep_rest"][1], None, {"variants": ["1 156137033 . G T . . ."], "assembly_name": "GRCh38"}, {"SpliceAI": 1, "CADD": 1}),
        "gnomad_graphql": ("POST", ENDPOINTS["gnomad_graphql"][1], None, {"query": '{ gene(gene_symbol:"LMNA", reference_genome:GRCh38) { gene_id } }'}, None),
        "ucsc_api": ("GET", ENDPOINTS["ucsc_api"][1], {"genome": "hg38", "track": "phyloP100way", "chrom": "chr1", "start": 156137032, "end": 156137034}, None, None),
        "score_lookup": ("GET", ENDPOINTS["score_lookup"][1], {"hg": "38", "chrom": "1", "pos": 156137033, "ref": "G", "alt": "T"}, None, None),
        "pangolin_lookup": ("GET", ENDPOINTS["pangolin_lookup"][1], {"hg": "38", "variant": "chr6-42721749-C-A"}, None, None),
        "mavedb_api": ("POST", ENDPOINTS["mavedb_api"][1], None, {"targets": ["LMNA"], "published": True}, None),
    }
    for name, (method, url, params, payload, extra_params) in checks.items():
        t = time.time()
        try:
            r = requests.request(method, url, params=params, json=payload, timeout=40)
            body = r.text[:300].replace("\n", " ")
            probes[name] = {"status_code": r.status_code, "ok": r.status_code == 200, "elapsed_s": round(time.time() - t, 2), "excerpt": body}
        except Exception as exc:
            probes[name] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return probes


def main() -> None:
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "alpha_key_env_names_checked": ["ALPHA_GENOME_API_KEY", "ALPHAGENOME_API_KEY"],
        "alpha_key_present": api_key_present(),
        "sdk": audit_sdk(),
        "public_endpoint_probes": probe_endpoints(),
        "notes": [
            "API keys are read only from the environment and never written to disk.",
            "AlphaGenome outputs are used for non-commercial research only; no model training on model outputs.",
        ],
    }
    save_json(V2_RESULTS / "environment_audit.json", out)
    print(json.dumps(out, indent=2)[:4000])


if __name__ == "__main__":
    main()
