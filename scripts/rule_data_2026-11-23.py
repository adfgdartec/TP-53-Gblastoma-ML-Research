"""Shared variant and rule data for Parts A, B, C and D of the 23 November 2026 review.

Loads exactly the variant sets of scripts/run_second_validator_2026-11-11.py, by
calling its own functions (no older script is edited):

* AlphaMissense on every AM-scored observed missense variant (the reproduction-
  gate basis: R1-R4 = 282/437/169/278 on the frozen GBM list);
* AlphaMissense, ESM1b, AND and OR on the variants scored by both (the
  second-validator basis, score tuple (AM, -LLR)).

Thresholds: AM >= 0.564; ESM1b damaging when LLR <= -7.5, used as -LLR >= 7.5;
AND/OR are binary 1.0/0.0 with threshold 0.5 (as in the 11 November script).
Nothing here writes a file.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

SCORES = ("AlphaMissense", "ESM1b", "AND", "OR")
THRESHOLDS = {"AlphaMissense": 0.564, "ESM1b": 7.5, "AND": 0.5, "OR": 0.5}
ORIENTATION = {
    "AlphaMissense": "AlphaMissense pathogenicity; damaging when >= 0.564",
    "ESM1b": "-LLR (negated ESM1b log-likelihood ratio); damaging when -LLR >= 7.5, i.e. LLR <= -7.5",
    "AND": "binary: 1.0 if AM >= 0.564 and LLR <= -7.5, else 0.0; damaging when >= 0.5",
    "OR": "binary: 1.0 if AM >= 0.564 or LLR <= -7.5, else 0.0; damaging when >= 0.5",
}
FROZEN_LIST_FILE = ROOT / "reports/cpu-run/audit/vrs_metric.json"


def _load_sv():
    name = "second_validator_2026_11_11"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/run_second_validator_2026-11-11.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load() -> dict:
    sv = _load_sv()
    engine = sv.engine
    config = yaml.safe_load(sv.CONFIG.read_text())
    zip_path = ROOT / config["local_path"]
    esm = sv.Esm1b(zip_path)
    frozen = {r["gene"] for r in json.loads(FROZEN_LIST_FILE.read_text())["feature_rows"]}
    assert len(frozen) == 1082
    label_genes = set()
    for p in (ROOT / "data/external/clinvar_validator_eval.csv", ROOT / "data/external/dms_validator_eval.csv"):
        label_genes |= {r["gene"].upper() for r in csv.DictReader(p.open(newline="", encoding="utf-8"))}
    am, _, accessions = engine.load_am_by_gene(frozen | label_genes)
    universe = {d: sv.read_universe(p, d, frozen) for d, p in sv.PATHS.items()}
    status, llr = {}, {}
    for d in universe:
        for pair in sorted(universe[d]):
            if pair not in status:
                status[pair], llr[pair] = esm.classify(accessions.get(pair[0]), pair[1])
    nllr_all = defaultdict(dict)
    for (g, v), s in status.items():
        if s == "ok":
            nllr_all[g][v] = -llr[(g, v)]
    both = defaultdict(dict)
    for g, vs in nllr_all.items():
        for v, x in vs.items():
            if g in am and v in am[g]:
                both[g][v] = (am[g][v], x)
    both = dict(both)
    am_full = {d: sv.candidate_variants(p, d, frozen, am) for d, p in sv.PATHS.items()}
    common = set.intersection(*(set(g) for g in am_full.values()))
    assert len(common) == 961 and len(am_full["GBM"]) == 1082
    tup = {d: sv.candidate_variants(p, d, frozen, both) for d, p in sv.PATHS.items()}
    paired = set.intersection(*(set(t) for t in tup.values()))
    esm_full = {d: sv.candidate_variants(p, d, frozen, dict(nllr_all)) for d, p in sv.PATHS.items()}
    return {
        "sv": sv, "engine": engine, "frozen": frozen, "common": common, "paired": paired,
        "am_full": am_full, "both": tup, "esm_full": esm_full, "status": status, "universe": universe,
        "accessions": accessions,
        "inputs": {
            "mutation_tables": {d: str(p.relative_to(ROOT)) for d, p in sv.PATHS.items()},
            "frozen_list": str(FROZEN_LIST_FILE.relative_to(ROOT)) + " (feature_rows[*].gene only)",
            "alphamissense_dir": str(engine.AM_DIR.relative_to(ROOT)),
            "esm1b_archive": str(zip_path.relative_to(ROOT)),
            "esm1b_config": str(sv.CONFIG.relative_to(ROOT)),
            "label_gene_lists_for_accession_loading": ["data/external/clinvar_validator_eval.csv", "data/external/dms_validator_eval.csv"],
        },
    }


def scored(data: dict, cohort: str, score: str, genes: set[str] | None = None) -> dict:
    """gene -> variant rows with a scalar 'score' for one cohort and score."""
    sv = data["sv"]
    if score == "AlphaMissense":
        base = data["am_full"][cohort]
    else:
        base = sv.remap(data["both"][cohort], sv.SCORINGS[score][0])
    return base if genes is None else {g: base[g] for g in sorted(set(genes) & base.keys())}


def straddles(rows: list[dict], threshold: float) -> bool:
    values = [r["score"] for r in rows]
    return min(values) < threshold <= max(values)
