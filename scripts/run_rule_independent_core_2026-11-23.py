"""Part A (mentor review of 23 November 2026): rule-independent core next to every rule set.

A1  For GBM on the frozen 1,082-gene list and GBM/LUAD/SKCM on the 961-gene
    universe, under AlphaMissense, ESM1b, AND and OR, and each of R1-R6:
    confirmed count, core (intersection of R1-R6), whether core equals R3 (genes
    that break it are listed), core share of each rule set, rule-dependent count.
A2  The same on the GBM model-eligible subset (1,566-gene scGPT universe).
A3  rule_membership_2026-11-23.csv, one row per gene per (cohort set, score).

Variant bases (scripts/rule_data_2026-11-23.py): AlphaMissense uses every
AM-scored variant (reproduction-gate basis); ESM1b, AND and OR use the variants
scored by both AM and ESM1b (11 November second-validator basis). The AM sets on
the both-scored basis are also computed and compared with the AM-full sets.
Usage: .venv-scgpt/bin/python scripts/run_rule_independent_core_2026-11-23.py
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-11-23"
RESULT = OUT / "rule_independent_core_2026-11-23.json"
CSV_OUT = OUT / "rule_membership_2026-11-23.csv"


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def block_for(sets: dict[str, set[str]], rules: tuple[str, ...], scored_genes: int) -> tuple[dict, set[str]]:
    core = set.intersection(*(sets[r] for r in rules))
    r3 = sets[rules[2]]
    out = {
        "scored_genes": scored_genes,
        "confirmed_counts": {r: len(sets[r]) for r in rules},
        "core_count": len(core),
        "core_equals_R3": core == r3,
        "genes_in_core_not_R3": sorted(core - r3),
        "genes_in_R3_not_core": sorted(r3 - core),
        "core_share_of_rule_set": {r: (len(core) / len(sets[r]) if sets[r] else "NOT_COMPUTED: empty rule set") for r in rules},
        "rule_dependent_count": {r: len(sets[r] - core) for r in rules},
    }
    return out, core


def main() -> int:
    for path in (RESULT, CSV_OUT):
        if path.exists():
            raise FileExistsError(path)
    rd = load_module("rule_data_2026_11_23", "scripts/rule_data_2026-11-23.py")
    from scripts import run_size_controlled_classification as sc

    data = rd.load()
    engine = data["engine"]
    rules = engine.RULES
    eligible = set(sc.eligible_universe(sc.config()))

    cohort_sets = {
        "GBM_frozen_1082": ("GBM", None),
        "GBM_961": ("GBM", data["common"]),
        "LUAD_961": ("LUAD", data["common"]),
        "SKCM_961": ("SKCM", data["common"]),
    }
    a1: dict = {}
    a2: dict = {}
    rows_out: list[dict] = []
    am_basis_check: dict = {}

    def add_rows(label, score, scored_data, sets, core, threshold, keep=None):
        for gene in sorted(scored_data):
            if keep is not None and gene not in keep:
                continue
            values = [r["score"] for r in scored_data[gene]]
            row = {"gene": gene, "cohort": label, "score": score}
            for i, r in enumerate(rules, start=1):
                row[f"in_R{i}"] = int(gene in sets[r])
            row.update({"in_core": int(gene in core), "n_variants": len(values),
                        "score_min": min(values), "score_max": max(values),
                        "straddles": int(rd.straddles(scored_data[gene], threshold))})
            rows_out.append(row)

    for label, (cohort, genes) in cohort_sets.items():
        a1[label] = {}
        for score in rd.SCORES:
            threshold = rd.THRESHOLDS[score]
            universe = genes if genes is not None else data["frozen"]
            scored_data = rd.scored(data, cohort, score, universe)
            sets = engine.confirmed_sets(scored_data, threshold)
            block, core = block_for(sets, rules, len(scored_data))
            a1[label][score] = block
            add_rows(label, score, scored_data, sets, core, threshold)
            if label == "GBM_frozen_1082":
                # A2: model-eligible subset of the GBM frozen list.
                el_sets = {r: sets[r] & eligible for r in rules}
                el_block, el_core = block_for(el_sets, rules, len(set(scored_data) & eligible))
                a2[score] = el_block
                add_rows("GBM_model_eligible", score, scored_data, el_sets, el_core, threshold, keep=eligible)
        # AM on the both-scored basis, compared with the AM-full basis.
        both_am = data["sv"].remap(data["both"][cohort], data["sv"].SCORINGS["AlphaMissense"][0])
        both_am = {g: both_am[g] for g in sorted((genes if genes is not None else data["frozen"]) & both_am.keys())}
        sets_both = engine.confirmed_sets(both_am, 0.564)
        full = rd.scored(data, cohort, "AlphaMissense", genes if genes is not None else data["frozen"])
        sets_full = engine.confirmed_sets(full, 0.564)
        am_basis_check[label] = {
            "AM_full_basis_counts": {r: len(sets_full[r]) for r in rules},
            "AM_both_scored_basis_counts": {r: len(sets_both[r]) for r in rules},
            "identical_sets_by_rule": {r: sets_full[r] == sets_both[r] for r in rules},
            "scored_genes_full_vs_both": [len(full), len(both_am)],
        }

    checks = {
        "GBM_frozen_AM_R1_R2_R3_R4_equals_282_437_169_278":
            [a1["GBM_frozen_1082"]["AlphaMissense"]["confirmed_counts"][r] for r in rules[:4]] == [282, 437, 169, 278],
        "GBM_model_eligible_AM_core_equals_152": a2["AlphaMissense"]["core_count"] == 152,
        "GBM_model_eligible_AM_R1_R2_R3_R4_equals_250_395_152_246":
            [a2["AlphaMissense"]["confirmed_counts"][r] for r in rules[:4]] == [250, 395, 152, 246],
        "core_equals_R3_everywhere": all(b["core_equals_R3"] for c in a1.values() for b in c.values()) and all(b["core_equals_R3"] for b in a2.values()),
        "paired_universe_equals_common_961": data["paired"] == data["common"],
    }

    fields = ["gene", "cohort", "score", *[f"in_R{i}" for i in range(1, 7)], "in_core", "n_variants", "score_min", "score_max", "straddles"]
    with CSV_OUT.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)

    inputs = [ROOT / p for p in data["inputs"]["mutation_tables"].values()] + [rd.FROZEN_LIST_FILE, data["sv"].CONFIG,
              ROOT / "data/pilot/internal_candidate_universe.jsonl", ROOT / "artifacts/models/scGPT_pancancer/vocab.json"]
    payload = {
        "provenance": {
            "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "script": "scripts/run_rule_independent_core_2026-11-23.py",
            "loader": "scripts/rule_data_2026-11-23.py",
            "inputs": data["inputs"],
            "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in inputs},
            "model_eligible_universe": "scripts/run_size_controlled_classification.py:eligible_universe (1,566 genes; candidate universe & scGPT vocabulary & cohort var_names)",
        },
        "rules": list(rules),
        "thresholds": rd.THRESHOLDS,
        "score_orientation": rd.ORIENTATION,
        "variant_basis": {"AlphaMissense": "every AM-scored observed missense variant",
                          "ESM1b": "variants scored by both AM and ESM1b", "AND": "variants scored by both", "OR": "variants scored by both"},
        "core_definition": "intersection of R1-R6",
        "rule_dependent_definition": "rule set minus core",
        "A1": a1,
        "A2_model_eligible_GBM": {"eligible_universe_size": len(eligible), "scores": a2},
        "AM_basis_comparison": am_basis_check,
        "A3_csv": {"file": str(CSV_OUT.relative_to(ROOT)), "rows": len(rows_out), "columns": fields,
                   "score_min_max_orientation": "values in the score's own damaging orientation (see score_orientation); ESM1b values are -LLR",
                   "straddles_definition": "min < threshold <= max over the gene's scored variants"},
        "checks": checks,
    }
    with RESULT.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(checks, indent=2))
    for label, block in a1.items():
        for score, b in block.items():
            print(label, score, [b["confirmed_counts"][r] for r in rules], "core", b["core_count"], "=R3", b["core_equals_R3"])
    for score, b in a2.items():
        print("GBM_model_eligible", score, [b["confirmed_counts"][r] for r in rules], "core", b["core_count"])
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
