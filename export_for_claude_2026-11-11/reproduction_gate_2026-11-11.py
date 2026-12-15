"""Part 0 reproduction gate for the mentor review of 10 November 2026.

Reruns the existing reviewer rule pipeline from the mutation and AlphaMissense
tables (output writer redirected to a new dated file), then checks:

* R1/R2/R3/R4 at 0.564 on the frozen 1,082-gene GBM list;
* the rule-dependent R1 count and share;
* the 961-gene common-universe R2/R3 fold spreads;
* the model-eligible counts used by the 120-gene panel experiment;
* the stored 120-gene size-controlled result, by recomputing the Kruskal-Wallis
  and Holm-corrected p values from the stored per-draw macro-F1 values and by
  regenerating the stored rule draws from draw seed 260918.

Usage: .venv-scgpt/bin/python scripts/reproduction_gate_2026-11-11.py [--label start|end]
Existing files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-11-11"
SUFFIX = "_2026-11-11"
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mentor_matplotlib_2026-11-11")

EXPECTED = {
    "frozen_GBM_genes": 1082,
    "frozen_GBM_counts_R1_R2_R3_R4": [282, 437, 169, 278],
    "GBM_rule_dependent_R1": 113,
    "GBM_rule_dependent_R1_percent": "40.1",
    "common_universe_genes": 961,
    "common_fold_2dp": {"GBM": "2.79", "LUAD": "9.19", "SKCM": "32.79"},
    "model_eligible_R1_R2_R3_R4": [250, 395, 152, 246],
    "eligible_universe": 1566,
    "baseline_pool": 1171,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", choices=("start", "end"), default="start")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    name = "reproduction_gate" + SUFFIX + ".json" if args.label == "start" else "reproduction_gate_end" + SUFFIX + ".json"
    target = OUT / name
    if target.exists():
        raise FileExistsError(target)

    from scipy import stats

    from scripts import run_pi_revision_analyses as engine
    from scripts import run_reviewer_revision as revision
    from scripts import run_size_controlled_classification as sc

    protected = [ROOT / "config/qc.yaml", engine.FROZEN_CONFIG, revision.GBM_CANDIDATES,
                 ROOT / "splits/patient_splits.json",
                 ROOT / "splits/combined_full_cohort_neftel_patient_splits.json",
                 sc.OUTPUT, sc.AUDIT / "variant_selection_sensitivity.json"]
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}

    generated: list[str] = []
    grouped: dict[str, dict] = {}
    original_loader = revision.candidate_variants

    def capture_variants(path, disease, candidates, am):
        value = original_loader(path, disease, candidates, am)
        grouped[disease] = value
        return value

    def safe_write(path, payload):
        stem = path.stem + SUFFIX + ("" if args.label == "start" else "_end")
        destination = OUT / (stem + path.suffix)
        with destination.open("x") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        generated.append(str(destination.relative_to(ROOT)))

    revision.candidate_variants = capture_variants
    revision.write_json = safe_write
    revision.main()
    revision.candidate_variants = original_loader

    frozen = set(grouped["GBM"])
    common = set.intersection(*(set(v) for v in grouped.values()))
    results = {}
    sets_at = {}
    for threshold in (0.564, engine.frozen_threshold()):
        cohorts = {}
        for label, data in [("GBM_frozen", grouped["GBM"]), *[
                (disease + "_common", {g: rows[g] for g in sorted(common)})
                for disease, rows in grouped.items()]]:
            sets = engine.confirmed_sets(data, threshold)
            sets_at[(threshold, label)] = sets
            counts = [len(sets[r]) for r in engine.RULES[:4]]
            cohorts[label] = {
                "scored_genes": len(data),
                "counts_R1_R2_R3_R4": counts,
                "fold_spread_R2_over_R3": counts[1] / counts[2],
                "rule_dependent_R1": len(sets[engine.RULES[0]] - sets[engine.RULES[2]]),
                "rule_dependent_R1_share": len(sets[engine.RULES[0]] - sets[engine.RULES[2]]) / counts[0],
            }
        results[str(threshold)] = cohorts
    wanted = results["0.564"]

    # Model-eligible counts (the 120-gene experiment's effective set sizes).
    cfg = sc.config()
    eligible = sc.eligible_universe(cfg)
    eligible_set = set(eligible)
    fresh = sets_at[(0.564, "GBM_frozen")]
    fresh_eligible = {rule: sorted(fresh[rule] & eligible_set) for rule in engine.RULES}
    sensitivity = json.loads((sc.AUDIT / "variant_selection_sensitivity.json").read_text())["confirmed_sets"]
    name_map = {"R4_lowest_integer_position": "R4_first_by_coordinate"}
    stored_eligible = {rule: sorted(set(sensitivity[name_map.get(rule, rule)]) & eligible_set) for rule in engine.RULES}
    union_confirmed = set().union(*(set(v) for v in stored_eligible.values()))
    pool = sorted(eligible_set - union_confirmed)

    # Stored 120-gene result.
    stored = json.loads(sc.OUTPUT.read_text())
    distributions = {label: [row["macro_f1"] for row in rows] for label, rows in stored["draws"].items()}
    kw = stats.kruskal(*(distributions[rule] for rule in engine.RULES))
    raw = {}
    labels = list(engine.RULES)
    for i, left in enumerate(labels):
        for right in labels[i + 1:]:
            raw[f"{left}__vs__{right}"] = float(stats.mannwhitneyu(distributions[left], distributions[right], alternative="two-sided").pvalue)
        raw[f"{left}__vs__common_null"] = float(stats.mannwhitneyu(distributions[left], distributions["common_null"], alternative="two-sided").pvalue)
    holm = sc.holm(raw)
    rng = random.Random(sc.DRAW_SEED)
    regenerated_ok = True
    for rule in engine.RULES:
        for row in stored["draws"][rule]:
            genes = sorted(rng.sample(stored_eligible[rule], sc.COMMON_N))
            regenerated_ok &= genes == row["genes"]
    for row in stored["draws"]["common_null"]:
        genes = sorted(rng.sample(pool, sc.COMMON_N))
        regenerated_ok &= genes == row["genes"]

    checks = []

    def check(name, observed, expected):
        checks.append({"name": name, "observed": observed, "expected": expected, "passed": bool(observed == expected)})

    check("frozen_GBM_genes", len(frozen), EXPECTED["frozen_GBM_genes"])
    check("frozen_GBM_counts_R1_R2_R3_R4_at_0.564", wanted["GBM_frozen"]["counts_R1_R2_R3_R4"], EXPECTED["frozen_GBM_counts_R1_R2_R3_R4"])
    check("GBM_rule_dependent_R1_at_0.564", wanted["GBM_frozen"]["rule_dependent_R1"], EXPECTED["GBM_rule_dependent_R1"])
    check("GBM_rule_dependent_R1_percent_at_0.564", format(100 * wanted["GBM_frozen"]["rule_dependent_R1_share"], ".1f"), EXPECTED["GBM_rule_dependent_R1_percent"])
    check("common_universe_genes", len(common), EXPECTED["common_universe_genes"])
    for disease, expected in EXPECTED["common_fold_2dp"].items():
        check(disease + "_common_fold_R2_over_R3_at_0.564", format(wanted[disease + "_common"]["fold_spread_R2_over_R3"], ".2f"), expected)
    check("eligible_universe_size", len(eligible), EXPECTED["eligible_universe"])
    check("model_eligible_R1_R2_R3_R4_fresh_engine", [len(fresh_eligible[r]) for r in engine.RULES[:4]], EXPECTED["model_eligible_R1_R2_R3_R4"])
    check("model_eligible_R1_R2_R3_R4_stored_sets", [len(stored_eligible[r]) for r in engine.RULES[:4]], EXPECTED["model_eligible_R1_R2_R3_R4"])
    check("model_eligible_sets_fresh_equal_stored", all(fresh_eligible[r] == stored_eligible[r] for r in engine.RULES), True)
    check("baseline_pool_size", len(pool), EXPECTED["baseline_pool"])
    check("baseline_pool_equals_stored_first_20", pool[:20], stored["pool_first_20"])
    check("stored_draws_regenerate_from_seed_260918", regenerated_ok, True)
    check("size_controlled_kruskal_p_recomputed_equals_stored", float(kw.pvalue), stored["kruskal_wallis"]["p_value"])
    check("size_controlled_holm_recomputed_equals_stored", holm, stored["pairwise_holm_p"])
    recomputed_means = {label: float(sum(v) / len(v)) for label, v in distributions.items()}
    stored_means = {label: row["mean"] for label, row in stored["summary"].items()}
    check("size_controlled_means_recomputed_equal_stored",
          {k: round(v, 12) for k, v in recomputed_means.items()},
          {k: round(v, 12) for k, v in stored_means.items()})
    after = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    check("protected_inputs_unchanged", after, before)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "git_sha": git_sha(),
        "requested_threshold": 0.564,
        "configured_threshold": engine.frozen_threshold(),
        "pipeline": "scripts.run_reviewer_revision.main (existing code; output writer redirected only)",
        "pipeline_output": generated,
        "results": results,
        "model_eligible": {
            "eligible_universe_size": len(eligible),
            "counts_by_rule_fresh_engine_0.564": {r: len(fresh_eligible[r]) for r in engine.RULES},
            "counts_by_rule_stored_sets": {r: len(stored_eligible[r]) for r in engine.RULES},
            "stored_sets_source": "reports/cpu-run/audit/variant_selection_sensitivity.json:confirmed_sets",
            "baseline_pool_size": len(pool),
            "baseline_pool_first_20": pool[:20],
        },
        "size_controlled_120": {
            "source": str(sc.OUTPUT.relative_to(ROOT)),
            "source_sha256": digest(sc.OUTPUT),
            "mean_macro_f1": stored_means,
            "kruskal_wallis_p_stored": stored["kruskal_wallis"]["p_value"],
            "kruskal_wallis_statistic_stored": stored["kruskal_wallis"]["statistic"],
            "kruskal_wallis_p_recomputed": float(kw.pvalue),
            "holm_p_stored": stored["pairwise_holm_p"],
            "unique_panels_scored_stored": stored["unique_panels_scored"],
        },
        "checks": checks,
        "pass_count": sum(c["passed"] for c in checks),
        "fail_count": sum(not c["passed"] for c in checks),
        "protected_input_sha256": before,
        "status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
        "scope": "Rule pipeline from source tables plus stored 120-gene scores; no encoder rerun in this gate.",
    }
    with target.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({k: payload[k] for k in ("status", "pass_count", "fail_count", "git_sha")}, indent=2))
    for c in checks:
        print(("PASS " if c["passed"] else "FAIL ") + c["name"])
    return 0 if payload["fail_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
