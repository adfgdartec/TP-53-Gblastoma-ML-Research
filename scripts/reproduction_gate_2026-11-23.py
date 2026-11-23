"""Part 0 reproduction gate for the mentor review of 23 November 2026.

Three reruns from current inputs, none of which edits an older script:

1. scripts/reproduction_gate_2026-11-11.py:main with its output directory and
   suffix redirected. This reruns the rule pipeline from the mutation and
   AlphaMissense tables and checks R1-R4 = 282/437/169/278, 113 rule-dependent
   (40.1%), 961-universe folds 2.79/9.19/32.79, model-eligible counts
   250/395/152/246 and the stored 120-gene result (rule and null means,
   Kruskal-Wallis p, Holm p, draws regenerated from seed 260918).
2. scripts/run_second_validator_2026-11-11.py:main with its output paths
   redirected; the fresh JSON is compared value by value with the stored
   second_validator_2026-11-11.json.
3. scripts/run_expression_matched_classification_2026-11-11.py:report with its
   output paths redirected; it recomputes every statistic from the stored plan
   and checkpoints, and the fresh JSON is compared value by value with the
   stored expression_matched_classification_2026-11-11.json.

The frozen-list folds 2.59/8.72/28.00 are checked from the pipeline output.
Usage: .venv-scgpt/bin/python scripts/reproduction_gate_2026-11-23.py [--label start|end]
Existing files are never overwritten.
"""
from __future__ import annotations

import argparse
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
OLD = ROOT / "reports/mentor_revision_2026-11-11"
SUFFIX = "_2026-11-23"

# Keys that legitimately differ between two runs (time stamps, commit, output path).
VOLATILE = {"generated_utc", "git_sha", "report_generated_utc", "report_git_sha"}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def diff(a, b, path="") -> list[str]:
    """Exact structural comparison; returns the JSON paths that differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key in VOLATILE:
                continue
            if key not in a or key not in b:
                out.append(f"{path}/{key} (missing on one side)")
            else:
                out.extend(diff(a[key], b[key], f"{path}/{key}"))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} (length {len(a)} != {len(b)})"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(diff(x, y, f"{path}/{i}"))
        return out
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", choices=("start", "end"), default="start")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.label == "start" else "_end"
    target = OUT / f"reproduction_gate{tag}{SUFFIX}.json"
    if target.exists():
        raise FileExistsError(target)
    checks: list[dict] = []

    def check(name, observed, expected):
        checks.append({"name": name, "observed": observed, "expected": expected, "passed": bool(observed == expected)})

    # ---------------------------------------------------------------- 1. rule gate
    from scripts import run_pi_revision_analyses as engine
    from scripts import run_reviewer_revision as revision

    gate = load("gate_2026_11_11", ROOT / "scripts/reproduction_gate_2026-11-11.py")
    gate.OUT = OUT
    gate.SUFFIX = "_rules" + SUFFIX
    # Capture each cohort's full scored list as the pipeline loads it (the 11 Nov
    # gate wraps this loader the same way and restores whatever it found).
    grouped: dict[str, dict] = {}
    loader = revision.candidate_variants

    def capture(path, disease, candidates, am):
        value = loader(path, disease, candidates, am)
        grouped[disease] = value
        return value

    revision.candidate_variants = capture
    argv = sys.argv
    sys.argv = [argv[0], "--label", args.label]
    try:
        gate_code = gate.main()
    finally:
        sys.argv = argv
        revision.candidate_variants = loader
    gate_file = OUT / (f"reproduction_gate_rules{SUFFIX}.json" if args.label == "start" else f"reproduction_gate_end_rules{SUFFIX}.json")
    gate_payload = json.loads(gate_file.read_text())
    for c in gate_payload["checks"]:
        checks.append({**c, "name": "rule_gate/" + c["name"]})
    frozen = gate_payload["results"]["0.564"]["GBM_frozen"]
    full_lists = {}
    for disease in ("GBM", "LUAD", "SKCM"):
        sets = engine.confirmed_sets(grouped[disease], 0.564)
        r2, r3 = len(sets[engine.RULES[1]]), len(sets[engine.RULES[2]])
        full_lists[disease] = {"scored_genes": len(grouped[disease]), "R2": r2, "R3": r3, "fold_R2_over_R3": r2 / r3}
    frozen_folds = {d: format(v["fold_R2_over_R3"], ".2f") for d, v in full_lists.items()}
    stored_fold_source = "engine.confirmed_sets on each cohort's full scored list captured from scripts.run_reviewer_revision.candidate_variants during the rule-gate rerun"
    check("full_list_scored_genes_GBM_LUAD_SKCM", {d: v["scored_genes"] for d, v in full_lists.items()},
          {"GBM": 1082, "LUAD": 982, "SKCM": 1049})
    check("frozen_list_fold_R2_over_R3_2dp_GBM_LUAD_SKCM",
          frozen_folds, {"GBM": "2.59", "LUAD": "8.72", "SKCM": "28.00"})

    # ---------------------------------------------------------- 2. second validator
    sv = load("second_validator_2026_11_11", ROOT / "scripts/run_second_validator_2026-11-11.py")
    sv.OUT_DIR = OUT
    sv.OUT_JSON = OUT / f"second_validator_rerun{tag}{SUFFIX}.json"
    sv.OUT_LOG = OUT / f"second_validator_rerun{tag}{SUFFIX}.log"
    sv_code = sv.main()
    fresh_sv = json.loads(sv.OUT_JSON.read_text())
    stored_sv = json.loads((OLD / "second_validator_2026-11-11.json").read_text())
    sv_diff = diff(fresh_sv, stored_sv)
    check("second_validator_rerun_exit_code", sv_code, 0)
    check("second_validator_rerun_equals_stored_except_timestamps_and_sha", sv_diff, [])
    d4 = fresh_sv["D4_D5_D6_rule_analysis"]["gene_sets"]
    esm_961 = {c: format(d4["set_ii_paired_universe_ge1_both_scored_variant_in_all_three_cohorts"]["cohorts"][c]["scorings"]["ESM1b"]["fold_R2_over_R3"], ".2f")
               for c in ("GBM", "LUAD", "SKCM")}
    esm_frozen = format(d4["set_i_GBM_frozen_with_ge1_both_scored_variant"]["cohorts"]["GBM"]["scorings"]["ESM1b"]["fold_R2_over_R3"], ".2f")
    check("ESM1b_fold_961_2dp", esm_961, {"GBM": "2.26", "LUAD": "6.07", "SKCM": "14.48"})
    check("ESM1b_fold_frozen_GBM_2dp", esm_frozen, "2.07")

    # ------------------------------------------------------ 3. expression-matched
    em = load("expression_matched_2026_11_11", ROOT / "scripts/run_expression_matched_classification_2026-11-11.py")
    em.OUT = OUT
    em.SUFFIX = f"_rerun{tag}{SUFFIX}"
    em.RESULT = OUT / f"expression_matched_classification_rerun{tag}{SUFFIX}.json"
    plan_sha_expected = (OLD / "expression_matched_panels_2026-11-11.sha256.txt").read_text().split()[0]
    check("expression_matched_plan_sha256_matches_sidecar", digest(em.PLAN), plan_sha_expected)
    em_code = em.report(argparse.Namespace(overwrite_own=False))
    fresh_em = json.loads(em.RESULT.read_text())
    stored_em = json.loads((OLD / "expression_matched_classification_2026-11-11.json").read_text())
    em_diff = diff(fresh_em, stored_em)
    check("expression_matched_report_exit_code", em_code, 0)
    check("expression_matched_rerun_equals_stored_except_timestamps_and_sha", em_diff, [])
    prim = fresh_em["B6_designs"]["primary"]["rules"]
    r1 = prim["R1_most_recurrent"]
    check("primary_R1_paired_diff_4dp", format(r1["paired_diff_mean"], ".4f"), "0.0122")
    check("primary_R1_ci95_4dp", [format(v, ".4f") for v in r1["paired_diff_ci95_bootstrap"]], ["0.0051", "0.0195"])
    check("primary_R2_not_significant_holm", prim["R2_highest_pathogenicity"]["wilcoxon_p_holm"] >= 0.05, True)
    check("primary_R4_not_significant_holm", prim["R4_lowest_integer_position"]["wilcoxon_p_holm"] >= 0.05, True)
    check("primary_R5_holm_p_2sf", format(prim["R5_any_variant_passes"]["wilcoxon_p_holm"], ".1e"), "3.3e-05")
    check("common_support_R1_paired_diff_4dp",
          format(fresh_em["B6_designs"]["iii"]["rules"]["R1_most_recurrent"]["paired_diff_mean"], ".4f"), "-0.0076")

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "rule_gate_file": str(gate_file.relative_to(ROOT)),
        "rule_gate_exit_code": gate_code,
        "frozen_list_folds_source": stored_fold_source,
        "second_validator_rerun_file": str(sv.OUT_JSON.relative_to(ROOT)),
        "second_validator_differences": sv_diff,
        "expression_matched_rerun_file": str(em.RESULT.relative_to(ROOT)),
        "expression_matched_differences": em_diff,
        "values": {
            "frozen_GBM_R1_R2_R3_R4": frozen["counts_R1_R2_R3_R4"],
            "frozen_GBM_rule_dependent_R1": frozen["rule_dependent_R1"],
            "frozen_GBM_rule_dependent_R1_share": frozen["rule_dependent_R1_share"],
            "common_961_fold_R2_over_R3": {c: gate_payload["results"]["0.564"][c + "_common"]["fold_spread_R2_over_R3"] for c in ("GBM", "LUAD", "SKCM")},
            "frozen_list_fold_R2_over_R3_2dp": frozen_folds,
            "full_lists_at_0.564": full_lists,
            "model_eligible_counts": gate_payload["model_eligible"]["counts_by_rule_fresh_engine_0.564"],
            "size_controlled_120": gate_payload["size_controlled_120"],
            "ESM1b_fold_961_2dp": esm_961,
            "ESM1b_fold_frozen_GBM_2dp": esm_frozen,
            "expression_matched_primary": {r: {k: prim[r][k] for k in ("paired_diff_mean", "paired_diff_ci95_bootstrap", "wilcoxon_p_holm")} for r in prim},
            "expression_matched_common_support_R1_paired_diff": fresh_em["B6_designs"]["iii"]["rules"]["R1_most_recurrent"]["paired_diff_mean"],
        },
        "checks": checks,
        "pass_count": sum(c["passed"] for c in checks),
        "fail_count": sum(not c["passed"] for c in checks),
        "status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
    }
    with target.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: payload[k] for k in ("status", "pass_count", "fail_count", "git_sha")}, indent=2))
    for c in checks:
        print(("PASS " if c["passed"] else "FAIL ") + c["name"] + ("" if c["passed"] else f"  observed={c['observed']!r} expected={c['expected']!r}"))
    return 0 if payload["fail_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
