#!/usr/bin/env python3
"""Run patient-level inference on completed cross-cohort prediction ledgers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.cross_cohort_significance import (
    compare_cross_cohort_arms,
    load_prediction_ledger,
)
from gbm_study.plain_english import write_json_with_explanation


def run(
    runs_path: Path,
    output: Path,
    *,
    repository_root: Path,
    target_arm: str,
    comparator_arms: list[str] | None,
    bootstrap_replicates: int,
    permutation_replicates: int,
    seed: int,
    minimum_seeds: int,
) -> dict[str, Any]:
    ledger, provenance = load_prediction_ledger(runs_path, repository_root=repository_root)
    result = compare_cross_cohort_arms(
        ledger,
        target_arm=target_arm,
        comparator_arms=comparator_arms,
        bootstrap_replicates=bootstrap_replicates,
        permutation_replicates=permutation_replicates,
        seed=seed,
        minimum_seeds=minimum_seeds,
    )
    result["provenance"] = provenance
    result["next_actions"] = [
        "Report the prespecified headline comparison with its confidence interval and Holm-adjusted p-value.",
        "Keep blocked comparisons labeled non-estimable; do not replace them with zero.",
    ]
    write_json_with_explanation(output, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--target-arm", default="confirmed_genes")
    parser.add_argument("--comparator-arm", action="append", dest="comparator_arms")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--permutation-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--minimum-seeds", type=int, default=3)
    args = parser.parse_args()
    try:
        result = run(
            args.runs,
            args.output,
            repository_root=args.repository_root,
            target_arm=args.target_arm,
            comparator_arms=args.comparator_arms,
            bootstrap_replicates=args.bootstrap_replicates,
            permutation_replicates=args.permutation_replicates,
            seed=args.seed,
            minimum_seeds=args.minimum_seeds,
        )
        exit_code = 0 if result.get("headline", {}).get("status") == "completed" else 2
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        result = {
            "status": "completed_with_blockers",
            "headline": {"status": "blocked", "reason": str(exc)},
            "blockers": [str(exc)],
        }
        write_json_with_explanation(args.output, result)
        exit_code = 2
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
