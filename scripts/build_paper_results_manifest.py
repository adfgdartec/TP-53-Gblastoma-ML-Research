#!/usr/bin/env python3
"""Compile all paper-facing result contracts into one honest readiness manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.paper_results_manifest import build_paper_results_manifest
from gbm_study.plain_english import write_json_with_explanation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--week3", type=Path, default=Path("reports/week3_adit/experiments/manifest.json")
    )
    parser.add_argument(
        "--cross-cohort", type=Path, default=Path("reports/cross_cohort_combined/results.json")
    )
    parser.add_argument(
        "--significance", type=Path, default=Path("reports/cross_cohort_combined/significance.json")
    )
    parser.add_argument(
        "--cohort-characteristics",
        type=Path,
        default=Path("reports/cohort_characteristics_manifest.json"),
    )
    parser.add_argument(
        "--validator", type=Path, default=Path("reports/stage34/combined_full_candidate_run.json")
    )
    parser.add_argument(
        "--validator-ablations",
        type=Path,
        default=Path("reports/validator_evidence_ablations/results.json"),
    )
    parser.add_argument(
        "--external-validator",
        type=Path,
        default=Path("reports/external_validator_metrics/results.json"),
    )
    parser.add_argument("--required-cross-endpoint", default="patient_level_IDH_mutation_status")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    sources = {
        "week3": args.week3,
        "cross_cohort": args.cross_cohort,
        "significance": args.significance,
        "cohort_characteristics": args.cohort_characteristics,
        "validator": args.validator,
        "validator_ablations": args.validator_ablations,
        "external_validator": args.external_validator,
    }
    result = build_paper_results_manifest(
        sources,
        required_cross_endpoint=args.required_cross_endpoint,
        alpha=args.alpha,
    )
    write_json_with_explanation(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
