#!/usr/bin/env python3
"""Print one concise status row for every independent paper workstream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PILOT_TASKS = {
    "cpu_benchmark": "cpu/scgpt_benchmark.json",
    "runtime_projection": "cpu/runtime_projection.json",
    "scgpt_week3_matrix": "week3_experiments/manifest.json",
    "week3_evaluation": "week3_evaluation/summary.json",
    "pilot_summary": "summary/summary.json",
    "size_matched_control": "size_matched_control/size_matched_control.json",
    "validator_evidence_ablations": "validator_evidence_ablations.json",
    "external_validator": "external_validator/results.json",
    "cross_cohort_pilot": "cross_cohort_pilot/results.json",
    "cross_cohort_significance": "cross_cohort_pilot/significance.json",
    "paper_results_manifest": "paper_results.json",
}

TASKS = {
    "cohort_characteristics": "cohort_characteristics/manifest.json",
    "donor_batch_audit": "donor_batch_audit/donor_batch_audit.json",
    "mutation_join": "stage34/patient_gene_mutation_join.json",
    "mutation_join_coverage": "stage34/mutation_join_coverage.json",
    "stage34_validator": "stage34/results.json",
    "validator_evidence_ablations": "stage34/evidence_ablations.json",
    "external_validator": "external_validator/results.json",
    "scgpt_week3_matrix": "week3_experiments/manifest.json",
    "week3_evaluation": "week3_evaluation/summary.json",
    "cross_cohort": "cross_cohort/results.json",
    "cross_cohort_significance": "cross_cohort/significance.json",
    "paper_results_manifest": "paper_results.json",
}


def _details(payload: dict[str, Any]) -> dict[str, Any]:
    wanted = (
        "scientifically_complete",
        "completed_runs",
        "blocked_runs",
        "evaluated_runs",
        "candidate_count",
        "joined_patients",
        "genes",
        "endpoint",
        "result_call",
        "paper_ready",
        "completed_evaluated_runs",
    )
    result = {key: payload[key] for key in wanted if key in payload}
    if isinstance(payload.get("bucket_counts"), dict):
        result["bucket_counts"] = payload["bucket_counts"]
    if isinstance(payload.get("blockers"), list):
        result["blocker_count"] = len(payload["blockers"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("reports/paper-final"))
    parser.add_argument(
        "--layout",
        choices=("full", "pilot"),
        default="full",
        help="Artifact layout: the full paper pipeline, or the three-day pilot run tree.",
    )
    args = parser.parse_args()
    tasks = PILOT_TASKS if args.layout == "pilot" else TASKS
    rows: list[dict[str, Any]] = []
    for task, relative in tasks.items():
        path = args.run_root / relative
        if not path.is_file():
            rows.append({"task": task, "status": "not_run", "artifact": str(path)})
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            rows.append(
                {
                    "task": task,
                    "status": "invalid_artifact",
                    "artifact": str(path),
                    "reason": str(exc),
                }
            )
            continue
        if not isinstance(payload, dict):
            rows.append({"task": task, "status": "invalid_artifact", "artifact": str(path)})
            continue
        rows.append(
            {
                "task": task,
                "status": str(payload.get("status", "status_missing")),
                "artifact": str(path),
                **_details(payload),
            }
        )
    print(
        json.dumps(
            {"run_root": str(args.run_root.resolve()), "layout": args.layout, "tasks": rows},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
