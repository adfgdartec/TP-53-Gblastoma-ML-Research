#!/usr/bin/env python3
"""Evaluate every completed Week 3 prediction artifact with patient bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.reporting import run_evaluation
from experiments.week3 import completed_run_records
from gbm_study.plain_english import write_json_with_explanation


def evaluate_matrix(
    week3_dir: Path,
    *,
    splits: Path,
    config: Path,
    output: Path,
) -> dict[str, Any]:
    manifest_path = week3_dir / "manifest.json"
    if not manifest_path.is_file():
        result = {
            "status": "completed_with_blockers",
            "evaluated_runs": 0,
            "reason": f"Week 3 manifest is absent: {manifest_path}",
            "runs": [],
        }
        write_json_with_explanation(output / "summary.json", result)
        return result
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest.get("runs"), list):
        raise ValueError("Week 3 manifest has no run ledger")
    # Per-run records win: a manifest written by a partial --ablation invocation
    # lists only that invocation's arms.
    runs: list[Any] = completed_run_records(week3_dir) or manifest["runs"]
    records: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, dict) or run.get("status") != "completed":
            continue
        run_id = str(run["run_id"])
        prediction_value = run.get("artifacts", {}).get("predictions")
        predictions = (
            Path(str(prediction_value))
            if prediction_value
            else week3_dir / run_id / "predictions.jsonl"
        )
        if not predictions.is_file():
            records.append(
                {
                    "status": "blocked",
                    "run_id": run_id,
                    "reason": f"Prediction artifact is absent: {predictions}",
                }
            )
            continue
        run_output = output / run_id
        evaluation_manifest = run_evaluation(predictions, splits, config, run_output)
        metrics = json.loads((run_output / "metrics.json").read_text(encoding="utf-8"))
        records.append(
            {
                "status": "completed",
                "run_id": run_id,
                "seed": run.get("seed"),
                "ablation": run.get("ablation"),
                "metrics": metrics,
                "evaluation_manifest": evaluation_manifest,
            }
        )
    completed = sum(row["status"] == "completed" for row in records)
    result = {
        "status": (
            "completed" if completed and completed == len(records) else "completed_with_blockers"
        ),
        "week3_manifest": str(manifest_path),
        "analysis_scope": str(manifest.get("analysis_scope", "full_scale")),
        "publication_ready": bool(manifest.get("publication_ready", True)),
        "evaluated_runs": completed,
        "eligible_completed_runs": sum(
            isinstance(run, dict) and run.get("status") == "completed" for run in runs
        ),
        "runs": records,
    }
    if not completed:
        result["reason"] = "No completed Week 3 prediction artifacts are available"
    write_json_with_explanation(output / "summary.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--week3-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/evaluation.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = evaluate_matrix(
            args.week3_dir,
            splits=args.splits,
            config=args.config,
            output=args.output,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        result = {"status": "failed", "reason": str(exc), "evaluated_runs": 0}
        write_json_with_explanation(args.output / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if str(result.get("status", "")).startswith("completed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
