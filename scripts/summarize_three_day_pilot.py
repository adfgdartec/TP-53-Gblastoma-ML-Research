#!/usr/bin/env python3
"""Summarize the frozen three-day pilot without promoting it to full scale."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np

from experiments.week3 import completed_run_records
from gbm_study.plain_english import write_json_with_explanation


def _interval(bootstrap: Mapping[str, Any], metric: str, bound: str) -> float | None:
    """Return one patient-bootstrap bound, or None when the metric was not estimable."""
    value = bootstrap.get(metric)
    if not isinstance(value, Mapping) or value.get(bound) is None:
        return None
    return float(value[bound])


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def summarize(
    week3_dir: Path,
    evaluation_dir: Path,
    output: Path,
    *,
    expected_scope: str | None = "pilot_feasibility_not_full_cohort",
) -> dict[str, Any]:
    """Summarize one Week 3 matrix directory.

    The scope guard exists so a pilot is never written up as a full-cohort
    result. Pinning it to the pilot string alone also refused every other
    legitimate run, so the scope is now a parameter: pass the scope the caller
    expects, or ``None`` to summarize whatever the manifest declares. Either way
    the scope that was summarized is recorded in the output.
    """
    manifest = json.loads((week3_dir / "manifest.json").read_text(encoding="utf-8"))
    scope = str(manifest.get("analysis_scope", "unknown"))
    if expected_scope is not None and scope != expected_scope:
        raise ValueError(
            f"Manifest declares analysis_scope {scope!r}, not the expected "
            f"{expected_scope!r}. Pass --scope to summarize it deliberately."
        )
    evaluation = json.loads((evaluation_dir / "summary.json").read_text(encoding="utf-8"))
    metrics_by_run = {
        str(row["run_id"]): row
        for row in evaluation.get("runs", [])
        if row.get("status") == "completed"
    }
    metric_rows: list[dict[str, Any]] = []
    ranking_values: dict[tuple[str, str, str], list[tuple[float, int]]] = defaultdict(list)
    variance_by_arm: dict[str, list[float]] = defaultdict(list)
    for run in completed_run_records(week3_dir) or manifest.get("runs", []):
        if run.get("status") != "completed":
            continue
        run_id = str(run["run_id"])
        evaluated = metrics_by_run.get(run_id)
        if evaluated is None:
            continue
        arm = str(run["ablation"]["name"])
        point = evaluated["metrics"]["point_estimate"]
        bootstrap = evaluated["metrics"].get("bootstrap", {})
        metric_rows.append(
            {
                "run_id": run_id,
                "arm": arm,
                "seed": int(run["seed"]),
                "macro_f1": float(point["macro_f1"]),
                "balanced_accuracy": float(point["balanced_accuracy"]),
                "macro_f1_ci_2_5": _interval(bootstrap, "macro_f1", "ci_2_5"),
                "macro_f1_ci_97_5": _interval(bootstrap, "macro_f1", "ci_97_5"),
                "balanced_accuracy_ci_2_5": _interval(bootstrap, "balanced_accuracy", "ci_2_5"),
                "balanced_accuracy_ci_97_5": _interval(bootstrap, "balanced_accuracy", "ci_97_5"),
                "n_input_genes": int(run["n_input_genes"]),
                "n_final_mask_genes": int(run["n_final_mask_genes"]),
            }
        )
        for row in _rows(Path(str(run["artifacts"]["rankings"]))):
            ranking_values[(arm, str(row["state"]), str(row["gene"]))].append(
                (float(row["score"]), int(row["rank"]))
            )
        with np.load(Path(str(run["artifacts"]["embeddings"])), allow_pickle=False) as saved:
            if "embedding_variance" in saved.files:
                variance_by_arm[arm].append(float(np.asarray(saved["embedding_variance"]).mean()))

    expected_runs = 12
    if not metric_rows:
        raise ValueError("No evaluated pilot runs are available")
    by_arm: dict[str, dict[str, Any]] = {}
    for arm in ("all_on", "validator_off", "grn_off", "mc_dropout_off"):
        selected = [row for row in metric_rows if row["arm"] == arm]
        by_arm[arm] = {
            "completed_seeds": [row["seed"] for row in selected],
            "macro_f1": {
                "values": [row["macro_f1"] for row in selected],
                "mean": mean(row["macro_f1"] for row in selected) if selected else None,
                "standard_deviation": (
                    stdev(row["macro_f1"] for row in selected) if len(selected) > 1 else None
                ),
            },
            "balanced_accuracy": {
                "values": [row["balanced_accuracy"] for row in selected],
                "mean": (mean(row["balanced_accuracy"] for row in selected) if selected else None),
                "standard_deviation": (
                    stdev(row["balanced_accuracy"] for row in selected)
                    if len(selected) > 1
                    else None
                ),
            },
            "mean_embedding_variance": (
                mean(variance_by_arm[arm]) if variance_by_arm.get(arm) else None
            ),
            "n_input_genes": sorted({row["n_input_genes"] for row in selected}),
            "n_final_mask_genes": sorted({row["n_final_mask_genes"] for row in selected}),
        }

    lookup = {(row["arm"], row["seed"]): row for row in metric_rows}
    paired: dict[str, Any] = {}
    for comparison, ablated in (
        ("validator_on_minus_off", "validator_off"),
        ("grn_on_minus_off", "grn_off"),
        ("mc_on_minus_off", "mc_dropout_off"),
    ):
        values = [
            lookup[("all_on", seed)]["macro_f1"] - lookup[(ablated, seed)]["macro_f1"]
            for seed in (17, 42, 101)
            if ("all_on", seed) in lookup and (ablated, seed) in lookup
        ]
        paired[comparison] = {
            "macro_f1_differences": values,
            "mean_difference": mean(values) if values else None,
            "standard_deviation": stdev(values) if len(values) > 1 else None,
            "interpretation": "Positive means the enabled component had higher pilot macro-F1.",
        }

    top_rankings: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    arms = sorted({key[0] for key in ranking_values})
    states = sorted({key[1] for key in ranking_values})
    for arm in arms:
        for state in states:
            values = [
                {
                    "gene": gene,
                    "mean_score": mean(score for score, _ in observations),
                    "mean_rank": mean(rank for _, rank in observations),
                    "seeds": len(observations),
                }
                for (candidate_arm, candidate_state, gene), observations in ranking_values.items()
                if candidate_arm == arm and candidate_state == state
            ]
            top_rankings[arm][state] = sorted(
                values, key=lambda row: (-float(row["mean_score"]), str(row["gene"]))
            )[:10]

    output.mkdir(parents=True, exist_ok=True)
    with (output / "pilot_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "run_id",
                "arm",
                "seed",
                "macro_f1",
                "macro_f1_ci_2_5",
                "macro_f1_ci_97_5",
                "balanced_accuracy",
                "balanced_accuracy_ci_2_5",
                "balanced_accuracy_ci_97_5",
                "n_input_genes",
                "n_final_mask_genes",
            ],
        )
        writer.writeheader()
        writer.writerows(metric_rows)
    result = {
        "status": "completed" if len(metric_rows) == expected_runs else "completed_with_blockers",
        "analysis_scope": scope,
        "publication_ready": bool(manifest.get("publication_ready", False)),
        "completed_evaluated_runs": len(metric_rows),
        "expected_runs": expected_runs,
        "arm_summaries": by_arm,
        "paired_component_differences": paired,
        "top_ranked_genes": dict(top_rankings),
        "artifacts": {"metrics_csv": str(output / "pilot_metrics.csv")},
        "limitations": [
            f"Analysis scope as declared by the run manifest: {scope}.",
            "Only two test patients are available, so confidence intervals are exploratory.",
            "Four-gene validator evidence has incomplete publication provenance.",
            "Three seeds quantify run variation but do not overcome the small patient sample.",
            "Validator-on arms classify with only the validator-confirmed genes, so they carry a "
            "much smaller gene set than validator-off; read the paired validator difference "
            "together with the size-matched shuffled-gene control, not on its own.",
        ],
    }
    write_json_with_explanation(output / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--week3-dir", type=Path, default=Path("reports/three-day-pilot/week3_experiments")
    )
    parser.add_argument(
        "--evaluation-dir", type=Path, default=Path("reports/three-day-pilot/week3_evaluation")
    )
    parser.add_argument("--output", type=Path, default=Path("reports/three-day-pilot/summary"))
    parser.add_argument(
        "--scope",
        default="pilot_feasibility_not_full_cohort",
        help="analysis_scope the manifest must declare, or 'any' to accept whatever it declares.",
    )
    args = parser.parse_args()
    expected = None if args.scope == "any" else args.scope
    try:
        result = summarize(
            args.week3_dir, args.evaluation_dir, args.output, expected_scope=expected
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        result = {
            "status": "failed",
            "analysis_scope": args.scope,
            "publication_ready": False,
            "reason": str(exc),
        }
        write_json_with_explanation(args.output / "summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
