#!/usr/bin/env python3
"""Produce paper-ready independent ClinVar/DMS and abstention metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from evaluation.external_validator import (
    discover_inputs,
    evaluate_abstention,
    evaluate_variant_source,
    read_table,
    select_discovered,
    sha256,
)
from evaluation.metrics import non_estimable


def _write_csv(path: Path, frames: list[pd.DataFrame], columns: list[str]) -> None:
    usable = [frame for frame in frames if not frame.empty]
    output = (
        pd.concat(usable, ignore_index=True, sort=False)
        if usable
        else pd.DataFrame(columns=columns)
    )
    output.to_csv(path, index=False)


def _plot_calibration(path: Path, calibration: pd.DataFrame) -> dict[str, Any]:
    if calibration.empty:
        return non_estimable("calibration_plot", "no_probability_calibration_rows")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return non_estimable("calibration_plot", "matplotlib_not_installed")
    figure, axis = plt.subplots(figsize=(5.5, 5.0))
    axis.plot([0, 1], [0, 1], linestyle="--", color="0.55", label="perfect calibration")
    for source, group in calibration.groupby("source", sort=True):
        axis.plot(
            group["mean_probability"],
            group["observed_fraction"],
            marker="o",
            linewidth=1.8,
            label=str(source),
        )
    axis.set(
        xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed fraction"
    )
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)
    return {"status": "estimated", "path": str(path)}


def run(
    *,
    output: Path,
    search_root: Path,
    clinvar_path: Path | None,
    dms_path: Path | None,
    abstention_path: Path | None,
    clinvar_score_direction: str,
    dms_score_direction: str,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    discovered = discover_inputs(search_root)
    selected: dict[str, Path | None] = {}
    discovery_notes: dict[str, str] = {}
    for name, explicit in (
        ("clinvar", clinvar_path),
        ("dms", dms_path),
        ("abstention", abstention_path),
    ):
        selected[name], note = select_discovered(explicit, discovered[name])
        if note is not None:
            discovery_notes[name] = note

    variant_results: dict[str, Any] = {}
    normalized_variants: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    provenance: dict[str, Any] = {}
    metric_rows: list[dict[str, Any]] = []
    for index, (source, direction) in enumerate(
        (("clinvar", clinvar_score_direction), ("dms", dms_score_direction))
    ):
        path = selected[source]
        if path is None:
            result = {
                **non_estimable("variant_auroc", "independent_input_file_absent_or_ambiguous"),
                "source": source,
                "discovery": discovery_notes.get(source),
            }
            normalized = pd.DataFrame()
            calibration = pd.DataFrame()
        elif not path.is_file():
            result = {
                **non_estimable("variant_auroc", "configured_input_file_not_found"),
                "source": source,
                "path": str(path),
            }
            normalized = pd.DataFrame()
            calibration = pd.DataFrame()
        else:
            provenance[source] = {"path": str(path), "sha256": sha256(path)}
            result, normalized, calibration = evaluate_variant_source(
                read_table(path),
                source,
                score_direction=direction,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed + index,
            )
        variant_results[source] = result
        normalized_variants.append(normalized)
        calibration_frames.append(calibration)
        metric_rows.append(
            {
                "endpoint": "variant_auroc",
                "group_or_source": source,
                "status": result["status"],
                "value": result.get("value"),
                "ci_lower": result.get("confidence_interval", {}).get("lower"),
                "ci_upper": result.get("confidence_interval", {}).get("upper"),
                "n": result.get("eligible_unique_variants"),
                "reason": result.get("reason"),
            }
        )

    abstention_result: dict[str, Any]
    abstention_normalized = pd.DataFrame()
    abstention_metrics = pd.DataFrame()
    abstention_calibration = pd.DataFrame()
    path = selected["abstention"]
    if path is None:
        abstention_result = {
            **non_estimable("abstention_accuracy", "independent_input_file_absent_or_ambiguous"),
            "discovery": discovery_notes.get("abstention"),
        }
    elif not path.is_file():
        abstention_result = {
            **non_estimable("abstention_accuracy", "configured_input_file_not_found"),
            "path": str(path),
        }
    else:
        provenance["abstention"] = {"path": str(path), "sha256": sha256(path)}
        (
            abstention_result,
            abstention_normalized,
            abstention_metrics,
            abstention_calibration,
        ) = evaluate_abstention(
            read_table(path), bootstrap_iterations=bootstrap_iterations, seed=seed + 2
        )
    if not abstention_metrics.empty:
        for row in abstention_metrics.to_dict("records"):
            metric_rows.append(
                {
                    "endpoint": "abstention_accuracy",
                    "group_or_source": row["group"],
                    "status": row["status"],
                    "value": row.get("accuracy"),
                    "ci_lower": row.get("ci_lower"),
                    "ci_upper": row.get("ci_upper"),
                    "n": row.get("n_candidates"),
                    "reason": row.get("reason"),
                }
            )
    else:
        metric_rows.append(
            {
                "endpoint": "abstention_accuracy",
                "group_or_source": "all_requested_groups",
                "status": abstention_result["status"],
                "reason": abstention_result.get("reason"),
            }
        )
    calibration_frames.append(abstention_calibration)

    _write_csv(
        output / "variant_predictions_normalized.csv",
        normalized_variants,
        [
            "source",
            "variant_id",
            "gene",
            "mutation",
            "gold_label",
            "model_score",
            "score_for_auroc",
        ],
    )
    _write_csv(
        output / "abstention_predictions_normalized.csv",
        [abstention_normalized],
        [
            "candidate_id",
            "patient_id",
            "alteration_group",
            "gold_abstain",
            "predicted_abstain",
            "abstention_probability",
            "correct",
        ],
    )
    _write_csv(
        output / "paper_metrics.csv",
        [pd.DataFrame(metric_rows)],
        ["endpoint", "group_or_source", "status", "value", "ci_lower", "ci_upper", "n", "reason"],
    )
    _write_csv(
        output / "calibration_bins.csv",
        calibration_frames,
        [
            "source",
            "bin",
            "bin_lower",
            "bin_upper",
            "count",
            "mean_probability",
            "observed_fraction",
        ],
    )
    all_calibration = (
        pd.concat(
            [frame for frame in calibration_frames if not frame.empty],
            ignore_index=True,
            sort=False,
        )
        if any(not frame.empty for frame in calibration_frames)
        else pd.DataFrame()
    )
    plot = _plot_calibration(output / "calibration.png", all_calibration)
    estimated = [
        variant_results["clinvar"]["status"],
        variant_results["dms"]["status"],
        abstention_result["status"],
    ]
    result = {
        "status": "completed"
        if all(value == "estimated" for value in estimated)
        else "completed_with_blockers",
        "scientific_guardrail": "Independent labels are mandatory; validator outputs are never accepted as their own truth.",
        "variant_external_validation": variant_results,
        "abstention": abstention_result,
        "calibration_plot": plot,
        "provenance": provenance,
        "discovery": {key: [str(path) for path in values] for key, values in discovered.items()},
        "outputs": {
            "paper_metrics_csv": str(output / "paper_metrics.csv"),
            "calibration_bins_csv": str(output / "calibration_bins.csv"),
            "variant_predictions_csv": str(output / "variant_predictions_normalized.csv"),
            "abstention_predictions_csv": str(output / "abstention_predictions_normalized.csv"),
        },
        "bootstrap": {"iterations": bootstrap_iterations, "seed": seed},
    }
    (output / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/external_validator_metrics"))
    parser.add_argument("--search-root", type=Path, default=Path("data"))
    parser.add_argument("--clinvar", type=Path)
    parser.add_argument("--dms", type=Path)
    parser.add_argument("--abstention", type=Path)
    parser.add_argument(
        "--clinvar-score-direction",
        choices=("higher_positive", "lower_positive"),
        default="higher_positive",
    )
    parser.add_argument(
        "--dms-score-direction",
        choices=("higher_positive", "lower_positive"),
        default="higher_positive",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = run(
        output=args.output,
        search_root=args.search_root,
        clinvar_path=args.clinvar,
        dms_path=args.dms,
        abstention_path=args.abstention,
        clinvar_score_direction=args.clinvar_score_direction,
        dms_score_direction=args.dms_score_direction,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
