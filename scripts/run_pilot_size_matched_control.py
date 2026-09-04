#!/usr/bin/env python3
"""Run the size-matched shuffled-gene control for the pilot validator comparison.

The validator-on arms classify with only the validator-confirmed genes, so they
carry a much smaller gene panel than the validator-off arm. That makes the raw
validator-on minus validator-off difference uninterpretable on its own: it mixes
"which genes the validator kept" with "how few genes it kept". This control
holds the panel size fixed and shuffles the gene identities, exactly as the
cross-cohort analysis does, so the two questions separate.

Each control run is the ``validator_off`` ablation (GRN on, MC dropout on)
pointed at a seeded random panel of the same size as the confirmed panel. Every
other setting - cells, patients, folds, seeds, MC passes, checkpoint - is the
pilot configuration, unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from statistics import mean
from typing import Any

from experiments.week3 import Runner, run_matrix
from gbm_study.plain_english import write_json_with_explanation

CONFIRMED_OUTCOMES = ("destabilizing_driver", "functional_driver")


def _config(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore[import-untyped]

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Week 3 experiment config must be a YAML object")
    return value


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )


def run_control(
    config_path: Path,
    *,
    draws: int,
    seed: int,
    work_dir: Path,
    output: Path,
    confirmed_summary: Path | None,
    runner: Runner | None = None,
    keep_run_artifacts: bool = False,
) -> dict[str, Any]:
    if draws < 1:
        raise ValueError("draws must be positive")
    if runner is None:
        # Imported lazily so the control can be exercised without loading scGPT.
        from models.scgpt_internal import run_internal_cohort

        runner = run_internal_cohort
    config = _config(config_path)
    if str(config.get("analysis_scope")) != "pilot_feasibility_not_full_cohort":
        raise ValueError("This control only accepts the frozen three-day pilot configuration")
    candidates = _rows(Path(str(config["candidate_genes_path"])))
    outcomes = _rows(Path(str(config["validator_outcomes_path"])))
    outcome_by_gene = {str(row["gene"]).upper(): row for row in outcomes}
    confirmed = sorted(
        gene
        for gene, row in outcome_by_gene.items()
        if str(row.get("outcome")) in CONFIRMED_OUTCOMES
    )
    if not confirmed:
        raise ValueError(
            "No validator-confirmed genes; the size-matched control has no target size"
        )
    pool = sorted({str(row["gene"]).upper() for row in candidates} - set(confirmed))
    if len(pool) < len(confirmed):
        raise ValueError("Candidate pool is smaller than the confirmed panel")
    candidate_by_gene = {str(row["gene"]).upper(): row for row in candidates}

    rng = random.Random(seed)
    draw_records: list[dict[str, Any]] = []
    for index in range(1, draws + 1):
        genes = sorted(rng.sample(pool, len(confirmed)))
        draw_dir = work_dir / f"draw_{index:02d}"
        candidate_file = draw_dir / "candidates.jsonl"
        outcome_file = draw_dir / "validator_outcomes.jsonl"
        _write_rows(candidate_file, [candidate_by_gene[gene] for gene in genes])
        _write_rows(
            outcome_file, [outcome_by_gene[gene] for gene in genes if gene in outcome_by_gene]
        )
        draw_config = dict(config)
        draw_config["candidate_genes_path"] = str(candidate_file)
        draw_config["validator_outcomes_path"] = str(outcome_file)
        run_output = output / f"draw_{index:02d}"
        manifest = run_matrix(
            draw_config,
            runner,
            run_output,
            selected_ablations=["validator_off"],
        )
        runs = [run for run in manifest.get("runs", []) if run.get("status") == "completed"]
        macro_f1 = [float(run["metrics"]["macro_f1"]) for run in runs]
        balanced = [float(run["metrics"]["balanced_accuracy"]) for run in runs]
        draw_records.append(
            {
                "draw": index,
                "genes": genes,
                "status": manifest["status"],
                "completed_runs": len(runs),
                "seeds": [int(run["seed"]) for run in runs],
                "macro_f1_values": macro_f1,
                "balanced_accuracy_values": balanced,
                "mean_macro_f1": mean(macro_f1) if macro_f1 else None,
                "mean_balanced_accuracy": mean(balanced) if balanced else None,
                "manifest": str(run_output / "manifest.json") if keep_run_artifacts else None,
            }
        )
        if not keep_run_artifacts:
            # Every number a draw produces is already in the record above, so the
            # per-draw embeddings, rankings and predictions are pure file sprawl.
            shutil.rmtree(run_output, ignore_errors=True)
            shutil.rmtree(draw_dir, ignore_errors=True)

    usable = [record for record in draw_records if record["mean_macro_f1"] is not None]
    control_means = [float(record["mean_macro_f1"]) for record in usable]
    confirmed_mean: float | None = None
    if confirmed_summary is not None and confirmed_summary.is_file():
        summary = json.loads(confirmed_summary.read_text(encoding="utf-8"))
        value = summary.get("arm_summaries", {}).get("all_on", {}).get("macro_f1", {}).get("mean")
        if value is not None:
            confirmed_mean = float(value)

    comparison: dict[str, Any]
    if confirmed_mean is None or not control_means:
        comparison = {
            "status": "blocked",
            "reason": (
                "The confirmed-panel pilot summary is required to place the confirmed panel "
                "inside the shuffled-control distribution."
            ),
        }
    else:
        at_or_above = sum(1 for value in control_means if value >= confirmed_mean)
        # Add-one empirical p-value: the confirmed panel is one of the draws.
        p_value = (at_or_above + 1) / (len(control_means) + 1)
        comparison = {
            "status": "completed",
            "confirmed_panel_mean_macro_f1": confirmed_mean,
            "control_mean_macro_f1": mean(control_means),
            "control_minimum_macro_f1": min(control_means),
            "control_maximum_macro_f1": max(control_means),
            "control_draws_at_or_above_confirmed": at_or_above,
            "empirical_p_value": p_value,
            "confirmed_beats_control": bool(p_value <= 0.05),
            "interpretation": (
                "The confirmed two-gene panel is compared against random two-gene panels drawn "
                "from the same pilot candidate list under identical cells, folds, seeds, GRN "
                "expansion, and MC-dropout passes. A small p-value means the validator selected "
                "genes that classify better than an arbitrary panel of the same size."
            ),
        }

    result = {
        "status": "completed"
        if all(record["status"] == "completed" for record in draw_records)
        else "completed_with_blockers",
        "analysis_scope": "pilot_feasibility_not_full_cohort",
        "publication_ready": False,
        "control_design": "size_matched_shuffled_gene_panels",
        "panel_size": len(confirmed),
        "confirmed_genes": confirmed,
        "candidate_pool_size": len(pool),
        "draw_seed": seed,
        "requested_draws": draws,
        "ablation": "validator_off",
        "draws": draw_records,
        "comparison": comparison,
        "limitations": [
            "Nine-patient, 600-cell pilot; this control does not make the arm full-cohort.",
            "Two validator-confirmed genes set the panel size, so the control is equally small.",
            "Random panels are drawn from the frozen 128-gene pilot list, not the genome.",
        ],
    }
    write_json_with_explanation(output / "size_matched_control.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("config/week3_adit_m4_three_day_pilot.yaml")
    )
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("data/pilot/three_day/size_matched_control")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/three-day-pilot/size_matched_control")
    )
    parser.add_argument(
        "--keep-run-artifacts",
        action="store_true",
        help="Keep each draw's embeddings/rankings/predictions instead of only the summary.",
    )
    parser.add_argument(
        "--confirmed-summary",
        type=Path,
        default=Path("reports/three-day-pilot/summary/summary.json"),
    )
    args = parser.parse_args()
    result = run_control(
        args.config,
        draws=args.draws,
        seed=args.seed,
        work_dir=args.work_dir,
        output=args.output,
        confirmed_summary=args.confirmed_summary,
        keep_run_artifacts=args.keep_run_artifacts,
    )
    print(
        json.dumps({key: result[key] for key in ("status", "comparison")}, indent=2, sort_keys=True)
    )
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
