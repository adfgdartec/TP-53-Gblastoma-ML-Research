#!/usr/bin/env python3
"""Choose the largest candidate panel whose Week 3 matrix fits a wall-clock budget.

A fixed panel size is a guess: the same 300 genes are minutes on one machine and
days on another. This measures nothing itself -- it reads the A100 benchmark that
was just taken, reuses the cost model in ``project_week3_runtime`` gene by gene,
and binary-searches the panel size that fills the budget without overrunning it.

The panel it emits is the training-variance screen from
``build_internal_candidate_panel``, so a smaller panel is still a defensible one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from baselines.base import load_patient_splits
from scripts.build_internal_candidate_panel import (
    REQUIRED_PANEL,
    build as build_panel,
    eligible_genes,
)
from gbm_study.plain_english import write_json_with_explanation
from scripts.project_week3_runtime import arm_workload


CONFIRMED = {"destabilizing_driver", "functional_driver"}
BENCHMARK_VERSION = "dynamic_bucketed_encoder_v2"
# (name, validator_on, mc_dropout_on) -- the same four arms run_matrix executes.
ARMS = (
    ("all_on", True, True),
    ("validator_off", False, True),
    ("grn_off", True, True),
    ("mc_dropout_off", True, False),
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _yaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore[import-untyped]

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Week 3 config must be a YAML object")
    return value


class CostModel:
    """Projected matrix hours for any ordered gene panel, from one cohort read."""

    def __init__(self, config: Mapping[str, Any], benchmark: Mapping[str, Any]) -> None:
        if benchmark.get("status") != "completed":
            raise ValueError("A completed compute benchmark is required")
        if benchmark.get("benchmark_version") != BENCHMARK_VERSION:
            raise ValueError(f"Benchmark must be {BENCHMARK_VERSION}")
        self.cells_per_second = float(benchmark.get("timing", {}).get("cells_per_second", 0.0))
        if not np.isfinite(self.cells_per_second) or self.cells_per_second <= 0:
            raise ValueError("Benchmark cells_per_second must be positive")
        benchmark_batch = int(benchmark.get("model", {}).get("batch_size", 0))
        self.batch_size = int(config.get("batch_size", 32))
        if benchmark_batch != self.batch_size:
            raise ValueError(
                f"Benchmark batch_size {benchmark_batch} does not match config {self.batch_size}"
            )

        import anndata as ad  # type: ignore[import-not-found]

        # Read fully: a backed two-axis selection reads once per column.
        data = ad.read_h5ad(Path(str(config["cell_data_path"])))
        patient_key = str(config["patient_id_column"])
        split = load_patient_splits(Path(str(config["split_file"])), int(config.get("fold", 0)))
        train_mask = np.isin(data.obs[patient_key].astype(str).to_numpy(), list(split.train))
        if not train_mask.any():
            raise ValueError("No training cells map to the configured split")
        matrix = data.X.toarray() if hasattr(data.X, "toarray") else np.asarray(data.X)
        expressed = (matrix[train_mask] > 0).sum(axis=0).astype(np.int64)
        self.affected_by_gene = {
            str(gene).upper(): int(count)
            for gene, count in zip(data.var_names, expressed, strict=True)
        }
        self.n_cells = int(data.n_obs)
        self.training_cells = int(train_mask.sum())

        outcomes = _jsonl(Path(str(config["validator_outcomes_path"])))
        self.confirmed = {
            str(row.get("gene", "")).upper() for row in outcomes if row.get("outcome") in CONFIRMED
        }
        self.minimum_confirmed = int(config.get("minimum_confirmed_genes", 1))
        self.mc_passes = int(config.get("mc_dropout_passes", 20))
        self.seeds = [int(seed) for seed in config.get("seeds", [17, 42, 101])]
        self.safety_factor = float(config.get("runtime_projection_safety_factor", 1.35))
        self.fixed_minutes = float(config.get("runtime_projection_fixed_minutes_per_run", 3.0))

    def hours(self, genes: list[str], *, gpu_workers: int) -> dict[str, Any]:
        """Wall-clock hours when the seeds are shared across ``gpu_workers`` GPUs."""
        affected_all = np.asarray([self.affected_by_gene[gene] for gene in genes], dtype=np.int64)
        confirmed = [gene for gene in genes if gene in self.confirmed]
        affected_confirmed = np.asarray(
            [self.affected_by_gene[gene] for gene in confirmed], dtype=np.int64
        )
        evidence_ready = len(confirmed) >= self.minimum_confirmed
        slots_per_seed = 0
        runnable = 0
        for _name, validator, mc_dropout in ARMS:
            if validator and not evidence_ready:
                continue
            workload = arm_workload(
                n_cells=self.n_cells,
                affected_cells=affected_confirmed if validator else affected_all,
                batch_size=self.batch_size,
                mc_passes=self.mc_passes,
                mc_dropout=mc_dropout,
            )
            slots_per_seed += int(workload["single_pass_equivalent_cell_slots"])
            runnable += 1
        # Seeds are independent, so they shard across GPUs; a worker never gets a
        # fraction of a seed.
        workers = max(1, min(int(gpu_workers), len(self.seeds)))
        seeds_per_worker = -(-len(self.seeds) // workers)
        raw_seconds = slots_per_seed * seeds_per_worker / self.cells_per_second
        projected = raw_seconds * self.safety_factor + runnable * seeds_per_worker * (
            self.fixed_minutes * 60
        )
        return {
            "panel_size": len(genes),
            "runnable_arms_per_seed": runnable,
            "evidence_ready": evidence_ready,
            "confirmed_genes_in_panel": len(confirmed),
            "gpu_workers": workers,
            "seeds_per_worker": seeds_per_worker,
            "raw_hours_per_worker": raw_seconds / 3600,
            "projected_hours_per_worker": projected / 3600,
        }


def choose(
    model: CostModel,
    ordered_genes: list[str],
    *,
    budget_hours: float,
    gpu_workers: int,
    minimum_panel: int,
) -> dict[str, Any]:
    """Largest prefix of ``ordered_genes`` that still fits ``budget_hours``."""
    if budget_hours <= 0:
        raise ValueError("budget_hours must be positive")
    if minimum_panel > len(ordered_genes):
        raise ValueError(
            f"minimum_panel {minimum_panel} exceeds the {len(ordered_genes)} eligible genes"
        )
    smallest = model.hours(ordered_genes[:minimum_panel], gpu_workers=gpu_workers)
    if smallest["projected_hours_per_worker"] > budget_hours:
        return {
            "status": "misses_deadline",
            "chosen_panel_size": None,
            "reason": (
                f"even the {minimum_panel}-gene floor projects "
                f"{smallest['projected_hours_per_worker']:.2f} h per worker against a "
                f"{budget_hours:.2f} h budget"
            ),
            "floor_projection": smallest,
        }
    low, high = minimum_panel, len(ordered_genes)
    best = smallest
    while low <= high:
        middle = (low + high) // 2
        candidate = model.hours(ordered_genes[:middle], gpu_workers=gpu_workers)
        if candidate["projected_hours_per_worker"] <= budget_hours:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return {
        "status": "fits",
        "chosen_panel_size": best["panel_size"],
        "budget_hours": budget_hours,
        "projection": best,
        "headroom_hours": budget_hours - best["projected_hours_per_worker"],
        "eligible_genes": len(ordered_genes),
        "used_whole_universe": best["panel_size"] == len(ordered_genes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/week3_adit.yaml"))
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--budget-hours", type=float, required=True)
    parser.add_argument("--gpu-workers", type=int, default=1)
    parser.add_argument("--minimum-panel", type=int, default=len(REQUIRED_PANEL))
    parser.add_argument("--panel-output", type=Path, required=True)
    parser.add_argument("--config-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    import yaml  # type: ignore[import-untyped]

    config = _yaml(args.config)
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    model = CostModel(config, benchmark)

    # Build the widest defensible panel once, then search prefixes of it: the
    # screen is variance-ordered, so a prefix is the top-N of the same screen.
    widest = build_panel(
        Path(str(config["cell_data_path"])),
        Path(str(config["split_file"])),
        Path(str(config["candidate_genes_path"])),
        Path(str(config["vocabulary_path"])),
        args.panel_output,
        panel_size=len(
            eligible_genes(
                Path(str(config["cell_data_path"])),
                Path(str(config["candidate_genes_path"])),
                Path(str(config["vocabulary_path"])),
            )
        ),
        patient_id_column=str(config["patient_id_column"]),
    )
    ordered = [str(row["gene"]) for row in _jsonl(args.panel_output)]
    decision = choose(
        model,
        ordered,
        budget_hours=args.budget_hours,
        gpu_workers=args.gpu_workers,
        minimum_panel=args.minimum_panel,
    )
    decision["widest_panel"] = widest

    if decision["status"] == "fits":
        size = int(decision["chosen_panel_size"])
        build_panel(
            Path(str(config["cell_data_path"])),
            Path(str(config["split_file"])),
            Path(str(config["candidate_genes_path"])),
            Path(str(config["vocabulary_path"])),
            args.panel_output,
            panel_size=size,
            patient_id_column=str(config["patient_id_column"]),
        )
        runtime = dict(config)
        runtime["candidate_genes_path"] = str(args.panel_output)
        runtime["estimated_rank_genes"] = size
        args.config_output.parent.mkdir(parents=True, exist_ok=True)
        args.config_output.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
        decision["runtime_config"] = str(args.config_output)
        decision["panel_file"] = str(args.panel_output)

    write_json_with_explanation(args.output, decision)
    print(json.dumps(decision, indent=2, sort_keys=True))
    return 0 if decision["status"] == "fits" else 2


if __name__ == "__main__":
    raise SystemExit(main())
