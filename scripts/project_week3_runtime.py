#!/usr/bin/env python3
"""Project the exact Week 3 scGPT workload from a measured compute benchmark.

The projection counts the real training cells affected by every ranked gene.
It deliberately ignores any speed benefit from grouping MC passes, then adds a
configurable reserve factor.  This makes the launch gate conservative while
remaining tied to the optimized benchmark that will actually run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from baselines.base import load_patient_splits
from gbm_study.plain_english import write_json_with_explanation


BENCHMARK_VERSION = "dynamic_bucketed_encoder_v2"
CONFIRMED = {"destabilizing_driver", "functional_driver"}


def _yaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore[import-untyped]

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Week 3 config must be a YAML object")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def padded_rows(rows: np.ndarray[Any, Any], batch_size: int) -> np.ndarray[Any, Any]:
    """Return the number of batch slots executed for each non-empty workload."""
    values = np.asarray(rows, dtype=np.int64)
    return np.where(values > 0, ((values + batch_size - 1) // batch_size) * batch_size, 0)


def arm_workload(
    *,
    n_cells: int,
    affected_cells: np.ndarray[Any, Any],
    batch_size: int,
    mc_passes: int,
    mc_dropout: bool,
) -> dict[str, Any]:
    """Count conservative single-pass-equivalent cell slots for one seed."""
    affected = np.asarray(affected_cells, dtype=np.int64)
    embedding_passes = mc_passes if mc_dropout else 1
    ranking_passes = 2 * mc_passes if mc_dropout else 1
    embedding_slots = int(padded_rows(np.asarray([n_cells]), batch_size)[0]) * embedding_passes
    ranking_slots = int(padded_rows(affected, batch_size).sum()) * ranking_passes
    return {
        "ranked_genes": int(len(affected)),
        "affected_training_cell_gene_pairs": int(affected.sum()),
        "embedding_passes": embedding_passes,
        "ranking_passes_per_gene": ranking_passes,
        "embedding_cell_slots": embedding_slots,
        "ranking_cell_slots": ranking_slots,
        "single_pass_equivalent_cell_slots": embedding_slots + ranking_slots,
    }


def project(config: Mapping[str, Any], benchmark: Mapping[str, Any]) -> dict[str, Any]:
    if benchmark.get("status") != "completed":
        raise ValueError("A completed compute benchmark is required")
    if benchmark.get("benchmark_version") != BENCHMARK_VERSION:
        raise ValueError(f"Benchmark must be {BENCHMARK_VERSION}; rerun scripts/benchmark_scgpt.py")
    equivalence = benchmark.get("model", {}).get("encoder_only_equivalence", {})
    if not equivalence.get("checked") or not equivalence.get("equivalent"):
        raise ValueError("Optimized encoder equivalence gate did not pass")
    cells_per_second = float(benchmark.get("timing", {}).get("cells_per_second", 0.0))
    if not np.isfinite(cells_per_second) or cells_per_second <= 0:
        raise ValueError("Benchmark cells_per_second must be positive")
    benchmark_batch = int(benchmark.get("model", {}).get("batch_size", 0))
    configured_batch = int(config.get("batch_size", 32))
    if benchmark_batch != configured_batch:
        raise ValueError(
            f"Benchmark batch_size {benchmark_batch} does not match Week 3 batch_size "
            f"{configured_batch}"
        )
    memory_smoke = benchmark.get("model", {}).get("mc_group_memory_smoke", {})
    configured_group = int(config.get("mc_pass_group_size", 1))
    if (
        not memory_smoke.get("checked")
        or int(memory_smoke.get("pass_group_size", 0)) != configured_group
    ):
        raise ValueError("Grouped MC memory smoke does not match the Week 3 pass-group setting")

    required = (
        "cell_data_path",
        "split_file",
        "candidate_genes_path",
        "validator_outcomes_path",
        "vocabulary_path",
        "patient_id_column",
    )
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError("Runtime projection inputs are missing: " + ", ".join(missing))
    paths = {
        key: Path(str(config[key]))
        for key in required
        if key.endswith("_path") or key == "split_file"
    }
    absent = [str(path) for path in paths.values() if not path.is_file()]
    if absent:
        raise ValueError("Runtime projection assets are absent: " + ", ".join(absent))

    import anndata as ad  # type: ignore[import-not-found]

    data = ad.read_h5ad(paths["cell_data_path"], backed="r")
    patient_key = str(config["patient_id_column"])
    if patient_key not in data.obs:
        raise ValueError(f"Patient column {patient_key!r} is absent from the H5AD")
    split = load_patient_splits(paths["split_file"], int(config.get("fold", 0)))
    train_mask = np.isin(data.obs[patient_key].astype(str).to_numpy(), list(split.train))
    if not train_mask.any():
        raise ValueError("No training cells map to the configured split")

    candidates = list(
        dict.fromkeys(
            str(row.get("gene", "")).upper()
            for row in _jsonl(paths["candidate_genes_path"])
            if row.get("gene")
        )
    )
    outcomes = _jsonl(paths["validator_outcomes_path"])
    confirmed = {
        str(row.get("gene", "")).upper() for row in outcomes if row.get("outcome") in CONFIRMED
    }
    vocabulary_raw = json.loads(paths["vocabulary_path"].read_text(encoding="utf-8"))
    if not isinstance(vocabulary_raw, dict):
        raise ValueError("scGPT vocabulary must be a JSON object")
    # run_internal_cohort supplies upper-case HGNC symbols to an exact-match
    # adapter; mirror that contract rather than normalizing checkpoint tokens.
    vocabulary = {str(gene) for gene in vocabulary_raw}
    positions = {str(gene).upper(): index for index, gene in enumerate(data.var_names)}
    mapped = [gene for gene in candidates if gene in positions and gene in vocabulary]
    selected_positions = [positions[gene] for gene in mapped]
    # h5py permits only one fancy index per read. AnnData resolves the two-axis
    # selection safely and materializes only the projection subset.
    expression = data[train_mask, selected_positions].to_memory().X
    affected_all = np.asarray((expression > 0).sum(axis=0)).reshape(-1).astype(np.int64)
    affected_by_gene = dict(zip(mapped, affected_all.tolist(), strict=True))
    confirmed_mapped = [gene for gene in mapped if gene in confirmed]
    affected_confirmed = np.asarray(
        [affected_by_gene[gene] for gene in confirmed_mapped], dtype=np.int64
    )

    batch_size = configured_batch
    mc_passes = int(config.get("mc_dropout_passes", 20))
    minimum_confirmed = int(config.get("minimum_confirmed_genes", 1))
    evidence_ready = len(confirmed_mapped) >= minimum_confirmed
    definitions = (
        ("all_on", True, True),
        ("validator_off", False, True),
        ("grn_off", True, True),
        ("mc_dropout_off", True, False),
    )
    arms: dict[str, Any] = {}
    total_slots_per_seed = 0
    for name, validator, mc_dropout in definitions:
        if validator and not evidence_ready:
            arms[name] = {
                "status": "evidence_blocked",
                "reason": (
                    f"{len(confirmed_mapped)} confirmed mapped genes; "
                    f"minimum is {minimum_confirmed}"
                ),
                "projected_gpu_seconds_per_seed": 0.0,
            }
            continue
        affected = affected_confirmed if validator else affected_all
        workload = arm_workload(
            n_cells=int(data.n_obs),
            affected_cells=affected,
            batch_size=batch_size,
            mc_passes=mc_passes,
            mc_dropout=mc_dropout,
        )
        seconds = workload["single_pass_equivalent_cell_slots"] / cells_per_second
        arms[name] = {
            "status": "runnable",
            **workload,
            "projected_gpu_seconds_per_seed_before_safety_factor": seconds,
        }
        total_slots_per_seed += int(workload["single_pass_equivalent_cell_slots"])

    seeds = [int(seed) for seed in config.get("seeds", [17, 42, 101])]
    safety_factor = float(config.get("runtime_projection_safety_factor", 1.35))
    fixed_minutes_per_run = float(config.get("runtime_projection_fixed_minutes_per_run", 3.0))
    seconds_per_mc_ranked_gene = float(
        config.get("runtime_projection_fixed_seconds_per_mc_ranked_gene", 0.0)
    )
    seconds_per_non_mc_ranked_gene = float(
        config.get("runtime_projection_fixed_seconds_per_non_mc_ranked_gene", 0.0)
    )
    if seconds_per_mc_ranked_gene < 0 or seconds_per_non_mc_ranked_gene < 0:
        raise ValueError("Per-gene runtime projection overheads must be non-negative")
    runnable_runs = sum(arm["status"] == "runnable" for arm in arms.values()) * len(seeds)
    raw_seconds = total_slots_per_seed * len(seeds) / cells_per_second
    per_gene_overhead_seconds = len(seeds) * sum(
        int(arm.get("ranked_genes", 0))
        * (
            seconds_per_mc_ranked_gene
            if name != "mc_dropout_off"
            else seconds_per_non_mc_ranked_gene
        )
        for name, arm in arms.items()
        if arm["status"] == "runnable"
    )
    projected_seconds = (
        raw_seconds * safety_factor
        + runnable_runs * fixed_minutes_per_run * 60
        + per_gene_overhead_seconds
    )
    deadline_hours = float(config.get("runtime_deadline_hours", 72.0))
    reserve_hours = float(config.get("runtime_reserve_hours", 8.0))
    usable_seconds = max(0.0, (deadline_hours - reserve_hours) * 3600)
    fits = projected_seconds <= usable_seconds
    blockers = [arm["reason"] for arm in arms.values() if arm["status"] == "evidence_blocked"]
    result_status = (
        "fits_with_scientific_blockers"
        if fits and blockers
        else "fits"
        if fits
        else "misses_deadline"
    )
    return {
        "status": result_status,
        "can_start_gpu_matrix": fits,
        "can_finish_compute_matrix_by_deadline": fits,
        "projection_method": "affected-cell exact count; measured optimized throughput; MC grouping speedup ignored",
        "projected_gpu_hours": projected_seconds / 3600,
        "projected_compute_hours": projected_seconds / 3600,
        "raw_projected_gpu_hours": raw_seconds / 3600,
        "raw_projected_compute_hours": raw_seconds / 3600,
        "deadline_hours": deadline_hours,
        "reserved_postprocessing_hours": reserve_hours,
        "usable_gpu_hours": usable_seconds / 3600,
        "usable_compute_hours": usable_seconds / 3600,
        "safety_factor": safety_factor,
        "fixed_minutes_per_runnable_run": fixed_minutes_per_run,
        "fixed_seconds_per_mc_ranked_gene": seconds_per_mc_ranked_gene,
        "fixed_seconds_per_non_mc_ranked_gene": seconds_per_non_mc_ranked_gene,
        "per_gene_overhead_hours": per_gene_overhead_seconds / 3600,
        "benchmark": {
            "version": benchmark.get("benchmark_version"),
            "cells_per_second": cells_per_second,
            "batch_size": benchmark.get("model", {}).get("batch_size"),
            "peak_reserved_bytes": benchmark.get("timing", {}).get("peak_reserved_bytes"),
        },
        "cohort": {
            "cells": int(data.n_obs),
            "training_cells": int(train_mask.sum()),
            "candidate_genes": len(candidates),
            "candidate_genes_mapped_to_h5ad_and_vocabulary": len(mapped),
            "confirmed_genes_mapped": len(confirmed_mapped),
            "minimum_confirmed_genes": minimum_confirmed,
            "affected_training_cell_gene_pairs": int(affected_all.sum()),
        },
        "seeds": seeds,
        "arms": arms,
        "scientific_blockers": sorted(set(blockers)),
        "scope_decision": {
            "backbones": ["scGPT"],
            "reason": "CellFM/Geneformer are not admitted without configured runners and measured spare budget",
        },
        "input_sha256": {name: _sha256(path) for name, path in paths.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config/week3_adit.yaml"))
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = project(_yaml(args.config), json.loads(args.benchmark.read_text(encoding="utf-8")))
        exit_code = 0 if result["can_start_gpu_matrix"] else 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        result = {
            "status": "blocked",
            "can_start_gpu_matrix": False,
            "can_finish_compute_matrix_by_deadline": False,
            "reason": str(exc),
        }
        exit_code = 2
    write_json_with_explanation(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
