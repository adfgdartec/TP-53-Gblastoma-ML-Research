#!/usr/bin/env python3
"""Merge disjoint GPU-worker manifests without copying large model artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.week3 import ablation_matrix
from gbm_study.plain_english import write_json_with_explanation


def merge(manifest_paths: list[Path]) -> dict[str, Any]:
    if not manifest_paths:
        raise ValueError("At least one --manifest is required")
    runs: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    configured_seeds: set[int] = set()
    for path in manifest_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Worker manifest is not an object: {path}")
        configured_seeds.update(int(value) for value in payload.get("configured_seeds", []))
        sources.append(
            {
                "path": str(path.resolve()),
                "config_hash": payload.get("config_hash"),
                "status": payload.get("status"),
                "worker_scope": payload.get("worker_scope"),
            }
        )
        for raw in payload.get("runs", []):
            run = dict(raw)
            run_id = str(run.get("run_id", ""))
            if not run_id:
                raise ValueError(f"Run without run_id in {path}")
            if run_id in runs:
                raise ValueError(f"Duplicate run_id across workers: {run_id}")
            run["worker_manifest"] = str(path.resolve())
            runs[run_id] = run
    if not configured_seeds:
        configured_seeds = {17, 42, 101}
    expected = {
        f"week3-scgpt-seed{seed}-{ablation.name}"
        for seed in configured_seeds
        for ablation in ablation_matrix()
    }
    completed = {run_id for run_id, run in runs.items() if run.get("status") == "completed"}
    blocked = sorted(run_id for run_id, run in runs.items() if run.get("status") != "completed")
    missing = sorted(expected - set(runs))
    result = {
        "status": "completed" if expected <= completed else "completed_with_blockers",
        "scope": "disjoint Week 3 GPU workers; artifacts remain in their original directories",
        "sources": sources,
        "configured_seeds": sorted(configured_seeds),
        "expected_run_count": len(expected),
        "completed_run_count": len(expected & completed),
        "blocked_run_ids": blocked,
        "missing_run_ids": missing,
        "unexpected_run_ids": sorted(set(runs) - expected),
        "runs": [runs[run_id] for run_id in sorted(runs)],
        "paper_ready": expected <= completed,
        "scientific_note": (
            "A missing, blocked, or partial run is not converted into a completed result."
        ),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/week3_adit/combined_worker_manifest.json")
    )
    args = parser.parse_args()
    try:
        result = merge(args.manifest)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        result = {"status": "failed", "paper_ready": False, "reason": str(exc)}
    write_json_with_explanation(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
