"""Sweep execution: sharding, budget projection, resume.

The runner is a thin executor over a list of trials. It skips trial ids the registry
reports complete, retries a failure once, records non-recoverable failures as rows
rather than crashing, and refuses to start a sweep projected to exceed the configured
budget without an explicit override.
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mtg.config.schema import Config
from mtg.harness.registry import DONE, Registry
from mtg.harness.runner import TrialFn, run_trial
from mtg.harness.trial import Trial
from mtg.utils.errors import BudgetError
from mtg.utils.logging import RunLogger


def project_cost(trials: Sequence[Trial], registry: Registry, default_s: float = 30.0) -> dict[str, Any]:
    """Estimate a sweep's wall-clock from observed per-trial times.

    Uses the median completed wall-clock for the same experiment where one exists, and
    `default_s` otherwise. The estimate is printed before a sweep starts so that a
    two-day run is a decision rather than a discovery.
    """
    pending = [t for t in trials if not registry.is_done(t.trial_id)]
    observed = [
        float(r["wall_clock_s"])
        for r in registry.rows(status=DONE)
        if r["wall_clock_s"] is not None
    ]
    per_trial = float(sorted(observed)[len(observed) // 2]) if observed else default_s
    total_s = per_trial * len(pending)
    return {
        "n_trials": len(trials),
        "n_pending": len(pending),
        "per_trial_s": per_trial,
        "total_core_hours": total_s / 3600.0,
        "basis": "observed median" if observed else "default estimate",
    }


def run_sweep(
    trials: Sequence[Trial],
    cfg: Config,
    resolved_yaml: str,
    body: TrialFn,
    *,
    results_root: str | os.PathLike[str],
    shard: tuple[int, int] = (0, 1),
    force_budget: bool = False,
    logger: RunLogger | None = None,
) -> dict[str, Any]:
    """Execute every trial in this shard that is not already complete.

    Args:
        trials: the full sweep, before sharding. Shard membership is a pure function of
            each trial id, so every worker can be handed the same list.
        shard: `(index, count)`. Workers need no coordination.
        force_budget: proceed even if the projection exceeds
            `cfg.harness.budget_core_hours`.

    Returns:
        Counts of completed, skipped and failed trials in this shard.

    Raises:
        BudgetError: if the projection exceeds the configured budget and
            `force_budget` is False.
    """
    registry = Registry(Path(results_root) / "registry.sqlite")
    log = logger or RunLogger(None, context={"component": "sweep"})

    mine = [t for t in trials if t.in_shard(*shard)]
    projection = project_cost(mine, registry)
    log.info("sweep_projection", shard=f"{shard[0]}/{shard[1]}", **projection)
    if projection["total_core_hours"] > cfg.harness.budget_core_hours and not force_budget:
        raise BudgetError(
            f"projected {projection['total_core_hours']:.1f} core-hours exceeds the configured "
            f"budget of {cfg.harness.budget_core_hours:.1f}; pass --force to proceed"
        )

    counts = {"completed": 0, "skipped": 0, "failed": 0}
    for trial in mine:
        for attempt in range(cfg.harness.max_retries + 1):
            path = run_trial(
                trial, cfg, resolved_yaml, body, registry=registry, results_root=results_root
            )
            if path is not None:
                counts["completed"] += 1
                break
            if registry.is_done(trial.trial_id):
                counts["skipped"] += 1
                break
            if attempt == cfg.harness.max_retries:
                counts["failed"] += 1
                log.warn("trial_failed_final", trial_id=trial.trial_id, attempts=attempt + 1)
    log.info("sweep_done", **counts)
    return counts
