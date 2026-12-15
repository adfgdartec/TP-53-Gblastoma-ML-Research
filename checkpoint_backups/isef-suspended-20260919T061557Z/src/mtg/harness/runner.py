"""Trial execution.

A trial writes to a temporary directory and is atomically renamed into place only
after both `manifest.json` and `metrics.json` exist. A killed process therefore never
leaves a directory that looks complete, which is what makes "killing and restarting
loses at most one trial" true rather than aspirational.
"""
from __future__ import annotations

import json
import os
import shutil
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from mtg.config.schema import Config
from mtg.harness.registry import Registry
from mtg.harness.trial import Trial
from mtg.utils.hashing import git_commit, git_dirty
from mtg.utils.logging import RunLogger
from mtg.utils.manifest import Manifest, RunTimer

TrialFn = Callable[[Trial, Config, dict[str, int], RunLogger], "TrialResult"]


class TrialResult:
    """What a trial body returns.

    Attributes:
        metrics: flat scalar keys, written to `metrics.json` and denormalised into the
            registry so aggregation never has to walk the filesystem.
        estimates: one row per estimator (name, estimand, point, se, ci_lo, ci_hi,
            plus diagnostics columns), written to `estimates.csv`.
        diagnostics: nested diagnostic detail, written to `diagnostics.json`.
    """

    def __init__(
        self,
        metrics: dict[str, Any],
        estimates: pd.DataFrame | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        self.metrics = metrics
        self.estimates = estimates
        self.diagnostics = diagnostics or {}


def run_trial(
    trial: Trial,
    cfg: Config,
    resolved_yaml: str,
    body: TrialFn,
    *,
    registry: Registry,
    results_root: str | os.PathLike[str],
    data_manifest_hash: str | None = None,
    force: bool = False,
) -> Path | None:
    """Execute one trial end to end, or skip it if the registry says it is done.

    Args:
        trial: the trial tuple.
        cfg: the validated configuration.
        resolved_yaml: the merged config YAML, written verbatim into the run directory.
        body: the callable that does the work. It receives the trial, the config, the
            three derived seeds, and a logger bound to the run directory.
        registry: the run registry, used to claim, heartbeat, complete and fail.
        results_root: root under which `<experiment>/<trial_id>/` is created.
        data_manifest_hash: hash of `data_manifest.csv` for real-data runs.
        force: re-run even if the registry reports the trial complete. The new run is
            written as a sibling directory; nothing is overwritten.

    Returns:
        The run directory, or None if the trial was skipped or claimed elsewhere.
    """
    if not force and registry.is_done(trial.trial_id):
        return None

    final = trial.run_dir(results_root)
    if final.exists():
        final = final.parent / f"{trial.trial_id}-rerun-{_next_rerun_index(final)}"

    if not registry.claim(
        trial, git_commit(), git_dirty(), str(final), cfg.harness.lease_timeout_s
    ):
        return None

    tmp = final.parent / f".tmp-{trial.trial_id}-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    seeds = trial.seeds(cfg.seed)
    manifest = Manifest(
        experiment=trial.experiment_id,
        trial_id=trial.trial_id,
        config_digest=trial.config_digest,
        seeds=seeds,
        split=trial.split,
        variant=trial.variant,
        data_manifest_hash=data_manifest_hash,
        extra={"trial": trial.to_dict()},
    )

    logger = RunLogger(tmp, context={"trial_id": trial.trial_id, "experiment": trial.experiment_id})
    try:
        with RunTimer(manifest), logger:
            logger.info("trial_start", variant=trial.variant, seed=trial.seed,
                        n=trial.n, gamma=trial.gamma, seeds=seeds)
            result = body(trial, cfg, seeds, logger)
            (tmp / "config.resolved.yaml").write_text(resolved_yaml)
            (tmp / "metrics.json").write_text(json.dumps(result.metrics, indent=2, default=str))
            (tmp / "diagnostics.json").write_text(json.dumps(result.diagnostics, indent=2, default=str))
            if result.estimates is not None:
                result.estimates.to_csv(tmp / "estimates.csv", index=False)
            logger.info("trial_done", **{k: v for k, v in result.metrics.items() if _scalar(v)})
        # Written after the timer closes, so wall_clock_s and peak_rss_mb are populated.
        manifest.write(tmp)
    except Exception as exc:
        registry.fail(trial, type(exc).__name__, traceback.format_exc())
        failed_dir = final.parent / f"{trial.trial_id}-failed"
        if failed_dir.exists():
            shutil.rmtree(failed_dir)
        tmp.rename(failed_dir)
        return None

    tmp.rename(final)
    registry.complete(
        trial,
        metrics={k: v for k, v in result.metrics.items() if _scalar(v)},
        wall_clock_s=manifest.wall_clock_s or 0.0,
        peak_rss_mb=manifest.peak_rss_mb or 0.0,
        data_manifest_hash=data_manifest_hash,
    )
    return final


def _scalar(v: object) -> bool:
    return isinstance(v, (int, float, str, bool)) or v is None


def _next_rerun_index(final: Path) -> int:
    siblings = list(final.parent.glob(f"{final.name}-rerun-*"))
    return len(siblings) + 1
