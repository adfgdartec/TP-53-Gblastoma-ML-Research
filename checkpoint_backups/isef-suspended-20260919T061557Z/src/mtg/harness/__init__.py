"""Multi-trial experiment harness: trials, registry, runner, sweeps, aggregation."""
from __future__ import annotations

from mtg.harness.aggregate import (
    load_estimates,
    summarize_cells,
    variance_decomposition,
    write_summary,
)
from mtg.harness.experiments import build, known, register
from mtg.harness.registry import DONE, FAILED, QUARANTINED, RUNNING, SUPERSEDED, Registry
from mtg.harness.runner import TrialResult, run_trial
from mtg.harness.sweep import project_cost, run_sweep
from mtg.harness.trial import Trial

__all__ = [
    "DONE",
    "FAILED",
    "QUARANTINED",
    "RUNNING",
    "SUPERSEDED",
    "Registry",
    "Trial",
    "TrialResult",
    "build",
    "known",
    "load_estimates",
    "project_cost",
    "register",
    "run_sweep",
    "run_trial",
    "summarize_cells",
    "variance_decomposition",
    "write_summary",
]
