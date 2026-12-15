"""Seeding, hashing, manifests, logging and typed errors.

Re-exports keep the pre-restructure import surface (`from mtg.utils import ...`)
working for the stage scripts while the implementation lives in focused modules.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import yaml

from mtg.utils.errors import (
    BudgetError,
    ConfigLockError,
    DataIntegrityError,
    EstimandError,
    MtgError,
    PositivityError,
    SchemaError,
)
from mtg.utils.hashing import (
    bytes_sha256,
    dir_manifest,
    file_sha256,
    git_commit,
    git_diff_hash,
    git_dirty,
    json_sha256,
)
from mtg.utils.logging import RunLogger
from mtg.utils.manifest import Manifest, RunTimer, env_fingerprint, peak_rss_mb, write_manifest
from mtg.utils.seeding import STREAMS, generator, seed_everything, stream_seed

__all__ = [
    "STREAMS", "BudgetError", "ConfigLockError", "DataIntegrityError", "EstimandError",
    "Manifest", "MtgError", "PositivityError", "RunLogger", "RunTimer", "SchemaError",
    "bytes_sha256", "check_schema", "dir_manifest", "env_fingerprint", "file_sha256",
    "generator", "git_commit", "git_diff_hash", "git_dirty", "json_sha256", "load_config",
    "peak_rss_mb", "seed_everything", "sigmoid", "stream_seed", "write_manifest",
]


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML config without validation.

    Prefer `mtg.config.load` in new code: it validates types, ranges and cross-field
    constraints before any data is touched. This remains for the stage scripts.
    """
    with open(path) as f:
        loaded: dict[str, Any] = yaml.safe_load(f)
    return loaded


def sigmoid(z: Any) -> Any:
    """Logistic function, clipped at +/-30 so that exp does not overflow float64."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def check_schema(static: Any, long: Any) -> None:
    """Validate the static/long contract. Delegates to `mtg.contracts`.

    Kept as a module-level name because the stage scripts import it from here. Raises
    `SchemaError`, which is a subclass of nothing the old code caught by name, so
    callers that expected `ValueError` are updated alongside.
    """
    from mtg.contracts import validate_pair

    validate_pair(static, long)
