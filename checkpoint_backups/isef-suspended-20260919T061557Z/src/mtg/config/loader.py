"""Config loading, layering, digesting and locking."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

from mtg.config.schema import Config
from mtg.utils.errors import ConfigLockError
from mtg.utils.hashing import bytes_sha256

ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "configs" / "LOCK"


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `overlay` onto `base`. Scalars and lists are replaced whole;
    only mappings merge, so a list override never half-applies."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _parse_override(text: str) -> tuple[list[str], Any]:
    """Parse a `a.b.c=value` command-line override. The value is parsed as YAML, so
    `partC.eps=0.1` gives a float and `split.group_by=hadm_id` gives a string."""
    if "=" not in text:
        raise ValueError(f"override {text!r} must be of the form key.path=value")
    path, raw = text.split("=", 1)
    return path.split("."), yaml.safe_load(raw)


def load(
    *layers: str | os.PathLike[str],
    overrides: list[str] | None = None,
) -> tuple[Config, str, str]:
    """Load, layer, validate and digest a configuration.

    Args:
        *layers: YAML paths applied in order; later layers override earlier ones.
        overrides: `key.path=value` strings applied after the layers. Every override
            changes the digest, so a CLI-tweaked run can never be confused with the
            committed config -- the failure mode that made the shipped simulation
            results untraceable.

    Returns:
        `(config, resolved_yaml, config_digest)`. The resolved YAML is written verbatim
        into the run directory; the digest is `sha256(resolved_yaml + itemids_yaml)`.

    Raises:
        pydantic.ValidationError: if any field or cross-field constraint fails.
    """
    merged: dict[str, Any] = {}
    for layer in layers:
        with open(layer) as f:
            merged = _deep_merge(merged, yaml.safe_load(f) or {})
    for text in overrides or []:
        keys, value = _parse_override(text)
        node = merged
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value

    cfg = Config.model_validate(merged)
    resolved = yaml.safe_dump(merged, sort_keys=True, default_flow_style=False)
    itemids = (ROOT / cfg.paths.itemid_map).read_bytes()
    return cfg, resolved, bytes_sha256(resolved.encode(), itemids)


def write_lock(digest: str, note: str = "") -> Path:
    """Seal the test years against `digest`.

    Re-locking is a protocol deviation: it must be recorded in `docs/DEVIATIONS.md`,
    which `check_lock` cannot enforce but the phase report review does.
    """
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps({"digest": digest, "note": note}, indent=2) + "\n")
    return LOCK_PATH


def check_lock(digest: str, split: str, *, mock: bool = False) -> None:
    """Refuse a test-split run whose config does not match the sealed digest.

    Args:
        digest: the digest of the config about to be used.
        split: "sim", "train", "test" or "all". Simulation and training-year runs and
            mock runs are exempt; the lock seals the real held-out years only, and
            gating simulator work on it would make the benchmark unrunnable before
            pre-registration.
        mock: True for runs against synthetic MIMIC-shaped tables.

    Raises:
        ConfigLockError: if the lock is missing or the digest has changed.
    """
    if split in ("train", "sim") or mock:
        return
    if not LOCK_PATH.exists():
        raise ConfigLockError(
            "Refusing to touch the sealed test years: configs/LOCK is missing. "
            "Finalise the analysis plan, then run `make lock`."
        )
    recorded = json.loads(LOCK_PATH.read_text())["digest"]
    if recorded != digest:
        raise ConfigLockError(
            f"Config changed after locking (locked {recorded[:12]}, current {digest[:12]}). "
            "Revert the change, or re-lock and disclose it in docs/DEVIATIONS.md."
        )
