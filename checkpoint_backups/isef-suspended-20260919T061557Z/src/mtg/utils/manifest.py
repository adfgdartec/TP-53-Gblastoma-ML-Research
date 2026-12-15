"""Run manifests.

One manifest per run directory. It answers, without reference to anything else: which
commit produced this, against which config, on which data, with which seeds, on what
hardware, and how long it took. A results file whose manifest cannot answer all of
those does not supply numbers to the paper.
"""
from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mtg.utils.hashing import file_sha256, git_commit, git_diff_hash, git_dirty, json_sha256

_ENV_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED")


def env_fingerprint() -> dict[str, Any]:
    """Everything about the environment that can move a low-order digit.

    BLAS thread count is included because it changes reduction order, and therefore
    changes sums of floats, and therefore changes the last digits of every estimate.
    """
    import numpy as np

    fp: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "numpy": np.__version__,
        "env": {k: os.environ.get(k) for k in _ENV_KEYS},
    }
    try:
        import torch
    except ImportError:
        fp["torch"] = None
    else:
        fp["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    return fp


def peak_rss_mb() -> float:
    """Peak resident set size of this process, in MiB.

    `ru_maxrss` is bytes on macOS and kibibytes on Linux; both are normalised here.
    """
    import resource

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if platform.system() == "Darwin" else raw / 1024


@dataclass
class Manifest:
    """The provenance record written to `<run_dir>/manifest.json`."""

    experiment: str
    trial_id: str
    config_digest: str
    seeds: dict[str, int]
    split: str
    variant: str
    commit: str = field(default_factory=git_commit)
    dirty: bool = field(default_factory=git_dirty)
    diff_hash: str | None = field(default_factory=git_diff_hash)
    data_manifest_hash: str | None = None
    env: dict[str, Any] = field(default_factory=env_fingerprint)
    inputs: dict[str, str] = field(default_factory=dict)
    started_utc: str = ""
    completed_utc: str = ""
    wall_clock_s: float | None = None
    peak_rss_mb: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def traceable(self) -> bool:
        """True if every number in this run can be traced to code, config and data.

        False when the commit is unknown or the worktree was dirty. `make paper`
        refuses to build a figure from an untraceable run.
        """
        return self.commit != "no-git" and not self.dirty

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["traceable"] = self.traceable
        return d

    def write(self, run_dir: str | os.PathLike[str]) -> Path:
        out = Path(run_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "manifest.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path

    @classmethod
    def read(cls, run_dir: str | os.PathLike[str]) -> dict[str, Any]:
        raw: dict[str, Any] = json.loads((Path(run_dir) / "manifest.json").read_text())
        return raw


class RunTimer:
    """Context manager that stamps start/end time, wall clock and peak memory onto a
    Manifest, so a trial cannot forget to record its own cost."""

    def __init__(self, manifest: Manifest) -> None:
        self.manifest = manifest
        self._t0 = 0.0

    def __enter__(self) -> Manifest:
        self._t0 = time.perf_counter()
        self.manifest.started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return self.manifest

    def __exit__(self, *exc: object) -> None:
        self.manifest.wall_clock_s = time.perf_counter() - self._t0
        self.manifest.completed_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.manifest.peak_rss_mb = peak_rss_mb()


def write_manifest(
    out_dir: str | os.PathLike[str],
    cfg: dict[str, Any],
    inputs: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Backwards-compatible manifest writer used by the stage scripts in `scripts/`.

    Unlike the pre-restructure version this records the config digest, the dirty flag,
    the environment fingerprint and the data-input hashes, so a stage-script run meets
    the same provenance bar as a harness trial.
    """
    man = Manifest(
        experiment=str(extra.get("experiment", "stage-script")) if extra else "stage-script",
        trial_id="-",
        config_digest=json_sha256(cfg),
        seeds={"config_seed": int(cfg.get("seed", -1))},
        split=str(extra.get("split", "-")) if extra else "-",
        variant=str(extra.get("variant", "-")) if extra else "-",
        inputs={p: file_sha256(p) for p in (inputs or []) if Path(p).exists()},
        extra={**(extra or {}), "config": cfg},
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        peak_rss_mb=peak_rss_mb(),
    )
    return man.write(out_dir)
