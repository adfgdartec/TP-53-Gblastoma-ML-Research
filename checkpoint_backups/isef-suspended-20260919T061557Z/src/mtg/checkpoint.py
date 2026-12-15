"""Checkpointing for every trained artifact.

Rules enforced here:
  - writes are atomic (temp file + rename), so a crash never leaves a half-written checkpoint
  - every checkpoint carries metadata: git commit, config digest, data-manifest hash, seed,
    epoch/step, library versions, and the metric used to pick the best model
  - the best model is chosen on the validation split only; the test split never enters here
  - the last `keep_last` checkpoints plus the best one are retained
  - resume restores model, optimiser, epoch counter and every RNG state

sklearn/xgboost models are stored with joblib; torch models with torch.save. torch is optional.
"""
from __future__ import annotations

import json
import os
import pickle
import platform
import random
import tempfile
import time
from pathlib import Path

import numpy as np

from mtg.utils import git_commit


def _atomic_write(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def run_metadata(config_digest: str = "", data_manifest_sha: str = "", seed: int | None = None, **extra) -> dict:
    import sklearn

    meta = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_commit": git_commit(),
            "config_digest": config_digest, "data_manifest_sha256": data_manifest_sha, "seed": seed,
            "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}
    try:
        import torch

        meta["torch"] = torch.__version__
    except ImportError:
        pass
    meta.update(extra)
    return meta


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state()}
    try:
        import torch

        st["torch"] = torch.get_rng_state()
    except ImportError:
        pass
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    if "torch" in st:
        import torch

        torch.set_rng_state(st["torch"])


class CheckpointManager:
    def __init__(self, directory: str | os.PathLike, keep_last: int = 3, mode: str = "min"):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.mode = mode
        self.index_path = self.dir / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {"checkpoints": [], "best": None}

    def _better(self, a, b):
        return b is None or (a < b if self.mode == "min" else a > b)

    def save(self, step: int, state: dict, metric: float, meta: dict, backend: str = "pickle") -> Path:
        """`state` holds everything needed to resume (model/optimiser state dicts, epoch, rng)."""
        path = self.dir / f"ckpt_{step:06d}.{'pt' if backend == 'torch' else 'pkl'}"
        payload = {"state": state, "metric": float(metric), "meta": meta, "step": step}
        if backend == "torch":
            import torch

            _atomic_write(path, lambda tmp: torch.save(payload, tmp))
        else:
            def w(tmp):
                with open(tmp, "wb") as f:
                    pickle.dump(payload, f)
            _atomic_write(path, w)
        self.index["checkpoints"].append({"step": step, "path": path.name, "metric": float(metric)})
        best = self.index["best"]
        if self._better(metric, None if best is None else best["metric"]):
            self.index["best"] = {"step": step, "path": path.name, "metric": float(metric)}
        self._prune()
        _atomic_write(self.index_path, lambda tmp: Path(tmp).write_text(json.dumps(self.index, indent=2)))
        return path

    def _prune(self):
        keep = {c["path"] for c in self.index["checkpoints"][-self.keep_last:]}
        if self.index["best"]:
            keep.add(self.index["best"]["path"])
        survivors = []
        for c in self.index["checkpoints"]:
            if c["path"] in keep:
                survivors.append(c)
            else:
                (self.dir / c["path"]).unlink(missing_ok=True)
        self.index["checkpoints"] = survivors

    def _load(self, name: str) -> dict:
        p = self.dir / name
        if p.suffix == ".pt":
            import torch

            return torch.load(p, map_location="cpu", weights_only=False)
        with open(p, "rb") as f:
            return pickle.load(f)

    def latest(self) -> dict | None:
        return self._load(self.index["checkpoints"][-1]["path"]) if self.index["checkpoints"] else None

    def best(self) -> dict | None:
        return self._load(self.index["best"]["path"]) if self.index["best"] else None


def save_fitted(obj, path: str | os.PathLike, meta: dict) -> None:
    """Persist a fitted sklearn/xgboost/belief model with its metadata sidecar."""
    import joblib

    path = Path(path)
    _atomic_write(path, lambda tmp: joblib.dump(obj, tmp))
    _atomic_write(path.with_suffix(path.suffix + ".json"), lambda tmp: Path(tmp).write_text(json.dumps(meta, indent=2, default=str)))


def load_fitted(path: str | os.PathLike, expect_config_digest: str | None = None):
    import joblib

    path = Path(path)
    meta = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    if expect_config_digest and meta.get("config_digest") != expect_config_digest:
        raise RuntimeError(f"{path} was fitted under a different config ({meta.get('config_digest')})")
    return joblib.load(path), meta
