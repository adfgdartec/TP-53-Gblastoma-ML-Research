"""The trial: one atomic, resumable, independently reproducible unit of work.

A trial is a pure function of its tuple. No experiment code loops over seeds -- the
harness owns repetition -- which is what makes partial results resumable, shardable
across machines, and comparable across commits.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from mtg.utils.seeding import STREAMS, stream_seed


@dataclass(frozen=True)
class Trial:
    """One unit of work.

    Every field that can change a number is part of the identity hash. The
    specification's original formula hashed only
    `experiment | config_digest | seed | split | variant`, which collides across `n`
    and `gamma`: the whole EXP-01 grid of 400 trials would map onto 20 identifiers and
    overwrite each other. `n`, `gamma_or_real` and `repeat_index` are therefore
    included here, and the deviation is recorded in docs/DEVIATIONS.md.
    """

    experiment_id: str
    variant: str
    config_digest: str
    seed: int
    split: str = "train"
    n: int | None = None
    gamma_or_real: float | str | None = None
    repeat_index: int = 0
    params: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def trial_id(self) -> str:
        """First 12 hex characters of the SHA-256 over the full identity tuple."""
        key = "|".join(
            str(x)
            for x in (
                self.experiment_id,
                self.variant,
                self.config_digest,
                self.seed,
                self.split,
                self.n,
                self.gamma_or_real,
                self.repeat_index,
            )
        )
        return hashlib.sha256(key.encode()).hexdigest()[:12]

    @property
    def gamma(self) -> float | None:
        """The confounding coefficient, or None on real data."""
        return self.gamma_or_real if isinstance(self.gamma_or_real, (int, float)) else None

    def seeds(self, master_seed: int) -> dict[str, int]:
        """The three independent seed streams for this trial.

        Derived by hashing rather than by position, so adding a seed or a stream to a
        sweep never perturbs a trial that already ran.
        """
        return {s: stream_seed(master_seed, self.trial_id, s) for s in STREAMS}

    def run_dir(self, results_root: str | os.PathLike[str]) -> Path:
        return Path(results_root) / self.experiment_id / self.trial_id

    def in_shard(self, index: int, count: int) -> bool:
        """Shard membership, a pure function of the trial id.

        Workers need no coordination and no shared queue. Changing the shard count
        reshuffles assignment but never changes which trials exist or what they
        compute, so the worst cost of a reshuffle is repeated work.
        """
        if not 0 <= index < count:
            raise ValueError(f"shard {index}/{count} is out of range")
        return int(self.trial_id, 16) % count == index

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"trial_id": self.trial_id}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Trial:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def from_json(cls, text: str) -> Trial:
        return cls.from_dict(json.loads(text))
