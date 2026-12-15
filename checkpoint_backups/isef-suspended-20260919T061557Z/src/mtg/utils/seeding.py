"""Seed derivation and RNG construction.

Two rules hold everywhere in this package:

1. No function touches global RNG state. Functions that consume randomness take a
   `numpy.random.Generator` or an integer seed and say so in their signature.
2. Seeds are derived by hashing, never by position in a list, so adding a seed or a
   stream to a sweep cannot perturb a trial that already ran.
"""
from __future__ import annotations

import hashlib
from typing import Final, Literal

import numpy as np

Stream = Literal["data", "model", "eval"]

STREAMS: Final[tuple[str, ...]] = ("data", "model", "eval")
# scikit-learn and numpy's legacy RandomState both reject a seed at or above 2**32,
# so the derived range stops there rather than at the full SHA-256 width.
_MAX_SEED: Final[int] = 2**32 - 1


def stream_seed(master_seed: int, trial_id: str, stream: str) -> int:
    """Derive one independent seed stream for a trial.

    Args:
        master_seed: the experiment-wide seed recorded in the config.
        trial_id: the 12-hex-character trial identifier from `mtg.harness.trial`.
        stream: one of `STREAMS` -- "data" (patient draw or bootstrap resample),
            "model" (initialisation, dropout, minibatch order, EM restarts), or
            "eval" (policy softening, imagination samples, within-trial bootstrap).

    Returns:
        An integer in [0, 2**32 - 2], a pure function of the three arguments.

    Raises:
        ValueError: if `stream` is not a known stream name. Silently accepting a typo
            would hand two different call sites the same seed.
    """
    if stream not in STREAMS:
        raise ValueError(f"unknown seed stream {stream!r}; expected one of {STREAMS}")
    digest = hashlib.sha256(f"{master_seed}|{trial_id}|{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % _MAX_SEED


def generator(master_seed: int, trial_id: str, stream: str) -> np.random.Generator:
    """A `numpy.random.Generator` for one seed stream of one trial.

    Prefer this over `np.random.default_rng(some_int)` at call sites inside a trial, so
    that the three streams stay independent and the seed is reconstructible from the
    manifest.
    """
    return np.random.default_rng(stream_seed(master_seed, trial_id, stream))


def seed_everything(seed: int) -> np.random.Generator:
    """Seed the interpreter-global RNGs and return a fresh Generator.

    Deprecated inside `src/mtg`: it mutates `random` and `numpy.random` global state,
    which makes a function's output depend on what ran before it. It remains only for
    the stage scripts in `scripts/`, which are single-shot processes where global
    seeding is the cheapest way to pin third-party libraries that ignore Generators.
    New code takes a Generator or a seed argument instead.

    Returns:
        A Generator seeded with `seed`, independent of the global state it just set.
    """
    import random

    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    return np.random.default_rng(seed)
