"""Off-policy evaluation.

Lives outside `partC` because every paradigm evaluates through it: the belief-augmented
arm, the world model, and each of the B0-B6 baselines. A baseline importing from
`partC` in order to evaluate a non-Part-C model would be backwards.
"""
from __future__ import annotations

from mtg.ope.core import eval_policy_p1, fqe, run_ope, wis
from mtg.ope.dr import doubly_robust, magic, partial_estimators, to_block_arrays

__all__ = [
    "doubly_robust",
    "eval_policy_p1",
    "fqe",
    "magic",
    "partial_estimators",
    "run_ope",
    "to_block_arrays",
    "wis",
]
