"""Backwards-compatible shim. Off-policy evaluation moved to `mtg.ope`.

Kept so the stage scripts in `scripts/` keep working across the restructure; new code
imports from `mtg.ope` directly.
"""
from __future__ import annotations

from mtg.ope.core import eval_policy_p1, fqe, run_ope, wis

__all__ = ["eval_policy_p1", "fqe", "run_ope", "wis"]
