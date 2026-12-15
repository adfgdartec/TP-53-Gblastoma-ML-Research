"""Typed exceptions.

Every failure in this package raises one of these. Nothing returns a sentinel value
for a failure, because a sentinel that reaches a results file becomes a number in a
paper that nobody can trace back to its cause.
"""
from __future__ import annotations


class MtgError(Exception):
    """Base class for every error this package raises."""


class SchemaError(MtgError):
    """A table crossing a module boundary violates the contract in `mtg.contracts`.

    Carries the offending rows so the caller can see which stays failed rather than
    only that some did.
    """

    def __init__(self, message: str, offending: object | None = None) -> None:
        super().__init__(message)
        self.offending = offending

    def __str__(self) -> str:
        base = super().__str__()
        if self.offending is None:
            return base
        return f"{base}\noffending rows:\n{self.offending}"


class PositivityError(MtgError):
    """Estimated treatment or behavior probabilities leave no overlap.

    Raised rather than silently clipped, because clipping a zero propensity turns an
    unidentifiable contrast into a confident wrong number.
    """


class ConfigLockError(MtgError):
    """An analysis on the sealed test years was attempted against a changed config."""


class DataIntegrityError(MtgError):
    """Downloaded data failed checksum, row-count or item-label verification."""


class EstimandError(MtgError):
    """Two estimators bound to different estimands were compared."""


class BudgetError(MtgError):
    """A sweep's projected cost exceeds the configured budget and --force was not given."""
