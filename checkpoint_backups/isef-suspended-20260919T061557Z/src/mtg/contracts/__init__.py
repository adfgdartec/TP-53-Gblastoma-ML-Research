"""Table contracts. Import `validate_pair` at every module boundary."""
from __future__ import annotations

from mtg.contracts.schema import (
    LONG_REQUIRED,
    STATIC_REQUIRED,
    validate_long,
    validate_pair,
    validate_static,
)

__all__ = [
    "LONG_REQUIRED", "STATIC_REQUIRED", "validate_long", "validate_pair", "validate_static",
]
