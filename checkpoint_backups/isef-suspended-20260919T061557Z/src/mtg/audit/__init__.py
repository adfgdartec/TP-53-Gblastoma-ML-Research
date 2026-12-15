"""Standing audit of the codebase and the results tree.

Each check corresponds to a defect that actually shipped. See `mtg.audit.checks`.
"""
from __future__ import annotations

from mtg.audit.checks import Finding, report, run_all

__all__ = ["Finding", "report", "run_all"]
