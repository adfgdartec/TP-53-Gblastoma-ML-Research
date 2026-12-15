"""Figure and table builders. Every artifact is generated from results files."""
from __future__ import annotations

from mtg.artifacts.figures import (
    ablation_ladder,
    bias_vs_gamma,
    learning_curves,
    rmse_vs_n,
    sign_error_vs_gamma,
)
from mtg.artifacts.tables import (
    NumberRegistry,
    bias_table,
    coverage_table,
    sign_error_table,
    to_latex,
    underpowered_report,
)

__all__ = [
    "NumberRegistry",
    "ablation_ladder",
    "bias_table",
    "bias_vs_gamma",
    "coverage_table",
    "learning_curves",
    "rmse_vs_n",
    "sign_error_table",
    "sign_error_vs_gamma",
    "to_latex",
    "underpowered_report",
]
