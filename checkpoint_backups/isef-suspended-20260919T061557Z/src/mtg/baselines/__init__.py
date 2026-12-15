"""Published-method baselines, re-implemented against this project's data contract.

B4 G-Net (arXiv:2003.10551) and B5 CRN (arXiv:2002.04083) target the same estimands from
the same tensors, under the same split, optimiser, early stopping and diagnostic gates as
the world model. See `mtg.baselines.common` for the fair-fight rule that keeps it that way.
"""
from __future__ import annotations

from mtg.baselines.common import (
    BaselineResult,
    contrasts_for,
    contrasts_from_risks,
    history_inputs,
)
from mtg.baselines.crn import CRN, crn_contrasts, fit_crn
from mtg.baselines.gnet import GNet, fit_gnet, gnet_contrasts

__all__ = [
    "CRN",
    "BaselineResult",
    "GNet",
    "contrasts_for",
    "contrasts_from_risks",
    "crn_contrasts",
    "fit_crn",
    "fit_gnet",
    "gnet_contrasts",
    "history_inputs",
]
