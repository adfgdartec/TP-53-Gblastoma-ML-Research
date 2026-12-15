"""World model: RSSM with a static etiology latent and five ablatable design bets."""
from __future__ import annotations

from mtg.partC.world.config import WorldModelConfig
from mtg.partC.world.evaluate import (
    action_probe,
    etiology_alignment,
    model_based_contrasts,
    sequential_sensitivity_bound,
)
from mtg.partC.world.model import WorldModel, vicreg_terms
from mtg.partC.world.train import TrainResult, can_overfit_small_batch, train_world_model

__all__ = [
    "TrainResult",
    "WorldModel",
    "WorldModelConfig",
    "action_probe",
    "can_overfit_small_batch",
    "etiology_alignment",
    "model_based_contrasts",
    "sequential_sensitivity_bound",
    "train_world_model",
    "vicreg_terms",
]
