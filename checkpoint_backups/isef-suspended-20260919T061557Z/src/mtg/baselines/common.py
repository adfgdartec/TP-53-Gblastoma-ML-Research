"""Shared machinery for the published-method baselines.

Why these exist
---------------
Until now the ablation ladder compared the world model against two versions of itself:
B2_recon (the same architecture with every bet off) and B3_nolatent (the same architecture
with K = 1). A ladder made only of self-comparisons can show that a bet helps *this* model
without showing that this model is worth having, and "our ablation beat our other ablation"
is not a result. B4 and B5 are re-implementations of published methods that target the same
estimand from the same data:

    B4  G-Net      Li et al., Proceedings of Machine Learning for Health 2021,
                   arXiv:2003.10551 -- g-computation with recurrent conditional models.
    B5  CRN        Bica, Alaa, Jordon & van der Schaar, ICLR 2020, arXiv:2002.04083 --
                   a balanced recurrent representation trained adversarially against the
                   treatment, decoded over a planned treatment sequence.

Fair-fight rule
---------------
Every baseline is given exactly the inputs the world model gets, `worked` and the
normalised block index included. The attenuation defect was caused by withholding
`worked` from one model, and a baseline quietly denied a feature the proposed method has
is a strawman -- beating it would measure the handicap, not the method. `history_inputs`
below is the single place that vector is built, and both the baselines and the audit in
`mtg.audit` read it, so the two cannot drift apart silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

POLICIES = ("early", "never", "delay_usual", "behavior")
# "logged" replays the observed action sequence. Not an evaluation policy: a calibration
# check that removes the fitted propensity model from the comparison.
REPLAY = "logged"


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


def worked_prev(a: torch.Tensor) -> torch.Tensor:
    """1 where a workup happened at a strictly earlier block, matching `long.worked`."""
    cum = torch.cumsum(a, dim=1)
    return torch.clamp(cum - a, max=1.0)


def history_input_dim(obs_dim: int, n_results: int, static_dim: int) -> int:
    return 2 * obs_dim + 1 + (n_results + 1) + static_dim + 2


def history_inputs(b: dict[str, torch.Tensor], n_results: int, static_dim: int) -> torch.Tensor:
    """The per-block history vector, identical in content to the world model's encoder input.

    Contains, in order: the observations, their measurement mask, the previous action, a
    one-hot of the previous workup result (with a "no result" category), the static
    covariates, `worked_prev`, and the normalised block index. The current block's workup
    result is excluded -- the decision at block t cannot see the result of the test
    ordered at t, and that exclusion is the causal filter constraint.
    """
    B, T, _ = b["X"].shape
    dev = b["X"].device
    a_prev = torch.cat([torch.zeros(B, 1, device=dev), b["A"][:, :-1]], 1).unsqueeze(-1)
    wr_prev = torch.cat(
        [torch.full((B, 1), n_results, dtype=torch.long, device=dev), b["WR"][:, :-1]], 1)
    wr_oh = F.one_hot(wr_prev, n_results + 1).float()
    s = b["S"].unsqueeze(1).expand(B, T, static_dim)
    wp = worked_prev(b["A"]).unsqueeze(-1)
    t_norm = (torch.arange(T, device=dev, dtype=torch.float32) / max(T - 1, 1))
    t_norm = t_norm.view(1, T, 1).expand(B, T, 1)
    return torch.cat([b["X"], b["M"], a_prev, wr_oh, s, wp, t_norm], -1)


def step_input(x: torch.Tensor, m: torch.Tensor, a_prev: torch.Tensor, wr_prev: torch.Tensor,
               s: torch.Tensor, worked: torch.Tensor, t: int, horizon: int,
               n_results: int) -> torch.Tensor:
    """One block of `history_inputs`, built from simulated rather than observed values.

    Used inside a rollout, where the observations at block t were sampled by the model.
    Kept next to `history_inputs` because the two must agree field for field: a rollout
    that assembles its history differently from training is evaluating a different model.
    """
    wr_oh = F.one_hot(wr_prev.clamp(0, n_results).long(), n_results + 1).float()
    tn = torch.full((x.shape[0], 1), t / max(horizon - 1, 1), device=x.device)
    return torch.cat([x, m, a_prev.unsqueeze(-1), wr_oh, s, worked.unsqueeze(-1), tn], -1)


def policy_prob(policy: str, t: int, batch_size: int, eps: float, device: torch.device,
                pi_b: torch.Tensor | None = None) -> torch.Tensor:
    """P(order a workup at block t) under a named, softened evaluation policy.

    Softening by `eps` matches the versions the simulator reports ground truth for, so a
    bias number never compares a deterministic policy against a softened one.
    """
    if policy == REPLAY:
        if pi_b is None:
            raise ValueError("replaying logged actions needs the observed action column")
        return pi_b
    if policy == "early":
        p = 1 - eps if t == 0 else eps
        return torch.full((batch_size,), p, device=device)
    if policy == "never":
        return torch.full((batch_size,), eps, device=device)
    if policy == "behavior":
        if pi_b is None:
            raise ValueError("the behavior policy needs fitted propensities")
        return pi_b
    if policy == "delay_usual":
        if t == 0:
            return torch.full((batch_size,), eps, device=device)
        if pi_b is None:
            raise ValueError("delay_usual needs fitted propensities after block 0")
        return pi_b
    raise KeyError(policy)


@dataclass
class BaselineResult:
    """A fitted baseline plus the diagnostics needed to decide whether to read it.

    Deliberately mirrors `mtg.partC.world.TrainResult`: the trial body treats a baseline
    and the world model through the same interface, so a baseline cannot be quietly held
    to a weaker standard than the method it is there to challenge.
    """

    name: str
    model: nn.Module
    norm: dict[str, Any]
    history: list[dict[str, float]]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def trustworthy(self) -> bool:
        d = self.diagnostics
        return bool(d.get("val_loss_decreased") and d.get("behavior_check_within_2pp")
                    and d.get("action_channel_open"))


class Imaginable(Protocol):
    """Anything that can report a terminal risk under a named policy.

    The world model, G-Net and CRN all satisfy it. Stating it as a protocol is what makes
    `contrasts_for` the single definition of the two estimands: three methods computing
    their own contrasts from their own risks is three chances for one of them to be
    computed differently, and the difference would then read as a result.
    """

    # Keyword-only after `policy`: implementations legitimately carry extra optional
    # arguments (the world model takes `pi_b` and `member`), and pinning the positions
    # here would reject them for a reason that has nothing to do with the contract.
    def imagine_risk(self, b: dict[str, Any], policy: str, *, eps: float = ...,
                     n_samples: int = ..., seed: int | None = ...) -> float: ...


def contrasts_for(model: Imaginable, batch: dict[str, Any], eps: float = 0.05,
                  n_samples: int = 256, seed: int = 0) -> dict[str, float]:
    """Both estimands for any imaginable model, under common random numbers.

    The same `seed` goes to every policy, so the four rollouts consume the same underlying
    draws in the same order and the contrast between two of them is driven by the policy
    rather than by sampling noise.
    """
    risks = {p: model.imagine_risk(batch, p, eps=eps, n_samples=n_samples, seed=seed)
             for p in POLICIES}
    return contrasts_from_risks(risks)


def contrasts_from_risks(risks: dict[str, float]) -> dict[str, float]:
    """Assemble the two estimands from four imagined risks, one definition for every method."""
    return {
        "risk_early": risks["early"],
        "risk_never": risks["never"],
        "risk_delay_usual": risks["delay_usual"],
        "risk_behavior": risks["behavior"],
        "E1_rd": risks["early"] - risks["delay_usual"],
        "E2_rd": risks["early"] - risks["never"],
    }
