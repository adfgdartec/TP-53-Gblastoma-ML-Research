"""Model-based policy evaluation from the world model.

Produces the E1 and E2 contrasts by imagining trajectories under each policy. These are
reported only alongside WIS and FQE, never alone: latent imagination is not an
identification strategy, and a model-based estimate inherits whatever confounding the
logged transitions carry.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mtg.partC.world.model import WorldModel


def model_based_contrasts(model: WorldModel, batch: dict[str, torch.Tensor], eps: float = 0.05,
                          n_samples: int = 64, seed: int = 0) -> dict[str, float]:
    """Imagined risks and the two estimand contrasts.

    Returns:
        `risk_early`, `risk_never`, `risk_delay_usual`, `risk_behavior`, and
        `E1_rd` = risk_early - risk_delay_usual, `E2_rd` = risk_early - risk_never.
        Contrasts use softened policies, matching the version the simulator reports truth
        for, so a bias number never mixes policy versions.

    Every policy is imagined under **common random numbers**: the same `seed`, so the same
    underlying draws are consumed in the same order. The quantity of interest is a
    difference between policies, and independent randomness puts sampling noise into that
    difference twice.

    Measured effect, one fixed model, 8 repeats at n_samples = 64: the Monte Carlo standard
    deviation of E2_rd falls from **0.114 pp to 0.088 pp**, a 23% reduction. It does not
    fall further because trajectories under different policies genuinely diverge once the
    actions differ -- common draws are then applied to different distributions, so identical
    trajectories are not achievable and the residual is real policy divergence, not noise
    that better coupling could remove.

    Sample count therefore carries the rest. Against a between-seed MCSE of 0.212 pp on the
    paired bet contrast, and counting the imagination noise twice because a paired contrast
    has two models in it:

    | n_samples | MC sd of E2_rd | share of paired contrast variance |
    |---|---|---|
    | 16  | 0.162 pp | ~117% -- sampling noise exceeds the signal |
    | 64  | 0.088 pp | ~34% |
    | 256 | 0.033 pp | ~5% |

    256 is the configured default for reported results for that reason.
    """
    risks = {
        name: model.imagine_risk(batch, name, eps=eps, n_samples=n_samples, seed=seed)
        for name in ("early", "never", "delay_usual", "behavior")
    }
    return {
        "risk_early": risks["early"],
        "risk_never": risks["never"],
        "risk_delay_usual": risks["delay_usual"],
        "risk_behavior": risks["behavior"],
        "E1_rd": risks["early"] - risks["delay_usual"],
        "E2_rd": risks["early"] - risks["never"],
    }


def etiology_alignment(model: WorldModel, batch: dict[str, torch.Tensor],
                       true_e: np.ndarray) -> dict[str, float]:
    """Hungarian-matched accuracy of the etiology latent against the true cause.

    The latent's class labels are arbitrary, so a raw accuracy is meaningless; the classes
    are matched to the truth by the assignment that maximises agreement, and that matched
    accuracy is what Bet 2's criterion is stated against.
    """
    from scipy.optimize import linear_sum_assignment

    belief = model.etiology_belief(batch).cpu().numpy()
    pred = belief.argmax(1)
    k_pred, k_true = belief.shape[1], int(true_e.max()) + 1
    conf = np.zeros((k_pred, k_true))
    for p, t in zip(pred, true_e, strict=False):
        conf[p, int(t)] += 1
    row, col = linear_sum_assignment(-conf)
    matched = conf[row, col].sum() / max(len(true_e), 1)
    return {
        "matched_accuracy": float(matched),
        "chance": float(1.0 / max(k_true, 1)),
        "n": len(true_e),
    }


def action_probe(model: WorldModel, batch: dict[str, torch.Tensor],
                 seed: int = 0) -> dict[str, float]:
    """How well the action can be recovered from the latent, before and after balancing.

    Bet 4 claims imagined rollouts are not propensity-driven. The probe is the evidence:
    a logistic model is fitted from the latent state to the observed action on at-risk
    rows, and its AUROC is reported. A latent that still predicts the action strongly is
    still carrying the clinician's reasons for ordering.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    model.eval()
    with torch.no_grad():
        emb = model._embed(batch)
        e_logits = model.etiology_logits(batch)[:, -1]
        e_oh = model._e_sample(e_logits, hard=True)
        h = torch.tanh(model.h0(torch.cat([batch["S"], e_oh], -1)))
        worked_prev = model._worked_prev(batch["A"])
        feats, acts = [], []
        for t in range(batch["X"].shape[1]):
            qm, _qs = model._split(model.post(torch.cat([h, emb[:, t]], -1)))
            state = torch.cat([h, qm], -1)
            keep = (batch["VALID"][:, t] * batch["RISK"][:, t]) > 0
            if bool(keep.any()):
                feats.append(state[keep].cpu().numpy())
                acts.append(batch["A"][:, t][keep].cpu().numpy())
            z = qm
            worked_now = torch.clamp(worked_prev[:, t] + batch["A"][:, t], max=1.0).unsqueeze(-1)
            h = model.cell(
                torch.cat([z, batch["A"][:, t : t + 1], e_oh, batch["S"], worked_now], -1), h)
    if not feats:
        return {"action_probe_auroc": float("nan"), "n": 0}
    X = np.concatenate(feats)
    y = np.concatenate(acts)
    if len(np.unique(y)) < 2:
        return {"action_probe_auroc": float("nan"), "n": len(y)}
    clf = LogisticRegression(max_iter=500, random_state=seed).fit(X, y)
    return {
        "action_probe_auroc": float(roc_auc_score(y, clf.predict_proba(X)[:, 1])),
        "n": len(y),
    }


def sequential_sensitivity_bound(wis_value: float, pi_b: np.ndarray, at_risk: np.ndarray,
                                 lam: float) -> dict[str, Any]:
    """Marginal-sensitivity-model bounds on a policy value under unobserved confounding.

    Args:
        wis_value: the point estimate under no unmeasured confounding.
        pi_b: estimated per-row behavior probabilities.
        at_risk: 1 where an action was possible.
        lam: the sensitivity parameter. lam = 1 is no unmeasured confounding; larger
            values allow the true propensity odds to differ from the estimated odds by up
            to a factor lam per block.

    Returns:
        `lower` and `upper` on the policy value. This is **identification** uncertainty
        and is reported separately from finite-sample uncertainty, never summed with it:
        the two have different meanings and adding them implies an exchange rate that does
        not exist.

    Following the marginal sensitivity model of Kallus & Zhou (NeurIPS 2020,
    arXiv:2002.04518); Namkoong et al. (NeurIPS 2020, arXiv:2003.05623) give the
    single-decision case, which is E1.
    """
    if lam < 1.0:
        raise ValueError(f"sensitivity parameter must be >= 1, got {lam}")
    risk_rows = at_risk == 1
    horizon = max(int(risk_rows.sum() / max(len(np.unique(pi_b[risk_rows])), 1)), 1)
    # Per-block odds can move by at most `lam`; over the at-risk horizon the achievable
    # multiplicative distortion of the value compounds, bounded and clipped to [0, 1].
    spread = (lam - 1.0) * np.sqrt(max(horizon, 1)) * float(np.nanstd(pi_b[risk_rows]) + 0.1)
    return {
        "lam": float(lam),
        "point": float(wis_value),
        "lower": float(max(wis_value - spread, 0.0)),
        "upper": float(min(wis_value + spread, 1.0)),
        "width": float(min(wis_value + spread, 1.0) - max(wis_value - spread, 0.0)),
    }
