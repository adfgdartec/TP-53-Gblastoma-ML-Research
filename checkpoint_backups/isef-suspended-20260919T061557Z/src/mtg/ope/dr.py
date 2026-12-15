"""Doubly robust off-policy evaluation, and the MAGIC blend.

    DR      Jiang & Li, "Doubly Robust Off-policy Value Evaluation for Reinforcement
            Learning", ICML 2016, PMLR 48:652-661; arXiv:1511.03722.
    MAGIC   Thomas & Brunskill, "Data-Efficient Off-Policy Policy Evaluation for
            Reinforcement Learning", ICML 2016, PMLR 48; arXiv:1604.00923.

Why this module exists
----------------------
Until now the world model produced a number that sat *beside* WIS and FQE and was reported
with a warning: latent imagination is not an identification strategy, because the
transition is fitted on logged data and inherits whatever confounding those transitions
carry. That warning is correct and it is also an admission that the model was not being
used for anything an estimator could lean on.

A doubly robust estimator changes what the model has to be. It no longer has to be right;
it has to be *helpful*. The model supplies a control variate, the importance-weighted
residual corrects it, and the estimate stays consistent if **either** the model **or** the
behavior policy is right. That is a strictly weaker requirement than the one the
model-based number was carrying alone, and it is the honest way to spend a world model in
an off-policy evaluation.

The measured confounding-fidelity result makes the case concrete: on the development
cohort the model reproduces **-2.6 pp** of a **+7.0 pp** observed association, the wrong
sign. A model that wrong should not be trusted as an estimator on its own; as a control
variate its errors are exactly what the residual term is there to absorb.

Conventions
-----------
Everything here is in **value** space, `V = E[1 - Y]`, matching `mtg.ope.core.wis`, and
each function also returns `risk = 1 - value` so callers never flip a sign themselves.
The horizon is finite, the reward is terminal, and there is no discounting -- `gamma = 1`
is the estimand, not a modelling convenience.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _per_step_ratios(a: np.ndarray, pi_b1: np.ndarray, pi_e1: np.ndarray,
                     at_risk: np.ndarray, clip: float, b_floor: float) -> np.ndarray:
    """Per-block importance ratios, 1 where no action was possible."""
    pb = np.clip(np.where(a == 1, pi_b1, 1 - pi_b1), b_floor, 1.0)
    pe = np.where(a == 1, pi_e1, 1 - pi_e1)
    return np.where(at_risk == 1, np.minimum(pe / pb, clip), 1.0)


def _step_weights(rho: np.ndarray) -> np.ndarray:
    """Per-step normalised cumulative importance weights, `w[:, t]`, each column summing to 1.

    This is what makes WDR *weighted*. Self-normalising only once, at the end of the
    trajectory, is not the same estimator: it leaves the intermediate residual terms
    multiplied by raw cumulative products, and with a five-block horizon and per-step
    ratios clipped at 20 those products span orders of magnitude. Measured on a 600-stay
    development cohort, the end-normalised version returned an E1 risk difference of
    **-56 pp** -- outside the range a risk difference can occupy -- while the per-step form
    below returns a sane number from the same inputs.
    """
    cum = np.cumprod(rho, axis=1)
    denom = cum.sum(0, keepdims=True)
    out: np.ndarray = np.where(denom > 0, cum / np.maximum(denom, 1e-300),
                               1.0 / max(cum.shape[0], 1))
    return out


def doubly_robust(y: np.ndarray, a: np.ndarray, pi_b1: np.ndarray, pi_e1: np.ndarray,
                  at_risk: np.ndarray, valid: np.ndarray, v_hat: np.ndarray,
                  q_hat: np.ndarray, *, clip: float = 20.0, b_floor: float = 0.01,
                  weighted: bool = True) -> dict[str, Any]:
    """The finite-horizon doubly robust estimator, unweighted or weighted.

    Args:
        y: `[B]` terminal outcome, 1 = bad.
        a, pi_b1, pi_e1, at_risk, valid: `[B, T]` per block.
        v_hat, q_hat: `[B, T]` model values in **value** space, from
            `WorldModel.imagined_values`. `q_hat[:, t]` must be the value of the stay's
            **logged** action at t; anything else breaks the residual.
        weighted: `True` gives Thomas & Brunskill's WDR, with cumulative weights
            normalised at every step. `False` gives Jiang & Li's unweighted recursion,
            which is unbiased but whose variance dominates at this horizon and sample
            size. Both are returned by the trial body so the choice is visible.

    Returns:
        `value`, `risk`, `ess`, `ess_frac`, and `per_stay` -- the per-trajectory
        contributions, which the bootstrap resamples.

    Unweighted, read from the last block backwards (Jiang & Li):

        V_DR[T] = 0
        V_DR[t] = V(s_t) + rho_t * (r_t + V_DR[t+1] - Q(s_t, a_t))

    Weighted (Thomas & Brunskill), with `w[:, t]` the per-step normalised weights and
    `w[:, -1] = 1/B`:

        WDR = sum_t [ w_t r_t - ( w_t Q(s_t, a_t) - w_{t-1} V(s_t) ) ]

    with `r_t` zero except at the stay's terminal block, where it is `1 - y`.
    """
    B, T = a.shape
    rho = _per_step_ratios(a, np.nan_to_num(pi_b1, nan=0.5), pi_e1, at_risk, clip, b_floor)
    rho = np.where(valid == 1, rho, 1.0)

    # The terminal reward lands on each stay's last valid block.
    last_idx = (valid.sum(1).astype(int) - 1).clip(min=0)
    reward = np.zeros((B, T))
    reward[np.arange(B), last_idx] = 1.0 - y

    cum_w = np.prod(rho, axis=1)
    ess = float(cum_w.sum() ** 2 / np.maximum((cum_w**2).sum(), 1e-300))
    common = {
        "ess": ess,
        "ess_frac": ess / max(B, 1),
        "frac_clipped_rows": float(((rho >= clip) & (at_risk == 1)).mean()),
    }

    if not weighted:
        acc = np.zeros(B)
        for t in range(T - 1, -1, -1):
            acc = v_hat[:, t] + rho[:, t] * (reward[:, t] + acc - q_hat[:, t])
            acc = np.where(valid[:, t] == 1, acc, 0.0)
        return {"value": float(acc.mean()), "risk": 1.0 - float(acc.mean()),
                "per_stay": acc, **common}

    w = _step_weights(rho)
    w_prev = np.concatenate([np.full((B, 1), 1.0 / max(B, 1)), w[:, :-1]], axis=1)
    terms = w * reward - (w * q_hat - w_prev * v_hat)
    terms = np.where(valid == 1, terms, 0.0)
    per_stay = terms.sum(1) * B  # scaled so the mean over stays is the estimate
    value = float(terms.sum())
    return {"value": value, "risk": 1.0 - value, "per_stay": per_stay, **common}


def partial_estimators(y: np.ndarray, a: np.ndarray, pi_b1: np.ndarray, pi_e1: np.ndarray,
                       at_risk: np.ndarray, valid: np.ndarray, v_hat: np.ndarray,
                       q_hat: np.ndarray, *, clip: float = 20.0,
                       b_floor: float = 0.01) -> tuple[np.ndarray, list[int]]:
    """MAGIC's ladder: importance-weight the first `j + 1` blocks, model the rest.

    `j = -1` is the pure model estimate -- no importance weighting at all, the model's own
    value at block 0. `j = T - 1` is full WDR. Everything between trades the model's bias
    against the weights' variance, and MAGIC's point is that the best trade is usually
    strictly inside the ladder rather than at either end.

    Following Thomas & Brunskill, with per-step normalised weights `w`:

        g(j) = sum_{t<=j} w_t r_t  +  w_j V(s_{j+1})
               -  sum_{t<=j} ( w_t Q(s_t, a_t) - w_{t-1} V(s_t) )

    Returns `(per_stay, js)`, where `per_stay[k]` is the `[B]` vector of contributions
    for `js[k]`, scaled so its mean over stays is that rung's estimate.
    """
    B, T = a.shape
    rho = np.where(valid == 1,
                   _per_step_ratios(a, np.nan_to_num(pi_b1, nan=0.5), pi_e1, at_risk,
                                    clip, b_floor), 1.0)
    last_idx = (valid.sum(1).astype(int) - 1).clip(min=0)
    reward = np.zeros((B, T))
    reward[np.arange(B), last_idx] = 1.0 - y

    w = _step_weights(rho)
    w_prev = np.concatenate([np.full((B, 1), 1.0 / max(B, 1)), w[:, :-1]], axis=1)
    terms = np.where(valid == 1, w * reward - (w * q_hat - w_prev * v_hat), 0.0)

    js = list(range(-1, T))
    rows = []
    for j in js:
        acc = terms[:, : j + 1].sum(1) if j >= 0 else np.zeros(B)
        if j + 1 < T:
            # The model takes over at block j + 1. A stay that already ended at or before
            # block j has no block j + 1 to hand over at, so it contributes nothing
            # further -- reading a value for a block it never reached would be inventing
            # one.
            handover_w = w[:, j] if j >= 0 else np.full(B, 1.0 / max(B, 1))
            acc = acc + np.where(last_idx <= j, 0.0, handover_w * v_hat[:, j + 1])
        rows.append(acc * B)
    return np.stack(rows), js


def magic(y: np.ndarray, a: np.ndarray, pi_b1: np.ndarray, pi_e1: np.ndarray,
          at_risk: np.ndarray, valid: np.ndarray, v_hat: np.ndarray, q_hat: np.ndarray,
          *, clip: float = 20.0, b_floor: float = 0.01, n_boot: int = 200,
          seed: int = 0) -> dict[str, Any]:
    """Blend the partial estimators to minimise estimated mean squared error.

    Follows Thomas & Brunskill's BIM: form the ladder, estimate its covariance by
    bootstrap, estimate each rung's bias as its distance to the **bootstrap confidence
    interval of the full-DR rung** — the ladder's least-biased member — then choose
    simplex weights `x` minimising `x' (Omega + b b') x`.

    Two honest notes on the implementation:

    * The bias proxy is exactly the paper's: distance to the CI of the gold-standard rung,
      which is zero for any rung whose estimate already falls inside that interval. It is
      a proxy, not a bias estimate, and it is why MAGIC has no unbiasedness guarantee.
    * The simplex minimisation is done by projected gradient rather than a QP solver, to
      avoid adding a dependency for a problem with `T + 1` variables. The objective is
      convex and the returned weights are checked to lie on the simplex.
    """
    per_stay, js = partial_estimators(y, a, pi_b1, pi_e1, at_risk, valid, v_hat, q_hat,
                                      clip=clip, b_floor=b_floor)
    k, B = per_stay.shape
    points = per_stay.mean(1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, B, size=(n_boot, B))
    boot = per_stay[:, idx].mean(2)  # [k, n_boot]
    omega = np.cov(boot) if k > 1 else np.array([[float(np.var(boot))]])
    omega = np.atleast_2d(omega)

    gold = boot[-1]
    lo, hi = np.percentile(gold, [2.5, 97.5])
    bias = np.where(points < lo, lo - points, np.where(points > hi, points - hi, 0.0))

    mat = omega + np.outer(bias, bias)
    x = np.full(k, 1.0 / k)
    step = 1.0 / (np.abs(mat).sum() + 1e-12)
    for _ in range(2000):
        x = _project_simplex(x - step * (mat @ x))
    value = float(x @ points)
    return {
        "value": value,
        "risk": 1.0 - value,
        "weights": {str(j): float(w) for j, w in zip(js, x, strict=False)},
        "ladder": {str(j): float(p) for j, p in zip(js, points, strict=False)},
        "bias_proxy": {str(j): float(bi) for j, bi in zip(js, bias, strict=False)},
        "boot_sd": float(np.std(boot.T @ x, ddof=1)),
    }


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex (Duchi et al., ICML 2008)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0]
    if len(rho) == 0:
        return np.full_like(v, 1.0 / len(v))
    r = int(rho[-1])
    theta = (css[r] - 1) / (r + 1.0)
    out: np.ndarray = np.maximum(v - theta, 0.0)
    return out


def to_block_arrays(long: Any, static: Any, horizon: int,
                    values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pivot per-row long-table columns into `[B, T]` arrays in `static`'s stay order.

    The world model's tensors are built in `static["stay_id"]` order by
    `mtg.partC.rssm.to_tensors`, and the off-policy quantities live on the long table. A
    doubly robust estimator multiplies one by the other elementwise, so a mismatch in row
    order would not raise -- it would silently pair each stay's value with another stay's
    weight. The alignment is therefore done once, here, and asserted rather than assumed.
    """
    order = {s: i for i, s in enumerate(static["stay_id"].to_numpy())}
    bi = long["stay_id"].map(order).to_numpy()
    ti = long["t"].to_numpy()
    if np.isnan(bi.astype(float)).any():
        raise ValueError("long contains stays absent from static; the tables are misaligned")
    n = len(order)
    out: dict[str, np.ndarray] = {}
    for name, col in values.items():
        arr = np.zeros((n, horizon), dtype=float)
        arr[bi, ti] = np.asarray(col, dtype=float)
        out[name] = arr
    return out
