"""Part C: dual off-policy evaluation (WIS + FQE) for workup policies.

Reward: single terminal reward R = 1 - y (alive and not in hospice at day 30).
So V(pi) = 1 - risk(pi), and RD(pi_1, pi_0) = V(pi_0) - V(pi_1).

Evaluation policies are softened (eps) because deterministic policies make importance
weights vanish on every trajectory that deviates once. The simulator reports truth for
the same softened policies, so the comparison is exact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from mtg.partB.causal import fit_workup_hazard


# --------------------------------------------------------------------------
def eval_policy_p1(name: str, long: pd.DataFrame, eps: float, pi_b1: np.ndarray | None = None,
                   eig: np.ndarray | None = None, eig_thr: float | None = None) -> np.ndarray:
    """P(workup | row) under a named evaluation policy (only meaningful on at-risk rows)."""
    t = long["t"].to_numpy()
    if name == "early":
        return np.where(t == 0, 1 - eps, eps)
    if name == "never":
        return np.full(len(long), eps)
    if name == "delay_usual":
        if pi_b1 is None:
            raise ValueError("delay_usual needs the estimated behavior policy")
        return np.where(t == 0, eps, pi_b1)
    if name == "efe":
        if eig is None or eig_thr is None:
            raise ValueError("efe policy needs EIG per row and a threshold")
        return np.where(eig > eig_thr, 1 - eps, eps)
    raise KeyError(name)


def _action_prob(p1, a):
    return np.where(a == 1, p1, 1 - p1)


# --------------------------------------------------------------------------
def wis(long: pd.DataFrame, static: pd.DataFrame, pi_b1: np.ndarray, pi_e1: np.ndarray,
        y_col="y", clip: float = 20.0, b_floor: float = 0.01) -> dict:
    risk = long["at_risk"].to_numpy() == 1
    a = long["a"].to_numpy()
    pb = np.clip(_action_prob(np.nan_to_num(pi_b1, nan=0.5), a), b_floor, 1.0)
    pe = _action_prob(pi_e1, a)
    ratio = np.where(risk, np.minimum(pe / pb, clip), 1.0)
    logw = pd.Series(np.log(np.maximum(ratio, 1e-300))).groupby(long["stay_id"].values).sum()
    w = np.exp(logw)
    R = 1 - static.set_index("stay_id")[y_col].reindex(w.index)
    V = float((w * R).sum() / w.sum())
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    return {"value": V, "risk": 1 - V, "ess": ess, "ess_frac": ess / len(w),
            "frac_clipped_rows": float(((pe / pb) > clip)[risk].mean())}


# --------------------------------------------------------------------------
def _regressor(seed, max_iter):
    return HistGradientBoostingRegressor(max_iter=max_iter, max_depth=3, learning_rate=0.05,
                                         min_samples_leaf=20, random_state=seed)


def fqe(long: pd.DataFrame, static: pd.DataFrame, state_cols: list[str], pi_e1: np.ndarray,
        y_col="y", seed=0, max_iter=150, min_rows_per_action: int = 30) -> dict:
    """Finite-horizon fitted Q evaluation, backward over blocks.

    Q_t(s, a) = E[target | s, a];  target = R if the trajectory ends at t else V_{t+1}(s').
    V_t(s)    = sum_a pi_e(a|s) Q_t(s, a), with a forced to 0 on rows not at risk.

    One regressor per (block, action). A single regressor with `a` as an input feature
    lets tree regularisation shrink the action effect toward zero (the same failure as
    an S-learner), which biases every policy contrast toward the null."""
    L = long.copy()
    L["_R"] = 1.0 - L["stay_id"].map(static.set_index("stay_id")[y_col]).to_numpy(dtype=float)
    L["_p1"] = np.where(L["at_risk"] == 1, pi_e1, 0.0)
    H = int(L["t"].max()) + 1
    V_next = None  # Series indexed by stay_id: V_{t+1}(s_{t+1})
    n_small = 0
    for t in reversed(range(H)):
        rows = L[L["t"] == t]
        target = rows["_R"].to_numpy(dtype=float).copy()
        cont = rows["last"].to_numpy() == 0
        if cont.any():
            target[cont] = V_next.reindex(rows.loc[cont, "stay_id"]).to_numpy()
        X = rows[state_cols]
        a = rows["a"].to_numpy()
        q = {}
        pooled = None
        for act in (0, 1):
            sel = a == act
            if sel.sum() >= min_rows_per_action:
                q[act] = np.clip(_regressor(seed, max_iter).fit(X[sel], target[sel]).predict(X), 0, 1)
            else:  # too few rows for this action at this block: fall back to a pooled model
                n_small += 1
                if pooled is None:
                    Xa = X.assign(_a=a)
                    pooled = _regressor(seed, max_iter).fit(Xa, target)
                q[act] = np.clip(pooled.predict(X.assign(_a=act)), 0, 1)
        p1 = rows["_p1"].to_numpy()
        v = p1 * q[1] + (1 - p1) * q[0]
        V_next = pd.Series(v, index=rows["stay_id"].to_numpy())
    V0 = float(V_next.mean())
    return {"value": V0, "risk": 1 - V0, "n_pooled_fallbacks": n_small}


# --------------------------------------------------------------------------
def run_ope(long: pd.DataFrame, static: pd.DataFrame, state_cols: list[str], eps: float, y_col="y",
            clip=20.0, seed=0, extra_policies: dict | None = None, *,
            pi_b1: np.ndarray | None = None, pi_ref: np.ndarray | None = None,
            min_ess_fraction: float = 0.05,
            min_rows_per_action: int = 30, behavior_tolerance: float = 0.01,
            logger=None) -> dict:
    """Estimate the behavior policy, then run WIS and FQE for early / never / delay_usual.

    Args:
        long: the validated long table; one row per (stay, block).
        static: the validated static table; supplies the terminal outcome `y_col`.
        state_cols: columns forming the evaluation state. Anything omitted here is
            assumed not to drive the clinician's decision -- that is the sequential
            exchangeability assumption, and it is not testable from these data.
        eps: policy softening. Deterministic policies make importance weights vanish on
            every trajectory that deviates once.
        pi_b1: a pre-fitted behavior policy used in the importance-weight denominator.
            Leave as None to fit it from `state_cols`. Each arm should use its own,
            because how well an arm models the logged policy is part of what the arm
            is being judged on.
        pi_ref: the reference behavior policy used only to construct the `delay_usual`
            evaluation policy. This must be SHARED across arms. "Usual care" is the
            comparator that defines E1, so letting each arm build it from its own
            fitted policy points the arms at different estimands and turns a
            state-representation ablation into a comparison of two different questions.
            Defaults to `pi_b1`, which reproduces the pre-restructure behavior.
        min_ess_fraction: below this, the WIS estimate is flagged unreliable and the
            flag propagates into the results file.
        min_rows_per_action: fitted-Q falls back to a pooled regressor below this many
            rows for an action at a block. The fallback is the S-learner failure mode
            that shrinks the contrast toward the null, so its count is reported.
        behavior_tolerance: the behavior check must reproduce the observed risk within
            this absolute difference.
        logger: optional `RunLogger`; diagnostics are emitted as flags when supplied.

    Returns:
        A dict of per-policy WIS and FQE results, the E1/E2 risk differences under each,
        `behavior_check`, and a `diagnostics` block carrying every flag raised.

    Assumptions:
        Consistency, sequential exchangeability given `state_cols`, positivity, correct
        exposure timing, and complete outcome ascertainment. None is verified here.
    """
    if pi_b1 is None:
        pi_b1 = fit_workup_hazard(long, state_cols, seed=seed)
    pi_b1_filled = np.nan_to_num(pi_b1, nan=0.0)
    pi_ref_filled = pi_b1_filled if pi_ref is None else np.nan_to_num(pi_ref, nan=0.0)
    out: dict = {}
    flags: list[dict] = []
    names = ["early", "never", "delay_usual"]
    policies = {name: eval_policy_p1(name, long, eps, pi_b1=pi_ref_filled) for name in names}
    policies.update(extra_policies or {})
    for name, p1 in policies.items():
        w = wis(long, static, pi_b1, p1, y_col, clip)
        q = fqe(long, static, state_cols, p1, y_col, seed, min_rows_per_action=min_rows_per_action)
        out[name] = {"wis": w, "fqe": q}
        if w["ess_frac"] < min_ess_fraction:
            flags.append({"flag": "low_ess", "policy": name, "ess_frac": w["ess_frac"],
                          "threshold": min_ess_fraction})
        if q["n_pooled_fallbacks"]:
            flags.append({"flag": "fqe_pooled_fallback", "policy": name,
                          "n_blocks": q["n_pooled_fallbacks"],
                          "note": "pooled regressor shrinks the action contrast toward the null"})

    observed = float(static[y_col].mean())
    check_risk = fqe(long, static, state_cols, pi_b1_filled, y_col, seed,
                     min_rows_per_action=min_rows_per_action)["risk"]
    gap = abs(check_risk - observed)
    out["behavior_check"] = {"observed_risk": observed, "fqe_risk": check_risk, "abs_gap": gap,
                             "within_tolerance": bool(gap <= behavior_tolerance)}
    if gap > behavior_tolerance:
        flags.append({"flag": "behavior_check_failed", "abs_gap": gap,
                      "tolerance": behavior_tolerance})

    for est in ("wis", "fqe"):
        out[f"E1_rd_{est}"] = out["early"][est]["risk"] - out["delay_usual"][est]["risk"]
        out[f"E2_rd_{est}"] = out["early"][est]["risk"] - out["never"][est]["risk"]
    out["pi_b1"] = pi_b1
    out["diagnostics"] = {"flags": flags, "n_flags": len(flags)}
    if logger is not None:
        for f in flags:
            logger.flag(f["flag"], **{k: v for k, v in f.items() if k != "flag"})
    return out
