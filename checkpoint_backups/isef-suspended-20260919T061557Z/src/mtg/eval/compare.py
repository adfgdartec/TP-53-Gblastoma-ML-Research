"""Three-way comparison on common estimands.

E1: risk(work up in block 0) - risk(no workup in block 0, then usual care)
E2: risk(work up in block 0) - risk(never work up during follow-up)

Estimator -> estimand map (anything else is an apples-to-oranges comparison):
  A_naive (ever_workup S-learner)      -> nominally E2, immortal-time biased
  A_aligned (a0 S-learner)             -> E1
  B_aipw (a0)                          -> E1
  B_ccw                                -> E2
  C0_* (MDP state, no latent)          -> E1, E2
  C1_* (state + etiology belief)       -> E1, E2
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from mtg.ope import run_ope
from mtg.partA.predictive import slearner_rd
from mtg.partB.causal import aipw, ccw_early_vs_never, fit_workup_hazard
from mtg.partC.belief import LatentClassBelief
from mtg.utils.errors import EstimandError

ESTIMAND = {"A_naive": "E2", "A_aligned": "E1", "B_aipw": "E1", "B_ccw": "E2",
            "C0_wis_E1": "E1", "C0_fqe_E1": "E1", "C0_wis_E2": "E2", "C0_fqe_E2": "E2",
            "C1_wis_E1": "E1", "C1_fqe_E1": "E1", "C1_wis_E2": "E2", "C1_fqe_E2": "E2"}


def add_state(long: pd.DataFrame, static: pd.DataFrame, obs_cols: list[str], static_cols: list[str]):
    L = long.merge(static[["stay_id"] + static_cols], on="stay_id", how="left")
    L.index = long.index
    mask_cols = [c for c in L.columns if c.startswith("m_")]
    state = obs_cols + mask_cols + static_cols + ["worked"]
    return L, state


def run_all(static, long, obs_cols, static_cols, cfg: dict, belief_model=None, seed=0,
            model_seed=None) -> dict:
    """Run every registered estimator on one dataset.

    Args:
        seed: the data seed. Identifies the patient draw or bootstrap resample.
        model_seed: the model-fitting seed (cross-fit folds, tree seeds, EM restarts).
            Defaults to `seed`. Pass it separately whenever the two must vary
            independently -- the variance decomposition in EXP-23 is exactly the
            question of how much of the between-run spread comes from each, and it
            cannot be answered if one integer drives both.

    Returns:
        `{"estimates": {name: risk difference}, "diagnostics": {...},
          "belief_model": fitted model}`.
    """
    eps = cfg.get("eps", 0.05)
    if model_seed is None:
        model_seed = seed
    base = static_cols + ["x0_" + c for c in obs_cols]
    est, diag = {}, {}
    est["A_naive"] = slearner_rd(static, base, "ever_workup", "y", seed=model_seed)["rd"]
    est["A_aligned"] = slearner_rd(static, base, "a0", "y", seed=model_seed)["rd"]
    b = aipw(static, base, "a0", "y", seed=model_seed)
    est["B_aipw"] = b["rd"]
    diag["B_aipw"] = {k: b[k] for k in ("rd_lo", "rd_hi", "rr", "evalue", "overlap")}
    diag["B_aipw_max_abs_smd"] = float(b["balance"]["smd_weighted"].abs().max())
    L, state = add_state(long, static, obs_cols, static_cols)
    h = fit_workup_hazard(L, state, seed=model_seed)
    c = ccw_early_vs_never(static, L, h, grace_blocks=cfg.get("grace_blocks", 1))
    est["B_ccw"] = c["rd"]
    diag["B_ccw"] = {k: v for k, v in c.items() if k != "rd"}

    # One behavior policy, shared by C0 and C1. The E1 comparator (`delay_then_usual`)
    # embeds "usual care", so refitting the behavior policy per arm would give C0 and
    # C1 different comparators and make the C0-vs-C1 ablation a comparison of two
    # different estimands rather than of two state representations.
    o0 = run_ope(L, static, state, eps, seed=model_seed, pi_b1=h,
                 min_ess_fraction=cfg.get("min_ess_fraction", 0.05),
                 min_rows_per_action=cfg.get("min_rows_per_action", 30),
                 behavior_tolerance=cfg.get("behavior_check_tolerance", 0.01))
    for e in ("E1", "E2"):
        for m in ("wis", "fqe"):
            est[f"C0_{m}_{e}"] = o0[f"{e}_rd_{m}"]
    diag["C0_ess_early"] = o0["early"]["wis"]["ess"]
    diag["C0_behavior_check"] = o0["behavior_check"]
    diag["C0_flags"] = o0["diagnostics"]["flags"]

    if belief_model is None:
        belief_model = LatentClassBelief(obs_cols, K=cfg.get("K", 4), seed=model_seed).fit(long)
    bel = belief_model.filter(long)
    bcols = [f"belief_{k}" for k in range(bel.shape[1])]
    L1 = L.copy()
    L1[bcols] = bel
    o1 = run_ope(L1, static, state + bcols, eps, seed=model_seed, pi_ref=h,
                 min_ess_fraction=cfg.get("min_ess_fraction", 0.05),
                 min_rows_per_action=cfg.get("min_rows_per_action", 30),
                 behavior_tolerance=cfg.get("behavior_check_tolerance", 0.01))
    for e in ("E1", "E2"):
        for m in ("wis", "fqe"):
            est[f"C1_{m}_{e}"] = o1[f"{e}_rd_{m}"]
    diag["C1_ess_early"] = o1["early"]["wis"]["ess"]
    diag["C1_behavior_check"] = o1["behavior_check"]
    diag["C1_flags"] = o1["diagnostics"]["flags"]
    diag["belief_bic"] = belief_model.bic_
    if "E" in static.columns:  # simulator only
        last = long.groupby("stay_id").tail(1).index
        diag["belief_alignment"] = belief_model.alignment(bel[long.index.get_indexer(last)],
                                                          static.set_index("stay_id").loc[long.loc[last, "stay_id"], "E"].to_numpy())
    return {"estimates": est, "diagnostics": diag, "belief_model": belief_model}


# --------------------------------------------------------------------------
def resample_stays(static, long, rng):
    ids = static["stay_id"].to_numpy()
    pick = rng.choice(ids, len(ids), replace=True)
    new = pd.DataFrame({"stay_id": pick, "new_id": np.arange(len(pick))})
    s = new.merge(static, on="stay_id").drop(columns="stay_id").rename(columns={"new_id": "stay_id"})
    l = new.merge(long, on="stay_id").drop(columns="stay_id").rename(columns={"new_id": "stay_id"})
    s = s.sort_values("stay_id").reset_index(drop=True)
    l = l.sort_values(["stay_id", "t"]).reset_index(drop=True)
    return s, l


def paired_bootstrap(static, long, obs_cols, static_cols, cfg, n_boot=200, seed=0, refit_belief=True):
    """Resample patients, recompute every estimator on the same resample. Pairing is what
    makes the between-paradigm difference CI much tighter than comparing two marginal CIs."""
    rng = np.random.default_rng(seed)
    fixed_bm = None
    if not refit_belief:
        fixed_bm = run_all(static, long, obs_cols, static_cols, cfg, seed=seed)["belief_model"]
    draws = []
    for b in range(n_boot):
        s, l = resample_stays(static, long, rng)
        # The resample index drives the DATA stream only. The model seed is held fixed
        # so that the spread across replicates measures sampling variability, not
        # variability in model fitting; those two are separated deliberately in EXP-23.
        r = run_all(s, l, obs_cols, static_cols, cfg,
                    belief_model=None if refit_belief else fixed_bm,
                    seed=seed + b + 1, model_seed=seed)
        draws.append(r["estimates"])
    return pd.DataFrame(draws)


def summarize(point: dict, boot: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Percentile CIs per estimator plus pairwise TOST equivalence within each estimand."""
    rows = []
    for k, v in point.items():
        lo, hi = np.quantile(boot[k], [alpha / 2, 1 - alpha / 2]) if k in boot else (np.nan, np.nan)
        rows.append({"estimator": k, "estimand": ESTIMAND.get(k, "?"), "rd": v, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def assert_same_estimand(a: str, b: str) -> None:
    """Refuse a cross-estimand comparison in code, not by convention.

    Raises:
        EstimandError: if the two estimators answer different questions. Comparing E1
            against E2 produces a number that looks like disagreement between methods
            but is disagreement between estimands.
    """
    if a not in ESTIMAND or b not in ESTIMAND:
        raise EstimandError(f"unregistered estimator in comparison: {a!r} vs {b!r}")
    if ESTIMAND[a] != ESTIMAND[b]:
        raise EstimandError(
            f"{a} estimates {ESTIMAND[a]} and {b} estimates {ESTIMAND[b]}; these answer "
            "different questions and must not be compared"
        )


def pairwise_tost(point: dict, boot: pd.DataFrame, delta: float, alpha: float = 0.05) -> pd.DataFrame:
    """H0 of the proposal ('paradigms do not meaningfully disagree') is an equivalence claim.
    Declare equivalence only if the (1-2alpha) CI of the paired difference sits inside
    (-delta, +delta) (Schuirmann 1987). Declare disagreement if the (1-alpha) CI excludes 0.
    Both can hold at once ('equivalent_but_nonzero': a real but clinically negligible gap).
    Everything else is 'inconclusive' and must be reported as such."""
    keys = [k for k in point if k in boot]
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if ESTIMAND.get(a) != ESTIMAND.get(b):
                continue
            d = boot[a] - boot[b]
            lo90, hi90 = np.quantile(d, [alpha, 1 - alpha])
            lo95, hi95 = np.quantile(d, [alpha / 2, 1 - alpha / 2])
            equiv = lo90 > -delta and hi90 < delta
            differ = lo95 > 0 or hi95 < 0
            verdict = ("equivalent_but_nonzero" if (equiv and differ) else "equivalent" if equiv
                       else "disagree" if differ else "inconclusive")
            out.append({"a": a, "b": b, "estimand": ESTIMAND[a], "diff": point[a] - point[b],
                        "ci90": (round(lo90, 4), round(hi90, 4)), "ci95": (round(lo95, 4), round(hi95, 4)),
                        "verdict": verdict})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
def mde_risk_difference(n: int, p_treat: float, base_risk: float, alpha=0.05, power=0.8) -> float:
    """Minimum detectable |RD| for a two-arm comparison (normal approximation, no design effect).
    Weighting and covariate adjustment change this; treat it as an optimistic bound."""
    n1, n0 = n * p_treat, n * (1 - p_treat)
    se = np.sqrt(base_risk * (1 - base_risk) * (1 / n1 + 1 / n0))
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)


def tost_n_required(delta: float, p_treat: float, base_risk: float, true_diff=0.0, alpha=0.05, power=0.8) -> int:
    """Patients needed so that a TOST with margin delta has the requested power."""
    z = norm.ppf(1 - alpha) + norm.ppf(1 - (1 - power) / 2 if true_diff == 0 else power)
    var_unit = base_risk * (1 - base_risk) * (1 / p_treat + 1 / (1 - p_treat))
    return int(np.ceil(var_unit * (z / (delta - abs(true_diff))) ** 2))
