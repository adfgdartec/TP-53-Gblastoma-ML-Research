"""Part B: static causal inference paradigm.

B_aipw : cross-fitted augmented IPW (doubly robust) for the point exposure a0
         (workup in block 0). Estimand E1: early vs usual care.
B_ccw  : clone-censor-weight target-trial emulation for early vs never (estimand E2).
         This is the correct way to use a "received workup" exposure without
         immortal-time bias (Hernan et al. 2016; Maringe et al. 2020).
Every estimate is returned with overlap diagnostics, covariate balance, and an
E-value (VanderWeele & Ding 2017).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mtg.partA.predictive import make_gbm


def logistic_ps(seed=0, C=1.0):
    """Propensity pipeline. `seed` is passed through, not decorative.

    lbfgs is deterministic today, so this changes no current number; a solver change or a
    switch to a stochastic one would have made the advertised seed a lie without a single
    test failing.
    """
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000, random_state=seed))


# ---------------------------------------------------------------------------
def e_value(rr: float, lo: float | None = None, hi: float | None = None) -> dict:
    """E-value for a risk ratio and for the CI limit closest to the null."""
    def ev(r):
        r = 1.0 / r if r < 1 else r
        return r + np.sqrt(r * (r - 1.0))

    out = {"rr": rr, "e_point": ev(rr)}
    if lo is not None and hi is not None:
        if rr >= 1:
            out["e_ci"] = 1.0 if lo <= 1 else ev(lo)
        else:
            out["e_ci"] = 1.0 if hi >= 1 else ev(hi)
    return out


def smd(x: np.ndarray, a: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones_like(x, float) if w is None else w
    ok = ~np.isnan(x)
    x, a, w = x[ok], a[ok], w[ok]
    m1 = np.average(x[a == 1], weights=w[a == 1])
    m0 = np.average(x[a == 0], weights=w[a == 0])
    v1 = np.average((x[a == 1] - m1) ** 2, weights=w[a == 1])
    v0 = np.average((x[a == 0] - m0) ** 2, weights=w[a == 0])
    return float((m1 - m0) / np.sqrt((v1 + v0) / 2 + 1e-12))


def balance_table(df: pd.DataFrame, covars: list[str], a: np.ndarray, w: np.ndarray) -> pd.DataFrame:
    rows = [{"covariate": c, "smd_raw": smd(df[c].to_numpy(float), a), "smd_weighted": smd(df[c].to_numpy(float), a, w)}
            for c in covars]
    t = pd.DataFrame(rows)
    t["imbalanced"] = t["smd_weighted"].abs() > 0.1
    return t


def overlap_summary(ps: np.ndarray, a: np.ndarray, trim=(0.01, 0.99)) -> dict:
    q = [0.01, 0.05, 0.5, 0.95, 0.99]
    return {
        "ps_treated_q": np.quantile(ps[a == 1], q).round(4).tolist(),
        "ps_control_q": np.quantile(ps[a == 0], q).round(4).tolist(),
        "frac_outside_trim": float(((ps < trim[0]) | (ps > trim[1])).mean()),
        "n_treated": int(a.sum()), "n_control": int((1 - a).sum()),
    }


# ---------------------------------------------------------------------------
def aipw(static: pd.DataFrame, covars: list[str], treat: str, y_col: str, n_folds=5,
         trim=(0.01, 0.99), seed=0, outcome_kind="xgboost") -> dict:
    X = static[covars]
    a = static[treat].to_numpy().astype(int)
    y = static[y_col].to_numpy().astype(float)
    n = len(y)
    ps, mu1, mu0 = np.zeros(n), np.zeros(n), np.zeros(n)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, 2 * y.astype(int) + a):
        ps[te] = logistic_ps(seed).fit(X.iloc[tr], a[tr]).predict_proba(X.iloc[te])[:, 1]
        for arm, store in ((1, mu1), (0, mu0)):
            idx = tr[a[tr] == arm]
            m = make_gbm(outcome_kind, seed).fit(X.iloc[idx], y[idx])
            store[te] = m.predict_proba(X.iloc[te])[:, 1]
    ps_c = np.clip(ps, *trim)
    phi1 = mu1 + a * (y - mu1) / ps_c
    phi0 = mu0 + (1 - a) * (y - mu0) / (1 - ps_c)
    r1, r0 = phi1.mean(), phi0.mean()
    rd = r1 - r0
    se_rd = np.std(phi1 - phi0, ddof=1) / np.sqrt(n)
    # delta method on log RR
    se_logrr = np.sqrt(np.var(phi1 / r1 - phi0 / r0, ddof=1) / n)
    rr = r1 / r0
    z = norm.ppf(0.975)
    rr_lo, rr_hi = rr * np.exp(-z * se_logrr), rr * np.exp(z * se_logrr)
    w = np.where(a == 1, 1 / ps_c, 1 / (1 - ps_c))
    return {
        "risk1": r1, "risk0": r0, "rd": rd, "rd_lo": rd - z * se_rd, "rd_hi": rd + z * se_rd,
        "rr": rr, "rr_lo": rr_lo, "rr_hi": rr_hi, "evalue": e_value(rr, rr_lo, rr_hi),
        "overlap": overlap_summary(ps, a, trim), "balance": balance_table(static, covars, a, w),
        "ps": ps,
    }


# ---------------------------------------------------------------------------
def fit_workup_hazard(long: pd.DataFrame, state_cols: list[str], n_folds=5, seed=0) -> np.ndarray:
    """Cross-fitted P(a_t=1 | state_t) on at-risk rows. Returns an array aligned with
    `long` (NaN on rows not at risk). Folds are split by stay, never by row."""
    h = np.full(len(long), np.nan)
    risk = long.index[long["at_risk"] == 1].to_numpy()
    sub = long.loc[risk]
    stays = sub["stay_id"].unique()
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(stays, rng.integers(0, n_folds, len(stays))))
    folds = sub["stay_id"].map(fold_of).to_numpy()
    X = sub[state_cols + ["t"]]
    a = sub["a"].to_numpy()
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        if a[tr].min() == a[tr].max():
            h[risk[te]] = a[tr].mean()
            continue
        m = logistic_ps(seed).fit(X[tr], a[tr])
        h[risk[te]] = m.predict_proba(X[te])[:, 1]
    return h


def ccw_early_vs_never(static: pd.DataFrame, long: pd.DataFrame, hazard: np.ndarray, y_col="y",
                       grace_blocks: int = 1, clip=(0.001, 0.999), w_trunc_q: float = 1.0) -> dict:
    """Clone-censor-weight emulation of: 'work up within the grace period' vs 'never work up'.

    Early arm: uncensored if first workup occurs in blocks [0, grace). Weight = 1 / P(workup
      within grace | history). With grace=1 this is exact; with grace>1 the probability of
      remaining uncensored uses hazards on observed rows up to the workup time, a standard
      approximation that should be named in the paper.
    Weight truncation is OFF by default: in the simulator, truncating at the 99th
    percentile moved the estimate roughly a third of the way to the null. Report it
    only as a pre-registered sensitivity analysis.
    Never arm: uncensored if never worked up during follow-up; weight = 1 / prod(1 - h_t)
      over at-risk rows. Patients who die before any workup are consistent with both arms
      in the grace period and are kept in both.
    """
    L = long.assign(h=np.clip(hazard, *clip))
    risk_rows = L[L["at_risk"] == 1]
    # never arm
    surv = (1 - risk_rows["h"]).groupby(risk_rows["stay_id"]).prod()
    st = static.set_index("stay_id")
    never_ok = st["ever_workup"] == 0
    w_never = (1.0 / surv.reindex(st.index)).where(never_ok, 0.0).fillna(0.0)
    # early arm
    grace = risk_rows[risk_rows["t"] < grace_blocks]
    p_untreated_grace = (1 - grace["h"]).groupby(grace["stay_id"]).prod()
    p_treat_grace = (1 - p_untreated_grace).reindex(st.index)
    early_ok = (st["first_workup_t"] >= 0) & (st["first_workup_t"] < grace_blocks)
    # died before workup inside grace: consistent with early arm, weight 1
    last_rows = L[L["last"] == 1].set_index("stay_id")
    died_in_grace = (last_rows["done"] == 1) & (last_rows["t"] < grace_blocks - 1)
    died_in_grace = died_in_grace.reindex(st.index).fillna(False) & (st["ever_workup"] == 0)
    w_early = (1.0 / p_treat_grace).where(early_ok, 0.0)
    w_early = w_early.where(~died_in_grace, 1.0).fillna(0.0)

    def trunc(w):
        pos = w[w > 0]
        if len(pos) == 0 or w_trunc_q >= 1.0:
            return w
        return w.clip(upper=np.quantile(pos, w_trunc_q))

    w_early, w_never = trunc(w_early), trunc(w_never)
    y = st[y_col]
    r_e = float((w_early * y).sum() / w_early.sum())
    r_n = float((w_never * y).sum() / w_never.sum())
    ess = lambda w: float(w.sum() ** 2 / (w ** 2).sum())
    return {"risk_early": r_e, "risk_never": r_n, "rd": r_e - r_n, "rr": r_e / r_n,
            "ess_early": ess(w_early), "ess_never": ess(w_never),
            "n_early_uncensored": int(early_ok.sum()), "n_never_uncensored": int(never_ok.sum()),
            "max_w_early": float(w_early.max()), "max_w_never": float(w_never.max())}
