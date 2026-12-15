"""Part A: predictive paradigm.

Two uses:
  1. Replication of the He et al. (2025) CatBoost-style mortality model, both as
     published ("faithful": random 70/30 split, SMOTE) and corrected (temporal split,
     no resampling, calibration reported). The contrast is itself a result.
  2. The answer the predictive paradigm gives to the causal question, via
     g-computation on the fitted model (S-learner). Two variants:
       A_naive   : treatment = ever_workup over the stay (what a feature-importance
                   reading of a published model implicitly does; immortal-time biased)
       A_aligned : treatment = a0 (workup in block 0), baseline covariates only;
                   targets estimand E1 (early vs usual care)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def make_gbm(kind: str = "xgboost", seed: int = 0, **kw):
    if kind == "xgboost":
        from xgboost import XGBClassifier

        params = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                      eval_metric="logloss", random_state=seed, n_jobs=1)
        params.update(kw)
        return XGBClassifier(**params)
    if kind == "catboost":  # optional dependency, used for the faithful replication
        from catboost import CatBoostClassifier

        params = dict(iterations=500, depth=4, learning_rate=0.05, random_seed=seed, verbose=False)
        params.update(kw)
        return CatBoostClassifier(**params)
    from sklearn.ensemble import HistGradientBoostingClassifier

    params = dict(max_iter=200, max_depth=3, learning_rate=0.05, random_state=seed)
    params.update(kw)
    return HistGradientBoostingClassifier(**params)


def calibration_stats(y, p, n_bins: int = 10) -> dict:
    """Calibration-in-the-large (intercept with logit offset), calibration slope, ECE."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = logit(p)

    def nll_int(b):
        q = expit(b[0] + lp)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    def nll_slope(b):
        q = np.clip(expit(b[0] + b[1] * lp), 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    cal_int = minimize(nll_int, [0.0], method="BFGS").x[0]
    cal_slope = minimize(nll_slope, [0.0, 1.0], method="BFGS").x[1]
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean()
              for b in range(n_bins) if (bins == b).any())
    return {"cal_intercept": float(cal_int), "cal_slope": float(cal_slope), "ece": float(ece)}


def evaluate_predictions(y, p) -> dict:
    y = np.asarray(y).astype(int)
    out = {"n": len(y), "prevalence": float(y.mean()), "auroc": float(roc_auc_score(y, p)),
           "auprc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p))}
    out.update(calibration_stats(y, np.asarray(p)))
    return out


def smote_like_oversample(X: pd.DataFrame, y: np.ndarray, rng: np.random.Generator):
    """Minimal SMOTE for the faithful replication only. Imputes NaN by median first,
    as SMOTE cannot interpolate missing values. Never use this in the corrected arm:
    resampling shifts predicted risks and breaks calibration (van den Goorbergh 2022)."""
    Xf = X.fillna(X.median(numeric_only=True)).to_numpy(float)
    minority = int(np.argmin(np.bincount(y)))
    Xm = Xf[y == minority]
    need = int((y != minority).sum() - (y == minority).sum())
    if need <= 0 or len(Xm) < 2:
        return X, y
    i = rng.integers(0, len(Xm), need)
    d = ((Xm[i, None, :] - Xm[None, :, :]) ** 2).sum(-1)
    d[np.arange(need), i] = np.inf
    nn = np.argsort(d, axis=1)[:, :5]
    j = nn[np.arange(need), rng.integers(0, nn.shape[1], need)]
    synth = Xm[i] + rng.random((need, 1)) * (Xm[j] - Xm[i])
    X_new = pd.concat([pd.DataFrame(Xf, columns=X.columns), pd.DataFrame(synth, columns=X.columns)], ignore_index=True)
    return X_new, np.concatenate([y, np.full(need, minority)])


def fit_and_evaluate(static: pd.DataFrame, feats: list[str], y_col: str, train_mask, test_mask,
                     kind="xgboost", seed=0, smote=False) -> tuple[object, dict]:
    Xtr, ytr = static.loc[train_mask, feats], static.loc[train_mask, y_col].to_numpy()
    Xte, yte = static.loc[test_mask, feats], static.loc[test_mask, y_col].to_numpy()
    if smote:
        Xtr, ytr = smote_like_oversample(Xtr, ytr, np.random.default_rng(seed))
    m = make_gbm(kind, seed).fit(Xtr, ytr)
    res = {"train": evaluate_predictions(ytr, m.predict_proba(Xtr)[:, 1]),
           "test": evaluate_predictions(yte, m.predict_proba(Xte)[:, 1])}
    res["overfit_gap_auroc"] = res["train"]["auroc"] - res["test"]["auroc"]
    return m, res


def slearner_rd(static: pd.DataFrame, covars: list[str], treat: str, y_col: str,
                n_folds: int = 5, kind="xgboost", seed=0) -> dict:
    """Cross-fitted S-learner g-computation: RD = E[m(X,1)] - E[m(X,0)]."""
    X = static[covars].copy()
    X["_A"] = static[treat].to_numpy()
    y = static[y_col].to_numpy()
    mu1, mu0 = np.zeros(len(X)), np.zeros(len(X))
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    strata = 2 * y + X["_A"].to_numpy()
    for tr, te in skf.split(X, strata):
        m = make_gbm(kind, seed).fit(X.iloc[tr], y[tr])
        X1, X0 = X.iloc[te].copy(), X.iloc[te].copy()
        X1["_A"], X0["_A"] = 1, 0
        mu1[te], mu0[te] = m.predict_proba(X1)[:, 1], m.predict_proba(X0)[:, 1]
    return {"risk1": float(mu1.mean()), "risk0": float(mu0.mean()), "rd": float(mu1.mean() - mu0.mean())}
