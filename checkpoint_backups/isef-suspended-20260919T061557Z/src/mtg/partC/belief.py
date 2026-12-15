"""Part C1: discrete hidden-etiology belief model.

A static latent-class POMDP observation model: etiology e in {0..K-1} is fixed during
the stay; per-block observations are conditionally independent Gaussians given e
(missing values are skipped, not imputed); a workup returns a categorical result with
emission matrix B[e, result]. Fitted by EM with restarts. Filtering is exact:
    b_t(e) ∝ pi(e) * prod_{s<=t} N(x_s | e) * prod_{s<t} B[e, r_s]
The decision at block t sees x_t but not the result of the workup ordered at t.

This is the interpretable POMDP baseline. The neural RSSM in rssm.py is the
medDreamer-style variant; the ablation compares both against a no-latent MDP.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp, softmax
from sklearn.metrics import normalized_mutual_info_score


class LatentClassBelief:
    def __init__(self, obs_cols: list[str], K: int = 4, n_results: int | None = None,
                 n_restarts: int = 10, max_iter: int = 300, tol: float = 1e-6,
                 var_floor: float = 1e-2, dirichlet: float = 1.0, seed: int = 0):
        self.obs_cols = list(obs_cols)
        self.K = K
        self.R = n_results or K
        self.n_restarts, self.max_iter, self.tol = n_restarts, max_iter, tol
        self.var_floor, self.alpha, self.seed = var_floor, dirichlet, seed

    # -- sufficient statistics per stay -------------------------------------
    def _stats(self, long: pd.DataFrame):
        X = long[self.obs_cols].to_numpy(float)
        M = ~np.isnan(X)
        X0 = np.where(M, X, 0.0)
        g = long["stay_id"].to_numpy()
        stays, inv = np.unique(g, return_inverse=True)
        S = len(stays)
        cnt = np.zeros((S, X.shape[1])); s1 = np.zeros_like(cnt); s2 = np.zeros_like(cnt)
        np.add.at(cnt, inv, M); np.add.at(s1, inv, X0); np.add.at(s2, inv, X0 ** 2)
        C = np.zeros((S, self.R))
        wr = long["wres"].to_numpy()
        ok = wr >= 0
        np.add.at(C, (inv[ok], wr[ok].astype(int)), 1)
        return stays, cnt, s1, s2, C

    def _loglik(self, cnt, s1, s2, C, mu, var, logB):
        # (S, K)
        ll = -0.5 * (cnt[:, None, :] * np.log(2 * np.pi * var[None])
                     + (s2[:, None, :] - 2 * mu[None] * s1[:, None, :] + cnt[:, None, :] * mu[None] ** 2) / var[None]).sum(-1)
        return ll + C @ logB.T

    def fit(self, long: pd.DataFrame):
        stays, cnt, s1, s2, C = self._stats(long)
        S, J = cnt.shape
        rng = np.random.default_rng(self.seed)
        best = (-np.inf, None)
        gmean = s1.sum(0) / np.maximum(cnt.sum(0), 1)
        gvar = np.maximum(s2.sum(0) / np.maximum(cnt.sum(0), 1) - gmean ** 2, self.var_floor)
        for _ in range(self.n_restarts):
            resp = rng.dirichlet(np.ones(self.K), S)
            prev = -np.inf
            for _it in range(self.max_iter):
                # M step
                Nk = resp.sum(0) + 1e-9
                w_cnt = resp.T @ cnt  # (K, J)
                mu = (resp.T @ s1) / np.maximum(w_cnt, 1e-9)
                mu = np.where(w_cnt > 1e-6, mu, gmean)
                var = (resp.T @ s2) / np.maximum(w_cnt, 1e-9) - mu ** 2
                var = np.where(w_cnt > 1e-6, np.maximum(var, self.var_floor), gvar)
                Bc = resp.T @ C + self.alpha
                logB = np.log(Bc / Bc.sum(1, keepdims=True))
                logpi = np.log(Nk / Nk.sum())
                # E step
                lj = logpi[None] + self._loglik(cnt, s1, s2, C, mu, var, logB)
                tot = logsumexp(lj, axis=1)
                resp = np.exp(lj - tot[:, None])
                L = tot.sum()
                if L - prev < self.tol * abs(L):
                    break
                prev = L
            if best[0] < L:
                best = (L, (mu, var, logB, logpi))
        self.loglik_ = best[0]
        self.mu_, self.var_, self.logB_, self.logpi_ = best[1]
        self.B = np.exp(self.logB_)
        n_params = self.K * 2 * J + self.K * (self.R - 1) + (self.K - 1)
        self.bic_ = -2 * self.loglik_ + n_params * np.log(S)
        return self

    # -- filtering on a logged dataset ---------------------------------------
    def filter(self, long: pd.DataFrame) -> np.ndarray:
        """Belief at each row, using x_{<=t} and workup results from blocks < t."""
        L = long.sort_values(["stay_id", "t"])
        if not L.index.equals(long.index):
            raise ValueError("long must be sorted by (stay_id, t) with a matching index")
        X = L[self.obs_cols].to_numpy(float)
        M = ~np.isnan(X)
        X0 = np.where(M, X, 0.0)
        g = L["stay_id"]
        cnt = pd.DataFrame(M.astype(float)).groupby(g.values).cumsum().to_numpy()
        s1 = pd.DataFrame(X0).groupby(g.values).cumsum().to_numpy()
        s2 = pd.DataFrame(X0 ** 2).groupby(g.values).cumsum().to_numpy()
        wr = L["wres"].to_numpy()
        onehot = np.zeros((len(L), self.R))
        ok = wr >= 0
        onehot[np.where(ok)[0], wr[ok].astype(int)] = 1
        C_incl = pd.DataFrame(onehot).groupby(g.values).cumsum().to_numpy()
        C_prev = C_incl - onehot  # exclude the current block's result
        lj = self.logpi_[None] + self._loglik(cnt, s1, s2, C_prev, self.mu_, self.var_, self.logB_)
        return softmax(lj, axis=1)

    def tracker(self, n: int):
        return _OnlineTracker(self, n)

    # -- validation against labels (simulator truth or note-derived labels) --
    def alignment(self, beliefs_final: np.ndarray, labels: np.ndarray) -> dict:
        """Hungarian-matched accuracy and NMI between MAP latent class and labels.
        On MIMIC the labels are weak (ICD/note-derived) and only a subset is labelled."""
        ok = labels >= 0
        pred = beliefs_final[ok].argmax(1)
        lab = labels[ok]
        conf = np.zeros((self.K, int(lab.max()) + 1))
        np.add.at(conf, (pred, lab), 1)
        r, c = linear_sum_assignment(-conf)
        return {"matched_acc": float(conf[r, c].sum() / ok.sum()),
                "nmi": float(normalized_mutual_info_score(lab, pred)),
                "mapping": dict(zip(r.tolist(), c.tolist())), "n_labelled": int(ok.sum())}


class _OnlineTracker:
    """Vectorised filter used inside the simulator for belief-dependent policies."""

    def __init__(self, model: LatentClassBelief, n: int):
        self.m = model
        J = len(model.obs_cols)
        self.cnt = np.zeros((n, J)); self.s1 = np.zeros((n, J)); self.s2 = np.zeros((n, J))
        self.C = np.zeros((n, model.R))

    def update_obs(self, x):
        M = ~np.isnan(x)
        x0 = np.where(M, x, 0.0)
        self.cnt += M; self.s1 += x0; self.s2 += x0 ** 2

    def update_wres(self, wres):
        ok = wres >= 0
        self.C[np.where(ok)[0], wres[ok].astype(int)] += 1

    def belief(self):
        m = self.m
        lj = m.logpi_[None] + m._loglik(self.cnt, self.s1, self.s2, self.C, m.mu_, m.var_, m.logB_)
        return softmax(lj, axis=1)
