"""Epistemic value of a workup under the belief model.

In active inference the expected free energy of an action splits into a pragmatic
term and an epistemic term; the epistemic term for a purely diagnostic action is the
expected information gain about the hidden state (Friston et al. 2017; Parr, Pezzulo &
Friston 2022). For a categorical belief b over etiologies and a test with emission
matrix B[e, r]:

    EIG(b) = H[b] - sum_r p(r | b) H[b(. | r)],   p(r | b) = sum_e b_e B[e, r]

which equals the mutual information I(E; R | history). This is the quantity the
project claims clinicians act on; testing whether it predicts real workup orders is
a falsifiable version of the active-inference parallel.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def entropy(p, axis=-1):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis)


def expected_info_gain(belief: np.ndarray, B: np.ndarray) -> np.ndarray:
    joint = belief[:, :, None] * B[None, :, :]  # (n, K, R)
    pr = joint.sum(1)  # (n, R)
    post = joint / np.clip(pr[:, None, :], 1e-12, None)
    return entropy(belief) - (pr * entropy(post, axis=1)).sum(1)


def eig_predicts_orders(long, belief: np.ndarray, B: np.ndarray) -> dict:
    """Does EIG discriminate blocks where clinicians ordered a workup? Report crude AUROC
    here; the adjusted analysis (conditional on severity) belongs in the behavior-policy
    model by adding EIG as a feature and testing its coefficient."""
    risk = long["at_risk"].to_numpy() == 1
    eig = expected_info_gain(belief[risk], B)
    a = long.loc[risk, "a"].to_numpy()
    return {"auroc_eig_vs_order": float(roc_auc_score(a, eig)) if 0 < a.mean() < 1 else float("nan"),
            "eig_mean_ordered": float(eig[a == 1].mean()), "eig_mean_not": float(eig[a == 0].mean())}


def elicited_result_matrix(K: int, sensitivity: float, confusion: list | None = None) -> np.ndarray:
    """Workup result model when results are not observed with timestamps (the MIMIC-IV case).
    Default: a result equals the true etiology with probability `sensitivity`, otherwise it is
    spread evenly over the other classes. A clinician-elicited K x K matrix in the config
    overrides this. Either way it is an assumption, pre-registered and varied in sensitivity
    analysis, not something estimated from the data."""
    if confusion is not None:
        B = np.asarray(confusion, float)
        return B / B.sum(1, keepdims=True)
    B = np.full((K, K), (1 - sensitivity) / (K - 1))
    np.fill_diagonal(B, sensitivity)
    return B
