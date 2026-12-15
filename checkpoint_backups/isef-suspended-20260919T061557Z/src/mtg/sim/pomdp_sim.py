"""Semi-synthetic POMDP for etiology-directed workup in ICU delirium.

Why this exists: on MIMIC-IV nobody observes the counterfactual, so when the three
paradigms disagree the real data cannot say which one is right. The simulator gives
ground truth, lets us randomize the workup (a true RCT arm), and lets us dial the
strength of unmeasured confounding (gamma) that flows through a bedside signal U
the clinician sees but the chart does not record.

Common random numbers: every stochastic event draws from a pre-generated array
indexed by (patient, block), so the same patient can be replayed under any policy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from mtg.utils import sigmoid

ETIOLOGIES = ("systemic_metabolic", "medication", "reversible_neuro", "structural")
OBS = ("sofa", "gcs_deficit", "sodium_dev", "ammonia", "sedative_load", "rass_fluct")
N_E = len(ETIOLOGIES)


@dataclass
class SimConfig:
    n: int = 1900
    horizon: int = 5  # decision blocks (24 h each in the primary real-data design)
    p_heme: float = 0.35
    prior_solid: tuple = (0.45, 0.30, 0.10, 0.15)
    prior_heme: tuple = (0.40, 0.25, 0.25, 0.10)
    u_noise: float = 0.7  # noise on the unrecorded bedside signal
    obs_noise: float = 0.6
    # emission loadings: rows = OBS, cols = (severity, E0, E1, E2, E3)
    loadings: tuple = (
        (1.0, 0.0, 0.0, 0.0, 0.0),  # sofa
        (0.6, 0.0, 0.0, 0.9, 0.7),  # gcs_deficit
        (0.2, 1.3, 0.0, 0.0, 0.0),  # sodium_dev
        (0.2, 1.1, 0.0, 0.0, 0.0),  # ammonia
        (0.0, 0.0, 1.4, 0.0, 0.0),  # sedative_load
        (0.3, 0.0, 0.0, 1.0, 0.0),  # rass_fluct
    )
    miss_base: tuple = (0.0, 0.0, 0.05, 0.60, 0.0, 0.20)
    workup_sens: float = 0.85
    routine_detect: float = 0.35  # per-block chance routine care finds systemic/medication causes
    routine_detect_neuro: float = 0.05  # reversible neuro causes are rarely found without workup
    untreated_drift: tuple = (0.10, 0.05, 0.45, 0.25)
    treated_drift: tuple = (-0.35, -0.40, -0.45, 0.25)
    sev_noise: float = 0.3
    hospice_on_reveal: float = 0.35  # structural cause revealed -> goals-of-care -> hospice
    death_int: float = -4.0
    death_sev: float = 0.9
    y_int: float = -1.2
    y_sev: float = 0.9
    y_struct: float = 1.0
    age_coef: float = 0.3
    # behavior (clinician) policy
    gamma: float = 1.0  # unmeasured confounding strength through U
    b_int: float = -2.2
    b_sofa: float = 0.5
    b_gcs: float = 0.6
    b_time: float = -0.3
    practice_drift: float = 0.25  # later year groups work up more often (temporal shift)
    n_year_groups: int = 5
    randomized: bool = False
    rand_p: float = 0.3

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Policies. prob() returns P(workup | block context) for every patient; callers
# zero it out for patients not at risk.
# ---------------------------------------------------------------------------
class Policy:
    needs_belief = False

    def prob(self, t, x, U, year_group, belief=None):  # pragma: no cover - interface; audit: unused-ok
        raise NotImplementedError


class TrueBehavior(Policy):
    """Clinician policy. Uses recorded severity/GCS AND the unrecorded bedside signal U."""

    def __init__(self, cfg: SimConfig):
        self.c = cfg

    def prob(self, t, x, U, year_group, belief=None):  # audit: unused-ok -- the Policy signature is shared by every policy
        c = self.c
        if c.randomized:
            return np.full(len(U), c.rand_p)
        z = (c.b_int + c.b_sofa * x[:, 0] + c.b_gcs * x[:, 1] + c.gamma * U
             + c.b_time * t + c.practice_drift * year_group)
        return sigmoid(z)


class Early(Policy):
    """Work up in block 0; afterwards do nothing (soft version keeps eps mass)."""

    def __init__(self, eps=0.0):
        self.eps = eps

    def prob(self, t, x, U, year_group, belief=None):  # audit: unused-ok -- the Policy signature is shared by every policy
        return np.full(len(U), 1 - self.eps if t == 0 else self.eps)


class Never(Policy):
    def __init__(self, eps=0.0):
        self.eps = eps

    def prob(self, t, x, U, year_group, belief=None):  # audit: unused-ok -- the Policy signature is shared by every policy
        return np.full(len(U), self.eps)


class DelayThenUsual(Policy):
    """No workup in block 0, then usual care (the clinician policy). Estimand E1 comparator."""

    def __init__(self, cfg: SimConfig, eps=0.0):
        self.beh = TrueBehavior(cfg)
        self.eps = eps

    def prob(self, t, x, U, year_group, belief=None):  # audit: unused-ok -- the Policy signature is shared by every policy
        if t == 0:
            return np.full(len(U), self.eps)
        return self.beh.prob(t, x, U, year_group)


class EFEThreshold(Policy):
    """Active-inference-style policy: work up when expected information gain about
    the etiology exceeds a threshold. Requires a fitted belief model."""

    needs_belief = True

    def __init__(self, belief_model, threshold: float, eps: float = 0.0):
        self.bm = belief_model
        self.thr = threshold
        self.eps = eps

    def prob(self, t, x, U, year_group, belief=None):  # audit: unused-ok -- the Policy signature is shared by every policy
        from mtg.partC.epistemic import expected_info_gain

        eig = expected_info_gain(belief, self.bm.B)
        return np.where(eig > self.thr, 1 - self.eps, self.eps)


# ---------------------------------------------------------------------------
def _draw(cfg: SimConfig, seed: int):
    rng = np.random.default_rng(seed)
    n, H, J = cfg.n, cfg.horizon, len(OBS)
    d = {}
    d["heme"] = rng.random(n) < cfg.p_heme
    d["age"] = rng.normal(0, 1, n)
    prior = np.where(d["heme"][:, None], np.array(cfg.prior_heme), np.array(cfg.prior_solid))
    cdf = np.cumsum(prior, axis=1)
    d["E"] = (rng.random(n)[:, None] > cdf[:, :-1]).sum(1)
    d["sev0"] = rng.normal(0, 1, n) + 0.3 * d["heme"] + 0.2 * d["age"]
    d["U"] = (d["E"] >= 2) * 1.0 + rng.normal(0, cfg.u_noise, n)
    d["year_group"] = rng.integers(0, cfg.n_year_groups, n)
    d["eps_sev"] = rng.normal(0, cfg.sev_noise, (n, H))
    d["eps_obs"] = rng.normal(0, cfg.obs_noise, (n, H, J))
    d["u_miss"] = rng.random((n, H, J))
    d["u_act"] = rng.random((n, H))
    d["u_wres"] = rng.random((n, H))
    d["u_routine"] = rng.random((n, H))
    d["u_death"] = rng.random((n, H))
    d["u_hosp"] = rng.random((n, H))
    d["u_final"] = rng.random(n)
    return d


def _emit(cfg, sev, E, eps):
    L = np.array(cfg.loadings)  # (J, 5)
    onehot = np.eye(N_E)[E]  # (n, 4)
    design = np.column_stack([sev, onehot])  # (n, 5)
    return design @ L.T + eps


def simulate(cfg: SimConfig, policy: Policy, seed: int, belief_model=None, record: bool = True):
    """Roll out every patient under `policy`. Returns (static_df, long_df) or, with
    record=False, just the outcome vector y (faster for ground truth)."""
    d = _draw(cfg, seed)
    n, H, J = cfg.n, cfg.horizon, len(OBS)
    E, U, age = d["E"], d["U"], d["age"]
    miss_base = np.array(cfg.miss_base)
    un_drift = np.array(cfg.untreated_drift)
    tx_drift = np.array(cfg.treated_drift)

    alive = np.ones(n, bool)  # in cohort (not dead, not hospice)
    worked = np.zeros(n, bool)
    treated = np.zeros(n, bool)
    y = np.zeros(n, bool)
    sev = d["sev0"].copy()
    first_t = np.full(n, -1)
    rows = []
    tracker = belief_model.tracker(n) if (policy.needs_belief and belief_model is not None) else None

    for t in range(H):
        x_true = _emit(cfg, sev, E, d["eps_obs"][:, t])
        # informative missingness: sicker patients get more labs drawn
        p_miss = np.clip(miss_base[None, :] * (1.0 - 0.25 * np.tanh(sev))[:, None], 0, 1)
        measured = d["u_miss"][:, t] >= p_miss
        x_rec = np.where(measured, x_true, np.nan)

        belief = None
        if tracker is not None:
            tracker.update_obs(x_rec)
            belief = tracker.belief()
        at_risk = alive & ~worked
        p = policy.prob(t, x_rec, U, d["year_group"], belief=belief)
        a = at_risk & (d["u_act"][:, t] < p)

        u = d["u_wres"][:, t]
        correct = u < cfg.workup_sens
        offset = 1 + np.minimum(((u - cfg.workup_sens) / (1 - cfg.workup_sens) * (N_E - 1)).astype(int), N_E - 2)
        wres = np.where(a, np.where(correct, E, (E + offset) % N_E), -1)
        if tracker is not None:
            tracker.update_wres(wres)

        first_t = np.where(a & (first_t < 0), t, first_t)
        worked_before = worked.copy()
        worked |= a
        routine_p = np.where(E <= 1, cfg.routine_detect, np.where(E == 2, cfg.routine_detect_neuro, 0.0))
        treated |= alive & ((a & (wres == E) & (E == 2)) | (d["u_routine"][:, t] < routine_p))
        hospice = alive & a & (wres == 3) & (E == 3) & (d["u_hosp"][:, t] < cfg.hospice_on_reveal)

        drift = np.where(treated, tx_drift[E], un_drift[E])
        sev_next = sev + drift + d["eps_sev"][:, t]
        p_death = sigmoid(cfg.death_int + cfg.death_sev * sev_next + cfg.age_coef * age)
        died = alive & (d["u_death"][:, t] < p_death)
        done = died | hospice
        last = alive & (done | (t == H - 1))

        if record:
            idx = np.where(alive)[0]
            blk = {"stay_id": idx, "t": t}
            for j, name in enumerate(OBS):
                blk[name] = x_rec[idx, j]
                blk["m_" + name] = measured[idx, j].astype(int)
            blk.update(
                at_risk=at_risk[idx].astype(int), a=a[idx].astype(int), wres=wres[idx],
                worked=worked_before[idx].astype(int), done=done[idx].astype(int), last=last[idx].astype(int),
                E=E[idx],
            )
            rows.append(pd.DataFrame(blk))

        y |= done
        alive = alive & ~done
        sev = np.where(alive, sev_next, sev)

    p_bad = sigmoid(cfg.y_int + cfg.y_sev * sev + cfg.y_struct * (E == 3) + cfg.age_coef * age)
    y |= alive & (d["u_final"] < p_bad)

    if not record:
        return y.astype(int)

    long = pd.concat(rows, ignore_index=True).sort_values(["stay_id", "t"]).reset_index(drop=True)
    first = long[long["t"] == 0].set_index("stay_id")
    static = pd.DataFrame({
        "stay_id": np.arange(n), "year_group": d["year_group"], "age": age, "heme": d["heme"].astype(int),
        "a0": first["a"].reindex(np.arange(n)).values, "ever_workup": (first_t >= 0).astype(int),
        "first_workup_t": first_t, "y": y.astype(int), "E": E,
    })
    for name in OBS:
        static["x0_" + name] = first[name].reindex(np.arange(n)).values
    return static, long


def policy_risk(cfg: SimConfig, policy: Policy, seed: int, n_truth: int = 200_000, belief_model=None) -> float:
    big = SimConfig(**{**cfg.to_dict(), "n": n_truth})
    return float(simulate(big, policy, seed, belief_model=belief_model, record=False).mean())


def ground_truth(cfg: SimConfig, seed: int = 999_001, n_truth: int = 200_000, eps: float = 0.0) -> dict:
    """Population-level truth for both estimands, deterministic (eps=0) and softened."""
    out = {}
    for tag, e in (("det", 0.0), ("soft", eps)):
        r_early = policy_risk(cfg, Early(e), seed, n_truth)
        r_never = policy_risk(cfg, Never(e), seed, n_truth)
        r_delay = policy_risk(cfg, DelayThenUsual(cfg, e), seed, n_truth)
        out[tag] = {
            "risk_early": r_early, "risk_never": r_never, "risk_delay_usual": r_delay,
            "E1_RD_early_vs_usual": r_early - r_delay, "E2_RD_early_vs_never": r_early - r_never,
        }
    out["risk_behavior"] = policy_risk(cfg, TrueBehavior(cfg), seed, n_truth)
    return out
