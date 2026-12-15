"""Stage metrics: difference, significance, variance and period drift.

Every stage of this project compares things -- estimators against truth, a design bet
against its baseline, one paradigm against another, one year group against the next. This
module gives all of them one vocabulary, so a number means the same thing wherever it
appears and a reader never has to ask whether "difference" was paired.

Four families:

* **Difference** -- always paired where a pairing exists. Two estimators on the same
  patient draw share every source of variation except themselves, so the paired contrast
  is the one with power; the unpaired contrast is dominated by between-cohort noise.
* **Significance** -- an exact paired permutation test, because at 5 or 20 seeds the
  normal approximation is doing real work and does not have to. Plus TOST, because "the
  paradigms agree" is an equivalence claim and cannot be supported by failing to reject.
* **Variance** -- between-seed spread split into the patient draw and model fitting. A
  method whose answer moves with initialisation is not a method.
* **Periods** -- the same estimate computed within year groups, with a trend test, so
  practice drift shows up as drift rather than as unexplained heterogeneity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

MAX_EXACT_PERMUTATIONS = 2**20


@dataclass
class DifferenceResult:
    """A paired difference with everything needed to read it."""

    n_pairs: int
    mean_a: float
    mean_b: float
    delta: float
    mcse: float
    ci_lo: float
    ci_hi: float
    p_value: float
    exact: bool
    per_pair: list[float] = field(default_factory=list)

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "per_pair"}
        d["significant"] = self.significant
        return d


def paired_difference(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series,
                      n_boot: int = 10_000, seed: int = 0) -> DifferenceResult:
    """Paired difference `a - b` with an exact permutation p-value where feasible.

    Args:
        a, b: matched arrays -- element i of each must come from the same patient draw.
        n_boot: resamples for the interval, and permutations when an exact test is
            infeasible.
        seed: drives the resampling; the function touches no global RNG state.

    Returns:
        A `DifferenceResult`. `exact` is True when all 2**n sign flips were enumerated,
        which is the case at the seed counts this project uses.

    The test is the paired sign-flip permutation test: under the null that the two methods
    are exchangeable within a pair, the sign of each pairwise difference is equally likely
    to be positive or negative. It assumes nothing about the shape of the distribution,
    which matters at n = 5.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must match in shape, got {a.shape} and {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n == 0:
        nan = float("nan")
        return DifferenceResult(0, nan, nan, nan, nan, nan, nan, nan, False, [])

    d = a - b
    delta = float(d.mean())
    mcse = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")

    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d, n, replace=True).mean() for _ in range(n_boot)])
    ci_lo, ci_hi = (float(x) for x in np.quantile(boot, [0.025, 0.975]))

    observed = abs(delta)
    if 2**n <= MAX_EXACT_PERMUTATIONS:
        signs = np.array(list(product([1, -1], repeat=n)), dtype=float)
        means = np.abs(signs @ d / n)
        p = float((means >= observed - 1e-15).mean())
        exact = True
    else:
        flips = rng.choice([1.0, -1.0], size=(n_boot, n))
        means = np.abs(flips @ d / n)
        p = float((means >= observed - 1e-15).mean())
        exact = False

    return DifferenceResult(n, float(a.mean()), float(b.mean()), delta, mcse,
                            ci_lo, ci_hi, p, exact, [float(x) for x in d])


def tost_equivalence(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series, margin: float,
                     alpha: float = 0.05, n_boot: int = 10_000,
                     seed: int = 0) -> dict[str, Any]:
    """Two one-sided tests for equivalence of two paired estimators.

    "The paradigms do not meaningfully disagree" is an equivalence claim. Failing to reject
    a difference is not evidence for it, so it needs its own test.

    Returns:
        A verdict in {equivalent, equivalent_but_nonzero, disagree, inconclusive}, with the
        interval it was based on. `equivalent_but_nonzero` means a real but clinically
        negligible gap, which is a different finding from either of the other two.
    """
    if margin <= 0:
        raise ValueError(f"equivalence margin must be positive, got {margin}")
    res = paired_difference(a, b, n_boot=n_boot, seed=seed)
    if res.n_pairs == 0:
        return {"verdict": "inconclusive", "reason": "no matched pairs"}
    d = np.asarray(res.per_pair)
    rng = np.random.default_rng(seed + 1)
    boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n_boot)])
    lo90, hi90 = np.quantile(boot, [alpha, 1 - alpha])
    equivalent = bool(lo90 > -margin and hi90 < margin)
    differs = bool(res.ci_lo > 0 or res.ci_hi < 0)
    verdict = ("equivalent_but_nonzero" if equivalent and differs
               else "equivalent" if equivalent
               else "disagree" if differs else "inconclusive")
    return {
        "verdict": verdict, "delta": res.delta, "margin": margin,
        "ci90_lo": float(lo90), "ci90_hi": float(hi90),
        "ci95_lo": res.ci_lo, "ci95_hi": res.ci_hi,
        "n_pairs": res.n_pairs, "p_value": res.p_value,
    }


def variance_components(df: pd.DataFrame, value: str, data_col: str = "data_seed",
                        model_col: str = "model_seed") -> dict[str, float]:
    """Split between-run variance into patient-draw and model-fitting components.

    Expects a factorial design in which both seed streams were varied independently. The
    ratio `frac_model` is the decision-relevant number: a method whose answer moves with
    initialisation rather than with the patients is not measuring the patients.

    Returns:
        Variance components, their fractions, and the intraclass correlation for the data
        factor -- the share of variance attributable to which patients were drawn.
    """
    for col in (value, data_col, model_col):
        if col not in df.columns:
            raise KeyError(f"variance_components needs column {col!r}")
    table = df.pivot_table(index=data_col, columns=model_col, values=value, aggfunc="mean")
    a, b = table.shape
    if a < 2 or b < 2:
        return {"var_data": float("nan"), "var_model": float("nan"),
                "var_residual": float("nan"), "frac_model": float("nan"),
                "icc_data": float("nan"), "n_data": a, "n_model": b}
    v = table.to_numpy(dtype=float)
    grand = float(np.nanmean(v))
    ss_data = b * float(np.nansum((np.nanmean(v, axis=1) - grand) ** 2))
    ss_model = a * float(np.nansum((np.nanmean(v, axis=0) - grand) ** 2))
    ss_resid = max(float(np.nansum((v - grand) ** 2)) - ss_data - ss_model, 0.0)
    ms_resid = ss_resid / max((a - 1) * (b - 1), 1)
    var_data = max((ss_data / (a - 1) - ms_resid) / b, 0.0)
    var_model = max((ss_model / (b - 1) - ms_resid) / a, 0.0)
    total = var_data + var_model + ms_resid
    return {
        "var_data": var_data, "var_model": var_model, "var_residual": ms_resid,
        "var_total": total,
        "frac_data": var_data / total if total > 0 else float("nan"),
        "frac_model": var_model / total if total > 0 else float("nan"),
        "icc_data": var_data / total if total > 0 else float("nan"),
        "n_data": a, "n_model": b,
    }


def period_metrics(df: pd.DataFrame, value: str, period: str = "year_group",
                   weight: str | None = None) -> pd.DataFrame:
    """The same quantity computed within each period, with its own uncertainty.

    Practice changes over time. Reporting one pooled number hides that; reporting it by
    period turns drift into a measurement instead of unexplained heterogeneity. On real
    data `period` is `anchor_year_group`, because MIMIC-IV shifts dates per patient and a
    calendar split is therefore meaningless.
    """
    if period not in df.columns:
        raise KeyError(f"period column {period!r} not present")
    rows = []
    for name, grp in df.groupby(period, dropna=False):
        x = grp[value].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        n = len(x)
        rows.append({
            period: name, "n": n,
            "mean": float(x.mean()) if n else float("nan"),
            "sd": float(x.std(ddof=1)) if n > 1 else float("nan"),
            "mcse": float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
            "weight": float(grp[weight].sum()) if weight else float(n),
        })
    return pd.DataFrame(rows).sort_values(period).reset_index(drop=True)


def period_trend(periods: pd.DataFrame, value: str = "mean",
                 period: str = "year_group") -> dict[str, Any]:
    """Monotone trend across ordered periods, by Spearman correlation.

    Rank-based rather than a fitted slope: with four or five year groups a linear slope is
    an overcommitment, and the question asked is whether the estimate moves consistently in
    one direction, not how fast.

    The frame is sorted by `period` here rather than assumed to arrive sorted. The
    correlation is taken against position, so on an unsorted frame the "trend" would have
    been a correlation with row order -- which is not a trend in anything.
    """
    from scipy.stats import spearmanr

    sub = periods.dropna(subset=[value])
    if period in sub.columns:
        sub = sub.sort_values(period)
    if len(sub) < 3:
        return {"rho": float("nan"), "p_value": float("nan"), "n_periods": len(sub),
                "verdict": "too few periods to assess drift"}
    rho, p = spearmanr(np.arange(len(sub)), sub[value].to_numpy())
    return {
        "rho": float(rho), "p_value": float(p), "n_periods": len(sub),
        "verdict": ("drift" if p < 0.05 else "no detectable drift"),
        "first": float(sub[value].iloc[0]), "last": float(sub[value].iloc[-1]),
        "change": float(sub[value].iloc[-1] - sub[value].iloc[0]),
    }


def stage_report(df: pd.DataFrame, value: str, group: str, baseline: str,
                 pair_on: str = "data_seed", margin: float | None = None,
                 seed: int = 0) -> pd.DataFrame:
    """One row per non-baseline group: difference, significance, and equivalence.

    This is the table every stage emits, so "did it help" is answered the same way whether
    the stage is comparing estimators, world-model variants, or paradigms.
    """
    out = []
    groups = [g for g in df[group].unique() if g != baseline]
    base = df[df[group] == baseline].groupby(pair_on)[value].mean()
    for g in groups:
        arm = df[df[group] == g].groupby(pair_on)[value].mean()
        common = arm.index.intersection(base.index)
        res = paired_difference(arm.loc[common], base.loc[common], seed=seed)
        row = {group: g, "baseline": baseline, **res.to_dict()}
        if margin is not None and res.n_pairs:
            row["equivalence"] = tost_equivalence(
                arm.loc[common], base.loc[common], margin, seed=seed)["verdict"]
        out.append(row)
    return pd.DataFrame(out)
