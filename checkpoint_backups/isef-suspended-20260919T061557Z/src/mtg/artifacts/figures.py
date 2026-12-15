"""Figure builders.

One idea per figure, axis units stated, colour-blind-safe palette, and a caption that
names the seed count and the source file. Figures read only
`results/aggregate/SUMMARY.csv`; none of them touches a run directory.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# Okabe-Ito: colour-blind safe, distinguishable in greyscale.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


def _axes(ax: Any, xlabel: str, ylabel: str) -> None:
    """Shared axis styling: units on both axes, no chart junk."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)


def bias_vs_gamma(summary: pd.DataFrame, estimand: str, n: int, out: Path) -> Path | None:
    """Bias in percentage points against the confounding coefficient.

    Note for the caption: for E1 the truth itself moves with gamma, because the E1
    comparator embeds usual care and usual care is the behavior policy. An E1 panel
    therefore shows estimator degradation against a moving target, and must say so.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = summary[(summary["estimand"] == estimand) & (summary["n"] == n)].copy()
    sub = sub[sub["setting"].str.startswith("gamma=")]
    if sub.empty:
        return None
    sub["gamma"] = sub["setting"].str.removeprefix("gamma=").astype(float)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for i, (est, grp) in enumerate(sub.groupby("estimator")):
        grp = grp.sort_values("gamma")
        ax.errorbar(grp["gamma"], grp["bias"] * 100, yerr=grp["mcse"] * 100,
                    marker="o", markersize=4, capsize=2, linewidth=1.4,
                    color=PALETTE[i % len(PALETTE)], label=est)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    _axes(ax, "confounding coefficient gamma", "bias (percentage points)")
    ax.set_title(f"{estimand} bias vs gamma, n = {n}", fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def sign_error_vs_gamma(summary: pd.DataFrame, estimand: str, n: int, out: Path) -> Path | None:
    """Sign-error rate against gamma: how often an estimator points the wrong way."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = summary[(summary["estimand"] == estimand) & (summary["n"] == n)].copy()
    sub = sub[sub["setting"].str.startswith("gamma=")]
    if sub.empty:
        return None
    sub["gamma"] = sub["setting"].str.removeprefix("gamma=").astype(float)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for i, (est, grp) in enumerate(sub.groupby("estimator")):
        grp = grp.sort_values("gamma")
        ax.plot(grp["gamma"], grp["sign_error_rate"], marker="s", markersize=4,
                linewidth=1.4, color=PALETTE[i % len(PALETTE)], label=est)
    ax.axhline(0.5, color="black", linewidth=0.8, linestyle=":")
    ax.set_ylim(-0.03, 1.03)
    _axes(ax, "confounding coefficient gamma", "sign-error rate")
    ax.set_title(f"{estimand} sign-error rate vs gamma, n = {n}", fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def rmse_vs_n(summary: pd.DataFrame, estimand: str, setting: str, out: Path) -> Path | None:
    """Root mean squared error against sample size, with Monte Carlo error bars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = summary[(summary["estimand"] == estimand) & (summary["setting"] == setting)]
    if sub.empty or sub["n"].nunique() < 2:
        return None

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for i, (est, grp) in enumerate(sub.groupby("estimator")):
        grp = grp.sort_values("n")
        ax.errorbar(grp["n"], grp["rmse"] * 100, yerr=grp["mcse"] * 100, marker="o",
                    markersize=4, capsize=2, linewidth=1.4,
                    color=PALETTE[i % len(PALETTE)], label=est)
    ax.set_xscale("log")
    _axes(ax, "stays (log scale)", "RMSE (percentage points)")
    ax.set_title(f"{estimand} RMSE vs n, {setting}", fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def ablation_ladder(summary: pd.DataFrame, estimand: str, out: Path) -> Path | None:
    """Absolute bias by world-model variant: B2 -> B3 -> each bet.

    Ordered by bias so the ladder reads top to bottom, with Monte Carlo error bars. The
    point of the figure is whether a bet's improvement clears its own noise, so the bars
    are not optional decoration.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = summary[(summary["estimand"] == estimand)
                  & (summary["estimator"].astype(str).str.startswith("WM_"))].copy()
    if sub.empty:
        return None
    sub["variant"] = sub["estimator"].str.replace(f"^WM_|_{estimand}$", "", regex=True)
    sub = sub.groupby("variant", as_index=False).agg(
        bias=("bias", "mean"), mcse=("mcse", "mean"), n_seeds=("n_seeds", "sum"))
    sub = sub.sort_values("bias", key=lambda s: s.abs())

    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(sub) + 1.6))
    ax.barh(sub["variant"], sub["bias"] * 100, xerr=sub["mcse"] * 100,
            color=[PALETTE[i % len(PALETTE)] for i in range(len(sub))],
            height=0.6, capsize=3)
    ax.axvline(0, color="black", linewidth=0.9, linestyle="--")
    _axes(ax, "bias (percentage points)", "")
    ax.set_title(f"{estimand} world-model ablation ladder", fontsize=10)
    ax.invert_yaxis()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def learning_curves(summary: pd.DataFrame, estimand: str, out: Path) -> Path | None:
    """Absolute bias against the fraction of training stays used.

    A curve still falling at 100% says the world model is data-limited at this cohort
    size, which is a reportable limitation rather than a failure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = summary[(summary["estimand"] == estimand)
                  & (summary["estimator"].astype(str).str.contains("@"))].copy()
    if sub.empty:
        return None
    sub["fraction"] = sub["estimator"].str.extract(r"@(\d+)").astype(float) / 100.0
    sub = sub.groupby("fraction", as_index=False).agg(
        bias=("bias", "mean"), mcse=("mcse", "mean"), n_seeds=("n_seeds", "sum")).sort_values("fraction")

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.errorbar(sub["fraction"] * 100, sub["bias"].abs() * 100, yerr=sub["mcse"] * 100,
                marker="o", markersize=5, capsize=3, linewidth=1.6, color=PALETTE[0])
    _axes(ax, "training stays used (%)", "absolute bias (percentage points)")
    ax.set_title(f"{estimand} world-model learning curve", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
