"""Aggregation and variance decomposition.

Consumes the registry and the per-trial estimate files, and produces one tidy
`results/aggregate/SUMMARY.csv` that the paper figures read. Nothing downstream of
this module touches a run directory.

Every reported mean carries its Monte Carlo standard error and its seed count, because
a difference between two estimators that is smaller than the simulation noise is not a
finding, and the reader cannot tell the difference without those two numbers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mtg.harness.registry import DONE, Registry


def load_estimates(results_root: str | Path, experiment_id: str, registry: Registry) -> pd.DataFrame:
    """Concatenate `estimates.csv` from every completed trial of one experiment.

    Trials that are not `done` are excluded, so a partially finished sweep aggregates
    to a correct table over fewer cells rather than a wrong table over all of them.

    `results_root` resolves run directories that the registry stored as relative paths.
    It used to be accepted and ignored, which meant aggregating a results tree that had
    been copied or moved silently read the original location -- or nothing at all.
    """
    root = Path(results_root)
    frames = []
    for row in registry.rows(experiment_id=experiment_id, status=DONE):
        run_dir = Path(row["run_dir"])
        path = (run_dir if run_dir.is_absolute() else root.parent / run_dir) / "estimates.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["trial_id"] = row["trial_id"]
        df["seed"] = row["seed"]
        df["n"] = row["n"]
        # Explicit float dtype: randomized trials carry gamma = NULL, and an all-NA
        # object column changes concat's dtype resolution (and warns).
        df["gamma"] = pd.Series([row["gamma"]] * len(df), dtype="float64")
        df["variant"] = row["variant"]
        df["setting"] = "randomized" if pd.isna(row["gamma"]) else f"gamma={row['gamma']}"
        if len(df):
            frames.append(df)
    if not frames:
        return pd.DataFrame(
            columns=["estimator", "estimand", "point", "truth", "trial_id", "seed", "n", "gamma", "setting"]
        )
    return pd.concat(frames, ignore_index=True)


def summarize_cells(estimates: pd.DataFrame) -> pd.DataFrame:
    """Per (setting, n, estimand, estimator): bias, RMSE, sign error, coverage, MCSE.

    Args:
        estimates: long-form estimates with columns `setting`, `n`, `estimand`,
            `estimator`, `point`, `truth`, `seed`, and optionally `ci_lo`/`ci_hi`.

    Returns:
        One row per cell. Columns:
            mean_estimate, bias (mean_estimate - truth), rmse, median_abs_error,
            sign_error_rate, coverage (NaN when no intervals were recorded),
            coverage_mc_lo / coverage_mc_hi (Wilson interval on the coverage itself),
            mcse (Monte Carlo standard error of the mean estimate), n_seeds,
            underpowered (True when n_seeds < 20, the protocol minimum).

    Cells with fewer than the protocol's 20 seeds are flagged rather than dropped or
    quietly averaged, per the reporting rule in the build specification.
    """
    if estimates.empty:
        return pd.DataFrame()

    group_cols = ["setting", "n", "estimand", "estimator"]
    rows: list[dict[str, Any]] = []
    for keys, grp in estimates.groupby(group_cols, dropna=False):
        point = grp["point"].to_numpy(dtype=float)
        truth = grp["truth"].to_numpy(dtype=float)
        err = point - truth
        k = len(point)
        sd = float(np.std(point, ddof=1)) if k > 1 else float("nan")

        covered = np.nan
        cov_lo = cov_hi = np.nan
        if {"ci_lo", "ci_hi"}.issubset(grp.columns) and grp[["ci_lo", "ci_hi"]].notna().all(axis=None):
            inside = (grp["ci_lo"].to_numpy() <= truth) & (truth <= grp["ci_hi"].to_numpy())
            covered = float(inside.mean())
            cov_lo, cov_hi = _wilson(int(inside.sum()), k)

        rows.append(
            dict(
                zip(group_cols, keys, strict=True))
            | {
                "truth": float(np.mean(truth)),
                "mean_estimate": float(np.mean(point)),
                "bias": float(np.mean(err)),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "median_abs_error": float(np.median(np.abs(err))),
                "sign_error_rate": float(np.mean(np.sign(point) != np.sign(truth))),
                "coverage": covered,
                "coverage_mc_lo": cov_lo,
                "coverage_mc_hi": cov_hi,
                "sd_across_seeds": sd,
                "mcse": sd / np.sqrt(k) if k > 1 else float("nan"),
                "n_seeds": k,
                "underpowered": k < 20,
            }
        )
    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


def variance_decomposition(estimates: pd.DataFrame) -> pd.DataFrame:
    """Split between-seed variance into patient-draw and model-fitting components.

    Expects a factorial subgrid in which `data_seed` and `model_seed` were varied
    independently (EXP-23). Uses the standard two-factor random-effects decomposition
    on the cell means:

        var_total = var_data + var_model + var_residual

    Returns one row per (estimand, estimator) with each component and the ratio
    `var_model / var_total`. A method whose answer moves with initialisation rather
    than with the patients is not a method, and this ratio is how that shows up.
    """
    required = {"data_seed", "model_seed", "estimator", "estimand", "point"}
    missing = required - set(estimates.columns)
    if missing:
        raise KeyError(f"variance_decomposition needs columns {sorted(missing)}")

    out: list[dict[str, Any]] = []
    for (estimand, estimator), grp in estimates.groupby(["estimand", "estimator"]):
        table = grp.pivot_table(index="data_seed", columns="model_seed", values="point", aggfunc="mean")
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        values = table.to_numpy(dtype=float)
        a, b = values.shape
        grand = float(np.nanmean(values))
        row_means = np.nanmean(values, axis=1)
        col_means = np.nanmean(values, axis=0)
        ss_data = b * float(np.nansum((row_means - grand) ** 2))
        ss_model = a * float(np.nansum((col_means - grand) ** 2))
        ss_total = float(np.nansum((values - grand) ** 2))
        ss_resid = max(ss_total - ss_data - ss_model, 0.0)

        ms_data = ss_data / (a - 1)
        ms_model = ss_model / (b - 1)
        ms_resid = ss_resid / max((a - 1) * (b - 1), 1)
        var_data = max((ms_data - ms_resid) / b, 0.0)
        var_model = max((ms_model - ms_resid) / a, 0.0)
        var_total = var_data + var_model + ms_resid

        out.append({
            "estimand": estimand,
            "estimator": estimator,
            "var_data_seed": var_data,
            "var_model_seed": var_model,
            "var_residual": ms_resid,
            "var_total": var_total,
            "frac_model_seed": var_model / var_total if var_total > 0 else float("nan"),
            "n_data_seeds": a,
            "n_model_seeds": b,
        })
    return pd.DataFrame(out)


def _wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval, used as the Monte Carlo interval on a coverage estimate.

    Preferred over the normal approximation because coverage estimates sit near 0.95,
    where the normal interval runs past 1.
    """
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(max(centre - half, 0.0)), float(min(centre + half, 1.0))


def write_summary(summary: pd.DataFrame, results_root: str | Path) -> Path:
    """Write the single tidy file that every paper figure reads."""
    out = Path(results_root) / "aggregate"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "SUMMARY.csv"
    summary.to_csv(path, index=False)
    (out / "SUMMARY.meta.json").write_text(
        json.dumps(
            {
                "n_rows": len(summary),
                "underpowered_cells": int(summary["underpowered"].sum()) if len(summary) else 0,
                "estimators": sorted(summary["estimator"].unique()) if len(summary) else [],
            },
            indent=2,
        )
    )
    return path
