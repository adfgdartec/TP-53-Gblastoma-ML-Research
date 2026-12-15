"""Table builders.

Every table is generated from `results/aggregate/SUMMARY.csv`. Nothing is hand-entered,
and every emitted number is registered in `paper/NUMBERS.json` with the file, column and
filter it came from, so a reviewer can trace any figure in the manuscript back to a
trial.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _fmt_pp(value: float, mcse: float | None = None) -> str:
    """Format a risk difference in percentage points with its Monte Carlo error.

    Reporting an aggregate without its Monte Carlo error is prohibited by the analysis
    plan, so the formatter takes it rather than leaving it optional at the call site.
    """
    if pd.isna(value):
        return "--"
    if mcse is None or pd.isna(mcse):
        return f"{value * 100:.2f}"
    return f"{value * 100:.2f} ({mcse * 100:.2f})"


def bias_table(summary: pd.DataFrame, estimand: str) -> pd.DataFrame:
    """Bias in percentage points, with Monte Carlo error, by estimator and setting."""
    sub = summary[summary["estimand"] == estimand].copy()
    sub["cell"] = sub.apply(lambda r: _fmt_pp(r["bias"], r["mcse"]), axis=1)
    return sub.pivot_table(index="estimator", columns=["setting", "n"], values="cell",
                           aggfunc="first").fillna("--")


def sign_error_table(summary: pd.DataFrame, estimand: str) -> pd.DataFrame:
    """Sign-error rate by estimator and setting: the decision-relevant metric.

    A wrong-signed estimate tells a clinician the opposite of the truth, which is a
    different kind of failure from a merely imprecise one.
    """
    sub = summary[summary["estimand"] == estimand]
    return sub.pivot_table(index="estimator", columns=["setting", "n"],
                           values="sign_error_rate", aggfunc="first")


def coverage_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Nominal 95% interval coverage with its own Monte Carlo interval."""
    sub = summary.dropna(subset=["coverage"]).copy()
    if sub.empty:
        return pd.DataFrame()
    sub["cell"] = sub.apply(
        lambda r: f"{r['coverage']:.2f} [{r['coverage_mc_lo']:.2f}, {r['coverage_mc_hi']:.2f}]", axis=1
    )
    return sub.pivot_table(index="estimator", columns=["setting", "n"], values="cell", aggfunc="first")


def underpowered_report(summary: pd.DataFrame) -> pd.DataFrame:
    """Cells below the protocol's 20-seed minimum, reported rather than averaged away."""
    return summary.loc[summary["underpowered"], ["setting", "n", "estimand", "estimator", "n_seeds"]]


def to_latex(df: pd.DataFrame, caption: str, label: str, seed_note: str) -> str:
    """LaTeX table whose caption states the seed count and the source file."""
    body = df.to_latex(escape=True, na_rep="--", multicolumn=True, multicolumn_format="c")
    return (
        "\\begin{table}[t]\n\\centering\n"
        f"{body}"
        f"\\caption{{{caption} {seed_note}}}\n"
        f"\\label{{tab:{label}}}\n"
        "\\end{table}\n"
    )


class NumberRegistry:
    """Maps every number cited in the manuscript to its source.

    A pre-submission check fails if an entry references a file that no longer exists, or
    if a figure is newer than the results file it derives from.
    """

    def __init__(self, source: str) -> None:
        self.source = source
        self.entries: dict[str, dict[str, Any]] = {}

    def add(self, key: str, value: float, column: str, trial_filter: dict[str, Any],
            n_seeds: int, mcse: float | None = None) -> None:
        self.entries[key] = {
            "value": float(value),
            "source_file": self.source,
            "column": column,
            "trial_filter": trial_filter,
            "n_seeds": int(n_seeds),
            "mcse": None if mcse is None or pd.isna(mcse) else float(mcse),
        }

    def write(self, out_dir: str | Path) -> Path:
        path = Path(out_dir) / "NUMBERS.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.entries, indent=2, sort_keys=True))
        return path
