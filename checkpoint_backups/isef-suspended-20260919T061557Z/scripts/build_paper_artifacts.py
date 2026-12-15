#!/usr/bin/env python
"""Regenerate every figure and table from results files.

Zero hand-entered numbers: each artifact reads `results/aggregate/SUMMARY.csv`, and each
number cited in the manuscript is registered in `paper/NUMBERS.json` with its source
file, column and trial filter. A pre-submission check fails if a registered file has
gone missing or if a figure is older than the results file it derives from.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from mtg.artifacts import (
    NumberRegistry,
    ablation_ladder,
    bias_table,
    bias_vs_gamma,
    coverage_table,
    learning_curves,
    rmse_vs_n,
    sign_error_table,
    sign_error_vs_gamma,
    to_latex,
    underpowered_report,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper")
    ap.add_argument("--check", action="store_true", help="verify freshness, build nothing")
    args = ap.parse_args(argv)

    source = Path(args.results) / "aggregate" / "SUMMARY.csv"
    if not source.exists():
        print(f"missing {source}; run `make aggregate` first", file=sys.stderr)
        return 1

    out = Path(args.out)
    figures, tables = out / "figures", out / "tables"

    if args.check:
        return _check(out, source)

    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(source)
    registry = NumberRegistry(str(source))
    built: list[str] = []

    ns = sorted(summary["n"].dropna().unique())
    headline_n = int(ns[len(ns) // 2]) if ns else 1900

    for estimand in ("E1", "E2"):
        for builder, stem in ((bias_vs_gamma, "bias_vs_gamma"),
                              (sign_error_vs_gamma, "sign_error_vs_gamma")):
            path = builder(summary, estimand, headline_n, figures / f"{stem}_{estimand}.png")
            if path:
                built.append(str(path))
        for setting in sorted(summary["setting"].unique()):
            slug = setting.replace("=", "").replace(".", "p")
            path = rmse_vs_n(summary, estimand, setting, figures / f"rmse_vs_n_{estimand}_{slug}.png")
            if path:
                built.append(str(path))

    seeds = int(summary["n_seeds"].min()) if len(summary) else 0
    note = f"Seeds per cell (minimum): {seeds}. Source: {source}."
    for estimand in ("E1", "E2"):
        bt = bias_table(summary, estimand)
        bt.to_csv(tables / f"bias_{estimand}.csv")
        (tables / f"bias_{estimand}.tex").write_text(to_latex(
            bt, f"Bias in percentage points for {estimand}, Monte Carlo error in parentheses.",
            f"bias_{estimand}", note))
        st = sign_error_table(summary, estimand)
        st.to_csv(tables / f"sign_error_{estimand}.csv")
        (tables / f"sign_error_{estimand}.tex").write_text(to_latex(
            st.round(2), f"Sign-error rate for {estimand}.", f"sign_{estimand}", note))
        built += [str(tables / f"bias_{estimand}.csv"), str(tables / f"sign_error_{estimand}.csv")]

    for estimand in ("E1", "E2"):
        for builder, stem in ((ablation_ladder, "ablation_ladder"),
                              (learning_curves, "learning_curve")):
            path = builder(summary, estimand, figures / f"{stem}_{estimand}.png")
            if path:
                built.append(str(path))

    cov = coverage_table(summary)
    if not cov.empty:
        cov.to_csv(tables / "coverage.csv")
        built.append(str(tables / "coverage.csv"))

    under = underpowered_report(summary)
    under.to_csv(tables / "underpowered_cells.csv", index=False)
    built.append(str(tables / "underpowered_cells.csv"))

    for _, row in summary.iterrows():
        key = f"{row['estimand']}.{row['estimator']}.{row['setting']}.n{int(row['n'])}"
        registry.add(f"{key}.bias", row["bias"], "bias",
                     {"setting": row["setting"], "n": int(row["n"]),
                      "estimand": row["estimand"], "estimator": row["estimator"]},
                     int(row["n_seeds"]), row["mcse"])
        registry.add(f"{key}.sign_error_rate", row["sign_error_rate"], "sign_error_rate",
                     {"setting": row["setting"], "n": int(row["n"]),
                      "estimand": row["estimand"], "estimator": row["estimator"]},
                     int(row["n_seeds"]))
    registry.write(out)

    print(f"built {len(built)} artifacts from {source}")
    print(f"registered {len(registry.entries)} numbers in {out / 'NUMBERS.json'}")
    if len(under):
        print(f"WARNING: {len(under)} cells below the 20-seed minimum; see "
              f"{tables / 'underpowered_cells.csv'}")
    return 0


def _check(out: Path, source: Path) -> int:
    """Pre-submission freshness check."""
    numbers = out / "NUMBERS.json"
    if not numbers.exists():
        print("NUMBERS.json missing; run `make paper`", file=sys.stderr)
        return 1
    entries = json.loads(numbers.read_text())
    problems = []
    for key, entry in entries.items():
        if not Path(entry["source_file"]).exists():
            problems.append(f"{key}: source {entry['source_file']} no longer exists")
    src_mtime = source.stat().st_mtime
    for fig in (out / "figures").glob("*.png"):
        if fig.stat().st_mtime < src_mtime:
            problems.append(f"{fig} is older than {source}")
    for p in problems:
        print(f"STALE: {p}", file=sys.stderr)
    print(f"checked {len(entries)} registered numbers; {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
