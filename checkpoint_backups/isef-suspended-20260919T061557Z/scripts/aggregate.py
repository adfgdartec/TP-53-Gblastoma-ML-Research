#!/usr/bin/env python
"""Aggregate completed trials into results/aggregate/SUMMARY.csv, or print a registry report."""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from mtg.harness import Registry, load_estimates, summarize_cells, write_summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--experiment", default="EXP-01")
    ap.add_argument("--report", action="store_true", help="print registry status instead of aggregating")
    ap.add_argument("--supersede", metavar="EXP",
                    help="mark an experiment's trials superseded by a code change")
    ap.add_argument("--reason", default="superseded by a code change")
    ap.add_argument("--reclaim", action="store_true",
                    help="release stale leases from stopped workers so their trials can re-run")
    args = ap.parse_args(argv)

    registry = Registry(f"{args.results}/registry.sqlite")
    if args.supersede:
        print(f"superseded {registry.supersede(args.supersede, args.reason)} rows "
              f"in {args.supersede}")
        return 0
    if args.reclaim:
        print(f"released {registry.reclaim_stale()} stale leases")
        return 0
    if args.report:
        rows = registry.report()
        if not rows:
            print("registry is empty")
            return 0
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        drifted = df[df["config_digests"] > 1]
        if len(drifted):
            print("\nWARNING: configuration drift inside these experiments; any table built "
                  "across them mixes provenance:")
            print(drifted[["experiment_id", "config_digests"]].to_string(index=False))
            return 1
        if int(df["quarantined"].sum()):
            print(f"\nWARNING: {int(df['quarantined'].sum())} quarantined trials")
            return 1
        return 0

    estimates = load_estimates(args.results, args.experiment, registry)
    if estimates.empty:
        print(f"no completed trials for {args.experiment}")
        return 0
    summary = summarize_cells(estimates)
    path = write_summary(summary, args.results)
    under = int(summary["underpowered"].sum())
    print(f"wrote {path} ({len(summary)} cells, {under} underpowered)")
    print(summary.head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
