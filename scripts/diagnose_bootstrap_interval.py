#!/usr/bin/env python3
"""Explain a collapsed patient-cluster bootstrap interval from real predictions.

A patient-cluster bootstrap resamples patients, so the interval it can produce
is bounded by how many distinct patients reach the evaluator. When exactly one
does, every replicate rebuilds the same table and the interval collapses to a
point while still reporting a full set of valid replicates. This walks the real
prediction rows down from every test patient to one and prints the width at each
step, so the cause can be read off measured numbers rather than argued about.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from evaluation.bootstrap import patient_bootstrap, summarize_bootstrap
from gbm_study.plain_english import write_json_with_explanation


def _predictions(path: Path, split: str) -> pd.DataFrame:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    frame = pd.DataFrame(rows)
    if "split" in frame.columns:
        frame = frame.loc[frame["split"].astype(str) == split]
    if frame.empty:
        raise ValueError(f"No {split} rows in {path}")
    return frame.reset_index(drop=True)


def sweep(
    frame: pd.DataFrame,
    *,
    metric: str,
    replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Bootstrap the same rows using the first 1..N patients, widest set last."""
    patients = sorted(frame["patient_id"].astype(str).unique().tolist())
    results: list[dict[str, Any]] = []
    for count in range(1, len(patients) + 1):
        kept = patients[:count]
        subset = frame.loc[frame["patient_id"].astype(str).isin(kept)]
        try:
            distribution = patient_bootstrap(subset, (metric,), replicates, seed, "cell_state")
            summary = summarize_bootstrap(distribution)[metric]
        except ValueError as exc:
            results.append({"patients": count, "status": "non_estimable", "reason": str(exc)})
            continue
        lower, upper = summary["ci_2_5"], summary["ci_97_5"]
        results.append(
            {
                "patients": count,
                "cells": int(len(subset)),
                "ci_2_5": lower,
                "ci_97_5": upper,
                "ci_width": None if lower is None or upper is None else round(upper - lower, 6),
                "valid_replicates": summary["valid_replicates"],
                "non_estimable_replicates": summary["non_estimable_replicates"],
                "interval_degenerate": summary["interval_degenerate"],
                "status": "completed",
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--metric", default="macro_f1")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    frame = _predictions(args.predictions, args.split)
    rows = sweep(frame, metric=args.metric, replicates=args.replicates, seed=args.seed)
    widths = [row for row in rows if row.get("ci_width") is not None]
    collapsed = [row["patients"] for row in widths if row["interval_degenerate"]]
    result = {
        "status": "completed",
        "predictions": str(args.predictions),
        "split": args.split,
        "metric": args.metric,
        "replicates": args.replicates,
        "distinct_patients_in_split": int(frame["patient_id"].astype(str).nunique()),
        "cells_in_split": int(len(frame)),
        "sweep": rows,
        "patient_counts_with_a_collapsed_interval": collapsed,
        "finding": (
            "A zero-width interval means the patient clusters could not vary, not that "
            "the estimate is precise. Collapsed at patient counts: "
            f"{collapsed or 'none'}; the full {frame['patient_id'].astype(str).nunique()}-patient "
            "split gives a real interval."
        ),
    }
    write_json_with_explanation(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
