#!/usr/bin/env python
"""Score each design bet against its pre-registered acceptance criterion.

Comparisons are **paired on the data seed**: the same patient draw is used for the bet and
for its baseline, so the contrast is not swamped by between-cohort variation. The
development seeds (data seeds 0-2) and the sealed confirmation seeds (3-4) are reported
separately, per deviation D5, because every criterion is stated at gamma = 0 and that is
the cell the paper headlines.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mtg.harness import DONE, Registry

# criterion, baseline, metric, direction, threshold
BETS = {
    "bet1_jepa": ("E2 fitted-Q bias at least 1.5 pp below B2 at gamma=0, no collapse",
                  "B2_recon", "abs_bias_E2", "lower_by", 0.015),
    "bet2_anchor": ("matched accuracy above 0.75 against true etiology",
                    "B2_recon", "matched_accuracy", "above", 0.75),
    "bet4_balance": ("action probe drops; model-based E2 bias falls at gamma=0",
                     "B2_recon", "action_probe_auroc", "below", 0.65),
}
DEV_SEEDS = (0, 1, 2)
CONFIRM_SEEDS = (3, 4)


def _collect(results: str) -> pd.DataFrame:
    reg = Registry(f"{results}/registry.sqlite")
    rows = []
    for r in reg.rows(status=DONE):
        if not str(r["experiment_id"]).startswith("EXP-1"):
            continue
        m = json.loads(r["metrics_json"] or "{}")
        if "E2_err" not in m:
            continue
        rows.append({
            "experiment": r["experiment_id"], "variant": r["variant"],
            "data_seed": r["seed"], "model_seed": r["repeat_index"],
            "E1_err": m.get("E1_err"), "E2_err": m.get("E2_err"),
            "matched_accuracy": m.get("matched_accuracy"),
            "action_probe_auroc": m.get("action_probe_auroc"),
            "trustworthy": m.get("trustworthy"),
            "behavior_gap": m.get("behavior_check_abs_gap"),
            "repr_std": m.get("repr_std_final"), "collapsed": m.get("collapsed", False),
        })
    return pd.DataFrame(rows)


def _paired(df: pd.DataFrame, variant: str, baseline: str, metric: str,
            seeds: tuple[int, ...]) -> dict[str, float]:
    """Per-data-seed paired contrast between a variant and its baseline."""
    sub = df[df["data_seed"].isin(seeds)]
    a = sub[sub["variant"] == variant].groupby("data_seed")[metric].mean()
    b = sub[sub["variant"] == baseline].groupby("data_seed")[metric].mean()
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return {"n_pairs": 0, "variant": float("nan"), "baseline": float("nan"),
                "delta": float("nan"), "mcse": float("nan")}
    d = (a.loc[common] - b.loc[common]).to_numpy(dtype=float)
    return {
        "n_pairs": len(common),
        "variant": float(a.loc[common].mean()),
        "baseline": float(b.loc[common].mean()),
        "delta": float(np.mean(d)),
        "mcse": float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/tables/bet_verdicts.csv")
    args = ap.parse_args(argv)

    df = _collect(args.results)
    if df.empty:
        print("no completed world-model trials", file=sys.stderr)
        return 1
    df["abs_bias_E2"] = df["E2_err"].abs()

    print(f"world-model trials: {len(df)} across {df['variant'].nunique()} variants\n")
    diag = df.groupby("variant").agg(
        n=("E2_err", "size"), trustworthy=("trustworthy", "mean"),
        behavior_gap_pp=("behavior_gap", lambda s: float(np.mean(s) * 100)),
        bias_E2_pp=("E2_err", lambda s: float(np.mean(s) * 100)),
        matched_acc=("matched_accuracy", "mean"),
        probe_auroc=("action_probe_auroc", "mean"))
    print(diag.round(3).to_string(), "\n")

    verdicts = []
    for variant, (criterion, baseline, metric, direction, threshold) in BETS.items():
        if variant not in set(df["variant"]):
            continue
        row: dict[str, object] = {"bet": variant, "criterion": criterion, "metric": metric}
        for label, seeds in (("dev", DEV_SEEDS), ("confirm", CONFIRM_SEEDS)):
            p = _paired(df, variant, baseline, metric, seeds)
            if direction == "lower_by":
                met = bool(p["delta"] <= -threshold)
            elif direction == "above":
                met = bool(p["variant"] >= threshold)
            else:
                met = bool(p["variant"] <= threshold)
            row[f"{label}_value"] = round(p["variant"], 4)
            row[f"{label}_baseline"] = round(p["baseline"], 4)
            row[f"{label}_delta"] = round(p["delta"], 4)
            row[f"{label}_mcse"] = round(p["mcse"], 4)
            row[f"{label}_pairs"] = p["n_pairs"]
            row[f"{label}_met"] = met
        collapsed = bool(df[(df["variant"] == variant)]["collapsed"].fillna(False).any())
        row["collapsed"] = collapsed
        row["ACCEPTED"] = bool(row["confirm_met"]) and not collapsed
        verdicts.append(row)

    out = pd.DataFrame(verdicts)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print("=== BET VERDICTS (accepted only on the sealed confirmation seeds) ===")
    cols = ["bet", "dev_value", "dev_delta", "confirm_value", "confirm_delta",
            "confirm_mcse", "collapsed", "ACCEPTED"]
    print(out[[c for c in cols if c in out.columns]].to_string(index=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
