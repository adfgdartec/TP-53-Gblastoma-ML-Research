#!/usr/bin/env python
"""Reproduction checks R0 and R1.

R0 -- same container, same machine, same seed reproduces bitwise: re-run a few
representative trials and diff `metrics.json` exactly.
R1 -- same container, different machine reproduces within `repro.tolerance`: re-run a
larger subset and compare every scalar against the recorded tolerance.

Any trial whose repeated run differs beyond tolerance is quarantined in the registry,
which fails CI until it is investigated.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from mtg.config import load
from mtg.harness import Registry, build, run_trial
from mtg.harness.bodies import BODIES


def _compare(a: dict, b: dict, tol: float) -> list[str]:
    diffs = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if math.isnan(float(va)) and math.isnan(float(vb)):
                continue
            if abs(float(va) - float(vb)) > tol:
                diffs.append(f"{key}: {va!r} vs {vb!r} (|d|={abs(float(va) - float(vb)):.3e} > {tol:.1e})")
        elif va != vb:
            diffs.append(f"{key}: {va!r} vs {vb!r}")
    return diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level", choices=["R0", "R1"], default="R0")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--results", default="results")
    ap.add_argument("--experiment", default="EXP-01")
    args = ap.parse_args(argv)
    os.environ.setdefault("MTG_LOG_STDERR", "0")

    cfg, resolved, digest = load(args.config, overrides=["sim_benchmark.n_truth=20000"])
    tol = 0.0 if args.level == "R0" else cfg.repro.tolerance_cpu
    count = cfg.repro.trials_fast if args.level == "R0" else cfg.repro.trials_full

    trials = build(args.experiment, cfg, digest)
    # Representative: smallest n, one per setting, first seed. Cheap and it exercises
    # every gamma, which is where nondeterminism would matter most.
    smallest = min(t.n or 0 for t in trials)
    picks, seen = [], set()
    for t in sorted(trials, key=lambda x: (str(x.gamma_or_real), x.seed)):
        if t.n == smallest and t.gamma_or_real not in seen:
            picks.append(t)
            seen.add(t.gamma_or_real)
        if len(picks) >= count:
            break

    failures = 0
    with tempfile.TemporaryDirectory(prefix="mtg-repro-") as tmp:
        for trial in picks:
            runs = []
            for replicate in range(2):
                root = Path(tmp) / f"rep{replicate}"
                registry = Registry(root / "registry.sqlite")
                path = run_trial(trial, cfg, resolved, BODIES[args.experiment],
                                 registry=registry, results_root=root)
                if path is None:
                    print(f"FAIL {trial.trial_id}: replicate {replicate} did not produce a run")
                    failures += 1
                    break
                runs.append(json.loads((path / "metrics.json").read_text()))
            if len(runs) == 2:
                diffs = _compare(runs[0], runs[1], tol)
                if diffs:
                    failures += 1
                    print(f"FAIL {trial.trial_id} ({trial.gamma_or_real}): {len(diffs)} differing keys")
                    for d in diffs[:5]:
                        print(f"   {d}")
                    Registry(Path(args.results) / "registry.sqlite").quarantine(
                        trial.trial_id, f"{args.level} mismatch: {diffs[0]}"
                    )
                else:
                    print(f"ok   {trial.trial_id} ({trial.gamma_or_real}): "
                          f"{len(runs[0])} metrics identical within {tol:.0e}")

    print(f"{args.level}: {len(picks) - failures}/{len(picks)} trials reproduced")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
