#!/usr/bin/env python
"""Run exactly one trial, or one shard of one experiment's sweep.

Thin CLI wrapper: argument parsing and a call into `mtg.harness`. All logic lives in
`src/mtg`.
"""
from __future__ import annotations

import argparse
import json
import sys

from mtg.config import check_lock, load
from mtg.harness import Registry, Trial, build, known, run_trial
from mtg.harness.bodies import BODIES
from mtg.harness.sweep import project_cost, run_sweep
from mtg.utils.logging import RunLogger


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="config override, key.path=value; changes the digest")
    ap.add_argument("--experiment", help=f"one of {known()}")
    ap.add_argument("--trial", help="a trial as JSON, for running exactly one")
    ap.add_argument("--shard", default="0/1", help="i/k; shard membership is a pure function of trial_id")
    ap.add_argument("--results", default="results")
    ap.add_argument("--dry-run", action="store_true", help="enumerate trials and project cost, run nothing")
    ap.add_argument("--force", action="store_true", help="proceed past the budget check")
    args = ap.parse_args(argv)

    cfg, resolved, digest = load(args.config, overrides=args.overrides)
    log = RunLogger(None, context={"component": "run_trial"})

    if args.trial:
        trial = Trial.from_json(args.trial)
        check_lock(digest, trial.split)
        body = BODIES[trial.experiment_id]
        registry = Registry(f"{args.results}/registry.sqlite")
        path = run_trial(trial, cfg, resolved, body, registry=registry, results_root=args.results)
        print(json.dumps({"trial_id": trial.trial_id, "run_dir": str(path) if path else None}))
        return 0

    if not args.experiment:
        ap.error("pass --experiment or --trial")
    trials = build(args.experiment, cfg, digest)
    check_lock(digest, trials[0].split)
    i, k = (int(x) for x in args.shard.split("/"))

    if args.dry_run:
        registry = Registry(f"{args.results}/registry.sqlite")
        mine = [t for t in trials if t.in_shard(i, k)]
        print(json.dumps({"experiment": args.experiment, "total": len(trials),
                          "in_shard": len(mine), **project_cost(mine, registry)}, indent=2))
        return 0

    counts = run_sweep(trials, cfg, resolved, BODIES[args.experiment],
                       results_root=args.results, shard=(i, k), force_budget=args.force, logger=log)
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
