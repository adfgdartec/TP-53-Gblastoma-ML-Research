"""Semi-synthetic benchmark: which paradigm recovers the truth, and when?

Grid: assignment in {randomized, confounded(gamma)} x n x seeds.
Outputs per estimator: bias, RMSE, sign-error rate against the estimand it targets.
This table is the evidence that decides H0 vs H1; the MIMIC-IV analysis is then read
through it (an estimator that fails here under gamma>0 cannot be trusted there).

Usage:
  PYTHONPATH=src python scripts/sim_benchmark.py --config configs/default.yaml --out results/sim
  PYTHONPATH=src python scripts/sim_benchmark.py --quick     # small grid for a smoke test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mtg.eval.compare import ESTIMAND, run_all
from mtg.sim.pomdp_sim import OBS, SimConfig, TrueBehavior, ground_truth, simulate
from mtg.utils import load_config, write_manifest

STATIC_COLS = ["age", "heme", "year_group"]


def one_cell(sim_kw: dict, seed: int, eps: float, n_truth: int, truth_cache: dict):
    cfg = SimConfig(**sim_kw)
    key = json.dumps({k: v for k, v in sim_kw.items() if k != "n"}, sort_keys=True)
    if key not in truth_cache:
        truth_cache[key] = ground_truth(cfg, eps=eps, n_truth=n_truth)
    gt = truth_cache[key]
    static, long = simulate(cfg, TrueBehavior(cfg), seed)
    res = run_all(static, long, list(OBS), STATIC_COLS, {"eps": eps}, seed=seed)
    rows = []
    for name, rd in res["estimates"].items():
        e = ESTIMAND[name]
        # A and B target deterministic strategies; C targets the softened policies it evaluates
        tag = "soft" if name.startswith("C") else "det"
        truth = gt[tag]["E1_RD_early_vs_usual" if e == "E1" else "E2_RD_early_vs_never"]
        rows.append({"estimator": name, "estimand": e, "rd": rd, "truth": truth, "err": rd - truth,
                     "sign_error": np.sign(rd) != np.sign(truth), "seed": seed})
    diag = {"belief_acc": res["diagnostics"].get("belief_alignment", {}).get("matched_acc"),
            "ess_early_C0": res["diagnostics"]["C0_ess_early"],
            "fqe_behavior_gap": res["diagnostics"]["C0_behavior_check"]["fqe_risk"]
            - res["diagnostics"]["C0_behavior_check"]["observed_risk"]}
    return rows, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--ns", type=int, nargs="*", default=None)
    ap.add_argument("--gammas", type=float, nargs="*", default=None)
    ap.add_argument("--no-rct", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)["sim_benchmark"]
    if args.quick:
        cfg.update(seeds=6, ns=[1900], gammas=[0.0, 1.0, 2.0], n_truth=100000, include_randomized=True)
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.ns:
        cfg["ns"] = args.ns
    if args.gammas is not None:
        cfg["gammas"] = args.gammas
    if args.no_rct:
        cfg["include_randomized"] = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, cfg)

    settings = [{"randomized": True, "gamma": 0.0, "label": "RCT"}] if cfg["include_randomized"] else []
    settings += [{"randomized": False, "gamma": g, "label": f"gamma={g}"} for g in cfg["gammas"]]
    truth_cache, all_rows, diags = {}, [], []
    t0 = time.time()
    for st in settings:
        for n in cfg["ns"]:
            for seed in range(cfg["seeds"]):
                kw = {"n": n, "randomized": st["randomized"], "gamma": st["gamma"]}
                rows, diag = one_cell(kw, 1000 + seed, cfg["eps"], cfg["n_truth"], truth_cache)
                for r in rows:
                    r.update(setting=st["label"], n=n)
                all_rows += rows
                diags.append({**diag, "setting": st["label"], "n": n, "seed": seed})
                print(f"[{time.time() - t0:6.0f}s] {st['label']} n={n} seed={seed}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "sim_raw.csv", index=False)
    summ = (df.groupby(["setting", "n", "estimand", "estimator"])
              .agg(truth=("truth", "mean"), mean_rd=("rd", "mean"), bias=("err", "mean"),
                   rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                   sign_error_rate=("sign_error", "mean"), n_seeds=("seed", "nunique"))
              .reset_index())
    summ.to_csv(out / "sim_summary.csv", index=False)
    pd.DataFrame(diags).to_csv(out / "sim_diagnostics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(summ.round(4).to_string(index=False))
        print(pd.DataFrame(diags).groupby("setting").mean(numeric_only=True).round(3))
    (out / "truth.json").write_text(json.dumps(truth_cache, indent=2))


if __name__ == "__main__":
    main()
