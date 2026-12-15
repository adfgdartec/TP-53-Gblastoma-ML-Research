"""Stage 5: Part B. Cross-fitted AIPW for E1, clone-censor-weight emulation for E2,
overlap, balance, E-values, and the pre-registered truncation sensitivity."""
from mtg.eval.compare import add_state
from mtg.partB.causal import aipw, ccw_early_vs_never, fit_workup_hazard
from mtg.pipeline import base_parser, check_lock, dump, load_trajectories, setup

args = base_parser(__doc__).parse_args()
check_lock(args)
cfg, _, work = setup(args)
static, long, meta = load_trajectories(work, cfg, args.split)
base = meta["static_cols"] + ["x0_" + c for c in meta["obs_cols"]]
b = aipw(static, base, "a0", "y", n_folds=cfg["partB"]["n_folds"], trim=tuple(cfg["partB"]["ps_trim"]), seed=cfg["seed"])
b["balance"].to_csv(work / f"s5_balance_{args.split}.csv", index=False)
L, state = add_state(long, static, meta["obs_cols"], meta["static_cols"])
h = fit_workup_hazard(L, state, n_folds=cfg["partB"]["n_folds"], seed=cfg["seed"])
out = {"E1_aipw": {k: v for k, v in b.items() if k not in ("balance", "ps")},
       "E2_ccw": ccw_early_vs_never(static, L, h, grace_blocks=cfg["cohort"]["grace_blocks"],
                                    w_trunc_q=cfg["partB"]["weight_truncation_quantile"]),
       "E2_ccw_trunc99_sensitivity": ccw_early_vs_never(static, L, h, grace_blocks=cfg["cohort"]["grace_blocks"], w_trunc_q=0.99),
       "max_abs_smd_weighted": float(b["balance"]["smd_weighted"].abs().max())}
dump(out, work / f"s5_partB_{args.split}.json")
print(out)
