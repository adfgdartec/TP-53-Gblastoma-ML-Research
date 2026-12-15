"""Stage 7: all estimators on the same data, paired patient-level bootstrap, per-estimand
CIs, and pairwise TOST verdicts (equivalent / disagree / inconclusive)."""
from mtg.eval.compare import paired_bootstrap, pairwise_tost, run_all, summarize
from mtg.pipeline import base_parser, check_lock, dump, load_trajectories, setup

ap = base_parser(__doc__)
ap.add_argument("--n-boot", type=int, default=None)
args = ap.parse_args()
check_lock(args)
cfg, _, work = setup(args)
static, long, meta = load_trajectories(work, cfg, args.split)
cc = cfg["compare"]
ccfg = {"eps": cfg["partC"]["eps"], "K": cfg["partC"]["K"], "grace_blocks": cfg["cohort"]["grace_blocks"]}
point = run_all(static, long, meta["obs_cols"], meta["static_cols"], ccfg, seed=cfg["seed"])
boot = paired_bootstrap(static, long, meta["obs_cols"], meta["static_cols"], ccfg,
                        n_boot=args.n_boot or cc["n_boot"], seed=cfg["seed"], refit_belief=cc["refit_belief_in_bootstrap"])
boot.to_csv(work / f"s7_bootstrap_{args.split}.csv", index=False)
table = summarize(point["estimates"], boot, cc["alpha"])
tost = pairwise_tost(point["estimates"], boot, cc["delta"], cc["alpha"])
table.to_csv(work / f"s7_estimates_{args.split}.csv", index=False)
tost.to_csv(work / f"s7_tost_{args.split}.csv", index=False)
dump(point["diagnostics"], work / f"s7_diagnostics_{args.split}.json")
print(table.round(4).to_string(index=False))
print(tost.to_string(index=False))
