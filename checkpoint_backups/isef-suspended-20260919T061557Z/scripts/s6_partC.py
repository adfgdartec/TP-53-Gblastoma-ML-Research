"""Stage 6: Part C. Belief model (BIC over K), dual OPE without (C0) and with (C1) the
etiology belief, the EIG test of the active-inference claim, and, if torch is available,
the RSSM world model with and without the etiology latent (model-based third estimator)."""

from mtg.checkpoint import run_metadata, save_fitted
from mtg.eval.compare import add_state
from mtg.partC.belief import LatentClassBelief
from mtg.partC.epistemic import eig_predicts_orders, elicited_result_matrix
from mtg.partC.ope import run_ope
from mtg.pipeline import base_parser, check_lock, config_digest, dump, load_trajectories, setup

ap = base_parser(__doc__)
ap.add_argument("--rssm", action="store_true")
ap.add_argument("--resume", action="store_true", help="resume RSSM training from the latest checkpoint")
args = ap.parse_args()
check_lock(args)
cfg, _, work = setup(args)
static, long, meta = load_trajectories(work, cfg, args.split)
obs, st = meta["obs_cols"], meta["static_cols"]
pc = cfg["partC"]
out = {"bic_by_K": {}}
models = {}
for K in range(2, 7):
    m = LatentClassBelief(obs, K=K, seed=cfg["seed"]).fit(long)
    out["bic_by_K"][K] = float(m.bic_)
    models[K] = m
bm = models[pc["K"]]  # the pre-registered K is primary; BIC choice is reported alongside
meta = run_metadata(config_digest=config_digest(args.config), seed=cfg["seed"], split=args.split)
save_fitted(bm, work / "models" / f"belief_K{pc['K']}_{args.split}.joblib", meta)
L, state = add_state(long, static, obs, st)
o0 = run_ope(L, static, state, pc["eps"], clip=pc["is_clip"], seed=cfg["seed"])
bel = bm.filter(long)
bcols = [f"belief_{k}" for k in range(bel.shape[1])]
L1 = L.copy()
L1[bcols] = bel
o1 = run_ope(L1, static, state + bcols, pc["eps"], clip=pc["is_clip"], seed=cfg["seed"])
strip = lambda o: {k: v for k, v in o.items() if k != "pi_b1"}
out["C0"], out["C1"] = strip(o0), strip(o1)
n_results_seen = int((long["wres"] >= 0).sum())
if n_results_seen >= 30:
    B_eig, out["eig_result_model"] = bm.B, "learned"
else:  # no timestamped results: use the pre-registered elicited matrix, vary sensitivity
    B_eig, out["eig_result_model"] = elicited_result_matrix(pc["K"], pc["elicited_sensitivity"], pc.get("elicited_confusion")), "elicited"
out["eig_test"] = eig_predicts_orders(L1, bel, B_eig)
out["eig_test_sensitivity"] = {s_: eig_predicts_orders(L1, bel, elicited_result_matrix(pc["K"], s_))
                               for s_ in (0.6, 0.75, 0.9)}
if "etiology_weak" in static.columns:
    last = long.groupby("stay_id").tail(1).index
    labels = static.set_index("stay_id").loc[long.loc[last, "stay_id"], "etiology_weak"].to_numpy()
    if (labels >= 0).sum() > 10:
        out["belief_vs_weak_labels"] = bm.alignment(bel[long.index.get_indexer(last)], labels)
for tag, o in (("C0", o0), ("C1", o1)):
    ess = o["early"]["wis"]["ess_frac"]
    if ess < pc["min_ess_fraction"]:
        print(f"WARNING {tag}: WIS ESS fraction {ess:.3f} below {pc['min_ess_fraction']}; report as unreliable")
if args.rssm:
    from mtg.partC.rssm import model_based_contrasts, to_tensors, train_world_model

    H = cfg["cohort"]["horizon_blocks"]
    for flag in (True, False):
        rcfg = {**pc["rssm"], "latent_etiology": flag}
        wm, norm, hist = train_world_model(long, static, obs, st, n_results=pc["K"], horizon=H, cfg=rcfg, seed=cfg["seed"],
                                             ckpt_dir=work / "checkpoints" / f"rssm_latent_{flag}_{args.split}",
                                             resume=args.resume, meta={**meta, "latent_etiology": flag})
        batch, _ = to_tensors(long, static, obs, st, pc["K"], H, norm)
        out[f"RSSM_latent_{flag}"] = model_based_contrasts(wm, batch, pc["eps"], pc["rssm"]["imagine_samples"])
        hist.to_csv(work / f"s6_rssm_history_latent_{flag}_{args.split}.csv", index=False)
dump(out, work / f"s6_partC_{args.split}.json")
print({k: out[k] for k in ("bic_by_K", "eig_test")})
for tag in ("C0", "C1"):
    print(tag, {k: round(v, 4) for k, v in out[tag].items() if k.startswith("E")})
