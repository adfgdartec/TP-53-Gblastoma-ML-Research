"""Stage 4: Part A. Faithful replication of He et al. (2025) vs corrected pipeline,
then the predictive paradigm's answer to the causal question (S-learner)."""
import json

import numpy as np

from mtg.partA.predictive import fit_and_evaluate, slearner_rd
from mtg.pipeline import base_parser, check_lock, dump, load_trajectories, setup

ap = base_parser(__doc__)
ap.add_argument("--outcome", default="death_28d", help="He et al. used 28-day mortality")
args = ap.parse_args()
check_lock(args)
cfg, _, work = setup(args)
static, long, meta = load_trajectories(work, cfg, "all")
feats = meta["static_cols"] + ["x0_" + c for c in meta["obs_cols"]]
seed = cfg["seed"]
res = {}
# faithful: random 70/30 + SMOTE (their model family is CatBoost; xgboost used if catboost absent)
rng = np.random.default_rng(seed)
rand_train = rng.random(len(static)) < 0.7
try:
    import catboost  # noqa: F401
    kind = "catboost"
except ImportError:
    kind = "xgboost"
_, res["faithful"] = fit_and_evaluate(static, feats, args.outcome, rand_train, ~rand_train, kind=kind, seed=seed, smote=True)
# corrected: temporal split, no resampling
tr = static["year_group_label"].isin(cfg["split"]["train_year_groups"]).to_numpy()
if args.split in ("test", "all") or args.mock:
    _, res["corrected_temporal"] = fit_and_evaluate(static, feats, args.outcome, tr, ~tr, seed=seed)
# causal answer of the predictive paradigm, on the requested split
s, _, _ = load_trajectories(work, cfg, args.split)
res["A_naive_ever_workup"] = slearner_rd(s, feats, "ever_workup", "y", seed=seed)
res["A_aligned_a0"] = slearner_rd(s, feats, "a0", "y", seed=seed)
dump(res, work / f"s4_partA_{args.split}.json")
print(json.dumps(res, indent=2, default=float))
