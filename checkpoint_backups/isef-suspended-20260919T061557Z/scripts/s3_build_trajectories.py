"""Stage 3: daily decision blocks, schema check, feasibility gate."""
import pandas as pd

from mtg.data import mimic as M
from mtg.pipeline import base_parser, dump, feasibility_report, setup
from mtg.utils import check_schema

args = base_parser(__doc__).parse_args()
cfg, itemmap, work = setup(args)
con = M.connect(cfg["paths"]["mimic_root"], cfg["paths"]["note_root"])
cohort = pd.read_parquet(work / "cohort.parquet")
events = pd.read_parquet(work / "workup_events.parquet")
static, long, obs_cols, info = M.build_trajectories(con, itemmap, cohort, events, cfg)
check_schema(static, long)
static_cols = ["age", "male", "heme", "metastatic", "year_group"]
static.to_parquet(work / "static.parquet", index=False)
long.to_parquet(work / "long.parquet", index=False)
dump({"obs_cols": obs_cols, "static_cols": static_cols, **info}, work / "meta.json")
rep = feasibility_report(static[static["year_group_label"].isin(cfg["split"]["train_year_groups"])],
                         long, cfg)
dump(rep, work / "s3_feasibility_train.json")
print(pd.Series(rep).to_string())
if not rep["gate_passed"]:
    print("\nFEASIBILITY GATE FAILED: apply the pre-registered pivot (docs/PROTOCOL section 6).")
