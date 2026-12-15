"""Stage 2: cohort (T0 = first CAM-ICU positive), CONSORT flow, Tier-1 workup events,
outcomes, weak etiology labels (validation only)."""
import sys

from mtg.data import mimic as M
from mtg.pipeline import base_parser, setup

args = base_parser(__doc__).parse_args()
cfg, itemmap, work = setup(args)
if not itemmap["cam_icu"]["items"]:
    sys.exit("CAM-ICU itemids not configured. Finish stage 1 review first.")
con = M.connect(cfg["paths"]["mimic_root"], cfg["paths"]["note_root"])
cohort, flow = M.build_cohort(con, itemmap, cfg)
events = M.assign_blocks(M.build_workup_events(con, itemmap, cohort), cohort, cfg["cohort"]["block_hours"])
cohort = M.add_outcomes(cohort, cfg)
cohort["etiology_weak"] = M.weak_etiology_labels(con, itemmap, cohort).to_numpy()
cohort.to_parquet(work / "cohort.parquet", index=False)
events.to_parquet(work / "workup_events.parquet", index=False)
flow.to_csv(work / "s2_consort.csv", index=False)
print(flow.to_string(index=False))
print(events.groupby(["kind", "date_only"]).size().rename("n").to_string())
print("weak etiology label coverage:", float((cohort["etiology_weak"] >= 0).mean()))
