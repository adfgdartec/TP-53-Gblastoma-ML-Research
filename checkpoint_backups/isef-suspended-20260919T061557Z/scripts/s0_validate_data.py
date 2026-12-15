"""Stage 0: structural validation of the dataset and of every configured itemid.
Exit code 1 on any FAIL. TODO_DISCOVER rows are allowed here but block stage 2."""
import sys

from mtg.data import mimic as M
from mtg.pipeline import base_parser, setup

args = base_parser(__doc__).parse_args()
cfg, itemmap, work = setup(args)
con = M.connect(cfg["paths"]["mimic_root"], cfg["paths"]["note_root"])
ds = M.validate_dataset(con)
it = M.validate_itemids(con, itemmap)
ds.to_csv(work / "s0_dataset_validation.csv", index=False)
it.to_csv(work / "s0_itemid_validation.csv", index=False)
print(ds.to_string(index=False))
print(it.to_string(index=False))
fails = int((ds["status"] == "FAIL").sum() + (it["status"] == "FAIL").sum())
todo = int((it["status"] == "TODO_DISCOVER").sum())
print(f"\nFAIL={fails}  TODO_DISCOVER={todo}")
sys.exit(1 if fails else 0)
