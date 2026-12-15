"""Stage 1: candidate itemids/values for items we refuse to hard-code (CAM-ICU, EEG, ammonia,
consults, code-status values). Review every file with the clinical Qualified Scientist, fill
configs/itemids.yaml, and commit with the reviewer's initials. Outputs are dictionary-level
metadata and counts, not patient rows."""
from mtg.data import mimic as M
from mtg.pipeline import base_parser, setup

args = base_parser(__doc__).parse_args()
cfg, itemmap, work = setup(args)
con = M.connect(cfg["paths"]["mimic_root"], cfg["paths"]["note_root"])
out = work / "s1_discovery"
out.mkdir(exist_ok=True)
for name, df in M.discover_candidates(con).items():
    df.to_csv(out / f"{name}.csv", index=False)
    print(f"\n== {name} ==\n{df.head(40).to_string(index=False)}")
