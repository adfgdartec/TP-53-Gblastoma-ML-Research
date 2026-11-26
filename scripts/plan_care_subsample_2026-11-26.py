"""Part F step 1 (2026-11-26): fixed CARE cell subsample and patient split, written
before any CARE expression value is read for scoring. Uses only the cell metadata.

Cells: CARE malignant cells whose State is AC, MES, NPC or OPC (132,493 cells, the set
used by the 2026-09-22 CARE label check). Patient = ID with the timepoint removed (P3T2 -> P3).
Split: patients shuffled with random.Random(1729) and cut 15:6:6 (the Neftel ratio).
Subsample: 6,576 cells (the Neftel malignant-cell count), allocated as evenly as possible
across patients (water-filling: each patient gets an equal share, capped at its cell count,
the remainder re-shared), cells within a patient drawn with random.Random(1729).
"""
import csv, hashlib, json, random, re, datetime, subprocess
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/external/care/converted/malignant_meta.csv"
OUT = ROOT / "reports/mentor_revision_2026-11-26"; OUT.mkdir(parents=True, exist_ok=True)
SPLIT = ROOT / "splits/care_patient_splits_2026-11-26.json"
STATES = {"AC", "MES", "NPC", "OPC"}; N_TARGET = 6576; SEED = 1729
rows = [r for r in csv.DictReader(META.open()) if r["State"] in STATES]
assert len(rows) == 132493, len(rows)
patient_of = lambda r: re.sub(r"T\d+$", "", r["ID"])
by_patient = defaultdict(list)
for r in rows: by_patient[patient_of(r)].append(r["cell"])
patients = sorted(by_patient)
order = patients[:]; random.Random(SEED).shuffle(order)
n = len(order); n_train = round(n * 15 / 27); n_val = round(n * 6 / 27)
split = {"train": sorted(order[:n_train]), "validation": sorted(order[n_train:n_train + n_val]), "test": sorted(order[n_train + n_val:])}
# water-filling allocation
alloc = {p: 0 for p in patients}; remaining = N_TARGET; open_p = set(patients)
while remaining > 0 and open_p:
    share = max(1, remaining // len(open_p))
    for p in sorted(open_p):
        take = min(share, len(by_patient[p]) - alloc[p], remaining)
        alloc[p] += take; remaining -= take
        if alloc[p] == len(by_patient[p]): open_p.discard(p)
        if remaining == 0: break
rng = random.Random(SEED); chosen = []
for p in patients:
    chosen += rng.sample(sorted(by_patient[p]), alloc[p])
assert len(chosen) == N_TARGET and len(set(chosen)) == N_TARGET
state_of = {r["cell"]: r["State"] for r in rows}
cell_patient = {}
for p in patients:
    for cell in by_patient[p]: cell_patient[cell] = p
summary = {}
for part, ps in split.items():
    cells = [c for c in chosen if cell_patient[c] in set(ps)]
    st = defaultdict(int)
    for c in cells: st[state_of[c]] += 1
    summary[part] = {"patients": len(ps), "cells": len(cells), "states": dict(sorted(st.items()))}
SPLIT.write_text(json.dumps({"folds": [split]}, indent=1))
(OUT / "care_subsample_cells_2026-11-26.txt").write_text("\n".join(sorted(chosen)) + "\n")
plan = {"script": "scripts/plan_care_subsample_2026-11-26.py", "seed": SEED, "n_cells": N_TARGET,
        "eligible_cells": len(rows), "n_patients": n, "split_file": str(SPLIT.relative_to(ROOT)),
        "split_sizes": {k: len(v) for k, v in split.items()}, "subsample_summary": summary,
        "cells_per_patient": alloc, "metadata_sha256": hashlib.sha256(META.read_bytes()).hexdigest(),
        "cell_list_sha256": hashlib.sha256((OUT / "care_subsample_cells_2026-11-26.txt").read_bytes()).hexdigest(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        "generated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"}
(OUT / "care_subsample_plan_2026-11-26.json").write_text(json.dumps(plan, indent=1))
print(json.dumps({k: plan[k] for k in ("n_patients", "split_sizes", "subsample_summary")}, indent=1))
