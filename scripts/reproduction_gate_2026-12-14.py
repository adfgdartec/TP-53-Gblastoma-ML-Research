"""Part 0 reproduction gate for the MedWM review revision of 14 December 2026.

Reruns scripts/reproduction_gate_2026-11-23.py with its output directory and
suffix redirected to reports/mentor_revision_2026-12-14/ and _2026-12-14, then
checks four driver memberships in rule_membership_2026-11-23.csv
(GBM_frozen_1082, AlphaMissense). Existing files are never overwritten.
Usage: python scripts/reproduction_gate_2026-12-14.py [--label start|end]
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-12-14"
SUFFIX = "_2026-12-14"
MEMBERSHIP = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"

EXPECTED = {
    # gene: (in_R1, in_R2, in_R3, in_R4, in_core)
    "TP53": (1, 1, 0, 1, 0),
    "EGFR": (1, 1, 0, 0, 0),
    "PDGFRA": (1, 1, 0, 0, 0),
    "IDH1": (1, 1, 1, 1, 1),
}


def main() -> int:
    spec = importlib.util.spec_from_file_location("gate_2026_11_23", ROOT / "scripts/reproduction_gate_2026-11-23.py")
    gate = importlib.util.module_from_spec(spec)
    sys.modules["gate_2026_11_23"] = gate
    spec.loader.exec_module(gate)
    gate.OUT = OUT
    gate.SUFFIX = SUFFIX
    code = gate.main()
    label = "end" if "--label" in sys.argv and sys.argv[sys.argv.index("--label") + 1] == "end" else "start"
    tag = "" if label == "start" else "_end"
    target = OUT / f"reproduction_gate{tag}{SUFFIX}.json"
    payload = json.loads(target.read_text())
    rows = {}
    with MEMBERSHIP.open() as stream:
        for row in csv.DictReader(stream):
            if row["cohort"] == "GBM_frozen_1082" and row["score"] == "AlphaMissense" and row["gene"] in EXPECTED:
                rows[row["gene"]] = tuple(int(row[k]) for k in ("in_R1", "in_R2", "in_R3", "in_R4", "in_core"))
    driver_checks = [{"name": f"driver_membership/{g}", "observed": list(rows.get(g, ())), "expected": list(e),
                      "passed": rows.get(g) == e} for g, e in EXPECTED.items()]
    side = OUT / f"reproduction_gate_drivers{tag}{SUFFIX}.json"
    with side.open("x") as stream:
        json.dump({"source": str(MEMBERSHIP.relative_to(ROOT)), "checks": driver_checks,
                   "status": "PASS" if all(c["passed"] for c in driver_checks) else "FAIL"}, stream, indent=2)
        stream.write("\n")
    for c in driver_checks:
        print(("PASS " if c["passed"] else "FAIL ") + c["name"])
    return code if all(c["passed"] for c in driver_checks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
