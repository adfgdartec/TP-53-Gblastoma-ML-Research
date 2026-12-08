"""Part E2 (final mentor round, 7 December 2026): verify the registry.

1. every source file's SHA-256 equals the value recorded in the registry;
2. every entry equals the value at its JSON pointer in its source file (same type, same value);
3. independent recomputations of this task's headline numbers from the input CSVs:
   R2-only = R2 minus core for GBM frozen (AlphaMissense), driver memberships of TP53/EGFR/PDGFRA/IDH1,
   and the TP53 Neuron-state Wilcoxon p in CARE.
Writes reports/mentor_revision_2026-12-07/verification_results_2026-12-07.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-12-07"
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "2026-12-07"
TARGET = OUT / f"verification_results_{TAG}.json"


def resolve(value, pointer):
    for part in pointer.split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def main() -> int:
    if TARGET.exists():
        raise FileExistsError(TARGET)
    paper = json.loads((OUT / f"paper_ready_numbers_{TAG}.json").read_text())
    checks = []

    def check(name, passed, detail=None):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    for rel, digest in paper["provenance"]["source_sha256"].items():
        check("source_sha256_unchanged:" + rel, hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest)
    cache, fails = {}, []
    for row in paper["registry"]:
        src = row["source_file"]
        if src not in cache:
            cache[src] = json.loads((ROOT / src).read_text())
        try:
            obs = resolve(cache[src], row["source_key_path"])
            ok = type(obs) is type(row["value"]) and obs == row["value"]
        except (KeyError, IndexError, ValueError):
            ok = False
        if not ok:
            fails.append(row)
    check("registry_entries_match_sources", not fails, {"entries": len(paper["registry"]), "failed": len(fails), "first_failures": fails[:10]})

    import pandas as pd
    from scipy import stats
    m = pd.read_csv(ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv")
    s = m[(m.cohort == "GBM_frozen_1082") & (m.score == "AlphaMissense")]
    bio = json.loads((OUT / "biological_consequences_2026-12-07.json").read_text())
    r2only = int(((s.in_R2 == 1) & (s.in_core == 0)).sum())
    check("R2only_equals_R2_minus_core", r2only == int(s.in_R2.sum()) - int(s.in_core.sum()) == 268, r2only)
    a1 = pd.read_csv(OUT / "A1_driver_membership_2026-12-07.csv")
    d = a1[(a1.cohort == "GBM_frozen_1082") & (a1.score == "AlphaMissense") & (a1.list == "Bailey_cancer")].set_index("gene")
    check("A1_GBM_Bailey_drivers", sorted(d.index) == ["EGFR", "IDH1", "PDGFRA", "TP53"] and d["in_core"].to_dict() == {"EGFR": 0, "IDH1": 1, "PDGFRA": 0, "TP53": 0},
          d[["in_R1", "in_R2", "in_core", "in_R4"]].to_dict())
    check("A1_summary_consistent", bio["A1"]["summary"]["GBM_frozen_1082|AlphaMissense|Bailey_cancer"]["in_core"] == 1)
    care = pd.read_csv(OUT / "care_matched_linkage_corrected_2026-12-07.csv")
    row = care[(care.exposure.str.startswith("primary")) & (care.gene == "TP53") & (care.state == "Neuron")].iloc[0]
    import pyreadr
    D = ROOT / "data/external/care/annotations/GBM-CARE-WT-main/data"
    snv = pyreadr.read_r(D / "driver_snv_status_care_20250220.RDS")[None]
    mal = pyreadr.read_r(D / "malignant_meta_data_2025_01_08.RDS")[None]
    counts = mal.groupby(["ID", "State"]).size().unstack(fill_value=0)
    frac = counts.div(counts.sum(axis=1), axis=0)
    t1 = snv[snv.ID.str.endswith("T1")].set_index("ID")
    both = sorted(set(t1.index) & set(frac.index))
    e = t1.loc[both, "TP53"]
    p = stats.mannwhitneyu(frac.loc[both][e == 1]["Neuron"], frac.loc[both][e == 0]["Neuron"], alternative="two-sided").pvalue
    check("CARE_TP53_Neuron_p_recomputed", abs(p - row.p) < 1e-12, {"recomputed": p, "stored": row.p})
    payload = {"checks": checks, "pass_count": sum(c["passed"] for c in checks), "fail_count": sum(not c["passed"] for c in checks)}
    with TARGET.open("x") as stream:
        json.dump(payload, stream, indent=2, default=str)
        stream.write("\n")
    print(payload["pass_count"], "pass", payload["fail_count"], "fail")
    for c in checks:
        if not c["passed"]:
            print("FAIL", c["name"], str(c["detail"])[:300])
    return 0 if payload["fail_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
