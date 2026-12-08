"""Part D of the final mentor round (7 December 2026): rule scoreboard.

Implements reports/mentor_revision_2026-12-07/rule_scoreboard_criteria_2026-12-07.md.
Reads existing artifacts only; outputs are never overwritten.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
OUT = R / "mentor_revision_2026-12-07"
SUFFIX = "_2026-12-07"
COLS = ("R1", "R2", "R3", "R4", "R2only")
SRC = {
    "membership": R / "mentor_revision_2026-11-23/rule_membership_2026-11-23.csv",
    "precision": R / "mentor_revision_2026-11-25/driver_precision_recall_2026-11-25.csv",
    "enrichment": R / "mentor_revision_2026-11-25/driver_enrichment_2026-11-25.csv",
    "percentiles": R / "mentor_revision_2026-11-25/random_rule_percentiles_2026-11-25.csv",
    "gate": R / "mentor_revision_2026-11-25/gate_genes_every_rule_2026-11-25.csv",
    "narrow": R / "mentor_revision_2026-11-25/narrow_gate_genes_2026-11-25.csv",
    "matched": R / "mentor_revision_2026-11-11/expression_matched_classification_2026-11-11.json",
    "noise": R / "mentor_revision_2026-11-23/panel_noise_floor_2026-11-23.json",
    "care": R / "mentor_revision_2026-11-26/care_matched_panels_2026-11-26.json",
    "stability": R / "mentor_revision_2026-11-25/set_stability_by_validator_2026-11-25.csv",
    "depmap": OUT / "depmap_dependency_2026-12-07.json",
    "care_link": OUT / "care_matched_linkage_corrected_2026-12-07.json",
    "bio": OUT / "biological_consequences_2026-12-07.json",
}
RULE_KEYS = {"R1": "R1_most_recurrent", "R2": "R2_highest_pathogenicity", "R3": "R3_lowest_pathogenicity", "R4": "R4_lowest_integer_position"}


def leader(values: dict, higher=True):
    v = {k: x for k, x in values.items() if isinstance(x, (int, float))}
    if not v:
        return None
    best = max(v.values()) if higher else min(v.values())
    return sorted(k for k, x in v.items() if x == best)


def ci_distinguishable(lead, cis: dict) -> str:
    if not lead or len(lead) > 1:
        return "no (tie)"
    L = lead[0]
    others = [c for k, c in cis.items() if k != L and c]
    return "yes" if cis.get(L) and all(cis[L][0] > c[1] for c in others) else "no (CIs overlap)"


def main() -> int:
    target = OUT / f"rule_scoreboard{SUFFIX}.json"
    csv_target = OUT / f"rule_scoreboard{SUFFIX}.csv"
    for p in (target, csv_target):
        if p.exists():
            raise FileExistsError(p)
    rows = []

    def add(cohort, score, criterion, values, distinguishable, source, higher=True, note=None):
        rows.append({"cohort": cohort, "score": score, "criterion": criterion, **{c: values.get(c) for c in COLS},
                     "highest": (None if "gate" in criterion and not any(values.values())
                                 else ";".join(leader(values, higher) or []) or None), "distinguishable": distinguishable,
                     "source": str(SRC[source].relative_to(ROOT)) if source in SRC else source, "note": note})

    m = pd.read_csv(SRC["membership"])
    m["in_R2only"] = ((m["in_R2"] == 1) & (m["in_core"] == 0)).astype(int)
    for cohort in ("GBM_frozen_1082", "GBM_961", "LUAD_961", "SKCM_961"):
        for score in ("AlphaMissense", "ESM1b"):
            s = m[(m.cohort == cohort) & (m.score == score)]
            add(cohort, score, "set size", {c: int(s[f"in_{c}"].sum()) for c in COLS}, "no test", "membership")
    pr = pd.read_csv(SRC["precision"])
    en = pd.read_csv(SRC["enrichment"])
    setmap = {"R1": "R1", "R2": "R2", "R3": "R3_core", "R4": "R4", "R2only": "R2only"}
    for (cohort, score, lst), g in pr.groupby(["cohort", "score", "driver_list"]):
        if lst == "Bailey_PANCAN":
            continue
        by = g.set_index("set")
        e = en[(en.cohort == cohort) & (en.score == score) & (en.driver_list == lst)].set_index("set")
        holm = {c: (float(e.loc[setmap[c], "p_holm"]) if setmap[c] in e.index else None) for c in COLS}
        dist = "yes" if any(v is not None and v < 0.05 for v in holm.values()) else "no (Holm p >= 0.05 for every enrichment test)"
        n = int(by["drivers_in_universe"].iloc[0])
        add(cohort, score, f"driver recall ({lst}; {n} drivers scored)", {c: float(by.loc[setmap[c], "recall"]) for c in COLS}, dist, "precision")
        add(cohort, score, f"driver precision ({lst})", {c: float(by.loc[setmap[c], "precision"]) for c in COLS}, dist, "precision")
        add(cohort, score, f"driver enrichment Holm p ({lst})", holm, dist, "enrichment", higher=False,
            note="enrichment tested for core and R2-only only")
    pc = pd.read_csv(SRC["percentiles"]).set_index(["cohort", "set"])
    for cohort in ("GBM_frozen_1082", "GBM_961", "LUAD_961", "SKCM_961"):
        add(cohort, "AlphaMissense", "precision percentile in random single-variant rule",
            {c: float(pc.loc[(cohort, setmap[c]), "precision_percentile"]) for c in COLS if (cohort, setmap[c]) in pc.index},
            "no test (percentile of 1,000 draws)", "percentiles")
        add(cohort, "AlphaMissense", "size percentile in random single-variant rule",
            {c: float(pc.loc[(cohort, setmap[c]), "size_percentile"]) for c in COLS if (cohort, setmap[c]) in pc.index},
            "no test (percentile of 1,000 draws)", "percentiles")
    gate = pd.read_csv(SRC["gate"])
    expected = {"TP53": 1, "IDH1": 1, "EGFR": 0, "RPRM": 0}
    for score in ("AlphaMissense", "ESM1b"):
        gg = gate[(gate.cohort == "GBM_frozen_1082") & (gate.score == score)].set_index("gene")
        passes = {c: int(all(int(gg.loc[g, c]) == v for g, v in expected.items())) for c in ("R1", "R2", "R3", "R4")}
        detail = {c: ";".join(f"{g}={'yes' if int(gg.loc[g, c]) else 'no'}" for g in expected) for c in ("R1", "R2", "R3", "R4")}
        add("GBM_frozen_1082", score, "original four-gene gate passes (1 = all four expectations hold)", passes, "no test", "gate",
            note=json.dumps(detail))
    nar = pd.read_csv(SRC["narrow"])
    add("GBM_frozen_1082", "AlphaMissense", "narrow-range gate passes (IDH1 + 4 negatives)",
        {c: int(nar[c].eq(nar["expected"]).all()) for c in ("R1", "R2", "R3", "R4")}, "no test", "narrow")
    mt = json.loads(SRC["matched"].read_text())["B6_designs"]["primary"]["rules"]
    nf = json.loads(SRC["noise"].read_text())["E4_matched_noise_floor"]["comparison_with_2026_11_11"]
    gaps = {c: mt[k]["paired_diff_mean"] for c, k in RULE_KEYS.items()}
    cis = {c: mt[k]["paired_diff_ci95_bootstrap"] for c, k in RULE_KEYS.items()}
    add("GBM_frozen_1082 (model-eligible, Neftel)", "AlphaMissense", "Neftel 120-gene matched gap (macro-F1)", gaps,
        ci_distinguishable(leader(gaps), cis), "matched",
        note=json.dumps({"ci95": cis, "exceeds_matched_noise_p95": {c: nf[k]["exceeds_p95"] for c, k in RULE_KEYS.items()},
                         "R3_equals_R6": True}))
    care = json.loads(SRC["care"].read_text())
    add("CARE", "AlphaMissense", "CARE 120-gene raw macro-F1", {c: care["means"][c] for c in ("R1", "R2", "R3", "R4")},
        "no test (raw means)", "care")
    cg = {c: care["matched"][c]["mean_paired_difference"] for c in ("R1", "R2", "R3", "R4")}
    ccis = {c: care["matched"][c]["ci95"] for c in ("R1", "R2", "R3", "R4")}
    add("CARE", "AlphaMissense", "CARE 120-gene matched gap (macro-F1)", cg, ci_distinguishable(leader(cg), ccis), "care",
        note=json.dumps({"ci95": ccis, "caliper_violations": care["caliper_violations"]}))
    st = pd.read_csv(SRC["stability"]).set_index(["cohort", "set"])
    for cohort in ("GBM_frozen_1082", "GBM_961", "LUAD_961", "SKCM_961"):
        add(cohort, "AM vs ESM1b", "validator Jaccard", {c: float(st.loc[(cohort, setmap[c]), "jaccard"]) for c in COLS}, "no test", "stability")
    dep = json.loads(SRC["depmap"].read_text())
    add("GBM_frozen_1082", "AlphaMissense", "DepMap dependency enrichment", {}, dep["status"] if dep["status"] != "DONE" else "see source",
        "depmap", note=dep.get("reason"))
    cl = json.loads(SRC["care_link"].read_text())
    add("CARE", "panel genes", "CARE state-linked genes (FDR < 0.10)", {}, "NOT_COMPUTED (no core gene in CARE panel)", "care_link",
        note=json.dumps({"state_linked": cl["state_linked_fdr_0.10"], "tier": cl["tier_comparison"]}))
    bio = json.loads(SRC["bio"].read_text())
    for score in ("AlphaMissense", "ESM1b"):
        a2 = bio["A2"][f"scGPT|{score}"]["by_k"]
        for k in ("10", "20"):
            conf = a2[k]["confirmed"]
            add("GBM_frozen_1082", score, f"top-{k} scored scGPT candidates confirmed", {"R1": conf["R1"], "R2": conf["R2"], "R3": conf["core"], "R4": conf["R4"], "R2only": conf["R2only"]},
                "no test", "bio")
        comp = bio["A3"]["results"][score]
        add("GBM_frozen_1082", score, "most common Neftel state (dominant mean expression)",
            {c: None for c in COLS}, f"core vs R2-only chi-square p = {comp['chi_square_core_vs_R2only']['p']:.4f}", "bio",
            note=json.dumps({"R1": comp["most_common_by_set"]["R1"], "R2": comp["most_common_by_set"]["R2"], "R3": comp["most_common_by_set"]["core"],
                             "R4": comp["most_common_by_set"]["R4"], "R2only": comp["most_common_by_set"]["R2only"]}))
        a5 = bio["A5"][score]
        add("GBM_frozen_1082", score, "Hallmark terms at FDR < 0.05", {"R1": len(a5["R1"]["significant_fdr_0.05"]), "R2": len(a5["R2"]["significant_fdr_0.05"]),
            "R3": len(a5["core"]["significant_fdr_0.05"]), "R4": len(a5["R4"]["significant_fdr_0.05"]), "R2only": len(a5["R2only"]["significant_fdr_0.05"])},
            "BH within set", "bio", note=json.dumps({c: a5[c]["significant_fdr_0.05"] for c in ("R1", "R2", "core", "R4", "R2only")}))
    pd.DataFrame(rows).to_csv(csv_target, index=False, mode="x")
    payload = {"generated_utc": datetime.now(timezone.utc).isoformat(),
               "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "criteria": "reports/mentor_revision_2026-12-07/rule_scoreboard_criteria_2026-12-07.md",
               "sources": {k: str(v.relative_to(ROOT)) for k, v in SRC.items()}, "rows": rows}
    with target.open("x") as s:
        json.dump(payload, s, indent=2, sort_keys=True, default=str)
        s.write("\n")
    for r in rows:
        if r["cohort"].startswith("GBM_frozen") or r["cohort"].startswith("CARE") or "Neftel" in r["cohort"]:
            print(r["score"], "|", r["criterion"], "|", {c: r[c] for c in COLS}, "| hi:", r["highest"], "|", r["distinguishable"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
