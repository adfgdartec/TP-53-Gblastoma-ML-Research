"""E2 of reports/mentor_revision_2026-12-14/criteria_2026-12-14.md: rule by predictor table."""
from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-12-14"
MEM = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
RULES = ("R1", "R2", "R3", "R4")
PRED = {"AM": "AlphaMissense", "ESM1b": "ESM1b"}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); n = len(p); out = np.empty(n); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (n - i) * p[idx]); out[idx] = min(run, 1.0)
    return out


def mcnemar(a, b):
    b01 = int(((a == 1) & (b == 0)).sum()); b10 = int(((a == 0) & (b == 1)).sum())
    n = b01 + b10
    return b01, b10, (1.0 if n == 0 else float(binomtest(b01, n, 0.5).pvalue))


def main() -> int:
    mem = pd.read_csv(MEM)
    cells, tests, summ, jac = [], [], [], []
    for cohort in ("GBM_961", "LUAD_961", "SKCM_961"):
        d = {}
        for pk, pname in PRED.items():
            m = mem[(mem.cohort == cohort) & (mem.score == pname)].set_index("gene")
            for r in RULES:
                d[(r, pk)] = m[f"in_{r}"].astype(int)
        D = pd.DataFrame(d)
        keys = list(D.columns)
        for a, b in itertools.product(keys, keys):
            inter = int(((D[a] == 1) & (D[b] == 1)).sum()); uni = int(((D[a] == 1) | (D[b] == 1)).sum())
            jac.append({"cohort": cohort, "a": f"{a[0]}-{a[1]}", "b": f"{b[0]}-{b[1]}", "jaccard": round(inter / uni, 4) if uni else None})
        for r in ("R1", "R2"):
            pass
        for (r1, p1), (r2, p2) in itertools.product([("R1", "AM"), ("R2", "AM")], [("R1", "ESM1b"), ("R2", "ESM1b")]):
            pass
        # 2 x 2 cell counts for R1 and R2 x AM and ESM1b
        for r in ("R1", "R2"):
            for pk in PRED:
                cells.append({"cohort": cohort, "rule": r, "predictor": pk, "confirmed": int(D[(r, pk)].sum())})
        # tests
        t = []
        for pk in PRED:
            b01, b10, p = mcnemar(D[("R1", pk)], D[("R2", pk)]); t.append({"cohort": cohort, "test": f"rule R1 vs R2 within {pk}", "only_first": b01, "only_second": b10, "p_exact": p})
        for r in ("R1", "R2"):
            b01, b10, p = mcnemar(D[(r, "AM")], D[(r, "ESM1b")]); t.append({"cohort": cohort, "test": f"predictor AM vs ESM1b within {r}", "only_first": b01, "only_second": b10, "p_exact": p})
        hp = holm([x["p_exact"] for x in t])
        for x, h in zip(t, hp):
            x["p_holm"] = float(h)
        tests += t
        rule_disc = [int((D[(a, pk)] != D[(b, pk)]).sum()) for pk in PRED for a, b in itertools.combinations(RULES, 2)]
        pred_disc = [int((D[(r, "AM")] != D[(r, "ESM1b")]).sum()) for r in RULES]
        both_all = int((D.sum(axis=1) == 8).sum()); none = int((D.sum(axis=1) == 0).sum())
        summ.append({"cohort": cohort, "genes": len(D), "mean_genes_changing_with_rule_only": round(float(np.mean(rule_disc)), 2),
                     "mean_genes_changing_with_predictor_only": round(float(np.mean(pred_disc)), 2),
                     "genes_confirmed_in_all_8_cells": both_all, "genes_confirmed_in_no_cell": none,
                     "larger_source": "rule" if np.mean(rule_disc) > np.mean(pred_disc) else "predictor"})
    for name, rows in (("rule_by_predictor_cells", cells), ("rule_by_predictor_tests", tests), ("rule_by_predictor_summary", summ), ("rule_by_predictor_jaccard", jac)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}_2026-12-14.csv", index=False, mode="x")
    print(pd.DataFrame(cells).pivot_table(index=["cohort", "rule"], columns="predictor", values="confirmed").to_string())
    print(pd.DataFrame(tests).to_string()); print(pd.DataFrame(summ).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
