#!/usr/bin/env python3
"""Do dNdScv-selected genes concentrate in the core or R2-only sets? (13 Dec 2026)

Criteria are in reports/mentor_revision_2026-12-13/criteria_2026-12-13.md and must be
committed BEFORE this script is run.

For each cohort and score (AlphaMissense, ESM1b), a one-sided Fisher exact test (hypergeometric
upper tail) compares the share of dNdScv-selected genes (qglobal_cv < 0.1) in the core and
in the R2-only genes against the genes in neither set.  Holm correction across all tests.
Only genes present in the dNdScv table are counted.

Outputs (never overwritten): reports/mentor_revision_2026-12-13/dndscv_set_enrichment_2026-12-13.csv
Usage, from the repository root:  python3 scripts/dndscv_set_enrichment_2026-12-13.py
"""
import argparse
import csv
import os
import sys
from math import comb

COHORTS = {  # membership cohort -> dNdScv cohort file
    "GBM_frozen_1082": "GBM", "GBM_961": "GBM", "LUAD_961": "LUAD", "SKCM_961": "SKCM",
}
Q = 0.1


def fisher_upper(a, n1, b, n2):
    k, n = a + b, n1 + n2
    return sum(comb(k, i) * comb(n - k, n1 - i) for i in range(a, min(k, n1) + 1)) / comb(n, n1)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        out[i] = min(1.0, running)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--membership", default="reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv")
    ap.add_argument("--dndscv-dir", default="reports/mentor_revision_2026-12-12")
    ap.add_argument("--out", default="reports/mentor_revision_2026-12-13/dndscv_set_enrichment_2026-12-13.csv")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    sel = {}
    for c in set(COHORTS.values()):
        path = os.path.join(a.dndscv_dir, f"dndscv_sel_cv_{c}_2026-12-12.csv")
        with open(path, newline="") as fh:
            sel[c] = {r["gene_name"]: r["qglobal_cv"] for r in csv.DictReader(fh)}

    members = {}
    with open(a.membership, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["cohort"] in COHORTS and r["score"] in ("AlphaMissense", "ESM1b"):
                members.setdefault((r["cohort"], r["score"]), []).append(r)

    rows = []
    for (cohort, score), recs in sorted(members.items()):
        table = sel[COHORTS[cohort]]
        def tier(r):
            return "core" if r["in_core"] == "1" else ("R2only" if r["in_R2"] == "1" else "neither")
        groups = {"core": set(), "R2only": set(), "neither": set()}
        for r in recs:
            if r["gene"] in table:
                groups[tier(r)].add(r["gene"])
        def selected(g):
            q = table[g]
            return q not in ("NA", "") and float(q) < Q
        sig = {k: sorted(g for g in v if selected(g)) for k, v in groups.items()}
        for name in ("core", "R2only"):
            a_, n1 = len(sig[name]), len(groups[name])
            b_, n2 = len(sig["neither"]), len(groups["neither"])
            rows.append({"cohort": cohort, "score": score, "set": name, "n_genes": n1,
                         "n_selected": a_, "neither_n": n2, "neither_selected": b_,
                         "p_one_sided": fisher_upper(a_, n1, b_, n2),
                         "selected_genes": ";".join(sig[name]),
                         "neither_selected_genes": ";".join(sig["neither"])})
    for r, h in zip(rows, holm([r["p_one_sided"] for r in rows])):
        r["p_holm"] = h
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f'{r["cohort"]:16s} {r["score"]:14s} {r["set"]:7s} {r["n_selected"]}/{r["n_genes"]} vs '
              f'{r["neither_selected"]}/{r["neither_n"]} p={r["p_one_sided"]:.3f} holm={r["p_holm"]:.3f} {r["selected_genes"]}')
    print("wrote", a.out)


if __name__ == "__main__":
    main()
