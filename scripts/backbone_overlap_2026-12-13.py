#!/usr/bin/env python3
"""How much do scGPT and Geneformer agree on which genes they nominate? (13 Dec 2026)

Reads the stored rankings in reports/cpu-run/audit/backbone_comparison.json (scGPT: 91 genes x
4 states; Geneformer: the genes it ranked x 4 states).  Only genes ranked by BOTH backbones are
compared, so the universe is printed with every result.

Per state and pooled: top-k overlap (k = 5, 10), Jaccard, hypergeometric upper-tail p for
the overlap (null: two random k-lists from the shared universe), and Spearman / Kendall rank
correlation over the shared genes.  No model is run.

Outputs (never overwritten): reports/mentor_revision_2026-12-13/backbone_overlap_2026-12-13.csv
Usage, from the repository root:  python3 scripts/backbone_overlap_2026-12-13.py
"""
import argparse
import csv
import json
import os
import sys
from math import comb

from scipy.stats import kendalltau, spearmanr

STATES = ["AC", "MES", "NPC", "OPC"]


def hyper_upper(n_univ, k1, k2, overlap):
    tot = comb(n_univ, k2)
    return sum(comb(k1, i) * comb(n_univ - k1, k2 - i) for i in range(overlap, min(k1, k2) + 1)) / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="reports/cpu-run/audit/backbone_comparison.json")
    ap.add_argument("--out", default="reports/mentor_revision_2026-12-13/backbone_overlap_2026-12-13.csv")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d = json.load(open(a.json))
    scg = d["scgpt_reference"]["rankings"]
    gf = d["geneformer"]["classification_and_ranking"]["rankings"]

    def by_state(rows):
        out = {s: {} for s in STATES}
        for r in rows:
            out[r["state"]][r["gene"]] = r["rank"]
        return out
    S, G = by_state(scg), by_state(gf)
    rows = []
    for state in STATES:
        shared = sorted(set(S[state]) & set(G[state]))
        n = len(shared)
        # re-rank inside the shared universe so ranks are comparable
        rs = {g: i + 1 for i, g in enumerate(sorted(shared, key=lambda g: S[state][g]))}
        rg = {g: i + 1 for i, g in enumerate(sorted(shared, key=lambda g: G[state][g]))}
        rho = spearmanr([rs[g] for g in shared], [rg[g] for g in shared])
        tau = kendalltau([rs[g] for g in shared], [rg[g] for g in shared])
        for k in (5, 10):
            if n < k:
                continue
            ts = {g for g in shared if rs[g] <= k}
            tg = {g for g in shared if rg[g] <= k}
            ov = len(ts & tg)
            rows.append({"state": state, "universe_shared_genes": n, "k": k, "overlap": ov,
                         "jaccard": round(ov / len(ts | tg), 4),
                         "expected_overlap": round(k * k / n, 3),
                         "p_hypergeom_upper": round(hyper_upper(n, k, k, ov), 4),
                         "spearman_rho": round(float(rho.statistic), 4), "spearman_p": round(float(rho.pvalue), 4),
                         "kendall_tau": round(float(tau.statistic), 4), "kendall_p": round(float(tau.pvalue), 4),
                         "shared_overlap_genes": ";".join(sorted(ts & tg))})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["state"], "k", r["k"], "universe", r["universe_shared_genes"], "overlap", r["overlap"],
              "expected", r["expected_overlap"], "p", r["p_hypergeom_upper"], "rho", r["spearman_rho"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
