"""E1 of reports/mentor_revision_2026-12-14/criteria_2026-12-14.md: background expectation of rule confirmation.

Inputs: data/external/alphamissense_hg19/subset_frozen1082_2026-12-14.tsv (rows of AlphaMissense_hg19.tsv.gz for the
1,082 frozen genes; columns gene, uniprot, chrom, pos, ref, alt, protein_variant, score), rule_membership_2026-11-23.csv,
and the Silent SNP rows of the cohort MAF files. Writes new files only (opened with mode "x").
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-12-14"
SUB = ROOT / "data/external/alphamissense_hg19/subset_frozen1082_2026-12-14.tsv"
MEM = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
MAFS = {"GBM": ROOT / "data/external/cbioportal_gbm/data_mutations.txt",
        "LUAD": ROOT / "data/external/cbioportal/luad_tcga_pan_can_atlas_2018/data_mutations.txt",
        "SKCM": ROOT / "data/external/cbioportal/skcm_tcga_pan_can_atlas_2018/data_mutations.txt"}
COHORTS = {"GBM_961": "GBM", "GBM_frozen_1082": "GBM", "LUAD_961": "LUAD", "SKCM_961": "SKCM"}
THR = 0.564
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
CLASSES = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]


def cls(ref: str, alt: str):
    if ref not in COMP or alt not in COMP or ref == alt:
        return None
    if ref in "AG":
        ref, alt = COMP[ref], COMP[alt]
    return f"{ref}>{alt}"


def silent_weights(path: Path) -> dict:
    counts = {c: 0 for c in CLASSES}
    with path.open(newline="", encoding="utf-8", errors="replace") as s:
        rows = csv.DictReader((l for l in s if not l.startswith("#")), delimiter="\t")
        for r in rows:
            if r.get("Variant_Classification") != "Silent" or r.get("Variant_Type") != "SNP":
                continue
            ref = r["Reference_Allele"]; alt = r["Tumor_Seq_Allele2"]
            if alt == ref:
                alt = r["Tumor_Seq_Allele1"]
            c = cls(ref, alt)
            if c:
                counts[c] += 1
    return counts


def poibin(p: np.ndarray) -> np.ndarray:
    pmf = np.zeros(len(p) + 1); pmf[0] = 1.0
    for i, x in enumerate(p):
        pmf[1:i + 2] = pmf[1:i + 2] * (1 - x) + pmf[0:i + 1] * x
        pmf[0] *= (1 - x)
    return pmf


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p); ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n); out[order] = np.minimum(q, 1.0)
    return out


def main() -> int:
    ev = pd.read_csv(SUB, sep="\t", header=None, names=["gene", "uniprot", "chrom", "pos", "ref", "alt", "pv", "score"])
    ev["cls"] = [cls(a, b) for a, b in zip(ev.ref, ev.alt)]
    n_all = len(ev)
    ev = ev[ev.cls.notna()].copy()
    ev["dam"] = (ev.score >= THR).astype(float)
    weights = {}
    for name, path in MAFS.items():
        cnt = silent_weights(path)
        weights[name] = {"silent_counts": cnt, "w": {c: cnt[c] + 1 for c in CLASSES}}
    mem = pd.read_csv(MEM)
    mem = mem[mem.score == "AlphaMissense"]
    g = ev.groupby("gene")
    base = pd.DataFrame({"n_events": g.size(), "p_u": g.dam.mean()})
    for name in MAFS:
        w = ev.cls.map(weights[name]["w"]).astype(float)
        ev[f"w_{name}"] = w
        num = (ev.dam * w).groupby(ev.gene).sum(); den = w.groupby(ev.gene).sum()
        base[f"p_s_{name}"] = num / den
    prob_rows, exp_rows, surv_rows = [], [], []
    dropped = {}
    for cohort, spec in COHORTS.items():
        m = mem[mem.cohort == cohort].set_index("gene")
        d_all = m.join(base, how="left")
        missing = d_all.index[d_all.p_u.isna()].tolist()
        dropped[cohort] = {"n_dropped": len(missing), "genes": missing,
                           "observed_full_universe": {r: int(d_all[f"in_{r}"].sum()) for r in ("R1", "R2", "R3", "R4")}}
        d = d_all[d_all.p_u.notna()]
        k = d.n_variants.values.astype(int)
        for weighting, p in (("uniform", d.p_u.values), ("spectrum", d[f"p_s_{spec}"].values)):
            P = {"R1": p, "R4": p, "R2": 1 - (1 - p) ** k, "R3": p ** k}
            obs = {"R1": d.in_R1.values.astype(int), "R2": d.in_R2.values.astype(int),
                   "R3": d.in_R3.values.astype(int), "R4": d.in_R4.values.astype(int)}
            E = {}
            for rule in ("R1", "R2", "R3", "R4"):
                pmf = poibin(P[rule]); cdf = np.cumsum(pmf)
                o = int(obs[rule].sum()); E[rule] = float(P[rule].sum())
                lo = int(np.searchsorted(cdf, 0.025)); hi = int(np.searchsorted(cdf, 0.975))
                exp_rows.append({"cohort": cohort, "weighting": weighting, "rule": rule, "observed": o,
                                 "expected_background": round(E[rule], 3), "null_lo_2.5": lo, "null_hi_97.5": hi,
                                 "excess": round(o - E[rule], 3), "p_upper": float(pmf[o:].sum()),
                                 "n_genes": len(d)})
                conf = obs[rule] == 1
                pg = P[rule][conf]; q = bh(pg)
                surv_rows.append({"cohort": cohort, "weighting": weighting, "rule": rule, "n_confirmed": int(conf.sum()),
                                  "n_chance_p_lt_0.05": int((pg < 0.05).sum()),
                                  "n_surviving_BH_q_lt_0.10": int((q < 0.10).sum()),
                                  "genes_surviving": ";".join(d.index[conf][q < 0.10]) if rule == "R3" else ""})
            exp_rows.append({"cohort": cohort, "weighting": weighting, "rule": "fold_R2_over_R3",
                             "observed": round(obs["R2"].sum() / obs["R3"].sum(), 3),
                             "expected_background": round(E["R2"] / E["R3"], 3), "n_genes": len(d)})
            for gi, gene in enumerate(d.index):
                prob_rows.append({"cohort": cohort, "weighting": weighting, "gene": gene, "k": int(k[gi]),
                                  "n_events": int(d.n_events.iloc[gi]), "p_damaging": round(float(p[gi]), 5),
                                  **{f"chance_{r}": round(float(P[r][gi]), 5) for r in ("R1", "R2", "R3", "R4")},
                                  **{f"in_{r}": int(obs[r][gi]) for r in ("R1", "R2", "R3", "R4")}})
    for name, rows in (("background_expectation", exp_rows), ("background_survivors", surv_rows), ("background_gene_probs", prob_rows)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}_2026-12-14.csv", index=False, mode="x")
    meta = {"hg19_subset_rows": n_all, "rows_used_after_class_filter": len(ev), "genes": int(ev.gene.nunique()),
            "threshold": THR, "spectrum": weights,
            "class_note": "six pyrimidine-collapsed classes; weight = silent SNP count in the cohort MAF + 1",
            "overall_damaging_share_uniform": float(ev.dam.mean()), "genes_without_hg19_rows_dropped_from_both_observed_and_expected": dropped}
    with (OUT / "background_meta_2026-12-14.json").open("x") as s:
        json.dump(meta, s, indent=2)
    print(pd.DataFrame(exp_rows).to_string())
    print(pd.DataFrame(surv_rows).drop(columns="genes_surviving").to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
