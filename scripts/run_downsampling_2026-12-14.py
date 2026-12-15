"""E3 of reports/mentor_revision_2026-12-14/criteria_2026-12-14.md: patient downsampling.
Usage: python scripts/run_downsampling_2026-12-14.py GBM|LUAD|SKCM
"""
from __future__ import annotations
import csv, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import run_pi_revision_analyses as engine  # noqa: E402
from scripts.run_reviewer_revision import PATHS, parse_position  # noqa: E402

OUT = ROOT / "reports/mentor_revision_2026-12-14"
MEM = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
THR = 0.564
FRACTIONS = (0.25, 0.50, 0.75)
DRAWS = 200
R = engine.RULES[:4]
SHORT = dict(zip(R, ("R1", "R2", "R3", "R4")))


def read_patient_variants(cohort: str, genes: set[str], am: dict):
    rows = []
    path = PATHS[cohort]
    with path.open(newline="", encoding="utf-8", errors="replace") as s:
        reader = csv.DictReader(s) if cohort == "GBM" else csv.DictReader((l for l in s if not l.startswith("#")), delimiter="\t")
        for r in reader:
            if cohort == "GBM":
                if r.get("alteration_type") != "missense":
                    continue
                gene = (r.get("gene_symbol") or "").upper(); pat = (r.get("patient_id") or "")
            else:
                if r.get("Variant_Classification") != "Missense_Mutation":
                    continue
                gene = (r.get("Hugo_Symbol") or "").upper(); pat = (r.get("Tumor_Sample_Barcode") or "")[:12]
            if gene not in genes:
                continue
            v = engine.short_variant(r.get("HGVSp_Short") or "")
            if not v or gene not in am or v not in am[gene]:
                continue
            pos = parse_position(r.get("Protein_position") or "", v)
            rows.append((pat, gene, v, int(pos) if pos is not None else int(v[1:-1])))
    return rows


def sets_from(df: pd.DataFrame, score: dict):
    """df: columns gene, variant, position, n (patient count). Returns dict rule -> set(genes), and gene list."""
    sets = {k: set() for k in SHORT.values()}
    for gene, g in df.groupby("gene", sort=False):
        variants = [{"variant": v, "position": p, "patient_count": n, "score": score[(gene, v)]}
                    for v, p, n in zip(g.variant.values, g.position.values, g.n.values)]
        st = engine.choose_status(variants, THR)
        for rule in R:
            if st[rule]:
                sets[SHORT[rule]].add(gene)
    return sets, set(df.gene.unique())


def main() -> int:
    cohort = sys.argv[1]
    mem = pd.read_csv(MEM)
    genes = set(mem[(mem.cohort == "GBM_961") & (mem.score == "AlphaMissense")].gene)
    am, _, _ = engine.load_am_by_gene(genes)
    rows = read_patient_variants(cohort, genes, am)
    df = pd.DataFrame(rows, columns=["patient", "gene", "variant", "position"])
    score = {(g, v): am[g][v] for g, v in set(zip(df.gene, df.variant))}
    patients = np.array(sorted(df.patient.unique()))
    codes = {p: i for i, p in enumerate(patients)}
    df["pc"] = df.patient.map(codes).astype(int)
    full_cnt = df.groupby(["gene", "variant", "position"]).size().rename("n").reset_index()
    full_sets, full_genes = sets_from(full_cnt, score)
    full = {k: len(v) for k, v in full_sets.items()}
    ss = np.random.SeedSequence(1729)
    children = ss.spawn(len(FRACTIONS) * DRAWS)
    out_rows = []
    t0 = time.time()
    for fi, frac in enumerate(FRACTIONS):
        take = int(round(frac * len(patients)))
        for d in range(DRAWS):
            rng = np.random.default_rng(children[fi * DRAWS + d])
            chosen = rng.choice(len(patients), size=take, replace=False)
            sub = df[np.isin(df.pc.values, chosen)]
            cnt = sub.groupby(["gene", "variant", "position"]).size().rename("n").reset_index()
            sets, present = sets_from(cnt, score)
            core_full_present = full_sets["R3"] & present
            retention = len(sets["R3"] & full_sets["R3"]) / len(full_sets["R3"]) if full_sets["R3"] else np.nan
            retention_cond = (len(sets["R3"] & core_full_present) / len(core_full_present)) if core_full_present else np.nan
            precision = (len(sets["R3"] & full_sets["R3"]) / len(sets["R3"])) if sets["R3"] else np.nan
            out_rows.append({"cohort": cohort, "fraction": frac, "draw": d, "patients": take, "genes_with_variant": len(present),
                             **{f"n_{k}": len(v) for k, v in sets.items()},
                             "fold_R2_over_R3": (len(sets["R2"]) / len(sets["R3"])) if sets["R3"] else np.nan,
                             "core_retention_conditional": retention_cond, "core_retention_of_full": retention,
                             "core_precision_posthoc": precision})
    res = pd.DataFrame(out_rows)
    res.to_csv(OUT / f"downsampling_draws_{cohort}_2026-12-14.csv", index=False, mode="x")
    agg = res.groupby("fraction").agg(
        patients=("patients", "first"), genes_with_variant=("genes_with_variant", "mean"),
        n_R1=("n_R1", "mean"), n_R2=("n_R2", "mean"), n_R3=("n_R3", "mean"), n_R4=("n_R4", "mean"),
        fold_mean=("fold_R2_over_R3", "mean"), fold_lo=("fold_R2_over_R3", lambda x: np.nanpercentile(x, 2.5)),
        fold_hi=("fold_R2_over_R3", lambda x: np.nanpercentile(x, 97.5)),
        retention_mean=("core_retention_conditional", "mean"),
        retention_lo=("core_retention_conditional", lambda x: np.nanpercentile(x, 2.5)),
        retention_hi=("core_retention_conditional", lambda x: np.nanpercentile(x, 97.5)),
        core_precision_mean=("core_precision_posthoc", "mean"),
        core_precision_lo=("core_precision_posthoc", lambda x: np.nanpercentile(x, 2.5)),
        core_precision_hi=("core_precision_posthoc", lambda x: np.nanpercentile(x, 97.5))).reset_index()
    full_row = {"fraction": 1.0, "patients": len(patients), "genes_with_variant": len(full_genes),
                **{f"n_{k}": v for k, v in full.items()}, "fold_mean": full["R2"] / full["R3"], "retention_mean": 1.0, "core_precision_mean": 1.0}
    agg = pd.concat([agg, pd.DataFrame([full_row])], ignore_index=True); agg.insert(0, "cohort", cohort)
    agg.to_csv(OUT / f"downsampling_summary_{cohort}_2026-12-14.csv", index=False, mode="x")
    print(agg.round(3).to_string()); print("seconds", round(time.time() - t0, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
