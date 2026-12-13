#!/usr/bin/env python3
"""Mutation-linkage feasibility for the core and R2-only gene sets (13 Dec 2026).

Question: in each public cohort, how many tumors carry a non-silent coding mutation in the
core (R3) genes and in the R2-only genes, and how many individual genes are mutated often
enough to test against a cell-state score?  No expression or state score is read here.

Cohorts:
  TCGA_GBM        cBioPortal PanCancer Atlas data_mutations.txt, one tumor per patient
                  (primary 01, else 02, else 06), same rule as scripts/run_dndscv_2026-12-12.R
  CGGA_GBM_IDHwt_primary           CGGA WEseq_286, Histology GBM, IDH wildtype, PRS_type Primary
  CGGA_GBM_IDHwt_primary_recurrent same, Primary or Recurrent (rGBM)
CGGA WEseq_286 holds one variant class per gene per sample (no position, no protein change).
A gene counts as mutated in a sample when the class is not empty and not synonymous.

Gene sets come from reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv:
cohort GBM_frozen_1082, score AlphaMissense; core = in_core == 1; R2-only = in_R2 == 1 and
in_core == 0; neither = every other gene in the list.

Outputs (never overwritten) in reports/mentor_revision_2026-12-13/.
Usage, from the repository root:  python3 scripts/mutation_feasibility_2026-12-13.py
"""
import argparse
import csv
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict

SILENT = {"", "synonymous_variant", "Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank",
          "RNA", "IGR", "Splice_Region"}
SUFFIX = "_2026-12-13"


def new_file(out_dir, name):
    path = os.path.join(out_dir, name)
    if os.path.exists(path):
        sys.exit(f"refusing to overwrite {path}")
    return path


def load_sets(path, cohort="GBM_frozen_1082", score="AlphaMissense"):
    core, r2, allg = set(), set(), set()
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["cohort"] != cohort or r["score"] != score:
                continue
            allg.add(r["gene"])
            if r["in_core"] == "1":
                core.add(r["gene"])
            elif r["in_R2"] == "1":
                r2.add(r["gene"])
    return {"core": core, "R2only": r2, "neither": allg - core - r2}


def tcga_mutated(path):
    """sample -> set(genes) with a non-silent mutation; one tumor per patient."""
    per = defaultdict(set)
    with open(path, newline="") as fh:
        reader = csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t")
        for r in reader:
            if r["Variant_Classification"] in SILENT:
                continue
            per[r["Tumor_Sample_Barcode"]].add(r["Hugo_Symbol"])
    best = {}
    for bc in per:
        pat, typ = bc[:12], bc[13:15]
        rank = {"01": 0, "02": 1, "06": 2}.get(typ, 99)
        if pat not in best or (rank, bc) < (best[pat][0], best[pat][1]):
            best[pat] = (rank, bc)
    return {pat: per[bc] for pat, (_, bc) in best.items()}


def read_clinical(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read(zf.namelist()[0]).decode("utf-8", "replace")
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


def cgga_mutated(wes_path, clin_paths):
    with open(wes_path, newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)[1:]
        per = {s: set() for s in header}
        for row in reader:
            gene = row[0]
            for s, v in zip(header, row[1:]):
                if v not in SILENT:
                    per[s].add(gene)
    clin = {}
    for p in clin_paths:
        for r in read_clinical(p):
            clin.setdefault(r["CGGA_ID"], r)
    groups = {"CGGA_GBM_IDHwt_primary": {}, "CGGA_GBM_IDHwt_primary_recurrent": {}}
    for sid, genes in per.items():
        c = clin.get(sid)
        if not c or c["IDH_mutation_status"] != "Wildtype":
            continue
        if c["Histology"] == "GBM" and c["PRS_type"] == "Primary":
            groups["CGGA_GBM_IDHwt_primary"][sid] = genes
        if c["Histology"] in ("GBM", "rGBM") and c["PRS_type"] in ("Primary", "Recurrent"):
            groups["CGGA_GBM_IDHwt_primary_recurrent"][sid] = genes
    return groups, len(per), len(clin)


def summarise(name, tumors, sets):
    rows = []
    n = len(tumors)
    counts = Counter(g for genes in tumors.values() for g in genes)
    for sname, genes in sets.items():
        per_gene = [counts.get(g, 0) for g in genes]
        in_set = sum(1 for t in tumors.values() if t & genes)
        top = sorted(((counts.get(g, 0), g) for g in genes), reverse=True)[:5]
        rows.append({
            "cohort": name, "set": sname, "n_tumors": n, "n_genes_in_set": len(genes),
            "genes_with_ge1_mutated_tumor": sum(c >= 1 for c in per_gene),
            "genes_with_ge3": sum(c >= 3 for c in per_gene),
            "genes_with_ge5": sum(c >= 5 for c in per_gene),
            "genes_with_ge10": sum(c >= 10 for c in per_gene),
            "tumors_with_any_mutation_in_set": in_set,
            "share_of_tumors": round(in_set / n, 4) if n else None,
            "top_genes": ";".join(f"{g}:{c}" for c, g in top),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--membership", default="reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv")
    ap.add_argument("--tcga", default="data/external/cbioportal_gbm/data_mutations.txt")
    ap.add_argument("--cgga-dir", default="data/import_20260820/TP53 Dataset(preprocessed)/raw/cgga")
    ap.add_argument("--out-dir", default="reports/mentor_revision_2026-12-13")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    sets = load_sets(a.membership)
    assert len(sets["core"]) == 169 and len(sets["R2only"]) == 268, (len(sets["core"]), len(sets["R2only"]))

    rows = []
    tcga = tcga_mutated(a.tcga)
    rows += summarise("TCGA_GBM", tcga, sets)
    wes = os.path.join(a.cgga_dir, "CGGA.WEseq_286.20200506.txt")
    clin = [os.path.join(a.cgga_dir, f"CGGA.mRNAseq_{b}_clinical.20200506.txt.zip") for b in (325, 693)]
    groups, n_wes, n_clin = cgga_mutated(wes, clin)
    for name, tum in groups.items():
        rows += summarise(name, tum, sets)

    csv_path = new_file(a.out_dir, f"mutation_feasibility{SUFFIX}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = {"core_genes": len(sets["core"]), "R2only_genes": len(sets["R2only"]),
            "neither_genes": len(sets["neither"]), "cgga_wes_samples": n_wes,
            "cgga_clinical_rows": n_clin, "silent_classes_excluded": sorted(SILENT)}
    with open(new_file(a.out_dir, f"mutation_feasibility{SUFFIX}.json"), "w") as fh:
        json.dump({"meta": meta, "rows": rows}, fh, indent=1)
    for r in rows:
        print(f'{r["cohort"]:34s} {r["set"]:8s} tumors={r["n_tumors"]:4d} genes>=5 muts={r["genes_with_ge5"]:3d} '
              f'tumors with >=1 set mutation={r["tumors_with_any_mutation_in_set"]:4d}')
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
