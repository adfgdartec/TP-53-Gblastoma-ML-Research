"""Part B of the final mentor round (7 December 2026): matched-tumor linkage in CARE.

Implements reports/mentor_revision_2026-12-07/care_linkage_criteria_2026-12-07.md
(committed before this script ran). Reads local CARE annotation RDS files only.
Outputs are never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
D = ROOT / "data/external/care/annotations/GBM-CARE-WT-main/data"
OUT = ROOT / "reports/mentor_revision_2026-12-07"
SUFFIX = "_2026-12-07"
FILES = {"snv": D / "driver_snv_status_care_20250220.RDS", "patient_mut": D / "genetic_patient_gene_mutation.RDS",
         "malignant": D / "malignant_meta_data_2025_01_08.RDS", "linker": D / "care_wt_synapse_dna_snrna_id_linker.txt"}
GENES = {"EGFR": "R2-only", "TP53": "R2-only", "NF1": "anchor (MES); not in frozen list"}
MIN_N = 3


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as s:
        for b in iter(lambda: s.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    if not n:
        return []
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    r = np.empty(n)
    r[o] = np.minimum(q, 1)
    return r.tolist()


def tests(frac: pd.DataFrame, exposure: pd.Series, label: str) -> list[dict]:
    rows = []
    for gene in exposure.index.get_level_values(0).unique() if isinstance(exposure.index, pd.MultiIndex) else []:
        pass
    return rows


def run(frac: pd.DataFrame, expo: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    for gene in GENES:
        if gene not in expo.columns:
            rows.append({"exposure": label, "gene": gene, "status": "NOT_COMPUTED: gene not in exposure table"})
            continue
        e = expo[gene].reindex(frac.index)
        mut, un = frac[e == 1], frac[e == 0]
        if len(mut) < MIN_N or len(un) < MIN_N:
            rows.append({"exposure": label, "gene": gene, "n_mut": len(mut), "n_unmut": len(un),
                         "status": f"NOT_TESTED: fewer than {MIN_N} samples in a group"})
            continue
        for state in frac.columns:
            u = stats.mannwhitneyu(mut[state], un[state], alternative="two-sided")
            rows.append({"exposure": label, "gene": gene, "tier": GENES[gene], "state": state, "n_mut": len(mut), "n_unmut": len(un),
                         "median_mut": float(mut[state].median()), "median_unmut": float(un[state].median()),
                         "diff_medians": float(mut[state].median() - un[state].median()), "U": float(u.statistic), "p": float(u.pvalue),
                         "status": "TESTED"})
    tested = [r for r in rows if r["status"] == "TESTED"]
    for r, q in zip(tested, bh([r["p"] for r in tested])):
        r["fdr"] = q
    return rows


def main() -> int:
    # Corrected run: the first run (care_matched_linkage_2026-12-07.*) counted a patient whose missense
    # change had no AlphaMissense score as "not damaging" in the secondary exposure. Here such a
    # patient-gene pair is undefined (NaN) and excluded. The primary exposure is unchanged.
    target = OUT / f"care_matched_linkage_corrected{SUFFIX}.json"
    csv_target = OUT / f"care_matched_linkage_corrected{SUFFIX}.csv"
    for p in (target, csv_target):
        if p.exists():
            raise FileExistsError(p)
    snv = pyreadr.read_r(FILES["snv"])[None]
    pm = pyreadr.read_r(FILES["patient_mut"])[None]
    mal = pyreadr.read_r(FILES["malignant"])[None]
    linker = pd.read_csv(FILES["linker"], sep="\t")

    counts = mal.groupby(["ID", "State"]).size().unstack(fill_value=0)
    frac_all = counts.div(counts.sum(axis=1), axis=0)
    t1 = snv[snv["ID"].str.endswith("T1")].set_index("ID")
    both = sorted(set(t1.index) & set(frac_all.index))
    frac = frac_all.loc[both]
    primary = t1.loc[both, [g for g in GENES if g in t1.columns]].astype(float)

    # secondary: AlphaMissense-scored missense, patient level
    from scripts import run_pi_revision_analyses as engine
    am, _, acc = engine.load_am_by_gene(set(pm.gene_symbol.astype(str)))
    pm = pm.copy()
    pm["patient"] = pm["patient"].astype(str)
    pm["gene_symbol"] = pm["gene_symbol"].astype(str)
    pm["variant"] = pm["protein_change"].astype(str).str.replace("p.", "", regex=False)
    pm["am"] = [am.get(g, {}).get(v) if c == "Missense_Mutation" else None for g, v, c in zip(pm.gene_symbol, pm.variant, pm.variant_classification)]
    missense = pm[pm.variant_classification == "Missense_Mutation"]
    unscored = missense[missense.am.isna()][["gene_symbol", "protein_change"]].values.tolist()
    pm["damaging"] = (pm["am"].fillna(-1) >= 0.564).astype(float)
    pm.loc[(pm.variant_classification == "Missense_Mutation") & pm["am"].isna(), "damaging"] = np.nan
    # max() skips NaN; a pair with any unscored missense is set undefined below
    pat_damaging = pm.groupby(["patient", "gene_symbol"])["damaging"].max().unstack(fill_value=0)
    undefined = pm[pm["damaging"].isna()].groupby(["patient", "gene_symbol"]).size()
    for (pt, g), _n in undefined.items():
        pat_damaging.loc[pt, g] = np.nan
    t1_patient = {i: i[:-2] for i in both}  # P12T1 -> P12
    secondary = pd.DataFrame({g: [pat_damaging[g].get(t1_patient[i], np.nan) if g in pat_damaging.columns else np.nan for i in both]
                              for g in GENES}, index=both)
    secondary_available = pd.Series(True, index=both)

    rows = run(frac, primary, "primary: CARE driver_snv_status at T1")
    for g in GENES:
        ok = secondary[g].notna()
        rows += [r for r in run(frac[ok], secondary.loc[ok, [g]], "secondary: AlphaMissense >= 0.564 missense, patient level") if r["gene"] == g]
    sec = [r for r in rows if r["exposure"].startswith("secondary") and r["status"] == "TESTED"]
    for r, q in zip(sec, bh([r["p"] for r in sec])):
        r["fdr"] = q
    pd.DataFrame(rows).to_csv(csv_target, index=False, mode="x")
    linked = sorted({(r["exposure"], r["gene"]) for r in rows if r.get("fdr") is not None and r["fdr"] < 0.10})
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "criteria": "reports/mentor_revision_2026-12-07/care_linkage_criteria_2026-12-07.md",
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in FILES.values()},
        "inventory": {
            "driver_panel_genes": [c for c in snv.columns if c not in ("ID", "aliquot_barcode", "case_barcode")],
            "aliquots_in_driver_status": int(len(snv)), "T1_aliquots": int(len(t1)),
            "samples_with_malignant_cells": int(frac_all.shape[0]), "malignant_cells": int(len(mal)),
            "T1_samples_with_both": len(both), "patient_level_mutation_patients": int(pm.patient.nunique()),
            "protein_change_present": True, "missense_rows": int(len(missense)), "missense_without_AlphaMissense_score": unscored,
            "secondary_samples_with_patient_level_calls": int(secondary_available.sum()),
            "states": list(frac.columns),
            "genome_wide_calls": "NOT_COMPUTED: CARE WXS calls are on Synapse syn26464346 and need a Synapse login",
        },
        "exposure_counts_primary": {g: {"mutated": int((primary[g] == 1).sum()), "unmutated": int((primary[g] == 0).sum())} for g in primary.columns},
        "exposure_counts_secondary": {g: {"mutated": int((secondary[g] == 1).sum()), "unmutated": int((secondary[g] == 0).sum()),
                                          "undefined_unscored_missense": int(secondary[g].isna().sum())} for g in GENES},
        "correction_note": "Supersedes care_matched_linkage_2026-12-07.json for the secondary exposure: unscored missense now makes the patient-gene pair undefined instead of non-damaging; AlphaMissense tables loaded for every gene in the patient-level file.",
        "rows": rows,
        "state_linked_fdr_0.10": [list(x) for x in linked],
        "tier_comparison": "NOT_COMPUTED: no core gene is in the CARE driver panel; only R2-only genes (EGFR, TP53) can be tested",
        "not_in_panel": {"PDGFRA": "NOT_COMPUTED: not in CARE driver panel", "CDK4": "NOT_COMPUTED: not in CARE driver panel"},
    }
    with target.open("x") as s:
        json.dump(payload, s, indent=2, sort_keys=True)
        s.write("\n")
    print(json.dumps({k: payload[k] for k in ("inventory", "exposure_counts_primary", "exposure_counts_secondary", "state_linked_fdr_0.10")}, indent=1))
    for r in rows:
        if r["status"] == "TESTED" and r["p"] < 0.05:
            print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
