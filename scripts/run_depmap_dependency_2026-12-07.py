"""Part C of the final mentor round (7 December 2026): DepMap CRISPR dependency.

Implements reports/mentor_revision_2026-12-07/depmap_criteria_2026-12-07.md.
Needs data/external/depmap/CRISPRGeneEffect.csv and Model.csv (DepMap public release,
CC BY 4.0). If they are absent, writes a NOT_COMPUTED result with the reason.
Usage: python scripts/run_depmap_dependency_2026-12-07.py [--release NAME] [--tag SUFFIX_EXTRA]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-12-07"
SUFFIX = "_2026-12-07"
DEP = ROOT / "data/external/depmap"
EFFECT = DEP / "CRISPRGeneEffect.csv"
MODEL = DEP / "Model.csv"
MEMBERSHIP = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
SETS = ("R1", "R2", "R3", "R4", "core", "R2only")
CUT = -0.5
N_RANDOM = 10_000
SEED = 1729


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as s:
        for b in iter(lambda: s.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    n = len(p)
    adj = np.maximum.accumulate((n - np.arange(n)) * p[o])
    out = np.empty(n)
    out[o] = np.minimum(adj, 1)
    return out.tolist()


def training_means(genes: list[str]) -> dict[str, float]:
    import anndata as ad
    import yaml
    spec = importlib.util.spec_from_file_location("em_2026_11_11", ROOT / "scripts/run_expression_matched_classification_2026-11-11.py")
    em = importlib.util.module_from_spec(spec)
    sys.modules["em_2026_11_11"] = em
    spec.loader.exec_module(em)
    cfg = yaml.safe_load((ROOT / "reports/cpu-run/runtime_week3.yaml").read_text())
    data = ad.read_h5ad(ROOT / cfg["cell_data_path"], backed="r")
    var = [str(g).upper() for g in data.var_names]
    idx = {g: i for i, g in enumerate(var)}
    present = [g for g in genes if g.upper() in idx]
    pos = [idx[g.upper()] for g in present]
    order = np.argsort(pos)
    block = np.asarray(data.X[:, [pos[i] for i in order]], dtype=np.float64)
    cols = np.empty_like(block)
    cols[:, order] = block
    mask = em.train_mask_for(ROOT / cfg["split_file"], data.obs[str(cfg["patient_id_column"])].astype(str).to_numpy())
    data.file.close()
    means = cols[mask].mean(axis=0)
    return {g: float(means[i]) for i, g in enumerate(present)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--lines", default="prespecified", choices=("prespecified", "gbm_idhwt", "diffuse_glioma"),
                    help="cell-line set; see depmap_criteria_amendment_2026-12-08.md")
    a = ap.parse_args()
    target = OUT / f"depmap_dependency{a.tag}{SUFFIX}.json"
    csv_target = OUT / f"depmap_dependency{a.tag}{SUFFIX}.csv"
    for p in (target, csv_target):
        if p.exists():
            raise FileExistsError(p)
    base = {"generated_utc": datetime.now(timezone.utc).isoformat(),
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "criteria": "reports/mentor_revision_2026-12-07/depmap_criteria_2026-12-07.md"}
    if not (EFFECT.exists() and MODEL.exists()):
        payload = {**base, "status": "NOT_COMPUTED",
                   "reason": ("DepMap files not on disk (data/external/depmap/CRISPRGeneEffect.csv, Model.csv). Download attempts on "
                              "2026-12-07 failed: depmap.org, api.figshare.com, ndownloader.figshare.com and plus.figshare.com are "
                              "refused by the network allowlist of both the cloud container (proxy CONNECT 403) and the desktop "
                              "Linux workspace (no connection, curl code 000). Place both files from https://depmap.org/portal/data_page/ "
                              "in data/external/depmap/ and rerun this script with --release <name> --tag _rerun.")}
        with target.open("x") as s:
            json.dump(payload, s, indent=2)
            s.write("\n")
        pd.DataFrame([{"status": "NOT_COMPUTED", "reason": payload["reason"]}]).to_csv(csv_target, index=False, mode="x")
        print(payload["status"], payload["reason"])
        return 0

    model = pd.read_csv(MODEL)
    brain = model[model["OncotreeLineage"] == "CNS/Brain"]
    if a.lines == "prespecified":
        lines = brain[brain["OncotreePrimaryDisease"].isin(["Glioblastoma", "Diffuse Glioma"])]
    elif a.lines == "gbm_idhwt":
        lines = brain[brain["OncotreeSubtype"] == "Glioblastoma, IDH-Wildtype"]
    else:
        lines = brain[brain["OncotreePrimaryDisease"].isin(["Adult-Type Diffuse Glioma", "Diffuse Glioma", "Pediatric-Type Diffuse High-Grade Glioma"])]
    row_ids = pd.read_csv(EFFECT, usecols=[0]).iloc[:, 0]
    keep = set(lines["ModelID"])
    skip = [i + 1 for i, x in enumerate(row_ids) if x not in keep]  # +1: header line
    eff = pd.read_csv(EFFECT, index_col=0, skiprows=skip)
    eff.columns = [c.split(" (")[0].upper() for c in eff.columns]
    gene_mean = eff.mean(axis=0)
    gene_frac = (eff < CUT).mean(axis=0)
    m = pd.read_csv(MEMBERSHIP)
    m["in_R2only"] = ((m["in_R2"] == 1) & (m["in_core"] == 0)).astype(int)
    frozen = sorted(set(m.loc[m.cohort == "GBM_frozen_1082", "gene"]))
    expr = training_means(frozen)
    present = [g for g in frozen if g in expr]
    dec = pd.qcut(pd.Series({g: expr[g] for g in present}), 10, labels=False, duplicates="drop")
    stratum = {g: int(dec[g]) if g in dec.index else 10 for g in frozen}
    rng = np.random.default_rng(SEED)
    rows, out = [], {}
    for score in ("AlphaMissense", "ESM1b"):
        s = m[(m.cohort == "GBM_frozen_1082") & (m.score == score)]
        universe = [g for g in s.gene if g.upper() in gene_mean.index]
        missing = sorted(set(s.gene) - set(universe))
        by_stratum = {}
        for g in universe:
            by_stratum.setdefault(stratum[g], []).append(g)
        dep = {g: bool(gene_mean[g.upper()] < CUT) for g in universe}
        res = {}
        for name in SETS:
            genes = [g for g in s.loc[s[f"in_{name}"] == 1, "gene"] if g in dep]
            obs = float(np.mean([dep[g] for g in genes])) if genes else None
            counts = pd.Series([stratum[g] for g in genes]).value_counts().to_dict()
            null = np.empty(N_RANDOM)
            for i in range(N_RANDOM):
                pick = []
                for st, n in counts.items():
                    pick.extend(rng.choice(by_stratum[st], size=n, replace=False))
                null[i] = np.mean([dep[g] for g in pick])
            p = (1 + int((null >= obs).sum())) / (N_RANDOM + 1)
            top = sorted(genes, key=lambda g: gene_mean[g.upper()])[:10]
            res[name] = {"n_with_depmap": len(genes), "share_dependent": obs, "random_mean": float(null.mean()),
                         "random_95": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))], "empirical_p": p,
                         "top10_dependent": [{"gene": g, "mean_effect": float(gene_mean[g.upper()]), "fraction_lines_lt_cut": float(gene_frac[g.upper()])} for g in top]}
        for name, q in zip(SETS, holm([res[n]["empirical_p"] for n in SETS])):
            res[name]["holm_p"] = q
            rows.append({"score": score, "set": name, **{k: v for k, v in res[name].items() if k != "top10_dependent"},
                         "top10": ";".join(t["gene"] for t in res[name]["top10_dependent"])})
        core = [gene_mean[g.upper()] for g in s.loc[s.in_core == 1, "gene"] if g in dep]
        r2o = [gene_mean[g.upper()] for g in s.loc[s.in_R2only == 1, "gene"] if g in dep]
        w = stats.mannwhitneyu(core, r2o, alternative="two-sided")
        out[score] = {"universe_with_depmap": len(universe), "missing_from_depmap": missing, "sets": res,
                      "core_vs_R2only_wilcoxon": {"U": float(w.statistic), "p": float(w.pvalue), "n_core": len(core), "n_R2only": len(r2o)}}
    payload = {**base, "status": "DONE", "release": a.release, "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (EFFECT, MODEL, MEMBERSHIP)},
               "line_set": a.lines, "amendment": "reports/mentor_revision_2026-12-07/depmap_criteria_amendment_2026-12-08.md", "n_lines": int(eff.shape[0]), "line_names": sorted(lines.loc[lines.ModelID.isin(eff.index), "CellLineName"].astype(str).tolist()), "line_ids": sorted(eff.index.tolist()), "results": out}
    with target.open("x") as s:
        json.dump(payload, s, indent=2, sort_keys=True)
        s.write("\n")
    pd.DataFrame(rows).to_csv(csv_target, index=False, mode="x")
    print("DONE", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
