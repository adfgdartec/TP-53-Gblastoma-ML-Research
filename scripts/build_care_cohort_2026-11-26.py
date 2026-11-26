"""Part F step 2: build the CARE subsample cohort file (run with .venv-scgpt/bin/python).

Reads only the 6,576 cells fixed in reports/mentor_revision_2026-11-26/care_subsample_cells_2026-11-26.txt.
Preprocessing as the Neftel cohort in the paper: genes expressed in >= 3 of these cells,
counts scaled to 10,000 per cell, log(1 + x). Writes data/external/care/care_subsample_2026-11-26.h5ad
(ignored by git) and a provenance JSON under reports/.
"""
import csv, hashlib, json, re, datetime, subprocess
from pathlib import Path
import numpy as np, scipy.io, scipy.sparse as sp, anndata as ad, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
CONV = ROOT / "data/external/care/converted"
CELLS = ROOT / "reports/mentor_revision_2026-11-26/care_subsample_cells_2026-11-26.txt"
OUT_H5AD = ROOT / "data/external/care/care_subsample_2026-11-26.h5ad"
wanted = set(CELLS.read_text().split())
meta = {r["cell"]: r for r in csv.DictReader((CONV / "malignant_meta.csv").open())}
blocks, names, genes = [], [], None
for cells_file in sorted(CONV.glob("*_cells.txt")):
    sample = cells_file.name[: -len("_cells.txt")]
    cells = cells_file.read_text().split()
    keep = [i for i, c in enumerate(cells) if c in wanted]
    if not keep: continue
    g = (CONV / f"{sample}_genes.txt").read_text().split()
    genes = genes or g
    assert g == genes, sample
    m = scipy.io.mmread(CONV / f"{sample}.mtx").tocsc()[:, keep]
    blocks.append(m.T.tocsr()); names += [cells[i] for i in keep]
X = sp.vstack(blocks).astype(np.float32).tocsr()
assert X.shape[0] == len(wanted) == 6576, X.shape
detected = np.asarray((X > 0).sum(axis=0)).ravel()
X = X[:, detected >= 3]; genes = [genes[i] for i in np.flatnonzero(detected >= 3)]
totals = np.asarray(X.sum(axis=1)).ravel(); totals[totals == 0] = 1
X = sp.diags(1e4 / totals) @ X; X.data = np.log1p(X.data)
obs = pd.DataFrame(index=names)
obs["patient"] = [re.sub(r"T\d+$", "", meta[c]["ID"]) for c in names]
obs["sample_id"] = [meta[c]["ID"] for c in names]
obs["state"] = [meta[c]["State"] for c in names]
seen, first = set(), []
for i, g in enumerate(genes):
    if g.upper() not in seen: seen.add(g.upper()); first.append(i)
X = X[:, first]; var = pd.DataFrame(index=pd.Index([genes[i].upper() for i in first]))
adata = ad.AnnData(X=X.tocsr(), obs=obs, var=var)
adata.write_h5ad(OUT_H5AD)
prov = {"script": "scripts/build_care_cohort_2026-11-26.py", "cells": adata.n_obs, "genes": adata.n_vars,
        "states": obs["state"].value_counts().to_dict(), "patients": int(obs["patient"].nunique()),
        "h5ad": str(OUT_H5AD.relative_to(ROOT)), "h5ad_sha256": hashlib.sha256(OUT_H5AD.read_bytes()).hexdigest(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        "generated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"}
(ROOT / "reports/mentor_revision_2026-11-26/care_cohort_build_2026-11-26.json").write_text(json.dumps(prov, indent=1))
print(json.dumps(prov, indent=1))
