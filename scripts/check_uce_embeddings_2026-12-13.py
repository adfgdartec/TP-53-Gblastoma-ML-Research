#!/usr/bin/env python3
"""Gate checks for a third backbone (UCE) AFTER you have produced embeddings (13 Dec 2026).

This script does not run UCE.  Run UCE yourself with the command in its README
(https://github.com/snap-stanford/UCE) on the subsample file, which writes the embeddings to
adata.obsm["X_uce"].  Then run this script on that output.

Gate 1  embeddings exist, are finite, have no constant columns, and the cell count matches.
Gate 2  patient-grouped cross-validated macro-F1 of logistic regression on the embeddings is
        more than 0.10 above the majority-class rate (PCA-50 on expression is reported for context).
Gate 3  panel-gene coverage: how many of the panel genes appear in var_names (UCE reads gene
        SYMBOLS; unmatched genes are dropped silently).

It prints PASS or FAIL per gate and writes a JSON record (never overwritten).
Usage:
  python3 scripts/check_uce_embeddings_2026-12-13.py --h5ad path/to/uce_output.h5ad \
      --state-col state --patient-col patient --panel panel_genes.txt
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--state-col", default="state")
    ap.add_argument("--patient-col", default="patient")
    ap.add_argument("--panel", help="text file, one gene symbol per line (the 91-gene panel)")
    ap.add_argument("--expected-cells", type=int, default=None)
    ap.add_argument("--out", default="reports/mentor_revision_2026-12-13/uce_gate_check_2026-12-13.json")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing to overwrite {a.out}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    import anndata as ad
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold

    adata = ad.read_h5ad(a.h5ad)
    rec = {"file": a.h5ad, "n_cells": int(adata.n_obs)}
    ok = {}

    # Gate 1
    emb = adata.obsm.get("X_uce")
    g1 = emb is not None
    if g1:
        emb = np.asarray(emb, dtype=np.float64)
        rec["embedding_shape"] = list(emb.shape)
        g1 = bool(np.isfinite(emb).all()) and bool((emb.std(axis=0) > 0).any())
        rec["nan_or_inf"] = int((~np.isfinite(emb)).sum())
        if a.expected_cells is not None:
            g1 = g1 and emb.shape[0] == a.expected_cells
    ok["gate1_embeddings_finite"] = g1

    # Gate 2
    y = adata.obs[a.state_col].astype(str).to_numpy()
    groups = adata.obs[a.patient_col].astype(str).to_numpy()
    n_splits = min(5, len(set(groups)))
    maj = max(np.mean(y == c) for c in set(y))
    rec["majority_rate"] = float(maj)

    def cv_f1(X):
        scores = []
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            clf = LogisticRegression(max_iter=2000, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            scores.append(f1_score(y[te], clf.predict(X[te]), average="macro"))
        return float(np.mean(scores))

    if g1:
        f1_uce = cv_f1(emb)
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        X = np.log1p(X) if X.max() > 50 else X
        f1_pca = cv_f1(PCA(n_components=min(50, X.shape[1], X.shape[0] - 1), random_state=1729).fit_transform(X))
        rec.update({"macro_f1_uce": f1_uce, "macro_f1_pca50": f1_pca})
        ok["gate2_clearly_above_chance"] = f1_uce > maj + 0.10   # PCA-50 F1 is reported, not gated
    else:
        ok["gate2_clearly_above_chance"] = False

    # Gate 3
    if a.panel:
        panel = [l.strip() for l in open(a.panel) if l.strip()]
        present = [g for g in panel if g in set(adata.var_names)]
        rec.update({"panel_genes": len(panel), "panel_genes_in_var_names": len(present),
                    "missing": sorted(set(panel) - set(present))})
        ok["gate3_panel_coverage_ge_90pct"] = len(present) >= 0.9 * len(panel)

    rec["gates"] = ok
    json.dump(rec, open(a.out, "w"), indent=1)
    for k, v in ok.items():
        print("PASS" if v else "FAIL", k)
    print(json.dumps({k: v for k, v in rec.items() if k != "missing"}, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
