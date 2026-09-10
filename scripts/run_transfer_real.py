#!/usr/bin/env python3
"""Internal-to-external transfer on VERIFIED REAL data, IDH endpoint.

The previous transfer analysis was scored against a synthetic TCGA H5AD whose
patient barcodes and IDH labels were fabricated. This rebuilds the internal arm
on tcga_gbm_real.h5ad (cBioPortal gbm_tcga_pan_can_atlas_2018 RSEM expression,
real barcodes, IDH derived from IDH1/IDH2 missense calls and cross-checked
against curated clinical annotation at 98.7% agreement).

PRE-DECLARED: IDH is a THIN endpoint. 10 of 160 internal samples are IDH-mutant
(6.3%) against 531 of 966 in CGGA (55%) -- a small positive class AND a severe
distribution shift. This is a feasibility demonstration, not a powered test. No
multiple-comparison correction is applied because with 10 internal positives it
would be theatre.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def _panel(path: Path) -> list[str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return sorted({str(g).upper() for g in raw})


def _load(internal: Path, external: Path, idh_col_int: str, idh_col_ext: str) -> dict[str, Any]:
    import anndata as ad

    a, b = ad.read_h5ad(internal), ad.read_h5ad(external)
    ai = a.obs[idh_col_int].astype(str)
    bi = b.obs[idh_col_ext].astype(str)
    # positive class = IDH mutant, identically on both sides
    amask = ai.isin(["Mutant"]) | ai.isin(["WT", "Wildtype"])
    bmask = bi.isin(["Mutant"]) | bi.isin(["WT", "Wildtype"])
    return {
        "int_X": np.asarray(a.X, dtype=np.float64)[amask.to_numpy()],
        "int_y": (ai[amask] == "Mutant").to_numpy().astype(int),
        "int_genes": [str(g).upper() for g in a.var_names],
        "int_ids": a.obs.index[amask.to_numpy()].astype(str).tolist(),
        "ext_X": np.asarray(b.X, dtype=np.float64)[bmask.to_numpy()],
        "ext_y": (bi[bmask] == "Mutant").to_numpy().astype(int),
        "ext_genes": [str(g).upper() for g in b.var_names],
        "ext_ids": b.obs.index[bmask.to_numpy()].astype(str).tolist(),
    }


def _fit_score(d: dict[str, Any], genes: list[str], seed: int) -> dict[str, Any]:
    """Train on internal, score internal (held-out via CV) and external."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    ii = {g: i for i, g in enumerate(d["int_genes"])}
    ei = {g: i for i, g in enumerate(d["ext_genes"])}
    shared = [g for g in genes if g in ii and g in ei]
    if len(shared) < 5:
        return {
            "status": "non_estimable",
            "reason": f"only {len(shared)} genes shared",
            "n_genes": len(shared),
        }
    Xi = np.log1p(d["int_X"][:, [ii[g] for g in shared]])
    Xe = np.log1p(d["ext_X"][:, [ei[g] for g in shared]])
    yi, ye = d["int_y"], d["ext_y"]
    scaler = StandardScaler().fit(Xi)
    Xi_s, Xe_s = scaler.transform(Xi), scaler.transform(Xe)

    # internal: stratified CV so the internal number is not in-sample
    folds = min(5, int(yi.sum()), int((1 - yi).sum()))
    ip = np.zeros(len(yi))
    if folds >= 2:
        for tr, te in StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(
            Xi_s, yi
        ):
            m = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed).fit(
                Xi_s[tr], yi[tr]
            )
            ip[te] = m.predict_proba(Xi_s[te])[:, list(m.classes_).index(1)]
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed).fit(
        Xi_s, yi
    )
    pos = list(model.classes_).index(1)  # explicit positive-class column
    ep = model.predict_proba(Xe_s)[:, pos]
    return {
        "status": "completed",
        "n_genes": len(shared),
        "internal_macro_f1": float(f1_score(yi, (ip >= 0.5).astype(int), average="macro")),
        "internal_auroc": float(roc_auc_score(yi, ip)) if folds >= 2 else None,
        "external_macro_f1": float(f1_score(ye, (ep >= 0.5).astype(int), average="macro")),
        "external_auroc": float(roc_auc_score(ye, ep)),
        "positive_class_column": pos,
        "classes_": [int(c) for c in model.classes_],
        "_ext_prob": ep,
        "_ext_y": ye,
    }


def _boot(
    y: np.ndarray[Any, Any], p: np.ndarray[Any, Any], n: int, seed: int
) -> dict[str, float | None]:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[s])) < 2:
            continue
        vals.append(roc_auc_score(y[s], p[s]))
    if not vals:
        return {"ci_2_5": None, "ci_97_5": None, "valid": 0}
    v = np.sort(np.array(vals))
    return {
        "ci_2_5": float(np.percentile(v, 2.5)),
        "ci_97_5": float(np.percentile(v, 97.5)),
        "valid": len(v),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--internal", type=Path, default=Path("data/external/cbioportal_gbm/tcga_gbm_real.h5ad")
    )
    ap.add_argument(
        "--external",
        type=Path,
        default=Path(
            "data/import_20260820/TP53 Dataset(preprocessed)/processed/cgga_bulk_clean.h5ad"
        ),
    )
    ap.add_argument("--idh-internal", default="IDH_status_mutation_derived")
    ap.add_argument("--idh-external", default="IDH_mutation_status")
    ap.add_argument("--confirmed", type=Path, default=Path("reports/cpu-run/audit/panel_R1.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 101])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--output", type=Path, default=Path("reports/cpu-run/audit/transfer_real.json"))
    a = ap.parse_args(argv)

    d = _load(a.internal, a.external, a.idh_internal, a.idh_external)
    print(
        f"internal {len(d['int_y'])} samples, {int(d['int_y'].sum())} IDH-mutant "
        f"({100 * d['int_y'].mean():.1f}%)"
    )
    print(
        f"external {len(d['ext_y'])} samples, {int(d['ext_y'].sum())} IDH-mutant "
        f"({100 * d['ext_y'].mean():.1f}%)"
    )

    confirmed = _panel(a.confirmed)
    universe = sorted(set(d["int_genes"]) & set(d["ext_genes"]))
    unconfirmed = sorted(set(universe) - set(confirmed))
    rng = np.random.default_rng(20260911)
    shuffled = sorted(
        rng.choice(unconfirmed, size=min(len(confirmed), len(unconfirmed)), replace=False).tolist()
    )
    panels = {
        "confirmed_R1": confirmed,
        "unconfirmed": unconfirmed,
        "all_genes": universe,
        "shuffled_size_matched": shuffled,
    }
    out: dict[str, Any] = {}
    for name, genes in panels.items():
        runs = [_fit_score(d, genes, s) for s in a.seeds]
        ok = [r for r in runs if r["status"] == "completed"]
        if not ok:
            out[name] = runs[0]
            print(f"  {name}: {runs[0]}")
            continue
        ci = _boot(ok[0]["_ext_y"], ok[0]["_ext_prob"], a.bootstrap, 17)
        rec = {
            "status": "completed",
            "n_genes_shared": ok[0]["n_genes"],
            "positive_class_column": ok[0]["positive_class_column"],
            "classes_": ok[0]["classes_"],
            "internal_macro_f1": float(np.mean([r["internal_macro_f1"] for r in ok])),
            "internal_auroc": float(
                np.mean([r["internal_auroc"] for r in ok if r["internal_auroc"] is not None])
            ),
            "external_macro_f1": float(np.mean([r["external_macro_f1"] for r in ok])),
            "external_auroc": float(np.mean([r["external_auroc"] for r in ok])),
            "external_auroc_ci": ci,
            "n_seeds": len(ok),
        }
        rec["macro_f1_drop"] = rec["internal_macro_f1"] - rec["external_macro_f1"]
        out[name] = rec
        print(
            f"  {name:<24} genes {rec['n_genes_shared']:>5}  int_F1 {rec['internal_macro_f1']:.4f}  "
            f"ext_F1 {rec['external_macro_f1']:.4f}  drop {rec['macro_f1_drop']:+.4f}  "
            f"ext_AUROC {rec['external_auroc']:.4f} [{ci['ci_2_5']:.4f},{ci['ci_97_5']:.4f}]"
        )
    low = {
        k: v["external_auroc"]
        for k, v in out.items()
        if v.get("status") == "completed" and v["external_auroc"] < 0.45
    }
    doc = {
        "provenance": {
            "generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
            "internal": str(a.internal),
            "external": str(a.external),
            "idh_internal_column": a.idh_internal,
            "idh_external_column": a.idh_external,
            "preprocessing": "log1p then StandardScaler fitted on INTERNAL only; no retuning on CGGA",
            "internal_metric": f"stratified {min(5, int(d['int_y'].sum()))}-fold CV, not in-sample",
        },
        "PRE_DECLARED_LIMITATION": {
            "endpoint": "IDH mutation status",
            "declared_thin": True,
            "internal_positives": int(d["int_y"].sum()),
            "internal_n": len(d["int_y"]),
            "internal_positive_rate": round(float(d["int_y"].mean()), 4),
            "external_positives": int(d["ext_y"].sum()),
            "external_n": len(d["ext_y"]),
            "external_positive_rate": round(float(d["ext_y"].mean()), 4),
            "statement": "small positive class AND severe distribution shift; a feasibility "
            "demonstration, not a powered test. No multiple-comparison correction applied.",
        },
        "polarity_check": {
            "positive_class_is_IDH_mutant": True,
            "predict_proba_column_selected_by_classes_index": True,
            "arms_with_external_auroc_below_0_45": low,
            "verdict": "PASS - no arm is materially below chance"
            if not low
            else "FAIL - investigate before reporting",
        },
        "arms": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in out.items()
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\npolarity check: {doc['polarity_check']['verdict']}")
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
