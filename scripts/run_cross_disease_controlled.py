#!/usr/bin/env python3
"""Control the cross-disease multiverse for scored-universe size.

Runs all diseases on the same genome-wide definition, then samples 200
1,082-gene subsets per disease.  No cohort is fetched here: only already
verified local public inputs are read.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.run_pi_revision_analyses import (
    AUDIT, GBM_JOIN, FROZEN_CONFIG, PALETTE, ROOT, RULES, disease_summary,
    frozen_threshold, git_sha, jaccard_matrix, load_maf_variants, now, save,
    style, write_json,
)

GBM_MAF = ROOT / "data/import_20260820/TP53 Dataset(preprocessed)/raw/tcga/data_mutations.txt"
PATHS = {
    "GBM_genome_wide": GBM_MAF,
    "LUAD": ROOT / "data/external/cbioportal/luad_tcga_pan_can_atlas_2018/data_mutations.txt",
    "SKCM": ROOT / "data/external/cbioportal/skcm_tcga_pan_can_atlas_2018/data_mutations.txt",
}
N = 1082
DRAWS = 200
SEED = 20260920


def subset_spread(grouped: dict[str, list[dict[str, Any]]], genes: list[str], threshold: float) -> float:
    counts = []
    for rule in RULES:
        total = 0
        for gene in genes:
            variants = grouped[gene]
            scores = [row["score"] for row in variants]
            if rule == RULES[0]:
                row = min(variants, key=lambda r: (-r["patient_count"], r["position"], r["variant"]))
                passed = row["score"] >= threshold
            elif rule == RULES[1]:
                passed = max(scores) >= threshold
            elif rule == RULES[2]:
                passed = min(scores) >= threshold
            elif rule == RULES[3]:
                row = min(variants, key=lambda r: (r["position"], r["variant"]))
                passed = row["score"] >= threshold
            elif rule == RULES[4]:
                passed = any(score >= threshold for score in scores)
            else:
                passed = all(score >= threshold for score in scores)
            total += int(passed)
        counts.append(total)
    if min(counts) == 0:
        raise RuntimeError("A size-matched draw has zero confirmations; fold spread undefined.")
    return max(counts) / min(counts)


def pooled_model(grouped_by_disease: dict[str, dict[str, list[dict[str, Any]]]], threshold: float) -> dict[str, Any]:
    diseases = list(grouped_by_disease)
    rows: list[list[float]] = []
    outcome: list[int] = []
    for d_i, disease in enumerate(diseases):
        for variants in grouped_by_disease[disease].values():
            scores = np.asarray([row["score"] for row in variants], dtype=float)
            verdicts = [
                min(variants, key=lambda r: (-r["patient_count"], r["position"], r["variant"]))["score"] >= threshold,
                scores.max() >= threshold, scores.min() >= threshold,
                min(variants, key=lambda r: (r["position"], r["variant"]))["score"] >= threshold,
                bool(np.any(scores >= threshold)), bool(np.all(scores >= threshold)),
            ]
            rows.append([float(scores.max()-scores.min()), float(len(scores)), float(np.mean(scores >= threshold)), *[float(d_i == j) for j in range(1, len(diseases))]])
            outcome.append(int(len(set(verdicts)) > 1))
    x = np.asarray(rows, dtype=float)
    y = np.asarray(outcome, dtype=int)
    continuous = x[:, :3]
    scaled = StandardScaler().fit_transform(continuous)
    design = np.column_stack([scaled, x[:, 3:]])
    model = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=5000).fit(design, y)
    # Wald p values are obtained from an unpenalised GLM only if it converges;
    # otherwise fields remain explicitly not_on_disk rather than fabricated.
    names = ["score_range", "n_variants", "fraction_above_threshold", *[f"disease_{d}" for d in diseases[1:]]]
    pvals: list[float | None] = [None] * len(names)
    try:
        import statsmodels.api as sm
        fit = sm.Logit(y, sm.add_constant(design)).fit(disp=False, maxiter=250)
        pvals = [float(value) for value in fit.pvalues[1:]]
    except Exception:
        pass
    return {
        "scope": "pooled genome-wide gene-level regression; no straddles_threshold feature",
        "outcome": "verdict_unstable across six rules",
        "n_rows": int(len(y)), "positive_rows": int(y.sum()), "reference_disease": diseases[0],
        "features": names, "continuous_feature_scaling": "z-score across pooled rows",
        "model": "L2 logistic regression C=1.0; unpenalised Wald p values where converged",
        "coefficients": [{"feature": n, "coefficient": float(c), "p_value": p} for n, c, p in zip(names, model.coef_[0], pvals)],
        "disease_effect_interpretation": "disease remains associated only if its unpenalised fixed-effect p value is below 0.05; None means not_on_disk because the unpenalised model did not converge.",
    }


def main() -> int:
    AUDIT.mkdir(parents=True, exist_ok=True)
    threshold = frozen_threshold()
    grouped_by_disease: dict[str, dict[str, list[dict[str, Any]]]] = {}
    deficient: dict[str, list[str]] = {}
    for disease, path in PATHS.items():
        grouped, _, missing = load_maf_variants(path)
        grouped_by_disease[disease] = grouped
        deficient[disease] = missing
        print(f"{disease}: pool_size={len(grouped)}; pool_first_20={sorted(grouped)[:20]}", flush=True)
        if len(grouped) <= N:
            raise RuntimeError(f"GATE B STOP: {disease} pool_size={len(grouped)} must exceed n={N}")
    summaries = {d: disease_summary(d, g, threshold, deficient[d]) for d, g in grouped_by_disease.items()}
    rng = np.random.default_rng(SEED)
    matched: dict[str, dict[str, Any]] = {}
    for disease, grouped in grouped_by_disease.items():
        genes = np.asarray(sorted(grouped), dtype=object)
        values = np.asarray([subset_spread(grouped, rng.choice(genes, size=N, replace=False).tolist(), threshold) for _ in range(DRAWS)])
        matched[disease] = {"n": N, "draws": DRAWS, "seed": SEED, "median": float(np.median(values)), "ci_2_5": float(np.percentile(values, 2.5)), "ci_97_5": float(np.percentile(values, 97.5)), "mean": float(values.mean()), "sd": float(values.std(ddof=1)), "values": values.tolist()}
        print(f"{disease}: size_matched median={matched[disease]['median']:.6f}", flush=True)
    order = sorted(matched, key=lambda d: matched[d]["median"])
    table = []
    for disease in grouped_by_disease:
        s, m = summaries[disease], matched[disease]
        table.append({"disease": disease, "universe": "genome-wide scored missense genes", "scored_genes": s["scored_gene_count"], "multi_variant_fraction": s["multi_variant_fraction"], "genome_wide_fold_spread": s["fold_spread"], "size_matched_n": N, "size_matched_median": m["median"], "size_matched_ci_2_5": m["ci_2_5"], "size_matched_ci_97_5": m["ci_97_5"], "r2_vs_r3_jaccard": s["pairwise_jaccard"][RULES[1]][RULES[2]]})
    artifact = {
        "provenance": {"generated_utc": now(), "git_sha": git_sha(), "source_files": [str(p.relative_to(ROOT)) for p in PATHS.values()] + [str(FROZEN_CONFIG.relative_to(ROOT)), "reports/cpu-run/audit/gate0_environment_and_coverage.json"], "no_refetch": True},
        "threshold": threshold, "size_matched_design": {"n": N, "draws": DRAWS, "seed": SEED, "assertion": "n is strictly smaller than every genome-wide disease pool"},
        "genome_wide_diseases": summaries, "size_matched": matched, "pooled_gene_level_regression": pooled_model(grouped_by_disease, threshold), "tab_cross_disease_controlled": table,
        "controlled_order_low_to_high": order,
        "conclusion": "not_on_disk until this generated artifact is inspected; do not infer from the prior uncontrolled comparison",
    }
    write_json(AUDIT / "cross_disease_controlled.json", artifact)
    style()
    colors = [PALETTE["light_green"], PALETTE["mid_green"], PALETTE["dark_green"]]
    fig, ax = __import__("matplotlib.pyplot", fromlist=["plt"]).subplots(figsize=(6.4, 4.1))
    ordered = order
    bars = ax.bar(ordered, [summaries[d]["fold_spread"] for d in ordered], color=colors, edgecolor=PALETTE["dark_slate"])
    for bar, disease, color in zip(bars, ordered, colors):
        m = matched[disease]; center = m["median"]
        ax.errorbar(bar.get_x()+bar.get_width()/2, center, yerr=[[center-m["ci_2_5"]], [m["ci_97_5"]-center]], fmt="o", color=PALETTE["dark_slate"], capsize=3, label="Size-matched 95% interval" if disease == ordered[0] else None)
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"n={summaries[disease]['scored_gene_count']:,}\nmulti={summaries[disease]['multi_variant_fraction']:.3f}", ha="center", va="bottom", fontsize=7, color=PALETTE["dark_slate"])
    ax.set_ylabel("Fold-spread across six rules")
    ax.set_title("Genome-wide universe; dots/error bars: 1,082-gene subsets")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_cross_disease_spread.pdf")
    print(json.dumps({"gate": "B", "controlled_order": order, "table": table}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
