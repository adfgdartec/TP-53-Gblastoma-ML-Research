#!/usr/bin/env python3
"""PI revision analyses: shared six-rule engine, threshold sweep, and VRS metric."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "reports/cpu-run/cache/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/cpu-run/audit"
AM_DIR = ROOT / "data/external/alphamissense"
GBM_JOIN = ROOT / "data/external/cbioportal_gbm/patient_gene_mutation_join.csv"
FROZEN_CONFIG = ROOT / "config/validator_alphamissense.yaml"
RULES = (
    "R1_most_recurrent",
    "R2_highest_pathogenicity",
    "R3_lowest_pathogenicity",
    "R4_lowest_integer_position",
    "R5_any_variant_passes",
    "R6_all_variants_pass",
)
PALETTE = {
    "dark_green": "#4b6d60",
    "mid_green": "#88a5a2",
    "light_green": "#cfe0e3",
    "dark_slate": "#495362",
    "mid_slate": "#8997a2",
    "light_slate": "#d1dfe6",
}
FEATURES = (
    "n_variants",
    "score_range",
    "score_sd",
    "score_iqr",
    "median_distance_to_threshold",
    "fraction_above_threshold",
    "straddles_threshold",
    "cds_length",
    "mutation_count",
)
SEED = 1729


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def provenance(sources: Iterable[Path], **extra: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "generated_utc": now(),
        "git_sha": git_sha(),
        "source_files": [rel(path) for path in sources],
    }
    block.update(extra)
    return block


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def short_variant(value: str) -> str | None:
    text = value.strip()
    if text.startswith("p."):
        text = text[2:]
    if len(text) >= 3 and text[0].isalpha() and text[-1].isalpha() and text[1:-1].isdigit():
        return text
    three = {
        "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
        "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
        "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
        "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    }
    if len(text) >= 7 and text[:3] in three and text[-3:] in three and text[3:-3].isdigit():
        return f"{three[text[:3]]}{text[3:-3]}{three[text[-3:]]}"
    return None


def frozen_threshold() -> float:
    for line in FROZEN_CONFIG.read_text().splitlines():
        if "am_pathogenicity_cutoff" in line:
            return float(line.split(":", 1)[1].strip())
        if line.strip().startswith("esm1b_cutoff:"):
            # The AlphaMissense evidence contract stores -am_pathogenicity so
            # the legacy low-is-damaging validator comparison stays valid.
            return abs(float(line.split(":", 1)[1].strip()))
    raise RuntimeError(f"am_pathogenicity_cutoff not found in {FROZEN_CONFIG}")


def load_am_by_gene(genes: set[str] | None = None) -> tuple[dict[str, dict[str, float]], dict[str, int], dict[str, str]]:
    scores: dict[str, dict[str, float]] = {}
    lengths: dict[str, int] = {}
    accessions: dict[str, str] = {}
    for path in sorted(AM_DIR.glob("*_aa_substitutions.csv")):
        stem = path.name.removesuffix("_aa_substitutions.csv")
        try:
            gene, accession = stem.rsplit("_", 1)
        except ValueError:
            continue
        gene = gene.upper()
        if genes is not None and gene not in genes:
            continue
        table: dict[str, float] = {}
        max_position = 0
        with path.open(newline="", encoding="utf-8", errors="replace") as stream:
            for row in csv.DictReader(stream):
                variant = (row.get("protein_variant") or "").strip()
                try:
                    table[variant] = float(row["am_pathogenicity"])
                    max_position = max(max_position, int(variant[1:-1]))
                except (KeyError, TypeError, ValueError):
                    continue
        if table:
            scores[gene] = table
            lengths[gene] = max_position
            accessions[gene] = accession
    return scores, lengths, accessions


def parse_position(value: str, short: str) -> int | None:
    head = value.strip().split("/", 1)[0]
    if head.isdigit():
        return int(head)
    if short[1:-1].isdigit():
        return int(short[1:-1])
    return None


def load_gbm_variants() -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], list[str]]:
    observations: dict[tuple[str, str], int] = defaultdict(int)
    positions: dict[tuple[str, str], int] = {}
    mutation_count: dict[str, int] = defaultdict(int)
    deficient: set[str] = set()
    with GBM_JOIN.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("alteration_type") != "missense":
                continue
            gene = (row.get("gene_symbol") or "").upper()
            short = short_variant(row.get("HGVSp_Short") or "")
            if not gene or not short:
                continue
            mutation_count[gene] += 1
            key = (gene, short)
            # This intentionally matches the shipped v2 panel builder: recurrence
            # is counted from mutation observations in the patient-level join.
            # A few source MAF records are duplicated within a patient; changing
            # this to a distinct-patient count fails the mandated 282-gene gate.
            observations[key] += 1
            position = parse_position(row.get("Protein_position") or "", short)
            if position is not None:
                positions[key] = position
    am, _, _ = load_am_by_gene({gene for gene, _ in observations})
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (gene, variant), count in observations.items():
        if gene not in am or variant not in am[gene]:
            deficient.add(gene)
            continue
        grouped[gene].append(
            {
                "variant": variant,
                "score": am[gene][variant],
                "position": positions.get((gene, variant), int(variant[1:-1])),
                "patient_count": count,
            }
        )
    for variants in grouped.values():
        variants.sort(key=lambda row: (row["position"], row["variant"]))
    return dict(grouped), dict(mutation_count), sorted(deficient - set(grouped))


def load_maf_variants(path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int], list[str]]:
    observations: dict[tuple[str, str], int] = defaultdict(int)
    positions: dict[tuple[str, str], int] = {}
    mutation_count: dict[str, int] = defaultdict(int)
    deficient: set[str] = set()
    with path.open(newline="", encoding="utf-8", errors="replace") as stream:
        reader = csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t")
        for row in reader:
            if row.get("Variant_Classification") != "Missense_Mutation":
                continue
            gene = (row.get("Hugo_Symbol") or "").upper()
            short = short_variant(row.get("HGVSp_Short") or "")
            if not gene or not short:
                continue
            mutation_count[gene] += 1
            key = (gene, short)
            observations[key] += 1
            position = parse_position(row.get("Protein_position") or "", short)
            if position is not None:
                positions[key] = position
    am, _, _ = load_am_by_gene({gene for gene, _ in observations})
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (gene, variant), count in observations.items():
        if gene not in am or variant not in am[gene]:
            deficient.add(gene)
            continue
        grouped[gene].append(
            {
                "variant": variant,
                "score": am[gene][variant],
                "position": positions.get((gene, variant), int(variant[1:-1])),
                "patient_count": count,
            }
        )
    for variants in grouped.values():
        variants.sort(key=lambda row: (row["position"], row["variant"]))
    return dict(grouped), dict(mutation_count), sorted(deficient - set(grouped))


def choose_status(variants: list[dict[str, Any]], threshold: float) -> dict[str, bool]:
    recurrent = min(
        variants,
        key=lambda row: (-row["patient_count"], int(row["position"]), row["variant"]),
    )
    highest = max(variants, key=lambda row: (row["score"], -int(row["position"]), row["variant"]))
    lowest = min(variants, key=lambda row: (row["score"], int(row["position"]), row["variant"]))
    first = min(variants, key=lambda row: (int(row["position"]), row["variant"]))
    scores = [row["score"] for row in variants]
    return {
        RULES[0]: recurrent["score"] >= threshold,
        RULES[1]: highest["score"] >= threshold,
        RULES[2]: lowest["score"] >= threshold,
        RULES[3]: first["score"] >= threshold,
        RULES[4]: any(score >= threshold for score in scores),
        RULES[5]: all(score >= threshold for score in scores),
    }


def confirmed_sets(grouped: dict[str, list[dict[str, Any]]], threshold: float) -> dict[str, set[str]]:
    result = {rule: set() for rule in RULES}
    for gene, variants in grouped.items():
        for rule, passed in choose_status(variants, threshold).items():
            if passed:
                result[rule].add(gene)
    return result


def jaccard_matrix(sets: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    return {
        left: {
            right: round(len(sets[left] & sets[right]) / len(sets[left] | sets[right]), 6)
            if sets[left] | sets[right]
            else 1.0
            for right in RULES
        }
        for left in RULES
    }


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "text.color": PALETTE["dark_slate"],
            "axes.labelcolor": PALETTE["dark_slate"],
            "axes.edgecolor": PALETTE["dark_slate"],
            "xtick.color": PALETTE["dark_slate"],
            "ytick.color": PALETTE["dark_slate"],
            "pdf.fonttype": 42,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(AUDIT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def phase1(grouped: dict[str, list[dict[str, Any]]], deficient: list[str]) -> dict[str, Any]:
    checkpoint = confirmed_sets(grouped, 0.564)
    if len(checkpoint[RULES[0]]) != 282:
        raise RuntimeError(
            f"GATE 1 STOP: R1 at 0.564 produced {len(checkpoint[RULES[0]])}, expected exactly 282"
        )
    thresholds = [round(value, 2) for value in np.arange(0.20, 0.901, 0.05)]
    cells: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    sets_by_threshold: dict[float, dict[str, set[str]]] = {}
    for threshold in thresholds:
        sets = confirmed_sets(grouped, threshold)
        sets_by_threshold[threshold] = sets
        straddling = sum(
            len(variants) > 1
            and min(row["score"] for row in variants) < threshold <= max(row["score"] for row in variants)
            for variants in grouped.values()
        )
        counts = [len(sets[rule]) for rule in RULES]
        for rule in RULES:
            cells.append(
                {
                    "threshold": threshold,
                    "rule": rule,
                    "confirmed_gene_count": len(sets[rule]),
                    "confirmed_genes": sorted(sets[rule]),
                    "multi_variant_genes_straddling_threshold": int(straddling),
                }
            )
        summaries.append(
            {
                "threshold": threshold,
                "pairwise_jaccard": jaccard_matrix(sets),
                "min_confirmed_count": min(counts),
                "max_confirmed_count": max(counts),
                "fold_spread": round(max(counts) / min(counts), 6) if min(counts) else None,
                "all_six_agree_count": len(set.intersection(*(sets[rule] for rule in RULES))),
            }
        )
    folds = [row["fold_spread"] for row in summaries]
    artifact = {
        "provenance": provenance(
            [GBM_JOIN, FROZEN_CONFIG],
            alphamissense_glob="data/external/alphamissense/*_aa_substitutions.csv",
            rule_engine="scripts/run_pi_revision_analyses.py",
            r1_recurrence_policy=(
                "mutation-observation count in the v2 patient-level join, matching the shipped "
                "panel builder and required 282-gene checkpoint; source-row duplicates are retained"
            ),
        ),
        "integer_position_comparison": True,
        "checkpoint": {"threshold": 0.564, "rule": RULES[0], "confirmed_gene_count": 282, "passed": True},
        "genes_with_scored_missense": len(grouped),
        "data_deficient_genes": deficient,
        "cells": cells,
        "threshold_summary": summaries,
        "tab_sweep_summary": [
            {key: row[key] for key in ("threshold", "min_confirmed_count", "max_confirmed_count", "fold_spread", "all_six_agree_count")}
            for row in summaries
        ],
        "claims": {
            "fold_spread_above_2x_full_range": all(value is not None and value > 2 for value in folds),
            "thresholds_below_1_5x": [row["threshold"] for row in summaries if row["fold_spread"] is not None and row["fold_spread"] < 1.5],
        },
    }
    write_json(AUDIT / "threshold_rule_sweep.json", artifact)

    style()
    matrix = np.array([[len(sets_by_threshold[t][rule]) for t in thresholds] for rule in RULES])
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("team_green", [PALETTE["light_green"], PALETTE["mid_green"], PALETTE["dark_green"]])
    image = ax.imshow(matrix, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(thresholds)), [f"{t:.2f}" for t in thresholds], rotation=45, ha="right")
    ax.set_yticks(range(len(RULES)), [rule.split("_", 1)[0] for rule in RULES])
    ax.set_xlabel("AlphaMissense pathogenicity threshold")
    ax.set_ylabel("Representative-variant rule")
    ax.axvline((0.564 - 0.20) / 0.05, color=PALETTE["dark_slate"], linewidth=1.2)
    fig.colorbar(image, ax=ax, label="Confirmed genes")
    save(fig, "fig_sweep_heatmap.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.plot(thresholds, folds, color=PALETTE["dark_green"], marker="o", markersize=3)
    ax.axvline(0.564, color=PALETTE["dark_slate"], linewidth=1.2)
    ax.axhline(2.0, color=PALETTE["mid_slate"], linewidth=1.0)
    ax.set(xlabel="AlphaMissense pathogenicity threshold", ylabel="Fold-spread (max / min)")
    save(fig, "fig_sweep_spread.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    overlap = [row["pairwise_jaccard"][RULES[1]][RULES[2]] for row in summaries]
    ax.plot(thresholds, overlap, color=PALETTE["dark_green"], marker="o", markersize=3)
    ax.axvline(0.564, color=PALETTE["dark_slate"], linewidth=1.2)
    ax.set(xlabel="AlphaMissense pathogenicity threshold", ylabel="R2 vs R3 Jaccard")
    save(fig, "fig_sweep_jaccard.pdf")
    return artifact


def feature_rows(
    grouped: dict[str, list[dict[str, Any]]], mutation_count: dict[str, int], threshold: float
) -> list[dict[str, Any]]:
    _, lengths, _ = load_am_by_gene()
    rows: list[dict[str, Any]] = []
    for gene, variants in sorted(grouped.items()):
        values = np.array([row["score"] for row in variants], dtype=float)
        statuses = choose_status(variants, threshold)
        row: dict[str, Any] = {
            "gene": gene,
            "n_variants": len(values),
            "score_range": float(values.max() - values.min()),
            "score_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "score_iqr": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
            "median_distance_to_threshold": float(np.median(np.abs(values - threshold))),
            "fraction_above_threshold": float(np.mean(values >= threshold)),
            "straddles_threshold": int(values.min() < threshold <= values.max()),
            "cds_length": int(lengths[gene]),
            "mutation_count": int(mutation_count.get(gene, 0)),
            "verdict_unstable": int(len(set(statuses.values())) > 1),
        }
        rows.append(row)
    return rows


def coefficient_inference(model: Any, x_train: np.ndarray, y_train: np.ndarray, names: list[str]) -> list[dict[str, Any]]:
    scaler: StandardScaler = model.named_steps["standardscaler"]
    logistic: LogisticRegression = model.named_steps["logisticregression"]
    x_standard = scaler.transform(x_train)
    design = np.column_stack([np.ones(len(x_standard)), x_standard])
    probabilities = logistic.predict_proba(x_standard)[:, 1]
    weights = probabilities * (1 - probabilities)
    covariance = np.linalg.pinv(design.T @ (weights[:, None] * design))
    se = np.sqrt(np.clip(np.diag(covariance), 0, None))
    coefficients = np.r_[logistic.intercept_[0], logistic.coef_[0]]
    labels = ["intercept", *names]
    result = []
    for label, coefficient, standard_error in zip(labels, coefficients, se):
        z = coefficient / standard_error if standard_error > 0 else math.inf
        result.append(
            {
                "feature": label,
                "coefficient": float(coefficient),
                "standard_error": float(standard_error),
                "p_value": float(2 * stats.norm.sf(abs(z))),
            }
        )
    return result


def fit_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    names: list[str],
) -> tuple[Any, dict[str, Any]]:
    model = make_pipeline(StandardScaler(), LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000))
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predicted, observed = calibration_curve(y_test, probabilities, n_bins=10, strategy="quantile")
    fpr, tpr, thresholds = roc_curve(y_test, probabilities)
    return model, {
        "auroc": float(roc_auc_score(y_test, probabilities)),
        "auprc": float(average_precision_score(y_test, probabilities)),
        "coefficients": coefficient_inference(model, x_train, y_train, names),
        "calibration_bins": [
            {"mean_predicted": float(p), "fraction_positive": float(o)} for p, o in zip(predicted, observed)
        ],
        "roc": [
            {"fpr": float(a), "tpr": float(b), "threshold": None if math.isinf(c) else float(c)}
            for a, b, c in zip(fpr, tpr, thresholds)
        ],
        "probabilities": probabilities.tolist(),
    }


def phase2(grouped: dict[str, list[dict[str, Any]]], mutation_count: dict[str, int]) -> dict[str, Any]:
    threshold = frozen_threshold()
    rows = feature_rows(grouped, mutation_count, threshold)
    genes = np.array([row["gene"] for row in rows])
    y = np.array([row["verdict_unstable"] for row in rows], dtype=int)
    train_index, test_index = train_test_split(
        np.arange(len(rows)), test_size=0.40, random_state=SEED, stratify=y
    )
    model_specs = {
        "full": list(FEATURES),
        "no_straddle": [feature for feature in FEATURES if feature != "straddles_threshold"],
        "straddle_univariate": ["straddles_threshold"],
    }
    results: dict[str, Any] = {}
    predictions: dict[str, list[float]] = {}
    for label, names in model_specs.items():
        x = np.array([[float(row[name]) for name in names] for row in rows])
        _, result = fit_model(x[train_index], y[train_index], x[test_index], y[test_index], names)
        predictions[label] = result.pop("probabilities")
        results[label] = result
    held_out = []
    for offset, index in enumerate(test_index):
        held_out.append(
            {
                "gene": genes[index],
                "verdict_unstable": int(y[index]),
                **{f"{label}_probability": float(predictions[label][offset]) for label in model_specs},
            }
        )
    artifact = {
        "provenance": provenance(
            [GBM_JOIN, FROZEN_CONFIG],
            alphamissense_glob="data/external/alphamissense/*_aa_substitutions.csv",
            feature_policy="variant data only; no rule outcomes used as model features",
        ),
        "threshold": threshold,
        "seed": SEED,
        "split": {"train_fraction": 0.60, "test_fraction": 0.40, "train_n": len(train_index), "test_n": len(test_index)},
        "pool_size": len(rows),
        "pool_source_path": rel(GBM_JOIN),
        "pool_first_20": genes[:20].tolist(),
        "label_positive_count": int(y.sum()),
        "feature_rows": rows,
        "models": results,
        "held_out_predictions": held_out,
        "tab_vrs_coefficients": [
            {"model": label, **entry}
            for label in ("full", "no_straddle")
            for entry in results[label]["coefficients"]
        ],
    }
    print(f"pool_size={len(rows)}", flush=True)
    write_json(AUDIT / "vrs_metric.json", artifact)

    style()
    colors = {
        "full": PALETTE["dark_green"],
        "no_straddle": PALETTE["mid_green"],
        "straddle_univariate": PALETTE["mid_slate"],
    }
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    for label in model_specs:
        points = results[label]["roc"]
        ax.plot([p["fpr"] for p in points], [p["tpr"] for p in points], color=colors[label], label=f"{label} ({results[label]['auroc']:.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["light_slate"], linewidth=1)
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_vrs_roc.pdf")

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    for label in model_specs:
        points = results[label]["calibration_bins"]
        ax.plot([p["mean_predicted"] for p in points], [p["fraction_positive"] for p in points], marker="o", markersize=3, color=colors[label], label=label)
    ax.plot([0, 1], [0, 1], color=PALETTE["light_slate"], linewidth=1)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed instability fraction")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig_vrs_calibration.pdf")

    coefficient_rows = [row for row in results["no_straddle"]["coefficients"] if row["feature"] != "intercept"]
    coefficient_rows.sort(key=lambda row: abs(row["coefficient"]))
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.barh(
        [row["feature"].replace("_", " ") for row in coefficient_rows],
        [abs(row["coefficient"]) for row in coefficient_rows],
        color=PALETTE["dark_green"],
    )
    ax.set_xlabel("Absolute standardised coefficient (no-straddle model)")
    save(fig, "fig_vrs_features.pdf")
    return artifact


def disease_summary(
    disease: str,
    grouped: dict[str, list[dict[str, Any]]],
    threshold: float,
    deficient: list[str],
) -> dict[str, Any]:
    sets = confirmed_sets(grouped, threshold)
    multi = {gene: variants for gene, variants in grouped.items() if len(variants) > 1}
    ranges = np.array(
        [max(row["score"] for row in variants) - min(row["score"] for row in variants) for variants in multi.values()],
        dtype=float,
    )
    straddle = sum(
        min(row["score"] for row in variants) < threshold <= max(row["score"] for row in variants)
        for variants in grouped.values()
    )
    counts = {rule: len(sets[rule]) for rule in RULES}
    minimum, maximum = min(counts.values()), max(counts.values())
    r1 = sets[RULES[0]]
    all_six = set.intersection(*(sets[rule] for rule in RULES))
    return {
        "disease": disease,
        "scored_gene_count": len(grouped),
        "data_deficient_gene_count": len(deficient),
        "data_deficient_genes": deficient,
        "multi_variant_gene_count": len(multi),
        "multi_variant_fraction": len(multi) / len(grouped),
        "within_gene_score_range_percentiles": {
            f"p{percentile}": float(np.percentile(ranges, percentile)) for percentile in (10, 25, 50, 75, 90)
        },
        "straddle_count": int(straddle),
        "confirmed_count_by_rule": counts,
        "min_confirmed": minimum,
        "max_confirmed": maximum,
        "fold_spread": maximum / minimum if minimum else None,
        "pairwise_jaccard": jaccard_matrix(sets),
        "r1_confirmed_rule_dependent_fraction": 1 - len(r1 & all_six) / len(r1) if r1 else None,
        "confirmed_sets": {rule: sorted(sets[rule]) for rule in RULES},
        "range_ecdf_values": sorted(ranges.tolist()),
    }


def pooled_instability_model(
    grouped_by_disease: dict[str, dict[str, list[dict[str, Any]]]], threshold: float
) -> dict[str, Any]:
    diseases = list(grouped_by_disease)
    reference = diseases[0]
    names = ["score_range", "variant_count", "straddles_threshold"] + [
        f"disease_{disease}" for disease in diseases[1:]
    ]
    x_rows: list[list[float]] = []
    y: list[int] = []
    identities: list[dict[str, str]] = []
    for disease, grouped in grouped_by_disease.items():
        for gene, variants in sorted(grouped.items()):
            scores = np.array([row["score"] for row in variants], dtype=float)
            status = choose_status(variants, threshold)
            straddles = int(scores.min() < threshold <= scores.max())
            x_rows.append(
                [float(scores.max() - scores.min()), float(len(scores)), float(straddles)]
                + [float(disease == other) for other in diseases[1:]]
            )
            y.append(int(len(set(status.values())) > 1))
            identities.append({"disease": disease, "gene": gene})
    x = np.asarray(x_rows, dtype=float)
    target = np.asarray(y, dtype=int)
    model = make_pipeline(StandardScaler(), LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000))
    model.fit(x, target)
    probabilities = model.predict_proba(x)[:, 1]
    return {
        "scope": "gene-level pooled across diseases; disease fixed effects; disease-level summaries are descriptive only",
        "reference_disease": reference,
        "n_gene_disease_rows": len(target),
        "positive_instability_rows": int(target.sum()),
        "auroc_apparent_in_sample": float(roc_auc_score(target, probabilities)),
        "coefficients": coefficient_inference(model, x, target, names),
        "features": names,
    }


def phase3(gbm_grouped: dict[str, list[dict[str, Any]]], gbm_deficient: list[str]) -> dict[str, Any]:
    threshold = frozen_threshold()
    # Cross-disease downloads add AlphaMissense proteins to the shared cache.
    # Keep GBM on the exact 1,082-gene universe used for the already-completed
    # Phase 1/2 analyses so that acquiring contrast data cannot rewrite the
    # frozen reference cohort after the fact.
    vrs_artifact = json.loads((AUDIT / "vrs_metric.json").read_text())
    frozen_gbm_genes = {row["gene"] for row in vrs_artifact["feature_rows"]}
    gbm_grouped = {gene: variants for gene, variants in gbm_grouped.items() if gene in frozen_gbm_genes}
    if set(gbm_grouped) != frozen_gbm_genes:
        missing = sorted(frozen_gbm_genes - set(gbm_grouped))
        raise RuntimeError(f"frozen GBM scored universe is incomplete: {missing[:20]}")
    cohort_paths = {
        "SKCM": ROOT / "data/external/cbioportal/skcm_tcga_pan_can_atlas_2018/data_mutations.txt",
        "LUAD": ROOT / "data/external/cbioportal/luad_tcga_pan_can_atlas_2018/data_mutations.txt",
    }
    grouped_by_disease = {"GBM": gbm_grouped}
    deficient_by_disease = {"GBM": gbm_deficient}
    for disease, path in cohort_paths.items():
        grouped, _, deficient = load_maf_variants(path)
        grouped_by_disease[disease] = grouped
        deficient_by_disease[disease] = deficient
        print(f"{disease} scored genes={len(grouped)} data_deficient_genes={len(deficient)}", flush=True)
    summaries = {
        disease: disease_summary(disease, grouped, threshold, deficient_by_disease[disease])
        for disease, grouped in grouped_by_disease.items()
    }
    spread_order = sorted(summaries, key=lambda disease: summaries[disease]["within_gene_score_range_percentiles"]["p50"])
    fold_order = sorted(summaries, key=lambda disease: summaries[disease]["fold_spread"])
    table = []
    for disease, row in summaries.items():
        table.append(
            {
                "disease": disease,
                "scored_genes": row["scored_gene_count"],
                "multi_variant_fraction": row["multi_variant_fraction"],
                "median_range": row["within_gene_score_range_percentiles"]["p50"],
                "straddle_count": row["straddle_count"],
                "min_confirmed": row["min_confirmed"],
                "max_confirmed": row["max_confirmed"],
                "fold_spread": row["fold_spread"],
                "r2_vs_r3_jaccard": row["pairwise_jaccard"][RULES[1]][RULES[2]],
            }
        )
    artifact = {
        "provenance": provenance(
            [GBM_JOIN, FROZEN_CONFIG, *cohort_paths.values(), AUDIT / "vrs_metric.json", AUDIT / "cross_disease_integrity.json", AUDIT / "alphamissense_contrast_fetch.json"],
            alphamissense_glob="data/external/alphamissense/*_aa_substitutions.csv",
            rule_engine="scripts/run_pi_revision_analyses.py",
        ),
        "threshold": threshold,
        "gbm_universe_freeze": {
            "scored_gene_count": len(frozen_gbm_genes),
            "source": "reports/cpu-run/audit/vrs_metric.json feature_rows",
            "reason": "prevent contrast-cohort AlphaMissense acquisition from changing the completed GBM reference analysis",
        },
        "diseases": summaries,
        "pooled_gene_level_instability_model": pooled_instability_model(grouped_by_disease, threshold),
        "tab_cross_disease": table,
        "claims": {
            "gbm_2_59x_replicates": abs(summaries["GBM"]["fold_spread"] - 2.59) < 0.01,
            "gbm_fold_spread": summaries["GBM"]["fold_spread"],
            "disease_summary_is_descriptive_only": True,
            "score_spread_order_low_to_high": spread_order,
            "fold_spread_order_low_to_high": fold_order,
            "ordering_matches_spread_hypothesis": spread_order == fold_order,
        },
    }
    write_json(AUDIT / "cross_disease_multiverse.json", artifact)

    style()
    disease_order = ["GBM", "SKCM", "LUAD"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    bars = ax.bar(
        disease_order,
        [summaries[disease]["fold_spread"] for disease in disease_order],
        color=[PALETTE["dark_green"], PALETTE["mid_green"], PALETTE["light_green"]],
        edgecolor=PALETTE["dark_slate"],
    )
    for bar, disease in zip(bars, disease_order):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"multi {summaries[disease]['multi_variant_fraction']:.1%}",
            ha="center", va="bottom", fontsize=8, color=PALETTE["dark_slate"],
        )
    ax.set_ylabel("Fold-spread across six rules")
    save(fig, "fig_cross_disease_spread.pdf")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    colors = [PALETTE["dark_green"], PALETTE["mid_green"], PALETTE["mid_slate"]]
    for disease, color in zip(disease_order, colors):
        values = np.asarray(summaries[disease]["range_ecdf_values"])
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", color=color, label=disease)
    ax.set(xlabel="Within-gene AlphaMissense score range", ylabel="ECDF")
    ax.legend(frameon=False)
    save(fig, "fig_cross_disease_ecdf.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), sharex=True, sharey=True)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("team_green", [PALETTE["light_green"], PALETTE["dark_green"]])
    for ax, disease in zip(axes, disease_order):
        matrix = np.array([[summaries[disease]["pairwise_jaccard"][left][right] for right in RULES] for left in RULES])
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap)
        ax.set_title(disease)
        ax.set_xticks(range(6), [f"R{i}" for i in range(1, 7)], rotation=45)
        ax.set_yticks(range(6), [f"R{i}" for i in range(1, 7)])
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Jaccard", shrink=0.78)
    save(fig, "fig_cross_disease_jaccard.pdf")
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("1", "2", "3", "1-2"), default="1-2")
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    grouped, mutation_count, deficient = load_gbm_variants()
    print(f"GBM scored genes={len(grouped)} data_deficient_genes={len(deficient)}", flush=True)
    if args.phase in ("1", "1-2"):
        result = phase1(grouped, deficient)
        print(json.dumps({"gate": 1, "checkpoint": result["checkpoint"], "claims": result["claims"]}, indent=2))
    if args.phase in ("2", "1-2"):
        result = phase2(grouped, mutation_count)
        print(
            json.dumps(
                {"gate": 2, "aurocs": {name: model["auroc"] for name, model in result["models"].items()}},
                indent=2,
            )
        )
    if args.phase == "3":
        result = phase3(grouped, deficient)
        print(json.dumps({"gate": 3, "claims": result["claims"], "table": result["tab_cross_disease"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
