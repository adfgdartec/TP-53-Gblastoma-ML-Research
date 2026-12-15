#!/usr/bin/env python3
"""Part B (mentor review of 10 November 2026): expression- and variance-matched
null panels for the 120-gene six-rule panel comparison.

Reuses ``scripts/run_size_controlled_classification.py`` unchanged: its
model-eligible universe, its stored rule draws, its worker initialiser and its
scoring path ``_COHORT.macro_f1(genes, PROBE_SEED)``. Scores are therefore
directly comparable with ``reports/cpu-run/audit/size_controlled_classification.json``.

Stages (run in order):
  build   gene covariates (B1), support check (B2), every matched/restricted panel (B3/B4)
  score   score pending panels with the frozen scGPT pass (B5); resumable checkpoint
  report  statistics (B6), pooled regression (B7), diagnostic plots (B8)

Usage:
  .venv-scgpt/bin/python scripts/run_expression_matched_classification_2026-11-11.py build
  .venv-scgpt/bin/python scripts/run_expression_matched_classification_2026-11-11.py score --workers 9 \
      --designs primary gene32_pool1171 gene32_pool1534 ii i iii
  .venv-scgpt/bin/python scripts/run_expression_matched_classification_2026-11-11.py report

No existing artifact is modified. The old size-controlled checkpoint is read only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_size_controlled_classification as sc  # noqa: E402  (sets thread env vars)

import numpy as np  # noqa: E402

OUT = ROOT / "reports/mentor_revision_2026-11-11"
SUFFIX = "_2026-11-11"
COVARIATES = OUT / f"gene_expression_covariates{SUFFIX}.json"
PLAN = OUT / f"expression_matched_panels{SUFFIX}.json"
CHECKPOINT = OUT / f"expression_matched_checkpoint{SUFFIX}.jsonl"
RESULT = OUT / f"expression_matched_classification{SUFFIX}.json"
PANEL32 = sc.AUDIT / "validator_on_panel_32.json"
CHECK32 = sc.AUDIT / "validator_on_32_expression_variance_null.json"
COMBINED_SPLIT = ROOT / "splits/combined_full_cohort_neftel_patient_splits.json"
MATCH_SEED = 260918
BOOT_SEED = 1729
N_BOOT = 10_000
CALIPER_SD = 0.25
RULES = (
    "R1_most_recurrent", "R2_highest_pathogenicity", "R3_lowest_pathogenicity",
    "R4_lowest_integer_position", "R5_any_variant_passes", "R6_all_variants_pass",
)
DESIGNS = {
    "primary": {"covariates": ["log_mean", "log_variance"], "description": "Mahalanobis on (log mean, log variance), pooled covariance over the 1,566-gene universe; paired to the stored rule draws"},
    "i": {"covariates": ["log_mean"], "description": "matching on log mean expression only (distance = absolute difference / pooled SD); paired to the stored rule draws"},
    "ii": {"covariates": ["log_mean", "log_variance", "detection_rate"], "description": "Mahalanobis on (log mean, log variance, detection rate), pooled covariance over the 1,566-gene universe; paired to the stored rule draws"},
    "iii": {"covariates": ["log_mean", "log_variance"], "description": "common support: rule genes and pool restricted to the pool's 2.5th-97.5th percentile of mean expression; rule panels redrawn with seed 260918; each paired to a primary-design (Mahalanobis log mean, log variance) matched null from the restricted pool"},
}


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


# ---------------------------------------------------------------- B1 covariates
def train_mask_for(split_path: Path, patients: np.ndarray) -> np.ndarray:
    from baselines.base import load_patient_splits

    split = load_patient_splits(split_path, 0)
    return np.isin(patients, list(split.train))


def gene_covariates(cfg: dict[str, Any], eligible: list[str]) -> dict[str, Any]:
    import anndata as ad

    data = ad.read_h5ad(ROOT / cfg["cell_data_path"], backed="r")
    available = [str(g).upper() for g in data.var_names]
    index = {gene: i for i, gene in enumerate(available)}
    patients = data.obs[str(cfg["patient_id_column"])].astype(str).to_numpy()
    states = data.obs[str(cfg["state_key"])].astype(str).to_numpy()
    mask_probe = train_mask_for(ROOT / cfg["split_file"], patients)
    mask_combined = train_mask_for(COMBINED_SPLIT, patients)
    positions = [index[g] for g in eligible]
    order = np.argsort(positions)
    sorted_positions = [positions[i] for i in order]
    block = np.asarray(data.X[:, sorted_positions], dtype=np.float64)
    data.file.close()
    columns = np.empty_like(block)
    columns[:, order] = block

    def stats_for(mask: np.ndarray) -> dict[str, dict[str, float]]:
        train = columns[mask]
        means = train.mean(axis=0)
        variances = train.var(axis=0)  # ddof=0, as scripts/run_matched_null.py:gene_statistics
        detection = (train > 0).mean(axis=0)
        return {gene: {"mean": float(means[i]), "variance": float(variances[i]), "detection_rate": float(detection[i])}
                for i, gene in enumerate(eligible)}

    probe = stats_for(mask_probe)
    combined = stats_for(mask_combined)
    zero_mean = sorted(g for g, v in probe.items() if v["mean"] <= 0 or v["variance"] <= 0)
    if zero_mean:
        raise RuntimeError(f"genes with zero training mean or variance; log undefined: {zero_mean[:20]} (n={len(zero_mean)})")
    for value in probe.values():
        value["log_mean"] = float(np.log(value["mean"]))
        value["log_variance"] = float(np.log(value["variance"]))
    train_states = states[mask_probe]
    return {
        "provenance": {
            "generated_utc": now(), "git_sha": git_sha(),
            "source_files": [cfg["cell_data_path"], cfg["split_file"], str(COMBINED_SPLIT.relative_to(ROOT)),
                             "data/pilot/internal_candidate_universe.jsonl", cfg["vocabulary_path"]],
            "cell_data_sha256_from_manifest": "see data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.json",
        },
        "definition": {
            "matrix": "AnnData .X of the cohort file read by scripts/run_shuffled_control_fast.py:Cohort (the matrix the probe sees; values are log-transformed normalised expression)",
            "cells": "training-patient cells of splits/patient_splits.json fold 0 (the split used by the 120-gene scorer); every cell in this cohort carries a malignant state label (AC/MES/NPC/OPC)",
            "mean": "arithmetic mean over training cells",
            "variance": "population variance (ddof=0) over training cells, as scripts/run_matched_null.py:gene_statistics",
            "detection_rate": "fraction of training cells with expression > 0",
            "log_mean": "natural log of mean", "log_variance": "natural log of variance",
            "same_as_32_gene_check": "mean and variance definitions are identical to scripts/run_matched_null.py:gene_statistics; that check used the training patients of splits/combined_full_cohort_neftel_patient_splits.json, which are reported separately under combined_split_training_stats",
        },
        "n_training_cells": int(mask_probe.sum()),
        "n_training_patients": int(len(set(patients[mask_probe]))),
        "training_state_counts": {s: int((train_states == s).sum()) for s in sorted(set(train_states))},
        "n_genes": len(eligible),
        "genes": probe,
        "combined_split_training_stats": {"n_training_cells": int(mask_combined.sum()), "genes": combined},
    }


# ---------------------------------------------------------------- B2 support
def summary(values: np.ndarray) -> dict[str, float]:
    q = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    return {"min": float(q[0]), "q1": float(q[1]), "median": float(q[2]), "q3": float(q[3]), "max": float(q[4]),
            "mean": float(values.mean()), "n": int(len(values))}


def smd(a: np.ndarray, b: np.ndarray) -> float:
    return float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))


# ---------------------------------------------------------------- B3/B4 matching
def matrix_of(genes: list[str], cov: dict[str, dict[str, float]], names: list[str]) -> np.ndarray:
    return np.array([[cov[g][n] for n in names] for g in genes], dtype=float)


def match_panel(targets: list[str], pool: list[str], cov: dict[str, dict[str, float]], names: list[str],
                inverse: np.ndarray, sds: dict[str, float], rng: np.random.Generator) -> tuple[list[str], list[dict[str, Any]]]:
    """Greedy nearest-neighbour matching without replacement within one panel.

    Targets are visited in a random permutation (as scripts/run_matched_null.py);
    exact distance ties are broken uniformly at random with the same generator.
    """
    pool_x = matrix_of(pool, cov, names)
    available = np.ones(len(pool), dtype=bool)
    chosen: list[str] = []
    pairs: list[dict[str, Any]] = []
    for position in rng.permutation(len(targets)):
        target = targets[position]
        delta = pool_x - matrix_of([target], cov, names)[0]
        distance = np.sqrt(np.einsum("ij,jk,ik->i", delta, inverse, delta))
        distance[~available] = np.inf
        best = distance.min()
        ties = np.flatnonzero(distance <= best + 1e-12)
        pick = int(ties[0] if len(ties) == 1 else rng.choice(ties))
        available[pick] = False
        partner = pool[pick]
        chosen.append(partner)
        sd_gaps = {n: float(abs(cov[target][n] - cov[partner][n]) / sds[n]) for n in ("log_mean", "log_variance", "detection_rate")}
        pairs.append({"rule_gene": target, "null_gene": partner, "distance": float(distance[pick]),
                      "abs_sd_gap": sd_gaps, "tie_count": int(len(ties)),
                      "outside_caliper": bool(any(sd_gaps[n] > CALIPER_SD for n in names))})
    return sorted(chosen), pairs


def build(args: argparse.Namespace) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = sc.config()
    eligible = sc.eligible_universe(cfg)
    stored = json.loads(sc.OUTPUT.read_text())
    eligible_set = set(eligible)
    sensitivity = json.loads((sc.AUDIT / "variant_selection_sensitivity.json").read_text())["confirmed_sets"]
    name_map = {"R4_lowest_integer_position": "R4_first_by_coordinate"}
    rule_sets = {r: sorted(set(sensitivity[name_map.get(r, r)]) & eligible_set) for r in RULES}
    union = set().union(*map(set, rule_sets.values()))
    pool = sorted(eligible_set - union)
    assert len(pool) == stored["pool_size"] == 1171 and pool[:20] == stored["pool_first_20"]
    assert {r: len(v) for r, v in rule_sets.items()} == stored["effective_sizes_by_rule"]

    if COVARIATES.exists():
        covariates = json.loads(COVARIATES.read_text())
    else:
        covariates = gene_covariates(cfg, eligible)
        # A7 definition check: the 32-gene panel and its 1,534-gene pool on the combined split.
        panel32 = sorted(json.loads(PANEL32.read_text()))
        comb = covariates["combined_split_training_stats"]["genes"]
        pool1534 = sorted(eligible_set - set(panel32))
        stored32 = json.loads(CHECK32.read_text())["balance"]
        covariates["definition_check_against_32_gene_artifact"] = {
            "artifact": str(CHECK32.relative_to(ROOT)),
            "recomputed_panel_mean_expression": float(np.mean([comb[g]["mean"] for g in panel32])),
            "stored_panel_mean_expression": stored32["panel_mean_expression"],
            "recomputed_pool_mean_expression": float(np.mean([comb[g]["mean"] for g in pool1534])),
            "stored_pool_mean_expression": stored32["pool_mean_expression"],
            "recomputed_panel_mean_variance": float(np.mean([comb[g]["variance"] for g in panel32])),
            "stored_panel_mean_variance": stored32["panel_mean_variance"],
            "recomputed_pool_mean_variance": float(np.mean([comb[g]["variance"] for g in pool1534])),
            "stored_pool_mean_variance": stored32["pool_mean_variance"],
            "pool_size": len(pool1534),
        }
        write_new(COVARIATES, covariates)
    cov = covariates["genes"]
    names_all = ["log_mean", "log_variance", "detection_rate"]
    universe_x = matrix_of(eligible, cov, names_all)
    sds = {n: float(universe_x[:, i].std(ddof=1)) for i, n in enumerate(names_all)}
    pooled_cov = {
        "primary": np.cov(universe_x[:, :2], rowvar=False),
        "i": np.array([[universe_x[:, 0].var(ddof=1)]]),
        "ii": np.cov(universe_x, rowvar=False),
    }
    pooled_cov["iii"] = pooled_cov["primary"]

    # B2 support check.
    pool_mean_expr = np.array([cov[g]["mean"] for g in pool])
    p95, p99 = np.percentile(pool_mean_expr, [95, 99])
    support = {"pool": {n: summary(np.array([cov[g][n] for g in pool])) for n in ("mean", "variance", "detection_rate", "log_mean", "log_variance")},
               "pool_size": len(pool), "pool_mean_expression_p95": float(p95), "pool_mean_expression_p99": float(p99),
               "smd_definition": "(mean_set - mean_pool) / sqrt((var_set + var_pool) / 2), sample variances", "rules": {}}
    for rule in RULES:
        genes = rule_sets[rule]
        row = {n: summary(np.array([cov[g][n] for g in genes])) for n in ("mean", "variance", "detection_rate", "log_mean", "log_variance")}
        row["smd_vs_pool"] = {n: smd(np.array([cov[g][n] for g in genes]), np.array([cov[g][n] for g in pool]))
                              for n in ("log_mean", "log_variance", "detection_rate", "mean", "variance")}
        expr = np.array([cov[g]["mean"] for g in genes])
        row["genes_above_pool_p95_mean_expression"] = int((expr > p95).sum())
        row["genes_above_pool_p99_mean_expression"] = int((expr > p99).sum())
        row["n"] = len(genes)
        support["rules"][rule] = row

    plan: dict[str, Any] = {"designs": {}, "support": support, "covariate_sd_over_universe": sds,
                            "pooled_covariance_over_universe": {k: v.tolist() for k, v in pooled_cov.items()}}
    # B3 + B4 (i), (ii): paired to the stored rule draws.
    for design in ("primary", "i", "ii"):
        names = DESIGNS[design]["covariates"]
        inverse = np.linalg.inv(pooled_cov[design])
        rng = np.random.default_rng(MATCH_SEED)
        groups = {}
        for rule in RULES:
            rows = []
            for draw in stored["draws"][rule]:
                genes, pairs = match_panel(draw["genes"], pool, cov, names, inverse, sds, rng)
                rows.append({"draw": draw["draw"], "rule_panel_hash": draw["panel_hash"], "genes": genes,
                             "panel_hash": sc.panel_hash(genes), "pairs": pairs})
            groups[rule] = rows
        plan["designs"][design] = {"covariates": names, "description": DESIGNS[design]["description"],
                                   "pool_size": len(pool), "matched": groups}
        print(f"built design {design}", flush=True)

    # B4 (iii) common support.
    lo, hi = np.percentile(pool_mean_expr, [2.5, 97.5])
    in_support = lambda g: lo <= cov[g]["mean"] <= hi  # noqa: E731
    r_pool = [g for g in pool if in_support(g)]
    r_sets = {r: [g for g in rule_sets[r] if in_support(g)] for r in RULES}
    r_sizes = {r: len(v) for r, v in r_sets.items()}
    n_iii = sc.COMMON_N if min(r_sizes.values()) > sc.COMMON_N else min(r_sizes.values()) - 1
    py_rng = random.Random(MATCH_SEED)
    redraws = {r: [] for r in RULES}
    for rule in RULES:
        for index in range(1, sc.N_DRAWS + 1):
            genes = sorted(py_rng.sample(r_sets[rule], n_iii))
            redraws[rule].append({"draw": index, "genes": genes, "panel_hash": sc.panel_hash(genes)})
    r_null = []
    for index in range(1, sc.N_DRAWS + 1):
        genes = sorted(py_rng.sample(r_pool, n_iii))
        r_null.append({"draw": index, "genes": genes, "panel_hash": sc.panel_hash(genes)})
    names = DESIGNS["iii"]["covariates"]
    inverse = np.linalg.inv(pooled_cov["iii"])
    rng = np.random.default_rng(MATCH_SEED)
    matched_iii = {}
    for rule in RULES:
        rows = []
        for draw in redraws[rule]:
            genes, pairs = match_panel(draw["genes"], r_pool, cov, names, inverse, sds, rng)
            rows.append({"draw": draw["draw"], "rule_panel_hash": draw["panel_hash"], "genes": genes,
                         "panel_hash": sc.panel_hash(genes), "pairs": pairs})
        matched_iii[rule] = rows
    plan["designs"]["iii"] = {
        "covariates": names, "description": DESIGNS["iii"]["description"],
        "support_bounds_mean_expression": {"p2_5": float(lo), "p97_5": float(hi)},
        "restricted_pool_size": len(r_pool), "restricted_rule_sizes": r_sizes,
        "panel_size": n_iii, "panel_size_rule": "120 if every restricted rule set has at least 121 genes, else the smallest restricted size minus 1",
        "rule_draws": redraws, "unmatched_restricted_null": r_null, "matched": matched_iii,
        "draw_order": "random.Random(260918): 200 draws per rule in R1..R6 order, then 200 unmatched restricted-pool draws (mirrors the original script)",
    }
    print(f"built design iii (n={n_iii}, restricted sizes {r_sizes}, pool {len(r_pool)})", flush=True)

    # 32-gene check inside this framework.
    panel32 = sorted(json.loads(PANEL32.read_text()))
    for label, pool32 in (("gene32_pool1171", sorted(set(pool) - set(panel32))), ("gene32_pool1534", sorted(eligible_set - set(panel32)))):
        inverse = np.linalg.inv(pooled_cov["primary"])
        rng = np.random.default_rng(MATCH_SEED)
        rows = []
        for index in range(1, sc.N_DRAWS + 1):
            genes, pairs = match_panel(panel32, pool32, cov, ["log_mean", "log_variance"], inverse, sds, rng)
            rows.append({"draw": index, "genes": genes, "panel_hash": sc.panel_hash(genes), "pairs": pairs})
        plan["designs"][label] = {"covariates": ["log_mean", "log_variance"], "pool_size": len(pool32),
                                  "panel": panel32, "panel_hash": sc.panel_hash(panel32), "matched": rows,
                                  "description": "B3 matching of the 32-gene validator panel; 200 matched panels"}
    plan["provenance"] = {
        "generated_utc": now(), "git_sha": git_sha(),
        "inputs": [str(sc.OUTPUT.relative_to(ROOT)), "reports/cpu-run/audit/variant_selection_sensitivity.json",
                   str(COVARIATES.relative_to(ROOT)), str(PANEL32.relative_to(ROOT))],
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (sc.OUTPUT, sc.AUDIT / "variant_selection_sensitivity.json", COVARIATES, PANEL32)},
        "match_seed": MATCH_SEED, "caliper_sd": CALIPER_SD,
        "pool_size": len(pool), "pool_first_20": pool[:20], "eligible_universe_size": len(eligible),
        "matching": "greedy nearest neighbour without replacement within a panel; targets visited in a random permutation from numpy default_rng(260918), one generator per design consumed in rule then draw order; exact ties broken uniformly at random with the same generator",
    }
    write_new(PLAN, plan)
    print(json.dumps({"designs": list(plan["designs"]), "iii_panel_size": n_iii}, indent=2))
    return 0


# ---------------------------------------------------------------- B5 scoring
def load_cache() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    old = sc.load_checkpoint()  # read only: reports/cpu-run/audit/size_controlled_classification_checkpoint.jsonl
    new: dict[str, dict[str, Any]] = {}
    if CHECKPOINT.is_file():
        for line in CHECKPOINT.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                new[row["panel_hash"]] = row["result"]
    return old, new


def panels_for(plan: dict[str, Any], design: str) -> dict[str, list[str]]:
    block = plan["designs"][design]
    result: dict[str, list[str]] = {}
    for rows in block["matched"].values() if isinstance(block["matched"], dict) else [block["matched"]]:
        for row in rows:
            result[row["panel_hash"]] = row["genes"]
    if design == "iii":
        for rows in block["rule_draws"].values():
            for row in rows:
                result[row["panel_hash"]] = row["genes"]
        for row in block["unmatched_restricted_null"]:
            result[row["panel_hash"]] = row["genes"]
    if design.startswith("gene32"):
        result[block["panel_hash"]] = block["panel"]
    return result


def score(args: argparse.Namespace) -> int:
    plan = json.loads(PLAN.read_text())
    cfg = sc.config()
    old, new = load_cache()
    stored = json.loads(sc.OUTPUT.read_text())
    queue: list[tuple[str, list[str]]] = []
    seen = set(old) | set(new)
    # Determinism check: rescore three cached panels from the original experiment.
    verify = [stored["draws"]["R1_most_recurrent"][0], stored["draws"]["R3_lowest_pathogenicity"][0], stored["draws"]["common_null"][0]]
    verify_keys = {"verify:" + row["panel_hash"]: row for row in verify}
    if not any(k in new for k in verify_keys):
        queue.extend((k, row["genes"]) for k, row in verify_keys.items())
    for design in args.designs:
        for key, genes in panels_for(plan, design).items():
            if key not in seen:
                queue.append((key, genes))
                seen.add(key)
    print(f"pending={len(queue)} (old cache {len(old)}, new cache {len(new)})", flush=True)
    if not queue:
        return 0
    started = time.perf_counter()
    context = mp.get_context("spawn")
    with context.Pool(processes=args.workers, initializer=sc.initialise_worker, initargs=(cfg,)) as pool:
        for done, (key, result) in enumerate(pool.imap(sc.score_task, queue, chunksize=1), start=1):
            with CHECKPOINT.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"panel_hash": key, "result": result}, sort_keys=True) + "\n")
            if done % 25 == 0 or done == len(queue):
                rate = (time.perf_counter() - started) / done
                print(f"{now()} scored {done}/{len(queue)}; {rate:.1f}s per panel aggregate; eta {rate * (len(queue) - done) / 3600:.2f}h", flush=True)
    return 0


# ---------------------------------------------------------------- B6-B8 report
def holm(raw: dict[str, float]) -> dict[str, float]:
    return sc.holm(raw)


def bootstrap_ci(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def panel_cov_means(genes: list[str], cov: dict[str, dict[str, float]]) -> dict[str, float]:
    return {n: float(np.mean([cov[g][n] for g in genes])) for n in ("log_mean", "log_variance", "detection_rate")}


def report(args: argparse.Namespace) -> int:
    from scipy import stats
    import statsmodels.api as sm

    plan = json.loads(PLAN.read_text())
    covariates = json.loads(COVARIATES.read_text())
    cov = covariates["genes"]
    sds = plan["covariate_sd_over_universe"]
    stored = json.loads(sc.OUTPUT.read_text())
    old, new = load_cache()
    cache = {**old, **new}
    score_of = lambda key: cache[key]["macro_f1"] if key in cache else None  # noqa: E731
    verification = []
    for key, result in new.items():
        if key.startswith("verify:"):
            original = old[key.removeprefix("verify:")]
            verification.append({"panel_hash": key.removeprefix("verify:"), "rescored_macro_f1": result["macro_f1"],
                                 "stored_macro_f1": original["macro_f1"], "identical": result["macro_f1"] == original["macro_f1"]})
    common_null = np.array([row["macro_f1"] for row in stored["draws"]["common_null"]])
    designs_out: dict[str, Any] = {}
    for design in ("primary", "i", "ii", "iii"):
        block = plan["designs"][design]
        names = block["covariates"]
        if design == "iii":
            rule_rows = block["rule_draws"]
            unmatched = [score_of(r["panel_hash"]) for r in block["unmatched_restricted_null"]]
        else:
            rule_rows = stored["draws"]
            unmatched = common_null.tolist()
        rows_out = {}
        raw_p = {}
        complete = True
        for rule in RULES:
            rule_scores = [score_of(r["panel_hash"]) for r in rule_rows[rule]]
            null_scores = [score_of(r["panel_hash"]) for r in block["matched"][rule]]
            scored_pairs = [(a, b) for a, b in zip(rule_scores, null_scores) if a is not None and b is not None]
            pairs_total = len(rule_scores)
            if len(scored_pairs) < pairs_total or any(u is None for u in unmatched):
                complete = False
            gene_pairs = [p for row in block["matched"][rule] for p in row["pairs"]]
            balance = {"after_mean_abs_panel_smd": {}, "before_mean_abs_panel_smd": {}}
            for n in ("log_mean", "log_variance", "detection_rate"):
                after = [abs(panel_cov_means(r["genes"], cov)[n] - panel_cov_means(m["genes"], cov)[n]) / sds[n]
                         for r, m in zip(rule_rows[rule], block["matched"][rule])]
                null_rows = block["unmatched_restricted_null"] if design == "iii" else stored["draws"]["common_null"]
                before = [abs(panel_cov_means(r["genes"], cov)[n] - panel_cov_means(u["genes"], cov)[n]) / sds[n]
                          for r, u in zip(rule_rows[rule], null_rows)]
                balance["after_mean_abs_panel_smd"][n] = float(np.mean(after))
                balance["before_mean_abs_panel_smd"][n] = float(np.mean(before))
            balance["definition"] = "per paired panel: |mean covariate in rule panel - mean in null panel| / SD of that covariate over the 1,566-gene universe; averaged over the 200 pairs. 'before' pairs rule draw k with unmatched null draw k"
            balance["gene_pairs"] = len(gene_pairs)
            balance["gene_pairs_outside_caliper"] = int(sum(p["outside_caliper"] for p in gene_pairs))
            balance["share_gene_pairs_outside_caliper"] = float(np.mean([p["outside_caliper"] for p in gene_pairs]))
            balance["caliper_covariates"] = names
            balance["share_outside_caliper_by_covariate"] = {n: float(np.mean([p["abs_sd_gap"][n] > CALIPER_SD for p in gene_pairs]))
                                                            for n in ("log_mean", "log_variance", "detection_rate")}
            balance["median_match_distance"] = float(np.median([p["distance"] for p in gene_pairs]))
            balance["max_match_distance"] = float(np.max([p["distance"] for p in gene_pairs]))
            balance["pairs_with_ties"] = int(sum(p["tie_count"] > 1 for p in gene_pairs))
            row: dict[str, Any] = {"pairs_total": pairs_total, "pairs_scored": len(scored_pairs), "balance": balance}
            if scored_pairs:
                a = np.array([p[0] for p in scored_pairs]); b = np.array([p[1] for p in scored_pairs])
                diff = a - b
                unmatched_arr = np.array([u for u in unmatched if u is not None])
                row.update({
                    "rule_mean_f1": float(np.mean([s for s in rule_scores if s is not None])),
                    "matched_null_mean_f1": float(b.mean()),
                    "unmatched_null_mean_f1": float(unmatched_arr.mean()) if len(unmatched_arr) else None,
                    "paired_diff_mean": float(diff.mean()), "paired_diff_median": float(np.median(diff)),
                    "paired_diff_ci95_bootstrap": bootstrap_ci(diff),
                    "wilcoxon_statistic": float(stats.wilcoxon(a, b).statistic),
                    "wilcoxon_p_raw": float(stats.wilcoxon(a, b).pvalue),
                    "percentile_rule_mean_in_matched_null": float(np.mean(b < a.mean()) * 100),
                })
                unmatched_gap = row["rule_mean_f1"] - row["unmatched_null_mean_f1"] if row["unmatched_null_mean_f1"] is not None else None
                row["unmatched_gap"] = unmatched_gap
                row["matched_gap"] = row["rule_mean_f1"] - row["matched_null_mean_f1"]
                # A retained share is defined only when the unmatched gap is positive.
                row["gap_retained_fraction"] = row["matched_gap"] / unmatched_gap if unmatched_gap is not None and unmatched_gap > 0 else None
                if row["gap_retained_fraction"] is None:
                    row["gap_retained_fraction_status"] = "NOT_COMPUTED: unmatched gap is not positive, so a retained share of it is undefined"
                raw_p[rule] = row["wilcoxon_p_raw"]
            rows_out[rule] = row
        adjusted = holm(raw_p) if raw_p else {}
        for rule, value in adjusted.items():
            rows_out[rule]["wilcoxon_p_holm"] = value
        extra = {}
        if design == "iii":
            extra = {k: block[k] for k in ("support_bounds_mean_expression", "restricted_pool_size", "restricted_rule_sizes", "panel_size", "panel_size_rule")}
        designs_out[design] = {"status": "DONE" if complete else "PARTIAL", "covariates": names, "description": block["description"],
                               "rules": rows_out, "holm_family": "six rules within this design", **extra}
    # 32-gene check. Greedy nearest-neighbour matching is deterministic when each
    # target's nearest neighbour is unique, so the 200 matched draws can collapse
    # to very few distinct panels; a percentile over copies of one panel is not a
    # null distribution. 20 = size of the original stored 32-gene null.
    MIN_UNIQUE_GENE32 = 20
    DEGENERATE_GENE32 = "NOT_COMPUTED: fewer than 20 distinct matched panels (see matched_unique_panels); greedy nearest-neighbour matching returns nearly the same panel on every draw, so there is no null distribution to rank against"
    gene32 = {}
    for label in ("gene32_pool1171", "gene32_pool1534"):
        block = plan["designs"][label]
        panel_score = score_of(block["panel_hash"])
        values = np.array([s for s in (score_of(r["panel_hash"]) for r in block["matched"]) if s is not None])
        pairs = [p for r in block["matched"] for p in r["pairs"]]
        unique_scores = {r["panel_hash"]: score_of(r["panel_hash"]) for r in block["matched"]}
        degenerate = len(unique_scores) < MIN_UNIQUE_GENE32
        gene32[label] = {
            "matched_unique_panels": len(unique_scores),
            "matched_unique_panel_scores": sorted(unique_scores.values(), key=lambda v: (v is None, v)),
            "status": "DONE" if len(values) == len(block["matched"]) and panel_score is not None else "PARTIAL",
            "pool_size": block["pool_size"], "panel_macro_f1_seed_1729_patient_splits": panel_score,
            "matched_panels_scored": int(len(values)), "matched_null_mean": float(values.mean()) if len(values) else None,
            "matched_null_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "panel_percentile_in_matched_null": (DEGENERATE_GENE32 if degenerate else
                                                 float(np.mean(values < panel_score) * 100) if len(values) and panel_score is not None else None),
            "empirical_p_add_one_null_at_or_above": (DEGENERATE_GENE32 if degenerate else
                                                     float(((values >= panel_score).sum() + 1) / (len(values) + 1)) if len(values) and panel_score is not None else None),
            "share_gene_pairs_outside_caliper": float(np.mean([p["outside_caliper"] for p in pairs])),
            "panel_mean_expression": float(np.mean([cov[g]["mean"] for g in block["panel"]])),
            "matched_mean_expression_avg": float(np.mean([np.mean([cov[g]["mean"] for g in r["genes"]]) for r in block["matched"]])),
            "framework": "120-gene scorer: splits/patient_splits.json fold 0, probe seed 1729 (differs from the original 32-gene check, which averaged seeds 17/42/101 on splits/combined_full_cohort_neftel_patient_splits.json)",
        }
    # B7 pooled regression over unique 120-gene panels.
    records: dict[str, dict[str, Any]] = {}
    def add(rows, confirmed, source):
        for r in rows:
            s = score_of(r["panel_hash"])
            if s is None or len(r["genes"]) != sc.COMMON_N:
                continue
            records.setdefault(r["panel_hash"], {"f1": s, "confirmed": confirmed, "sources": set(), **panel_cov_means(r["genes"], cov)})["sources"].add(source)
    for rule in RULES:
        add(stored["draws"][rule], 1, "part0_rule")
    add(stored["draws"]["common_null"], 0, "part0_unmatched_null")
    for design in ("primary", "i", "ii", "iii"):
        block = plan["designs"][design]
        for rule in RULES:
            add(block["matched"][rule], 0, f"{design}_matched_null")
        if design == "iii":
            for rule in RULES:
                add(block["rule_draws"][rule], 1, "iii_rule")
            add(block["unmatched_restricted_null"], 0, "iii_unmatched_null")
    conflicting = [k for k, v in records.items() if any(s.endswith("rule") for s in v["sources"]) and any("null" in s for s in v["sources"])]
    keys = sorted(records)
    y = np.array([records[k]["f1"] for k in keys])
    x_full = np.column_stack([[records[k]["confirmed"] for k in keys], [records[k]["log_mean"] for k in keys],
                              [records[k]["log_variance"] for k in keys], [records[k]["detection_rate"] for k in keys]])
    regression = {"n_panels": len(keys), "n_confirmed_panels": int(x_full[:, 0].sum()), "panels_in_both_groups": len(conflicting),
                  "panel_size": sc.COMMON_N, "covariance": "HC3", "estimator": "OLS (statsmodels)",
                  "excluded": "32-gene panels (different panel size)"}
    for label, x in (("with_expression_terms", x_full), ("without_expression_terms", x_full[:, :1])):
        fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HC3")
        ci = fit.conf_int()
        regression[label] = {"confirmed_coefficient": float(fit.params[1]), "confirmed_ci95": [float(ci[1][0]), float(ci[1][1])],
                             "confirmed_p": float(fit.pvalues[1]), "r_squared": float(fit.rsquared),
                             "terms": ["const", "confirmed", "panel_mean_log_mean", "panel_mean_log_variance", "panel_mean_detection_rate"][: x.shape[1] + 1],
                             "params": [float(v) for v in fit.params], "p_values": [float(v) for v in fit.pvalues]}
    unique_new = [k for k in new if not k.startswith("verify:")]
    artifact = {
        "provenance": {**plan["provenance"], "report_generated_utc": now(), "report_git_sha": git_sha(),
                       "scorer": "scripts/run_size_controlled_classification.py:score_task -> _COHORT.macro_f1(genes, PROBE_SEED=1729)",
                       "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
                       "read_only_cache": str(sc.CHECKPOINT.relative_to(ROOT)),
                       "bootstrap": {"resamples": N_BOOT, "seed": BOOT_SEED, "statistic": "mean paired difference, percentile interval"},
                       "wilcoxon": "scipy.stats.wilcoxon two-sided, zero_method='wilcox'"},
        "B1_covariates_file": str(COVARIATES.relative_to(ROOT)),
        "B1_definition": covariates["definition"],
        "B1_definition_check_against_32_gene_artifact": covariates.get("definition_check_against_32_gene_artifact"),
        "B2_support": plan["support"],
        "B5_scoring": {"new_unique_panels_scored_this_task": len(unique_new),
                       "determinism_check": verification,
                       "unique_panels_referenced": len({k for d in plan["designs"] for k in panels_for(plan, d)})},
        "B6_designs": designs_out,
        "B6_gene32": gene32,
        "B7_pooled_regression": regression,
        "part0_reference_means": {k: v["mean"] for k, v in stored["summary"].items()},
    }
    if RESULT.exists() and not args.overwrite_own:
        raise FileExistsError(RESULT)
    RESULT.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n")
    plots(plan, stored, cache, cov, sds)
    print(json.dumps({d: v["status"] for d, v in designs_out.items()} | {k: v["status"] for k, v in gene32.items()}, indent=2))
    return 0


def plots(plan, stored, cache, cov, sds) -> None:
    import matplotlib.pyplot as plt

    sc.style()
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True)
    for ax, rule in zip(axes.ravel(), RULES):
        rule_scores = [cache[r["panel_hash"]]["macro_f1"] for r in stored["draws"][rule] if r["panel_hash"] in cache]
        null_scores = [cache[r["panel_hash"]]["macro_f1"] for r in plan["designs"]["primary"]["matched"][rule] if r["panel_hash"] in cache]
        unmatched = [r["macro_f1"] for r in stored["draws"]["common_null"]]
        bins = np.linspace(0.5, 0.8, 31)
        ax.hist(unmatched, bins=bins, histtype="step", color="#8997a2", label="unmatched null")
        ax.hist(null_scores, bins=bins, alpha=0.6, color="#88a5a2", label="matched null")
        ax.hist(rule_scores, bins=bins, alpha=0.6, color="#4b6d60", label="rule panels")
        ax.set_title(rule.split("_", 1)[0])
    axes[0, 0].legend(frameon=False, fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("Macro-F1")
    fig.suptitle("Diagnostic: rule panels vs matched nulls (primary design)", fontsize=9)
    fig.savefig(OUT / f"diag_matched_null_distributions{SUFFIX}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, n in zip(axes, ("log_mean", "log_variance", "detection_rate")):
        for offset, design, color in ((-0.2, "primary", "#4b6d60"), (0.0, "i", "#88a5a2"), (0.2, "ii", "#495362")):
            before, after = [], []
            for rule in RULES:
                b = [abs(panel_cov_means(r["genes"], cov)[n] - panel_cov_means(u["genes"], cov)[n]) / sds[n]
                     for r, u in zip(stored["draws"][rule], stored["draws"]["common_null"])]
                a = [abs(panel_cov_means(r["genes"], cov)[n] - panel_cov_means(m["genes"], cov)[n]) / sds[n]
                     for r, m in zip(stored["draws"][rule], plan["designs"][design]["matched"][rule])]
                before.append(np.mean(b)); after.append(np.mean(a))
            y = np.arange(len(RULES)) + offset
            ax.scatter(after, y, color=color, s=14, label=f"after ({design})")
            if design == "primary":
                ax.scatter(before, np.arange(len(RULES)), marker="x", color="#8997a2", label="before (unmatched)")
        ax.set_yticks(range(len(RULES)), [r.split("_", 1)[0] for r in RULES])
        ax.set_xlabel(f"mean |panel SMD|, {n}")
        ax.axvline(0.1, color="#d1dfe6", linewidth=1)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Diagnostic: covariate balance before and after matching", fontsize=9)
    fig.savefig(OUT / f"diag_covariate_balance{SUFFIX}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("build")
    p = sub.add_parser("score")
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--designs", nargs="+", default=["primary", "gene32_pool1171", "gene32_pool1534", "ii", "i", "iii"])
    r = sub.add_parser("report")
    r.add_argument("--overwrite-own", action="store_true", help="replace this task's own result file when re-reporting after more scoring")
    args = parser.parse_args()
    return {"build": build, "score": score, "report": report}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
