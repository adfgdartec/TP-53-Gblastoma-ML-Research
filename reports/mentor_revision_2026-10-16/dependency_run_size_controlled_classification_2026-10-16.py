#!/usr/bin/env python3
"""Run the six-rule, constant-size scGPT classification experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "reports/cpu-run/cache/matplotlib")

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
AUDIT = ROOT / "reports/cpu-run/audit"
OUTPUT = AUDIT / "size_controlled_classification.json"
CHECKPOINT = AUDIT / "size_controlled_classification_checkpoint.jsonl"
CONFIG_PATH = ROOT / "reports/cpu-run/runtime_week3.yaml"
DRAW_SEED = 260918
PROBE_SEED = 1729
N_DRAWS = 200
COMMON_N = 120
RULE_ORDER = (
    "R5_any_variant_passes",
    "R2_highest_pathogenicity",
    "R1_most_recurrent",
    "R4_lowest_integer_position",
    "R3_lowest_pathogenicity",
    "R6_all_variants_pass",
)
PALETTE = ("#4b6d60", "#88a5a2", "#cfe0e3", "#495362", "#8997a2", "#d1dfe6")

_COHORT = None


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_pi():
    path = ROOT / "scripts/run_pi_revision_analyses.py"
    spec = importlib.util.spec_from_file_location("pi_revisions", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def config() -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(CONFIG_PATH.read_text())
    value["cpu_threads"] = 1
    value["split_file"] = "splits/patient_splits.json"
    return value


def eligible_universe(cfg: dict[str, Any]) -> list[str]:
    candidates = {
        json.loads(line)["gene"].upper()
        for line in (ROOT / "data/pilot/internal_candidate_universe.jsonl").read_text().splitlines()
        if line.strip()
    }
    vocab = set(json.loads((ROOT / cfg["vocabulary_path"]).read_text()))
    data = ad.read_h5ad(ROOT / cfg["cell_data_path"], backed="r")
    cohort_genes = {str(gene).upper() for gene in data.var_names}
    data.file.close()
    result = sorted(candidates & vocab & cohort_genes)
    if len(result) != 1566:
        raise RuntimeError(f"model-eligible universe drifted: {len(result)} != 1566")
    return result


def panel_hash(genes: list[str]) -> str:
    return hashlib.sha256("\n".join(genes).encode()).hexdigest()


def initialise_worker(cfg: dict[str, Any]) -> None:
    global _COHORT
    os.chdir(ROOT)
    from scripts.run_shuffled_control_fast import Cohort

    _COHORT = Cohort(cfg)


def score_task(task: tuple[str, list[str]]) -> tuple[str, dict[str, Any]]:
    key, genes = task
    assert _COHORT is not None
    return key, _COHORT.macro_f1(genes, PROBE_SEED)


def load_checkpoint() -> dict[str, dict[str, Any]]:
    if not CHECKPOINT.is_file():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for line in CHECKPOINT.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            result[row["panel_hash"]] = row["result"]
    return result


def append_checkpoint(key: str, result: dict[str, Any]) -> None:
    with CHECKPOINT.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"panel_hash": key, "result": result}, sort_keys=True) + "\n")


def holm(raw: dict[str, float]) -> dict[str, float]:
    ordered = sorted(raw, key=raw.get)
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, label in enumerate(ordered):
        value = min(1.0, raw[label] * (total - rank))
        running = max(running, value)
        adjusted[label] = running
    return adjusted


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif", "text.color": "#495362",
            "axes.labelcolor": "#495362", "axes.edgecolor": "#495362",
            "xtick.color": "#495362", "ytick.color": "#495362", "pdf.fonttype": 42,
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cfg = config()
    eligible = eligible_universe(cfg)
    eligible_set = set(eligible)
    pi = load_pi()
    frozen_sensitivity = json.loads(
        (AUDIT / "variant_selection_sensitivity.json").read_text()
    )
    frozen_sets = {
        "R1_most_recurrent": set(frozen_sensitivity["confirmed_sets"]["R1_most_recurrent"]),
        "R2_highest_pathogenicity": set(frozen_sensitivity["confirmed_sets"]["R2_highest_pathogenicity"]),
        "R3_lowest_pathogenicity": set(frozen_sensitivity["confirmed_sets"]["R3_lowest_pathogenicity"]),
        "R4_lowest_integer_position": set(frozen_sensitivity["confirmed_sets"]["R4_first_by_coordinate"]),
        "R5_any_variant_passes": set(frozen_sensitivity["confirmed_sets"]["R5_any_variant_passes"]),
        "R6_all_variants_pass": set(frozen_sensitivity["confirmed_sets"]["R6_all_variants_pass"]),
    }
    rule_panels = {rule: sorted(frozen_sets[rule] & eligible_set) for rule in pi.RULES}
    sizes = {rule: len(panel) for rule, panel in rule_panels.items()}
    min_size = min(sizes.values())
    n = COMMON_N
    if not n < min_size:
        raise RuntimeError(f"common n must be strictly smaller than every effective rule panel: n={n}; sizes={sizes}")
    union_confirmed = set().union(*(set(panel) for panel in rule_panels.values()))
    null_pool = sorted(eligible_set - union_confirmed)
    if len(null_pool) < n:
        raise RuntimeError(f"common null pool {len(null_pool)} < n {n}")
    print(f"pool_size={len(null_pool)}", flush=True)
    print(f"common_n={n}; effective_sizes_by_rule={sizes}", flush=True)
    rng = random.Random(DRAW_SEED)
    draws: dict[str, list[dict[str, Any]]] = {}
    for rule in pi.RULES:
        draws[rule] = []
        for index in range(1, N_DRAWS + 1):
            genes = sorted(rng.sample(rule_panels[rule], n))
            draws[rule].append({"draw": index, "genes": genes, "panel_hash": panel_hash(genes)})
    draws["common_null"] = []
    for index in range(1, N_DRAWS + 1):
        genes = sorted(rng.sample(null_pool, n))
        draws["common_null"].append({"draw": index, "genes": genes, "panel_hash": panel_hash(genes)})
    unique = {
        row["panel_hash"]: row["genes"]
        for group in draws.values()
        for row in group
    }
    cached = load_checkpoint()
    pending = [(key, genes) for key, genes in unique.items() if key not in cached]
    first_key, first_genes = pending[0] if pending else next(iter(unique.items()))
    started = time.perf_counter()
    initialise_worker(cfg)
    profile = score_task((first_key, first_genes))[1] if first_key not in cached else cached[first_key]
    profile_seconds = time.perf_counter() - started
    if first_key not in cached:
        cached[first_key] = profile
        append_checkpoint(first_key, profile)
        pending = [(key, genes) for key, genes in pending if key != first_key]
    profile_artifact = {
        "provenance": {"generated_utc": now(), "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "sources": [str(CONFIG_PATH.relative_to(ROOT)), "splits/patient_splits.json"]},
        "n": n,
        "panel_hash": first_key,
        "wall_seconds_including_one_time_model_load": profile_seconds,
        "scoring_result": profile,
        "unique_panels_total": len(unique),
        "estimated_scoring_seconds_from_inference_only": profile["wall_seconds"],
    }
    (AUDIT / "size_controlled_profile.json").write_text(json.dumps(profile_artifact, indent=2) + "\n")
    print(json.dumps(profile_artifact, indent=2), flush=True)
    if args.profile_only:
        return 0
    # Release the main-process copy before forking/spawning worker copies.
    global _COHORT
    _COHORT = None
    if pending:
        context = mp.get_context("spawn")
        with context.Pool(processes=args.workers, initializer=initialise_worker, initargs=(cfg,)) as pool:
            for completed, (key, result) in enumerate(pool.imap_unordered(score_task, pending), start=1):
                cached[key] = result
                append_checkpoint(key, result)
                if completed % 10 == 0:
                    print(f"scored_unique_panels={completed}/{len(pending)}", flush=True)
    distributions: dict[str, list[float]] = {}
    for label, group in draws.items():
        values = []
        for row in group:
            result = cached[row["panel_hash"]]
            row["macro_f1"] = result["macro_f1"]
            row["balanced_accuracy"] = result["balanced_accuracy"]
            values.append(result["macro_f1"])
        distributions[label] = values
    # R3 and R6 are deterministic at their full effective size.  They are
    # reported as context only, never mixed into the sampling distributions.
    full_size_points: dict[str, dict[str, Any]] = {}
    for rule in ("R3_lowest_pathogenicity", "R6_all_variants_pass"):
        genes = rule_panels[rule]
        key = panel_hash(genes)
        result = cached.get(key)
        if result is None:
            result = score_task((key, genes))[1]
            cached[key] = result
            append_checkpoint(key, result)
        full_size_points[rule] = {"n": len(genes), "macro_f1": result["macro_f1"], "interpretation": "deterministic full-set point estimate; no sampling variance"}
    kw = stats.kruskal(*(distributions[rule] for rule in pi.RULES))
    pairwise_raw: dict[str, float] = {}
    labels = list(pi.RULES)
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1 :]:
            pairwise_raw[f"{left}__vs__{right}"] = float(
                stats.mannwhitneyu(distributions[left], distributions[right], alternative="two-sided").pvalue
            )
        pairwise_raw[f"{left}__vs__common_null"] = float(
            stats.mannwhitneyu(distributions[left], distributions["common_null"], alternative="two-sided").pvalue
        )
    pairwise_holm = holm(pairwise_raw)
    summary: dict[str, Any] = {}
    table = []
    for label, values_list in distributions.items():
        values = np.asarray(values_list)
        row = {
            "rule": label,
            "n": n,
            "effective_set_size": sizes.get(label),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "q1": float(np.quantile(values, 0.25)),
            "median": float(np.quantile(values, 0.50)),
            "q3": float(np.quantile(values, 0.75)),
        }
        if label != "common_null":
            row["percentile_against_common_null"] = float(
                np.mean(np.asarray(distributions["common_null"]) < values.mean()) * 100
            )
            row["holm_p_vs_common_null"] = pairwise_holm[f"{label}__vs__common_null"]
        summary[label] = row
        table.append(row)
    rule_pair_keys = [key for key in pairwise_holm if "common_null" not in key]
    effect_survives = float(kw.pvalue) < 0.05 and any(pairwise_holm[key] < 0.05 for key in rule_pair_keys)
    artifact = {
        "provenance": {
            "generated_utc": now(),
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_files": [str(CONFIG_PATH.relative_to(ROOT)), "splits/patient_splits.json", "data/pilot/internal_candidate_universe.jsonl", "artifacts/models/scGPT_pancancer/vocab.json", "reports/cpu-run/audit/variant_selection_sensitivity.json"],
            "method": "exact classification-only scGPT forward pass per unique sampled panel; deterministic logistic probe; MC dropout off; identical panels cached",
            "worker_processes": args.workers,
            "threads_per_worker": 1,
        },
        "pool_size": len(null_pool),
        "pool_source_path": "1,566-gene model-eligible universe minus the union of all six confirmed sets",
        "pool_first_20": null_pool[:20],
        "eligible_universe_size": len(eligible),
        "effective_sizes_by_rule": sizes,
        "common_n": n,
        "common_n_check": {"n": n, "minimum_effective_size": min_size, "strictly_less_than_all_rules": n < min_size},
        "draws_per_rule": N_DRAWS,
        "common_null_draws": N_DRAWS,
        "unique_panels_scored": len(unique),
        "profile": profile_artifact,
        "draws": draws,
        "summary": summary,
        "full_size_point_estimates": full_size_points,
        "kruskal_wallis": {"statistic": float(kw.statistic), "p_value": float(kw.pvalue)},
        "pairwise_mann_whitney_raw_p": pairwise_raw,
        "pairwise_holm_p": pairwise_holm,
        "tab_size_controlled": table,
        "rule_effect_survives": effect_survives,
        "supersedes": "previous saturation analysis; panel size is constant by construction",
    }
    OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    style()
    display = [*RULE_ORDER, "common_null"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    violin = ax.violinplot([distributions[label] for label in display], showmedians=True, showextrema=False)
    for body, color in zip(violin["bodies"], [*PALETTE, "#d1dfe6"]):
        body.set_facecolor(color); body.set_edgecolor("#495362"); body.set_alpha(1)
    violin["cmedians"].set_color("#495362")
    ax.set_xticks(range(1, len(display) + 1), [label.split("_", 1)[0] if label != "common_null" else "Null" for label in display])
    ax.set_ylabel("Macro-F1")
    fig.savefig(AUDIT / "fig_size_controlled.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    for label, color in zip(RULE_ORDER, PALETTE):
        values = np.sort(distributions[label])
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", color=color, label=label.split("_", 1)[0])
    ax.set(xlabel="Macro-F1", ylabel="ECDF")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(AUDIT / "fig_size_controlled_ecdf.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"gate": 4, "common_n": n, "rule_effect_survives": effect_survives, "kruskal_wallis_p": float(kw.pvalue)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
