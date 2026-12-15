#!/usr/bin/env python3
"""Size- and expression-matched null for a validator-confirmed gene panel.

The first shuffled control drew its random panels from ``candidate_genes_path``,
which resolved to the 91-gene analysis panel. Subtracting the confirmed genes left
a pool of 59 genes selected for highest training-set variance, so the control
compared mutation-selected genes against variance-selected ones -- close to
comparing against genes chosen for classification power directly. Every percentile
from that null is discarded.

This draws from the model-eligible universe instead, and optionally matches each
draw to the confirmed panel on the joint distribution of per-gene mean expression
and variance, so the comparison isolates the selection criterion rather than
expression level.

Expression statistics are computed on TRAINING cells only. Using test cells to
build or match a panel would leak selection into evaluation.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

CONFIRMED = {"destabilizing_driver", "functional_driver"}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _yaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore[import-untyped]

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a YAML object")
    return value


def gene_statistics(cohort: Any, genes: list[str]) -> dict[str, tuple[float, float]]:
    """Per-gene (mean, variance) over TRAINING cells only."""
    matrix = cohort.data.X
    dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    train = dense[cohort.train_mask]
    stats: dict[str, tuple[float, float]] = {}
    for gene in genes:
        index = cohort.index.get(gene)
        if index is None:
            continue
        column = train[:, index].astype(np.float64)
        stats[gene] = (float(column.mean()), float(column.var()))
    return stats


def matched_draw(
    pool: list[str],
    stats: dict[str, tuple[float, float]],
    targets: list[tuple[float, float]],
    rng: np.random.Generator,
) -> tuple[list[str], list[float]]:
    """Nearest-neighbour match in standardised (mean, variance) space, without replacement.

    Targets are visited in a random order so no gene is systematically served first.
    """
    values = np.array([stats[g] for g in pool], dtype=float)
    centre, scale = values.mean(axis=0), values.std(axis=0)
    scale[scale == 0] = 1.0
    normalised = (values - centre) / scale
    available = np.ones(len(pool), dtype=bool)
    chosen: list[str] = []
    distances: list[float] = []
    for target in [targets[i] for i in rng.permutation(len(targets))]:
        point = (np.array(target, dtype=float) - centre) / scale
        distance = np.linalg.norm(normalised - point, axis=1)
        distance[~available] = np.inf
        pick = int(np.argmin(distance))
        available[pick] = False
        chosen.append(pool[pick])
        # Matching without replacement degrades as the pool is consumed: the last
        # targets take whatever is left. Record every distance in draw order so
        # the degradation is measured rather than assumed away.
        distances.append(float(distance[pick]))
    return sorted(chosen), distances


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--pool-source",
        type=Path,
        required=True,
        help="JSONL whose genes define the sampling universe",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=None,
        help="optional JSON list of the reference panel; defaults to confirmed",
    )
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 101])
    parser.add_argument("--draw-seed", type=int, default=20260910)
    parser.add_argument("--match", choices=("expression_variance", "uniform"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "JSONL progress file. Completed draws are appended immediately and are "
            "reused on restart, so an interrupted multi-day null is resumable."
        ),
    )
    args = parser.parse_args(argv)

    from scripts.build_internal_candidate_panel import eligible_genes
    from scripts.run_shuffled_control_fast import Cohort

    config = _yaml(args.config)
    outcomes = _jsonl(Path(str(config["validator_outcomes_path"])))
    confirmed = sorted({str(r["gene"]).upper() for r in outcomes if r["outcome"] in CONFIRMED})
    if args.panel is not None:
        confirmed = sorted(json.loads(args.panel.read_text(encoding="utf-8")))

    cohort = Cohort(config)
    universe = eligible_genes(
        Path(str(config["cell_data_path"])), args.pool_source, Path(str(config["vocabulary_path"]))
    )
    panel = [g for g in confirmed if g in cohort.index]
    pool = sorted(set(universe) - set(panel))
    print(f"POOL SOURCE : {args.pool_source}")
    print(f"POOL SIZE   : {len(pool)}   (universe {len(universe)} minus panel {len(panel)})")
    print(f"PANEL SIZE  : {len(panel)}")
    print(f"MATCHING    : {args.match}")
    if len(pool) < len(panel):
        raise ValueError(f"pool {len(pool)} is smaller than the {len(panel)}-gene panel")

    stats = gene_statistics(cohort, pool + panel)
    targets = [stats[g] for g in panel if g in stats]
    rng = np.random.default_rng(args.draw_seed)

    reference = [cohort.macro_f1(panel, s) for s in args.seeds]
    reference_mean = float(np.mean([r["macro_f1"] for r in reference]))
    print(f"REFERENCE   : macro-F1 {reference_mean:.6f}")

    checkpoint = args.checkpoint or args.output.with_suffix(".checkpoint.jsonl")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[int, dict[str, Any]] = {}
    if checkpoint.exists():
        for record in _jsonl(checkpoint):
            draw = record.get("draw")
            if isinstance(draw, int) and 1 <= draw <= args.draws:
                completed[draw] = record
        print(f"CHECKPOINT  : {checkpoint} ({len(completed)} completed draws)")
    else:
        print(f"CHECKPOINT  : {checkpoint} (new)")

    draws: list[dict[str, Any]] = []
    for index in range(1, args.draws + 1):
        match_distances: list[float] = []
        if args.match == "uniform":
            genes = sorted(rng.choice(pool, size=len(panel), replace=False).tolist())
        else:
            genes, match_distances = matched_draw(pool, stats, targets, rng)
        if index in completed:
            draws.append(completed[index])
            print(f"  draw {index:>3}/{args.draws}: checkpoint {completed[index]['macro_f1_mean']:.6f}")
            continue
        runs = [cohort.macro_f1(genes, s) for s in args.seeds]
        mean = float(np.mean([r["macro_f1"] for r in runs]))
        drawn = np.array([stats[g] for g in genes if g in stats], dtype=float)
        record: dict[str, Any] = {
            "draw": index,
            "genes": genes,
            "macro_f1_mean": mean,
            "draw_mean_expression": float(drawn[:, 0].mean()),
            "draw_mean_variance": float(drawn[:, 1].mean()),
        }
        if match_distances:
            half = len(match_distances) // 2
            record["match_distance"] = {
                "median": float(np.median(match_distances)),
                "max": float(np.max(match_distances)),
                "first_half_median": float(np.median(match_distances[:half])),
                "second_half_median": float(np.median(match_distances[half:])),
            }
        draws.append(record)
        # Each draw is durable before starting the next expensive three-seed run.
        # The RNG is advanced for checkpointed draws above, preserving the exact
        # draw sequence after an interruption.
        with checkpoint.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
        print(f"  draw {index:>3}/{args.draws}: {mean:.6f}")

    values = np.array([d["macro_f1_mean"] for d in draws], dtype=float)
    at_or_above = int((values >= reference_mean).sum())
    panel_arr = np.array(targets, dtype=float)
    pool_arr = np.array([stats[g] for g in pool if g in stats], dtype=float)
    drawn_all = np.array([[d["draw_mean_expression"], d["draw_mean_variance"]] for d in draws])
    doc = {
        "provenance": {
            "generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
            "sources": [
                str(args.config),
                str(args.pool_source),
                str(config["validator_outcomes_path"]),
                str(config["cell_data_path"]),
                str(config["split_file"]),
            ],
            "matching": args.match,
            "checkpoint": str(checkpoint),
            "resumed_completed_draws": len(completed),
            "matching_method": (
                "nearest neighbour in standardised (mean, variance) space, without "
                "replacement, targets visited in random order"
                if args.match == "expression_variance"
                else "uniform without replacement"
            ),
            "expression_statistics_split": "TRAINING cells only - test cells never touch panel construction",
        },
        "pool_size": len(pool),
        "pool_source_path": str(args.pool_source),
        "pool_first_20": pool[:20],
        "panel": {
            "genes": panel,
            "n_genes": len(panel),
            "macro_f1_per_seed": [r["macro_f1"] for r in reference],
            "macro_f1_mean": reference_mean,
        },
        "balance": {
            "panel_mean_expression": float(panel_arr[:, 0].mean()),
            "panel_mean_variance": float(panel_arr[:, 1].mean()),
            "pool_mean_expression": float(pool_arr[:, 0].mean()),
            "pool_mean_variance": float(pool_arr[:, 1].mean()),
            "drawn_mean_expression_avg": float(drawn_all[:, 0].mean()),
            "drawn_mean_variance_avg": float(drawn_all[:, 1].mean()),
            "residual_imbalance": {
                "definition": (
                    "standardised mean difference: (drawn-panel mean minus reference-panel mean) "
                    "divided by the pool standard deviation on that axis. |SMD| under 0.1 is "
                    "conventionally negligible, 0.1-0.25 small."
                ),
                "expression_raw_gap": float(drawn_all[:, 0].mean() - panel_arr[:, 0].mean()),
                "variance_raw_gap": float(drawn_all[:, 1].mean() - panel_arr[:, 1].mean()),
                "expression_smd": float(
                    (drawn_all[:, 0].mean() - panel_arr[:, 0].mean())
                    / (pool_arr[:, 0].std() or 1.0)
                ),
                "variance_smd": float(
                    (drawn_all[:, 1].mean() - panel_arr[:, 1].mean())
                    / (pool_arr[:, 1].std() or 1.0)
                ),
                "unmatched_baseline_expression_smd": float(
                    (pool_arr[:, 0].mean() - panel_arr[:, 0].mean()) / (pool_arr[:, 0].std() or 1.0)
                ),
                "unmatched_baseline_variance_smd": float(
                    (pool_arr[:, 1].mean() - panel_arr[:, 1].mean()) / (pool_arr[:, 1].std() or 1.0)
                ),
            },
            "match_distance_summary": (
                {
                    "median_of_draw_medians": float(
                        np.median(
                            [d["match_distance"]["median"] for d in draws if "match_distance" in d]
                        )
                    ),
                    "worst_single_match": float(
                        np.max([d["match_distance"]["max"] for d in draws if "match_distance" in d])
                    ),
                    "first_half_median": float(
                        np.median(
                            [
                                d["match_distance"]["first_half_median"]
                                for d in draws
                                if "match_distance" in d
                            ]
                        )
                    ),
                    "second_half_median": float(
                        np.median(
                            [
                                d["match_distance"]["second_half_median"]
                                for d in draws
                                if "match_distance" in d
                            ]
                        )
                    ),
                    "interpretation": "second-half median above first-half median quantifies how "
                    "much matching degrades as the pool is consumed",
                }
                if any("match_distance" in d for d in draws)
                else None
            ),
        },
        "draws": draws,
        "null_distribution": {
            "n_draws": len(values),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
            "percentiles": {p: float(np.percentile(values, p)) for p in (2.5, 25, 50, 75, 97.5)},
        },
        "verdict": {
            "draws_at_or_above_panel": at_or_above,
            "panel_percentile": float((values < reference_mean).mean() * 100),
            "empirical_p_add_one": (at_or_above + 1) / (len(values) + 1),
            "panel_beats_null": bool(at_or_above < len(values) / 2),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc["verdict"], indent=2))
    print(json.dumps(doc["balance"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
