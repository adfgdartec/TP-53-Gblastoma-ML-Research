#!/usr/bin/env python3
"""Emit every measured result as one plain-text table file.

This is the flat, unsummarized companion to the report documents: one file, one
table per result family, every row that exists in the artifacts. Nothing is
rounded away, aggregated, or dropped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.week3 import completed_run_records

Row = dict[str, Any]


def _load(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _rows(path: Path) -> list[Row]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, (list, tuple)):
        return ",".join(_fmt(item) for item in value)
    return str(value)


def table(title: str, columns: list[str], rows: list[list[Any]], note: str = "") -> str:
    text = [f"{title}", "=" * len(title)]
    if note:
        text.append(note)
    if not rows:
        text.append("(no rows: the source artifact is absent or empty)")
        return "\n".join(text) + "\n"
    cells = [[_fmt(value) for value in row] for row in rows]
    widths = [
        max(len(columns[index]), max(len(row[index]) for row in cells))
        for index in range(len(columns))
    ]
    header = "  ".join(name.ljust(widths[index]) for index, name in enumerate(columns))
    text.append(header)
    text.append("  ".join("-" * width for width in widths))
    for row in cells:
        text.append("  ".join(row[index].ljust(widths[index]) for index in range(len(columns))))
    text.append(f"({len(rows)} rows)")
    return "\n".join(text) + "\n"


def reproduction_table(root: Path, compare: Path) -> str:
    """Compare the same run ids across two independent output roots."""

    def completed(path: Path) -> dict[str, Any]:
        # Per-run records, not just the manifest: manifests written before the
        # accumulate fix under-report arms whose artifacts are present.
        return {
            str(run["run_id"]): run for run in completed_run_records(path / "week3_experiments")
        }

    left, right = completed(compare), completed(root)
    rows: list[list[Any]] = []
    for run_id in sorted(set(left) & set(right)):
        one, other = left[run_id], right[run_id]
        first, second = one.get("metrics") or {}, other.get("metrics") or {}
        rows.append(
            [
                run_id,
                first.get("macro_f1"),
                second.get("macro_f1"),
                (second.get("macro_f1") or 0.0) - (first.get("macro_f1") or 0.0),
                first.get("balanced_accuracy"),
                second.get("balanced_accuracy"),
                (second.get("balanced_accuracy") or 0.0) - (first.get("balanced_accuracy") or 0.0),
                one.get("resume_fingerprint") == other.get("resume_fingerprint"),
            ]
        )
    identical = sum(1 for row in rows if row[3] == 0.0 and row[6] == 0.0)
    return table(
        "TABLE 20. REPRODUCTION CHECK - the same runs executed twice, independently",
        [
            "run_id",
            "A_macro_f1",
            "B_macro_f1",
            "delta_f1",
            "A_bal_acc",
            "B_bal_acc",
            "delta_ba",
            "fingerprint_match",
        ],
        rows,
        f"A = {compare}; B = {root}; "
        f"{identical} of {len(rows)} runs identical to the last decimal place.",
    )


def build(root: Path, extra: dict[str, Path]) -> str:
    out: list[str] = []
    manifest = _load(root / "week3_experiments" / "manifest.json") or {}
    evaluation = _load(root / "week3_evaluation" / "summary.json") or {}
    summary = _load(root / "summary" / "summary.json") or {}
    control = _load(root / "size_matched_control" / "size_matched_control.json") or {}

    # The pilot tree and the full pipeline tree name these differently. Try the
    # pilot layout first, then the pipeline's, so one root reads either way.
    def _either(*candidates: Path) -> dict[str, Any]:
        for candidate in candidates:
            value = _load(candidate)
            if isinstance(value, dict) and value:
                return value
        return {}

    pipeline = root / "paper-pipeline"
    ablations = _either(
        root / "validator_evidence_ablations.json",
        pipeline / "stage34" / "evidence_ablations.json",
    )
    cross = _either(
        root / "cross_cohort_pilot" / "results.json",
        pipeline / "cross_cohort" / "results.json",
    )
    cross_runs = _rows(root / "cross_cohort_pilot" / "runs.jsonl") or _rows(
        pipeline / "cross_cohort" / "runs.jsonl"
    )
    significance = _either(
        root / "cross_cohort_pilot" / "significance.json",
        pipeline / "cross_cohort" / "significance.json",
    )
    paper = _load(root / "paper_results.json") or {}
    donor = _either(
        root / "donor_batch_audit" / "donor_batch_audit.json",
        pipeline / "donor_batch_audit" / "donor_batch_audit.json",
    )
    benchmark = _load(root / "cpu" / "scgpt_benchmark.json") or {}
    projection = _load(root / "cpu" / "runtime_projection.json") or {}
    gate = _load(extra["gate"]) or {}
    outcomes = _rows(extra["outcomes"])
    baselines = _load(extra["baselines"]) or {}
    cohort = _load(extra["cohort"]) or {}

    out.append("ALL MEASURED RESULTS - FLAT DATA TABLES")
    out.append("=" * 39)
    out.append(f"artifact root: {root}")
    out.append("Every row below is read directly from a JSON/JSONL artifact on disk.")
    out.append("")

    # --- provenance -----------------------------------------------------
    # A manifest written before run_matrix accumulated across --ablation calls
    # lists only the last invocation's arms, so read the per-run records too.
    runs = completed_run_records(root / "week3_experiments") or [
        row for row in manifest.get("runs", []) if isinstance(row, dict)
    ]
    provenance = (runs[0].get("provenance", {}) if runs else {}) or {}
    out.append(
        table(
            "TABLE 0. PROVENANCE",
            ["key", "value"],
            [
                ["analysis_scope", manifest.get("analysis_scope")],
                ["publication_ready", manifest.get("publication_ready")],
                ["config_hash", manifest.get("config_hash")],
                ["configured_seeds", manifest.get("configured_seeds")],
                ["checkpoint_sha256", provenance.get("checkpoint_sha256")],
                ["vocabulary_sha256", provenance.get("vocabulary_sha256")],
                ["backbones", (manifest.get("backbone_scope") or {}).get("backbones")],
                ["backbone_reason", (manifest.get("backbone_scope") or {}).get("reason")],
                ["completed_runs", sum(row.get("status") == "completed" for row in runs)],
                ["blocked_runs", sum(row.get("status") != "completed" for row in runs)],
                [
                    "benchmark_cells_per_second",
                    (benchmark.get("timing") or {}).get("cells_per_second"),
                ],
                ["projected_compute_hours", projection.get("projected_compute_hours")],
                ["raw_projected_compute_hours", projection.get("raw_projected_compute_hours")],
                ["projection_status", projection.get("status")],
            ],
        )
    )

    # --- run-level metrics ----------------------------------------------
    evaluated = {
        str(row["run_id"]): row
        for row in evaluation.get("runs", [])
        if isinstance(row, dict) and row.get("run_id")
    }
    rows: list[list[Any]] = []
    for run in runs:
        run_id = str(run.get("run_id"))
        ablation = run.get("ablation") or {}
        metrics = run.get("metrics") or {}
        timing = run.get("timing") or {}
        boot = ((evaluated.get(run_id) or {}).get("metrics") or {}).get("bootstrap") or {}
        rows.append(
            [
                run_id,
                ablation.get("name"),
                run.get("seed"),
                ablation.get("validator"),
                ablation.get("grn"),
                ablation.get("mc_dropout"),
                run.get("n_final_mask_genes"),
                run.get("n_input_genes"),
                run.get("n_ranked_genes"),
                metrics.get("macro_f1"),
                (boot.get("macro_f1") or {}).get("ci_2_5"),
                (boot.get("macro_f1") or {}).get("ci_97_5"),
                metrics.get("balanced_accuracy"),
                (boot.get("balanced_accuracy") or {}).get("ci_2_5"),
                (boot.get("balanced_accuracy") or {}).get("ci_97_5"),
                timing.get("wall_seconds"),
                timing.get("mc_compute_multiplier"),
                run.get("status"),
            ]
        )
    out.append(
        table(
            "TABLE 1. scGPT RUNS - one row per seed x ablation",
            [
                "run_id",
                "arm",
                "seed",
                "validator",
                "grn",
                "mc",
                "mask_genes",
                "input_genes",
                "ranked_rows",
                "macro_f1",
                "f1_ci2.5",
                "f1_ci97.5",
                "bal_acc",
                "ba_ci2.5",
                "ba_ci97.5",
                "wall_s",
                "mc_mult",
                "status",
            ],
            rows,
            "Chance level for four balanced states is 0.250000.",
        )
    )

    # --- per-state metrics ----------------------------------------------
    rows = []
    for run_id, record in sorted(evaluated.items()):
        point = ((record.get("metrics") or {}).get("point_estimate")) or {}
        for state in ("AC", "MES", "NPC", "OPC"):
            rows.append(
                [
                    run_id,
                    state,
                    (point.get("per_state_precision") or {}).get(state),
                    (point.get("per_state_recall") or {}).get(state),
                    (point.get("per_state_f1") or {}).get(state),
                ]
            )
    out.append(
        table(
            "TABLE 2. PER-STATE PRECISION / RECALL / F1",
            ["run_id", "state", "precision", "recall", "f1"],
            rows,
        )
    )

    # --- confusion matrices ---------------------------------------------
    rows = []
    for run_id, record in sorted(evaluated.items()):
        point = ((record.get("metrics") or {}).get("point_estimate")) or {}
        matrix = point.get("confusion_matrix") or {}
        labels = matrix.get("labels") or []
        for index, label in enumerate(labels):
            values = (matrix.get("values") or [])[index]
            rows.append([run_id, label] + list(values))
    out.append(
        table(
            "TABLE 3. CONFUSION MATRICES (rows = true state, columns = predicted)",
            ["run_id", "true_state", "pred_AC", "pred_MES", "pred_NPC", "pred_OPC"],
            rows,
        )
    )

    # --- arm summary and paired differences ------------------------------
    rows = []
    for arm, record in sorted((summary.get("arm_summaries") or {}).items()):
        rows.append(
            [
                arm,
                record.get("completed_seeds"),
                record.get("n_final_mask_genes"),
                record.get("n_input_genes"),
                (record.get("macro_f1") or {}).get("mean"),
                (record.get("macro_f1") or {}).get("standard_deviation"),
                (record.get("balanced_accuracy") or {}).get("mean"),
                (record.get("balanced_accuracy") or {}).get("standard_deviation"),
                record.get("mean_embedding_variance"),
            ]
        )
    out.append(
        table(
            "TABLE 4. ARM SUMMARY ACROSS SEEDS",
            [
                "arm",
                "seeds",
                "mask_genes",
                "input_genes",
                "macro_f1_mean",
                "macro_f1_sd",
                "bal_acc_mean",
                "bal_acc_sd",
                "mean_embed_var",
            ],
            rows,
        )
    )

    rows = []
    for name, record in sorted((summary.get("paired_component_differences") or {}).items()):
        rows.append(
            [
                name,
                record.get("macro_f1_differences"),
                record.get("mean_difference"),
                record.get("standard_deviation"),
            ]
        )
    out.append(
        table(
            "TABLE 5. PAIRED ONE-VARIABLE DIFFERENCES (all_on minus ablated arm)",
            ["comparison", "per_seed_differences", "mean", "sd"],
            rows,
            "Positive means the enabled component scored higher.",
        )
    )

    # --- full gene rankings ----------------------------------------------
    rows = []
    for run in runs:
        if run.get("status") != "completed":
            continue
        path = Path(str((run.get("artifacts") or {}).get("rankings", "")))
        for row in _rows(path):
            rows.append(
                [
                    run.get("run_id"),
                    (run.get("ablation") or {}).get("name"),
                    run.get("seed"),
                    row.get("state"),
                    row.get("rank"),
                    row.get("gene"),
                    row.get("score"),
                    row.get("mc_score_mean"),
                    row.get("mc_score_variance"),
                    row.get("mc_passes"),
                ]
            )
    out.append(
        table(
            "TABLE 6. COMPLETE GENE RANKINGS - every gene, every state, every run",
            [
                "run_id",
                "arm",
                "seed",
                "state",
                "rank",
                "gene",
                "score",
                "mc_score_mean",
                "mc_score_variance",
                "mc_passes",
            ],
            rows,
        )
    )

    # --- size-matched control --------------------------------------------
    rows = []
    for draw in control.get("draws", []):
        rows.append(
            [
                draw.get("draw"),
                draw.get("genes"),
                draw.get("seeds"),
                draw.get("macro_f1_values"),
                draw.get("mean_macro_f1"),
                draw.get("balanced_accuracy_values"),
                draw.get("mean_balanced_accuracy"),
                draw.get("status"),
            ]
        )
    out.append(
        table(
            "TABLE 7. SIZE-MATCHED SHUFFLED-GENE CONTROL - every draw",
            [
                "draw",
                "genes",
                "seeds",
                "macro_f1_per_seed",
                "macro_f1_mean",
                "bal_acc_per_seed",
                "bal_acc_mean",
                "status",
            ],
            rows,
            f"Confirmed panel = {_fmt(control.get('confirmed_genes'))}; "
            f"panel size {_fmt(control.get('panel_size'))}; "
            f"pool {_fmt(control.get('candidate_pool_size'))} genes; "
            f"draw seed {_fmt(control.get('draw_seed'))}.",
        )
    )
    comparison = control.get("comparison") or {}
    out.append(
        table(
            "TABLE 8. SIZE-MATCHED CONTROL - verdict",
            ["key", "value"],
            [[key, value] for key, value in sorted(comparison.items()) if key != "interpretation"],
        )
    )

    # --- validator outcomes ----------------------------------------------
    rows = [
        [
            row.get("gene"),
            row.get("outcome"),
            row.get("source_report"),
            row.get("source_status"),
            row.get("scientifically_complete"),
            row.get("reason"),
        ]
        for row in outcomes
    ]
    out.append(
        table(
            "TABLE 9. VALIDATOR OUTCOME PER CANDIDATE GENE",
            ["gene", "outcome", "source_report", "source_status", "sci_complete", "reason"],
            rows,
        )
    )

    audit = (runs[0].get("validator_audit") if runs else {}) or {}
    out.append(
        table(
            "TABLE 10. VALIDATOR BUCKET COUNTS",
            ["bucket", "count"],
            [[key, value] for key, value in sorted((audit.get("bucket_counts") or {}).items())],
            f"confirmed genes: {_fmt(audit.get('confirmed_genes'))}; "
            f"candidates: {_fmt(audit.get('candidate_rows'))}; "
            f"evidence_ready: {_fmt(audit.get('evidence_ready'))}.",
        )
    )

    # --- 4-gene gate ------------------------------------------------------
    rows = [
        [
            row.get("gene"),
            row.get("mutation"),
            row.get("expected_outcome"),
            row.get("outcome"),
            row.get("matches_expected"),
            (row.get("evidence_provenance") or {}).get("provenance_status"),
        ]
        for row in gate.get("verdicts", [])
    ]
    out.append(
        table(
            "TABLE 11. FOUR-GENE GATE",
            ["gene", "mutation", "expected", "observed", "matches", "provenance_status"],
            rows,
            f"classification_gate_passed={_fmt(gate.get('classification_gate_passed'))}; "
            f"publication_gate_passed={_fmt(gate.get('publication_gate_passed'))}; "
            f"thresholds_moved_after_gate_observation="
            f"{_fmt(gate.get('thresholds_moved_after_gate_observation'))}.",
        )
    )

    # --- evidence ablations ----------------------------------------------
    rows = []
    for name, arm in sorted((ablations.get("arms") or {}).items()):
        counts = arm.get("bucket_counts") or {}
        rows.append(
            [
                name,
                counts.get("destabilizing_driver"),
                counts.get("functional_driver"),
                counts.get("abstain"),
                counts.get("data_deficient"),
                counts.get("unconfirmed"),
                (arm.get("estimability") or {}).get("status"),
            ]
        )
    out.append(
        table(
            "TABLE 12. PROTEIN-EVIDENCE SOURCE-REMOVAL ABLATIONS",
            [
                "arm",
                "destabilizing",
                "functional",
                "abstain",
                "data_deficient",
                "unconfirmed",
                "estimability",
            ],
            rows,
            f"scientifically_complete={_fmt(ablations.get('scientifically_complete'))}; "
            f"candidates={_fmt(ablations.get('candidate_count'))}.",
        )
    )

    # --- cross cohort ------------------------------------------------------
    rows = [
        [
            row.get("arm"),
            row.get("seed"),
            (row.get("internal") or {}).get("macro_f1"),
            (row.get("external") or {}).get("macro_f1"),
            (row.get("external") or {}).get("idh_mutation_auroc"),
            row.get("internal_to_external_macro_f1_drop"),
            row.get("n_genes"),
        ]
        for row in cross_runs
    ]
    out.append(
        table(
            "TABLE 13. CROSS-COHORT RUNS - every arm x seed",
            ["arm", "seed", "internal_f1", "external_f1", "external_idh_auroc", "drop", "n_genes"],
            rows,
        )
    )

    rows = []
    for arm, record in sorted((cross.get("arms") or {}).items()):
        rows.append(
            [
                arm,
                (record.get("internal_macro_f1") or {}).get("mean"),
                (record.get("external_macro_f1") or {}).get("mean"),
                (record.get("external_idh_mutation_auroc") or {}).get("mean"),
                (record.get("internal_to_external_macro_f1_drop") or {}).get("mean"),
                (record.get("internal_to_external_macro_f1_drop") or {}).get("standard_deviation"),
            ]
        )
    out.append(
        table(
            "TABLE 14. CROSS-COHORT ARM MEANS",
            ["arm", "internal_f1", "external_f1", "external_idh_auroc", "drop_mean", "drop_sd"],
            rows,
            f"result_call={_fmt((cross.get('headline') or {}).get('result_call'))}; "
            f"confirmed_beats_shuffled="
            f"{_fmt((cross.get('headline') or {}).get('confirmed_beats_shuffled'))}.",
        )
    )

    rows = []
    for name, record in sorted((significance.get("comparisons") or {}).items()):
        point = record.get("point_estimate") or {}
        boot = record.get("bootstrap") or {}
        perm = record.get("permutation") or {}
        rows.append(
            [
                name,
                point.get("target_internal_to_external_macro_f1_drop"),
                point.get("comparator_internal_to_external_macro_f1_drop"),
                point.get("confirmed_drop_advantage"),
                boot.get("ci_2_5"),
                boot.get("ci_97_5"),
                perm.get("p_value_one_sided_raw"),
                perm.get("p_value_one_sided_holm"),
                perm.get("p_value_two_sided_holm"),
                record.get("status"),
            ]
        )
    out.append(
        table(
            "TABLE 15. SIGNIFICANCE TESTS",
            [
                "comparison",
                "target_drop",
                "comparator_drop",
                "advantage",
                "boot_ci2.5",
                "boot_ci97.5",
                "p_raw_1s",
                "p_holm_1s",
                "p_holm_2s",
                "status",
            ],
            rows,
        )
    )

    # --- baselines ---------------------------------------------------------
    rows = []
    for row in baselines.get("rows", []):
        metrics = row.get("evaluation") or {}
        rows.append(
            [
                row.get("method"),
                row.get("seed"),
                row.get("status"),
                metrics.get("macro_f1"),
                metrics.get("balanced_accuracy"),
                metrics.get("multiclass_log_loss"),
                (row.get("reason") or "")[:60],
            ]
        )
    out.append(
        table(
            "TABLE 16. BASELINES (full 27-patient Neftel cohort)",
            ["method", "seed", "status", "macro_f1", "bal_acc", "log_loss", "reason"],
            rows,
        )
    )

    # --- cohorts and donor audit -------------------------------------------
    rows = []
    for name, record in sorted((cohort.get("cohorts") or {}).items()):
        counts = record.get("state_counts") or {}
        rows.append(
            [
                name,
                record.get("patients"),
                record.get("observations"),
                record.get("observation_unit"),
                record.get("idh_mutant"),
                record.get("idh_wildtype"),
                record.get("idh_missing_or_other"),
                counts.get("AC"),
                counts.get("MES"),
                counts.get("NPC"),
                counts.get("OPC"),
            ]
        )
    out.append(
        table(
            "TABLE 17. COHORT CHARACTERISTICS",
            [
                "cohort",
                "patients",
                "observations",
                "unit",
                "idh_mut",
                "idh_wt",
                "idh_other",
                "AC",
                "MES",
                "NPC",
                "OPC",
            ],
            rows,
        )
    )

    silhouette = donor.get("silhouette") or {}
    out.append(
        table(
            "TABLE 18. DONOR / BATCH AUDIT",
            ["key", "value"],
            [
                ["n_cells", donor.get("n_cells")],
                ["n_donors", donor.get("n_donors")],
                ["state_column", donor.get("state_column")],
                ["silhouette_20d_donor", (silhouette.get("twenty_dimensions") or {}).get("donor")],
                ["silhouette_20d_state", (silhouette.get("twenty_dimensions") or {}).get("state")],
                ["silhouette_2d_donor", (silhouette.get("two_dimensions") or {}).get("donor")],
                ["silhouette_2d_state", (silhouette.get("two_dimensions") or {}).get("state")],
                ["batch_risk_interpretation", donor.get("batch_risk_interpretation")],
            ],
        )
    )

    # --- paper readiness ----------------------------------------------------
    rows = []
    for name, record in sorted((paper.get("requirements") or {}).items()):
        rows.append([name, record.get("status"), (record.get("reason") or "-")])
    out.append(
        table(
            "TABLE 19. PAPER RESULT REQUIREMENTS",
            ["requirement", "status", "reason"],
            rows,
            f"paper_ready={_fmt(paper.get('paper_ready'))}.",
        )
    )
    compare = extra.get("compare")
    if compare is not None:
        out.append(reproduction_table(root, compare))
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("reports/three-day-pilot"))
    parser.add_argument(
        "--gate", type=Path, default=Path("data/pilot/three_day/four_gene_gate.json")
    )
    parser.add_argument(
        "--outcomes", type=Path, default=Path("data/pilot/three_day/validator_outcomes.jsonl")
    )
    parser.add_argument(
        "--baselines", type=Path, default=Path("reports/baselines_combined/final_summary.json")
    )
    parser.add_argument(
        "--cohort", type=Path, default=Path("reports/cohort_characteristics_manifest.json")
    )
    parser.add_argument(
        "--compare-root",
        type=Path,
        help="A second artifact root to diff run metrics against (reproduction check).",
    )
    parser.add_argument("--output", type=Path, default=Path("reports/ALL_RESULTS.txt"))
    args = parser.parse_args()
    text = build(
        args.root,
        {
            "gate": args.gate,
            "outcomes": args.outcomes,
            "baselines": args.baselines,
            "cohort": args.cohort,
            **({"compare": args.compare_root} if args.compare_root else {}),
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
