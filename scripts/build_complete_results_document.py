#!/usr/bin/env python3
"""Consolidate every measured value from one run tree into a single document.

``dump_all_results_table.py`` writes the exhaustive flat dump, which is complete
but is dominated by the per-gene ranking table. This writes the same underlying
values organized for reading: every metric, every arm, every seed, every bucket,
with the artifact path beside each block and gene rankings truncated to the top
of each state rather than every row.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _rows(path: Path) -> list[dict[str, Any]]:
    try:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError):
        return []


def _n(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool) or value is None:
        return "-" if value is None else str(value)
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    return str(value)


class Doc:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def h1(self, text: str) -> None:
        self.lines += ["", "=" * 78, text.upper(), "=" * 78, ""]

    def h2(self, text: str, source: str | None = None) -> None:
        self.lines += ["", text, "-" * len(text)]
        if source:
            self.lines.append(f"source: {source}")
        self.lines.append("")

    def kv(self, key: str, value: Any, width: int = 42) -> None:
        self.lines.append(f"  {key:<{width}} {value}")

    def table(self, headers: list[str], rows: list[list[Any]]) -> None:
        if not rows:
            self.lines.append("  (no rows: the source artifact is absent or empty)")
            return
        cells = [[str(c) for c in r] for r in rows]
        widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
        self.lines.append("  " + "  ".join(h.ljust(w) for h, w in zip(headers, widths)))
        self.lines.append("  " + "  ".join("-" * w for w in widths))
        for row in cells:
            self.lines.append("  " + "  ".join(c.ljust(w) for c, w in zip(row, widths)))
        self.lines.append(f"  ({len(rows)} rows)")

    def text(self, *lines: str) -> None:
        self.lines.extend(f"  {line}" for line in lines)


def build(root: Path, evidence: Path, output: Path) -> int:
    d = Doc()
    manifest = _load(root / "week3_experiments" / "manifest.json")
    evaluation = _load(root / "week3_evaluation" / "summary.json")
    summary = _load(root / "summary" / "summary.json")
    cross = _load(root / "paper-pipeline" / "cross_cohort" / "results.json")
    significance = _load(root / "paper-pipeline" / "cross_cohort" / "significance.json")
    donor = _load(root / "paper-pipeline" / "donor_batch_audit" / "donor_batch_audit.json")
    cohort = _load(root / "paper-pipeline" / "cohort_characteristics" / "manifest.json")
    ablations = _load(root / "paper-pipeline" / "stage34" / "evidence_ablations.json")
    paper = _load(root / "paper_results.json")
    external = _load(evidence / "external_validator" / "results.json")
    outcomes = _rows(evidence / "week3_validator_outcomes.jsonl")
    stage34 = _load(evidence / "stage34_report.json")

    d.lines += [
        "COMPLETE MEASURED RESULTS - EVERY VALUE, ONE DOCUMENT",
        "=" * 78,
        f"run root : {root}",
        f"evidence : {evidence}",
        "Every number below is read from a JSON/JSONL artifact on disk at generation time.",
    ]

    # ---- 1 provenance -------------------------------------------------
    d.h1("1. Provenance and scope")
    d.h2("1.1 Run manifest", f"{root}/week3_experiments/manifest.json")
    for key in (
        "status",
        "analysis_scope",
        "publication_ready",
        "config_hash",
        "configured_seeds",
        "completed_runs",
        "blocked_runs",
    ):
        d.kv(key, manifest.get(key))
    scope = manifest.get("backbone_scope") or {}
    d.kv("backbones", scope.get("backbones"))
    d.kv("backbone_reason", str(scope.get("reason"))[:80])
    runs = [r for r in manifest.get("runs", []) if isinstance(r, dict)]
    if runs:
        prov = runs[0].get("provenance") or {}
        d.kv("checkpoint_sha256", prov.get("checkpoint_sha256"))
        d.kv("vocabulary_sha256", prov.get("vocabulary_sha256"))

    d.h2("1.2 Cohorts", f"{root}/paper-pipeline/cohort_characteristics/manifest.json")
    rows = []
    for name, rec in sorted((cohort.get("cohorts") or {}).items()):
        counts = rec.get("state_counts") or {}
        rows.append(
            [
                name,
                rec.get("patients", "-"),
                rec.get("observations", rec.get("cells", "-")),
                rec.get("unit", "-"),
                rec.get("idh_mutant", "-"),
                rec.get("idh_wildtype", "-"),
                counts.get("AC", "-"),
                counts.get("MES", "-"),
                counts.get("NPC", "-"),
                counts.get("OPC", "-"),
            ]
        )
    d.table(
        ["cohort", "patients", "obs", "unit", "IDHmut", "IDHwt", "AC", "MES", "NPC", "OPC"], rows
    )

    # ---- 2 classification --------------------------------------------
    d.h1("2. Cell-state classification (chance = 0.2500)")
    per_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows = []
    for run in sorted(evaluation.get("runs", []), key=lambda r: (r["ablation"]["name"], r["seed"])):
        b = (run.get("metrics") or {}).get("bootstrap") or {}
        f, a = b.get("macro_f1") or {}, b.get("balanced_accuracy") or {}
        arm = run["ablation"]["name"]
        per_arm[arm].append({"f1": f.get("point_estimate"), "ba": a.get("point_estimate")})
        rows.append(
            [
                run["run_id"],
                arm,
                run["seed"],
                _n(f.get("point_estimate")),
                _n(f.get("ci_2_5")),
                _n(f.get("ci_97_5")),
                _n(a.get("point_estimate")),
                _n(a.get("ci_2_5")),
                _n(a.get("ci_97_5")),
                f.get("distinct_patients"),
                f.get("interval_degenerate"),
            ]
        )
    d.h2(
        "2.1 Every run: macro-F1 and balanced accuracy with patient-clustered CIs",
        f"{root}/week3_evaluation/summary.json",
    )
    d.table(
        [
            "run_id",
            "arm",
            "seed",
            "macroF1",
            "f1_lo",
            "f1_hi",
            "balacc",
            "ba_lo",
            "ba_hi",
            "patients",
            "degenerate",
        ],
        rows,
    )

    d.h2("2.2 Arm summary across seeds", f"{root}/summary/summary.json")
    rows = []
    for arm in ("all_on", "grn_off", "mc_dropout_off", "validator_off"):
        vals = per_arm.get(arm) or []
        f = [v["f1"] for v in vals if v["f1"] is not None]
        a = [v["ba"] for v in vals if v["ba"] is not None]
        if not f:
            continue
        rec = next(
            (r for r in (summary.get("arm_summaries") or {}).values() if isinstance(r, dict)), {}
        )
        rows.append(
            [
                arm,
                len(f),
                _n(statistics.mean(f)),
                _n(statistics.stdev(f) if len(f) > 1 else 0.0),
                _n(statistics.mean(a)),
                _n(statistics.stdev(a) if len(a) > 1 else 0.0),
            ]
        )
    d.table(["arm", "seeds", "macroF1_mean", "macroF1_sd", "balacc_mean", "balacc_sd"], rows)

    d.h2(
        "2.3 Paired one-variable differences (all_on minus ablated arm)",
        f"{root}/summary/summary.json",
    )
    rows = []
    for name, rec in sorted((summary.get("paired_component_differences") or {}).items()):
        if isinstance(rec, dict):
            rows.append(
                [
                    name,
                    ", ".join(_n(v) for v in rec.get("macro_f1_differences", [])),
                    _n(rec.get("mean_difference")),
                    _n(rec.get("standard_deviation")),
                ]
            )
    d.table(["comparison", "per-seed differences", "mean", "sd"], rows)

    d.h2("2.4 Per-state precision / recall / F1", f"{root}/week3_evaluation/*/metrics.json")
    rows = []
    for run in sorted(evaluation.get("runs", []), key=lambda r: (r["ablation"]["name"], r["seed"])):
        point = (run.get("metrics") or {}).get("point_estimate") or {}
        precision = point.get("per_state_precision") or {}
        recall = point.get("per_state_recall") or {}
        f1 = point.get("per_state_f1") or {}
        for state in ("AC", "MES", "NPC", "OPC"):
            if state in f1:
                rows.append(
                    [
                        run["run_id"],
                        state,
                        _n(precision.get(state)),
                        _n(recall.get(state)),
                        _n(f1.get(state)),
                    ]
                )
    d.table(["run_id", "state", "precision", "recall", "f1"], rows)

    d.h2(
        "2.5 Confusion matrices (rows = true state, columns = predicted)",
        f"{root}/week3_evaluation/summary.json",
    )
    rows = []
    for run in sorted(evaluation.get("runs", []), key=lambda r: (r["ablation"]["name"], r["seed"])):
        point = (run.get("metrics") or {}).get("point_estimate") or {}
        matrix = point.get("confusion_matrix") or {}
        # Stored as {"labels": [...], "values": [[...], ...]}, rows in label order.
        labels = matrix.get("labels") or []
        for state, counts in zip(labels, matrix.get("values") or [], strict=False):
            rows.append([run["run_id"], state] + list(counts))
    d.table(["run_id", "true_state", "pred_AC", "pred_MES", "pred_NPC", "pred_OPC"], rows)

    # ---- 3 gene ranking ----------------------------------------------
    d.h1("3. MC-dropout gene ranking")
    for arm in ("validator_off", "all_on"):
        path = root / "week3_experiments" / f"week3-scgpt-seed17-{arm}" / "rankings.jsonl"
        ranked = _rows(path)
        if not ranked:
            continue
        d.h2(f"3.{1 if arm == 'validator_off' else 2} Top 10 per state - {arm}, seed 17", str(path))
        by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ranked:
            by_state[str(r.get("state"))].append(r)
        rows = []
        for state in ("AC", "MES", "NPC", "OPC"):
            for rank, r in enumerate(
                sorted(by_state.get(state, []), key=lambda x: -float(x.get("score", 0)))[:10], 1
            ):
                rows.append(
                    [
                        state,
                        rank,
                        r.get("gene"),
                        _n(r.get("score"), 6),
                        _n(r.get("mc_score_mean"), 6),
                        _n(r.get("mc_score_variance"), 6),
                        r.get("mc_passes"),
                    ]
                )
        d.table(["state", "rank", "gene", "score", "mc_mean", "mc_variance", "passes"], rows)

    # ---- 4 validator --------------------------------------------------
    d.h1("4. Structural validator")
    d.h2("4.1 Outcome buckets", f"{evidence}/week3_validator_outcomes.jsonl")
    counts = Counter(str(r.get("outcome")) for r in outcomes)
    confirmed = sorted(
        str(r["gene"])
        for r in outcomes
        if r.get("outcome") in {"destabilizing_driver", "functional_driver"}
    )
    d.table(["outcome", "count"], [[k, v] for k, v in sorted(counts.items())])
    d.text(
        "",
        f"candidates            {len(outcomes)}",
        f"confirmed             {len(confirmed)}",
        f"coverage              {100 * len(confirmed) / max(1, len(outcomes)):.2f}%",
    )
    d.h2("4.2 Confirmed gene set", f"{evidence}/week3_validator_outcomes.jsonl")
    for i in range(0, len(confirmed), 8):
        d.text("  ".join(g.ljust(10) for g in confirmed[i : i + 8]))
    d.h2("4.3 Stage 3/4 report", f"{evidence}/stage34_report.json")
    for key in ("status", "scientifically_complete", "confirmable_count_primary"):
        d.kv(key, stage34.get(key))
    feas = stage34.get("feasibility") or {}
    for key in ("branch", "decision_count", "minimum_required", "preferred_count", "triggered"):
        d.kv(f"feasibility.{key}", feas.get(key))
    d.h2(
        "4.4 Evidence source-removal ablation",
        f"{root}/paper-pipeline/stage34/evidence_ablations.json",
    )
    rows = []
    for name, rec in sorted((ablations.get("arms") or {}).items()):
        c = rec.get("bucket_counts") or {}
        rows.append(
            [
                name,
                c.get("destabilizing_driver", 0),
                c.get("functional_driver", 0),
                c.get("abstain", 0),
                c.get("data_deficient", 0),
                c.get("unconfirmed", 0),
                rec.get("estimability", "-"),
            ]
        )
    d.table(
        ["arm", "destab", "functional", "abstain", "data_deficient", "unconfirmed", "estimability"],
        rows,
    )

    # ---- 5 external ---------------------------------------------------
    d.h1("5. External variant validation (independent labels)")
    d.h2("5.1 Variant AUROC", f"{evidence}/external_validator/results.json")
    rows = []
    for src, rec in sorted((external.get("variant_external_validation") or {}).items()):
        if not isinstance(rec, dict):
            continue
        ci = rec.get("confidence_interval") or {}
        rows.append(
            [
                src,
                _n(rec.get("value")),
                _n(ci.get("lower")),
                _n(ci.get("upper")),
                rec.get("eligible_unique_variants"),
                rec.get("gold_positive_variants"),
                rec.get("gold_negative_variants"),
                rec.get("excluded_rows_or_duplicate_variants"),
                (rec.get("calibration") or {}).get("status"),
            ]
        )
    d.table(
        [
            "source",
            "auroc",
            "ci_lo",
            "ci_hi",
            "variants",
            "positive",
            "negative",
            "excluded",
            "calibration",
        ],
        rows,
    )
    d.kv("abstention", (external.get("abstention") or {}).get("status"))
    d.kv("abstention_reason", (external.get("abstention") or {}).get("reason"))

    # ---- 6 cross-cohort -----------------------------------------------
    d.h1("6. Internal to external transfer")
    d.h2("6.1 Arm means", f"{root}/paper-pipeline/cross_cohort/results.json")
    rows = []
    for arm, rec in sorted((cross.get("arms") or {}).items()):
        internal = (rec.get("internal_macro_f1") or {}).get("mean")
        ext = (rec.get("external_macro_f1") or {}).get("mean")
        auroc = (rec.get("external_idh_mutation_auroc") or {}).get("mean")
        drop = None if internal is None or ext is None else internal - ext
        rows.append([arm, _n(internal), _n(ext), _n(drop), _n(auroc)])
    d.table(["arm", "internal_macroF1", "external_macroF1", "drop", "external_IDH_auroc"], rows)
    d.h2("6.2 Proposal metrics", f"{root}/paper-pipeline/cross_cohort/results.json")
    for key, value in sorted((cross.get("proposal_metrics") or {}).items()):
        d.kv(key, str(value)[:90])
    d.kv("status", cross.get("status"))

    d.h2(
        "6.3 Significance of the confirmed-gene advantage",
        f"{root}/paper-pipeline/cross_cohort/significance.json",
    )
    rows = []
    for name, rec in sorted(significance.items()):
        if not isinstance(rec, dict) or "point_estimate" not in rec:
            continue
        pt, boot, perm = (
            rec["point_estimate"],
            rec.get("bootstrap") or {},
            rec.get("permutation") or {},
        )
        rows.append(
            [
                rec.get("comparator_arm", name),
                _n(pt.get("target_internal_to_external_macro_f1_drop")),
                _n(pt.get("comparator_internal_to_external_macro_f1_drop")),
                _n(pt.get("confirmed_drop_advantage")),
                _n(boot.get("ci_2_5")),
                _n(boot.get("ci_97_5")),
                _n(perm.get("p_value_one_sided_raw"), 3),
                _n(perm.get("p_value_one_sided_holm"), 3),
                _n(perm.get("p_value_two_sided_holm"), 3),
            ]
        )
    d.table(
        [
            "comparator",
            "target_drop",
            "comp_drop",
            "advantage",
            "ci_lo",
            "ci_hi",
            "p_raw_1s",
            "p_holm_1s",
            "p_holm_2s",
        ],
        rows,
    )
    head = significance.get("headline") or {}
    pc = head.get("patient_counts") or {}
    d.text(
        "",
        f"internal patients {pc.get('internal_tcga')}   external patients {pc.get('external_cgga')}",
        f"holm family size  {(head.get('permutation') or {}).get('holm_family_size')}",
        f"replicates        bootstrap {(head.get('bootstrap') or {}).get('replicates_requested')}"
        f", permutation {(head.get('permutation') or {}).get('replicates')}",
    )

    # ---- 7 baselines --------------------------------------------------
    d.h1("7. Conventional baselines, same cohort and split")
    rows = []
    for method in ("pca_logreg", "harmony_knn", "scvi_probe"):
        for seed in (17, 42, 101):
            m = _load(root / "baselines" / "eval" / f"{method}_seed{seed}" / "metrics.json")
            b = m.get("bootstrap") or {}
            f, a = b.get("macro_f1") or {}, b.get("balanced_accuracy") or {}
            if f.get("point_estimate") is not None:
                rows.append(
                    [
                        method,
                        seed,
                        "completed",
                        _n(f.get("point_estimate")),
                        _n(f.get("ci_2_5")),
                        _n(f.get("ci_97_5")),
                        _n(a.get("point_estimate")),
                        f.get("distinct_patients"),
                    ]
                )
            else:
                err = _load(root / "baselines" / f"{method}_seed{seed}" / "run_error.json")
                rows.append(
                    [
                        method,
                        seed,
                        err.get("status", "missing"),
                        "-",
                        "-",
                        "-",
                        "-",
                        str(err.get("reason", ""))[:44],
                    ]
                )
    d.table(
        ["method", "seed", "status", "macroF1", "ci_lo", "ci_hi", "balacc", "patients/reason"], rows
    )

    # ---- 8 donor ------------------------------------------------------
    d.h1("8. Donor / batch audit")
    d.h2("8.1 Silhouette", f"{root}/paper-pipeline/donor_batch_audit/donor_batch_audit.json")
    sil = donor.get("silhouette") or {}
    rows = []
    for dim, key in (("20-D", "twenty_dimensions"), ("2-D", "two_dimensions")):
        rec = sil.get(key) or {}
        rows.append([dim, _n(rec.get("donor")), _n(rec.get("state"))])
    d.table(["dimensions", "donor", "cell_state"], rows)
    for key in ("n_cells", "n_donors", "state_column", "batch_risk_interpretation"):
        d.kv(key, donor.get(key))

    # ---- 9 readiness --------------------------------------------------
    d.h1("9. Paper requirement status")
    d.h2("9.1 Requirements", f"{root}/paper_results.json")
    rows = []
    for name, rec in sorted((paper.get("requirements") or {}).items()):
        if isinstance(rec, dict):
            rows.append([name, rec.get("status"), str(rec.get("reason", "-"))[:56]])
    d.table(["requirement", "status", "reason"], rows)
    done = sum(
        1
        for _, rec in (paper.get("requirements") or {}).items()
        if isinstance(rec, dict) and rec.get("status") == "completed"
    )
    d.text(
        "",
        f"completed {done} of {len(paper.get('requirements') or {})}",
        f"paper_ready {paper.get('paper_ready')}",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(d.lines) + "\n", encoding="utf-8")
    print(f"wrote {output} ({len(d.lines)} lines)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("reports/cpu-run"))
    parser.add_argument("--evidence", type=Path, default=Path("reports/cpu-evidence"))
    parser.add_argument("--output", type=Path, default=Path("reports/COMPLETE_RESULTS.txt"))
    args = parser.parse_args(argv)
    return build(args.root, args.evidence, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
