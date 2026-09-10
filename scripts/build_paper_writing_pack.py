#!/usr/bin/env python3
"""Write the numbers a paper draft needs, grouped by the section that uses them.

Reads only artifacts on disk. Every entry says where it came from, so a sentence
in the draft can be traced back to a file without re-running anything. Missing
inputs are reported as missing rather than filled with a plausible number.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError):
        return []


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.{digits}f}"
    return "-" if value is None else str(value)


def collect(root: Path, evidence: Path) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []

    # --- methods: cohort and model -------------------------------------
    lines = []
    cohort = _load(root / "paper-pipeline/cohort_characteristics/manifest.json") or {}
    splits = _load(Path("splits/combined_full_cohort_neftel_patient_splits.json")) or {}
    if splits:
        lines.append(
            f"Patient split: {len(splits.get('train', []))} train / "
            f"{len(splits.get('validation', []))} validation / {len(splits.get('test', []))} test, "
            "split at the patient level.  [splits/combined_full_cohort_neftel_patient_splits.json]"
        )
    for name, record in sorted((cohort.get("cohorts") or {}).items()):
        counts = record.get("state_counts") or {}
        lines.append(
            f"{name}: {record.get('cells', '-')} cells, {record.get('patients', '-')} patients"
            + (f", states {counts}" if counts else "")
            + "  [paper-pipeline/cohort_characteristics/manifest.json]"
        )
    lines.append(
        "scGPT is used FROZEN: no backward(), optimizer or .train() call exists in src/models/. "
        "Only a linear probe (LogisticRegression, class_weight=balanced) on the frozen embeddings "
        "and the conventional baselines are trained.  [src/models/scgpt_internal.py:439]"
    )
    sections.append(("METHODS - cohort and model", lines))

    # --- results: baselines --------------------------------------------
    lines = []
    for method in ("pca_logreg", "harmony_knn", "scvi_probe"):
        scores = []
        interval: tuple[Any, Any] | None = None
        patients = None
        for seed in (17, 42, 101):
            metrics = _load(root / f"baselines/eval/{method}_seed{seed}/metrics.json")
            if not metrics:
                continue
            block = (metrics.get("bootstrap") or {}).get("macro_f1") or {}
            if block.get("point_estimate") is None:
                continue
            scores.append(float(block["point_estimate"]))
            interval = interval or (block.get("ci_2_5"), block.get("ci_97_5"))
            patients = block.get("distinct_patients")
        if scores:
            spread = statistics.stdev(scores) if len(scores) > 1 else 0.0
            lines.append(
                f"{method}: macro-F1 {_fmt(statistics.mean(scores))} (sd {_fmt(spread)}), "
                f"95% CI [{_fmt(interval[0] if interval else None)}, "
                f"{_fmt(interval[1] if interval else None)}] over {patients} patient clusters, "
                f"{len(scores)} seeds.  [{root}/baselines/eval/]"
            )
        else:
            error = _load(root / f"baselines/{method}_seed17/run_error.json") or {}
            lines.append(f"{method}: NOT AVAILABLE - {error.get('reason', 'no evaluated run')}.")
    lines.append("Chance for four balanced states is 0.2500.")
    sections.append(("RESULTS - conventional baselines (the bar to clear)", lines))

    # --- results: the scGPT matrix --------------------------------------
    lines = []
    summary = _load(root / "week3_evaluation/summary.json") or {}
    runs = [row for row in summary.get("runs", []) if isinstance(row, dict)]
    by_arm: dict[str, list[float]] = {}
    for run in runs:
        arm = str((run.get("ablation") or {}).get("name", "?"))
        value = ((run.get("metrics") or {}).get("bootstrap") or {}).get("macro_f1") or {}
        if value.get("point_estimate") is not None:
            by_arm.setdefault(arm, []).append(float(value["point_estimate"]))
    if by_arm:
        for arm in sorted(by_arm):
            values = by_arm[arm]
            spread = statistics.stdev(values) if len(values) > 1 else 0.0
            lines.append(
                f"{arm}: macro-F1 {_fmt(statistics.mean(values))} (sd {_fmt(spread)}), "
                f"{len(values)} seed(s).  [{root}/week3_evaluation/summary.json]"
            )
        if "all_on" in by_arm and "validator_off" in by_arm:
            gap = statistics.mean(by_arm["all_on"]) - statistics.mean(by_arm["validator_off"])
            lines.append(
                f"Validator on minus off: {_fmt(gap)}. Quote this ONLY beside the "
                "size-matched shuffled-gene control - the arms use different panel sizes."
            )
    else:
        lines.append(f"NOT AVAILABLE - no evaluated runs in {root}/week3_evaluation/summary.json.")
    sections.append(("RESULTS - scGPT ablation matrix", lines))

    # --- results: the validator ------------------------------------------
    lines = []
    outcomes = _jsonl(evidence / "week3_validator_outcomes.jsonl")
    if outcomes:
        buckets: dict[str, int] = {}
        for row in outcomes:
            buckets[str(row.get("outcome"))] = buckets.get(str(row.get("outcome")), 0) + 1
        confirmed = sorted(
            str(row["gene"])
            for row in outcomes
            if row.get("outcome") in {"destabilizing_driver", "functional_driver"}
        )
        lines.append(f"Outcome buckets over {len(outcomes)} candidates: {buckets}")
        lines.append(f"Confirmed genes ({len(confirmed)}): {', '.join(confirmed)}")
        lines.append(
            f"Evidence coverage: {len(confirmed)} of {len(outcomes)} candidates "
            f"({100 * len(confirmed) / len(outcomes):.2f}%) carry confirming protein evidence. "
            "This coverage figure is a finding, not a footnote."
        )
    else:
        lines.append("NOT AVAILABLE - no validator outcomes found.")
    sections.append(("RESULTS - structural validator", lines))

    # --- results: external variant check ---------------------------------
    lines = []
    external = _load(evidence / "external_validator/results.json") or {}
    for key, block in sorted(external.items()):
        if isinstance(block, dict) and "status" in block:
            detail = ", ".join(
                f"{field}={_fmt(block[field])}"
                for field in ("auroc", "point_estimate", "ci_2_5", "ci_97_5", "n")
                if field in block
            )
            lines.append(
                f"{key}: {block['status']}"
                + (f" ({detail})" if detail else "")
                + (f" - {block['reason']}" if block.get("reason") else "")
            )
    if not lines:
        lines.append("NOT AVAILABLE - external validator has not produced results.json.")
    sections.append(("RESULTS - external variant check (ClinVar / DMS)", lines))

    # --- limitations ------------------------------------------------------
    lines = []
    manifest = _load(root / "paper_results.json") or {}
    for name, block in sorted((manifest.get("requirements") or {}).items()):
        if isinstance(block, dict) and block.get("status") != "completed":
            lines.append(
                f"{name}: {block.get('status')} - {block.get('reason', 'no reason given')}"
            )
    audit = _load(root / "paper-pipeline/donor_batch_audit/donor_batch_audit.json") or {}
    silhouette = (audit.get("silhouette") or {}).get("twenty_dimensions") or {}
    if silhouette:
        lines.append(
            f"Donor/batch: 20-D silhouette donor {_fmt(silhouette.get('donor'))} vs state "
            f"{_fmt(silhouette.get('state'))}. Donor explains more variance than cell state; "
            "state this plainly."
        )
    sections.append(("LIMITATIONS - state each of these", lines or ["Nothing outstanding."]))
    return sections


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("reports/cpu-run"))
    parser.add_argument("--evidence", type=Path, default=Path("reports/cpu-evidence"))
    parser.add_argument("--output", type=Path, default=Path("reports/cpu-run/PAPER_NUMBERS.txt"))
    args = parser.parse_args(argv)

    out = ["NUMBERS FOR THE PAPER DRAFT", "=" * 27, f"artifact root: {args.root}", ""]
    for title, lines in collect(args.root, args.evidence):
        out.append(title)
        out.append("-" * len(title))
        out.extend(f"  {line}" for line in lines)
        out.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(out)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
