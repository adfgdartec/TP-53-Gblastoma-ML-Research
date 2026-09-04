#!/usr/bin/env python3
"""Re-bucket frozen Stage 3 candidates after dropping one evidence source.

The ablations deliberately call the production validator unchanged.  An arm
removes exactly one observed field (pLDDT, ESM1b, or ddG) from every aligned
record, then applies the same frozen thresholds and decision-tree ordering as
the full-evidence arm.  Missing evidence is therefore allowed to produce the
validator's existing ``data_deficient`` outcome; it is never imputed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import validator
from gbm_study.plain_english import write_json_with_explanation
from scripts.run_stage34_validation import (
    CONFIRMED,
    _align,
    _counts,
    _read_jsonl,
    _record,
    _sha256,
)
from validator import GeneRecord, Thresholds, Verdict

ABLATIONS: tuple[tuple[str, str | None], ...] = (
    ("full_evidence", None),
    ("drop_plddt", "plddt"),
    ("drop_esm1b", "esm1b"),
    ("drop_ddg", "ddg"),
)


def _drop(records: list[GeneRecord], field: str | None) -> list[GeneRecord]:
    if field is None:
        return list(records)
    if field not in {"plddt", "esm1b", "ddg"}:
        raise ValueError(f"Unsupported evidence field: {field}")
    if field == "plddt":
        return [replace(record, plddt=None) for record in records]
    if field == "esm1b":
        return [replace(record, esm1b=None) for record in records]
    return [replace(record, ddg=None) for record in records]


def _transition_counts(full: list[Verdict], ablated: list[Verdict]) -> dict[str, int]:
    found = Counter(
        f"{before.outcome.value}->{after.outcome.value}"
        for before, after in zip(full, ablated, strict=True)
    )
    return dict(sorted(found.items()))


def _source_coverage(records: list[GeneRecord], field: str) -> dict[str, Any]:
    missense = [record for record in records if record.alteration_type == "missense"]
    observed = sum(getattr(record, field) is not None for record in missense)
    return {
        "eligible_missense_count": len(missense),
        "observed_count": observed,
        "missing_count": len(missense) - observed,
        "observed_fraction": observed / len(missense) if missense else None,
    }


def _estimability(
    *, field: str | None, records: list[GeneRecord], full_verdicts: list[Verdict]
) -> dict[str, Any]:
    if field is None:
        return {
            "status": "reference_arm",
            "non_estimable": False,
            "reason": "Frozen full-evidence validator reference.",
        }
    coverage = _source_coverage(records, field)
    if coverage["eligible_missense_count"] == 0:
        return {
            "status": "non_estimable",
            "non_estimable": True,
            "reason": "The frozen candidate set contains no missense records.",
        }
    if coverage["observed_count"] == 0:
        return {
            "status": "non_estimable",
            "non_estimable": True,
            "reason": (
                f"No missense candidate has an observed {field} value, so removing "
                "that source cannot measure its contribution."
            ),
        }
    if not any(verdict.outcome in CONFIRMED for verdict in full_verdicts):
        return {
            "status": "descriptive_only",
            "non_estimable": False,
            "reason": (
                "The source-removal transition is measurable, but the full-evidence "
                "arm confirms zero candidates; confirmed-set retention is descriptive only."
            ),
        }
    return {
        "status": "estimable",
        "non_estimable": False,
        "reason": "At least one eligible record contains the removed source.",
    }


def run(records_path: Path, config_path: Path, *, candidates_path: Path) -> dict[str, Any]:
    """Run the three one-source-at-a-time ablations on one frozen candidate set."""
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Stage 3/4 config must be a YAML object")
    validator_config = Path(str(config.get("validator_config", "config/validator.yaml")))
    thresholds = Thresholds.from_yaml(validator_config)

    candidates = _read_jsonl(candidates_path)
    record_rows = _read_jsonl(records_path)
    scopes = {str(row.get("analysis_scope", "full_scale")) for row in record_rows}
    if len(scopes) != 1:
        raise ValueError(f"Validator records mix analysis scopes: {sorted(scopes)}")
    analysis_scope = next(iter(scopes))
    publication_ready = analysis_scope == "full_scale" and all(
        bool(row.get("publication_ready", True)) for row in record_rows
    )
    evidence = [_record(row) for row in record_rows]
    candidate_ids, records, full_verdicts, alignment = _align(candidates, evidence, thresholds)

    full_outcomes = [verdict.outcome.value for verdict in full_verdicts]
    arms: dict[str, dict[str, Any]] = {}
    assignments: list[dict[str, Any]] = []
    non_estimable_arms: list[str] = []

    for arm_name, removed_field in ABLATIONS:
        arm_records = _drop(records, removed_field)
        verdicts = (
            full_verdicts
            if removed_field is None
            else validator.classify_many(arm_records, thresholds)
        )
        if len(verdicts) != len(candidate_ids):
            raise RuntimeError(f"{arm_name} did not return one verdict per candidate")
        changed = sum(
            before.outcome != after.outcome
            for before, after in zip(full_verdicts, verdicts, strict=True)
        )
        confirmed = sum(verdict.outcome in CONFIRMED for verdict in verdicts)
        estimability = _estimability(
            field=removed_field, records=records, full_verdicts=full_verdicts
        )
        if estimability["non_estimable"]:
            non_estimable_arms.append(arm_name)
        arms[arm_name] = {
            "removed_evidence": removed_field,
            "bucket_counts": _counts(verdicts),
            "confirmed_count": confirmed,
            "changed_from_full_count": changed,
            "changed_from_full_fraction": changed / len(verdicts),
            "transition_counts": _transition_counts(full_verdicts, verdicts),
            "source_coverage_before_removal": (
                None if removed_field is None else _source_coverage(records, removed_field)
            ),
            "estimability": estimability,
        }
        for candidate_id, record, verdict, full_outcome in zip(
            candidate_ids, records, verdicts, full_outcomes, strict=True
        ):
            assignments.append(
                {
                    "candidate_id": candidate_id,
                    "gene": verdict.gene,
                    "mutation": verdict.mutation,
                    "alteration_type": record.alteration_type,
                    "arm": arm_name,
                    "removed_evidence": removed_field,
                    "outcome": verdict.outcome.value,
                    "full_evidence_outcome": full_outcome,
                    "changed_from_full": verdict.outcome.value != full_outcome,
                    "stage5_kept": verdict.outcome in CONFIRMED,
                    "reason": verdict.reason,
                    "source_present_before_removal": (
                        None
                        if removed_field is None
                        else getattr(record, removed_field) is not None
                    ),
                }
            )

    thresholds_dict = {
        "plddt_floor": thresholds.plddt_floor,
        "esm1b_cutoff": thresholds.esm1b_cutoff,
        "ddg_cutoff": thresholds.ddg_cutoff,
    }
    return {
        "status": (
            "completed_with_blockers"
            if non_estimable_arms or not publication_ready
            else "completed"
        ),
        "analysis_scope": analysis_scope,
        "publication_ready": publication_ready,
        "scientifically_complete": not non_estimable_arms and publication_ready,
        "candidate_count": len(candidate_ids),
        "ablation_contract": {
            "design": "one_evidence_source_removed_at_a_time",
            "reference_arm": "full_evidence",
            "candidate_set_frozen": True,
            "thresholds_frozen": True,
            "classifier_unchanged": True,
            "missing_values_imputed": False,
            "interpretation": (
                "Each removed measurement is set to null and the production validator is "
                "rerun; data_deficient is an intentional outcome, not a failed execution."
            ),
        },
        "thresholds": thresholds_dict,
        "arms": arms,
        "assignments": assignments,
        "candidate_alignment": {
            **alignment,
            "records_are_candidate_aligned": True,
        },
        "blockers": [
            {
                "arm": arm,
                "type": "non_estimable_missing_source_coverage",
                "reason": arms[arm]["estimability"]["reason"],
            }
            for arm in non_estimable_arms
        ]
        + (
            [
                {
                    "type": "pilot_scope_not_publication_ready",
                    "reason": (
                        "Evidence-source transitions are estimable for this pilot, but the "
                        "input is not a full-scale publication-ready evidence set."
                    ),
                }
            ]
            if not publication_ready
            else []
        ),
        "provenance": {
            "records_path": str(records_path),
            "records_sha256": _sha256(records_path),
            "candidates_path": str(candidates_path),
            "candidates_sha256": _sha256(candidates_path),
            "config_path": str(config_path),
            "config_sha256": _sha256(config_path),
            "validator_config_path": str(validator_config),
            "validator_config_sha256": _sha256(validator_config),
            "validator_module_path": str(Path(validator.__file__).resolve()),
            "validator_module_sha256": _sha256(Path(validator.__file__).resolve()),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/stage34.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run(args.records, args.config, candidates_path=args.candidates)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        result = {
            "status": "failed",
            "scientifically_complete": False,
            "reason": str(exc),
            "blockers": [{"type": "execution_failure", "reason": str(exc)}],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_with_explanation(args.output, result)
    summary = {
        key: result.get(key)
        for key in (
            "status",
            "analysis_scope",
            "publication_ready",
            "scientifically_complete",
            "candidate_count",
            "arms",
            "blockers",
        )
        if key in result
    }
    summary["full_report"] = str(args.output)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if str(result.get("status", "")).startswith("completed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
