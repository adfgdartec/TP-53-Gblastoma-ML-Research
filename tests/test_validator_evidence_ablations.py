from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from scripts.run_validator_evidence_ablations import run


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _inputs(tmp_path: Path, *, ddg_observed: bool = True) -> tuple[Path, Path, Path, Path]:
    validator_config = tmp_path / "validator.yaml"
    validator_config.write_text(
        yaml.safe_dump({"plddt_floor": 70, "esm1b_cutoff": -10, "ddg_cutoff": 1}),
        encoding="utf-8",
    )
    stage_config = tmp_path / "stage34.yaml"
    stage_config.write_text(
        yaml.safe_dump({"validator_config": str(validator_config)}), encoding="utf-8"
    )
    candidates = tmp_path / "candidates.jsonl"
    _write_jsonl(
        candidates,
        [
            {"candidate_id": "c-tp53", "gene": "TP53"},
            {"candidate_id": "c-idh1", "gene": "IDH1"},
            {"candidate_id": "c-egfr", "gene": "EGFR"},
            {"candidate_id": "c-amp", "gene": "CDK4"},
        ],
    )
    records = tmp_path / "records.jsonl"
    _write_jsonl(
        records,
        [
            {
                "gene": "TP53",
                "mutation": "R175H",
                "alteration_type": "missense",
                "plddt": 90,
                "esm1b": -5,
                "ddg": 2 if ddg_observed else None,
            },
            {
                "gene": "IDH1",
                "mutation": "R132H",
                "alteration_type": "missense",
                "plddt": 80,
                "esm1b": -12,
                "ddg": 0 if ddg_observed else None,
            },
            {
                "gene": "EGFR",
                "mutation": "A289V",
                "alteration_type": "missense",
                "plddt": 80,
                "esm1b": -5,
                "ddg": 0 if ddg_observed else None,
            },
            {
                "gene": "CDK4",
                "mutation": "amplified",
                "alteration_type": "amplification",
                "plddt": None,
                "esm1b": None,
                "ddg": None,
            },
        ],
    )
    return records, candidates, stage_config, validator_config


def test_runs_one_source_at_a_time_with_frozen_candidates_and_thresholds(tmp_path: Path) -> None:
    records, candidates, config, validator_config = _inputs(tmp_path)

    result = run(records, config, candidates_path=candidates)

    assert result["status"] == "completed"
    assert result["scientifically_complete"] is True
    assert result["candidate_count"] == 4
    assert list(result["arms"]) == [
        "full_evidence",
        "drop_plddt",
        "drop_esm1b",
        "drop_ddg",
    ]
    assert result["arms"]["full_evidence"]["bucket_counts"] == {
        "destabilizing_driver": 1,
        "functional_driver": 1,
        "abstain": 1,
        "unconfirmed": 1,
        "data_deficient": 0,
    }
    assert result["arms"]["drop_plddt"]["bucket_counts"]["functional_driver"] == 1
    assert result["arms"]["drop_plddt"]["bucket_counts"]["data_deficient"] == 2
    assert result["arms"]["drop_esm1b"]["bucket_counts"]["data_deficient"] == 3
    assert result["arms"]["drop_ddg"]["bucket_counts"]["functional_driver"] == 1
    assert result["arms"]["drop_ddg"]["bucket_counts"]["data_deficient"] == 2
    assert len(result["assignments"]) == 16
    assert {row["candidate_id"] for row in result["assignments"]} == {
        "c-tp53",
        "c-idh1",
        "c-egfr",
        "c-amp",
    }
    assert result["ablation_contract"]["missing_values_imputed"] is False
    assert result["provenance"]["records_sha256"] == hashlib.sha256(
        records.read_bytes()
    ).hexdigest()
    assert result["provenance"]["validator_config_sha256"] == hashlib.sha256(
        validator_config.read_bytes()
    ).hexdigest()


def test_reports_source_absence_as_non_estimable_without_inventing_values(tmp_path: Path) -> None:
    records, candidates, config, _ = _inputs(tmp_path, ddg_observed=False)

    result = run(records, config, candidates_path=candidates)

    assert result["status"] == "completed_with_blockers"
    assert result["scientifically_complete"] is False
    drop_ddg = result["arms"]["drop_ddg"]
    assert drop_ddg["source_coverage_before_removal"]["observed_count"] == 0
    assert drop_ddg["estimability"]["non_estimable"] is True
    assert "No missense candidate has an observed ddg value" in drop_ddg["estimability"]["reason"]
    assert result["blockers"] == [
        {
            "arm": "drop_ddg",
            "type": "non_estimable_missing_source_coverage",
            "reason": drop_ddg["estimability"]["reason"],
        }
    ]
    ddg_rows = [row for row in result["assignments"] if row["arm"] == "drop_ddg"]
    assert all(row["source_present_before_removal"] is False for row in ddg_rows[:3])
