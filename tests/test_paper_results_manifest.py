from __future__ import annotations

import json
from pathlib import Path

from evaluation.paper_results_manifest import build_paper_results_manifest


def _write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_manifest_does_not_accept_wrong_endpoint_or_missing_evidence(tmp_path: Path) -> None:
    cross = _write(
        tmp_path / "cross.json",
        {
            "status": "completed_with_blockers",
            "endpoint": "cell_state_AC_MES_NPC_OPC",
            "proposal_metrics": {
                "macro_f1": "completed for the IDH endpoint",
                "internal_to_external_performance_drop": "completed for the IDH endpoint",
                "variant_auroc": "blocked: independent labels absent",
                "abstention_accuracy": "blocked: gold labels absent",
                "grn_edge_auroc": {"status": "blocked_small_holdout", "reason": "one edge"},
            },
        },
    )
    result = build_paper_results_manifest({"cross_cohort": cross})
    assert result["paper_ready"] is False
    assert result["requirements"]["external_macro_f1"]["status"] == "non_estimable"
    assert result["requirements"]["variant_auroc"]["status"] == "missing"
    assert result["requirements"]["cohort_characteristics"]["status"] == "missing"


def test_complete_null_significance_is_a_valid_result(tmp_path: Path) -> None:
    significance = _write(
        tmp_path / "significance.json",
        {
            "status": "completed",
            "headline": {
                "status": "completed",
                "bootstrap": {"ci_2_5": -0.2, "ci_97_5": 0.3},
                "permutation": {"p_value_two_sided_holm": 0.8},
            },
        },
    )
    result = build_paper_results_manifest({"significance": significance})
    item = result["requirements"]["confirmed_vs_unconfirmed_significance"]
    assert item["status"] == "completed"
    assert item["claim_supported"] is False


def test_exact_external_validator_schema_requires_both_variant_sources_and_groups(
    tmp_path: Path,
) -> None:
    external = _write(
        tmp_path / "external.json",
        {
            "status": "completed",
            "variant_external_validation": {
                "clinvar": {"status": "estimated", "value": 0.8},
                "dms": {"status": "estimated", "value": 0.7},
            },
            "abstention": {
                "status": "estimated",
                "calibration": {"status": "estimated"},
                "groups": [
                    {"group": "amplified_or_silenced", "status": "estimated"},
                    {"group": "missense", "status": "estimated"},
                ],
            },
            "calibration_plot": {"status": "estimated", "path": "calibration.png"},
        },
    )
    result = build_paper_results_manifest({"external_validator": external})
    assert result["requirements"]["variant_auroc"]["status"] == "completed"
    assert result["requirements"]["abstention_accuracy_and_calibration"]["status"] == "completed"


def test_exact_validator_ablation_schema_preserves_descriptive_limitation(
    tmp_path: Path,
) -> None:
    arms = {
        name: {"estimability": {"status": "estimable"}}
        for name in ("full_evidence", "drop_plddt", "drop_esm1b", "drop_ddg")
    }
    arms["drop_ddg"]["estimability"]["status"] = "descriptive_only"
    ablations = _write(
        tmp_path / "ablations.json",
        {"status": "completed", "scientifically_complete": True, "arms": arms},
    )
    result = build_paper_results_manifest({"validator_ablations": ablations})
    item = result["requirements"]["protein_evidence_ablations"]
    assert item["status"] == "completed_with_limitations"
    assert "drop_ddg" in item["limitations"][0]


def test_week3_requires_every_arm_for_three_seeds(tmp_path: Path) -> None:
    runs = [
        {
            "backbone": "scGPT",
            "seed": seed,
            "status": "completed",
            "ablation": {"name": arm},
        }
        for seed in (17, 42, 101)
        for arm in ("all_on", "validator_off", "grn_off", "mc_dropout_off")
    ]
    week3 = _write(tmp_path / "week3.json", {"status": "completed", "runs": runs})
    result = build_paper_results_manifest({"week3": week3})
    assert result["requirements"]["full_scgpt_ablation_matrix"]["status"] == "completed"


def test_week3_readiness_counts_run_records_a_partial_manifest_omits(tmp_path: Path) -> None:
    """A --ablation invocation used to leave a manifest listing only its own arm."""
    experiments = tmp_path / "week3_experiments"
    experiments.mkdir()
    arms = ("all_on", "validator_off", "grn_off", "mc_dropout_off")
    records = [
        {
            "run_id": f"week3-scgpt-seed{seed}-{arm}",
            "status": "completed",
            "backbone": "scGPT",
            "seed": seed,
            "ablation": {"name": arm},
        }
        for seed in (17, 42, 101)
        for arm in arms
    ]
    for record in records:
        run_dir = experiments / str(record["run_id"])
        run_dir.mkdir()
        _write(run_dir / "run.json", record)
    # The manifest remembers only the arm from the most recent invocation.
    manifest = _write(
        experiments / "manifest.json",
        {"runs": [row for row in records if row["ablation"]["name"] == "grn_off"]},
    )

    result = build_paper_results_manifest({"week3": manifest})
    matrix = result["requirements"]["full_scgpt_ablation_matrix"]
    assert matrix["status"] == "completed"
    assert matrix["completed_run_count"] == 12
    assert matrix["completed_seeds"] == [17, 42, 101]
