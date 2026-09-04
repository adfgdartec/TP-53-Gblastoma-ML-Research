from __future__ import annotations

from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import pytest

from evaluation.external_validator import evaluate_abstention, evaluate_variant_source


def test_variant_auroc_aliases_deduplicate_and_calibrate() -> None:
    frame = pd.DataFrame(
        {
            "Hugo Symbol": ["TP53", "TP53", "EGFR", "IDH1"],
            "HGVS.p": ["R1H", "R1H", "A2V", "R3H"],
            "Clinical Significance": ["Pathogenic", "Pathogenic", "Benign", "Pathogenic"],
            "Validator Score": [0.9, 0.9, 0.1, 0.8],
        }
    )
    result, normalized, calibration = evaluate_variant_source(
        frame, "clinvar", bootstrap_iterations=50
    )
    assert result["status"] == "estimated"
    assert result["value"] == pytest.approx(1.0)
    assert result["eligible_unique_variants"] == 3
    assert result["gold_positive_variants"] == 2
    assert result["calibration"]["status"] == "estimated"
    assert len(normalized) == 3
    assert calibration["count"].sum() == 3


def test_variant_conflicting_duplicate_is_excluded() -> None:
    frame = pd.DataFrame(
        {
            "variant_id": ["v1", "v1", "v2"],
            "true_label": [1, 0, 0],
            "model_score": [0.9, 0.9, 0.1],
        }
    )
    result, normalized, _ = evaluate_variant_source(frame, "dms", bootstrap_iterations=0)
    assert result["status"] == "non_estimable"
    assert result["reason"] == "only_one_gold_class_present"
    assert result["conflicting_variant_ids"] == ["v1"]
    assert normalized["variant_id"].tolist() == ["v2"]


def test_variant_missing_independent_truth_is_explicitly_non_estimable() -> None:
    frame = pd.DataFrame({"variant_id": ["v1", "v2"], "validator_score": [0.2, 0.8]})
    result, normalized, calibration = evaluate_variant_source(frame, "clinvar")
    assert result["status"] == "non_estimable"
    assert result["reason"] == "independent_binary_gold_label_column_absent"
    assert normalized.empty
    assert calibration.empty


def test_lower_is_pathogenic_score_direction() -> None:
    frame = pd.DataFrame(
        {
            "variant": ["a", "b", "c", "d"],
            "assay_label": [1, 1, 0, 0],
            "score": [-5.0, -3.0, 0.0, 2.0],
        }
    )
    result, _, _ = evaluate_variant_source(
        frame, "dms", score_direction="lower_positive", bootstrap_iterations=30
    )
    assert result["value"] == pytest.approx(1.0)
    assert result["calibration"]["status"] == "non_estimable"


def test_abstention_is_patient_balanced_and_stratified() -> None:
    frame = pd.DataFrame(
        {
            "patient": ["p1", "p1", "p1", "p2", "p3", "p4"],
            "candidate_id": ["a", "b", "c", "d", "e", "f"],
            "event_type": [
                "amplification",
                "amplification",
                "silencing",
                "amplification",
                "missense",
                "missense",
            ],
            "gold_abstain": [1, 1, 1, 1, 0, 0],
            "predicted_outcome": [
                "abstain",
                "abstain",
                "unconfirmed",
                "abstain",
                "unconfirmed",
                "abstain",
            ],
            "probability_abstain": [0.9, 0.8, 0.7, 0.9, 0.2, 0.6],
        }
    )
    result, normalized, metrics, calibration = evaluate_abstention(frame, bootstrap_iterations=50)
    assert result["status"] == "estimated"
    combined = metrics.set_index("group").loc["amplified_or_silenced"]
    # p1 accuracy is 2/3 and p2 accuracy is 1, so patients receive equal weight.
    assert combined["accuracy"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert combined["candidate_weighted_accuracy"] == pytest.approx(3 / 4)
    assert metrics.set_index("group").loc["missense", "accuracy"] == pytest.approx(0.5)
    assert len(normalized) == 6
    assert calibration["count"].sum() == 6


def test_abstention_does_not_infer_gold_from_alteration_type() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": ["a", "b"],
            "alteration_type": ["amplification", "missense"],
            "predicted_outcome": ["abstain", "unconfirmed"],
        }
    )
    result, normalized, metrics, calibration = evaluate_abstention(frame)
    assert result["status"] == "non_estimable"
    assert result["reason"] == "independent_gold_abstention_column_absent"
    assert normalized.empty and metrics.empty and calibration.empty


def test_cluster_bootstrap_preserves_repeated_patient_draws() -> None:
    from evaluation.external_validator import _bootstrap_interval

    frame = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2"],
            "correct": [0, 0, 1],
        }
    )

    def equally_weight_draws(sample: pd.DataFrame) -> float:
        return float(sample.groupby("_bootstrap_cluster")["correct"].mean().mean())

    result = _bootstrap_interval(
        frame,
        equally_weight_draws,
        cluster_column="patient_id",
        iterations=100,
        seed=4,
    )
    assert result["status"] == "estimated"
    # With two patient clusters, [p1,p1] and [p2,p2] are valid extreme draws.
    assert result["lower"] == pytest.approx(0.0)
    assert result["upper"] == pytest.approx(1.0)


def test_runner_writes_non_estimable_outputs_when_inputs_absent(tmp_path: Path) -> None:
    from scripts.run_external_validator_metrics import run

    output = tmp_path / "report"
    result = run(
        output=output,
        search_root=tmp_path / "empty",
        clinvar_path=None,
        dms_path=None,
        abstention_path=None,
        clinvar_score_direction="higher_positive",
        dms_score_direction="higher_positive",
        bootstrap_iterations=10,
        seed=17,
    )
    assert result["status"] == "completed_with_blockers"
    assert result["variant_external_validation"]["clinvar"]["status"] == "non_estimable"
    assert (output / "results.json").is_file()
    assert (output / "paper_metrics.csv").is_file()
    assert (output / "calibration_bins.csv").is_file()
