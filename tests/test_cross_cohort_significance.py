from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.cross_cohort_significance import (
    compare_cross_cohort_arms,
    load_prediction_ledger,
)


def _ledger() -> dict:
    ledger = {}
    for arm, external_correct in (("confirmed_genes", True), ("unconfirmed_genes", False)):
        ledger[arm] = {}
        for seed in (17, 42, 101):
            ledger[arm][seed] = {
                "internal_tcga": {
                    "i0": (0, 0.1),
                    "i1": (1, 0.9),
                    "i2": (0, 0.2),
                    "i3": (1, 0.8),
                },
                "external_cgga": {
                    "e0": (0, 0.1 if external_correct else 0.9),
                    "e1": (1, 0.9 if external_correct else 0.1),
                    "e2": (0, 0.2 if external_correct else 0.8),
                    "e3": (1, 0.8 if external_correct else 0.2),
                },
            }
    return ledger


def test_patient_clustered_significance_is_reproducible_and_directional() -> None:
    kwargs = dict(
        comparator_arms=["unconfirmed_genes"],
        bootstrap_replicates=100,
        permutation_replicates=199,
        seed=7,
    )
    first = compare_cross_cohort_arms(_ledger(), **kwargs)
    second = compare_cross_cohort_arms(_ledger(), **kwargs)
    assert first == second
    headline = first["headline"]
    assert headline["status"] == "completed"
    assert headline["point_estimate"]["confirmed_drop_advantage"] == pytest.approx(1.0)
    assert headline["bootstrap"]["ci_2_5"] == pytest.approx(1.0)
    assert headline["permutation"]["holm_family_size"] == 1
    assert headline["permutation"]["p_value_one_sided_holm"] <= 0.1


def test_missing_prespecified_arm_is_reported_as_blocked() -> None:
    result = compare_cross_cohort_arms(
        _ledger(),
        comparator_arms=["unconfirmed_genes", "missing_arm"],
        bootstrap_replicates=5,
        permutation_replicates=9,
    )
    assert result["status"] == "completed_with_blockers"
    assert result["comparisons"]["confirmed_genes_vs_missing_arm"]["status"] == "blocked"
    assert result["headline"]["permutation"]["holm_family_size"] == 1


def test_ledger_loader_rejects_label_mismatch(tmp_path: Path) -> None:
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    runs = []
    for arm, label in (("confirmed_genes", 0), ("unconfirmed_genes", 1)):
        path = prediction_dir / f"{arm}.jsonl"
        rows = [
            {
                "scope": scope,
                "sample_id": "patient",
                "true_idh_mutant": label,
                "probability_idh_mutant": 0.5,
                "seed": 17,
            }
            for scope in ("internal_tcga", "external_cgga")
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        runs.append(
            {
                "status": "completed",
                "arm": arm,
                "seed": 17,
                "predictions_path": str(path),
            }
        )
    runs_path = tmp_path / "runs.jsonl"
    runs_path.write_text("".join(json.dumps(row) + "\n" for row in runs), encoding="utf-8")
    ledger, _ = load_prediction_ledger(runs_path, repository_root=tmp_path)
    with pytest.raises(ValueError, match="Patient labels differ"):
        compare_cross_cohort_arms(
            ledger,
            comparator_arms=["unconfirmed_genes"],
            bootstrap_replicates=2,
            permutation_replicates=2,
            minimum_seeds=1,
        )
