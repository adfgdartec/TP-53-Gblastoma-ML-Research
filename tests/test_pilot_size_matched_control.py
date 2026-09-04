from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.run_pilot_size_matched_control import run_control

PILOT_SCOPE = "pilot_feasibility_not_full_cohort"


def _write_pilot(tmp_path: Path, *, genes: list[str], confirmed: list[str]) -> Path:
    candidates = tmp_path / "candidates.jsonl"
    outcomes = tmp_path / "outcomes.jsonl"
    candidates.write_text(
        "".join(json.dumps({"gene": gene}) + "\n" for gene in genes), encoding="utf-8"
    )
    outcomes.write_text(
        "".join(
            json.dumps(
                {
                    "gene": gene,
                    "outcome": ("destabilizing_driver" if gene in confirmed else "data_deficient"),
                }
            )
            + "\n"
            for gene in genes
        ),
        encoding="utf-8",
    )
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")
    config = tmp_path / "pilot.yaml"
    config.write_text(
        "\n".join(
            [
                f"candidate_genes_path: {candidates}",
                f"validator_outcomes_path: {outcomes}",
                f"week2_timing_path: {timing}",
                "seeds: [17, 42, 101]",
                "minimum_confirmed_genes: 2",
                "backbone_budget_gpu_seconds: 0",
                f"analysis_scope: {PILOT_SCOPE}",
                "publication_ready: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return config


def _runner(macro_f1: float) -> Any:
    def runner(config: Any, ablation: Any, seed: int, backbone: str) -> dict[str, Any]:
        return {
            "embeddings": np.zeros((2, 3), dtype=np.float32),
            "rankings": [{"gene": "X", "score": 1.0, "rank": 1, "seed": seed}],
            "predictions": [
                {
                    "run_id": f"run-{seed}",
                    "method": "scgpt_control",
                    "fold": 0,
                    "seed": seed,
                    "patient_id": "p1",
                    "cell_id": "c1",
                    "true_state": "MES",
                    "predicted_state": "MES",
                    "split": "test",
                    "split_hash": "split",
                    "config_hash": "config",
                    "model_hash": "model",
                    "probability_AC": 0.0,
                    "probability_MES": 1.0,
                    "probability_NPC": 0.0,
                    "probability_OPC": 0.0,
                }
            ],
            "metrics": {"macro_f1": macro_f1, "balanced_accuracy": macro_f1},
        }

    return runner


def test_control_draws_are_size_matched_and_exclude_confirmed_genes(tmp_path: Path) -> None:
    config = _write_pilot(
        tmp_path,
        genes=["TP53", "IDH1", "EGFR", "RPRM", "SOX2", "CD44"],
        confirmed=["TP53", "IDH1"],
    )
    result = run_control(
        config,
        draws=3,
        seed=11,
        work_dir=tmp_path / "work",
        output=tmp_path / "out",
        confirmed_summary=None,
        runner=_runner(0.4),
    )
    assert result["status"] == "completed"
    assert result["panel_size"] == 2
    assert result["confirmed_genes"] == ["IDH1", "TP53"]
    for record in result["draws"]:
        assert len(record["genes"]) == 2
        assert not set(record["genes"]) & {"TP53", "IDH1"}
        assert record["seeds"] == [17, 42, 101]
    # Only the validator-off arm runs, so the panel is exactly the drawn genes.
    assert result["ablation"] == "validator_off"


def test_same_seed_reproduces_the_same_draws(tmp_path: Path) -> None:
    config = _write_pilot(tmp_path, genes=["A", "B", "C", "D", "E", "F", "G"], confirmed=["A", "B"])
    first = run_control(
        config,
        draws=4,
        seed=7,
        work_dir=tmp_path / "w1",
        output=tmp_path / "o1",
        confirmed_summary=None,
        runner=_runner(0.3),
    )
    second = run_control(
        config,
        draws=4,
        seed=7,
        work_dir=tmp_path / "w2",
        output=tmp_path / "o2",
        confirmed_summary=None,
        runner=_runner(0.3),
    )
    assert [row["genes"] for row in first["draws"]] == [row["genes"] for row in second["draws"]]


def test_empirical_p_value_uses_the_add_one_correction(tmp_path: Path) -> None:
    config = _write_pilot(tmp_path, genes=["A", "B", "C", "D", "E", "F"], confirmed=["A", "B"])
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps({"arm_summaries": {"all_on": {"macro_f1": {"mean": 0.9}}}}), encoding="utf-8"
    )
    result = run_control(
        config,
        draws=3,
        seed=5,
        work_dir=tmp_path / "work",
        output=tmp_path / "out",
        confirmed_summary=summary,
        runner=_runner(0.2),
    )
    comparison = result["comparison"]
    assert comparison["control_draws_at_or_above_confirmed"] == 0
    assert comparison["empirical_p_value"] == pytest.approx(0.25)
    assert comparison["confirmed_beats_control"] is False


def test_missing_confirmed_summary_blocks_the_comparison(tmp_path: Path) -> None:
    config = _write_pilot(tmp_path, genes=["A", "B", "C", "D"], confirmed=["A", "B"])
    result = run_control(
        config,
        draws=1,
        seed=3,
        work_dir=tmp_path / "work",
        output=tmp_path / "out",
        confirmed_summary=tmp_path / "absent.json",
        runner=_runner(0.5),
    )
    assert result["comparison"]["status"] == "blocked"
    assert "empirical_p_value" not in result["comparison"]


def test_full_scale_configuration_is_rejected(tmp_path: Path) -> None:
    config = _write_pilot(tmp_path, genes=["A", "B", "C"], confirmed=["A", "B"])
    config.write_text(
        config.read_text(encoding="utf-8").replace(PILOT_SCOPE, "full_scale"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="three-day pilot configuration"):
        run_control(
            config,
            draws=1,
            seed=1,
            work_dir=tmp_path / "work",
            output=tmp_path / "out",
            confirmed_summary=None,
            runner=_runner(0.5),
        )


def test_pool_smaller_than_the_confirmed_panel_is_rejected(tmp_path: Path) -> None:
    config = _write_pilot(tmp_path, genes=["A", "B", "C"], confirmed=["A", "B"])
    with pytest.raises(ValueError, match="Candidate pool is smaller"):
        run_control(
            config,
            draws=1,
            seed=1,
            work_dir=tmp_path / "work",
            output=tmp_path / "out",
            confirmed_summary=None,
            runner=_runner(0.5),
        )
