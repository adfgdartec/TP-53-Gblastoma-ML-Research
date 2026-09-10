from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.week3 import ablation_matrix, run_matrix, select_backbones, validator_audit
from gbm_study.plain_english import write_json_with_explanation
from models.scgpt_internal import _candidate_genes, _checkpoint_status, _fingerprint


def test_validator_on_enforces_confirmed_gene_floor(tmp_path: Path) -> None:
    candidates = tmp_path / "candidates.jsonl"
    outcomes = tmp_path / "outcomes.jsonl"
    candidates.write_text('{"gene":"TP53"}\n{"gene":"IDH1"}\n', encoding="utf-8")
    outcomes.write_text(
        '{"gene":"TP53","outcome":"destabilizing_driver"}\n'
        '{"gene":"IDH1","outcome":"data_deficient"}\n',
        encoding="utf-8",
    )
    config = {
        "candidate_genes_path": str(candidates),
        "validator_outcomes_path": str(outcomes),
        "minimum_confirmed_genes": 2,
    }
    with __import__("pytest").raises(ValueError, match="retained 1 confirmed.*requires at least 2"):
        _candidate_genes(config, ["TP53", "IDH1"], True)


def test_ablation_matrix_changes_one_variable_at_a_time() -> None:
    reference, *others = ablation_matrix()
    assert reference.name == "all_on"
    for value in others:
        changes = sum(
            left != right
            for left, right in (
                (reference.validator, value.validator),
                (reference.grn, value.grn),
                (reference.mc_dropout, value.mc_dropout),
            )
        )
        assert changes == 1


def test_backbone_scope_requires_measured_timing() -> None:
    blocked = select_backbones({"status": "blocked"}, seeds=3, ablations=4, budget_gpu_seconds=10)
    assert blocked["backbones"] == ["scGPT"]
    allowed = select_backbones(
        {"status": "completed", "timing": {"projected_gpu_seconds_per_10000_cells": 1.0}},
        seeds=3,
        ablations=4,
        budget_gpu_seconds=12,
    )
    assert allowed["backbones"] == ["scGPT", "CellFM", "Geneformer"]


def test_matrix_persists_embeddings_rankings_predictions_and_seeds(tmp_path: Path) -> None:
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")

    def runner(config: object, ablation: object, seed: int, backbone: str) -> dict[str, object]:
        return {
            "embeddings": np.full((2, 3), seed, dtype=np.float32),
            "embedding_variance": np.zeros((2, 3), dtype=np.float32),
            "embedding_cell_ids": ["c1", "c2"],
            "embedding_patient_ids": ["p1", "p2"],
            "rankings": [{"gene": "TP53", "score": 1.0, "rank": 1, "seed": seed}],
            "predictions": [
                {
                    "run_id": f"run-{seed}",
                    "method": "scgpt_test",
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
            "metrics": {"macro_f1": 1.0},
        }

    output = tmp_path / "runs"
    result = run_matrix({"seeds": [1, 2, 3], "week2_timing_path": str(timing)}, runner, output)
    assert result["status"] == "completed"
    assert result["completed_runs"] == 12
    assert {run["seed"] for run in result["runs"]} == {1, 2, 3}
    assert [run["ablation"]["name"] for run in result["runs"][:3]] == ["all_on"] * 3
    first = Path(result["runs"][0]["artifacts"]["embeddings"])
    assert set(np.load(first).files) == {
        "embeddings",
        "embedding_variance",
        "cell_ids",
        "patient_ids",
    }
    assert (first.parent / "rankings.jsonl").is_file()
    assert (first.parent / "predictions.jsonl").is_file()
    assert (first.parent / "rankings.txt").is_file()
    assert (first.parent / "predictions.txt").is_file()
    assert (output / "manifest.txt").is_file()
    assert (first.parent / "run.txt").is_file()
    assert result["validator_audit"]["status"] == "unavailable"
    assert result["runs"][0]["validator_audit"] == result["validator_audit"]
    assert result["checkpointing"]["manifest_update"] == "after_each_arm_seed"


def test_matrix_can_partition_workers_without_changing_full_design(tmp_path: Path) -> None:
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")

    def runner(config: object, ablation: object, seed: int, backbone: str) -> dict[str, object]:
        return {
            "embeddings": np.ones((1, 2), dtype=np.float32),
            "rankings": [{"gene": "TP53", "score": 1.0}],
            "predictions": [
                {
                    "run_id": f"run-{seed}",
                    "method": "scgpt_test",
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
        }

    result = run_matrix(
        {"seeds": [17, 42, 101], "week2_timing_path": str(timing)},
        runner,
        tmp_path / "worker",
        selected_seeds=[42],
        selected_ablations=["mc_dropout_off"],
    )
    assert result["completed_runs"] == 1
    assert result["seeds"] == [42]
    assert result["selected_ablations"] == ["mc_dropout_off"]
    assert result["worker_scope"] == {
        "selected_run_count": 1,
        "full_scgpt_run_count": 12,
        "is_partial": True,
    }


def test_validator_audit_logs_all_five_buckets_and_candidate_coverage(tmp_path: Path) -> None:
    candidates = tmp_path / "candidates.jsonl"
    outcomes = tmp_path / "outcomes.jsonl"
    candidates.write_text('{"gene":"TP53"}\n{"gene":"IDH1"}\n{"gene":"EGFR"}\n', encoding="utf-8")
    outcomes.write_text(
        '{"gene":"TP53","outcome":"destabilizing_driver","reason":"ddG",'
        '"source_report":"stage34.json","source_status":"completed",'
        '"scientifically_complete":true}\n'
        '{"gene":"IDH1","outcome":"functional_driver","reason":"ESM",'
        '"source_report":"stage34.json","source_status":"completed",'
        '"scientifically_complete":true}\n'
        '{"gene":"EGFR","outcome":"unconfirmed","reason":"cutoffs",'
        '"source_report":"stage34.json","source_status":"completed",'
        '"scientifically_complete":true}\n',
        encoding="utf-8",
    )
    audit = validator_audit(
        {
            "candidate_genes_path": str(candidates),
            "validator_outcomes_path": str(outcomes),
            "minimum_confirmed_genes": 2,
        }
    )
    assert audit["status"] == "complete"
    assert audit["candidate_rows"] == audit["validator_rows"] == 3
    assert audit["stage34_invoked"] is True
    assert audit["bucket_counts"] == {
        "destabilizing_driver": 1,
        "functional_driver": 1,
        "abstain": 0,
        "unconfirmed": 1,
        "data_deficient": 0,
    }
    assert audit["confirmed_genes"] == ["IDH1", "TP53"]
    assert audit["evidence_ready"] is True


def test_matrix_blocks_prediction_rows_that_eval_would_reject(tmp_path: Path) -> None:
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")

    def runner(config: object, ablation: object, seed: int, backbone: str) -> dict[str, object]:
        return {
            "embeddings": np.ones((1, 2), dtype=np.float32),
            "rankings": [{"gene": "TP53", "score": 1.0}],
            "predictions": [{"cell_id": "c1", "predicted_state": "MES"}],
        }

    result = run_matrix(
        {"seeds": [1, 2, 3], "week2_timing_path": str(timing)}, runner, tmp_path / "runs"
    )
    assert result["completed_runs"] == 0
    assert result["blocked_runs"] == 12
    assert all("not eval.py compatible" in run["reason"] for run in result["runs"])


def test_plain_english_companion_has_required_sections(tmp_path: Path) -> None:
    path = tmp_path / "result.json"
    write_json_with_explanation(
        path,
        {"status": "blocked", "reason": "CUDA is unavailable", "next_actions": ["Use a GPU."]},
    )
    text = path.with_suffix(".txt").read_text(encoding="utf-8")
    for heading in (
        "WHAT HAPPENED",
        "WHY",
        "WHAT IS IMPORTANT",
        "WHAT IS CONCERNING",
        "NEXT ACTIONS",
    ):
        assert heading in text


def test_resume_fingerprint_protects_seed_and_checkpoint(tmp_path: Path) -> None:
    config = {"fold": 0, "target_states": ["AC", "MES"], "mc_dropout_passes": 20}
    ablation = ablation_matrix()[0]
    provenance = {"checkpoint_sha256": "checkpoint", "vocabulary_sha256": "vocab"}
    first = _fingerprint(config, ablation, 17, "scGPT", provenance, ["TP53"])
    second = _fingerprint(config, ablation, 42, "scGPT", provenance, ["TP53"])
    assert first != second
    changed_precision = _fingerprint(
        {**config, "precision": "bfloat16"}, ablation, 17, "scGPT", provenance, ["TP53"]
    )
    assert changed_precision != first
    status = tmp_path / "checkpoint_status.json"
    _checkpoint_status(
        status,
        fingerprint=first,
        stage="ranking_genes",
        completed_genes=10,
        total_genes=100,
    )
    assert json.loads(status.read_text())["resume_fingerprint"] == first
    assert json.loads(status.read_text())["completed_ranking_rows"] == 0
    assert "downstream" in json.loads(status.read_text())["stage_description"]
    assert status.with_suffix(".txt").is_file()


def test_completed_runs_survive_a_partial_ablation_manifest(tmp_path: Path) -> None:
    """A --ablation invocation rewrites the manifest; run.json must still count."""
    from experiments.week3 import completed_run_records

    for run_id in ("week3-scgpt-seed17-all_on", "week3-scgpt-seed17-validator_off"):
        run_dir = tmp_path / run_id
        run_dir.mkdir()
        (run_dir / "run.json").write_text(
            json.dumps({"run_id": run_id, "status": "completed", "metrics": {"macro_f1": 0.5}}),
            encoding="utf-8",
        )
    # The manifest remembers only the arm from the most recent invocation.
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "run_id": "week3-scgpt-seed17-validator_off",
                        "status": "completed",
                        "metrics": {"macro_f1": 0.5},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    records = completed_run_records(tmp_path)
    assert [row["run_id"] for row in records] == [
        "week3-scgpt-seed17-all_on",
        "week3-scgpt-seed17-validator_off",
    ]


def test_completed_runs_ignore_blocked_and_unreadable_records(tmp_path: Path) -> None:
    from experiments.week3 import completed_run_records

    good = tmp_path / "week3-scgpt-seed17-all_on"
    good.mkdir()
    (good / "run.json").write_text(
        json.dumps({"run_id": "week3-scgpt-seed17-all_on", "status": "completed"}), encoding="utf-8"
    )
    blocked = tmp_path / "week3-scgpt-seed17-grn_off"
    blocked.mkdir()
    (blocked / "run.json").write_text(
        json.dumps({"run_id": "week3-scgpt-seed17-grn_off", "status": "blocked"}), encoding="utf-8"
    )
    broken = tmp_path / "week3-scgpt-seed17-mc_dropout_off"
    broken.mkdir()
    (broken / "run.json").write_text("{not json", encoding="utf-8")
    assert [row["run_id"] for row in completed_run_records(tmp_path)] == [
        "week3-scgpt-seed17-all_on"
    ]


def _stub_runner(config: object, ablation: object, seed: int, backbone: str) -> dict[str, object]:
    """Minimal eval-compatible runner for manifest-shape tests."""
    return {
        "embeddings": np.ones((1, 2), dtype=np.float32),
        "rankings": [{"gene": "TP53", "score": 1.0}],
        "predictions": [
            {
                "run_id": f"run-{seed}",
                "method": "scgpt_test",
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
    }


def test_successive_ablation_calls_accumulate_in_one_manifest(tmp_path: Path) -> None:
    """One arm per terminal must not erase the arms the other terminals wrote."""
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")
    config = {"seeds": [17, 42, 101], "week2_timing_path": str(timing)}
    output = tmp_path / "matrix"

    first = run_matrix(
        config, _stub_runner, output, selected_seeds=[17], selected_ablations=["all_on"]
    )
    assert first["completed_runs"] == 1

    second = run_matrix(
        config, _stub_runner, output, selected_seeds=[17], selected_ablations=["grn_off"]
    )
    assert second["completed_runs"] == 2
    # This invocation's arm comes first, then the arm adopted from disk.
    assert [run["run_id"] for run in second["runs"]] == [
        "week3-scgpt-seed17-grn_off",
        "week3-scgpt-seed17-all_on",
    ]
    assert second["runs_this_invocation"] == ["week3-scgpt-seed17-grn_off"]
    assert second["runs_adopted_from_disk"] == ["week3-scgpt-seed17-all_on"]
    assert second["selected_ablations"] == ["grn_off"]

    persisted = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["completed_runs"] == 2


def test_manifest_never_adopts_runs_from_a_different_config(tmp_path: Path) -> None:
    """A rerun with a different gene panel must not inherit the old panel's runs."""
    timing = tmp_path / "timing.json"
    timing.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")
    output = tmp_path / "matrix"

    run_matrix(
        {"seeds": [17, 42, 101], "week2_timing_path": str(timing), "estimated_rank_genes": 128},
        _stub_runner,
        output,
        selected_seeds=[17],
        selected_ablations=["all_on"],
    )
    rerun = run_matrix(
        {"seeds": [17, 42, 101], "week2_timing_path": str(timing), "estimated_rank_genes": 300},
        _stub_runner,
        output,
        selected_seeds=[17],
        selected_ablations=["grn_off"],
    )
    assert rerun["completed_runs"] == 1
    assert rerun["runs_adopted_from_disk"] == []
    assert [run["run_id"] for run in rerun["runs"]] == ["week3-scgpt-seed17-grn_off"]


def test_zero_gpu_budget_is_reported_as_no_budget_not_an_overrun() -> None:
    timing = {
        "status": "completed",
        "timing": {"projected_gpu_seconds_per_10000_cells": 10.0},
    }
    scope = select_backbones(timing, seeds=3, ablations=4, budget_gpu_seconds=0.0)
    assert scope["backbones"] == ["scGPT"]
    assert "No GPU budget is configured" in scope["reason"]
    assert "exceeds budget" not in scope["reason"]

    overrun = select_backbones(timing, seeds=3, ablations=4, budget_gpu_seconds=1.0)
    assert "exceeds budget" in overrun["reason"]


def _hammer_manifest(target: Path, tag: int) -> None:
    """Rewrite one manifest repeatedly; the spawn start method must pickle this."""
    from gbm_study.plain_english import write_json_with_explanation

    for _ in range(40):
        write_json_with_explanation(target, {"status": "running", "writer": tag})


def test_concurrent_writers_never_publish_a_torn_manifest(tmp_path: Path) -> None:
    """Seed workers run in parallel terminals against one output directory."""
    import multiprocessing as mp

    target = tmp_path / "manifest.json"
    processes = [mp.Process(target=_hammer_manifest, args=(target, tag)) for tag in range(4)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
        assert process.exitcode == 0
    # Every published version parses: no writer renamed another's partial file.
    assert json.loads(target.read_text(encoding="utf-8"))["status"] == "running"
    assert not list(tmp_path.glob("*.tmp"))
