from __future__ import annotations

import json
from pathlib import Path

from scripts.evaluate_week3_matrix import evaluate_matrix


def test_missing_manifest_is_a_recorded_blocker(tmp_path: Path) -> None:
    output = tmp_path / "evaluation"
    result = evaluate_matrix(
        tmp_path / "week3",
        splits=tmp_path / "splits.json",
        config=tmp_path / "evaluation.yaml",
        output=output,
    )
    assert result["status"] == "completed_with_blockers"
    assert result["evaluated_runs"] == 0
    assert (output / "summary.json").is_file()


def test_manifest_with_only_blocked_runs_does_not_invent_metrics(tmp_path: Path) -> None:
    week3 = tmp_path / "week3"
    week3.mkdir()
    (week3 / "manifest.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "status": "blocked",
                        "run_id": "week3-scgpt-seed17-all_on",
                        "reason": "no confirmed genes",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = evaluate_matrix(
        week3,
        splits=tmp_path / "splits.json",
        config=tmp_path / "evaluation.yaml",
        output=tmp_path / "evaluation",
    )
    assert result["status"] == "completed_with_blockers"
    assert result["runs"] == []
    assert result["evaluated_runs"] == 0
