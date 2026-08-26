from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.merge_week3_worker_manifests import merge


def _manifest(path: Path, runs: list[dict[str, object]]) -> Path:
    path.write_text(
        json.dumps({"configured_seeds": [17, 42, 101], "runs": runs}), encoding="utf-8"
    )
    return path


def test_worker_merge_keeps_missing_runs_visible(tmp_path: Path) -> None:
    path = _manifest(
        tmp_path / "worker.json",
        [{"run_id": "week3-scgpt-seed17-all_on", "status": "completed"}],
    )
    result = merge([path])
    assert result["status"] == "completed_with_blockers"
    assert result["paper_ready"] is False
    assert result["completed_run_count"] == 1
    assert len(result["missing_run_ids"]) == 11


def test_worker_merge_rejects_duplicate_work(tmp_path: Path) -> None:
    run = {"run_id": "week3-scgpt-seed17-all_on", "status": "completed"}
    first = _manifest(tmp_path / "first.json", [run])
    second = _manifest(tmp_path / "second.json", [run])
    with pytest.raises(ValueError, match="Duplicate run_id"):
        merge([first, second])
