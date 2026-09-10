from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from scripts.snapshot_run import run_states, snapshot


def _run(root: Path, run_id: str, **files: str) -> Path:
    run_dir = root / "week3_experiments" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (run_dir / name.replace("__", ".")).write_text(content, encoding="utf-8")
    return run_dir


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "run"
    _run(
        root,
        "week3-scgpt-seed17-validator_off",
        run__json=json.dumps({"run_id": "week3-scgpt-seed17-validator_off", "status": "completed"}),
        rankings__jsonl='{"gene": "TP53"}\n',
    )
    _run(
        root,
        "week3-scgpt-seed42-validator_off",
        ranking_checkpoint__jsonl='{"gene": "A"}\n{"gene": "B"}\n',
        checkpoint_status__json=json.dumps(
            {"stage": "ranking", "completed_genes": 2, "total_genes": 300}
        ),
    )
    _run(
        root,
        "week3-scgpt-seed17-all_on",
        run__json=json.dumps({"run_id": "week3-scgpt-seed17-all_on", "status": "blocked"}),
    )
    (root / "cpu").mkdir(parents=True, exist_ok=True)
    (root / "cpu" / "scgpt_benchmark.json").write_text("{}", encoding="utf-8")
    (root / "ALL_RESULTS.txt").write_text("tables", encoding="utf-8")
    return root


def test_states_separate_finished_ranking_and_blocked(tmp_path: Path) -> None:
    states = {row["run_id"]: row for row in run_states(_tree(tmp_path) / "week3_experiments")}
    assert states["week3-scgpt-seed17-validator_off"]["state"] == "completed"
    assert states["week3-scgpt-seed17-all_on"]["state"] == "blocked"
    ranking = states["week3-scgpt-seed42-validator_off"]
    assert ranking["state"] == "ranking"
    assert ranking["ranked_rows"] == 2
    assert ranking["completed_genes"] == 2 and ranking["total_genes"] == 300


def test_a_torn_trailing_checkpoint_line_is_dropped_and_reported(tmp_path: Path) -> None:
    """The ranking file is appended per gene, so a snapshot can catch a half line."""
    root = _tree(tmp_path)
    torn = root / "week3_experiments" / "week3-scgpt-seed42-validator_off"
    (torn / "ranking_checkpoint.jsonl").write_text(
        '{"gene": "A"}\n{"gene": "B"}\n{"gene": "C"', encoding="utf-8"
    )
    states = {row["run_id"]: row for row in run_states(root / "week3_experiments")}
    row = states["week3-scgpt-seed42-validator_off"]
    assert row["ranked_rows"] == 2
    assert row["torn_trailing_line"] is True


def test_snapshot_is_readable_and_carries_its_own_manifest(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    manifest = snapshot(root, tmp_path / "snapshots", label="hourly")
    archive = Path(manifest["archive"])
    assert archive.is_file() and archive.name.endswith("_hourly.tar.gz")
    with tarfile.open(archive) as handle:
        names = handle.getnames()
        embedded = json.loads(handle.extractfile("SNAPSHOT_MANIFEST.json").read())
    assert "ALL_RESULTS.txt" in names
    assert embedded["runs_completed"] == 1
    assert embedded["runs_ranking"] == 1
    assert embedded["runs_blocked"] == 1
    assert embedded["has_results_table"] is True
    assert (tmp_path / "snapshots" / "LATEST").read_text().strip() == archive.name


def test_partial_and_scratch_files_are_never_archived(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "week3_experiments" / "manifest.json.tmp").write_text("{", encoding="utf-8")
    (root / "cache" / "matplotlib").mkdir(parents=True)
    (root / "cache" / "matplotlib" / "fontlist.json").write_text("[]", encoding="utf-8")
    manifest = snapshot(root, tmp_path / "snapshots")
    with tarfile.open(manifest["archive"]) as handle:
        names = handle.getnames()
    assert not [name for name in names if name.endswith(".tmp")]
    assert not [name for name in names if name.startswith("cache/")]


def test_large_binaries_are_excluded_unless_asked_for(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "week3_experiments" / "week3-scgpt-seed17-validator_off" / "embeddings.npz").write_bytes(
        b"\x00" * 2048
    )
    lean = snapshot(root, tmp_path / "lean")
    fat = snapshot(root, tmp_path / "fat", include_large=True)
    with tarfile.open(lean["archive"]) as handle:
        assert not [name for name in handle.getnames() if name.endswith(".npz")]
    with tarfile.open(fat["archive"]) as handle:
        assert [name for name in handle.getnames() if name.endswith(".npz")]


def test_snapshots_never_archive_each_other(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    inside = root / "snapshots"
    first = snapshot(root, inside)
    second = snapshot(root, inside)
    with tarfile.open(second["archive"]) as handle:
        names = handle.getnames()
    assert not [name for name in names if name.startswith("snapshots/")]
    assert Path(first["archive"]).is_file()


def test_no_partial_archive_is_left_behind_on_success(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    output = tmp_path / "snapshots"
    snapshot(root, output)
    assert not list(output.glob("*.part"))


def test_missing_run_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        snapshot(tmp_path / "absent", tmp_path / "snapshots")
