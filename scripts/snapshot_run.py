#!/usr/bin/env python3
"""Package everything a run has finished so far into one uploadable archive.

A JupyterHub allocation can be reclaimed at any moment, so partial results have
to be retrievable on a schedule rather than only at the end. This walks a live
output tree, takes only files that are complete, and writes a single atomic
``.tar.gz`` plus a manifest saying what is finished, what is still ranking, and
how far it has got.

It never writes into the run tree and never holds a lock, so it is safe to call
while the GPU lanes are running.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Written continuously by run_matrix; everything else in a run directory is
# either final or a plain-English companion.
IN_FLIGHT_NAMES = ("ranking_checkpoint.jsonl", "checkpoint_status.json")
# Partial writes from any producer. Never archive these.
SKIP_SUFFIXES = (".tmp", ".part", ".lock")
LARGE_SUFFIXES = (".npz", ".pt", ".h5ad", ".parquet")
# Scratch the run creates for itself. Nobody needs a font cache in an upload.
EXCLUDED_DIRS = ("cache", "__pycache__", "runtime_configs")


def _complete_jsonl_lines(path: Path) -> tuple[int, bool]:
    """Count parseable rows, reporting whether a torn trailing line was dropped.

    ``ranking_checkpoint.jsonl`` is appended and fsynced per gene, so a snapshot
    taken mid-append can see a partial final line.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return 0, False
    count = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError:
            return count, index == len(lines) - 1
        count += 1
    return count, False


def run_states(week3_dir: Path) -> list[dict[str, Any]]:
    """One record per run directory: finished, ranking, or started."""
    records: list[dict[str, Any]] = []
    if not week3_dir.is_dir():
        return records
    for run_dir in sorted(path for path in week3_dir.iterdir() if path.is_dir()):
        record: dict[str, Any] = {"run_id": run_dir.name, "state": "started"}
        run_json = run_dir / "run.json"
        if run_json.is_file():
            try:
                payload = json.loads(run_json.read_text(encoding="utf-8"))
                record["state"] = "completed" if payload.get("status") == "completed" else "blocked"
                record["status"] = payload.get("status")
            except (OSError, json.JSONDecodeError):
                record["state"] = "unreadable_run_json"
        else:
            status_path = run_dir / "checkpoint_status.json"
            checkpoint = run_dir / "ranking_checkpoint.jsonl"
            if checkpoint.is_file():
                rows, torn = _complete_jsonl_lines(checkpoint)
                record.update(state="ranking", ranked_rows=rows, torn_trailing_line=torn)
            if status_path.is_file():
                try:
                    status = json.loads(status_path.read_text(encoding="utf-8"))
                    record["stage"] = status.get("stage")
                    record["completed_genes"] = status.get("completed_genes")
                    record["total_genes"] = status.get("total_genes")
                except (OSError, json.JSONDecodeError):
                    pass
        records.append(record)
    return records


def _archivable(path: Path, relative: Path, *, include_large: bool) -> bool:
    if path.suffix in SKIP_SUFFIXES or path.name.startswith("."):
        return False
    if any(part in EXCLUDED_DIRS for part in relative.parts[:-1]):
        return False
    if not include_large and path.suffix in LARGE_SUFFIXES:
        return False
    return path.is_file()


def snapshot(
    run_root: Path,
    output_dir: Path,
    *,
    include_large: bool = False,
    label: str | None = None,
) -> dict[str, Any]:
    """Write one atomic archive of the run tree and return its manifest."""
    if not run_root.is_dir():
        raise ValueError(f"Run root does not exist: {run_root}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"snapshot_{stamp}" + (f"_{label}" if label else "")
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = run_states(run_root / "week3_experiments")
    manifest: dict[str, Any] = {
        "status": "completed",
        "snapshot_utc": stamp,
        "label": label,
        "run_root": str(run_root),
        "includes_large_binaries": include_large,
        "runs": runs,
        "runs_completed": sum(row["state"] == "completed" for row in runs),
        "runs_ranking": sum(row["state"] == "ranking" for row in runs),
        "runs_blocked": sum(row["state"] == "blocked" for row in runs),
    }
    for name_, relative in (
        ("panel_decision", "panel_decision.json"),
        ("benchmark", "cpu/scgpt_benchmark.json"),
        ("paper_results", "paper_results.json"),
        ("week3_evaluation", "week3_evaluation/summary.json"),
        ("results_table", "ALL_RESULTS.txt"),
    ):
        manifest[f"has_{name_}"] = (run_root / relative).is_file()

    manifest_path = output_dir / f"{name}.manifest.json"
    archive_path = output_dir / f"{name}.tar.gz"
    # Build beside the target, then rename: an uploader watching this directory
    # must never see a half-written archive.
    handle, temporary = tempfile.mkstemp(dir=str(output_dir), suffix=".tar.gz.part")
    os.close(handle)
    temporary_path = Path(temporary)
    archived = 0
    total_bytes = 0
    try:
        with tarfile.open(temporary_path, "w:gz") as archive:
            for path in sorted(run_root.rglob("*")):
                if output_dir == path or output_dir in path.parents:
                    continue  # never archive earlier snapshots
                inside = path.relative_to(run_root)
                if not _archivable(path, inside, include_large=include_large):
                    continue
                try:
                    archive.add(path, arcname=str(inside))
                except (OSError, ValueError):
                    continue  # a file that vanished mid-walk is not an error
                archived += 1
                total_bytes += path.stat().st_size
            manifest["files_archived"] = archived
            manifest["uncompressed_bytes"] = total_bytes
            manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
            info = tarfile.TarInfo("SNAPSHOT_MANIFEST.json")
            info.size = len(manifest_bytes)
            archive.addfile(info, io.BytesIO(manifest_bytes))
        temporary_path.replace(archive_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    manifest["archive"] = str(archive_path)
    manifest["archive_bytes"] = archive_path.stat().st_size
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # A stable name for whatever wants to grab "the newest one".
    latest = output_dir / "LATEST"
    latest.write_text(archive_path.name + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument(
        "--include-large",
        action="store_true",
        help="Also archive embeddings and other binaries (much larger, rarely needed to read results).",
    )
    args = parser.parse_args(argv)
    manifest = snapshot(
        args.run_root,
        args.output_dir,
        include_large=args.include_large,
        label=args.label,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
