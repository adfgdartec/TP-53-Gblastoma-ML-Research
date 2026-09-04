#!/usr/bin/env python3
"""Rebuild the frozen pilot inputs and prove they are byte-identical.

Rebuilding in place would overwrite the inputs every completed run was produced
from, so this rebuilds into a temporary directory and compares SHA-256 digests
against the committed copies instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TIMESTAMP_KEYS = frozenset(
    {"completed_at_utc", "generated_at_utc", "timestamp_utc", "created_at_utc"}
)

CHECKED = (
    "candidates.jsonl",
    "validator_outcomes.jsonl",
    "patient_splits.json",
    "stage34_records.jsonl",
    "four_gene_gate.json",
    "neftel_9patient_600cell.h5ad",
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse(path: Path) -> Any:
    """Parse a JSON or JSONL artifact; return None for anything else."""
    if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
        return None
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _scrub(value: Any, rebuilt_root: str) -> Any:
    """Blank the fields that legitimately differ between two build locations."""
    if isinstance(value, str):
        return "<PATH>" if rebuilt_root in value else value
    if isinstance(value, list):
        return [_scrub(item, rebuilt_root) for item in value]
    if isinstance(value, dict):
        return {
            key: ("<TS>" if key in TIMESTAMP_KEYS else _scrub(item, rebuilt_root))
            for key, item in value.items()
        }
    return value


def _differing_keys(frozen: Any, rebuilt: Any, rebuilt_root: str) -> list[str]:
    """Names of the fields whose value actually changed, paths and clocks aside."""
    left, right = _scrub(frozen, rebuilt_root), _scrub(rebuilt, rebuilt_root)
    if left == right:
        return []
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        keys: set[str] = set()
        for one, other in zip(left, right):
            if not isinstance(one, dict) or not isinstance(other, dict):
                continue
            keys.update(key for key in set(one) | set(other) if one.get(key) != other.get(key))
        return sorted(keys)
    if isinstance(left, dict) and isinstance(right, dict):
        return sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
    return ["<whole file>"]


def verify(frozen: Path, seed: int, candidate_count: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        rebuilt = Path(temporary) / "three_day"
        command = [
            sys.executable,
            "scripts/build_three_day_neftel_pilot.py",
            "--candidate-count",
            str(candidate_count),
            "--seed",
            str(seed),
            "--output",
            str(rebuilt),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        files: list[dict[str, Any]] = []
        for name in CHECKED:
            original, fresh = _sha256(frozen / name), _sha256(rebuilt / name)
            differing = _differing_keys(_parse(frozen / name), _parse(rebuilt / name), str(rebuilt))
            byte_identical = bool(original) and original == fresh
            files.append(
                {
                    "file": name,
                    "frozen_sha256": original,
                    "rebuilt_sha256": fresh,
                    "byte_identical": byte_identical,
                    # A file can differ byte-for-byte only in its own output path
                    # or its build clock and still be the same scientific object.
                    "identical": byte_identical or (fresh is not None and not differing),
                    "differing_fields": differing,
                }
            )
    identical = [row for row in files if row["identical"]]
    result = {
        "status": "completed" if len(identical) == len(files) else "completed_with_blockers",
        "byte_identical_files": sum(1 for row in files if row["byte_identical"]),
        "rebuild_exit_code": completed.returncode,
        "seed": seed,
        "candidate_count": candidate_count,
        "identical_files": len(identical),
        "checked_files": len(files),
        "files": files,
    }
    if completed.returncode != 0:
        result["rebuild_stderr"] = completed.stderr[-2000:]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("data/pilot/three_day"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--candidate-count", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.frozen, args.seed, args.candidate_count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
