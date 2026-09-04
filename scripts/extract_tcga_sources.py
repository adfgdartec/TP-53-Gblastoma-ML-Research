#!/usr/bin/env python3
"""Extract the exact TCGA mutation/CNA members from the supplied archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from gbm_study.plain_english import write_json_with_explanation


MEMBERS = {
    "mutations": "raw/tcga/data_mutations.txt",
    "cna": "raw/tcga/data_cna.txt",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(archive_root: Path, output: Path) -> dict[str, Any]:
    archives = sorted(path for path in archive_root.glob("*.zip") if path.is_file())
    if not archives:
        raise ValueError(f"No ZIP archives found under {archive_root}")
    found: dict[str, list[tuple[Path, str, int]]] = {name: [] for name in MEMBERS}
    for archive in archives:
        with zipfile.ZipFile(archive) as handle:
            for info in handle.infolist():
                normalized = info.filename.replace("\\", "/")
                for name, suffix in MEMBERS.items():
                    if normalized.endswith(suffix):
                        found[name].append((archive, info.filename, info.file_size))
    ambiguous = {name: rows for name, rows in found.items() if len(rows) != 1}
    if ambiguous:
        detail = "; ".join(
            f"{name}={[(str(archive), member) for archive, member, _ in rows]}"
            for name, rows in ambiguous.items()
        )
        raise ValueError("Expected exactly one archive member per TCGA source: " + detail)
    output.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {}
    for name, rows in found.items():
        archive, member, expected_size = rows[0]
        target = output / Path(member).name
        if not target.is_file() or target.stat().st_size != expected_size:
            temporary = target.with_suffix(target.suffix + ".part")
            with zipfile.ZipFile(archive) as handle, handle.open(member) as source, temporary.open(
                "wb"
            ) as destination:
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
            if temporary.stat().st_size != expected_size:
                raise ValueError(f"Extracted size mismatch for {member}")
            temporary.replace(target)
        artifacts[name] = {
            "path": str(target),
            "sha256": _sha256(target),
            "bytes": target.stat().st_size,
            "archive": str(archive),
            "archive_sha256": _sha256(archive),
            "member": member,
        }
    return {"status": "completed", "artifacts": artifacts}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = extract(args.archive_root, args.output)
        exit_code = 0
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        result = {"status": "failed", "reason": str(exc)}
        exit_code = 2
    write_json_with_explanation(args.output / "extraction_manifest.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
