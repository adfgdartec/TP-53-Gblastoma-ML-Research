#!/usr/bin/env python3
"""Part E1 (mentor review of 10 November 2026): numeric registry.

Collects every numeric leaf (and every NOT_COMPUTED / PARTIAL status string)
from the Part 0 and A-D result files into
reports/mentor_revision_2026-11-11/paper_ready_numbers_2026-11-11.json. Each
entry carries its part, source file, JSON pointer and the source file SHA-256.
Usage: python3 scripts/build_paper_ready_numbers_2026-11-11.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-11-11"
TARGET = OUT / "paper_ready_numbers_2026-11-11.json"
SOURCES = {
    "0": "reproduction_gate_2026-11-11.json",
    "A": "number_alignment_2026-11-11.json",
    "B": ["gene_expression_covariates_2026-11-11.json", "expression_matched_classification_2026-11-11.json"],
    "C": "threshold_free_instability_2026-11-11.json",
    "D": "second_validator_2026-11-11.json",
}
STATUS_PREFIXES = ("NOT_COMPUTED", "PARTIAL", "NOT_FOUND")


def escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def leaves(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, f"{path}/{escape(str(key))}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from leaves(item, f"{path}/{index}")
    else:
        yield path, value


def main() -> int:
    if TARGET.exists():
        raise FileExistsError(TARGET)
    registry = []
    files = {}
    missing = []
    for part, names in SOURCES.items():
        for name in names if isinstance(names, list) else [names]:
            path = OUT / name
            rel = str(path.relative_to(ROOT))
            if not path.is_file():
                missing.append({"part": part, "source_file": rel, "status": "NOT_COMPUTED", "reason": "file not on disk"})
                continue
            files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
            for pointer, value in leaves(json.loads(path.read_text())):
                numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
                status = isinstance(value, str) and value.startswith(STATUS_PREFIXES)
                if numeric or status:
                    registry.append({"part": part, "source_file": rel, "source_key_path": pointer, "value": value,
                                     "kind": "number" if numeric else "status"})
    payload = {
        "provenance": {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                       "script": "scripts/build_paper_ready_numbers_2026-11-11.py", "source_sha256": files},
        "missing_sources": missing,
        "entry_count": len(registry),
        "entry_count_by_part": {p: sum(r["part"] == p for r in registry) for p in SOURCES},
        "registry": registry,
    }
    with TARGET.open("x") as stream:
        json.dump(payload, stream, indent=1, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: payload[k] for k in ("entry_count", "entry_count_by_part", "missing_sources")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
