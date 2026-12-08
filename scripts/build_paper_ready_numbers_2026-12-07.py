"""Part E1 (final mentor round, 7 December 2026): registry of every number.

Carries forward every entry of reports/mentor_revision_2026-11-11/paper_ready_numbers_2026-11-11.json
unchanged and adds every numeric and boolean leaf of this task's result JSON files, each with its
JSON pointer and source file. Never overwrites.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-12-07"
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "2026-12-07"
TARGET = OUT / f"paper_ready_numbers_{TAG}.json"
PREVIOUS = ROOT / "reports/mentor_revision_2026-11-11/paper_ready_numbers_2026-11-11.json"
NEW = {
    "0": ["reproduction_gate_2026-12-07.json", "reproduction_gate_drivers_2026-12-07.json"],
    "A": ["biological_consequences_2026-12-07.json"],
    "B": ["care_matched_linkage_corrected_2026-12-07.json"],
    "C": ["depmap_dependency_2026-12-07.json"] + ([f"depmap_dependency_rerun_{x}_2026-12-07.json" for x in ("prespecified", "gbm_idhwt", "diffuse_glioma")] if len(sys.argv) > 1 else []),
    "D": ["rule_scoreboard_2026-12-07.json"],
}
VOLATILE = {"generated_utc", "git_sha"}


def leaves(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, path + "/" + str(k).replace("~", "~0").replace("/", "~1"))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from leaves(v, f"{path}/{i}")
    else:
        yield path, value


def main() -> int:
    if TARGET.exists():
        raise FileExistsError(TARGET)
    prev = json.loads(PREVIOUS.read_text())
    registry = [dict(r, carried_from="paper_ready_numbers_2026-11-11.json") for r in prev["registry"]]
    shas = dict(prev["provenance"]["source_sha256"])
    by_part = {}
    for part, files in NEW.items():
        for name in files:
            path = OUT / name
            rel = str(path.relative_to(ROOT))
            shas[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
            data = json.loads(path.read_text())
            for pointer, value in leaves(data):
                if pointer.split("/")[-1] in VOLATILE:
                    continue
                if isinstance(value, float) and value != value:
                    continue  # NaN (prespecified 2-line ESM1b Wilcoxon) is not registered
                if isinstance(value, bool):
                    kind = "boolean"
                elif isinstance(value, (int, float)):
                    kind = "number"
                else:
                    continue
                registry.append({"kind": kind, "part": f"2026-12-07/{part}", "source_file": rel, "source_key_path": pointer, "value": value})
                by_part[part] = by_part.get(part, 0) + 1
    payload = {
        "entry_count": len(registry),
        "entry_count_carried_forward": len(prev["registry"]),
        "entry_count_new_by_part": by_part,
        "provenance": {"generated_utc": datetime.now(timezone.utc).isoformat(),
                       "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                       "script": "scripts/build_paper_ready_numbers_2026-12-07.py", "source_sha256": shas},
        "registry": registry,
    }
    with TARGET.open("x") as s:
        json.dump(payload, s, indent=1, allow_nan=False)
        s.write("\n")
    print(payload["entry_count"], payload["entry_count_new_by_part"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
