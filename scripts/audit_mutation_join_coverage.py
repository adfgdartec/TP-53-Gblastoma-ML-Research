#!/usr/bin/env python3
"""Report how much of the frozen candidate universe has any TCGA call."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from gbm_study.plain_english import write_json_with_explanation


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(join_path: Path, candidates_path: Path) -> dict[str, Any]:
    table = pd.read_csv(join_path, low_memory=False)
    required = {"patient_id", "gene_symbol", "alteration_type"}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError("Mutation join lacks columns: " + ", ".join(missing))
    candidate_rows = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    candidates = {
        str(row.get("gene", "")).strip().upper() for row in candidate_rows if row.get("gene")
    }
    called = {
        str(value).strip().upper() for value in table["gene_symbol"].dropna().astype(str)
    }
    covered = sorted(candidates & called)
    return {
        "status": "completed",
        "internal_tcga_patients_in_join": int(table["patient_id"].nunique()),
        "join_rows": int(len(table)),
        "genes_with_any_call": len(called),
        "candidate_genes": len(candidates),
        "candidate_genes_with_any_variant_call": len(covered),
        "candidate_gene_call_coverage": len(covered) / len(candidates) if candidates else None,
        "alteration_type_counts": {
            str(name): int(count)
            for name, count in table["alteration_type"].value_counts().items()
        },
        "covered_candidate_genes": covered,
        "provenance": {
            "join_path": str(join_path),
            "join_sha256": _sha256(join_path),
            "candidates_path": str(candidates_path),
            "candidates_sha256": _sha256(candidates_path),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--join", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(args.join, args.candidates)
        exit_code = 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        result = {"status": "failed", "reason": str(exc)}
        exit_code = 2
    write_json_with_explanation(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
