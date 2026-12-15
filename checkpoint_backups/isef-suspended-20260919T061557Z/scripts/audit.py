#!/usr/bin/env python
"""Run the standing audit over the source tree and the results tree.

Exits non-zero when any error-severity finding is present, so it can sit in `make ci`
beside the tests. Warnings are printed and do not fail the build.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mtg.audit import report, run_all

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(ROOT / "src" / "mtg"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--json", dest="json_out", help="also write the report here")
    args = ap.parse_args(argv)

    findings = run_all(Path(args.src), Path(args.results))
    rep = report(findings)
    for f in findings:
        print(f)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, indent=2))
    errors = rep["n_errors"]
    print(f"\naudit: {rep['n_findings']} findings, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
