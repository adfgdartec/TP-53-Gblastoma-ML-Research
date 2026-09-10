#!/usr/bin/env python3
"""Concatenate everything a fresh Claude session needs into one file to paste or attach.

The brief, the template and the register are each authoritative on their own, but a person
handing this off should not have to attach five files in the right order and explain how
they relate. This produces PAPER_HANDOFF_BUNDLE.txt: self-contained, ordered, with an
instruction header, so a session that has read nothing else can write the manuscript.
"""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

PARTS: tuple[tuple[str, str, str], ...] = (
    (
        "PAPER_REWRITE_BRIEF.md",
        "PART 1 of 6 — THE BRIEF: claims, rules, what is withdrawn",
        "Read this first and treat its rules as binding. It is the contract for every "
        "number and every phrasing choice in the manuscript.",
    ),
    (
        "docs/PAPER_TEMPLATE_UNFINISHED_SECTIONS.md",
        "PART 2 of 6 — TEMPLATE for the four sections that have no draft",
        "Introduction, Related Work, Methods, References. Methods is pre-filled from the "
        "artifacts; the others are scaffolds. [EDIT] marks what the author writes.",
    ),
    (
        "docs/PAPER_RESULTS_AND_DISCUSSION.md",
        "PART 3 of 6 — EXISTING PROSE: Results tables, Discussion, Limitations, "
        "Conclusion, two Abstract drafts",
        "Structure is reusable. NUMBERS HERE MAY BE STALE - where this disagrees with "
        "PART 1 or PART 5, those win.",
    ),
    (
        "reports/COMPLETE_RESULTS.txt",
        "PART 4 of 6 — EVERY MEASURED VALUE, organised by section",
        "Use this to fill tables. Nothing here needs recomputing.",
    ),
    (
        "reports/cpu-run/audit/paper_ready_numbers.json",
        "PART 5 of 6 — THE REGISTER: every number with provenance",
        "Authoritative. Entries marked COMPUTED may be used; SUPERSEDED must not be; "
        "check the WITHDRAWN block before citing anything.",
    ),
    (
        "reports/cpu-run/audit/CHANGES.md",
        "PART 6 of 6 — DEFECT LOG: the eight defects and their consequences",
        "This is a contribution of the paper, not an erratum. Results 7 draws on it.",
    ),
)

HEADER = """\
================================================================================
PAPER HANDOFF BUNDLE — glioblastoma single-cell / structural-validation paper
================================================================================

You are writing this manuscript from scratch. You have no conversation history, and
you do not need any: everything required is in the six parts below.

HOW TO USE THIS FILE
  1. Read PART 1 (the brief) completely before writing a word. Its rules are binding.
  2. Write the four sections in PART 2. Methods is already drafted from the data -
     edit its prose, never its numbers.
  3. Reuse the structure in PART 3, but take every number from PART 4 or PART 5.
  4. When two sources disagree, PART 5 (the register) wins, then PART 1, then the rest.

THE FIVE RULES THAT MATTER MOST
  1. Never state a number that is not in PART 4 or PART 5. If it is absent, write that
     it is not available. Do not estimate, interpolate, or infer.
  2. Never write "beats", "outperforms" or "significant" for a comparison whose
     empirical p is >= 0.05. Write direction + percentile + p instead.
  3. Never cite anything in the WITHDRAWN block of PART 5.
  4. Never describe the work as validating against protein folding or stability. No
     stability term was computed. Say "structure-informed variant evidence".
  5. Never describe scGPT as fine-tuned. It is a frozen checkpoint with a linear probe.

WHAT THE PAPER IS
  The headline is a methods result: a structure-informed variant validator has an
  unreported implementation choice - which variant represents a gene - that changes its
  confirmed gene set 2.6-fold and determines whether that set has any predictive value.
  Supporting results cover classification, marker recovery, external variant benchmarks,
  a bounded null, and transfer feasibility. A data-integrity audit is a second
  contribution: of eight defects, five were visible in existing artifacts and unread.

STATUS: every planned analysis is finished. {computed} numbers COMPUTED, {superseded}
SUPERSEDED, {pending} PENDING.
"""


def main() -> int:
    reg = json.loads(
        Path("reports/cpu-run/audit/paper_ready_numbers.json").read_text(encoding="utf-8")
    )

    def walk(o: object) -> list[str]:
        out: list[str] = []
        if isinstance(o, dict):
            prov = o.get("provenance")
            if isinstance(prov, str):
                out.append(prov)
            else:
                for v in o.values():
                    out.extend(walk(v))
        return out

    counts = walk(reg)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    chunks = [
        HEADER.format(
            computed=counts.count("COMPUTED"),
            superseded=counts.count("SUPERSEDED"),
            pending=counts.count("PENDING"),
        ),
        f"Generated {datetime.datetime.now(datetime.UTC):%Y-%m-%d %H:%M UTC} · commit {sha[:12]}",
        f"Regenerate with: PYTHONPATH=src:. .venv-scgpt/bin/python {Path(__file__).name}",
        "",
    ]
    missing = []
    for path, title, note in PARTS:
        p = Path(path)
        bar = "=" * 80
        chunks.append(f"\n\n{bar}\n{title}\n{bar}\nSOURCE FILE: {path}\nNOTE: {note}\n{bar}\n")
        if p.exists():
            chunks.append(p.read_text(encoding="utf-8"))
        else:
            chunks.append(f"[NOT ON DISK: {path}]\n")
            missing.append(path)

    out = Path("PAPER_HANDOFF_BUNDLE.txt")
    out.write_text("\n".join(chunks), encoding="utf-8")
    size = out.stat().st_size
    print(f"wrote {out} ({size / 1024:.1f} KB, ~{size // 4000}k tokens)")
    for path, _, _ in PARTS:
        p = Path(path)
        mark = "ok " if p.exists() else "MISSING"
        print(
            f"  {mark} {path} ({p.stat().st_size / 1024:.1f} KB)"
            if p.exists()
            else f"  {mark} {path}"
        )
    if missing:
        print(f"WARNING: {len(missing)} part(s) missing")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
