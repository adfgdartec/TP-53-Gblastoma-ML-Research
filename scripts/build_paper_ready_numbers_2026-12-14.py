"""Registry of every number produced on 14 December 2026 (background test, rule x predictor,
downsampling, worked examples, reproduction gates). Carries forward the 12-08 registry unchanged.
CSV sources are addressed as /rows/<row index>/<column>. Never overwrites."""
from __future__ import annotations
import csv, hashlib, json, math, subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-12-14"
TARGET = OUT / "paper_ready_numbers_2026-12-14.json"
PREVIOUS = ROOT / "reports/mentor_revision_2026-12-07/paper_ready_numbers_2026-12-08.json"
D = "2026-12-14"
CSVS = {
    "E1_AM": [f"background_expectation_{D}.csv", f"background_survivors_{D}.csv"],
    "E1_ESM1b": [f"background_expectation_esm1b_{D}.csv"],
    "E2": [f"rule_by_predictor_summary_{D}.csv", f"rule_by_predictor_tests_{D}.csv", f"rule_by_predictor_jaccard_{D}.csv"],
    "E3": [f"downsampling_summary_{c}_{D}.csv" for c in ("GBM", "LUAD", "SKCM")],
    "E4": [f"worked_examples_selected_{D}.csv", f"worked_examples_genes_{D}.csv"],
}
JSONS = {"E1_AM": [f"background_meta_{D}.json"], "E1_ESM1b": [f"background_esm1b_meta_{D}.json"],
         "gate": [f"reproduction_gate_{D}.json", f"reproduction_gate_end_{D}.json"]}
VOLATILE = {"generated_utc", "git_sha"}


def jleaves(v, path=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from jleaves(x, path + "/" + str(k).replace("~", "~0").replace("/", "~1"))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from jleaves(x, f"{path}/{i}")
    else:
        yield path, v


def main() -> int:
    prev = json.loads(PREVIOUS.read_text())
    registry = [dict(r, carried_from=PREVIOUS.name) for r in prev["registry"]]
    shas = dict(prev["provenance"]["source_sha256"])
    by_part = {}

    def add(part, rel, pointer, value):
        if isinstance(value, bool):
            kind = "boolean"
        elif isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                return
            kind = "number"
        else:
            return
        registry.append({"kind": kind, "part": f"{D}/{part}", "source_file": rel, "source_key_path": pointer, "value": value})
        by_part[part] = by_part.get(part, 0) + 1

    for part, names in CSVS.items():
        for n in names:
            p = OUT / n
            rel = str(p.relative_to(ROOT)); shas[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
            with p.open() as f:
                for i, row in enumerate(csv.DictReader(f)):
                    for col, raw in row.items():
                        try:
                            val = float(raw)
                        except (TypeError, ValueError):
                            continue
                        val = int(val) if raw.strip().lstrip("-").isdigit() else val
                        add(part, rel, f"/rows/{i}/{col}", val)
    for part, names in JSONS.items():
        for n in names:
            p = OUT / n
            rel = str(p.relative_to(ROOT)); shas[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
            for pointer, val in jleaves(json.loads(p.read_text())):
                if pointer.split("/")[-1] in VOLATILE:
                    continue
                add(part, rel, pointer, val)
    payload = {"entry_count": len(registry), "entry_count_carried_forward": len(prev["registry"]), "entry_count_new_by_part": by_part,
               "provenance": {"generated_utc": datetime.now(timezone.utc).isoformat(),
                              "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                              "script": "scripts/build_paper_ready_numbers_2026-12-14.py", "source_sha256": shas},
               "registry": registry}
    with TARGET.open("x") as s:
        json.dump(payload, s, indent=1, allow_nan=False); s.write("\n")
    print(payload["entry_count"], by_part)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
