"""Part D (mentor review of 23 November 2026): straddle-fraction table per cancer.

Computed from the mutation records and the variant scores only. A Python audit
hook records every file this process opens; the record is written into the
output so the input list is observed, not asserted.

For GBM, LUAD and SKCM, each gene set (961-gene universe; full scored list) and
each score (AlphaMissense on every AM-scored variant; ESM1b on variants scored
by both, as on 11 November):
scored genes; genes with >= 2 scored variants and their share; median
within-gene score range among multi-variant genes; straddling genes (min <
threshold <= max) as a fraction of (i) scored genes, (ii) multi-variant genes,
(iii) the R2 set; R3 (core) and R2 counts; (R3 + straddle) / R3 and whether it
equals R2 / R3 exactly; rule-dependent share of R1 ((R1 - R3) / R1).
Spearman across the three cohorts between fold (R2/R3) and straddle fraction (ii),
values only (n = 3).
Usage: .venv-scgpt/bin/python scripts/run_straddle_table_2026-11-23.py
"""
from __future__ import annotations

import os
import sys

OPENED: list[str] = []


def _audit(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        OPENED.append(os.fsdecode(args[0]))


sys.addaudithook(_audit)

import csv  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-11-23"
RESULT = OUT / "straddle_table_2026-11-23.json"
CSV_OUT = OUT / "straddle_table_2026-11-23.csv"
CODE_SUFFIXES = (".py", ".pyc", ".so", ".dylib", ".pth", ".typed")
FORBIDDEN_MARKERS = (".h5ad", "artifacts/models", "checkpoint", ".pt", ".ckpt", ".safetensors", "vocab.json",
                     "size_controlled", "expression_matched", "gene_expression_covariates", "predictions",
                     "embeddings", "neftel", "runtime_week3")


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def row_for(engine, rd, data_by_gene: dict, score: str) -> dict:
    threshold = rd.THRESHOLDS[score]
    rules = engine.RULES
    sets = engine.confirmed_sets(data_by_gene, threshold)
    r1, r2, r3 = sets[rules[0]], sets[rules[1]], sets[rules[2]]
    core = set.intersection(*(sets[r] for r in rules))
    assert core == r3
    scored = len(data_by_gene)
    multi = {g: rows for g, rows in data_by_gene.items() if len(rows) >= 2}
    ranges = [max(r["score"] for r in rows) - min(r["score"] for r in rows) for rows in multi.values()]
    strad = {g for g, rows in data_by_gene.items() if rd.straddles(rows, threshold)}
    assert strad == r2 - r3, "straddle set must equal R2 minus R3"
    assert strad <= set(multi), "a single-variant gene cannot straddle"
    na = "NOT_COMPUTED: zero denominator"
    implied = (len(r3) + len(strad)) / len(r3) if r3 else na
    fold = len(r2) / len(r3) if r3 else na
    return {
        "scored_genes": scored,
        "multi_variant_genes": len(multi),
        "multi_variant_share": len(multi) / scored if scored else na,
        "median_within_gene_range_multi_variant": statistics.median(ranges) if ranges else na,
        "straddling_genes": len(strad),
        "straddle_fraction_of_scored": len(strad) / scored if scored else na,
        "straddle_fraction_of_multi_variant": len(strad) / len(multi) if multi else na,
        "straddle_fraction_of_R2": len(strad) / len(r2) if r2 else na,
        "R3_core": len(r3),
        "R2": len(r2),
        "R1": len(r1),
        "fold_R2_over_R3": fold,
        "implied_max_spread_R3_plus_straddle_over_R3": implied,
        "implied_equals_R2_over_R3_exactly": (len(r3) + len(strad)) == len(r2) and implied == fold,
        "R1_rule_dependent": len(r1 - r3),
        "R1_rule_dependent_share": len(r1 - r3) / len(r1) if r1 else na,
    }


def main() -> int:
    for path in (RESULT, CSV_OUT):
        if path.exists():
            raise FileExistsError(path)
    from scipy.stats import spearmanr

    rd = load_module("rule_data_2026_11_23", "scripts/rule_data_2026-11-23.py")
    data = rd.load()
    engine = data["engine"]
    table = []
    for cohort in ("GBM", "LUAD", "SKCM"):
        for gene_set in ("961_universe", "full_scored_list"):
            for score in ("AlphaMissense", "ESM1b"):
                genes = data["common"] if gene_set == "961_universe" else None
                by_gene = rd.scored(data, cohort, score, genes)
                table.append({"cohort": cohort, "gene_set": gene_set, "score": score, **row_for(engine, rd, by_gene, score)})
    spearman = {}
    for gene_set in ("961_universe", "full_scored_list"):
        for score in ("AlphaMissense", "ESM1b"):
            rows = [r for r in table if r["gene_set"] == gene_set and r["score"] == score]
            folds = [r["fold_R2_over_R3"] for r in rows]
            fracs = [r["straddle_fraction_of_multi_variant"] for r in rows]
            rho = spearmanr(folds, fracs).statistic
            spearman[f"{gene_set}/{score}"] = {"cohorts": [r["cohort"] for r in rows], "fold_R2_over_R3": folds,
                                               "straddle_fraction_of_multi_variant": fracs, "spearman_rho": float(rho), "n": 3}

    data_files = sorted({p for p in OPENED if not p.endswith(CODE_SUFFIXES) and "site-packages" not in p
                         and "/lib/python" not in p and not p.startswith("/dev/") and os.path.isfile(p)})
    rel = sorted({str(Path(p).resolve().relative_to(ROOT)) for p in data_files if Path(p).resolve().is_relative_to(ROOT)})
    outside = sorted({p for p in data_files if not Path(p).resolve().is_relative_to(ROOT)})
    outside_summary: dict[str, int] = {}
    for p in outside:
        key = ("system fonts (matplotlib font cache build at import)" if "/Fonts/" in p or p.endswith((".ttf", ".ttc", ".otf"))
               else "matplotlib cache" if "matplotlib" in p else "operating system file")
        outside_summary[key] = outside_summary.get(key, 0) + 1
    forbidden = [p for p in rel + outside if any(m in p.lower() for m in FORBIDDEN_MARKERS)]
    am_files = [p for p in rel if p.startswith("data/external/alphamissense/")]
    other = [p for p in rel if p not in am_files]

    fields = list(table[0].keys())
    with CSV_OUT.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    payload = {
        "provenance": {
            "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "script": "scripts/run_straddle_table_2026-11-23.py", "loader": "scripts/rule_data_2026-11-23.py",
        },
        "variant_basis": {"AlphaMissense": "every AM-scored observed missense variant",
                          "ESM1b": "variants scored by both AM and ESM1b (11 November second-validator basis); values are -LLR, threshold 7.5"},
        "gene_sets": {"961_universe": "genes with >= 1 AM-scored variant in each of GBM, LUAD, SKCM (961); for ESM1b this equals the 961 paired both-scored universe",
                      "full_scored_list": "every frozen-list gene with >= 1 scored variant in that cohort under that score's variant basis"},
        "table": table,
        "spearman_fold_vs_straddle_fraction_of_multi_variant": spearman,
        "spearman_note": "n = 3 cohorts; values only, no p values",
        "inputs_read": {
            "method": "sys.addaudithook 'open' events for this process; Python code files and site-packages excluded",
            "non_alphamissense_files": other,
            "non_alphamissense_files_sha256": {p: sha256(ROOT / p) for p in other if (ROOT / p).is_file() and (ROOT / p).stat().st_size < 2_000_000_000},
            "alphamissense_per_gene_files_opened": len(am_files),
            "alphamissense_files_sha256_manifest": hashlib.sha256("".join(f"{p}\t{sha256(ROOT / p)}\n" for p in am_files).encode()).hexdigest(),
            "files_outside_repository_by_kind": outside_summary,
            "files_outside_repository_non_font": [p for p in outside if not ("/Fonts/" in p or p.endswith((".ttf", ".ttc", ".otf")))],
            "files_matching_model_or_expression_markers": forbidden,
            "markers_checked": list(FORBIDDEN_MARKERS),
            "model_or_expression_input_read": bool(forbidden),
            "frozen_list_note": "reports/cpu-run/audit/vrs_metric.json is opened to read the frozen 1,082-gene list from feature_rows[*].gene; the file also stores model fields (models, held_out_predictions), which are not used",
        },
    }
    with RESULT.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    for r in table:
        print(r["cohort"], r["gene_set"], r["score"], r["scored_genes"], r["multi_variant_genes"], r["straddling_genes"],
              r["R3_core"], r["R2"], round(r["fold_R2_over_R3"], 4), r["implied_equals_R2_over_R3_exactly"])
    print(json.dumps({k: v["spearman_rho"] for k, v in spearman.items()}, indent=2))
    print("repository files opened (non-AM):", other, "| AM files:", len(am_files), "| outside repo:", outside_summary, "| forbidden:", forbidden)
    return 0 if not forbidden else 2


if __name__ == "__main__":
    raise SystemExit(main())
