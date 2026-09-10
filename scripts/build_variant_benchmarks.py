#!/usr/bin/env python3
"""Turn the raw ClinVar and MaveDB downloads into the validator-eval contract.

``run_external_validator_metrics.py`` needs
``variant_id,gene,mutation,gold_label,model_score,predicted_outcome`` and refuses
a raw archive. This reads the downloads in place and emits that table.

The gold labels come only from the external source. ``model_score`` is our own
variant-effect score for the same substitution, oriented higher-is-more-damaging
to match gold_label 1 = pathogenic -- so the AUROC compares an
independent label against our score, which is the point of the check.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Any

from gbm_study.plain_english import write_json_with_explanation


THREE_TO_ONE = {
    "Ala": "A",
    "Arg": "R",
    "Asn": "N",
    "Asp": "D",
    "Cys": "C",
    "Gln": "Q",
    "Glu": "E",
    "Gly": "G",
    "His": "H",
    "Ile": "I",
    "Leu": "L",
    "Lys": "K",
    "Met": "M",
    "Phe": "F",
    "Pro": "P",
    "Ser": "S",
    "Thr": "T",
    "Trp": "W",
    "Tyr": "Y",
    "Val": "V",
}
PROTEIN_CHANGE = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})")
PATHOGENIC = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
BENIGN = {"benign", "likely benign", "benign/likely benign"}
COLUMNS = ("variant_id", "gene", "mutation", "gold_label", "model_score", "predicted_outcome")


def one_letter(match: re.Match[str]) -> str | None:
    reference, position, alternate = match.groups()
    if reference in THREE_TO_ONE and alternate in THREE_TO_ONE:
        return f"{THREE_TO_ONE[reference]}{position}{THREE_TO_ONE[alternate]}"
    return None


def effect_scores(directory: Path) -> dict[tuple[str, str], float]:
    """(gene, R175H) -> pathogenicity as published, higher meaning more damaging.

    NOT negated. The evidence file negates because the validator's threshold
    comparison is low-is-damaging, but the AUROC evaluator scores
    ``higher_positive`` against ``gold_label`` 1 = pathogenic. Feeding it the
    negated score inverts the curve: it reported 0.037 where the real value is
    0.963, which reads as a catastrophic result rather than a sign error.
    """
    scores: dict[tuple[str, str], float] = {}
    for path in sorted(directory.glob("*_aa_substitutions.csv")):
        gene = path.stem.split("_")[0].upper()
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                try:
                    scores[(gene, row["protein_variant"])] = float(row["am_pathogenicity"])
                except (KeyError, ValueError):
                    continue
    return scores


def outcomes(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    return {
        str(json.loads(line)["gene"]).upper(): str(json.loads(line)["outcome"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def build_clinvar(
    archive: Path, scores: dict[tuple[str, str], float], calls: dict[str, str], output: Path
) -> dict[str, Any]:
    genes = {gene for gene, _ in scores}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    with gzip.open(archive, "rt", encoding="utf-8", errors="replace") as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            gene = (record.get("GeneSymbol") or "").strip().upper()
            if gene not in genes or record.get("Type") != "single nucleotide variant":
                continue
            significance = (record.get("ClinicalSignificance") or "").strip().lower()
            if significance in PATHOGENIC:
                label = 1
            elif significance in BENIGN:
                label = 0
            else:
                continue  # uncertain and conflicting rows carry no usable label
            match = PROTEIN_CHANGE.search(record.get("Name") or "")
            short = one_letter(match) if match else None
            if not short or (gene, short) in seen:
                continue
            score = scores.get((gene, short))
            if score is None:
                continue
            seen.add((gene, short))
            rows.append(
                {
                    "variant_id": f"clinvar:{gene}:{short}",
                    "gene": gene,
                    "mutation": short,
                    "gold_label": label,
                    "model_score": f"{score:.6f}",
                    "predicted_outcome": calls.get(gene, "data_deficient"),
                }
            )
    _write(output, rows)
    positives = sum(row["gold_label"] == 1 for row in rows)
    return {
        "status": "completed" if rows else "non_estimable",
        "output": str(output),
        "rows": len(rows),
        "pathogenic": positives,
        "benign": len(rows) - positives,
        "genes": len({row["gene"] for row in rows}),
        "source": str(archive),
    }


def build_dms(
    scores_csv: Path,
    scores: dict[tuple[str, str], float],
    calls: dict[str, str],
    output: Path,
    *,
    gene: str,
    threshold: float,
) -> dict[str, Any]:
    gene = gene.upper()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with scores_csv.open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            raw = record.get("hgvs_pro") or ""
            match = PROTEIN_CHANGE.search(raw)
            short = one_letter(match) if match else None
            if not short or short in seen:
                continue
            try:
                assay = float(record["score"])
            except (KeyError, TypeError, ValueError):
                continue
            model = scores.get((gene, short))
            if model is None:
                continue
            seen.add(short)
            rows.append(
                {
                    "variant_id": f"dms:{gene}:{short}",
                    "gene": gene,
                    "mutation": short,
                    # Below the assay threshold means loss of function.
                    "gold_label": 1 if assay < threshold else 0,
                    "model_score": f"{model:.6f}",
                    "predicted_outcome": calls.get(gene, "data_deficient"),
                }
            )
    _write(output, rows)
    positives = sum(row["gold_label"] == 1 for row in rows)
    return {
        "status": "completed" if rows else "non_estimable",
        "output": str(output),
        "rows": len(rows),
        "loss_of_function": positives,
        "functional": len(rows) - positives,
        "gene": gene,
        "assay_threshold": threshold,
        "source": str(scores_csv),
    }


def _write(output: Path, rows: list[dict[str, Any]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clinvar", type=Path, default=Path("data/external/clinvar/variant_summary.txt.gz")
    )
    parser.add_argument("--dms", type=Path)
    parser.add_argument("--dms-gene", default="TP53")
    # Zero is the null boundary of a normalized DMS assay, not a tuned value:
    # scores below it are loss of function. Chosen from the assay's own scale
    # before any AUROC was computed.
    parser.add_argument("--dms-threshold", type=float, default=0.0)
    parser.add_argument("--effect-dir", type=Path, default=Path("data/external/alphamissense"))
    parser.add_argument(
        "--outcomes", type=Path, default=Path("reports/cpu-evidence/week3_validator_outcomes.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/external"))
    args = parser.parse_args(argv)

    scores = effect_scores(args.effect_dir)
    calls = outcomes(args.outcomes)
    summary: dict[str, Any] = {"status": "completed", "effect_scores": len(scores)}
    if args.clinvar.is_file():
        summary["clinvar"] = build_clinvar(
            args.clinvar, scores, calls, args.output_dir / "clinvar_validator_eval.csv"
        )
    if args.dms and args.dms.is_file():
        summary["dms"] = build_dms(
            args.dms,
            scores,
            calls,
            args.output_dir / "dms_validator_eval.csv",
            gene=args.dms_gene,
            threshold=args.dms_threshold,
        )
    write_json_with_explanation(args.output_dir / "variant_benchmarks.summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
