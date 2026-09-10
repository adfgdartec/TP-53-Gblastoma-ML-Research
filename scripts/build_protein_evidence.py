#!/usr/bin/env python3
"""Join the cohort's missense calls to downloaded structural evidence.

Emits the versioned ``protein_evidence`` contract: one preselected variant per
gene, with AlphaFold pLDDT at that residue and a variant-effect score.

Two rules keep this from being outcome-tuned:

* The variant chosen for a gene is the one **most often observed in the cohort**,
  ties broken by protein position then HGVSp_Short. Recurrence is a property of
  the patients, not of any score, so the choice cannot be steered by the answer.
* No threshold lives here. This writes evidence; ``validator.py`` decides.

The variant-effect column is whatever source is supplied. AlphaMissense runs
high-is-damaging while the validator's ESM1b comparison is low-is-damaging, so
AlphaMissense scores are written negated and the source/version columns say so
explicitly. Pair that with a validator config whose cutoff is on the same scale.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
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
CONTRACT_COLUMNS = (
    "schema_version",
    "evidence_id",
    "variant_id",
    "gene",
    "protein_accession",
    "evidence_status",
    "alphafold_source",
    "alphafold_version",
    "plddt_score",
    "esm1b_source",
    "esm1b_version",
    "esm1b_score",
    "stability_source",
    "stability_version",
    "delta_delta_g",
)


def short_variant(hgvsp_short: str) -> str | None:
    """``p.R175H`` or ``p.Arg175His`` -> ``R175H``."""
    text = hgvsp_short.strip()
    if text.startswith("p."):
        text = text[2:]
    if len(text) > 6 and text[:3] in THREE_TO_ONE:
        tail = text[3:]
        digits = "".join(ch for ch in tail if ch.isdigit())
        alt = tail[len(digits) :] if tail[: len(digits)] == digits else tail[len(digits) :]
        if alt in THREE_TO_ONE and digits:
            return f"{THREE_TO_ONE[text[:3]]}{digits}{THREE_TO_ONE[alt]}"
        return None
    return text or None


def plddt_at(pdb_path: Path, position: int) -> float | None:
    """AlphaFold writes per-residue pLDDT into the PDB B-factor column."""
    try:
        for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("ATOM") and int(line[22:26]) == position:
                return float(line[60:66])
    except (OSError, ValueError):
        return None
    return None


def cohort_variants(maf: Path, genes: set[str]) -> dict[str, dict[str, Any]]:
    """The most recurrent missense variant per gene, with its join keys."""
    counts: dict[str, Counter[tuple[str, str, int]]] = {}
    with maf.open(newline="", encoding="utf-8", errors="replace") as stream:
        reader = csv.DictReader(
            (line for line in stream if not line.startswith("#")), delimiter="\t"
        )
        for row in reader:
            if row.get("Variant_Classification") != "Missense_Mutation":
                continue
            gene = (row.get("Hugo_Symbol") or "").upper()
            if gene not in genes:
                continue
            accession = (row.get("swissprot_acc_id") or "").strip().split(".")[0]
            hgvsp = (row.get("HGVSp_Short") or "").strip()
            position = (row.get("Protein_position") or "").strip().split("/")[0]
            if not (accession and hgvsp and position.isdigit()):
                continue
            counts.setdefault(gene, Counter())[(accession, hgvsp, int(position))] += 1
    chosen: dict[str, dict[str, Any]] = {}
    for gene, tally in counts.items():
        # Most recurrent first; ties by position then HGVSp_Short, both stable.
        accession, hgvsp, position = min(tally, key=lambda key: (-tally[key], key[2], key[1]))
        chosen[gene] = {
            "accession": accession,
            "hgvsp_short": hgvsp,
            "position": position,
            "observations": tally[(accession, hgvsp, position)],
            "distinct_variants": len(tally),
        }
    return chosen


def alphamissense_scores(directory: Path) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    for path in sorted(directory.glob("*_aa_substitutions.csv")):
        accession = path.stem.split("_")[1]
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                try:
                    scores[(accession, row["protein_variant"])] = float(row["am_pathogenicity"])
                except (KeyError, ValueError):
                    continue
    return scores


def build(
    maf: Path,
    accessions: Path,
    alphafold_dir: Path,
    effect_dir: Path,
    output: Path,
    *,
    effect_source: str,
    effect_version: str,
    alphafold_version: str,
) -> dict[str, Any]:
    genes = {
        line.split("\t")[1].strip().upper()
        for line in accessions.read_text(encoding="utf-8").splitlines()
        if "\t" in line
    }
    variants = cohort_variants(maf, genes)
    scores = alphamissense_scores(effect_dir)
    rows: list[dict[str, Any]] = []
    complete = 0
    for gene in sorted(variants):
        record = variants[gene]
        accession = str(record["accession"])
        short = short_variant(str(record["hgvsp_short"]))
        plddt = plddt_at(alphafold_dir / f"AF-{accession}-F1.pdb", int(record["position"]))
        raw = scores.get((accession, short)) if short else None
        # Negated: the validator's comparison is low-is-damaging, AlphaMissense
        # is high-is-damaging. The source column states the transformation.
        effect = None if raw is None else -float(raw)
        status = "complete" if plddt is not None and effect is not None else "partial"
        complete += status == "complete"
        rows.append(
            {
                "schema_version": "1.0.0",
                "evidence_id": f"evidence-{gene}-{short or 'NA'}",
                "variant_id": f"{gene}:{record['hgvsp_short']}",
                "gene": gene,
                "protein_accession": accession,
                "evidence_status": status,
                "alphafold_source": "AlphaFold Protein Structure Database (EMBL-EBI)",
                "alphafold_version": alphafold_version,
                "plddt_score": "" if plddt is None else f"{plddt:.2f}",
                "esm1b_source": effect_source,
                "esm1b_version": effect_version,
                "esm1b_score": "" if effect is None else f"{effect:.6f}",
                "stability_source": "not_supplied",
                "stability_version": "not_supplied",
                "delta_delta_g": "",
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(CONTRACT_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "completed",
        "output": str(output),
        "genes": len(rows),
        "evidence_complete": complete,
        "evidence_partial": len(rows) - complete,
        "variant_selection_rule": (
            "most recurrent missense variant per gene in the cohort; ties by "
            "protein position then HGVSp_Short"
        ),
        "variant_effect_transformation": (
            "score = -am_pathogenicity so that lower is more damaging, matching "
            "the validator's ESM1b comparison direction"
        ),
        "delta_delta_g": "not supplied; the functional-driver branch does not require it",
    }
    write_json_with_explanation(output.with_suffix(".summary.json"), summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--maf",
        type=Path,
        default=Path("data/import_20260820/TP53 Dataset(preprocessed)/raw/tcga/data_mutations.txt"),
    )
    parser.add_argument(
        "--accessions", type=Path, default=Path("data/external/alphafold_accessions.tsv")
    )
    parser.add_argument("--alphafold", type=Path, default=Path("data/external/alphafold"))
    parser.add_argument("--effect-dir", type=Path, default=Path("data/external/alphamissense"))
    parser.add_argument(
        "--effect-source",
        default="AlphaMissense (Cheng et al. 2023) via AlphaFold DB, negated so lower is more damaging",
    )
    parser.add_argument(
        "--effect-version", default="AlphaFold DB aa-substitutions, fetched 2026-09-06"
    )
    parser.add_argument("--alphafold-version", default="v6")
    parser.add_argument(
        "--output", type=Path, default=Path("data/external/protein_evidence.production.csv")
    )
    args = parser.parse_args(argv)
    summary = build(
        args.maf,
        args.accessions,
        args.alphafold,
        args.effect_dir,
        args.output,
        effect_source=args.effect_source,
        effect_version=args.effect_version,
        alphafold_version=args.alphafold_version,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
