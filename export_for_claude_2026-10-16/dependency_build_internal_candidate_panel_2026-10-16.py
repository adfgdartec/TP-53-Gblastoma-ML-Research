#!/usr/bin/env python3
"""Screen the internal candidate universe down to a defensible top-N panel.

``data/pilot/internal_candidate_universe.jsonl`` is stored in alphabetical
order, so ``candidate_limit`` on it would keep genes A through C rather than
the informative ones. This applies the same rule the three-day pilot uses --
prespecified panel genes first, then the highest-variance remainder measured on
training patients only -- so a reduced A100 run stays interpretable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from gbm_study.plain_english import write_jsonl_explanation


# Same prespecified panel as the three-day pilot: the four gate genes plus one
# positive control per Neftel state.
REQUIRED_PANEL = (
    ("TP53", "four_gene_gate"),
    ("IDH1", "four_gene_gate"),
    ("EGFR", "four_gene_gate"),
    ("RPRM", "four_gene_gate"),
    ("GFAP", "AC_positive_control"),
    ("CHI3L1", "MES_positive_control"),
    ("STMN2", "NPC_positive_control"),
    ("PDGFRA", "OPC_positive_control"),
)


def eligible_genes(source: Path, universe_path: Path, vocabulary_path: Path) -> list[str]:
    """Universe genes the H5AD and the scGPT vocabulary both carry, in universe order.

    The screen can only choose from this set, so it is also the ceiling on any
    requested panel size. Callers that need to know the ceiling before building
    should ask here rather than re-deriving the intersection.
    """
    import anndata as ad  # type: ignore[import-untyped]

    data = ad.read_h5ad(source, backed="r")
    available = {str(gene).upper() for gene in data.var_names}
    vocabulary = set(json.loads(vocabulary_path.read_text(encoding="utf-8")))
    universe = dict.fromkeys(
        str(json.loads(line)["gene"]).upper()
        for line in universe_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    return [gene for gene in universe if gene in available and gene in vocabulary]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dense(matrix: Any) -> np.ndarray[Any, Any]:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def build(
    source: Path,
    split_path: Path,
    universe_path: Path,
    vocabulary_path: Path,
    output: Path,
    *,
    panel_size: int,
    patient_id_column: str,
) -> dict[str, Any]:
    import anndata as ad  # type: ignore[import-untyped]

    if panel_size < len(REQUIRED_PANEL):
        raise ValueError(f"panel_size must be at least {len(REQUIRED_PANEL)}")

    # Read fully rather than backed: selecting a few thousand scattered rows from
    # a backed H5AD issues one read per row and takes hours, where the whole
    # 6,576-cell matrix loads in well under a second.
    data = ad.read_h5ad(source)
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    train_patients = {str(value) for value in splits["train"]}
    if not train_patients:
        raise ValueError("The split file lists no training patients")
    patients = np.asarray(data.obs[patient_id_column].astype(str))
    train_rows = np.flatnonzero(np.isin(patients, sorted(train_patients)))
    if not len(train_rows):
        raise ValueError("No cells belong to the training patients")

    vocabulary = set(json.loads(vocabulary_path.read_text(encoding="utf-8")))
    available = {str(gene).upper(): index for index, gene in enumerate(data.var_names)}
    universe = list(
        dict.fromkeys(
            str(json.loads(line)["gene"]).upper()
            for line in universe_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    )
    eligible = [gene for gene in universe if gene in available and gene in vocabulary]
    required_roles = dict(REQUIRED_PANEL)
    missing_required = sorted(set(required_roles) - set(eligible))
    if missing_required:
        raise ValueError(f"Required panel genes are absent from the universe: {missing_required}")
    if panel_size > len(eligible):
        raise ValueError(
            f"panel_size {panel_size} exceeds the {len(eligible)} eligible genes; "
            "the universe, the H5AD and the scGPT vocabulary must all carry a gene"
        )

    # Slice rows first, then take columns from the in-memory block. Two-dimensional
    # fancy indexing straight against a backed H5AD reads the file once per column
    # and turns a seconds-long screen into an hour-long one.
    training_block = _dense(data.X)[train_rows]
    eligible_columns = [available[gene] for gene in eligible]
    variances = np.var(np.asarray(training_block[:, eligible_columns], dtype=np.float64), axis=0)
    variance_by_gene = dict(zip(eligible, variances.tolist(), strict=True))
    screened = sorted(
        (gene for gene in eligible if gene not in required_roles),
        key=lambda gene: (-variance_by_gene[gene], gene),
    )
    genes = list(required_roles) + screened[: panel_size - len(required_roles)]

    # Hash each source once. Hashing inside the row comprehension re-reads the
    # 1.8 GB H5AD for every selected gene.
    universe_digest = _sha256(universe_path)
    source_digest = _sha256(source)
    rows = [
        {
            "candidate_id": f"panel-{index:04d}-{gene}",
            "gene": gene,
            "panel_role": required_roles.get(gene, "training_only_high_variance_screen"),
            "ranked": False,
            "source": "internal_training_variance_screen",
            "source_universe_sha256": universe_digest,
            "source_h5ad_sha256": source_digest,
            "training_variance": variance_by_gene[gene],
        }
        for index, gene in enumerate(genes, 1)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    write_jsonl_explanation(
        output,
        row_count=len(rows),
        description=(
            f"{len(rows)} candidate genes: {len(required_roles)} prespecified plus the "
            f"highest-variance remainder measured on {len(train_rows)} training cells "
            f"from {len(train_patients)} training patients."
        ),
        next_actions=[
            "Point candidate_genes_path at this file before running the Week 3 matrix.",
            "A reduced panel is a compute decision; report the panel size beside every metric.",
        ],
    )
    return {
        "status": "completed",
        "output": str(output),
        "panel_size": len(rows),
        "eligible_genes": len(eligible),
        "universe_genes": len(universe),
        "training_cells": int(len(train_rows)),
        "training_patients": sorted(train_patients),
        "prespecified_genes": sorted(required_roles),
        "selection_rule": (
            "prespecified panel first, then descending training-cell variance, "
            "ties broken by gene symbol"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad"
        ),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("splits/combined_full_cohort_neftel_patient_splits.json"),
    )
    parser.add_argument(
        "--universe", type=Path, default=Path("data/pilot/internal_candidate_universe.jsonl")
    )
    parser.add_argument(
        "--vocabulary", type=Path, default=Path("artifacts/models/scGPT_pancancer/vocab.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel-size", type=int, required=True)
    parser.add_argument("--patient-id-column", default="Sample")
    args = parser.parse_args(argv)
    result = build(
        args.source,
        args.splits,
        args.universe,
        args.vocabulary,
        args.output,
        panel_size=args.panel_size,
        patient_id_column=args.patient_id_column,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
