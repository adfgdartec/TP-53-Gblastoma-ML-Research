#!/usr/bin/env python3
"""Build a small, real-data-derived sample environment for Week 3 rehearsals.

The A100 is not always available, and the failures we need to rehearse
(evidence-blocked validator arms, checkpoint resume, resume-fingerprint
refusal) are not GPU failures at all. This script subsamples the genuine
Neftel cohort into an environment small enough to run on CPU in seconds while
keeping every schema the real run reads: candidate universe, validator
outcomes, patient splits, and the GRN prior.

Nothing here invents expression values. Cells and genes are selected from the
real H5AD; only the *size* of the problem changes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

# Mirrors the real Stage 3/4 handoff: no gene is confirmed, most candidates
# abstain because they are not missense, and a small tail is data-deficient.
BLOCKED_ABSTAIN_REASON = (
    "alteration_type='other', not a missense mutation; there is no single mutant "
    "protein structure or sequence-effect to test, so we abstain rather than guess"
)
BLOCKED_DEFICIENT_REASON = "missense variant but ESM1b score is missing; cannot run any test"


def _dense(matrix: Any) -> np.ndarray[Any, Any]:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _select_genes(
    fractions: np.ndarray[Any, Any],
    available: list[str],
    count: int,
    required: set[str],
) -> list[int]:
    """Spread the sample across the expression spectrum.

    A uniform random draw would under-sample the near-zero tail, and that tail
    is exactly what the negative control needs: genes whose mask is a no-op for
    almost every cell. ``required`` pins genes that must survive sampling --
    the GRN prior only touches five candidates, so without pinning them the
    GRN-on ablation would expand against an empty edge list.
    """
    order = np.argsort(fractions, kind="stable")
    picks = np.linspace(0, len(order) - 1, num=count).round().astype(int)
    selected = {int(order[index]) for index in picks}
    selected.update(index for index, gene in enumerate(available) if gene in required)
    return sorted(selected)


def build(
    source: Path,
    splits: Path,
    candidates: Path,
    grn_prior: Path,
    output: Path,
    *,
    cells: int,
    genes: int,
    seed: int,
) -> dict[str, Any]:
    import anndata as ad

    output.mkdir(parents=True, exist_ok=True)
    data = ad.read_h5ad(source)
    split_payload = json.loads(splits.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)

    patients = data.obs["Sample"].astype(str).to_numpy()
    states = data.obs["derived_state"].astype(str).to_numpy()

    # Keep every patient so the real split geometry survives; thin the cells.
    keep: list[int] = []
    per_patient = max(1, cells // max(len(set(patients)), 1))
    for patient in sorted(set(patients)):
        rows = np.flatnonzero(patients == patient)
        # Preserve the state mix inside each patient rather than sampling flat.
        for state in sorted(set(states[rows])):
            in_state = rows[states[rows] == state]
            take = max(1, round(per_patient * len(in_state) / len(rows)))
            keep.extend(rng.choice(in_state, size=min(take, len(in_state)), replace=False).tolist())
    keep = sorted(set(keep))

    available = [str(gene).upper() for gene in data.var_names]
    index_of = {gene: index for index, gene in enumerate(available)}
    universe = list(
        dict.fromkeys(
            json.loads(line)["gene"].upper()
            for line in candidates.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    )
    present = [gene for gene in universe if gene in index_of]
    columns = [index_of[gene] for gene in present]

    with grn_prior.open(newline="", encoding="utf-8") as stream:
        prior_genes = {
            value.strip().upper()
            for row in csv.DictReader(stream)
            for value in (row["source_tf"], row["target_gene"])
        }

    train_rows = [row for row in keep if patients[row] in set(split_payload["train"])]
    train_block = _dense(data.X[train_rows][:, columns])
    fractions = (train_block != 0).mean(axis=0)
    picked = _select_genes(
        fractions, present, min(genes, len(present)), prior_genes & set(present)
    )
    gene_names = [present[index] for index in picked]
    gene_columns = [columns[index] for index in picked]

    subset = data[keep, gene_columns].copy()
    # Newer pandas hands back StringArray columns that anndata < 0.11 cannot
    # write. The A100 image pins an older anndata, so normalise to object
    # dtype here rather than requiring a setting toggle on the run host.
    subset.obs.index = subset.obs.index.astype(str)
    subset.var.index = subset.var.index.astype(str)
    for frame in (subset.obs, subset.var):
        for column in frame.columns:
            if frame[column].dtype.name in {"string", "category"} or frame[column].dtype == object:
                frame[column] = frame[column].astype(str).astype(object)
    subset.write_h5ad(output / "sample_cohort.h5ad")

    (output / "sample_splits.json").write_text(
        json.dumps(
            {name: sorted(split_payload[name]) for name in ("train", "validation", "test")},
            indent=2,
        ),
        encoding="utf-8",
    )

    with (output / "sample_candidates.jsonl").open("w", encoding="utf-8") as stream:
        for gene in gene_names:
            stream.write(
                json.dumps({"gene": gene, "ranked": False, "source": "week3_simulation"}) + "\n"
            )

    # Two evidence states: the one we actually have, and the one we need.
    deficient = set(gene_names[: max(1, round(len(gene_names) * 49 / 2503))])
    with (output / "outcomes_blocked.jsonl").open("w", encoding="utf-8") as stream:
        for position, gene in enumerate(gene_names, start=1):
            is_deficient = gene in deficient
            stream.write(
                json.dumps(
                    {
                        "candidate_id": f"candidate-{position}",
                        "gene": gene,
                        "outcome": "data_deficient" if is_deficient else "abstain",
                        "reason": BLOCKED_DEFICIENT_REASON
                        if is_deficient
                        else BLOCKED_ABSTAIN_REASON,
                        "scientifically_complete": False,
                        "source_report": "simulation/blocked_candidate_run.json",
                        "source_status": "completed_with_blockers",
                    }
                )
                + "\n"
            )

    confirmed = gene_names[: min(len(gene_names), 24)]
    with (output / "outcomes_confirmed.jsonl").open("w", encoding="utf-8") as stream:
        for position, gene in enumerate(gene_names, start=1):
            is_confirmed = gene in set(confirmed)
            stream.write(
                json.dumps(
                    {
                        "candidate_id": f"candidate-{position}",
                        "gene": gene,
                        "outcome": "destabilizing_driver" if is_confirmed else "abstain",
                        "reason": "simulated confirmed evidence"
                        if is_confirmed
                        else BLOCKED_ABSTAIN_REASON,
                        "scientifically_complete": True,
                        "source_report": "simulation/confirmed_candidate_run.json",
                        "source_status": "completed",
                    }
                )
                + "\n"
            )

    selected = set(gene_names)
    with grn_prior.open(newline="", encoding="utf-8") as stream:
        edges = [
            row
            for row in csv.DictReader(stream)
            if row["source_tf"].strip().upper() in selected
            or row["target_gene"].strip().upper() in selected
        ]
    with (output / "sample_grn_prior.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["source_tf", "target_gene", "mor", "confidence", "provenance_db", "pubmed_id"],
        )
        writer.writeheader()
        for row in edges:
            writer.writerow({key: row.get(key, "") for key in writer.fieldnames})

    train_mask = np.isin(np.asarray(subset.obs["Sample"].astype(str)), list(split_payload["train"]))
    sample_fractions = (_dense(subset.X[train_mask]) != 0).mean(axis=0)
    manifest = {
        "status": "completed",
        "source_h5ad": str(source),
        "cells": int(subset.n_obs),
        "genes": int(subset.n_vars),
        "train_cells": int(train_mask.sum()),
        "test_cells": int(
            np.isin(
                np.asarray(subset.obs["Sample"].astype(str)), list(split_payload["test"])
            ).sum()
        ),
        "states": sorted(set(subset.obs["derived_state"].astype(str))),
        "expression_fraction": {
            "min": float(sample_fractions.min()),
            "median": float(np.median(sample_fractions)),
            "max": float(sample_fractions.max()),
            "mean": float(sample_fractions.mean()),
        },
        "near_silent_genes": int((sample_fractions < 0.02).sum()),
        "grn_edges": len(edges),
        "seed": seed,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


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
        "--splits", type=Path, default=Path("splits/combined_full_cohort_neftel_patient_splits.json")
    )
    parser.add_argument(
        "--candidates", type=Path, default=Path("data/pilot/internal_candidate_universe.jsonl")
    )
    parser.add_argument(
        "--grn-prior",
        type=Path,
        default=Path("data/import_20260820/TP53 Dataset(preprocessed)/prior/grn_pilot_train_prior.csv"),
    )
    parser.add_argument("--output", type=Path, default=Path("data/simulation/week3"))
    parser.add_argument("--cells", type=int, default=630)
    parser.add_argument("--genes", type=int, default=80)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    manifest = build(
        args.source,
        args.splits,
        args.candidates,
        args.grn_prior,
        args.output,
        cells=args.cells,
        genes=args.genes,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
