#!/usr/bin/env python3
"""Build the frozen real-data pilot used by the three-day CPU run.

The pilot contains nine patients (5/2/2 train/validation/test), exactly 600
real Neftel cells balanced across the four states, and a reduced gene panel
selected from training cells only. It never invents expression values or evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from gate import run_gate
from gbm_study.plain_english import write_json_with_explanation, write_jsonl_explanation


STATES = ("AC", "MES", "NPC", "OPC")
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
SPLIT_PATIENTS = {"train": 5, "validation": 2, "test": 2}
SPLIT_CELLS = {"train": 360, "validation": 120, "test": 120}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dense(matrix: Any) -> np.ndarray[Any, Any]:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _choose_patients(
    patients: np.ndarray[Any, Any],
    states: np.ndarray[Any, Any],
    available: list[str],
    count: int,
    state_target: int,
) -> list[str]:
    """Choose the lexically stable combination with the strongest state support."""
    best: tuple[tuple[int, int, int], tuple[str, ...]] | None = None
    for combo in combinations(sorted(available), count):
        selected = np.isin(patients, combo)
        counts = [int(np.sum(selected & (states == state))) for state in STATES]
        score = (
            sum(min(value, state_target) for value in counts),
            min(counts),
            -sum(abs(value - state_target) for value in counts),
        )
        if best is None or score > best[0] or (score == best[0] and combo < best[1]):
            best = (score, combo)
    if best is None:
        raise ValueError("No patient combination can be selected")
    chosen = list(best[1])
    chosen_mask = np.isin(patients, chosen)
    count_by_state = {state: int(np.sum(chosen_mask & (states == state))) for state in STATES}
    insufficient = {state: value for state, value in count_by_state.items() if value < state_target}
    if insufficient:
        raise ValueError(f"Selected patient subset cannot meet state quotas: {insufficient}")
    return chosen


def _sample_cells(
    patients: np.ndarray[Any, Any],
    states: np.ndarray[Any, Any],
    selected_splits: dict[str, list[str]],
    *,
    seed: int,
) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(seed)
    selected_rows: list[int] = []
    for split_name in ("train", "validation", "test"):
        target_per_state = SPLIT_CELLS[split_name] // len(STATES)
        split_patients = selected_splits[split_name]
        for state in STATES:
            eligible = np.flatnonzero(np.isin(patients, split_patients) & (states == state))
            if len(eligible) < target_per_state:
                raise ValueError(
                    f"{split_name}/{state} has {len(eligible)} cells; needs {target_per_state}"
                )
            selected_rows.extend(
                rng.choice(eligible, size=target_per_state, replace=False).tolist()
            )

    selected = set(selected_rows)
    # Ensure all nine selected patients appear without changing split/state quotas.
    for split_name, split_patients in selected_splits.items():
        for patient in split_patients:
            if any(patients[row] == patient for row in selected):
                continue
            possible = np.flatnonzero(patients == patient)
            replacement = int(rng.choice(possible))
            state = states[replacement]
            donors = [
                row
                for row in selected
                if states[row] == state
                and patients[row] in split_patients
                and sum(patients[value] == patients[row] for value in selected) > 1
            ]
            if not donors:
                raise ValueError(f"Cannot retain patient {patient} without changing quotas")
            selected.remove(int(rng.choice(donors)))
            selected.add(replacement)
    rows = np.asarray(sorted(selected), dtype=np.int64)
    if len(rows) != sum(SPLIT_CELLS.values()):
        raise AssertionError("Pilot cell count changed while enforcing patient coverage")
    return rows


def build(
    source: Path,
    split_path: Path,
    candidate_universe_path: Path,
    vocabulary_path: Path,
    grn_path: Path,
    gate_input: Path,
    gate_config: Path,
    output: Path,
    *,
    seed: int,
    candidate_count: int,
) -> dict[str, Any]:
    import anndata as ad  # type: ignore[import-untyped]

    data = ad.read_h5ad(source, backed="r")
    if "Sample" not in data.obs or "derived_state" not in data.obs:
        raise ValueError("Neftel H5AD must contain Sample and derived_state")
    patients = data.obs["Sample"].astype(str).to_numpy()
    states = data.obs["derived_state"].astype(str).to_numpy()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    selected_splits: dict[str, list[str]] = {}
    for name in ("train", "validation", "test"):
        target_per_state = SPLIT_CELLS[name] // len(STATES)
        selected_splits[name] = _choose_patients(
            patients,
            states,
            [str(value) for value in split[name]],
            SPLIT_PATIENTS[name],
            target_per_state,
        )
    rows = _sample_cells(patients, states, selected_splits, seed=seed)

    if candidate_count < len(REQUIRED_PANEL):
        raise ValueError(f"candidate_count must be at least {len(REQUIRED_PANEL)}")
    vocabulary = set(json.loads(vocabulary_path.read_text(encoding="utf-8")))
    available = {str(gene).upper(): index for index, gene in enumerate(data.var_names)}
    universe = list(
        dict.fromkeys(
            str(json.loads(line)["gene"]).upper()
            for line in candidate_universe_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    )
    eligible = [gene for gene in universe if gene in available and gene in vocabulary]
    required_roles = dict(REQUIRED_PANEL)
    missing_required = sorted(set(required_roles) - set(eligible))
    if missing_required:
        raise ValueError(
            f"Required pilot genes are absent from the frozen universe: {missing_required}"
        )
    train_rows = [row for row in rows if patients[row] in set(selected_splits["train"])]
    eligible_columns = [available[gene] for gene in eligible]
    training_expression = np.asarray(
        _dense(data[train_rows, eligible_columns].to_memory().X), dtype=np.float64
    )
    variances = np.var(training_expression, axis=0)
    variance_by_gene = dict(zip(eligible, variances.tolist(), strict=True))
    screened = sorted(
        (gene for gene in eligible if gene not in required_roles),
        key=lambda gene: (-variance_by_gene[gene], gene),
    )
    candidate_genes = list(required_roles) + screened[: candidate_count - len(required_roles)]
    panel_roles = {
        gene: required_roles.get(gene, "training_only_high_variance_screen")
        for gene in candidate_genes
    }
    input_genes = set(candidate_genes)
    with grn_path.open(newline="", encoding="utf-8") as stream:
        for edge in csv.DictReader(stream):
            source_gene = str(edge["source_tf"]).upper()
            target_gene = str(edge["target_gene"]).upper()
            if source_gene in input_genes or target_gene in input_genes:
                input_genes.update((source_gene, target_gene))
    missing = sorted(
        gene for gene in input_genes if gene not in available or gene not in vocabulary
    )
    if missing:
        raise ValueError(f"Pilot genes absent from H5AD or scGPT vocabulary: {missing}")
    columns = [available[gene] for gene in sorted(input_genes)]
    pilot = data[rows, columns].to_memory()
    data.file.close()
    for frame in (pilot.obs, pilot.var):
        frame.index = frame.index.astype(str)
        for column in frame.columns:
            if frame[column].dtype.name in {"string", "category"} or frame[column].dtype == object:
                frame[column] = frame[column].astype(str).astype(object)
    output.mkdir(parents=True, exist_ok=True)
    cohort_path = output / "neftel_9patient_600cell.h5ad"
    if hasattr(ad.settings, "allow_write_nullable_strings"):
        ad.settings.allow_write_nullable_strings = True
    pilot.write_h5ad(cohort_path)

    selected_split_path = output / "patient_splits.json"
    selected_split_path.write_text(json.dumps(selected_splits, indent=2) + "\n", encoding="utf-8")
    candidate_path = output / "candidates.jsonl"
    candidate_rows = [
        {
            "candidate_id": f"pilot-{index:02d}-{gene}",
            "gene": gene,
            "ranked": False,
            "source": "prespecified_three_day_pilot_panel",
            "panel_role": panel_roles[gene],
            "training_variance": variance_by_gene[gene],
        }
        for index, gene in enumerate(candidate_genes, 1)
    ]
    candidate_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in candidate_rows),
        encoding="utf-8",
    )
    write_jsonl_explanation(
        candidate_path,
        row_count=len(candidate_rows),
        description=(
            "Frozen real-data pilot panel selected from training cells only; not the full "
            "candidate universe."
        ),
    )

    gate_result = run_gate(gate_input, gate_config)
    gate_path = output / "four_gene_gate.json"
    write_json_with_explanation(gate_path, gate_result)
    gate_by_gene = {str(row["gene"]): str(row["outcome"]) for row in gate_result["verdicts"]}
    gate_records = {
        str(row["gene"]): row
        for row in (
            json.loads(line)
            for line in gate_input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    records_path = output / "stage34_records.jsonl"
    record_rows = []
    for candidate in candidate_rows:
        gene = str(candidate["gene"])
        evidence = gate_records.get(gene)
        record_rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "gene": gene,
                "mutation": str(evidence["mutation"]) if evidence else "no_pilot_evidence",
                "alteration_type": (str(evidence["alteration_type"]) if evidence else "missense"),
                "plddt": evidence.get("plddt") if evidence else None,
                "esm1b": evidence.get("esm1b") if evidence else None,
                "ddg": evidence.get("ddg") if evidence else None,
                "evidence_source": str(gate_input) if evidence else "not_supplied",
                "analysis_scope": "pilot_feasibility_not_full_cohort",
                "publication_ready": False,
            }
        )
    records_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in record_rows),
        encoding="utf-8",
    )
    write_jsonl_explanation(
        records_path,
        row_count=len(record_rows),
        description="Pilot validator records; four-gene evidence provenance remains incomplete.",
    )
    outcomes_path = output / "validator_outcomes.jsonl"
    outcome_rows = []
    for candidate in candidate_rows:
        gene = str(candidate["gene"])
        has_gate_evidence = gene in gate_by_gene
        outcome_rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "gene": gene,
                "outcome": gate_by_gene.get(gene, "data_deficient"),
                "reason": (
                    "four-gene pilot gate outcome with incomplete publication provenance"
                    if has_gate_evidence
                    else "no independent protein evidence supplied for this pilot marker"
                ),
                "scientifically_complete": False,
                "source_report": str(gate_path),
                "source_status": str(gate_result["status"]),
                "analysis_scope": "pilot_feasibility_not_full_cohort",
            }
        )
    outcomes_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in outcome_rows),
        encoding="utf-8",
    )
    write_jsonl_explanation(
        outcomes_path,
        row_count=len(outcome_rows),
        description="Pilot-only validator handoff. Missing evidence remains data-deficient.",
    )
    verdicts_path = output / "cross_cohort_verdicts.csv"
    with verdicts_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["candidate_id", "gene", "outcome"])
        writer.writeheader()
        writer.writerows(
            {
                "candidate_id": row["candidate_id"],
                "gene": row["gene"],
                "outcome": row["outcome"],
            }
            for row in outcome_rows
        )

    sampled_patients = pilot.obs["Sample"].astype(str)
    sampled_states = pilot.obs["derived_state"].astype(str)
    state_by_split = {
        name: {
            state: int(((sampled_patients.isin(values)) & (sampled_states == state)).sum())
            for state in STATES
        }
        for name, values in selected_splits.items()
    }
    result = {
        "status": "completed",
        "analysis_scope": "pilot_feasibility_not_full_cohort",
        "publication_ready": False,
        "source": str(source),
        "source_sha256": _sha256(source),
        "seed": seed,
        "cells": int(pilot.n_obs),
        "patients": int(sampled_patients.nunique()),
        "candidate_genes": candidate_genes,
        "model_input_genes": list(pilot.var_names.astype(str)),
        "selected_splits": selected_splits,
        "state_counts_by_split": state_by_split,
        "four_gene_classification_gate_passed": gate_result["classification_gate_passed"],
        "four_gene_publication_gate_passed": gate_result["publication_gate_passed"],
        "artifacts": {
            "cohort": str(cohort_path),
            "splits": str(selected_split_path),
            "candidates": str(candidate_path),
            "validator_outcomes": str(outcomes_path),
            "four_gene_gate": str(gate_path),
            "stage34_records": str(records_path),
            "cross_cohort_verdicts": str(verdicts_path),
        },
        "limitations": [
            "This is a prespecified pilot, not the full internal cohort.",
            f"The {len(candidate_genes)}-gene panel is a training-only variance screen with "
            "prespecified controls, not genome-wide discovery.",
            "The current four-gene input has incomplete publication provenance.",
        ],
    }
    write_json_with_explanation(output / "manifest.json", result)
    return result


def main() -> int:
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
        "--candidate-universe",
        type=Path,
        default=Path("data/pilot/internal_candidate_universe.jsonl"),
    )
    parser.add_argument(
        "--vocabulary", type=Path, default=Path("artifacts/models/scGPT_pancancer/vocab.json")
    )
    parser.add_argument(
        "--grn",
        type=Path,
        default=Path(
            "data/import_20260820/TP53 Dataset(preprocessed)/prior/grn_pilot_train_prior.csv"
        ),
    )
    parser.add_argument(
        "--gate-input", type=Path, default=Path("examples/validator_gate_input.jsonl")
    )
    parser.add_argument("--gate-config", type=Path, default=Path("config/validator.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/pilot/three_day"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--candidate-count", type=int, default=128)
    args = parser.parse_args()
    result = build(
        args.source,
        args.splits,
        args.candidate_universe,
        args.vocabulary,
        args.grn,
        args.gate_input,
        args.gate_config,
        args.output,
        seed=args.seed,
        candidate_count=args.candidate_count,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
