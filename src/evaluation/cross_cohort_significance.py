"""Patient-clustered inference for cross-cohort model comparisons.

The unit of resampling is a patient, never a prediction row.  A patient can
appear in more than one seed's held-out predictions; bootstrap multiplicities
and permutation swaps are therefore shared across seeds for that patient.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray


SCOPES = ("internal_tcga", "external_cgga")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} is not a JSON object")
        records.append(value)
    return records


def _resolve_prediction_path(value: str, runs_path: Path, repository_root: Path) -> Path:
    candidate = Path(value)
    attempts = (
        candidate,
        repository_root / candidate,
        runs_path.parent / candidate.name,
        runs_path.parent / "predictions" / candidate.name,
    )
    for attempt in attempts:
        if attempt.is_file():
            return attempt.resolve()
    raise FileNotFoundError(f"Prediction file does not exist: {value}")


def load_prediction_ledger(
    runs_path: Path, *, repository_root: Path | None = None
) -> tuple[dict[str, dict[int, dict[str, dict[str, tuple[int, float]]]]], dict[str, Any]]:
    """Load and strictly validate the resumable cross-cohort prediction ledger."""
    root = (repository_root or Path.cwd()).resolve()
    runs_path = runs_path.resolve()
    runs = _read_jsonl(runs_path)
    ledger: dict[str, dict[int, dict[str, dict[str, tuple[int, float]]]]] = {}
    input_files: dict[str, str] = {str(runs_path): _sha256(runs_path)}
    seen_runs: set[tuple[str, int]] = set()
    for run in runs:
        if run.get("status") != "completed":
            continue
        arm = str(run.get("arm", ""))
        seed = int(run["seed"])
        key = (arm, seed)
        if not arm or key in seen_runs:
            raise ValueError(f"Missing or duplicate completed arm/seed in {runs_path}: {key}")
        seen_runs.add(key)
        prediction_path = _resolve_prediction_path(str(run["predictions_path"]), runs_path, root)
        input_files[str(prediction_path)] = _sha256(prediction_path)
        by_scope: dict[str, dict[str, tuple[int, float]]] = {scope: {} for scope in SCOPES}
        for row in _read_jsonl(prediction_path):
            row_arm = row.get("arm")
            if row_arm is not None and str(row_arm) != arm:
                raise ValueError(f"Prediction arm does not match ledger arm in {prediction_path}")
            if int(row["seed"]) != seed:
                raise ValueError(f"Prediction seed does not match ledger seed in {prediction_path}")
            scope = str(row["scope"])
            if scope not in by_scope:
                raise ValueError(f"Unknown prediction scope {scope!r} in {prediction_path}")
            sample_id = str(row["sample_id"])
            if sample_id in by_scope[scope]:
                raise ValueError(f"Duplicate patient {sample_id!r} in {prediction_path}")
            label = int(row["true_idh_mutant"])
            probability = float(row["probability_idh_mutant"])
            if label not in {0, 1} or not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(
                    f"Invalid label or probability for {sample_id!r} in {prediction_path}"
                )
            by_scope[scope][sample_id] = (label, probability)
        if any(not by_scope[scope] for scope in SCOPES):
            raise ValueError(f"Both prediction scopes are required in {prediction_path}")
        ledger.setdefault(arm, {})[seed] = by_scope
    provenance = {
        "runs_path": str(runs_path),
        "input_sha256": dict(sorted(input_files.items())),
    }
    return ledger, provenance


def _macro_f1(labels: NDArray[np.int8], probabilities: NDArray[np.float64]) -> float:
    predictions = (probabilities >= 0.5).astype(np.int8)
    represented = np.unique(np.concatenate((labels, predictions)))
    scores: list[float] = []
    for label in represented:
        true_positive = int(np.sum((labels == label) & (predictions == label)))
        false_positive = int(np.sum((labels != label) & (predictions == label)))
        false_negative = int(np.sum((labels == label) & (predictions != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else (2.0 * true_positive) / denominator)
    return float(np.mean(scores))


def _paired_arrays(
    ledger: dict[str, dict[int, dict[str, dict[str, tuple[int, float]]]]],
    target_arm: str,
    comparator_arm: str,
    seed: int,
    scope: str,
) -> tuple[list[str], NDArray[np.int8], NDArray[np.float64], NDArray[np.float64]]:
    target = ledger[target_arm][seed][scope]
    comparator = ledger[comparator_arm][seed][scope]
    if set(target) != set(comparator):
        raise ValueError(
            f"Patient sets differ for {target_arm} and {comparator_arm}, seed {seed}, {scope}"
        )
    ids = sorted(target)
    target_labels = np.asarray([target[item][0] for item in ids], dtype=np.int8)
    comparator_labels = np.asarray([comparator[item][0] for item in ids], dtype=np.int8)
    if not np.array_equal(target_labels, comparator_labels):
        raise ValueError(
            f"Patient labels differ for {target_arm} and {comparator_arm}, seed {seed}, {scope}"
        )
    target_probability = np.asarray([target[item][1] for item in ids], dtype=np.float64)
    comparator_probability = np.asarray([comparator[item][1] for item in ids], dtype=np.float64)
    return ids, target_labels, target_probability, comparator_probability


def _drop_advantage(
    arrays: dict[
        tuple[int, str],
        tuple[list[str], NDArray[np.int8], NDArray[np.float64], NDArray[np.float64]],
    ],
    seeds: list[int],
    *,
    multiplicities: dict[str, dict[str, int]] | None = None,
    swaps: dict[str, dict[str, bool]] | None = None,
) -> tuple[float, float, float] | None:
    target_drops: list[float] = []
    comparator_drops: list[float] = []
    for seed in seeds:
        scope_scores: dict[str, tuple[float, float]] = {}
        for scope in SCOPES:
            ids, labels, target_probability, comparator_probability = arrays[(seed, scope)]
            indices = np.arange(len(ids), dtype=np.int64)
            if multiplicities is not None:
                indices = np.repeat(
                    indices,
                    np.asarray([multiplicities[scope].get(item, 0) for item in ids]),
                )
                if len(indices) == 0:
                    return None
            labels_now = labels[indices]
            target_now = target_probability[indices]
            comparator_now = comparator_probability[indices]
            if swaps is not None:
                mask = np.asarray([swaps[scope][ids[index]] for index in indices])
                original_target = target_now
                target_now = np.where(mask, comparator_now, target_now)
                comparator_now = np.where(mask, original_target, comparator_now)
            scope_scores[scope] = (
                _macro_f1(labels_now, target_now),
                _macro_f1(labels_now, comparator_now),
            )
        target_drops.append(scope_scores[SCOPES[0]][0] - scope_scores[SCOPES[1]][0])
        comparator_drops.append(scope_scores[SCOPES[0]][1] - scope_scores[SCOPES[1]][1])
    target_drop = float(np.mean(target_drops))
    comparator_drop = float(np.mean(comparator_drops))
    return target_drop, comparator_drop, comparator_drop - target_drop


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values, key=lambda key: (p_values[key], key))
    adjusted: dict[str, float] = {}
    running = 0.0
    family_size = len(ordered)
    for rank, key in enumerate(ordered):
        running = max(running, (family_size - rank) * p_values[key])
        adjusted[key] = min(1.0, running)
    return adjusted


def compare_cross_cohort_arms(
    ledger: dict[str, dict[int, dict[str, dict[str, tuple[int, float]]]]],
    *,
    target_arm: str = "confirmed_genes",
    comparator_arms: Iterable[str] | None = None,
    bootstrap_replicates: int = 2000,
    permutation_replicates: int = 10000,
    seed: int = 20260902,
    minimum_seeds: int = 3,
) -> dict[str, Any]:
    """Compare one prespecified target arm with other arms using paired inference."""
    if bootstrap_replicates < 1 or permutation_replicates < 1:
        raise ValueError("Bootstrap and permutation replicate counts must be positive")
    if target_arm not in ledger:
        raise ValueError(f"Target arm {target_arm!r} is absent from the prediction ledger")
    comparators = list(comparator_arms or sorted(set(ledger) - {target_arm}))
    if len(comparators) != len(set(comparators)) or target_arm in comparators:
        raise ValueError("Comparator arms must be distinct and exclude the target arm")
    rng = np.random.default_rng(seed)
    comparisons: dict[str, dict[str, Any]] = {}
    blockers: list[str] = []
    for comparator_arm in comparators:
        key = f"{target_arm}_vs_{comparator_arm}"
        if comparator_arm not in ledger:
            reason = f"Comparator arm {comparator_arm!r} is absent from the prediction ledger"
            comparisons[key] = {"status": "blocked", "reason": reason}
            blockers.append(reason)
            continue
        seeds = sorted(set(ledger[target_arm]) & set(ledger[comparator_arm]))
        if len(seeds) < minimum_seeds:
            reason = f"{key} has {len(seeds)} shared seeds; at least {minimum_seeds} are required"
            comparisons[key] = {"status": "blocked", "reason": reason, "seeds": seeds}
            blockers.append(reason)
            continue
        arrays = {
            (run_seed, scope): _paired_arrays(ledger, target_arm, comparator_arm, run_seed, scope)
            for run_seed in seeds
            for scope in SCOPES
        }
        universes = {
            scope: sorted(
                {patient for run_seed in seeds for patient in arrays[(run_seed, scope)][0]}
            )
            for scope in SCOPES
        }
        point = _drop_advantage(arrays, seeds)
        assert point is not None
        bootstrap: list[float] = []
        for _ in range(bootstrap_replicates):
            multiplicities: dict[str, dict[str, int]] = {}
            for scope, patients in universes.items():
                sampled = rng.choice(patients, size=len(patients), replace=True)
                sampled_patients, counts = np.unique(sampled, return_counts=True)
                multiplicities[scope] = {
                    str(patient): int(count) for patient, count in zip(sampled_patients, counts)
                }
            estimate = _drop_advantage(arrays, seeds, multiplicities=multiplicities)
            if estimate is not None and np.isfinite(estimate[2]):
                bootstrap.append(estimate[2])
        null_distribution: list[float] = []
        for _ in range(permutation_replicates):
            swaps = {
                scope: {
                    patient: bool(value)
                    for patient, value in zip(
                        patients, rng.integers(0, 2, size=len(patients), dtype=np.int8)
                    )
                }
                for scope, patients in universes.items()
            }
            estimate = _drop_advantage(arrays, seeds, swaps=swaps)
            assert estimate is not None
            null_distribution.append(estimate[2])
        null = np.asarray(null_distribution, dtype=np.float64)
        observed = point[2]
        comparisons[key] = {
            "status": "completed",
            "target_arm": target_arm,
            "comparator_arm": comparator_arm,
            "seeds": seeds,
            "patient_counts": {scope: len(values) for scope, values in universes.items()},
            "point_estimate": {
                "target_internal_to_external_macro_f1_drop": point[0],
                "comparator_internal_to_external_macro_f1_drop": point[1],
                "confirmed_drop_advantage": observed,
            },
            "bootstrap": {
                "replicates_requested": bootstrap_replicates,
                "valid_replicates": len(bootstrap),
                "non_estimable_replicates": bootstrap_replicates - len(bootstrap),
                "median": float(np.median(bootstrap)) if bootstrap else None,
                "ci_2_5": float(np.percentile(bootstrap, 2.5)) if bootstrap else None,
                "ci_97_5": float(np.percentile(bootstrap, 97.5)) if bootstrap else None,
            },
            "permutation": {
                "replicates": permutation_replicates,
                "alternative": "confirmed arm has a smaller performance drop",
                "p_value_one_sided_raw": float(
                    (1 + np.sum(null >= observed)) / (permutation_replicates + 1)
                ),
                "p_value_two_sided_raw": float(
                    (1 + np.sum(np.abs(null) >= abs(observed))) / (permutation_replicates + 1)
                ),
            },
            "interpretation": (
                "Positive advantage means the target confirmed-gene arm lost less macro-F1 "
                "from internal to external patients than the comparator."
            ),
        }

    completed = {key: value for key, value in comparisons.items() if value["status"] == "completed"}
    one_sided = {
        key: float(value["permutation"]["p_value_one_sided_raw"])
        for key, value in completed.items()
    }
    two_sided = {
        key: float(value["permutation"]["p_value_two_sided_raw"])
        for key, value in completed.items()
    }
    one_adjusted = _holm_adjust(one_sided)
    two_adjusted = _holm_adjust(two_sided)
    for key, value in completed.items():
        value["permutation"]["p_value_one_sided_holm"] = one_adjusted[key]
        value["permutation"]["p_value_two_sided_holm"] = two_adjusted[key]
        value["permutation"]["holm_family_size"] = len(completed)

    primary_key = f"{target_arm}_vs_unconfirmed_genes"
    primary = comparisons.get(
        primary_key,
        {"status": "blocked", "reason": "The unconfirmed-gene comparison was not requested"},
    )
    return {
        "status": "completed" if not blockers else "completed_with_blockers",
        "estimand": (
            "Mean across seeds of (comparator internal-external macro-F1 drop minus "
            "confirmed internal-external macro-F1 drop)"
        ),
        "resampling_unit": "patient; draws and arm swaps are shared across seeds",
        "random_seed": seed,
        "multiplicity_correction": "Holm family-wise error control across estimable comparisons",
        "comparisons": comparisons,
        "headline": primary,
        "blockers": blockers,
    }
