"""Independent external validation for variant calls and abstention decisions.

This module intentionally never derives reference labels from the validator's
own outcomes.  Missing independent truth is represented as a non-estimable
metric instead of a zero, NaN, or a silently circular comparison.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]

from .metrics import non_estimable

CONFIRMED_OUTCOMES = {"destabilizing_driver", "functional_driver", "confirmed", "driver"}
ABSTAIN_OUTCOMES = {"abstain", "data_deficient", "withheld", "defer"}

ALIASES: dict[str, tuple[str, ...]] = {
    "variant_id": ("variant_id", "variant", "hgvs", "hgvs_p", "protein_change"),
    "candidate_id": ("candidate_id", "record_id", "input_id"),
    "gene": ("gene", "gene_symbol", "hugo_symbol", "symbol"),
    "mutation": ("mutation", "protein_change", "hgvs_p", "variant"),
    "patient_id": ("patient_id", "patient", "donor_id", "donor", "case_id"),
    "gold_label": (
        "gold_label",
        "true_label",
        "reference_label",
        "clinical_significance",
        "pathogenicity",
        "assay_label",
        "functional_label",
    ),
    "model_score": (
        "model_score",
        "validator_score",
        "prediction_score",
        "probability_pathogenic",
        "pathogenic_probability",
        "probability_positive",
        "score",
    ),
    "predicted_outcome": (
        "predicted_outcome",
        "validator_outcome",
        "predicted_label",
        "verdict",
        "outcome",
    ),
    "alteration_type": ("alteration_type", "variant_type", "event_type", "alteration"),
    "gold_abstain": (
        "gold_abstain",
        "true_abstain",
        "reference_abstain",
        "adjudicated_abstain",
    ),
    "gold_outcome": ("gold_outcome", "truth_outcome", "reference_outcome", "adjudicated_outcome"),
    "predicted_abstain": ("predicted_abstain", "is_abstain", "abstain_call"),
    "abstention_probability": (
        "abstention_probability",
        "probability_abstain",
        "abstain_probability",
        "abstain_score",
    ),
}

POSITIVE_LABELS = {
    "1",
    "true",
    "yes",
    "positive",
    "pathogenic",
    "likely_pathogenic",
    "damaging",
    "deleterious",
    "loss_of_function",
    "lof",
    "functional_loss",
}
NEGATIVE_LABELS = {
    "0",
    "false",
    "no",
    "negative",
    "benign",
    "likely_benign",
    "neutral",
    "tolerated",
    "functional",
    "wild_type_like",
    "wt_like",
}


def _normal_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def resolve_column(frame: pd.DataFrame, role: str) -> str | None:
    """Resolve one semantic role from conservative, documented aliases."""
    normalized: dict[str, list[str]] = {}
    for column in frame.columns:
        normalized.setdefault(_normal_name(str(column)), []).append(str(column))
    for alias in ALIASES[role]:
        matches = normalized.get(alias, [])
        if len(matches) > 1:
            raise ValueError(f"Ambiguous columns for {role}: {matches}")
        if matches:
            return matches[0]
    return None


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, orient="records", lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table type: {path}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _token(value: Any) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return _normal_name(str(value))


def parse_binary(value: Any) -> int | None:
    """Parse only explicit binary/pathogenicity labels; ambiguous labels are excluded."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)) and int(value) in {0, 1}:
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value in {0.0, 1.0}:
        return int(value)
    token = _token(value)
    # ClinVar sometimes separates multiple assertions using slash or semicolon.
    token = token.replace("likely_pathogenic_pathogenic", "pathogenic")
    token = token.replace("pathogenic_likely_pathogenic", "pathogenic")
    token = token.replace("likely_benign_benign", "benign")
    token = token.replace("benign_likely_benign", "benign")
    if token in POSITIVE_LABELS:
        return 1
    if token in NEGATIVE_LABELS:
        return 0
    return None


def _outcome_call(value: Any) -> int | None:
    token = _token(value)
    if token in CONFIRMED_OUTCOMES:
        return 1
    if token in ABSTAIN_OUTCOMES | {"unconfirmed", "not_confirmed"}:
        return 0
    return parse_binary(value)


def _abstain_call(value: Any) -> int | None:
    token = _token(value)
    if token in ABSTAIN_OUTCOMES:
        return 1
    if token in CONFIRMED_OUTCOMES | {"unconfirmed", "not_abstain", "decide", "testable"}:
        return 0
    return parse_binary(value)


def _variant_ids(frame: pd.DataFrame) -> pd.Series:
    direct = resolve_column(frame, "variant_id")
    gene = resolve_column(frame, "gene")
    mutation = resolve_column(frame, "mutation")
    if direct is not None:
        values = frame[direct].fillna("").astype(str).str.strip()
        if gene is not None:
            genes = frame[gene].fillna("").astype(str).str.upper().str.strip()
            return genes + ":" + values
        return values
    if gene is None or mutation is None:
        return pd.Series([""] * len(frame), index=frame.index, dtype="object")
    return (
        frame[gene].fillna("").astype(str).str.upper().str.strip()
        + ":"
        + frame[mutation].fillna("").astype(str).str.strip()
    )


def _bootstrap_interval(
    frame: pd.DataFrame,
    value_fn: Any,
    *,
    cluster_column: str,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    clusters = frame[cluster_column].drop_duplicates().tolist()
    if iterations <= 0 or len(clusters) < 2:
        return non_estimable("confidence_interval", "insufficient_clusters_or_iterations")
    groups = {key: group for key, group in frame.groupby(cluster_column, sort=False)}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        pieces: list[pd.DataFrame] = []
        for draw, key in enumerate(sampled):
            piece = groups[key].copy()
            # A cluster drawn twice must contribute twice. Keeping a synthetic
            # draw ID prevents a downstream patient aggregation from collapsing
            # the repeated draw back to one patient.
            piece["_bootstrap_cluster"] = draw
            pieces.append(piece)
        sample = pd.concat(pieces, ignore_index=True)
        value = value_fn(sample)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    if len(values) < max(20, int(0.5 * iterations)):
        return {
            **non_estimable("confidence_interval", "too_few_estimable_bootstrap_replicates"),
            "valid_replicates": len(values),
            "requested_replicates": iterations,
        }
    low, high = np.quantile(np.asarray(values), [0.025, 0.975])
    return {
        "status": "estimated",
        "method": "cluster_bootstrap_percentile",
        "cluster": cluster_column,
        "confidence_level": 0.95,
        "lower": float(low),
        "upper": float(high),
        "valid_replicates": len(values),
        "requested_replicates": iterations,
        "seed": seed,
    }


def calibration_bins(
    labels: np.ndarray[Any, Any], probabilities: np.ndarray[Any, Any], *, bins: int = 10
) -> list[dict[str, Any]]:
    if len(labels) == 0 or not np.isfinite(probabilities).all():
        return []
    edges = np.linspace(0.0, 1.0, bins + 1)
    assigned = np.clip(np.digitize(probabilities, edges[1:-1], right=False), 0, bins - 1)
    rows: list[dict[str, Any]] = []
    for index in range(bins):
        selected = assigned == index
        if not selected.any():
            continue
        rows.append(
            {
                "bin": index + 1,
                "bin_lower": float(edges[index]),
                "bin_upper": float(edges[index + 1]),
                "count": int(selected.sum()),
                "mean_probability": float(probabilities[selected].mean()),
                "observed_fraction": float(labels[selected].mean()),
            }
        )
    return rows


def evaluate_variant_source(
    frame: pd.DataFrame,
    source: str,
    *,
    score_direction: str = "higher_positive",
    bootstrap_iterations: int = 2000,
    seed: int = 17,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate ClinVar or DMS labels against independent validator scores/calls."""
    if score_direction not in {"higher_positive", "lower_positive"}:
        raise ValueError("score_direction must be higher_positive or lower_positive")
    label_col = resolve_column(frame, "gold_label")
    score_col = resolve_column(frame, "model_score")
    outcome_col = resolve_column(frame, "predicted_outcome")
    if label_col is None:
        result = non_estimable("variant_auroc", "independent_binary_gold_label_column_absent")
        result.update({"source": source, "input_rows": len(frame)})
        return result, pd.DataFrame(), pd.DataFrame()
    if score_col is None and outcome_col is None:
        result = non_estimable("variant_auroc", "validator_score_or_call_column_absent")
        result.update({"source": source, "input_rows": len(frame)})
        return result, pd.DataFrame(), pd.DataFrame()

    normalized = pd.DataFrame(index=frame.index)
    normalized["source"] = source
    normalized["variant_id"] = _variant_ids(frame)
    gene_col = resolve_column(frame, "gene")
    mutation_col = resolve_column(frame, "mutation")
    normalized["gene"] = "" if gene_col is None else frame[gene_col].fillna("").astype(str)
    normalized["mutation"] = (
        "" if mutation_col is None else frame[mutation_col].fillna("").astype(str)
    )
    normalized["gold_label"] = frame[label_col].map(parse_binary)
    if score_col is not None:
        normalized["model_score"] = pd.to_numeric(frame[score_col], errors="coerce")
        score_type = "continuous"
    else:
        normalized["model_score"] = frame[outcome_col].map(_outcome_call)  # type: ignore[index]
        score_type = "binary_validator_call"
    normalized["input_row"] = np.arange(1, len(frame) + 1)

    valid_id = normalized["variant_id"].astype(str).str.strip().ne("")
    eligible = normalized.loc[valid_id].dropna(subset=["gold_label", "model_score"]).copy()
    eligible = eligible.loc[np.isfinite(eligible["model_score"].astype(float))]
    conflict_ids: list[str] = []
    keep_rows: list[pd.Series[Any]] = []
    for variant_id, group in eligible.groupby("variant_id", sort=False):
        if group["gold_label"].nunique() != 1 or group["model_score"].nunique() != 1:
            conflict_ids.append(str(variant_id))
            continue
        keep_rows.append(group.iloc[0])
    clean = pd.DataFrame(keep_rows, columns=eligible.columns).reset_index(drop=True)
    excluded = len(frame) - len(clean)
    audit = {
        "source": source,
        "input_rows": int(len(frame)),
        "eligible_unique_variants": int(len(clean)),
        "excluded_rows_or_duplicate_variants": int(excluded),
        "conflicting_variant_ids": conflict_ids,
        "score_type": score_type,
        "score_direction": score_direction,
        "resolved_columns": {
            "gold_label": label_col,
            "model_score": score_col,
            "predicted_outcome": outcome_col,
        },
    }
    if clean.empty:
        result = {**non_estimable("variant_auroc", "no_rows_with_id_gold_and_prediction"), **audit}
        return result, clean, pd.DataFrame()
    labels = clean["gold_label"].astype(int).to_numpy()
    raw_scores = clean["model_score"].astype(float).to_numpy()
    scores = raw_scores if score_direction == "higher_positive" else -raw_scores
    if len(np.unique(labels)) < 2:
        result = {**non_estimable("variant_auroc", "only_one_gold_class_present"), **audit}
        return result, clean, pd.DataFrame()
    auc = float(roc_auc_score(labels, scores))

    def auc_fn(sample: pd.DataFrame) -> float | None:
        sample_labels = sample["gold_label"].astype(int).to_numpy()
        if len(np.unique(sample_labels)) < 2:
            return None
        sample_scores = sample["model_score"].astype(float).to_numpy()
        if score_direction == "lower_positive":
            sample_scores = -sample_scores
        return float(roc_auc_score(sample_labels, sample_scores))

    ci = _bootstrap_interval(
        clean,
        auc_fn,
        cluster_column="variant_id",
        iterations=bootstrap_iterations,
        seed=seed,
    )
    probability_scores: np.ndarray[Any, Any] | None = None
    if np.all((raw_scores >= 0.0) & (raw_scores <= 1.0)):
        probability_scores = raw_scores if score_direction == "higher_positive" else 1 - raw_scores
    bins = (
        pd.DataFrame(calibration_bins(labels, probability_scores)).assign(source=source)
        if probability_scores is not None
        else pd.DataFrame()
    )
    calibration_status: dict[str, Any]
    if probability_scores is None:
        calibration_status = non_estimable(
            "variant_calibration", "scores_are_not_probabilities_in_closed_unit_interval"
        )
    else:
        calibration_status = {
            "status": "estimated",
            "brier_score": float(np.mean((probability_scores - labels) ** 2)),
            "bin_count": len(bins),
        }
    clean["score_for_auroc"] = scores
    result = {
        "status": "estimated",
        "metric": "variant_auroc",
        "value": auc,
        "confidence_interval": ci,
        "calibration": calibration_status,
        "gold_positive_variants": int(labels.sum()),
        "gold_negative_variants": int((labels == 0).sum()),
        **audit,
    }
    return result, clean, bins


def _alteration_group(value: Any) -> str | None:
    token = _token(value)
    if token in {"amplification", "amplified", "gain", "cna_gain", "copy_number_gain"}:
        return "amplified"
    if token in {
        "silencing",
        "silenced",
        "deletion",
        "deleted",
        "loss",
        "cna_loss",
        "copy_number_loss",
    }:
        return "silenced"
    if token in {"missense", "missense_variant", "snv_missense"}:
        return "missense"
    return None


def evaluate_abstention(
    frame: pd.DataFrame,
    *,
    bootstrap_iterations: int = 2000,
    seed: int = 17,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate abstention only against independently supplied abstain truth."""
    alteration_col = resolve_column(frame, "alteration_type")
    gold_col = resolve_column(frame, "gold_abstain")
    gold_outcome_col = resolve_column(frame, "gold_outcome")
    predicted_col = resolve_column(frame, "predicted_abstain")
    predicted_outcome_col = resolve_column(frame, "predicted_outcome")
    probability_col = resolve_column(frame, "abstention_probability")
    if alteration_col is None:
        reason = "alteration_type_column_absent"
    elif gold_col is None and gold_outcome_col is None:
        reason = "independent_gold_abstention_column_absent"
    elif predicted_col is None and predicted_outcome_col is None:
        reason = "predicted_abstention_or_outcome_column_absent"
    else:
        reason = ""
    if reason:
        result = {**non_estimable("abstention_accuracy", reason), "input_rows": len(frame)}
        return result, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    candidate_col = resolve_column(frame, "candidate_id")
    patient_col = resolve_column(frame, "patient_id")
    identity = (
        frame[candidate_col].fillna("").astype(str).str.strip()
        if candidate_col is not None
        else _variant_ids(frame)
    )
    patient = (
        frame[patient_col].fillna("").astype(str).str.strip()
        if patient_col is not None
        else pd.Series([""] * len(frame), index=frame.index, dtype="object")
    )
    normalized = pd.DataFrame(
        {
            "candidate_id": identity,
            "patient_id": patient,
            "alteration_group": frame[alteration_col].map(_alteration_group),  # type: ignore[index]
            "gold_abstain": (
                frame[gold_col].map(parse_binary)
                if gold_col is not None
                else frame[gold_outcome_col].map(_abstain_call)  # type: ignore[index]
            ),
            "predicted_abstain": (
                frame[predicted_col].map(parse_binary)
                if predicted_col is not None
                else frame[predicted_outcome_col].map(_abstain_call)  # type: ignore[index]
            ),
        }
    )
    if probability_col is not None:
        normalized["abstention_probability"] = pd.to_numeric(
            frame[probability_col], errors="coerce"
        )
    normalized["cluster_id"] = np.where(
        normalized["patient_id"].ne(""),
        normalized["patient_id"],
        normalized["candidate_id"],
    )
    valid = (
        normalized["candidate_id"].ne("")
        & normalized["alteration_group"].notna()
        & normalized["gold_abstain"].notna()
        & normalized["predicted_abstain"].notna()
    )
    eligible = normalized.loc[valid].copy()
    duplicate_key = ["patient_id", "candidate_id"] if patient_col is not None else ["candidate_id"]
    conflicts: list[str] = []
    keep: list[pd.Series[Any]] = []
    for key, group in eligible.groupby(duplicate_key, sort=False):
        relevant = ["alteration_group", "gold_abstain", "predicted_abstain"]
        if any(group[column].nunique(dropna=False) != 1 for column in relevant):
            conflicts.append(str(key))
            continue
        keep.append(group.iloc[0])
    clean = pd.DataFrame(keep, columns=eligible.columns).reset_index(drop=True)
    if clean.empty:
        result = {
            **non_estimable("abstention_accuracy", "no_rows_with_identity_truth_and_prediction"),
            "input_rows": len(frame),
            "conflicting_identity_keys": conflicts,
        }
        return result, clean, pd.DataFrame(), pd.DataFrame()

    clean["correct"] = (
        clean["gold_abstain"].astype(int) == clean["predicted_abstain"].astype(int)
    ).astype(int)
    metric_rows: list[dict[str, Any]] = []
    for group_name, selected in (
        ("amplified", clean["alteration_group"].eq("amplified")),
        ("silenced", clean["alteration_group"].eq("silenced")),
        (
            "amplified_or_silenced",
            clean["alteration_group"].isin(["amplified", "silenced"]),
        ),
        ("missense", clean["alteration_group"].eq("missense")),
    ):
        subset = clean.loc[selected].copy()
        if subset.empty:
            metric_rows.append(
                {
                    "group": group_name,
                    "status": "non_estimable",
                    "reason": "no_eligible_rows",
                    "n_candidates": 0,
                }
            )
            continue
        candidate_accuracy = float(subset["correct"].mean())
        if patient_col is not None:
            per_patient = subset.groupby("patient_id", as_index=False)["correct"].mean()
            primary_accuracy = float(per_patient["correct"].mean())
            estimand = "patients_equally_weighted"
            patient_count: int | None = int(len(per_patient))
        else:
            primary_accuracy = candidate_accuracy
            estimand = "candidates_equally_weighted_no_patient_id_available"
            patient_count = None

        def accuracy_fn(sample: pd.DataFrame) -> float:
            if patient_col is not None:
                return float(sample.groupby("_bootstrap_cluster")["correct"].mean().mean())
            return float(sample["correct"].mean())

        ci = _bootstrap_interval(
            subset,
            accuracy_fn,
            cluster_column="cluster_id",
            iterations=bootstrap_iterations,
            seed=seed,
        )
        metric_rows.append(
            {
                "group": group_name,
                "status": "estimated",
                "accuracy": primary_accuracy,
                "candidate_weighted_accuracy": candidate_accuracy,
                "estimand": estimand,
                "n_candidates": int(len(subset)),
                "n_patients": patient_count,
                "ci_lower": ci.get("lower"),
                "ci_upper": ci.get("upper"),
                "ci_status": ci["status"],
            }
        )
    metrics = pd.DataFrame(metric_rows)
    calibration = pd.DataFrame()
    calibration_status: dict[str, Any]
    if probability_col is None:
        calibration_status = non_estimable(
            "abstention_calibration", "abstention_probability_column_absent"
        )
    else:
        calibration_rows = clean.dropna(subset=["abstention_probability"]).copy()
        probabilities = calibration_rows["abstention_probability"].astype(float).to_numpy()
        in_range = np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)
        calibration_rows = calibration_rows.loc[in_range]
        probabilities = probabilities[in_range]
        labels = calibration_rows["gold_abstain"].astype(int).to_numpy()
        if len(calibration_rows) == 0:
            calibration_status = non_estimable(
                "abstention_calibration", "no_probabilities_in_closed_unit_interval"
            )
        else:
            calibration = pd.DataFrame(calibration_bins(labels, probabilities)).assign(
                source="abstention"
            )
            calibration_status = {
                "status": "estimated",
                "brier_score": float(np.mean((probabilities - labels) ** 2)),
                "n": int(len(labels)),
                "bin_count": int(len(calibration)),
            }
    result = {
        "status": "estimated",
        "metric": "abstention_accuracy",
        "input_rows": int(len(frame)),
        "eligible_unique_decisions": int(len(clean)),
        "excluded_rows_or_duplicates": int(len(frame) - len(clean)),
        "conflicting_identity_keys": conflicts,
        "patient_id_available": patient_col is not None,
        "calibration": calibration_status,
        "resolved_columns": {
            "alteration_type": alteration_col,
            "gold_abstain": gold_col,
            "gold_outcome": gold_outcome_col,
            "predicted_abstain": predicted_col,
            "predicted_outcome": predicted_outcome_col,
            "abstention_probability": probability_col,
            "patient_id": patient_col,
            "candidate_id": candidate_col,
        },
        "groups": metric_rows,
    }
    return result, clean, metrics, calibration


def discover_inputs(root: Path) -> dict[str, list[Path]]:
    """Find conservatively named independent validation tables below ``root``."""
    found: dict[str, list[Path]] = {"clinvar": [], "dms": [], "abstention": []}
    if not root.is_dir():
        return found
    supported = {".csv", ".tsv", ".txt", ".parquet", ".json", ".jsonl", ".ndjson"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        name = _normal_name(path.stem)
        if "clinvar" in name:
            found["clinvar"].append(path)
        if "dms" in name or "deep_mutational_scan" in name or "deep_mutation_scan" in name:
            found["dms"].append(path)
        if "abstention_gold" in name or "adjudicated_abstention" in name:
            found["abstention"].append(path)
    return found


def select_discovered(
    explicit: Path | None, discovered: Iterable[Path]
) -> tuple[Path | None, str | None]:
    if explicit is not None:
        return explicit, None
    values = list(discovered)
    if not values:
        return None, "no_matching_file_discovered"
    if len(values) > 1:
        return None, "multiple_matching_files_discovered:" + ",".join(str(path) for path in values)
    return values[0], None
