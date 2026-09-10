"""Week 3 multi-seed, one-factor-at-a-time ablation engine."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from collections import Counter
from collections.abc import Sequence
from typing import Any, Callable, Mapping

import numpy as np

from evaluation.reporting import CELL_REQUIRED

from gbm_study.plain_english import write_json_with_explanation, write_jsonl_explanation


@dataclass(frozen=True)
class Ablation:
    name: str
    validator: bool
    grn: bool
    mc_dropout: bool


def ablation_matrix() -> tuple[Ablation, ...]:
    """Reference plus three runs, each changing exactly one variable."""
    return (
        Ablation("all_on", True, True, True),
        Ablation("validator_off", False, True, True),
        Ablation("grn_off", True, False, True),
        Ablation("mc_dropout_off", True, True, False),
    )


def select_backbones(
    timing: Mapping[str, Any],
    *,
    seeds: int,
    ablations: int,
    budget_gpu_seconds: float,
    mc_dropout_passes: int = 1,
    ranking_genes: int = 0,
) -> dict[str, Any]:
    """Allow extra backbones only from a measured Week 2 scGPT timing."""
    value = timing.get("timing", {}).get("projected_gpu_seconds_per_10000_cells")
    if timing.get("status") != "completed" or value is None:
        return {
            "backbones": ["scGPT"],
            "branch": "phase1_scgpt_only",
            "reason": "Week 2 measured scGPT timing is unavailable",
            "estimated_scgpt_gpu_seconds": None,
        }
    # Reference, validator-off, and GRN-off retain MC dropout; MC-off is one pass.
    mc_runs = max(0, ablations - 1)
    pass_factor = mc_runs * mc_dropout_passes + 1
    # One unmasked inference plus one inference per ranked gene.
    estimate = float(value) * seeds * pass_factor * (1 + ranking_genes)
    if estimate > budget_gpu_seconds:
        # A zero budget is how a CPU-only config declares "no GPU here" rather
        # than an overrun, so say which of the two this is.
        reason = (
            "No GPU budget is configured, so only the scGPT backbone runs "
            f"(measured scGPT matrix estimate {estimate:.3f}s)"
            if budget_gpu_seconds <= 0
            else (
                f"Measured scGPT matrix estimate {estimate:.3f}s exceeds "
                f"budget {budget_gpu_seconds:.3f}s"
            )
        )
        return {
            "backbones": ["scGPT"],
            "branch": "phase1_scgpt_only",
            "reason": reason,
            "estimated_scgpt_gpu_seconds": estimate,
        }
    return {
        "backbones": ["scGPT", "CellFM", "Geneformer"],
        "branch": "three_backbones",
        "reason": "Measured Week 2 scGPT timing fits the configured compute budget",
        "estimated_scgpt_gpu_seconds": estimate,
    }


def _hash_config(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("JSON artifacts must be objects so they can be explained")
    write_json_with_explanation(path, value)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(dict(row), sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    write_jsonl_explanation(
        path,
        row_count=len(rows),
        description="The job saved one machine-readable record on each line.",
    )


Runner = Callable[[Mapping[str, Any], Ablation, int, str], Mapping[str, Any]]

SCIENTIFIC_GUIDELINES = [
    "Use the same patient fold and the same seeds for every ablation.",
    "Change exactly one of validator, GRN, or MC dropout at a time.",
    "Fit probes on training patients only; never use test patients for fitting or ranking.",
    "MC dropout must stay active for 20-50 passes and report mean, variance, and timing.",
    "Do not report synthetic fixtures, blocked runs, or CPU smoke timing as scientific results.",
    "Use CellFM and Geneformer only when measured scGPT timing fits the compute budget.",
    "Keep checkpoint, vocabulary, split, config, seed, and evidence provenance with outputs.",
]

VALIDATOR_OUTCOMES = (
    "destabilizing_driver",
    "functional_driver",
    "abstain",
    "unconfirmed",
    "data_deficient",
)
CONFIRMED_OUTCOMES = {"destabilizing_driver", "functional_driver"}


def completed_run_records(week3_dir: Path) -> list[dict[str, Any]]:
    """Every completed run in an output directory, manifest gaps included.

    ``run_matrix`` now folds prior same-design runs back into ``manifest.json``,
    but manifests written before that fix under-report the arms whose artifacts
    are sitting next to them. Each run also writes its own ``run.json``, which is
    the authoritative per-run record, so read those and let the manifest fill in
    anything they lack.
    """
    records: dict[str, dict[str, Any]] = {}
    manifest_path = week3_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for run in manifest.get("runs", []) if isinstance(manifest, dict) else []:
            if isinstance(run, dict) and run.get("status") == "completed":
                records[str(run["run_id"])] = run
    for record_path in sorted(week3_dir.glob("*/run.json")):
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(record, dict) and record.get("status") == "completed":
            records.setdefault(str(record["run_id"]), record)
    return [records[key] for key in sorted(records)]


def validator_audit(config: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize the complete Stage 3/4 handoff before any GPU work starts."""
    candidate_value = config.get("candidate_genes_path")
    outcome_value = config.get("validator_outcomes_path")
    if not candidate_value or not outcome_value:
        return {
            "status": "unavailable",
            "reason": "candidate_genes_path and validator_outcomes_path are required",
        }
    candidate_path, outcome_path = Path(str(candidate_value)), Path(str(outcome_value))
    try:
        candidates = [
            json.loads(line)
            for line in candidate_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        outcomes = [
            json.loads(line)
            for line in outcome_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "unavailable", "reason": str(exc)}
    candidate_genes = [str(row.get("gene", "")).upper() for row in candidates]
    outcome_genes = [str(row.get("gene", "")).upper() for row in outcomes]
    invalid = sorted({str(row.get("outcome")) for row in outcomes} - set(VALIDATOR_OUTCOMES))
    counts = Counter(str(row.get("outcome")) for row in outcomes)
    reason_counts = Counter(str(row.get("reason", "reason not recorded")) for row in outcomes)
    confirmed = sorted(
        {
            str(row.get("gene", "")).upper()
            for row in outcomes
            if row.get("outcome") in CONFIRMED_OUTCOMES
        }
    )
    candidate_set, outcome_set = set(candidate_genes), set(outcome_genes)
    sources = sorted(
        {str(row.get("source_report", "")) for row in outcomes if row.get("source_report")}
    )
    source_statuses = sorted(
        {str(row.get("source_status", "")) for row in outcomes if row.get("source_status")}
    )
    scientifically_complete = all(bool(row.get("scientifically_complete")) for row in outcomes)
    minimum_confirmed = int(config.get("minimum_confirmed_genes", 1))
    coverage_complete = (
        len(candidates) == len(outcomes)
        and len(candidate_genes) == len(candidate_set)
        and len(outcome_genes) == len(outcome_set)
        and candidate_set == outcome_set
        and not invalid
    )
    return {
        "status": "complete" if coverage_complete else "invalid",
        "stage34_invoked": bool(sources),
        "candidate_rows": len(candidates),
        "candidate_unique_genes": len(candidate_set),
        "validator_rows": len(outcomes),
        "validator_unique_genes": len(outcome_set),
        "candidate_genes_without_outcome": sorted(candidate_set - outcome_set),
        "outcome_genes_without_candidate": sorted(outcome_set - candidate_set),
        "invalid_outcomes": invalid,
        "bucket_counts": {name: int(counts.get(name, 0)) for name in VALIDATOR_OUTCOMES},
        "confirmed_gene_count": len(confirmed),
        "confirmed_genes": confirmed,
        "minimum_confirmed_genes": minimum_confirmed,
        "evidence_ready": len(confirmed) >= minimum_confirmed,
        "evidence_blockers": (
            []
            if len(confirmed) >= minimum_confirmed
            else [
                f"Only {len(confirmed)} confirmed genes; at least {minimum_confirmed} are required"
            ]
        ),
        "reason_counts": dict(sorted(reason_counts.items())),
        "source_reports": sources,
        "source_statuses": source_statuses,
        "source_scientifically_complete": scientifically_complete,
        "candidate_limit": config.get("candidate_limit"),
    }


def run_matrix(
    config: Mapping[str, Any],
    runner: Runner,
    output: Path,
    *,
    selected_seeds: Sequence[int] | None = None,
    selected_ablations: Sequence[str] | None = None,
) -> dict[str, Any]:
    configured_seeds = [int(value) for value in config.get("seeds", [17, 42, 101])]
    if len(set(configured_seeds)) < 3:
        raise ValueError("At least three distinct seeds are required")
    seeds = (
        [int(value) for value in selected_seeds] if selected_seeds is not None else configured_seeds
    )
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Selected seeds must be a non-empty list without duplicates")
    unknown_seeds = sorted(set(seeds) - set(configured_seeds))
    if unknown_seeds:
        raise ValueError(f"Selected seeds are absent from config: {unknown_seeds}")
    timing_path = Path(str(config["week2_timing_path"]))
    timing = (
        json.loads(timing_path.read_text(encoding="utf-8"))
        if timing_path.is_file()
        else {"status": "blocked"}
    )
    full_matrix = ablation_matrix()
    requested_names = (
        list(selected_ablations)
        if selected_ablations is not None
        else [value.name for value in full_matrix]
    )
    if not requested_names or len(requested_names) != len(set(requested_names)):
        raise ValueError("Selected ablations must be a non-empty list without duplicates")
    by_name = {value.name: value for value in full_matrix}
    unknown_ablations = sorted(set(requested_names) - set(by_name))
    if unknown_ablations:
        raise ValueError(f"Unknown Week 3 ablations: {unknown_ablations}")
    matrix = tuple(by_name[name] for name in requested_names)
    scope = select_backbones(
        timing,
        # Backbone eligibility is a scientific-design decision and must not
        # change just because this worker owns only part of the matrix.
        seeds=len(configured_seeds),
        ablations=len(full_matrix),
        budget_gpu_seconds=float(config.get("backbone_budget_gpu_seconds", 86400.0)),
        mc_dropout_passes=int(config.get("mc_dropout_passes", 20)),
        ranking_genes=int(config.get("estimated_rank_genes", 2503)),
    )
    config_hash = _hash_config(config)
    audit = validator_audit(config)
    runs: list[dict[str, Any]] = []

    def merged_runs() -> tuple[list[dict[str, Any]], list[str]]:
        """This invocation's runs plus the same-design runs already on disk.

        A partial ``--ablation`` call used to rewrite ``manifest.json`` with only
        the arms it ran, so a directory filled by successive calls reported a
        fraction of the arms sitting next to it. Sibling ``run.json`` files are
        the authoritative per-run record, so fold them back in. Only runs of the
        same design are adopted: a record whose ``config_hash`` differs belongs
        to a different panel or cohort and must not be mixed in. Records written
        before ``config_hash`` existed carry no hash and are adopted as legacy.
        """
        seen = {str(run["run_id"]) for run in runs}
        adopted: list[dict[str, Any]] = []
        for run in completed_run_records(output):
            run_id = str(run["run_id"])
            if run_id in seen:
                continue
            disk_hash = run.get("config_hash")
            if disk_hash is not None and disk_hash != config_hash:
                continue
            seen.add(run_id)
            adopted.append(run)
        # This invocation keeps its arm-major execution order; adopted runs
        # follow in a stable order of their own.
        adopted.sort(key=lambda run: str(run["run_id"]))
        return list(runs) + adopted, [str(run["run_id"]) for run in adopted]

    def manifest(status: str) -> dict[str, Any]:
        all_runs, adopted = merged_runs()
        return {
            "status": status,
            "analysis_scope": str(config.get("analysis_scope", "full_scale")),
            "publication_ready": bool(config.get("publication_ready", True)),
            "config_hash": config_hash,
            "configured_seeds": configured_seeds,
            "seeds": seeds,
            "selected_ablations": requested_names,
            "worker_scope": {
                "selected_run_count": len(seeds) * len(matrix) * len(scope["backbones"]),
                "full_scgpt_run_count": len(configured_seeds) * len(full_matrix),
                "is_partial": set(seeds) != set(configured_seeds)
                or set(requested_names) != set(by_name),
            },
            "ablation_design": "one_variable_at_a_time",
            "backbone_scope": scope,
            "validator_audit": audit,
            "runs": all_runs,
            "runs_this_invocation": [str(run["run_id"]) for run in runs],
            "runs_adopted_from_disk": adopted,
            "completed_runs": sum(run["status"] == "completed" for run in all_runs),
            "blocked_runs": sum(run["status"] != "completed" for run in all_runs),
            "scientific_guidelines": SCIENTIFIC_GUIDELINES,
            "checkpointing": {
                "enabled": True,
                "resume_policy": (
                    "same run_id, config fingerprint, seed, fold, backbone, and ablation"
                ),
                "gene_progress_file": "ranking_checkpoint.jsonl",
                "status_file": "checkpoint_status.json",
                "manifest_update": "after_each_arm_seed",
            },
        }

    for backbone in scope["backbones"]:
        # Arm-major scheduling completes every seed for a cheap arm before the
        # next arm begins. This matters on a single resumable CPU/GPU worker:
        # an expensive validator-off seed cannot delay all three MC-off seeds.
        for ablation in matrix:
            for seed in seeds:
                run_id = f"week3-{backbone.lower()}-seed{seed}-{ablation.name}"
                run_dir = output / run_id
                try:
                    run_config = dict(config)
                    run_config["_run_dir"] = str(run_dir)
                    raw = dict(runner(run_config, ablation, seed, backbone))
                    embeddings = np.asarray(raw.pop("embeddings"), dtype=np.float32)
                    embedding_variance = raw.pop("embedding_variance", None)
                    embedding_cell_ids = raw.pop("embedding_cell_ids", None)
                    embedding_patient_ids = raw.pop("embedding_patient_ids", None)
                    rankings = [dict(row) for row in raw.pop("rankings")]
                    predictions = [dict(row) for row in raw.pop("predictions")]
                    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
                        raise ValueError("runner embeddings must be a finite two-dimensional array")
                    if not rankings or not predictions:
                        raise ValueError("runner must return non-empty rankings and predictions")
                    for index, prediction in enumerate(predictions):
                        missing_prediction_fields = sorted(CELL_REQUIRED - prediction.keys())
                        if missing_prediction_fields:
                            raise ValueError(
                                f"prediction row {index} is not eval.py compatible; missing "
                                + ", ".join(missing_prediction_fields)
                            )
                    arrays: dict[str, Any] = {"embeddings": embeddings}
                    if embedding_cell_ids is not None:
                        ids = np.asarray(embedding_cell_ids, dtype=str)
                        if len(ids) != len(embeddings):
                            raise ValueError("embedding cell IDs must match embedding rows")
                        arrays["cell_ids"] = ids
                    if embedding_patient_ids is not None:
                        patients = np.asarray(embedding_patient_ids, dtype=str)
                        if len(patients) != len(embeddings):
                            raise ValueError("embedding patient IDs must match embedding rows")
                        arrays["patient_ids"] = patients
                    if embedding_variance is not None:
                        variance = np.asarray(embedding_variance, dtype=np.float32)
                        if variance.shape != embeddings.shape or not np.isfinite(variance).all():
                            raise ValueError("embedding variance must match embeddings")
                        arrays["embedding_variance"] = variance
                    run_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(run_dir / "embeddings.npz", **arrays)
                    _write_jsonl(run_dir / "rankings.jsonl", rankings)
                    _write_jsonl(run_dir / "predictions.jsonl", predictions)
                    record = {
                        "status": "completed",
                        "config_hash": config_hash,
                        "analysis_scope": str(config.get("analysis_scope", "full_scale")),
                        "publication_ready": bool(config.get("publication_ready", True)),
                        "run_id": run_id,
                        "backbone": backbone,
                        "seed": seed,
                        "ablation": asdict(ablation),
                        "validator_audit": audit,
                        "artifacts": {
                            "embeddings": str(run_dir / "embeddings.npz"),
                            "rankings": str(run_dir / "rankings.jsonl"),
                            "predictions": str(run_dir / "predictions.jsonl"),
                        },
                        **raw,
                    }
                except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                    record = {
                        "status": "blocked",
                        "config_hash": config_hash,
                        "analysis_scope": str(config.get("analysis_scope", "full_scale")),
                        "publication_ready": bool(config.get("publication_ready", True)),
                        "run_id": run_id,
                        "backbone": backbone,
                        "seed": seed,
                        "ablation": asdict(ablation),
                        "validator_audit": audit,
                        "reason": str(exc),
                    }
                _write_json(run_dir / "run.json", record)
                runs.append(record)
                _write_json(output / "manifest.json", manifest("running"))
    final_runs, _ = merged_runs()
    final_status = (
        "completed"
        if final_runs and all(run["status"] == "completed" for run in final_runs)
        else "completed_with_blockers"
    )
    result = manifest(final_status)
    _write_json(output / "manifest.json", result)
    return result
