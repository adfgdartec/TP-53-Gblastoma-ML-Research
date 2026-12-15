"""Actual internal-cohort scGPT embedding, probe, and mask-ranking run."""

from __future__ import annotations

import importlib
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, cast

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

from baselines.base import load_patient_splits
from experiments.week3 import Ablation, SCIENTIFIC_GUIDELINES
from gbm_study.plain_english import write_json_with_explanation, write_jsonl_explanation
from models.candidate_scoring import aggregate_mask_delta_scores
from models.grn import load_edges
from models.mc_dropout import infer_mc_dropout
from models.scgpt_adapter import InferenceLayout, PreparedInputs, ScGPTAdapter
from models.scgpt_loader import load_official_scgpt, load_vocabulary


# Identifies the mask-delta estimator that produced a rankings file. "crn_v1"
# pairs each masked pass with a baseline pass drawn from the same dropout
# stream, so the score measures the mask rather than the dropout.
SCORING_VERSION = "crn_v2_full_dropout_bucketed_encoder"
EXECUTION_VERSION = "exact_cpu_cuda_v2"


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _ranking_rows(path: Path) -> list[dict[str, Any]]:
    """Read durable JSONL rows and discard only a torn final append."""
    if not path.is_file():
        return []
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    valid_bytes = 0
    lines = raw.splitlines(keepends=True)
    for index, line in enumerate(lines):
        complete = line.endswith(b"\n")
        try:
            if not complete:
                raise json.JSONDecodeError("missing newline", "", 0)
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("ranking checkpoint rows must be objects")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            if index != len(lines) - 1:
                raise ValueError("Ranking checkpoint is corrupt before its final row")
            break
        rows.append(row)
        valid_bytes += len(line)
    if valid_bytes != len(raw):
        with path.open("r+b") as stream:
            stream.truncate(valid_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    return rows


@lru_cache(maxsize=32)
def _file_sha256(path_value: str) -> str:
    digest = hashlib.sha256()
    with Path(path_value).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _candidate_genes(config: Mapping[str, Any], available: list[str], validator: bool) -> list[str]:
    value = config.get("candidate_genes_path")
    candidates = (
        available
        if not value
        else [str(row.get("gene", "")).upper() for row in _rows(Path(str(value)))]
    )
    candidates = list(dict.fromkeys(gene for gene in candidates if gene))
    if not validator:
        limit = config.get("candidate_limit")
        if limit is not None:
            limit = int(limit)
            if limit < 1:
                raise ValueError("candidate_limit must be positive")
            candidates = candidates[:limit]
        return candidates
    outcomes_value = config.get("validator_outcomes_path")
    if not outcomes_value:
        raise ValueError("validator_outcomes_path is required for validator-on ablations")
    confirmed = {
        str(row.get("gene", "")).upper()
        for row in _rows(Path(str(outcomes_value)))
        if row.get("outcome") in {"destabilizing_driver", "functional_driver"}
    }
    selected = [gene for gene in candidates if gene in confirmed]
    minimum = int(config.get("minimum_confirmed_genes", 1))
    if minimum < 1:
        raise ValueError("minimum_confirmed_genes must be positive")
    if len(selected) < minimum:
        raise ValueError(
            "validator-on ablation is evidence-blocked: retained "
            f"{len(selected)} confirmed candidate genes but requires at least {minimum}; "
            "inspect validator_audit.bucket_counts and validator_audit.reason_counts"
        )
    limit = config.get("candidate_limit")
    if limit is not None:
        limit = int(limit)
        if limit < 1:
            raise ValueError("candidate_limit must be positive")
        selected = selected[:limit]
    return selected


def _with_grn_neighbors(genes: list[str], config: Mapping[str, Any], enabled: bool) -> list[str]:
    if not enabled:
        return genes
    value = config.get("grn_train_prior_path")
    if not value:
        raise ValueError("grn_train_prior_path is required for GRN-on ablations")
    edges = load_edges(Path(str(value)))
    original = set(genes)
    selected = set(original)
    for edge in edges:
        source, target = edge.data["source_gene"], edge.data["target_gene"]
        if source in original or target in original:
            selected.update((source, target))
    return sorted(selected)


def _decision_column(
    probe: LogisticRegression, embeddings: np.ndarray[Any, Any], state: str
) -> np.ndarray[Any, Any]:
    if state not in probe.classes_:
        raise ValueError(f"target state {state!r} is absent from training labels")
    decision = np.asarray(probe.decision_function(embeddings))
    if decision.ndim == 1:
        positive = decision if probe.classes_[1] == state else -decision
        return positive
    return decision[:, list(probe.classes_).index(state)]


def _crn_seed(seed: int, namespace: str) -> int:
    """Derive a dropout stream from *what* is being measured, not *when*.

    The baseline and masked passes for one gene share this seed, so the dropout
    term cancels in their difference. Because it does not depend on loop
    position, a run resumed after an interruption reproduces an uninterrupted
    one exactly.
    """
    digest = hashlib.sha256(f"{seed}:{namespace}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _infer(
    adapter: ScGPTAdapter,
    prepared: PreparedInputs,
    config: Mapping[str, Any],
    mc: bool,
    *,
    common_random_seed: int | None = None,
    layout: InferenceLayout | None = None,
    return_samples: bool = True,
) -> tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any] | None,
    float | None,
    np.ndarray[Any, Any] | None,
]:
    batch = int(config.get("batch_size", 32))
    precision = str(config.get("precision", "float32"))
    if not mc:
        return adapter.infer(prepared, batch, precision, layout=layout), None, None, None
    passes = int(config.get("mc_dropout_passes", 20))
    if not 20 <= passes <= 50:
        raise ValueError("mc_dropout_passes must be between 20 and 50")
    result = infer_mc_dropout(
        adapter,
        prepared,
        n_passes=passes,
        batch_size=batch,
        precision=precision,
        common_random_seed=common_random_seed,
        layout=layout,
        return_samples=return_samples,
        pass_group_size=int(config.get("mc_pass_group_size", 1)),
    )
    return result.mean, result.variance, result.compute_multiplier, result.samples


def _fingerprint(
    config: Mapping[str, Any],
    ablation: Ablation,
    seed: int,
    backbone: str,
    provenance: Mapping[str, str],
    genes: list[str],
) -> str:
    protected = {
        "seed": seed,
        "fold": int(config.get("fold", 0)),
        "backbone": backbone,
        # Bumping this refuses to resume a checkpoint written by a different
        # scoring estimator. Without it, common-random-number scores would be
        # appended to noise-dominated ones inside a single rankings file.
        "scoring": SCORING_VERSION,
        "execution": EXECUTION_VERSION,
        "ablation": {
            "validator": ablation.validator,
            "grn": ablation.grn,
            "mc_dropout": ablation.mc_dropout,
        },
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "vocabulary_sha256": provenance["vocabulary_sha256"],
        "genes": genes,
        "target_states": config.get("target_states"),
        "mc_dropout_passes": config.get("mc_dropout_passes"),
        "mc_pass_group_size": config.get("mc_pass_group_size", 1),
        "batch_size": config.get("batch_size"),
        "token_length": config.get("token_length"),
        "precision": config.get("precision"),
        "value_transform": config.get("value_transform"),
        "n_input_bins": config.get("n_input_bins"),
        "patient_id_column": config.get("patient_id_column"),
        "state_key": config.get("state_key"),
        "gene_id_type": config.get("gene_id_type"),
    }
    for key in ("cell_data_path", "split_file", "model_args_path", "candidate_genes_path"):
        if config.get(key):
            protected[f"{key}_sha256"] = _file_sha256(str(Path(str(config[key])).resolve()))
    if ablation.validator and config.get("validator_outcomes_path"):
        protected["validator_outcomes_sha256"] = _file_sha256(
            str(Path(str(config["validator_outcomes_path"])).resolve())
        )
    if ablation.grn and config.get("grn_train_prior_path"):
        protected["grn_train_prior_sha256"] = _file_sha256(
            str(Path(str(config["grn_train_prior_path"])).resolve())
        )
    return hashlib.sha256(json.dumps(protected, sort_keys=True).encode()).hexdigest()


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _checkpoint_status(
    path: Path,
    *,
    fingerprint: str,
    stage: str,
    completed_genes: int,
    total_genes: int,
    completed_ranking_rows: int = 0,
    target_state_count: int = 0,
) -> None:
    write_json_with_explanation(
        path,
        {
            "status": "completed" if stage == "completed" else "running",
            "stage": stage,
            "resume_fingerprint": fingerprint,
            "completed_genes": completed_genes,
            "total_genes": total_genes,
            "completed_ranking_rows": completed_ranking_rows,
            "target_state_count": target_state_count,
            "stage_description": (
                "scGPT mask-ranking progress; this is downstream of the separately logged "
                "Stage 3/4 validator handoff"
            ),
            "scientific_guidelines": SCIENTIFIC_GUIDELINES,
            "next_actions": [
                "If the job stopped, run the same command again with the same config and output folder."
            ],
        },
    )


def run_internal_cohort(
    config: Mapping[str, Any], ablation: Ablation, seed: int, backbone: str
) -> Mapping[str, Any]:
    """Execute one real ablation. CellFM/Geneformer require explicit adapters."""
    if backbone != "scGPT":
        spec = config.get(f"{backbone.lower()}_runner")
        if not spec:
            raise ValueError(f"{backbone} was compute-approved but no real runner is configured")
        module, function = str(spec).split(":", 1)
        external_result = getattr(importlib.import_module(module), function)(
            config, ablation, seed, backbone
        )
        return cast(Mapping[str, Any], external_result)
    required = (
        "cell_data_path",
        "split_file",
        "checkpoint_path",
        "vocabulary_path",
        "patient_id_column",
        "state_key",
    )
    missing = [key for key in required if not config.get(key)]
    if missing:
        raise ValueError("Missing scGPT experiment inputs: " + ", ".join(missing))
    device = str(config.get("requested_device", "cuda"))
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("Week 3 scGPT requested_device must be cpu or cuda")
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if device == "cpu":
        cpu_threads = int(config.get("cpu_threads", os.cpu_count() or 1))
        if cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        torch.set_num_threads(cpu_threads)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    import anndata as ad  # type: ignore[import-not-found]

    data_path = Path(str(config["cell_data_path"]))
    checkpoint = Path(str(config["checkpoint_path"]))
    vocabulary_path = Path(str(config["vocabulary_path"]))
    for path in (data_path, checkpoint, vocabulary_path, Path(str(config["split_file"]))):
        if not path.is_file():
            raise ValueError(f"Required experiment asset is missing: {path}")
    data = ad.read_h5ad(data_path)
    patient_key, state_key = str(config["patient_id_column"]), str(config["state_key"])
    if patient_key not in data.obs or state_key not in data.obs:
        raise ValueError("Configured patient/state columns are absent from the H5AD")
    available = [str(gene).upper() for gene in data.var_names]
    final_genes = _candidate_genes(config, available, ablation.validator)
    input_genes = _with_grn_neighbors(final_genes, config, ablation.grn)
    positions = [index for index, gene in enumerate(available) if gene in set(input_genes)]
    if not positions:
        raise ValueError("No selected candidate/GRN genes occur in the H5AD")
    matrix = data.X[:, positions]
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    gene_ids = [available[index] for index in positions]
    patients = data.obs[patient_key].astype(str).to_numpy()
    states = data.obs[state_key].astype(str).to_numpy()
    split = load_patient_splits(Path(str(config["split_file"])), int(config.get("fold", 0)))
    train_mask = np.isin(patients, list(split.train))
    test_mask = np.isin(patients, list(split.test))
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Patient split has no train or test cells in the cohort")
    vocabulary = load_vocabulary(vocabulary_path)
    model = load_official_scgpt(checkpoint, vocabulary_path, device, dict(config))
    adapter = ScGPTAdapter(model, vocabulary, checkpoint, vocabulary_path, device=device)
    prepared = adapter.prepare_inputs(
        {"X": matrix, "var_names": gene_ids}, str(config.get("gene_id_type", "HGNC"))
    )
    retained = list(prepared.report.retained)
    final_genes = [gene for gene in final_genes if gene in retained]
    if not final_genes:
        raise ValueError("No candidate genes map to the scGPT vocabulary")
    run_dir = Path(str(config.get("_run_dir", "reports/week3_adit/checkpoint")))
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "checkpoint_status.json"
    embedding_path = run_dir / "embedding_checkpoint.npz"
    ranking_path = run_dir / "ranking_checkpoint.jsonl"
    provenance = adapter.provenance()
    resume_fingerprint = _fingerprint(config, ablation, seed, backbone, provenance, final_genes)
    existing_status = (
        json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else None
    )
    if existing_status and existing_status.get("resume_fingerprint") != resume_fingerprint:
        raise ValueError(
            "Checkpoint settings changed or scoring code changed. Use a new output folder; "
            "legacy ranking rows cannot be mixed with the exact optimized estimator."
        )
    started = time.perf_counter()
    cell_id_hash = hashlib.sha256(
        json.dumps(data.obs_names.astype(str).tolist(), separators=(",", ":")).encode()
    ).hexdigest()
    if embedding_path.is_file() and existing_status:
        with np.load(embedding_path, allow_pickle=False) as saved:
            saved_fingerprint = (
                str(saved["resume_fingerprint"].item())
                if "resume_fingerprint" in saved.files
                else ""
            )
            saved_cell_hash = (
                str(saved["cell_id_hash"].item()) if "cell_id_hash" in saved.files else ""
            )
            if saved_fingerprint != resume_fingerprint or saved_cell_hash != cell_id_hash:
                raise ValueError("Embedding checkpoint provenance does not match this run")
            embeddings = np.asarray(saved["embeddings"], dtype=np.float32)
            variance = (
                np.asarray(saved["embedding_variance"], dtype=np.float32)
                if "embedding_variance" in saved.files
                else None
            )
            multiplier_value = (
                float(saved["mc_compute_multiplier"])
                if "mc_compute_multiplier" in saved.files
                else float("nan")
            )
            multiplier = multiplier_value if np.isfinite(multiplier_value) else None
    else:
        embeddings, variance, multiplier, _ = _infer(
            adapter,
            prepared,
            config,
            ablation.mc_dropout,
            common_random_seed=_crn_seed(seed, "cohort"),
            return_samples=False,
        )
        arrays: dict[str, Any] = {
            "embeddings": embeddings,
            "mc_compute_multiplier": np.asarray(multiplier if multiplier is not None else np.nan),
            "resume_fingerprint": np.asarray(resume_fingerprint),
            "cell_id_hash": np.asarray(cell_id_hash),
        }
        if variance is not None:
            arrays["embedding_variance"] = variance
        _atomic_npz(embedding_path, **arrays)
        _checkpoint_status(
            status_path,
            fingerprint=resume_fingerprint,
            stage="embeddings_saved",
            completed_genes=0,
            total_genes=len(final_genes),
            completed_ranking_rows=0,
            target_state_count=len(
                config.get("target_states", [config.get("target_state", "MES")])
            ),
        )
    probe = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    probe.fit(embeddings[train_mask], states[train_mask])
    probabilities = probe.predict_proba(embeddings[test_mask])
    predicted = probe.classes_[np.argmax(probabilities, axis=1)]
    target_states = [
        str(value) for value in config.get("target_states", [config.get("target_state", "MES")])
    ]
    if not target_states:
        raise ValueError("target_states must be non-empty")
    # Mask ranking is a training-only operation. Running every masked gene
    # through validation/test cells wastes most of the A100 budget and creates
    # an unnecessary opportunity to touch held-out rows. Keep the unmasked
    # embedding over all cells for final predictions, but restrict every
    # perturbation pass to training patients.
    train_indices = np.flatnonzero(train_mask)
    train_states = states[train_indices]
    ranking_prepared = PreparedInputs(
        prepared.values[train_indices], prepared.token_ids, prepared.report
    )
    # Gene-independent, so they are computed once rather than once per gene per
    # state per pass.
    train_baseline_embeddings = embeddings[train_indices]
    train_baseline_logits = {
        state: _decision_column(probe, train_baseline_embeddings, state) for state in target_states
    }
    train_state_selection = {
        state: np.flatnonzero(train_states == state) for state in target_states
    }
    saved_rankings = _ranking_rows(ranking_path)
    ranking_map = {(str(row["state"]), str(row["gene"])): dict(row) for row in saved_rankings}
    completed_genes = {
        gene for gene in final_genes if all((state, gene) in ranking_map for state in target_states)
    }
    retained_index = {gene: index for index, gene in enumerate(retained)}
    for gene in final_genes:
        if gene in completed_genes:
            continue
        column = retained_index[gene]
        # A cell that does not express this gene sees a byte-identical model
        # input once the value is zeroed: _truncate_and_pad tokenises only
        # genes with a positive raw value, so the masked token set is unchanged
        # and the delta is exactly zero. Inferring over those cells measures
        # nothing, so restrict both passes to the cells that actually change.
        affected = np.flatnonzero(ranking_prepared.values[:, column] > 0)
        crn_seed = _crn_seed(seed, f"gene:{gene}")
        masked_subset: np.ndarray[Any, Any] | None = None
        baseline_subset: np.ndarray[Any, Any] | None = None
        masked_subset_samples: np.ndarray[Any, Any] | None = None
        baseline_subset_samples: np.ndarray[Any, Any] | None = None
        if affected.size:
            subset_values = ranking_prepared.values[affected]
            baseline_prepared = PreparedInputs(
                subset_values, ranking_prepared.token_ids, ranking_prepared.report
            )
            shared_layout = adapter.inference_layout(
                baseline_prepared, int(config.get("batch_size", 32))
            )
            masked_values = subset_values.copy()
            masked_values[:, column] = 0.0
            masked_subset, _, _, masked_subset_samples = _infer(
                adapter,
                PreparedInputs(masked_values, ranking_prepared.token_ids, ranking_prepared.report),
                config,
                ablation.mc_dropout,
                common_random_seed=crn_seed,
                layout=shared_layout,
            )
            if ablation.mc_dropout:
                # The stored cohort baseline was drawn from a different dropout
                # stream, so it cannot cancel against the masked pass. Re-draw
                # the baseline over these same cells, at the same shape and the
                # same seed, and the dropout term cancels in the difference.
                baseline_subset, _, _, baseline_subset_samples = _infer(
                    adapter,
                    PreparedInputs(
                        subset_values, ranking_prepared.token_ids, ranking_prepared.report
                    ),
                    config,
                    True,
                    common_random_seed=crn_seed,
                    layout=shared_layout,
                )
        # No training cell expresses this gene, so masking it changes nothing
        # anywhere and every delta below stays exactly zero.
        gene_results: list[dict[str, Any]] = []
        for state in target_states:
            selected = train_state_selection[state]
            base_column = train_baseline_logits[state].copy()
            masked_column = train_baseline_logits[state].copy()
            if masked_subset is not None:
                masked_column[affected] = _decision_column(probe, masked_subset, state)
            if baseline_subset is not None:
                base_column[affected] = _decision_column(probe, baseline_subset, state)
            cell_rows: list[dict[str, Any]] = []
            for local_index in selected:
                index = train_indices[local_index]
                cell_rows.append(
                    {
                        "gene": gene,
                        "patient_id": str(patients[index]),
                        "cell_id": str(data.obs_names[index]),
                        "state": state,
                        "baseline_logit": float(base_column[local_index]),
                        "masked_logit": float(masked_column[local_index]),
                    }
                )
            aggregated = aggregate_mask_delta_scores(cell_rows, state=state)
            if aggregated:
                row = dict(aggregated[0])
                if ablation.mc_dropout:
                    sample_deltas: list[float] = []
                    if baseline_subset_samples is not None and masked_subset_samples is not None:
                        for sample_index in range(baseline_subset_samples.shape[0]):
                            delta = np.zeros(len(train_indices), dtype=np.float64)
                            delta[affected] = _decision_column(
                                probe, baseline_subset_samples[sample_index], state
                            ) - _decision_column(probe, masked_subset_samples[sample_index], state)
                            selected_patients = patients[train_indices[selected]]
                            patient_scores = [
                                float(np.mean(delta[selected][selected_patients == patient]))
                                for patient in sorted(set(selected_patients))
                            ]
                            sample_deltas.append(float(np.mean(patient_scores)))
                    else:
                        # Unexpressed everywhere: every pass would measure zero.
                        sample_deltas = [0.0] * int(config.get("mc_dropout_passes", 20))
                    row["mc_score_mean"] = float(np.mean(sample_deltas))
                    row["mc_score_variance"] = float(np.var(sample_deltas))
                    row["mc_passes"] = len(sample_deltas)
                else:
                    row["mc_score_mean"] = None
                    row["mc_score_variance"] = None
                    row["mc_passes"] = 0
                row.update({"seed": seed, "backbone": backbone, "state": state})
                if (state, gene) not in ranking_map:
                    gene_results.append(row)
                    ranking_map[(state, gene)] = row
        if gene_results:
            with ranking_path.open("a", encoding="utf-8") as stream:
                stream.write(
                    "".join(json.dumps(row, sort_keys=True) + "\n" for row in gene_results)
                )
                stream.flush()
                os.fsync(stream.fileno())
            write_jsonl_explanation(
                ranking_path,
                row_count=len(ranking_map),
                description="This is live gene-ranking progress. The run may still be working.",
                status="running",
                next_actions=[
                    "If the job stopped, rerun the same command. Finished genes will be skipped."
                ],
            )
        completed_genes.add(gene)
        # Persist every finished gene. The former ten-gene interval made an
        # interrupted 25-gene run look like only 20 genes had reached ranking.
        _checkpoint_status(
            status_path,
            fingerprint=resume_fingerprint,
            stage="ranking_genes",
            completed_genes=len(completed_genes),
            total_genes=len(final_genes),
            completed_ranking_rows=len(ranking_map),
            target_state_count=len(target_states),
        )
    rankings: list[dict[str, Any]] = []
    for state in target_states:
        state_rankings = [
            dict(ranking_map[(state, gene)]) for gene in final_genes if (state, gene) in ranking_map
        ]
        state_rankings.sort(key=lambda row: (-float(row["score"]), str(row["gene"])))
        for rank, row in enumerate(state_rankings, 1):
            row.update({"rank": rank, "seed": seed, "backbone": backbone, "state": state})
        rankings.extend(state_rankings)
    predictions = []
    test_indices = np.flatnonzero(test_mask)
    run_id = run_dir.name
    split_path = Path(str(config["split_file"]))
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    method = f"{backbone.lower()}_{ablation.name}"
    for local, index in enumerate(test_indices):
        probability_by_state = {
            str(label): float(probabilities[local, pos]) for pos, label in enumerate(probe.classes_)
        }
        predictions.append(
            {
                "run_id": run_id,
                "method": method,
                "fold": int(config.get("fold", 0)),
                "seed": seed,
                "cell_id": str(data.obs_names[index]),
                "patient_id": str(patients[index]),
                "true_state": str(states[index]),
                "predicted_state": str(predicted[local]),
                "split": "test",
                "split_hash": split_hash,
                "config_hash": resume_fingerprint,
                "model_hash": provenance["checkpoint_sha256"],
                "probability_AC": probability_by_state.get("AC", 0.0),
                "probability_MES": probability_by_state.get("MES", 0.0),
                "probability_NPC": probability_by_state.get("NPC", 0.0),
                "probability_OPC": probability_by_state.get("OPC", 0.0),
            }
        )
    _checkpoint_status(
        status_path,
        fingerprint=resume_fingerprint,
        stage="completed",
        completed_genes=len(completed_genes),
        total_genes=len(final_genes),
        completed_ranking_rows=len(ranking_map),
        target_state_count=len(target_states),
    )
    return {
        "embeddings": embeddings,
        "embedding_variance": variance,
        "embedding_cell_ids": data.obs_names.astype(str).tolist(),
        "embedding_patient_ids": patients.tolist(),
        "rankings": rankings,
        "predictions": predictions,
        "metrics": {
            "macro_f1": float(f1_score(states[test_mask], predicted, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(states[test_mask], predicted)),
        },
        "timing": {
            "wall_seconds": time.perf_counter() - started,
            "mc_compute_multiplier": multiplier,
        },
        "provenance": provenance,
        "resume_fingerprint": resume_fingerprint,
        "execution_version": EXECUTION_VERSION,
        "scoring_version": SCORING_VERSION,
        "n_input_genes": len(prepared.report.retained),
        "n_ranked_genes": len(rankings),
        "n_final_mask_genes": len(final_genes),
        "ranked_states": target_states,
    }
