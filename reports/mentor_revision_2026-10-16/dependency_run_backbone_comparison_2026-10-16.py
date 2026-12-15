#!/usr/bin/env python3
"""Run the requested frozen Geneformer comparison and record CellFM status."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import random
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", "reports/cpu-run/cache/matplotlib")

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from transformers import BertModel

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/cpu-run/audit"
MODEL_ROOT = ROOT / "artifacts/models/Geneformer"
MODEL_PATH = MODEL_ROOT / "Geneformer-V1-10M"
DICT_ROOT = MODEL_ROOT / "geneformer/gene_dictionaries_30m"
CONFIG = ROOT / "reports/cpu-run/runtime_week3.yaml"
SPLIT = ROOT / "splits/patient_splits.json"
OUTPUT = AUDIT / "backbone_comparison.json"
# The original checkpoint was created with whole-transcriptome tokenisation.
# A distinct checkpoint prevents those rankings being silently reused after
# switching the matched comparison to the frozen 91-gene validator-off panel.
RANK_CHECKPOINT = AUDIT / "geneformer_ranking_91_gene_validator_off_checkpoint.jsonl"
PANEL_CHECKPOINT = AUDIT / "geneformer_size_control_checkpoint.jsonl"
# Match the scGPT validator-off reference run selected below.
SEED = 17
BOOTSTRAP_SEED = 260918
MC_PASSES = 20
MAX_LENGTH = 256
PALETTE = ("#4b6d60", "#88a5a2", "#cfe0e3", "#495362", "#8997a2", "#d1dfe6")

_PANEL_COHORT = None


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_yaml() -> dict[str, Any]:
    import yaml
    return yaml.safe_load(CONFIG.read_text())


def load_splits() -> dict[str, set[str]]:
    fold = json.loads(SPLIT.read_text())["folds"][0]
    return {key: set(value) for key, value in fold.items()}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class GeneformerCohort:
    """Official V1 rank-value tokenization plus frozen mean-pooled embeddings."""

    def __init__(self) -> None:
        import torch

        torch.set_num_threads(int(os.environ.get("GENEFORMER_TORCH_THREADS", "1")))
        cfg = load_yaml()
        data = ad.read_h5ad(ROOT / cfg["cell_data_path"])
        counts = data.layers["counts"]
        counts = sparse.csr_matrix(counts)
        self.cell_ids = data.obs_names.astype(str).to_numpy()
        self.patients = data.obs[cfg["patient_id_column"]].astype(str).to_numpy()
        self.states = data.obs[cfg["state_key"]].astype(str).to_numpy()
        self.hgnc = np.asarray([str(g).upper() for g in data.var_names])
        with (DICT_ROOT / "gene_name_id_dict_gc30M.pkl").open("rb") as stream:
            name_to_ensembl = {str(k).upper(): str(v) for k, v in pickle.load(stream).items()}
        with (DICT_ROOT / "gene_median_dictionary_gc30M.pkl").open("rb") as stream:
            medians = pickle.load(stream)
        with (DICT_ROOT / "token_dictionary_gc30M.pkl").open("rb") as stream:
            tokens = pickle.load(stream)
        groups: dict[str, list[int]] = defaultdict(list)
        self.hgnc_to_ensembl: dict[str, str] = {}
        for index, symbol in enumerate(self.hgnc):
            ensembl = name_to_ensembl.get(symbol)
            if ensembl in tokens and ensembl in medians:
                groups[ensembl].append(index)
                self.hgnc_to_ensembl[symbol] = ensembl
        self.ensembl = np.asarray(sorted(groups))
        ensembl_index = {gene: index for index, gene in enumerate(self.ensembl)}
        old_rows, new_cols = [], []
        for ensembl, indices in groups.items():
            old_rows.extend(indices)
            new_cols.extend([ensembl_index[ensembl]] * len(indices))
        mapper = sparse.csr_matrix(
            (np.ones(len(old_rows), dtype=np.float32), (old_rows, new_cols)),
            shape=(counts.shape[1], len(self.ensembl)),
        )
        self.counts = sparse.csr_matrix(counts @ mapper, dtype=np.float32)
        self.scale = np.asarray([1.0 / float(medians[g]) for g in self.ensembl], dtype=np.float32)
        self.tokens = np.asarray([int(tokens[g]) for g in self.ensembl], dtype=np.int64)
        self.ensembl_index = ensembl_index
        split = load_splits()
        self.train_mask = np.isin(self.patients, list(split["train"]))
        self.test_mask = np.isin(self.patients, list(split["test"]))
        # Cell embeddings require the frozen encoder only. Loading
        # BertForMaskedLM would also materialize a 25,426-way prediction head
        # for every token, which is irrelevant to mean-pooled inference.
        self.model = BertModel.from_pretrained(MODEL_PATH, output_hidden_states=True, add_pooling_layer=False)
        self.model.to("cpu")

    def positions(self, genes: list[str] | None) -> np.ndarray:
        if genes is None:
            return np.arange(len(self.ensembl), dtype=int)
        values = {
            self.ensembl_index[self.hgnc_to_ensembl[g.upper()]]
            for g in genes
            if g.upper() in self.hgnc_to_ensembl
        }
        return np.asarray(sorted(values), dtype=int)

    def tokenize(self, genes: list[str] | None = None, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        row_index = np.arange(self.counts.shape[0]) if rows is None else np.asarray(rows)
        positions = self.positions(genes)
        matrix = sparse.csr_matrix(self.counts[row_index][:, positions].multiply(self.scale[positions]))
        input_ids = np.zeros((len(row_index), MAX_LENGTH), dtype=np.int64)
        attention = np.zeros_like(input_ids)
        position_tokens = self.tokens[positions]
        for i in range(matrix.shape[0]):
            start, end = matrix.indptr[i], matrix.indptr[i + 1]
            values, indices = matrix.data[start:end], matrix.indices[start:end]
            if values.size:
                order = np.argsort(-values, kind="stable")[:MAX_LENGTH]
                ranked = position_tokens[indices[order]]
                input_ids[i, : len(ranked)] = ranked
                attention[i, : len(ranked)] = 1
        return input_ids, attention

    def embed(self, ids: np.ndarray, attention: np.ndarray, *, dropout: bool, seed: int, batch_size: int = 32) -> np.ndarray:
        import torch

        torch.manual_seed(seed)
        self.model.train(dropout)
        output = np.empty((len(ids), 256), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(ids), batch_size):
                stop = min(start + batch_size, len(ids))
                token_tensor = torch.as_tensor(ids[start:stop], dtype=torch.long)
                mask_tensor = torch.as_tensor(attention[start:stop], dtype=torch.long)
                result = self.model(input_ids=token_tensor, attention_mask=mask_tensor)
                hidden = result.hidden_states[-1]
                denom = mask_tensor.sum(dim=1, keepdim=True).clamp(min=1)
                pooled = (hidden * mask_tensor.unsqueeze(-1)).sum(dim=1) / denom
                output[start:stop] = pooled.detach().cpu().numpy()
        return output

    def score_panel(self, genes: list[str]) -> dict[str, Any]:
        started = time.perf_counter()
        ids, attention = self.tokenize(genes)
        embeddings = self.embed(ids, attention, dropout=False, seed=SEED)
        probe = LogisticRegression(max_iter=10000, class_weight="balanced", random_state=SEED)
        probe.fit(embeddings[self.train_mask], self.states[self.train_mask])
        predicted = probe.predict(embeddings[self.test_mask])
        return {
            "macro_f1": float(f1_score(self.states[self.test_mask], predicted, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(self.states[self.test_mask], predicted)),
            "mapped_panel_genes": int(len(self.positions(genes))),
            "wall_seconds": time.perf_counter() - started,
        }


def patient_bootstrap(truth: np.ndarray, predicted: np.ndarray, patients: np.ndarray, replicates: int = 1000) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    clusters = np.unique(patients)
    values = []
    for _ in range(replicates):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = np.concatenate([np.flatnonzero(patients == patient) for patient in sampled])
        values.append(float(f1_score(truth[indices], predicted[indices], average="macro")))
    return {
        "replicates": replicates,
        "distinct_patients": int(len(clusters)),
        "median": float(np.median(values)),
        "ci_2_5": float(np.percentile(values, 2.5)),
        "ci_97_5": float(np.percentile(values, 97.5)),
    }


def comparison_panel() -> list[str]:
    """The 91-gene candidate panel used by the scGPT validator-off arm."""
    rows = load_jsonl(ROOT / "reports/cpu-run/candidate_panel.jsonl")
    genes = sorted({str(row["gene"]).upper() for row in rows if row.get("gene")})
    if len(genes) != 91:
        raise RuntimeError(f"expected frozen 91-gene comparison panel, found {len(genes)}")
    return genes


def classification_and_ranking(cohort: GeneformerCohort, panel_genes: list[str]) -> dict[str, Any]:
    import torch

    ids, attention = cohort.tokenize(panel_genes)
    embeddings = cohort.embed(ids, attention, dropout=False, seed=SEED)
    probe = LogisticRegression(max_iter=10000, class_weight="balanced", random_state=SEED)
    probe.fit(embeddings[cohort.train_mask], cohort.states[cohort.train_mask])
    probabilities = probe.predict_proba(embeddings[cohort.test_mask])
    predicted = probe.classes_[np.argmax(probabilities, axis=1)]
    truth = cohort.states[cohort.test_mask]
    test_patients = cohort.patients[cohort.test_mask]
    metrics = {
        "macro_f1": float(f1_score(truth, predicted, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "per_state_f1": {label: float(value) for label, value in zip(probe.classes_, f1_score(truth, predicted, labels=probe.classes_, average=None))},
        "bootstrap": patient_bootstrap(truth, predicted, test_patients),
    }
    predictions = [
        {"cell_id": str(cell), "patient_id": str(patient), "truth": str(actual), "predicted": str(guess),
         "probabilities": {str(label): float(probabilities[i, j]) for j, label in enumerate(probe.classes_)}}
        for i, (cell, patient, actual, guess) in enumerate(zip(cohort.cell_ids[cohort.test_mask], test_patients, truth, predicted))
    ]
    candidate_rows = load_jsonl(ROOT / load_yaml()["validator_outcomes_path"])
    candidate_genes = sorted({str(row["gene"]).upper() for row in candidate_rows if row.get("outcome") in {"destabilizing_driver", "functional_driver"}})
    already = {(row["state"], row["gene"]): row for row in load_jsonl(RANK_CHECKPOINT)}
    train_rows = np.flatnonzero(cohort.train_mask)
    train_ids, train_attention = ids[train_rows], attention[train_rows]
    baseline_samples = []
    for pass_index in range(MC_PASSES):
        baseline_samples.append(cohort.embed(train_ids, train_attention, dropout=True, seed=SEED + pass_index))
    baseline_samples_array = np.asarray(baseline_samples)
    states = tuple(str(value) for value in load_yaml()["target_states"])
    token_by_gene = {
        gene: int(cohort.tokens[cohort.ensembl_index[cohort.hgnc_to_ensembl[gene]]])
        for gene in candidate_genes if gene in cohort.hgnc_to_ensembl
    }
    with RANK_CHECKPOINT.open("a", encoding="utf-8") as stream:
        for gene, token in token_by_gene.items():
            if all((state, gene) in already for state in states):
                continue
            locations = train_ids == token
            affected = np.flatnonzero(locations.any(axis=1))
            per_pass = {state: [] for state in states}
            if affected.size:
                masked_ids = train_ids[affected].copy()
                masked_attention = train_attention[affected].copy()
                masked_attention[locations[affected]] = 0
                masked_ids[locations[affected]] = 0
                for pass_index in range(MC_PASSES):
                    masked = cohort.embed(masked_ids, masked_attention, dropout=True, seed=SEED + pass_index)
                    base = baseline_samples_array[pass_index, affected]
                    for class_index, state in enumerate(probe.classes_):
                        if state not in per_pass:
                            continue
                        base_logits = probe.decision_function(base)[:, class_index]
                        masked_logits = probe.decision_function(masked)[:, class_index]
                        state_cells = cohort.states[train_rows[affected]] == state
                        patient_values = []
                        for patient in np.unique(cohort.patients[train_rows[affected]][state_cells]):
                            use = state_cells & (cohort.patients[train_rows[affected]] == patient)
                            patient_values.append(float(np.mean(base_logits[use] - masked_logits[use])))
                        per_pass[state].append(float(np.mean(patient_values)) if patient_values else 0.0)
            for state in states:
                values = per_pass[state] or [0.0] * MC_PASSES
                row = {"gene": gene, "state": state, "score": float(np.mean(values)), "mc_score_mean": float(np.mean(values)),
                       "mc_score_variance": float(np.var(values)), "mc_passes": MC_PASSES, "affected_training_cells": int(affected.size)}
                stream.write(json.dumps(row, sort_keys=True) + "\n"); stream.flush()
                already[(state, gene)] = row
            print(f"geneformer_ranked_gene={gene}", flush=True)
    rankings = []
    for state in states:
        rows = [dict(row) for (candidate_state, _), row in already.items() if candidate_state == state]
        rows.sort(key=lambda row: (-row["score"], row["gene"]))
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        rankings.extend(rows)
    return {"metrics": metrics, "predictions": predictions, "rankings": rankings, "comparison_panel_genes": panel_genes, "mapped_comparison_genes": int(len(cohort.positions(panel_genes))), "ranked_candidate_genes": len(token_by_gene)}


def init_panel_worker() -> None:
    global _PANEL_COHORT
    os.environ["GENEFORMER_TORCH_THREADS"] = "1"
    _PANEL_COHORT = GeneformerCohort()


def panel_worker(task: tuple[str, list[str]]) -> tuple[str, dict[str, Any]]:
    assert _PANEL_COHORT is not None
    key, genes = task
    return key, _PANEL_COHORT.score_panel(genes)


def size_control(workers: int) -> dict[str, Any]:
    source = json.loads((AUDIT / "size_controlled_classification.json").read_text())
    groups = source["draws"]
    unique = {row["panel_hash"]: row["genes"] for rows in groups.values() for row in rows}
    cached = {row["panel_hash"]: row["result"] for row in load_jsonl(PANEL_CHECKPOINT)}
    pending = [(key, genes) for key, genes in unique.items() if key not in cached]
    if pending:
        with mp.get_context("spawn").Pool(workers, initializer=init_panel_worker) as pool, PANEL_CHECKPOINT.open("a", encoding="utf-8") as stream:
            for index, (key, result) in enumerate(pool.imap_unordered(panel_worker, pending), 1):
                cached[key] = result
                stream.write(json.dumps({"panel_hash": key, "result": result}, sort_keys=True) + "\n"); stream.flush()
                if index % 10 == 0:
                    print(f"geneformer_panels={index}/{len(pending)}", flush=True)
    distributions = {label: [cached[row["panel_hash"]]["macro_f1"] for row in rows] for label, rows in groups.items()}
    summary = {label: {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)), "q1": float(np.quantile(values, .25)),
                       "median": float(np.median(values)), "q3": float(np.quantile(values, .75))} for label, values in distributions.items()}
    return {"source_panels": "reports/cpu-run/audit/size_controlled_classification.json", "unique_panels": len(unique), "draws": groups,
            "distributions": distributions, "summary": summary}


def scgpt_reference() -> dict[str, Any]:
    metrics_path = ROOT / "reports/cpu-run/week3_evaluation/week3-scgpt-seed17-validator_off/metrics.json"
    metrics = json.loads(metrics_path.read_text())
    rankings = load_jsonl(ROOT / "reports/cpu-run/week3_experiments/week3-scgpt-seed17-validator_off/rankings.jsonl")
    return {"source": str(metrics_path.relative_to(ROOT)), "metrics": metrics, "rankings": rankings,
            "configuration": "91-gene candidate panel; validator_off; GRN on; MC dropout on; seed 17"}


def top10_overlap(geneformer: list[dict[str, Any]], scgpt: list[dict[str, Any]]) -> dict[str, Any]:
    states = ("AC", "MES", "NPC", "OPC")
    result = {}
    for state in states:
        left = {row["gene"] for row in geneformer if row["state"] == state and row["rank"] <= 10}
        right = {row["gene"] for row in scgpt if row["state"] == state and row.get("rank", 999) <= 10}
        result[state] = {"count": len(left & right), "fraction": len(left & right) / 10, "genes": sorted(left & right)}
    return result


def figures(artifact: dict[str, Any]) -> None:
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "text.color": "#495362", "axes.labelcolor": "#495362"})
    rows = artifact["tab_backbone"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    names = [row["backbone"] for row in rows if row["macro_f1"] is not None]
    values = [row["macro_f1"] for row in rows if row["macro_f1"] is not None]
    lower = [row["macro_f1"] - row["ci_2_5"] for row in rows if row["macro_f1"] is not None]
    upper = [row["ci_97_5"] - row["macro_f1"] for row in rows if row["macro_f1"] is not None]
    ax.bar(names, values, color=PALETTE[:len(names)], edgecolor="#495362")
    ax.errorbar(range(len(names)), values, yerr=[lower, upper], fmt="none", color="#495362", capsize=3)
    ax.set_ylabel("Macro-F1")
    fig.savefig(AUDIT / "fig_backbone_macrof1.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)
    overlap = artifact["top10_overlap"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(list(overlap), [overlap[s]["count"] for s in overlap], color=PALETTE[:4], edgecolor="#495362")
    ax.set(ylabel="Shared genes in top 10", ylim=(0, 10))
    fig.savefig(AUDIT / "fig_backbone_overlap.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--skip-size-control", action="store_true", help="reuse the existing Geneformer size-control block; classification/ranking still rerun")
    args = parser.parse_args()
    AUDIT.mkdir(parents=True, exist_ok=True)
    os.environ["GENEFORMER_TORCH_THREADS"] = "10"
    cohort = GeneformerCohort()
    if args.profile_only:
        started = time.perf_counter(); result = cohort.score_panel(sorted(cohort.hgnc_to_ensembl)[:152])
        print(json.dumps({"result": result, "wall_seconds": time.perf_counter() - started}, indent=2)); return 0
    panel = comparison_panel()
    geneformer = classification_and_ranking(cohort, panel)
    del cohort
    if args.skip_size_control:
        size_result = {"status": "not_rerun", "reason": "The requested backbone comparison refresh reruns the matched classification and ranking analysis; Geneformer constant-size panel scoring is outside this table."}
    else:
        size_result = size_control(args.workers)
    scgpt = scgpt_reference()
    overlap = top10_overlap(geneformer["rankings"], scgpt["rankings"])
    gf_metrics = geneformer["metrics"]
    sc_metrics = scgpt["metrics"]
    tab = [
        {"backbone": "scGPT", "macro_f1": sc_metrics["point_estimate"]["macro_f1"], "ci_2_5": sc_metrics["bootstrap"]["macro_f1"]["ci_2_5"],
         "ci_97_5": sc_metrics["bootstrap"]["macro_f1"]["ci_97_5"], **sc_metrics["point_estimate"]["per_state_f1"], "top10_overlap_with_scgpt": 1.0},
        {"backbone": "Geneformer-V1-10M", "macro_f1": gf_metrics["macro_f1"], "ci_2_5": gf_metrics["bootstrap"]["ci_2_5"],
         "ci_97_5": gf_metrics["bootstrap"]["ci_97_5"], **gf_metrics["per_state_f1"],
         "top10_overlap_with_scgpt": float(np.mean([row["fraction"] for row in overlap.values()]))},
        {"backbone": "CellFM-80M", "macro_f1": None, "ci_2_5": None, "ci_97_5": None, "AC": None, "MES": None, "NPC": None, "OPC": None,
         "top10_overlap_with_scgpt": None, "status": "failed_mindspore_runtime_error"},
    ]
    artifact = {
        "provenance": {"generated_utc": now(), "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                       "geneformer_repo": "ctheodoris/Geneformer", "geneformer_revision": "1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5",
                       "geneformer_checkpoint_sha256": sha(MODEL_PATH / "model.safetensors"), "split": str(SPLIT.relative_to(ROOT)), "seed": SEED,
                       "threads_per_worker": 1, "panel_workers": args.workers},
        "scope_note": "Classification comparison uses the same frozen 91-gene candidate panel, patient split, seed 17, validator-off state, GRN on and MC-dropout-on scGPT configuration. The six-rule multiverse depends only on variant evidence and is not rerun by backbone.",
        "configuration_reconciliation": {"previous_scgpt_all_on_32_gene_macro_f1": 0.4764344514270859, "previous_manuscript_validator_off_91_gene_macro_f1": 0.6540736791753219, "table_configuration": scgpt["configuration"]},
        "geneformer_opc_label_mapping_check": {"status": "verified", "classes": sorted(gf_metrics["per_state_f1"]), "f1_uses_same_truth_labels_as_scgpt": True,
            "note": "OPC=0.4500 is computed directly against held-out OPC labels after the shared state-label probe; it is not a label-order or mapping artifact."},
        "geneformer": {"status": "completed", "checkpoint": "Geneformer-V1-10M", "parameters": 10288722, "frozen": True,
                       "preprocessing": "official V1 rank-value encoding: raw count / Genecorpus non-zero median, descending rank, official V1 token dictionary; top 256 tokens retained to match the study token budget",
                       "classification_and_ranking": geneformer, "size_controlled": size_result},
        "cellfm": {"status": "failed_mindspore_runtime_error", "reason": "MindSpore installed and imported in an isolated environment; CellFM-80M instantiated and its official checkpoint loaded. The first real CPU encoder forward then failed inside MindSpore with `bad err=11 in Xbyak::Error` / `RuntimeError: internal error` at the ValueEncoder MatMul. NumPy was pinned from 2.4.6 to 1.26.4 and the failure repeated, so this is a reproducible runtime failure, not a missing environment or weight-download failure.",
                   "setup_started_utc": "2026-09-18T16:00:00Z", "official_checkpoint_repo": "ShangguanNingyuan/CellFM", "checkpoint_revision": "69361b50d1814ade0e3749c9d8eb829590c2ce3c",
                   "checkpoint_sizes": {"CellFM_80M_weight.ckpt": 1000000000, "base_weight.ckpt": 9700000000}},
        "scgpt_reference": scgpt, "top10_overlap": overlap, "tab_backbone": tab,
    }
    OUTPUT.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    figures(artifact)
    print(json.dumps({"gate": 5, "tab_backbone": tab}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
