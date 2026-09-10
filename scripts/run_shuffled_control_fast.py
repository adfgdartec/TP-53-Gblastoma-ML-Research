#!/usr/bin/env python3
"""Size-matched shuffled-gene control without the gene-ranking loop.

A control draw needs one number: the macro-F1 a gene panel achieves. It does not
need a gene ranking, so it does not need Monte-Carlo dropout or a masked forward
pass per gene. ``run_pilot_size_matched_control.py`` calls ``run_matrix`` with the
full ``validator_off`` arm, which ranks every panel gene twenty times over -- that
is why a draw was costed in hours.

This reproduces exactly the classification path of ``run_internal_cohort``
(src/models/scgpt_internal.py:337-443): same input preparation, same adapter,
same single unmasked embedding pass, same LogisticRegression probe, same split,
same metric. The reference panel is re-measured through this same code in the
same session, so reference and draws are comparable to each other regardless of
how they compare to the ranking-path run.
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

CONFIRMED = {"destabilizing_driver", "functional_driver"}


def _yaml(path: Path) -> dict[str, Any]:
    import yaml  # type: ignore[import-untyped]

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a YAML object")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


class Cohort:
    """Cohort tensors and model, loaded once and reused across every draw."""

    def __init__(self, config: dict[str, Any]) -> None:
        import anndata as ad  # type: ignore[import-untyped]
        import torch

        from baselines.base import load_patient_splits
        from models.scgpt_adapter import ScGPTAdapter
        from models.scgpt_loader import load_official_scgpt, load_vocabulary

        threads = int(config.get("cpu_threads", 4))
        torch.set_num_threads(threads)
        self.threads = threads
        self.config = config
        self.data = ad.read_h5ad(Path(str(config["cell_data_path"])))
        self.available = [str(g).upper() for g in self.data.var_names]
        self.index = {gene: i for i, gene in enumerate(self.available)}
        patients = self.data.obs[str(config["patient_id_column"])].astype(str).to_numpy()
        self.states = self.data.obs[str(config["state_key"])].astype(str).to_numpy()
        split = load_patient_splits(Path(str(config["split_file"])), int(config.get("fold", 0)))
        self.train_mask = np.isin(patients, list(split.train))
        self.test_mask = np.isin(patients, list(split.test))
        checkpoint = Path(str(config["checkpoint_path"]))
        vocabulary_path = Path(str(config["vocabulary_path"]))
        vocabulary = load_vocabulary(vocabulary_path)
        model = load_official_scgpt(checkpoint, vocabulary_path, "cpu", dict(config))
        self.adapter = ScGPTAdapter(model, vocabulary, checkpoint, vocabulary_path, device="cpu")

    def macro_f1(self, genes: list[str], seed: int) -> dict[str, Any]:
        """One unmasked embedding pass, one probe, one macro-F1."""
        import torch
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score, f1_score

        from models.scgpt_internal import _with_grn_neighbors

        started = time.perf_counter()
        input_genes = _with_grn_neighbors(list(genes), self.config, True)
        wanted = set(input_genes)
        positions = [i for i, g in enumerate(self.available) if g in wanted]
        matrix = self.data.X[:, positions]
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        prepared = self.adapter.prepare_inputs(
            {"X": matrix, "var_names": [self.available[i] for i in positions]},
            str(self.config.get("gene_id_type", "HGNC")),
        )
        np.random.seed(seed)
        torch.manual_seed(seed)
        with torch.inference_mode():
            embeddings = np.asarray(
                self.adapter.infer(
                    prepared,
                    int(self.config.get("batch_size", 16)),
                    str(self.config.get("precision", "float32")),
                ),
                dtype=np.float32,
            )
        probe = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        probe.fit(embeddings[self.train_mask], self.states[self.train_mask])
        predicted = probe.classes_[
            np.argmax(probe.predict_proba(embeddings[self.test_mask]), axis=1)
        ]
        truth = self.states[self.test_mask]
        return {
            "macro_f1": float(f1_score(truth, predicted, average="macro")),
            "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "n_panel_genes": len(genes),
            "n_input_genes": len(positions),
            "seed": seed,
            "wall_seconds": round(time.perf_counter() - started, 3),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("reports/cpu-run/runtime_week3.yaml"))
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 101])
    parser.add_argument("--draw-seed", type=int, default=20260909)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("reports/cpu-run/audit/shuffled_control_full.json")
    )
    args = parser.parse_args(argv)

    config = _yaml(args.config)
    outcomes = _jsonl(Path(str(config["validator_outcomes_path"])))
    confirmed = sorted({str(r["gene"]).upper() for r in outcomes if r["outcome"] in CONFIRMED})
    candidates = [str(r["gene"]).upper() for r in _jsonl(Path(str(config["candidate_genes_path"])))]

    cohort = Cohort(config)
    pool = sorted({g for g in candidates if g in cohort.index} - set(confirmed))
    if len(pool) < len(confirmed):
        raise ValueError(f"pool {len(pool)} is smaller than the {len(confirmed)}-gene panel")

    started = datetime.datetime.now(datetime.UTC)
    reference = [cohort.macro_f1(confirmed, seed) for seed in args.seeds]
    reference_mean = float(np.mean([r["macro_f1"] for r in reference]))
    per_draw_seconds = float(np.mean([r["wall_seconds"] for r in reference]))
    print(
        f"reference (confirmed {len(confirmed)} genes): macro-F1 {reference_mean:.6f} "
        f"over {len(args.seeds)} seeds; {per_draw_seconds:.1f}s per seed-pass"
    )
    if args.profile_only:
        print(json.dumps({"seconds_per_seed_pass": per_draw_seconds,
                          "seconds_per_draw_all_seeds": per_draw_seconds * len(args.seeds),
                          "reference_macro_f1": reference_mean}, indent=2))
        return 0

    rng = random.Random(args.draw_seed)
    draws: list[dict[str, Any]] = []
    for index in range(1, args.draws + 1):
        genes = sorted(rng.sample(pool, len(confirmed)))
        runs = [cohort.macro_f1(genes, seed) for seed in args.seeds]
        mean = float(np.mean([r["macro_f1"] for r in runs]))
        draws.append({"draw": index, "genes": genes, "macro_f1_per_seed":
                      [r["macro_f1"] for r in runs], "macro_f1_mean": mean})
        print(f"  draw {index:>3}/{args.draws}: {mean:.6f}")

    values = np.array([d["macro_f1_mean"] for d in draws], dtype=float)
    at_or_above = int((values >= reference_mean).sum())
    document = {
        "provenance": {
            "generated_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                      text=True).stdout.strip(),
            "sources": [str(args.config), str(config["validator_outcomes_path"]),
                        str(config["candidate_genes_path"]), str(config["cell_data_path"]),
                        str(config["split_file"])],
            "method": "classification-only draw: one unmasked embedding pass per seed, "
                      "LogisticRegression probe, no MC dropout, no gene ranking",
            "cpu_threads": cohort.threads,
            "device": "cpu",
        },
        "reference_panel": {
            "genes": confirmed, "n_genes": len(confirmed),
            "macro_f1_per_seed": [r["macro_f1"] for r in reference],
            "macro_f1_mean": reference_mean,
            "note": "re-measured in this session through this same code path",
        },
        "draws": draws,
        "pool_size": len(pool),
        "null_distribution": {
            "n_draws": len(values), "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "min": float(values.min()), "max": float(values.max()),
            "percentiles": {p: float(np.percentile(values, p)) for p in (2.5, 25, 50, 75, 97.5)},
        },
        "verdict": {
            "draws_at_or_above_reference": at_or_above,
            "reference_percentile": float((values < reference_mean).mean() * 100),
            "empirical_p_add_one": (at_or_above + 1) / (len(values) + 1),
            "confirmed_beats_null": bool(at_or_above < len(values) / 2),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
