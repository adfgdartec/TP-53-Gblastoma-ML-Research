"""Compute rehearsal: reproduce every Week 3 blocker on CPU before a full run.

These tests do not mock the pipeline. They run the real ``run_internal_cohort``
against the real ``OfficialScGPTRunner`` preprocessing (rank-binning and
per-cell truncation) on a real subsample of the Neftel cohort. Only two things
are substituted: the 1.4GB scGPT transformer becomes a small one, and the CUDA
gate is opened so the CPU can stand in for the A100.

Build the sample environment first::

    PYTHONPATH=src python3 scripts/simulate_week3_environment.py

What each test pins down is written on the test, but the headline is: we can
answer "will the A100 finish this from a checkpoint?" without an A100.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from experiments.week3 import Ablation, ablation_matrix, run_matrix, validator_audit
from models import scgpt_internal
from models.mc_dropout import infer_mc_dropout
from models.scgpt_adapter import (
    InferenceBatchLayout,
    InferenceLayout,
    PreparedInputs,
    ScGPTAdapter,
)
from models.scgpt_internal import run_internal_cohort
from models.scgpt_loader import OfficialScGPTRunner

SIMULATION = Path("data/simulation/week3")
TOKEN_LENGTH = 48
EMBED_DIM = 24


pytestmark = pytest.mark.skipif(
    not (SIMULATION / "sample_cohort.h5ad").is_file(),
    reason="Run scripts/simulate_week3_environment.py to build the sample environment",
)


class _TinyScGPT(torch.nn.Module):
    """A scGPT-shaped stand-in: same call contract, same dropout surface.

    MC dropout finds its modules by class name, and the ranking loop only ever
    reads ``cell_emb``. That is the whole contract, so a faithful stand-in needs
    an embedding table, a value projection, a real ``Dropout``, and padding-aware
    pooling -- not a transformer stack.
    """

    def __init__(self, n_tokens: int, dim: int = EMBED_DIM) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.token_embedding = torch.nn.Embedding(n_tokens, dim)
        self.value_projection = torch.nn.Linear(1, dim)
        self.dropout = torch.nn.Dropout(0.1)
        self.output = torch.nn.Linear(dim, dim)
        self.eval()

    def forward(
        self,
        src: torch.Tensor,
        expression: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        hidden = self.token_embedding(src) + self.value_projection(expression.unsqueeze(-1))
        hidden = self.dropout(hidden)
        if src_key_padding_mask is not None:
            keep = (~src_key_padding_mask).to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)
        return {"cell_emb": self.output(pooled)}


@pytest.fixture(scope="session")
def environment() -> dict[str, Any]:
    """Materialise vocabulary and checkpoint stand-ins next to the sample data."""
    import anndata as ad

    data = ad.read_h5ad(SIMULATION / "sample_cohort.h5ad", backed="r")
    genes = [str(gene).upper() for gene in data.var_names]
    vocabulary = {"<pad>": 0, "<cls>": 1, "<eoc>": 2}
    for offset, gene in enumerate(genes):
        vocabulary[gene] = offset + 3
    vocabulary_path = SIMULATION / "sample_vocab.json"
    vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")
    checkpoint_path = SIMULATION / "sample_checkpoint.pt"
    checkpoint_path.write_bytes(b"week3-simulation-checkpoint")
    return {
        "vocabulary": vocabulary,
        "vocabulary_path": vocabulary_path,
        "checkpoint_path": checkpoint_path,
        "genes": genes,
    }


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch, environment: dict[str, Any]) -> None:
    """Open the CUDA gate and swap in the small model, nothing else."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)

    def loader(
        checkpoint: Path, vocabulary_path: Path, device: str, config: dict[str, Any]
    ) -> OfficialScGPTRunner:
        vocabulary = environment["vocabulary"]
        return OfficialScGPTRunner(
            _TinyScGPT(len(vocabulary) + 1),
            device="cpu",
            cls_id=vocabulary["<cls>"],
            pad_id=vocabulary["<pad>"],
            pad_value=0.0,
            token_length=int(config.get("token_length", TOKEN_LENGTH)),
            n_input_bins=int(config.get("n_input_bins", 51)),
            value_transform=str(config.get("value_transform", "rank_bin")),
        )

    monkeypatch.setattr(scgpt_internal, "load_official_scgpt", loader)


def _config(environment: dict[str, Any], outcomes: str, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "cell_data_path": str(SIMULATION / "sample_cohort.h5ad"),
        "split_file": str(SIMULATION / "sample_splits.json"),
        "patient_id_column": "Sample",
        "gene_id_column": "var_names",
        "state_key": "derived_state",
        "gene_id_type": "HGNC",
        "fold": 0,
        "target_states": ["AC", "MES", "NPC", "OPC"],
        "requested_device": "cuda",
        "checkpoint_path": str(environment["checkpoint_path"]),
        "vocabulary_path": str(environment["vocabulary_path"]),
        "candidate_genes_path": str(SIMULATION / "sample_candidates.jsonl"),
        "validator_outcomes_path": str(SIMULATION / outcomes),
        "grn_train_prior_path": str(SIMULATION / "sample_grn_prior.csv"),
        "minimum_confirmed_genes": 20,
        "seeds": [17, 42, 101],
        "batch_size": 32,
        "token_length": TOKEN_LENGTH,
        "precision": "float32",
        "value_transform": "rank_bin",
        "n_input_bins": 51,
        "mc_dropout_passes": 20,
        "candidate_limit": 8,
        "week2_timing_path": str(SIMULATION / "missing_timing.json"),
        "estimated_rank_genes": 85,
    }
    config.update(overrides)
    return config


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


# --------------------------------------------------------------------------
# Blocker 1: the validator confirms nothing, so nine of twelve arms cannot run
# --------------------------------------------------------------------------


def test_validator_on_arms_reproduce_the_evidence_block(
    gpu: None, environment: dict[str, Any], tmp_path: Path
) -> None:
    """The real A100 failure, reproduced exactly: 0 confirmed against a floor of 20."""
    config = _config(environment, "outcomes_blocked.jsonl", _run_dir=str(tmp_path / "blocked"))
    with pytest.raises(ValueError) as excinfo:
        run_internal_cohort(config, Ablation("all_on", True, True, True), 17, "scGPT")
    message = str(excinfo.value)
    assert "validator-on ablation is evidence-blocked" in message
    assert "retained 0 confirmed candidate genes but requires at least 20" in message


def test_internal_cohort_runs_on_explicit_cpu_fallback(
    gpu: None,
    environment: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The production entrypoint accepts CPU without opening the CUDA gate."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _config(
        environment,
        "outcomes_blocked.jsonl",
        requested_device="cpu",
        cpu_threads=1,
        candidate_limit=1,
        target_states=["MES"],
        _run_dir=str(tmp_path / "cpu"),
    )
    result = run_internal_cohort(
        config,
        Ablation("cpu_smoke", validator=False, grn=False, mc_dropout=False),
        17,
        "scGPT",
    )
    assert result["n_final_mask_genes"] == 1
    assert result["n_ranked_genes"] == 1
    assert (tmp_path / "cpu" / "checkpoint_status.json").is_file()


def test_validator_audit_matches_the_real_handoff_shape(environment: dict[str, Any]) -> None:
    """Every candidate lands in abstain or data_deficient, exactly as on the A100."""
    audit = validator_audit(_config(environment, "outcomes_blocked.jsonl"))
    assert audit["status"] == "complete"
    assert audit["confirmed_gene_count"] == 0
    assert audit["evidence_ready"] is False
    buckets = audit["bucket_counts"]
    assert buckets["destabilizing_driver"] == buckets["functional_driver"] == 0
    assert buckets["abstain"] + buckets["data_deficient"] == audit["candidate_rows"]
    assert audit["evidence_blockers"] == ["Only 0 confirmed genes; at least 20 are required"]


def test_confirmed_evidence_unblocks_the_validator_on_arms(
    gpu: None, environment: dict[str, Any], tmp_path: Path
) -> None:
    """With >=20 confirmed genes the same arm runs -- evidence is the only blocker.

    This is the rehearsal for the 49 missense genes: supply real evidence and
    the nine blocked arms start, without any other change.
    """
    config = _config(
        environment,
        "outcomes_confirmed.jsonl",
        candidate_limit=None,
        _run_dir=str(tmp_path / "confirmed"),
    )
    result = run_internal_cohort(config, Ablation("all_on", True, True, True), 17, "scGPT")
    assert result["n_final_mask_genes"] >= 20
    assert result["n_ranked_genes"] == result["n_final_mask_genes"] * 4
    status = json.loads((tmp_path / "confirmed" / "checkpoint_status.json").read_text())
    assert status["status"] == "completed"


def test_validator_on_ranks_far_fewer_genes_than_validator_off(
    gpu: None, environment: dict[str, Any], tmp_path: Path
) -> None:
    """The compute asymmetry that reshapes the budget.

    Validator-ON arms mask only confirmed genes; validator-OFF masks the whole
    candidate universe. The blocked arms are the cheap ones.
    """
    on = run_internal_cohort(
        _config(
            environment,
            "outcomes_confirmed.jsonl",
            candidate_limit=None,
            _run_dir=str(tmp_path / "on"),
        ),
        Ablation("all_on", True, True, True),
        17,
        "scGPT",
    )
    off = run_internal_cohort(
        _config(
            environment,
            "outcomes_confirmed.jsonl",
            candidate_limit=None,
            _run_dir=str(tmp_path / "off"),
        ),
        Ablation("validator_off", False, True, True),
        17,
        "scGPT",
    )
    assert off["n_final_mask_genes"] > on["n_final_mask_genes"]


# --------------------------------------------------------------------------
# Blocker 2: can the A100 finish from a checkpoint after it dies?
# --------------------------------------------------------------------------


def test_interrupted_run_resumes_and_completes_every_gene(
    gpu: None, environment: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill the run mid-ranking, restart it, and require a complete result.

    This is the question the 44-hour deadline actually poses.
    """
    run_dir = tmp_path / "resume"
    config = _config(environment, "outcomes_blocked.jsonl", _run_dir=str(run_dir))
    ablation = Ablation("validator_off", False, True, True)

    real_infer = scgpt_internal._infer
    calls = {"n": 0}

    def failing(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        # One call builds the unmasked embedding; the rest are per-gene masks.
        if calls["n"] > 4:
            raise RuntimeError("simulated A100 shutdown")
        return real_infer(*args, **kwargs)

    monkeypatch.setattr(scgpt_internal, "_infer", failing)
    with pytest.raises(RuntimeError, match="simulated A100 shutdown"):
        run_internal_cohort(config, ablation, 17, "scGPT")

    interrupted = json.loads((run_dir / "checkpoint_status.json").read_text())
    assert interrupted["status"] == "running"
    assert 0 < interrupted["completed_genes"] < 8

    monkeypatch.setattr(scgpt_internal, "_infer", real_infer)
    result = run_internal_cohort(config, ablation, 17, "scGPT")

    final = json.loads((run_dir / "checkpoint_status.json").read_text())
    assert final["status"] == "completed"
    assert final["completed_genes"] == 8
    assert final["completed_ranking_rows"] == 32
    assert result["n_ranked_genes"] == 32

    rows = _rows(run_dir / "ranking_checkpoint.jsonl")
    keys = [(row["gene"], row["state"]) for row in rows]
    assert len(keys) == len(set(keys)), "resume must not duplicate finished genes"


def test_resume_does_not_recompute_finished_genes(
    gpu: None, environment: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Work already paid for is not paid for twice, and its scores are preserved."""
    run_dir = tmp_path / "skip"
    config = _config(environment, "outcomes_blocked.jsonl", _run_dir=str(run_dir))
    ablation = Ablation("validator_off", False, True, True)

    real_infer = scgpt_internal._infer
    calls = {"n": 0}

    def failing(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 4:
            raise RuntimeError("simulated A100 shutdown")
        return real_infer(*args, **kwargs)

    monkeypatch.setattr(scgpt_internal, "_infer", failing)
    with pytest.raises(RuntimeError):
        run_internal_cohort(config, ablation, 17, "scGPT")
    before = {
        (r["gene"], r["state"]): r["score"] for r in _rows(run_dir / "ranking_checkpoint.jsonl")
    }

    counter = {"n": 0}

    def counting(*args: Any, **kwargs: Any) -> Any:
        counter["n"] += 1
        return real_infer(*args, **kwargs)

    monkeypatch.setattr(scgpt_internal, "_infer", counting)
    run_internal_cohort(config, ablation, 17, "scGPT")

    after = {
        (r["gene"], r["state"]): r["score"] for r in _rows(run_dir / "ranking_checkpoint.jsonl")
    }
    finished_genes = len({gene for gene, _ in before})
    assert finished_genes > 0

    # Compare against a run that starts cold: the resume must do strictly less
    # inference. An exact count is not asserted because a gene expressed in no
    # training cell costs no inference at all.
    fresh = {"n": 0}

    def fresh_counting(*args: Any, **kwargs: Any) -> Any:
        fresh["n"] += 1
        return real_infer(*args, **kwargs)

    monkeypatch.setattr(scgpt_internal, "_infer", fresh_counting)
    run_internal_cohort(
        _config(environment, "outcomes_blocked.jsonl", _run_dir=str(tmp_path / "cold")),
        ablation,
        17,
        "scGPT",
    )
    assert 0 < counter["n"] < fresh["n"], "resume did not save inference work"
    for key, score in before.items():
        assert after[key] == score, "a finished gene's score changed on resume"


def test_resume_is_bitwise_reproducible(
    gpu: None, environment: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted run must produce the same numbers as an unbroken one.

    Before common random numbers this failed: dropout was drawn from the global
    stream, so a resumed run -- which skips the inference calls it already made
    -- sat at a different stream position and produced different scores for
    every gene after the break. Seeding by (seed, gene, pass) removes the
    dependence on loop position. This matters because the A100 restarts, so
    every real run is an interrupted run.
    """
    ablation = Ablation("validator_off", False, True, True)

    uninterrupted = tmp_path / "clean"
    run_internal_cohort(
        _config(environment, "outcomes_blocked.jsonl", _run_dir=str(uninterrupted)),
        ablation,
        17,
        "scGPT",
    )
    reference = {
        (r["gene"], r["state"]): r["score"]
        for r in _rows(uninterrupted / "ranking_checkpoint.jsonl")
    }

    broken = tmp_path / "broken"
    config = _config(environment, "outcomes_blocked.jsonl", _run_dir=str(broken))
    real_infer = scgpt_internal._infer
    calls = {"n": 0}

    def failing(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 4:
            raise RuntimeError("simulated A100 shutdown")
        return real_infer(*args, **kwargs)

    monkeypatch.setattr(scgpt_internal, "_infer", failing)
    with pytest.raises(RuntimeError):
        run_internal_cohort(config, ablation, 17, "scGPT")
    monkeypatch.setattr(scgpt_internal, "_infer", real_infer)
    run_internal_cohort(config, ablation, 17, "scGPT")

    resumed = {
        (r["gene"], r["state"]): r["score"] for r in _rows(broken / "ranking_checkpoint.jsonl")
    }
    assert set(resumed) == set(reference)
    differing = {
        key: (reference[key], resumed[key]) for key in reference if resumed[key] != reference[key]
    }
    assert not differing, (
        f"resume changed {len(differing)} scores, e.g. {list(differing.items())[:3]}"
    )


def test_changed_settings_refuse_to_resume(
    gpu: None, environment: dict[str, Any], tmp_path: Path
) -> None:
    """Config drift must abort, not silently blend two experiments."""
    run_dir = tmp_path / "drift"
    ablation = Ablation("validator_off", False, True, True)
    run_internal_cohort(
        _config(environment, "outcomes_blocked.jsonl", _run_dir=str(run_dir)), ablation, 17, "scGPT"
    )
    with pytest.raises(ValueError, match="Checkpoint settings changed"):
        run_internal_cohort(
            _config(environment, "outcomes_blocked.jsonl", _run_dir=str(run_dir), batch_size=16),
            ablation,
            17,
            "scGPT",
        )


def test_legacy_fingerprint_is_rejected_even_if_allowlisted(
    gpu: None, environment: dict[str, Any], tmp_path: Path
) -> None:
    """Old scoring rows must never be relabeled as the optimized estimator."""
    run_dir = tmp_path / "legacy"
    ablation = Ablation("validator_off", False, True, True)
    run_internal_cohort(
        _config(environment, "outcomes_blocked.jsonl", _run_dir=str(run_dir)), ablation, 17, "scGPT"
    )
    status_path = run_dir / "checkpoint_status.json"
    original = json.loads(status_path.read_text())["resume_fingerprint"]
    status = json.loads(status_path.read_text())
    status["resume_fingerprint"] = "0" * 64
    status_path.write_text(json.dumps(status), encoding="utf-8")

    with pytest.raises(ValueError, match="Checkpoint settings changed"):
        run_internal_cohort(
            _config(environment, "outcomes_blocked.jsonl", _run_dir=str(run_dir)),
            ablation,
            17,
            "scGPT",
        )
    with pytest.raises(ValueError, match="Checkpoint settings changed"):
        run_internal_cohort(
            _config(
                environment,
                "outcomes_blocked.jsonl",
                _run_dir=str(run_dir),
                accepted_legacy_resume_fingerprints=["0" * 64],
            ),
            ablation,
            17,
            "scGPT",
        )
    assert original != "0" * 64


def test_real_a100_checkpoint_is_still_resumable(environment: dict[str, Any]) -> None:
    """The 95 genes on disk are intact and self-consistent, not a corrupt tail."""
    root = Path(
        "checkpoint_backups/week3-a100-20260827T201330Z/week3_experiments"
        "/week3-scgpt-seed17-validator_off"
    )
    if not (root / "checkpoint_status.json").is_file():
        pytest.skip("A100 checkpoint backup is not present")
    status = json.loads((root / "checkpoint_status.json").read_text())
    rows = _rows(root / "ranking_checkpoint.jsonl")
    states = {row["state"] for row in rows}
    genes = {row["gene"] for row in rows}
    assert len(rows) == status["completed_ranking_rows"] == len(genes) * len(states)
    assert len(genes) == status["completed_genes"]
    assert len(states) == status["target_state_count"]
    # Every gene is complete across all states, so resume starts on a clean edge.
    for gene in genes:
        assert {row["state"] for row in rows if row["gene"] == gene} == states
    keys = [(row["gene"], row["state"]) for row in rows]
    assert len(keys) == len(set(keys))
    assert status["completed_genes"] < status["total_genes"]


# --------------------------------------------------------------------------
# Blocker 3: is the score measuring the mask, or measuring dropout noise?
# --------------------------------------------------------------------------


def test_masking_an_unexpressed_gene_is_a_token_level_no_op(
    gpu: None, environment: dict[str, Any]
) -> None:
    """The premise behind the 4.33x: unexpressed genes are never even tokenised.

    ``_truncate_and_pad`` selects only genes with raw value > 0, so zeroing a
    gene a cell does not express leaves the model input byte-identical.
    """
    from models.scgpt_loader import _truncate_and_pad

    values = np.zeros((3, 6), dtype=np.float32)
    values[:, 0] = 5.0
    values[:, 2] = 2.0
    masked = values.copy()
    masked[:, 4] = 0.0  # column 4 is already zero everywhere

    token_ids = np.broadcast_to(np.arange(3, 9, dtype=np.int64), values.shape)
    baseline = _truncate_and_pad(
        token_ids, values, values, token_length=8, cls_id=1, pad_id=0, pad_value=0.0
    )
    after = _truncate_and_pad(
        token_ids, masked, masked, token_length=8, cls_id=1, pad_id=0, pad_value=0.0
    )
    assert np.array_equal(baseline[0], after[0])
    assert np.array_equal(baseline[1], after[1])


def test_common_random_numbers_zero_the_no_op_delta(gpu: None, environment: dict[str, Any]) -> None:
    """Today the delta on an unexpressed gene is noise; under CRN it is zero.

    This is the load-bearing test for adopting common random numbers: it is
    what makes skipping unexpressed cells exact rather than approximate.
    """
    vocabulary = environment["vocabulary"]
    runner = OfficialScGPTRunner(
        _TinyScGPT(len(vocabulary) + 1),
        device="cpu",
        cls_id=vocabulary["<cls>"],
        pad_id=vocabulary["<pad>"],
        pad_value=0.0,
        token_length=8,
        n_input_bins=51,
        value_transform="rank_bin",
    )
    adapter = ScGPTAdapter(
        runner, vocabulary, environment["checkpoint_path"], environment["vocabulary_path"]
    )
    values = np.zeros((4, 6), dtype=np.float32)
    values[:, 0] = 3.0
    values[:, 1] = 1.0
    masked = values.copy()
    masked[:, 5] = 0.0  # already zero: a genuine no-op
    assert np.array_equal(values, masked)

    tokens = np.arange(3, 9, dtype=np.int64)
    prepared = PreparedInputs(values, tokens, None)
    masked_prepared = PreparedInputs(masked, tokens, None)

    torch.manual_seed(11)
    baseline = infer_mc_dropout(adapter, prepared, n_passes=20, batch_size=4)
    as_today = infer_mc_dropout(adapter, masked_prepared, n_passes=20, batch_size=4)
    torch.manual_seed(11)
    under_crn = infer_mc_dropout(adapter, masked_prepared, n_passes=20, batch_size=4)

    assert np.abs(baseline.samples - as_today.samples).max() > 0.0
    assert np.abs(baseline.samples - under_crn.samples).max() == 0.0


def test_length_bucketed_cached_inference_matches_fixed_padding_and_row_order(
    gpu: None, environment: dict[str, Any]
) -> None:
    """Removing trailing pads is exact and sorting never changes output order."""
    vocabulary = environment["vocabulary"]
    runner = OfficialScGPTRunner(
        _TinyScGPT(len(vocabulary) + 1),
        device="cpu",
        cls_id=vocabulary["<cls>"],
        pad_id=vocabulary["<pad>"],
        pad_value=0.0,
        token_length=8,
        n_input_bins=51,
        value_transform="rank_bin",
    )
    adapter = ScGPTAdapter(
        runner, vocabulary, environment["checkpoint_path"], environment["vocabulary_path"]
    )
    values = np.asarray(
        [
            [3, 0, 0, 0, 0, 0],
            [3, 2, 1, 0, 0, 0],
            [3, 2, 1, 4, 5, 0],
            [3, 2, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    prepared = PreparedInputs(values, np.arange(3, 9, dtype=np.int64), None)
    fixed = InferenceLayout(
        rows=4,
        batch_size=2,
        batches=(
            InferenceBatchLayout(np.asarray([0, 1]), 8),
            InferenceBatchLayout(np.asarray([2, 3]), 8),
        ),
    )
    expected = adapter.infer(prepared, 2, layout=fixed)
    optimized = adapter.infer(prepared, 2)
    assert np.allclose(optimized, expected, rtol=1e-6, atol=1e-6)


def test_vectorized_mc_replicas_preserve_crn_and_are_reproducible(
    gpu: None, environment: dict[str, Any]
) -> None:
    """Grouped replicas remain independent while paired no-op calls cancel exactly."""
    vocabulary = environment["vocabulary"]
    runner = OfficialScGPTRunner(
        _TinyScGPT(len(vocabulary) + 1),
        device="cpu",
        cls_id=vocabulary["<cls>"],
        pad_id=vocabulary["<pad>"],
        pad_value=0.0,
        token_length=8,
        n_input_bins=51,
        value_transform="rank_bin",
    )
    adapter = ScGPTAdapter(
        runner, vocabulary, environment["checkpoint_path"], environment["vocabulary_path"]
    )
    values = np.ones((6, 6), dtype=np.float32)
    prepared = PreparedInputs(values, np.arange(3, 9, dtype=np.int64), None)
    first = infer_mc_dropout(
        adapter,
        prepared,
        n_passes=20,
        batch_size=3,
        common_random_seed=123,
        pass_group_size=4,
    )
    second = infer_mc_dropout(
        adapter,
        prepared,
        n_passes=20,
        batch_size=3,
        common_random_seed=123,
        pass_group_size=4,
    )
    assert first.samples is not None and second.samples is not None
    assert np.array_equal(first.samples, second.samples)
    assert float(first.variance.max()) > 0.0


def test_near_silent_genes_no_longer_score_like_expressed_genes(
    gpu: None, environment: dict[str, Any], tmp_path: Path
) -> None:
    """The negative control that would have caught the noise-dominated ranking.

    A gene expressed in almost no training cell has almost nothing to say: for
    nearly every cell its mask is a no-op, so its score must be near zero. On
    the pre-CRN estimator this control failed -- near-silent genes scored 0.95x
    what well-expressed genes scored on the sample, and 1.01x on the real
    95-gene A100 checkpoint. Under common random numbers the dropout term
    cancels and the separation appears.
    """
    import anndata as ad

    config = _config(
        environment,
        "outcomes_blocked.jsonl",
        candidate_limit=None,
        _run_dir=str(tmp_path / "control"),
    )
    result = run_internal_cohort(config, Ablation("validator_off", False, True, True), 17, "scGPT")

    data = ad.read_h5ad(SIMULATION / "sample_cohort.h5ad")
    splits = json.loads((SIMULATION / "sample_splits.json").read_text())
    patients = data.obs["Sample"].astype(str).to_numpy()
    train = np.isin(patients, list(splits["train"]))
    block = data.X[train]
    block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
    fraction = {
        str(gene).upper(): float((block[:, index] != 0).mean())
        for index, gene in enumerate(data.var_names)
    }

    scores = [
        (fraction[row["gene"]], abs(float(row["score"])))
        for row in result["rankings"]
        if row["gene"] in fraction
    ]
    silent = [score for expressed, score in scores if expressed < 0.02]
    loud = [score for expressed, score in scores if expressed > 0.30]
    assert silent and loud, "sample must span the expression range"

    ratio = float(np.median(loud)) / max(float(np.median(silent)), 1e-12)
    # A ratio near 1.0 is the signature of a noise-dominated score. This is the
    # gate: if a future change reintroduces uncancelled dropout into the delta,
    # the separation collapses and this fails.
    assert ratio > 10.0, (
        f"median |score| ratio loud:silent = {ratio:.2f}x -- near-silent genes "
        "are scoring like expressed ones, so the ranking has gone back to "
        "measuring dropout noise instead of the mask"
    )


# --------------------------------------------------------------------------
# The matrix wiring the A100 command actually drives
# --------------------------------------------------------------------------


def test_run_matrix_reproduces_the_blocked_nine_of_twelve(
    gpu: None, environment: dict[str, Any], tmp_path: Path
) -> None:
    """One seed through the real entrypoint: validator_off runs, the rest block."""
    config = _config(environment, "outcomes_blocked.jsonl")
    result = run_matrix(
        config,
        run_internal_cohort,
        tmp_path / "matrix",
        selected_seeds=[17],
        selected_ablations=[value.name for value in ablation_matrix()],
    )
    assert result["status"] == "completed_with_blockers"
    assert result["completed_runs"] == 1
    assert result["blocked_runs"] == 3
    completed = [run for run in result["runs"] if run["status"] == "completed"]
    assert completed[0]["ablation"]["validator"] is False
    for run in result["runs"]:
        if run["status"] != "completed":
            assert "evidence-blocked" in run["reason"]
