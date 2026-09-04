"""Monte Carlo dropout inference without changing the scGPT adapter contract."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .scgpt_adapter import InferenceLayout, ScGPTAdapter, elapsed_seconds


@dataclass(frozen=True)
class MCDropoutResult:
    mean: NDArray[np.float32]
    variance: NDArray[np.float32]
    pass_times: tuple[float, ...]
    single_pass_seconds: float
    gene_names: tuple[str, ...] | None = None
    samples: NDArray[np.float32] | None = None

    @property
    def compute_multiplier(self) -> float:
        total = sum(self.pass_times)
        return total / self.single_pass_seconds if self.single_pass_seconds else float("nan")

    def per_gene(self) -> dict[str, dict[str, float]]:
        """Return mean/variance keyed by gene for gene-level model outputs."""
        if self.gene_names is None:
            raise ValueError("gene_names are required for per-gene output")
        if self.mean.ndim == 1:
            gene_mean, gene_variance = self.mean, self.variance
        elif self.mean.ndim == 2:
            gene_mean, gene_variance = self.mean.mean(axis=0), self.variance.mean(axis=0)
        else:
            raise ValueError("model output must be one- or two-dimensional")
        if len(self.gene_names) != gene_mean.shape[0]:
            raise ValueError("gene_names must match the model-output gene dimension")
        return {
            gene: {"mean": float(mean), "variance": float(variance)}
            for gene, mean, variance in zip(self.gene_names, gene_mean, gene_variance)
        }


def _dropout_modules(model: Any) -> list[tuple[Any, bool]]:
    modules = getattr(model, "modules", None)
    if not callable(modules):
        # Production adapters wrap the torch module in OfficialScGPTRunner.
        modules = getattr(getattr(model, "model", None), "modules", None)
    if not callable(modules):
        return []
    found: list[tuple[Any, bool]] = []
    for module in modules():
        name = type(module).__name__.lower()
        # nn.MultiheadAttention stores attention-probability dropout as a
        # scalar and consults its own ``training`` flag; it has no Dropout child
        # for the generic branch below to discover.
        is_stochastic = (
            "dropout" in name or "multiheadattention" in name or "flashmha" in name
        )
        if is_stochastic and hasattr(module, "training"):
            found.append((module, bool(module.training)))
            if hasattr(module, "train"):
                module.train(True)
    return found


def infer_mc_dropout(
    adapter: ScGPTAdapter,
    prepared: Any,
    *,
    n_passes: int = 20,
    batch_size: int = 32,
    precision: str = "float32",
    gene_names: tuple[str, ...] | None = None,
    common_random_seed: int | None = None,
    layout: InferenceLayout | None = None,
    return_samples: bool = True,
    pass_group_size: int = 1,
) -> MCDropoutResult:
    """Run ``n_passes`` stochastic forward passes and summarise them.

    ``common_random_seed`` and the frozen layout make paired baseline/masked
    calls consume identical random streams. Production runners may group a few
    independent replicas into one larger forward pass; this changes only how
    independent Bernoulli masks are scheduled, not the MC estimator.
    """
    if n_passes < 2:
        raise ValueError("n_passes must be at least 2")
    if pass_group_size < 1:
        raise ValueError("pass_group_size must be positive")
    outputs: list[NDArray[np.float32]] = []
    running_mean: NDArray[np.float64] | None = None
    running_m2: NDArray[np.float64] | None = None
    timings: list[float] = []
    single: float | None = None
    cached = adapter.cache_inputs(prepared, batch_size, layout=layout)

    sample_count = 0

    def synchronize() -> None:
        if str(adapter.device).startswith("cuda"):
            import torch

            # Simulation tests intentionally exercise the CUDA control flow
            # with a CPU-only torch build and a fake runner.
            if torch.version.cuda is not None and torch.cuda.is_available():
                torch.cuda.synchronize()

    def record(value: NDArray[np.float32], duration: float) -> None:
        nonlocal running_mean, running_m2, single, sample_count
        sample_count += 1
        if return_samples:
            outputs.append(value)
        else:
            sample = np.asarray(value, dtype=np.float64)
            if running_mean is None:
                running_mean = sample.copy()
                running_m2 = np.zeros(sample.shape, dtype=np.float64)
            else:
                assert running_m2 is not None
                delta = sample - running_mean
                running_mean += delta / sample_count
                running_m2 += delta * (sample - running_mean)
        timings.append(duration)
        if single is None:
            single = duration

    repeat_batch = getattr(adapter.model, "repeat_prepared_batch", None)
    infer_prepared = getattr(adapter.model, "infer_prepared_batch", None)
    vectorized = (
        pass_group_size > 1
        and cached.model_prepared
        and callable(repeat_batch)
        and callable(infer_prepared)
    )
    if vectorized:
        import torch

        assert callable(repeat_batch) and callable(infer_prepared)
        for group_start in range(0, n_passes, pass_group_size):
            repeats = min(pass_group_size, n_passes - group_start)
            if common_random_seed is not None:
                torch.manual_seed(common_random_seed + group_start)
            changed = _dropout_modules(adapter.model)
            group_output: NDArray[np.float32] | None = None
            synchronize()
            start = time.perf_counter()
            try:
                for batch in cached.batches:
                    expanded = repeat_batch(batch.payload, repeats)
                    result = infer_prepared(expanded, precision=precision)
                    embedding = result.get("cell_emb") if isinstance(result, dict) else result
                    array = np.asarray(embedding, dtype=np.float32)
                    expected_rows = repeats * len(batch.indices)
                    if array.shape[0] != expected_rows:
                        raise ValueError("Vectorized MC output has the wrong row count")
                    reshaped = array.reshape(repeats, len(batch.indices), *array.shape[1:])
                    if group_output is None:
                        group_output = np.empty(
                            (repeats, cached.rows, *array.shape[1:]), dtype=np.float32
                        )
                    group_output[:, batch.indices] = reshaped
                synchronize()
            finally:
                for module, training in changed:
                    if hasattr(module, "train"):
                        module.train(training)
            duration = elapsed_seconds(start, time.perf_counter())
            assert group_output is not None
            virtual_duration = duration / repeats
            for value in group_output:
                record(value, virtual_duration)
    else:
        for index in range(n_passes):
            if common_random_seed is not None:
                import torch

                torch.manual_seed(common_random_seed + index)
            changed = _dropout_modules(adapter.model)
            synchronize()
            start = time.perf_counter()
            try:
                value = adapter.infer_cached(cached, precision=precision)
                synchronize()
            finally:
                for module, training in changed:
                    if hasattr(module, "train"):
                        module.train(training)
            duration = elapsed_seconds(start, time.perf_counter())
            record(value, duration)
    assert single is not None
    if return_samples:
        stacked = np.stack(outputs, axis=0)
        mean = np.asarray(stacked.mean(axis=0), dtype=np.float32)
        variance = np.asarray(stacked.var(axis=0), dtype=np.float32)
        samples: NDArray[np.float32] | None = np.asarray(stacked, dtype=np.float32)
    else:
        assert running_mean is not None and running_m2 is not None
        mean = np.asarray(running_mean, dtype=np.float32)
        variance = np.asarray(running_m2 / n_passes, dtype=np.float32)
        samples = None
    if gene_names is not None:
        if mean.ndim not in {1, 2} or len(gene_names) != mean.shape[-1]:
            raise ValueError("gene_names must match the final model-output dimension")
    return MCDropoutResult(
        mean=mean,
        variance=variance,
        pass_times=tuple(timings),
        single_pass_seconds=single,
        gene_names=gene_names,
        samples=samples,
    )


def multiplier_from_timings(
    single_pass_seconds: float, n_passes: int, total_seconds: float
) -> float:
    if single_pass_seconds <= 0 or n_passes < 1 or total_seconds < 0:
        raise ValueError("timings and pass count must be valid")
    return total_seconds / single_pass_seconds


def blocked_result(reason: str, *, n_passes: int, batch_size: int, device: str) -> dict[str, Any]:
    """Return a non-representative-safe artifact when real MC inference is unavailable."""
    return {
        "status": "blocked",
        "reason": reason,
        "timing": {
            "single_pass_seconds": None,
            "total_seconds": None,
            "compute_multiplier": None,
            "representative": False,
        },
        "model": {"n_passes": n_passes, "batch_size": batch_size, "device": device},
    }
