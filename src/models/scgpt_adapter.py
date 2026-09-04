"""Leakage-conscious scGPT input mapping and inference wrapper.

The adapter deliberately does not guess a gene identifier namespace. Callers
must provide the namespace used by the checkpoint vocabulary and a vocabulary
mapping with one integer token ID per gene identifier.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray


class AdapterError(ValueError):
    """Raised when model assets or input contracts are invalid."""


@dataclass(frozen=True)
class GeneMappingReport:
    """Audit trail for mapping source genes to model vocabulary tokens."""

    retained: tuple[str, ...]
    dropped: tuple[str, ...]
    duplicated: tuple[str, ...]
    unmapped: tuple[str, ...]

    @property
    def retained_count(self) -> int:
        return len(self.retained)


@dataclass(frozen=True)
class PreparedInputs:
    """Tokenized expression matrix and mapping audit for model inference."""

    values: NDArray[np.float32]
    token_ids: NDArray[np.int64]
    report: GeneMappingReport


@dataclass(frozen=True)
class InferenceBatchLayout:
    """One deterministic length-bucketed batch.

    Row indices always refer to the caller's original ``PreparedInputs`` order.
    ``token_length`` includes the CLS token.  A baseline and its masked copy can
    share the same layout so common-random-number dropout sees identical tensor
    shapes and batch boundaries.
    """

    indices: NDArray[np.int64]
    token_length: int


@dataclass(frozen=True)
class InferenceLayout:
    """Frozen batch order and sequence lengths for reproducible inference."""

    rows: int
    batch_size: int
    batches: tuple[InferenceBatchLayout, ...]


@dataclass(frozen=True)
class CachedInferenceBatch:
    """Model-prepared tensors plus their original output row indices."""

    indices: NDArray[np.int64]
    payload: Any


@dataclass(frozen=True)
class CachedInferenceInputs:
    """Inference inputs prepared once and reusable across MC passes."""

    rows: int
    layout: InferenceLayout
    batches: tuple[CachedInferenceBatch, ...]
    model_prepared: bool


class ModelProtocol(Protocol):
    """Minimum callable surface needed by the adapter."""

    def __call__(self, **kwargs: Any) -> Any: ...


class ScGPTAdapter:
    """Wrap a loaded scGPT-compatible model and checkpoint vocabulary."""

    def __init__(
        self,
        model: ModelProtocol,
        vocabulary: dict[str, int],
        checkpoint_path: Path,
        vocabulary_path: Path,
        device: str = "cpu",
    ) -> None:
        if not vocabulary:
            raise AdapterError("The model vocabulary is empty")
        if any(
            not isinstance(key, str) or not isinstance(value, int)
            for key, value in vocabulary.items()
        ):
            raise AdapterError("Vocabulary must map string gene identifiers to integer token IDs")
        self.model = model
        self.vocabulary = vocabulary
        self.checkpoint_path = checkpoint_path
        self.vocabulary_path = vocabulary_path
        self.device = device

    @staticmethod
    def file_sha256(path: Path) -> str:
        """Hash a model asset for inclusion in every inference result."""
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def map_genes(self, gene_ids: list[str]) -> tuple[NDArray[np.int64], GeneMappingReport]:
        """Map exact gene IDs, retaining first occurrences and reporting duplicates."""
        if not gene_ids:
            raise AdapterError("No input genes were supplied")
        seen: set[str] = set()
        retained: list[str] = []
        duplicated: list[str] = []
        unmapped: list[str] = []
        token_ids: list[int] = []
        for gene_id in gene_ids:
            if gene_id in seen:
                duplicated.append(gene_id)
                continue
            seen.add(gene_id)
            token_id = self.vocabulary.get(gene_id)
            if token_id is None:
                unmapped.append(gene_id)
                continue
            retained.append(gene_id)
            token_ids.append(token_id)
        report = GeneMappingReport(
            retained=tuple(retained),
            dropped=tuple(unmapped),
            duplicated=tuple(sorted(set(duplicated))),
            unmapped=tuple(unmapped),
        )
        if not token_ids:
            raise AdapterError("No genes map to the model vocabulary")
        return np.asarray(token_ids, dtype=np.int64), report

    def prepare_inputs(self, data: Any, gene_id_type: str | None) -> PreparedInputs:
        """Prepare an AnnData-like object or explicit representation.

        Required representation: ``{"X": array-like, "var_names": list[str]}``.
        ``gene_id_type`` is mandatory to prevent silent namespace selection.
        """
        if not gene_id_type:
            raise AdapterError("gene_id_type is required; identifier namespaces are never inferred")
        if isinstance(data, dict):
            if "X" not in data or "var_names" not in data:
                raise AdapterError("Intermediate representation requires X and var_names")
            matrix = np.asarray(data["X"])
            gene_ids = [str(value) for value in data["var_names"]]
        else:
            try:
                matrix = np.asarray(data.X)
                gene_ids = [str(value) for value in data.var_names]
            except AttributeError as exc:
                raise AdapterError("Input must be AnnData-like or contain X and var_names") from exc
        if matrix.ndim != 2 or matrix.shape[1] != len(gene_ids):
            raise AdapterError(
                "Expression matrix columns must match the number of gene identifiers"
            )
        token_ids, report = self.map_genes(gene_ids)
        retained_set = set(report.retained)
        retained_indices: list[int] = []
        retained_seen: set[str] = set()
        for index, gene_id in enumerate(gene_ids):
            if gene_id in retained_set and gene_id not in retained_seen:
                retained_indices.append(index)
                retained_seen.add(gene_id)
        values = matrix[:, retained_indices].astype(np.float32, copy=False)
        if values.shape[1] != len(token_ids):
            raise AdapterError("Mapped expression columns do not match unique token IDs")
        if not np.isfinite(values).all():
            raise AdapterError("Input expression matrix contains NaN or infinite values")
        return PreparedInputs(values=values, token_ids=token_ids, report=report)

    @staticmethod
    def inference_layout(prepared: PreparedInputs, batch_size: int) -> InferenceLayout:
        """Create stable length buckets without changing returned row order.

        Sorting similarly sized cells together removes trailing padding work.
        The sort is stable, and outputs are scattered back to their original
        positions.  The layout can be reused for a gene's baseline and masked
        inputs, which is required for common-random-number dropout cancellation.
        """
        if batch_size < 1:
            raise AdapterError("batch_size must be positive")
        if prepared.values.ndim != 2 or prepared.values.shape[0] < 1:
            raise AdapterError("Cannot infer on zero or malformed cells")
        lengths = np.count_nonzero(prepared.values > 0, axis=1).astype(np.int64) + 1
        order = np.argsort(lengths, kind="stable")
        batches: list[InferenceBatchLayout] = []
        for start in range(0, len(order), batch_size):
            indices = np.asarray(order[start : start + batch_size], dtype=np.int64)
            maximum = int(lengths[indices].max())
            # A small fixed multiple limits the number of CUDA kernel shapes
            # across thousands of genes while retaining almost all padding
            # savings. The model runner caps this at the checkpoint length.
            rounded = max(2, int(math.ceil(maximum / 32) * 32))
            batches.append(InferenceBatchLayout(indices=indices, token_length=rounded))
        return InferenceLayout(
            rows=prepared.values.shape[0], batch_size=batch_size, batches=tuple(batches)
        )

    def cache_inputs(
        self,
        prepared: PreparedInputs,
        batch_size: int,
        *,
        layout: InferenceLayout | None = None,
    ) -> CachedInferenceInputs:
        """Tokenize and transfer immutable inputs once for repeated inference."""
        layout = layout or self.inference_layout(prepared, batch_size)
        if layout.rows != prepared.values.shape[0] or layout.batch_size != batch_size:
            raise AdapterError("Inference layout does not match rows or batch size")
        prepare_batch = getattr(self.model, "prepare_inference_batch", None)
        model_prepared = callable(prepare_batch)
        cached: list[CachedInferenceBatch] = []
        for batch in layout.batches:
            values = np.asarray(prepared.values[batch.indices], dtype=np.float32)
            token_ids = np.broadcast_to(prepared.token_ids, values.shape)
            if model_prepared:
                assert callable(prepare_batch)
                payload = prepare_batch(
                    gene_ids=token_ids,
                    values=values,
                    token_length=batch.token_length,
                )
            else:
                payload = {"gene_ids": token_ids, "values": values}
            cached.append(CachedInferenceBatch(indices=batch.indices, payload=payload))
        return CachedInferenceInputs(
            rows=layout.rows,
            layout=layout,
            batches=tuple(cached),
            model_prepared=model_prepared,
        )

    def infer_cached(
        self, cached: CachedInferenceInputs, precision: str = "float32"
    ) -> NDArray[np.float32]:
        """Run inference from a frozen cache and restore original row order."""
        if precision not in {"float32", "float16", "bfloat16"}:
            raise AdapterError(f"Unsupported precision mode: {precision}")
        infer_prepared = getattr(self.model, "infer_prepared_batch", None)
        output: NDArray[np.float32] | None = None
        for batch in cached.batches:
            if cached.model_prepared:
                if not callable(infer_prepared):
                    raise AdapterError("Model prepared inputs but cannot infer from them")
                result = infer_prepared(batch.payload, precision=precision)
            else:
                result = self.model(**batch.payload, precision=precision)
            embedding = result.get("cell_emb") if isinstance(result, dict) else result
            array = np.asarray(cast(Any, embedding), dtype=np.float32)
            if array.shape[0] != len(batch.indices):
                raise AdapterError("Model output first dimension does not match batch size")
            if output is None:
                output = np.empty((cached.rows, *array.shape[1:]), dtype=np.float32)
            output[batch.indices] = array
        if output is None:
            raise AdapterError("Cannot infer on zero cells")
        if not np.isfinite(output).all():
            raise AdapterError("Model embeddings contain NaN or infinite values")
        return output

    def infer(
        self,
        prepared: PreparedInputs,
        batch_size: int,
        precision: str = "float32",
        *,
        layout: InferenceLayout | None = None,
    ) -> NDArray[np.float32]:
        """Run batched inference using a deterministic reusable input cache."""
        return self.infer_cached(
            self.cache_inputs(prepared, batch_size, layout=layout), precision=precision
        )

    def provenance(self) -> dict[str, str]:
        """Return immutable asset hashes for result metadata."""
        return {
            "checkpoint_sha256": self.file_sha256(self.checkpoint_path),
            "vocabulary_sha256": self.file_sha256(self.vocabulary_path),
        }


def deterministic_indices(n_cells: int, requested: int, seed: int) -> NDArray[np.int64]:
    """Select exactly ``requested`` row indices reproducibly without replacement."""
    if n_cells < requested:
        raise AdapterError(f"Need {requested} cells, but only {n_cells} are available")
    if requested < 1:
        raise AdapterError("requested cell count must be positive")
    return np.random.default_rng(seed).choice(n_cells, size=requested, replace=False)


def elapsed_seconds(start: float, end: float) -> float:
    """Validate and return a monotonic elapsed duration."""
    duration = end - start
    if not math.isfinite(duration) or duration < 0:
        raise AdapterError("Invalid wall-clock measurement")
    return duration
