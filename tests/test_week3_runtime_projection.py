from __future__ import annotations

import numpy as np

from scripts.project_week3_runtime import arm_workload, padded_rows


def test_padded_rows_counts_real_batch_slots_and_skips_unexpressed_genes() -> None:
    values = padded_rows(np.asarray([0, 1, 64, 65, 129]), 64)
    assert values.tolist() == [0, 64, 64, 128, 192]


def test_mc_workload_counts_paired_baseline_and_mask_passes() -> None:
    result = arm_workload(
        n_cells=100,
        affected_cells=np.asarray([0, 1, 65]),
        batch_size=64,
        mc_passes=20,
        mc_dropout=True,
    )
    assert result["embedding_cell_slots"] == 128 * 20
    assert result["ranking_cell_slots"] == (0 + 64 + 128) * 40
    assert result["ranking_passes_per_gene"] == 40


def test_non_mc_workload_uses_one_masked_pass() -> None:
    result = arm_workload(
        n_cells=100,
        affected_cells=np.asarray([1, 65]),
        batch_size=64,
        mc_passes=20,
        mc_dropout=False,
    )
    assert result["embedding_cell_slots"] == 128
    assert result["ranking_cell_slots"] == 192
    assert result["ranking_passes_per_gene"] == 1
