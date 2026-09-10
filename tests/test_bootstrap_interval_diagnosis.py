from __future__ import annotations

import json
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]
import pytest

from scripts.diagnose_bootstrap_interval import _predictions, sweep


STATES = ("AC", "MES", "NPC", "OPC")


def _frame(patients: int, *, wrong_patient: str | None = None) -> pd.DataFrame:
    rows = []
    for index in range(patients):
        patient = f"p{index}"
        for state in STATES:
            probabilities = {f"probability_{label}": 0.0 for label in STATES}
            probabilities[f"probability_{state}"] = 1.0
            rows.append(
                {
                    "patient_id": patient,
                    "split": "test",
                    "true_state": state,
                    "predicted_state": "AC" if patient == wrong_patient else state,
                    **probabilities,
                }
            )
    return pd.DataFrame(rows)


def test_sweep_flags_only_the_single_patient_step_as_degenerate() -> None:
    rows = sweep(_frame(4, wrong_patient="p1"), metric="macro_f1", replicates=60, seed=5)
    assert [row["patients"] for row in rows] == [1, 2, 3, 4]
    assert rows[0]["interval_degenerate"] is True
    assert rows[0]["ci_width"] == 0.0
    assert any(row["ci_width"] and row["ci_width"] > 0 for row in rows[1:])


def test_sweep_grows_the_cell_count_monotonically() -> None:
    rows = sweep(_frame(5), metric="macro_f1", replicates=20, seed=1)
    counts = [row["cells"] for row in rows]
    assert counts == sorted(counts)
    assert counts[-1] == 20


def test_reader_keeps_only_the_requested_split(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    frame = _frame(2)
    frame.loc[frame["patient_id"] == "p0", "split"] = "train"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in frame.to_dict("records")), encoding="utf-8"
    )
    kept = _predictions(path, "test")
    assert set(kept["patient_id"]) == {"p1"}


def test_reader_refuses_a_split_with_no_rows(tmp_path: Path) -> None:
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in _frame(1).to_dict("records")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="No validation rows"):
        _predictions(path, "validation")
