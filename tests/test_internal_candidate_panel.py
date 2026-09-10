from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.build_internal_candidate_panel import REQUIRED_PANEL, build


REQUIRED = [gene for gene, _ in REQUIRED_PANEL]


def _fixture(tmp_path: Path, *, extra_genes: int = 12) -> dict[str, Path]:
    import anndata as ad
    import pandas as pd

    genes = REQUIRED + [f"GENE{index:03d}" for index in range(extra_genes)]
    rows = 12
    generator = np.random.default_rng(17)
    matrix = generator.random((rows, len(genes))).astype(np.float32)
    # Give the filler genes a strictly increasing variance so the screen's
    # ordering is predictable: GENE011 is the most variable.
    for column, name in enumerate(genes):
        if name.startswith("GENE"):
            matrix[:, column] *= 1.0 + int(name[4:])
    patients = ["P1"] * 6 + ["P2"] * 3 + ["P3"] * 3
    data = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame({"Sample": patients}, index=[f"c{index}" for index in range(rows)]),
        var=pd.DataFrame(index=genes),
    )
    source = tmp_path / "cohort.h5ad"
    data.write_h5ad(source)

    splits = tmp_path / "splits.json"
    splits.write_text(
        json.dumps({"train": ["P1"], "validation": ["P2"], "test": ["P3"]}), encoding="utf-8"
    )
    universe = tmp_path / "universe.jsonl"
    universe.write_text(
        "".join(json.dumps({"gene": gene}) + "\n" for gene in sorted(genes)), encoding="utf-8"
    )
    vocabulary = tmp_path / "vocab.json"
    vocabulary.write_text(json.dumps({gene: index for index, gene in enumerate(genes)}))
    return {"source": source, "splits": splits, "universe": universe, "vocabulary": vocabulary}


def _build(tmp_path: Path, panel_size: int, **overrides: Path) -> tuple[dict, list[dict]]:
    paths = {**_fixture(tmp_path), **overrides}
    output = tmp_path / "panel.jsonl"
    result = build(
        paths["source"],
        paths["splits"],
        paths["universe"],
        paths["vocabulary"],
        output,
        panel_size=panel_size,
        patient_id_column="Sample",
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    return result, rows


def test_panel_keeps_every_prespecified_gene_and_fills_by_variance(tmp_path: Path) -> None:
    result, rows = _build(tmp_path, panel_size=11)
    genes = [row["gene"] for row in rows]
    assert genes[: len(REQUIRED)] == REQUIRED
    assert len(genes) == 11
    # The three highest-variance fillers, most variable first.
    assert genes[len(REQUIRED) :] == ["GENE011", "GENE010", "GENE009"]
    assert result["selection_rule"].startswith("prespecified panel first")


def test_variance_is_measured_on_training_patients_only(tmp_path: Path) -> None:
    result, _ = _build(tmp_path, panel_size=9)
    assert result["training_patients"] == ["P1"]
    assert result["training_cells"] == 6


def test_panel_is_byte_identical_across_runs(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    outputs = []
    for name in ("first.jsonl", "second.jsonl"):
        target = tmp_path / name
        build(
            paths["source"],
            paths["splits"],
            paths["universe"],
            paths["vocabulary"],
            target,
            panel_size=10,
            patient_id_column="Sample",
        )
        outputs.append(target.read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1]


def test_panel_smaller_than_the_prespecified_set_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least"):
        _build(tmp_path, panel_size=len(REQUIRED) - 1)


def test_panel_larger_than_the_eligible_set_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        _build(tmp_path, panel_size=100)


def test_gene_outside_the_scgpt_vocabulary_is_never_selected(tmp_path: Path) -> None:
    vocabulary = tmp_path / "small_vocab.json"
    # Drop the most variable filler; the screen must fall through to the next.
    kept = REQUIRED + [f"GENE{index:03d}" for index in range(11)]
    vocabulary.write_text(json.dumps({gene: index for index, gene in enumerate(kept)}))
    _, rows = _build(tmp_path, panel_size=9, vocabulary=vocabulary)
    genes = [row["gene"] for row in rows]
    assert "GENE011" not in genes
    assert genes[-1] == "GENE010"


def test_missing_prespecified_gene_is_refused(tmp_path: Path) -> None:
    paths = _fixture(tmp_path)
    universe = tmp_path / "no_tp53.jsonl"
    universe.write_text(
        "\n".join(
            line
            for line in paths["universe"].read_text(encoding="utf-8").splitlines()
            if json.loads(line)["gene"] != "TP53"
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="TP53"):
        _build(tmp_path, panel_size=10, universe=universe)
