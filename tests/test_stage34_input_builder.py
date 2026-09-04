from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_stage34_inputs_from_combined_data import _protein_evidence


def test_protein_evidence_parses_nullable_scores(tmp_path: Path) -> None:
    path = tmp_path / "protein.csv"
    path.write_text(
        "gene,mutation,plddt,esm1b,ddg,evidence_source\ntp53,R175H,92.1,-8.2,,AlphaFold DB 2025\n",
        encoding="utf-8",
    )
    rows = _protein_evidence(path)
    assert rows["TP53"]["plddt"] == 92.1
    assert rows["TP53"]["esm1b"] == -8.2
    assert rows["TP53"]["ddg"] is None


def test_protein_evidence_rejects_ambiguous_gene_variants(tmp_path: Path) -> None:
    path = tmp_path / "protein.jsonl"
    path.write_text(
        '{"gene":"TP53","mutation":"R175H","plddt":90,"esm1b":-8,"ddg":2}\n'
        '{"gene":"TP53","mutation":"R248Q","plddt":91,"esm1b":-9,"ddg":3}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="multiple rows"):
        _protein_evidence(path)


def test_protein_evidence_accepts_versioned_contract_csv(tmp_path: Path) -> None:
    path = tmp_path / "protein.csv"
    path.write_text(
        "schema_version,evidence_id,variant_id,gene,protein_accession,evidence_status,"
        "alphafold_source,alphafold_version,plddt_score,esm1b_source,esm1b_version,"
        "esm1b_score,stability_source,stability_version,delta_delta_g\n"
        "1.0.0,ev-1,TP53:R175H,TP53,P04637,complete,AlphaFold DB,2025-01,96.6,"
        "ESM-1b,650M,-10.12,FoldX,5.0,3.01\n",
        encoding="utf-8",
    )
    rows = _protein_evidence(path)
    assert rows["TP53"]["mutation"] == "TP53:R175H"
    assert rows["TP53"]["plddt"] == 96.6
    assert rows["TP53"]["esm1b"] == -10.12
    assert rows["TP53"]["ddg"] == 3.01
    assert rows["TP53"]["contract_format"] == "protein_evidence.schema.json@1.0.0"


def test_protein_evidence_rejects_synthetic_rows(tmp_path: Path) -> None:
    path = tmp_path / "protein.csv"
    path.write_text(
        "gene,mutation,plddt,esm1b,ddg,evidence_source\n"
        "TP53,R175H,92.1,-8.2,2.0,synthetic fixture\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Synthetic/example"):
        _protein_evidence(path)
