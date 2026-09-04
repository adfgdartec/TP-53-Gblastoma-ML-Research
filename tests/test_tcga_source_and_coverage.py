from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from scripts.audit_mutation_join_coverage import audit
from scripts.extract_tcga_sources import extract


def test_extracts_exact_tcga_members_across_archives(tmp_path: Path) -> None:
    first = tmp_path / "one.zip"
    second = tmp_path / "two.zip"
    with zipfile.ZipFile(first, "w") as handle:
        handle.writestr("bundle/raw/tcga/data_cna.txt", "Hugo_Symbol\tp1\nTP53\t2\n")
    with zipfile.ZipFile(second, "w") as handle:
        handle.writestr("bundle/raw/tcga/data_mutations.txt", "Hugo_Symbol\nTP53\n")
    output = tmp_path / "raw"
    result = extract(tmp_path, output)
    assert result["status"] == "completed"
    assert (output / "data_cna.txt").is_file()
    assert (output / "data_mutations.txt").is_file()


def test_candidate_variant_coverage_is_explicit(tmp_path: Path) -> None:
    join = tmp_path / "join.csv"
    pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2"],
            "gene_symbol": ["TP53", "EGFR", "OTHER"],
            "alteration_type": ["missense", "amplification", "deletion"],
        }
    ).to_csv(join, index=False)
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text(
        "".join(json.dumps({"gene": gene}) + "\n" for gene in ("TP53", "EGFR", "IDH1")),
        encoding="utf-8",
    )
    result = audit(join, candidates)
    assert result["candidate_genes_with_any_variant_call"] == 2
    assert result["candidate_gene_call_coverage"] == 2 / 3
    assert result["internal_tcga_patients_in_join"] == 2
