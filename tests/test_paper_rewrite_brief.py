from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.write_paper_rewrite_brief import main, num


def test_num_never_substitutes_a_zero_for_a_missing_value() -> None:
    assert num(None) == "not on disk"
    assert num(0.65834, 4) == "0.6583"
    assert num(72.0, 1) == "72.0"


def test_brief_degrades_to_not_on_disk_when_no_artifacts_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing artifact must read as absent, never as 0.0000.

    The brief is the document a future session writes the paper from, so a fabricated
    zero in it would propagate straight into a manuscript.
    """
    monkeypatch.chdir(tmp_path)
    assert main() == 0
    text = (tmp_path / "PAPER_REWRITE_BRIEF.md").read_text(encoding="utf-8")
    assert "not on disk" in text
    assert "0.0000" not in text
    assert "PENDING" in text


def test_brief_renders_values_that_are_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "reports" / "cpu-run" / "audit"
    audit.mkdir(parents=True)
    (audit / "paper_ready_numbers.json").write_text(
        json.dumps(
            {
                "CLAIM_1_HEADLINE": {"statement": "rules disagree"},
                "CLAIM_4_external_variant_validation": {
                    "clinvar": {
                        "value": {"auroc": 0.9626, "ci": [0.9523, 0.9724], "variants": 1106}
                    }
                },
                "CLAIM_5_bounded_null": {
                    "the_only_valid_percentile_180": {
                        "provenance": "COMPUTED",
                        "value": {
                            "panel_genes": 180,
                            "pool_size": 1554,
                            "panel_macro_f1": 0.6011,
                            "null_mean": 0.5815,
                            "percentile": 72.0,
                            "empirical_p": 0.2871,
                        },
                    },
                    "R1_282_n100": {"provenance": "PENDING", "reason": "still running"},
                },
                "SUPERSEDED_CHAINS": {"confirmed_count": "32 -> 282"},
                "WITHDRAWN": {"x": {"value": 298, "reason": "string sort"}},
            }
        ),
        encoding="utf-8",
    )
    (audit / "variant_selection_sensitivity.json").write_text(
        json.dumps(
            {
                "confirmed_counts": {
                    "R2_highest_pathogenicity": 437,
                    "R3_lowest_pathogenicity": 169,
                },
                "four_gene_gate": {
                    "IDH1": dict.fromkeys("abcdef", True),
                    "RPRM": dict.fromkeys("abcdef", False),
                    "TP53": {"a": True, "b": False},
                },
            }
        ),
        encoding="utf-8",
    )
    assert main() == 0
    text = (tmp_path / "PAPER_REWRITE_BRIEF.md").read_text(encoding="utf-8")
    assert "0.9626" in text
    assert "437 vs 169 = 2.6-fold" in text
    assert "72.0th" in text
    assert "0.287" in text
    # p >= 0.05 must never be labelled significant
    assert "| 0.287 | YES |" not in text
    # the pending null must be flagged, not silently omitted
    assert "still running" in text
    # gate genes classified by how many rules confirm them
    assert "**IDH1** confirms under all six rules" in text
    assert "**RPRM** under none" in text
    assert "**TP53** are rule-dependent" in text
