from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scripts.build_table_cohort import build


def _h5ad(path: Path, obs: pd.DataFrame) -> Path:
    ad.AnnData(np.ones((len(obs), 2)), obs=obs).write_h5ad(path)
    return path


def test_cohort_table_derives_counts_and_never_balances_missing_states(tmp_path: Path) -> None:
    neftel = _h5ad(
        tmp_path / "neftel.h5ad",
        pd.DataFrame(
            {
                "Sample": ["p1", "p1", "p2"],
                "derived_state": ["AC", "AC", "MES"],
                "IDH_status": ["nan", "nan", "nan"],
            }
        ),
    )
    combined = _h5ad(
        tmp_path / "combined.h5ad",
        pd.DataFrame(
            {
                "Sample": ["c1", "c2"],
                "Cohort": ["CGGA", "CGGA"],
                "IDH_status": ["Wildtype", "Mutant"],
            }
        ),
    )
    tcga = _h5ad(
        tmp_path / "tcga.h5ad",
        pd.DataFrame({"Sample": ["t1"], "IDH_status": ["WT"]}),
    )
    result = build(
        neftel,
        combined,
        tcga,
        tmp_path / "table.txt",
        tmp_path / "table.tex",
        tmp_path / "table_manifest.json",
    )
    assert result["cohorts"]["Neftel scRNA-seq"]["state_counts"] == {
        "AC": 2,
        "OPC": 0,
        "NPC": 0,
        "MES": 1,
    }
    assert result["cohorts"]["Neftel scRNA-seq"]["idh_missing_or_other"] == 3
    assert "2 (66.7%)" in (tmp_path / "table.txt").read_text()
