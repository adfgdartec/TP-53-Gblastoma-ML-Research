#!/usr/bin/env python3
"""Build the paper cohort table from authoritative H5AD metadata only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd

from gbm_study.plain_english import write_json_with_explanation


STATES = ("AC", "OPC", "NPC", "MES")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata(path: Path, cohort: str | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required cohort H5AD is missing: {path}")
    data = ad.read_h5ad(path, backed="r")
    try:
        obs = data.obs.copy()
    finally:
        data.file.close()
    if cohort is not None:
        if "Cohort" not in obs:
            raise ValueError(f"{path} has no Cohort column needed to select {cohort}")
        obs = obs.loc[obs["Cohort"].astype(str) == cohort].copy()
        if obs.empty:
            raise ValueError(f"{path} has no rows for Cohort={cohort}")
    return obs


def _count_status(values: pd.Series) -> tuple[int, int, int]:
    normalized = values.astype(str).str.strip().str.lower()
    wildtype = normalized.isin(("wt", "wildtype", "wild-type"))
    mutant = normalized.isin(("mut", "mutant", "mutated"))
    return int(wildtype.sum()), int(mutant.sum()), int((~wildtype & ~mutant).sum())


def _summary(obs: pd.DataFrame, *, bulk: bool) -> dict[str, Any]:
    patient_key = next((key for key in ("Sample", "patient", "sample") if key in obs), None)
    patients = int(obs[patient_key].astype(str).nunique()) if patient_key else None
    idh_key = next((key for key in ("IDH_status", "idh_status", "IDH") if key in obs), None)
    wt, mutant, missing = _count_status(obs[idh_key]) if idh_key else (0, 0, len(obs))
    state_key = next((key for key in ("derived_state", "cell_state") if key in obs), None)
    state_counts = (
        {state: int((obs[state_key].astype(str) == state).sum()) for state in STATES}
        if state_key and not bulk
        else {}
    )
    return {
        "patients": patients,
        "observations": int(len(obs)),
        "observation_unit": "bulk samples" if bulk else "cells",
        "idh_wildtype": wt,
        "idh_mutant": mutant,
        "idh_missing_or_other": missing,
        "state_counts": state_counts,
    }


def _display(summary: dict[str, Any], metric: str) -> str:
    if metric == "Patients (N)":
        return "N/A" if summary["patients"] is None else f"{summary['patients']:,}"
    if metric == "Observations (N; unit)":
        return f"{summary['observations']:,} {summary['observation_unit']}"
    if metric == "IDH WT / mutant / missing-other":
        return (
            f"{summary['idh_wildtype']:,} / {summary['idh_mutant']:,} / "
            f"{summary['idh_missing_or_other']:,}"
        )
    state = metric.split(" ", 1)[0]
    counts = summary["state_counts"]
    if not counts:
        return "N/A"
    count = int(counts[state])
    percent = 100.0 * count / int(summary["observations"])
    return f"{count:,} ({percent:.1f}%)"


def build(
    neftel_path: Path,
    combined_path: Path,
    tcga_path: Path,
    output_txt: Path,
    output_tex: Path,
    output_json: Path,
) -> dict[str, Any]:
    if output_json.with_suffix(".txt").resolve() == output_txt.resolve():
        raise ValueError(
            "output_json needs a different stem from output_txt so its explanation cannot overwrite the table"
        )
    cohorts = {
        "Neftel scRNA-seq": _summary(_metadata(neftel_path), bulk=False),
        "TCGA-GBM pilot bulk": _summary(_metadata(tcga_path), bulk=True),
        "CGGA combined bulk": _summary(_metadata(combined_path, "CGGA"), bulk=True),
    }
    metrics = [
        "Patients (N)",
        "Observations (N; unit)",
        "IDH WT / mutant / missing-other",
        *(f"{state} count (%)" for state in STATES),
    ]
    table = pd.DataFrame(
        {
            "Metric": metrics,
            **{name: [_display(value, metric) for metric in metrics] for name, value in cohorts.items()},
        }
    )
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text(table.to_string(index=False) + "\n", encoding="utf-8")
    output_tex.write_text(
        table.to_latex(
            index=False,
            caption="Cohort characteristics derived from the frozen analysis files.",
            label="tab:cohort_characteristics",
            column_format="lccc",
        ),
        encoding="utf-8",
    )
    result = {
        "status": "completed",
        "scientifically_complete": True,
        "cohorts": cohorts,
        "sources": {
            "neftel": {"path": str(neftel_path), "sha256": _sha256(neftel_path)},
            "combined": {"path": str(combined_path), "sha256": _sha256(combined_path)},
            "tcga": {"path": str(tcga_path), "sha256": _sha256(tcga_path)},
        },
        "artifacts": {"text": str(output_txt), "latex": str(output_tex)},
        "warnings": [
            "Neftel IDH status is unavailable in the authoritative Neftel H5AD and is reported as missing.",
            "TCGA is the frozen 160-sample pilot, not a claimed 592-patient full cohort.",
            "Bulk CGGA rows do not receive AC/MES/NPC/OPC cell-state labels.",
        ],
    }
    write_json_with_explanation(output_json, result)
    print(table.to_string(index=False))
    print(json.dumps({"status": result["status"], "artifacts": result["artifacts"]}, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--neftel",
        type=Path,
        default=Path("data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad"),
    )
    parser.add_argument(
        "--combined",
        type=Path,
        default=Path("data/import_20260820/TP53 Dataset(preprocessed)/processed/analysis_ready_combined.h5ad"),
    )
    parser.add_argument(
        "--tcga",
        type=Path,
        default=Path("data/import_20260820/TP53 Dataset(preprocessed)/pilot/tcga_pilot_subsample.h5ad"),
    )
    parser.add_argument("--output-txt", type=Path, default=Path("reports/cohort_characteristics.txt"))
    parser.add_argument("--output-tex", type=Path, default=Path("reports/cohort_characteristics.tex"))
    parser.add_argument(
        "--output-json", type=Path, default=Path("reports/cohort_characteristics_manifest.json")
    )
    args = parser.parse_args()
    try:
        build(args.neftel, args.combined, args.tcga, args.output_txt, args.output_tex, args.output_json)
    except (OSError, ValueError, KeyError) as exc:
        result = {"status": "failed", "scientifically_complete": False, "reason": str(exc)}
        write_json_with_explanation(args.output_json, result)
        print(json.dumps(result, indent=2))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
