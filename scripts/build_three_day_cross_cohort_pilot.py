#!/usr/bin/env python3
"""Build a deterministic 9/10/10-patient Neftel/TCGA/CGGA pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from gbm_study.plain_english import write_json_with_explanation


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _idh(value: Any) -> str | None:
    token = str(value).strip().lower()
    if token in {"wt", "wildtype", "wild-type"}:
        return "WT"
    if token in {"mutant", "mut", "mutated"}:
        return "Mutant"
    return None


def _balanced_indices(values: list[Any], *, per_class: int, seed: int) -> list[int]:
    normalized = [_idh(value) for value in values]
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for label in ("WT", "Mutant"):
        eligible = np.asarray(
            [index for index, value in enumerate(normalized) if value == label], dtype=np.int64
        )
        if len(eligible) < per_class:
            raise ValueError(f"Need {per_class} {label} samples, found {len(eligible)}")
        selected.extend(rng.choice(eligible, size=per_class, replace=False).tolist())
    return sorted(selected)


def _writeable_strings(data: Any) -> None:
    for frame in (data.obs, data.var):
        frame.index = frame.index.astype(str)
        for column in frame.columns:
            if frame[column].dtype.name in {"string", "category"} or frame[column].dtype == object:
                frame[column] = frame[column].astype(str).astype(object)


def build(
    neftel_path: Path,
    tcga_path: Path,
    combined_path: Path,
    output: Path,
    *,
    per_class: int,
    seed: int,
) -> dict[str, Any]:
    import anndata as ad  # type: ignore[import-untyped]

    if hasattr(ad.settings, "allow_write_nullable_strings"):
        ad.settings.allow_write_nullable_strings = True
    neftel = ad.read_h5ad(neftel_path)
    tcga = ad.read_h5ad(tcga_path, backed="r")
    combined = ad.read_h5ad(combined_path, backed="r")
    if "IDH_status" not in tcga.obs or "Cohort" not in combined.obs:
        raise ValueError("TCGA IDH_status or combined Cohort metadata is absent")
    cgga_mask = combined.obs["Cohort"].astype(str).eq("CGGA").to_numpy()
    cgga_rows = np.flatnonzero(cgga_mask)
    tcga_selected = _balanced_indices(
        tcga.obs["IDH_status"].tolist(), per_class=per_class, seed=seed
    )
    cgga_relative = _balanced_indices(
        combined.obs.iloc[cgga_rows]["IDH_status"].tolist(),
        per_class=per_class,
        seed=seed + 1,
    )
    cgga_selected = [int(cgga_rows[index]) for index in cgga_relative]
    common = [
        str(gene)
        for gene in neftel.var_names
        if gene in tcga.var_names and gene in combined.var_names
    ]
    if len(common) < 100:
        raise ValueError(f"Only {len(common)} genes overlap the three pilot cohorts")
    tcga_pilot = tcga[tcga_selected, common].to_memory()
    cgga_pilot = combined[cgga_selected, common].to_memory()
    neftel_pilot = neftel[:, common].copy()
    tcga.file.close()
    combined.file.close()
    full_pilot = ad.concat(
        [neftel_pilot, cgga_pilot], join="inner", merge="first", index_unique=None
    )
    full_pilot.obs_names_make_unique()
    for value in (tcga_pilot, full_pilot):
        _writeable_strings(value)
    output.mkdir(parents=True, exist_ok=True)
    tcga_output = output / "tcga_10patient.h5ad"
    full_output = output / "neftel9_cgga10.h5ad"
    tcga_pilot.write_h5ad(tcga_output)
    full_pilot.write_h5ad(full_output)

    result = {
        "status": "completed",
        "analysis_scope": "pilot_feasibility_not_full_cohort",
        "publication_ready": False,
        "seed": seed,
        "genes": len(common),
        "patients": {
            "neftel": int(neftel_pilot.obs["Sample"].astype(str).nunique()),
            "tcga": int(tcga_pilot.n_obs),
            "cgga": int(cgga_pilot.n_obs),
        },
        "idh_counts": {
            "tcga": {
                str(key): int(value)
                for key, value in tcga_pilot.obs["IDH_status"].value_counts().items()
            },
            "cgga": {
                str(key): int(value)
                for key, value in cgga_pilot.obs["IDH_status"].value_counts().items()
            },
        },
        "selected_ids": {
            "tcga": tcga_pilot.obs_names.astype(str).tolist(),
            "cgga": cgga_pilot.obs_names.astype(str).tolist(),
        },
        "artifacts": {
            "tcga": str(tcga_output),
            "full_cohort": str(full_output),
        },
        "source_sha256": {
            "neftel": _sha256(neftel_path),
            "tcga": _sha256(tcga_path),
            "combined": _sha256(combined_path),
        },
        "limitations": [
            "Ten TCGA and ten CGGA samples are a feasibility slice, not a population estimate.",
            "The source TCGA pilot retains the unresolved barcode/coverage limitation.",
            "CGGA is evaluated only for patient-level IDH status, not cell state.",
        ],
    }
    write_json_with_explanation(output / "manifest.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--neftel",
        type=Path,
        default=Path("data/pilot/three_day/neftel_9patient_600cell.h5ad"),
    )
    parser.add_argument(
        "--tcga",
        type=Path,
        default=Path(
            "data/import_20260820/TP53 Dataset(preprocessed)/pilot/tcga_pilot_subsample.h5ad"
        ),
    )
    parser.add_argument(
        "--combined",
        type=Path,
        default=Path(
            "data/import_20260820/TP53 Dataset(preprocessed)/processed/analysis_ready_combined.h5ad"
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("data/pilot/three_day/cross_cohort"))
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = build(
        args.neftel,
        args.tcga,
        args.combined,
        args.output,
        per_class=args.per_class,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
