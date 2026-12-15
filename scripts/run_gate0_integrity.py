#!/usr/bin/env python3
"""Run the PI-mandated environment, integrity, and AlphaMissense coverage gate."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/cpu-run/audit"
AM_DIR = ROOT / "data/external/alphamissense"
STUDIES = {
    "GBM": ROOT / "data/external/cbioportal_gbm",
    "SKCM": ROOT / "data/external/cbioportal/skcm_tcga_pan_can_atlas_2018",
    "LUAD": ROOT / "data/external/cbioportal/luad_tcga_pan_can_atlas_2018",
}
ANCHORS = {
    "GBM": {"TP53": (0.10, 0.50), "IDH1": (0.01, 0.20), "EGFR": (0.01, 0.30), "PTEN": (0.01, 0.25)},
    "SKCM": {"BRAF": (0.20, 0.65), "NRAS": (0.05, 0.35)},
    "LUAD": {"EGFR": (0.03, 0.30), "KRAS": (0.10, 0.50), "STK11": (0.02, 0.30)},
}
MISSING = {"", "NA", "N/A", "[NOT AVAILABLE]", "[NOT APPLICABLE]", "UNKNOWN", "NOT REPORTED"}
BARCODE = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-[A-Z0-9]{2,})?$")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def source_block(paths: Iterable[Path]) -> dict[str, Any]:
    return {"source_files": [rel(path) for path in paths], "git_sha": git_sha(), "generated_utc": now()}


def short_variant(value: str) -> str | None:
    value = value.strip().removeprefix("p.")
    if len(value) >= 3 and value[0].isalpha() and value[-1].isalpha() and value[1:-1].isdigit():
        return value
    return None


def am_index() -> tuple[dict[str, set[str]], dict[str, str]]:
    variants: dict[str, set[str]] = {}
    accessions: dict[str, str] = {}
    for path in sorted(AM_DIR.glob("*_aa_substitutions.csv")):
        stem = path.name.removesuffix("_aa_substitutions.csv")
        try:
            gene, accession = stem.rsplit("_", 1)
        except ValueError:
            continue
        gene = gene.upper()
        with path.open(newline="", encoding="utf-8", errors="replace") as stream:
            variants[gene] = {
                (row.get("protein_variant") or "").strip()
                for row in csv.DictReader(stream)
                if (row.get("protein_variant") or "").strip()
            }
        accessions[gene] = accession
    return variants, accessions


def rows(path: Path):
    with path.open(newline="", encoding="utf-8", errors="replace") as stream:
        yield from csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t")


def clinical_audit(directory: Path) -> dict[str, Any]:
    files = [directory / "data_clinical_patient.txt", directory / "data_clinical_sample.txt"]
    missing_by_column: dict[str, int] = defaultdict(int)
    row_count = 0
    for path in files:
        for row in rows(path):
            row_count += 1
            for key, value in row.items():
                if key not in {"PATIENT_ID", "SAMPLE_ID"} and (value or "").strip().upper() in MISSING:
                    missing_by_column[f"{path.name}:{key}"] += 1
    return {
        "rows_checked": row_count,
        "columns_with_genuine_missingness": len(missing_by_column),
        "missing_cells": sum(missing_by_column.values()),
        "examples": dict(sorted(missing_by_column.items(), key=lambda item: -item[1])[:10]),
        "passed": bool(missing_by_column),
    }


def base36(value: str) -> int | None:
    try:
        return int(value, 36)
    except ValueError:
        return None


def barcode_audit(patient_ids: set[str], sample_barcodes: list[str]) -> dict[str, Any]:
    valid_fraction = sum(bool(BARCODE.match(value)) for value in sample_barcodes) / len(sample_barcodes)
    tss = {"-".join(value.split("-")[:2]) for value in patient_ids if value.startswith("TCGA-")}
    by_tss: dict[str, list[int]] = defaultdict(list)
    for value in patient_ids:
        parts = value.split("-")
        if len(parts) >= 3 and (token := base36(parts[2])) is not None:
            by_tss[parts[1]].append(token)
    adjacent = total_pairs = 0
    for values in by_tss.values():
        ordered = sorted(set(values))
        adjacent += sum(right - left == 1 for left, right in zip(ordered, ordered[1:]))
        total_pairs += max(0, len(ordered) - 1)
    adjacency_fraction = adjacent / total_pairs if total_pairs else 0.0
    # A synthetic cohort previously used an almost perfectly contiguous series.
    # Real TCGA sites may submit adjacent local blocks, so only a near-contiguous
    # series is a synthesis signal; broad TSS diversity is tested independently.
    passed = valid_fraction >= 0.95 and len(tss) >= 10 and adjacency_fraction < 0.95
    return {
        "sample_barcode_count": len(sample_barcodes),
        "valid_tcga_barcode_fraction": valid_fraction,
        "non_contiguous_adjacency_fraction": adjacency_fraction,
        "distinct_tissue_source_sites": len(tss),
        "tissue_source_sites_first_20": sorted(tss)[:20],
        "passed": passed,
    }


def mutation_audit(disease: str, path: Path, patient_denominator: int, am: dict[str, set[str]]) -> dict[str, Any]:
    patient_ids: set[str] = set()
    sample_barcodes: list[str] = []
    driver_patients: dict[str, set[str]] = {gene: set() for gene in ANCHORS[disease]}
    missense_rows = covered_rows = 0
    unique_variants: set[tuple[str, str]] = set()
    covered_unique: set[tuple[str, str]] = set()
    missing_genes: set[str] = set()
    missing_mnemonics: dict[str, str] = {}
    for row in rows(path):
        sample = (row.get("Tumor_Sample_Barcode") or "").strip()
        if not sample:
            continue
        patient = sample[:12]
        patient_ids.add(patient)
        sample_barcodes.append(sample)
        if row.get("Variant_Classification") != "Missense_Mutation":
            continue
        gene = (row.get("Hugo_Symbol") or "").upper()
        variant = short_variant(row.get("HGVSp_Short") or "")
        if gene in driver_patients:
            driver_patients[gene].add(patient)
        if not gene or not variant:
            continue
        missense_rows += 1
        key = (gene, variant)
        unique_variants.add(key)
        if gene in am and variant in am[gene]:
            covered_rows += 1
            covered_unique.add(key)
        else:
            missing_genes.add(gene)
            mnemonic = (row.get("SWISSPROT") or "").strip().split(",", 1)[0]
            if mnemonic and mnemonic != ".":
                missing_mnemonics.setdefault(gene, mnemonic)
    anchors: dict[str, Any] = {}
    anchor_pass = True
    for gene, (lower, upper) in ANCHORS[disease].items():
        count = len(driver_patients[gene])
        rate = count / patient_denominator
        passed = lower <= rate <= upper
        anchor_pass &= passed
        anchors[gene] = {
            "missense_patients": count,
            "patient_denominator": patient_denominator,
            "missense_rate": rate,
            "expected_plausibility_interval": [lower, upper],
            "passed": passed,
        }
    return {
        "patient_ids": patient_ids,
        "sample_barcodes": sample_barcodes,
        "driver_anchors": anchors,
        "driver_anchors_passed": anchor_pass,
        "alphamissense_coverage": {
            "missense_rows_with_parseable_protein_change": missense_rows,
            "covered_rows": covered_rows,
            "row_coverage_fraction": covered_rows / missense_rows,
            "unique_missense_variants": len(unique_variants),
            "covered_unique_variants": len(covered_unique),
            "unique_variant_coverage_fraction": len(covered_unique) / len(unique_variants),
            "missing_genes": sorted(missing_genes),
            "missing_uniprot_mnemonics_by_gene": dict(sorted(missing_mnemonics.items())),
        },
    }


def clinical_patient_count(path: Path) -> int:
    return len({(row.get("PATIENT_ID") or "").strip() for row in rows(path) if (row.get("PATIENT_ID") or "").strip()})


def environment_artifact() -> dict[str, Any]:
    logical = os.cpu_count()
    physical = None
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    perf_count = None
    perf_error = None
    if platform.machine() == "arm64":
        query = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.cpucount"], capture_output=True, text=True
        )
        if query.returncode == 0:
            perf_count = int(query.stdout.strip())
        else:
            perf_error = query.stderr.strip() or "sysctl key unavailable"
    try:
        import torch

        mps_built = bool(torch.backends.mps.is_built())
        mps_available = bool(torch.backends.mps.is_available())
    except ImportError:
        mps_built = mps_available = False
    return {
        "provenance": source_block([]),
        "machine": platform.machine(),
        "physical_cores": physical,
        "logical_cores": logical,
        "apple_performance_cores": perf_count,
        "apple_performance_core_query_error": perf_error,
        "scheduled_worker_cores": perf_count if perf_count is not None else physical,
        "worker_thread_environment": {
            name: "1"
            for name in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
            )
        },
        "torch_mps_built": mps_built,
        "torch_mps_available": mps_available,
        "cpu_vs_mps_1000_cell_benchmark": {
            "status": "not_applicable_mps_unavailable" if not mps_available else "pending",
            "numerical_agreement_tolerance": 1e-4,
        },
        "trusted_device": "cpu" if not mps_available else "pending_benchmark",
    }


def main() -> int:
    am, accessions = am_index()
    study_results: dict[str, Any] = {}
    sources: list[Path] = []
    coverage: dict[str, Any] = {}
    for disease, directory in STUDIES.items():
        mutation_path = directory / "data_mutations.txt"
        patient_path = directory / "data_clinical_patient.txt"
        sample_path = directory / "data_clinical_sample.txt"
        sources.extend([mutation_path, patient_path, sample_path])
        patient_n = clinical_patient_count(patient_path)
        mutation = mutation_audit(disease, mutation_path, patient_n, am)
        clinical = clinical_audit(directory)
        barcode = barcode_audit(mutation.pop("patient_ids"), mutation.pop("sample_barcodes"))
        tss = {
            "count": barcode["distinct_tissue_source_sites"],
            "passed": barcode["distinct_tissue_source_sites"] >= 10,
        }
        verdict = barcode["passed"] and clinical["passed"] and tss["passed"] and mutation["driver_anchors_passed"]
        study_results[disease] = {
            "study_directory": rel(directory),
            "clinical_patient_denominator": patient_n,
            "barcode_format_and_sparsity": barcode,
            "genuine_clinical_missingness": clinical,
            "tissue_source_site_diversity": tss,
            "driver_anchors": mutation["driver_anchors"],
            "verdict": "PASS" if verdict else "FAIL",
        }
        coverage[disease] = mutation["alphamissense_coverage"]
    integrity = {
        "provenance": source_block(sources),
        "checks": {
            "barcode": "TCGA format >=95%, >=10 TSS prefixes, base36 identifier adjacency <95% (reject near-contiguous synthetic series)",
            "missingness": "at least one non-ID clinical annotation column contains a source missing value",
            "tss_diversity": ">=10 distinct TCGA tissue-source-site prefixes",
            "driver_anchors": "observed missense-patient rates lie in predeclared broad biological plausibility intervals",
        },
        "studies": study_results,
        "all_studies_passed": all(result["verdict"] == "PASS" for result in study_results.values()),
    }
    env = environment_artifact()
    env["alphamissense_coverage"] = {key: coverage[key] for key in ("SKCM", "LUAD")}
    env["existing_alphamissense_gene_count"] = len(am)
    env["existing_alphamissense_accession_count"] = len(set(accessions.values()))
    write_json(AUDIT / "cross_disease_integrity.json", integrity)
    write_json(AUDIT / "gate0_environment_and_coverage.json", env)
    print(
        json.dumps(
            {
                "environment": {key: value for key, value in env.items() if key != "alphamissense_coverage"},
                "integrity_verdicts": {key: value["verdict"] for key, value in study_results.items()},
                "alphamissense_coverage": {
                    key: {
                        "row_coverage_fraction": value["row_coverage_fraction"],
                        "unique_variant_coverage_fraction": value["unique_variant_coverage_fraction"],
                        "missing_gene_count": len(value["missing_genes"]),
                    }
                    for key, value in coverage.items()
                    if key in {"SKCM", "LUAD"}
                },
            },
            indent=2,
        )
    )
    if not integrity["all_studies_passed"]:
        print("GATE 0 STOP: at least one study failed integrity", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
