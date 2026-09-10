#!/usr/bin/env python3
"""Run every remaining estimable Week 3/4 task as one resumable pipeline."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from gbm_study.plain_english import write_json_with_explanation


ROOT = Path(__file__).resolve().parents[1]


def _command_stage(
    name: str,
    command: list[str],
    *,
    output: Path,
    environment: dict[str, str],
    partial_codes: tuple[int, ...] = (),
) -> dict[str, Any]:
    """Run one logged stage; selected nonzero codes represent scientific blockers."""
    log_dir = output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{name}.stdout.txt"
    stderr_path = log_dir / f"{name}.stderr.txt"
    started = datetime.now(timezone.utc)
    with (
        stdout_path.open("a", encoding="utf-8") as stdout,
        stderr_path.open("a", encoding="utf-8") as stderr,
    ):
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            check=False,
            text=True,
        )
    if completed.returncode == 0:
        status = "completed"
    elif completed.returncode in partial_codes:
        status = "completed_with_blockers"
    else:
        status = "failed"
    return {
        "status": status,
        "returncode": completed.returncode,
        "command": command,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }


def _discover_protein_evidence(root: Path) -> tuple[Path | None, list[str]]:
    candidates = sorted(
        {
            path
            for pattern in ("*protein*evidence*.csv", "*protein*evidence*.jsonl")
            for path in root.rglob(pattern)
            if path.is_file()
        }
    )
    if len(candidates) == 1:
        return candidates[0], []
    if not candidates:
        return None, ["No independent protein-evidence table was auto-discovered"]
    return None, [
        "Multiple protein-evidence tables were discovered; none was selected: "
        + ", ".join(str(path) for path in candidates)
    ]


def _runtime_configs(
    output: Path,
    *,
    week3_source: Path,
    validator_outcomes: Path,
    cross_source: Path,
    cross_verdicts: Path,
    deadline_hours: float,
) -> tuple[Path, Path]:
    week3 = yaml.safe_load(week3_source.read_text(encoding="utf-8"))
    cross = yaml.safe_load(cross_source.read_text(encoding="utf-8"))
    if not isinstance(week3, dict) or not isinstance(cross, dict):
        raise ValueError("Runtime source configs must be YAML objects")
    week3["validator_outcomes_path"] = str(validator_outcomes.resolve())
    week3["runtime_deadline_hours"] = deadline_hours
    cross["verdicts_path"] = str(cross_verdicts.resolve())
    config_dir = output / "runtime_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    week3_path = config_dir / "week3.yaml"
    cross_path = config_dir / "cross_cohort.yaml"
    week3_path.write_text(yaml.safe_dump(week3, sort_keys=False), encoding="utf-8")
    cross_path.write_text(yaml.safe_dump(cross, sort_keys=False), encoding="utf-8")
    return week3_path, cross_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute-device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--gpu-memory-gb", choices=("20", "40"), default="40")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--skip-gpu",
        "--skip-compute",
        action="store_true",
        dest="skip_compute",
        help="Skip the scGPT compute matrix (the old --skip-gpu spelling remains supported).",
    )
    parser.add_argument("--protein-evidence", type=Path)
    parser.add_argument("--clinvar", type=Path)
    parser.add_argument("--dms", type=Path)
    parser.add_argument("--abstention-gold", type=Path)
    parser.add_argument(
        "--stage34-config",
        type=Path,
        default=Path("config/stage34.yaml"),
        help=(
            "Stage 3/4 config, which selects the validator thresholds. Point this at a "
            "config matching the supplied evidence: the default assumes ESM1b scores, "
            "and running it against a different variant-effect scale confirms nothing."
        ),
    )
    parser.add_argument("--hours", type=float, default=72.0)
    args = parser.parse_args(argv)

    persistent = os.environ.get("GBM_PERSISTENT_OUTPUT_DIR")
    default_root = Path(persistent) if persistent else ROOT / "reports"
    session_name = datetime.now(timezone.utc).strftime("paper-pipeline-%Y%m%dT%H%M%SZ")
    output = (args.output or default_root / session_name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.compute_device == "auto":
        try:
            import torch

            compute_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            compute_device = "cpu"
    else:
        compute_device = args.compute_device
    manifest_path = output / "pipeline_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Pipeline manifest must be a JSON object")
    else:
        manifest = {
            "status": "running",
            "session": str(output),
            "gpu_memory_gb": int(args.gpu_memory_gb),
            "compute_device": compute_device,
            "stages": {},
            "scientific_blockers": [],
        }
    manifest["compute_device"] = compute_device

    protein_evidence, discovery_blockers = (
        (args.protein_evidence, [])
        if args.protein_evidence is not None
        else _discover_protein_evidence(ROOT / "data")
    )
    manifest["protein_evidence_discovery"] = {
        "selected": str(protein_evidence) if protein_evidence else None,
        "blockers": discovery_blockers,
    }
    manifest["scientific_blockers"] = discovery_blockers
    write_json_with_explanation(manifest_path, manifest)

    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (str(ROOT / "src"), str(ROOT), environment.get("PYTHONPATH", ""))
        if value
    )
    environment.setdefault("MPLCONFIGDIR", str(output / "cache/matplotlib"))
    environment.setdefault("XDG_CACHE_HOME", str(output / "cache"))
    python = sys.executable
    stage34_dir = output / "stage34"
    raw_tcga_dir = output / "raw_tcga"
    mutation_join = stage34_dir / "patient_gene_mutation_join.csv"
    records = stage34_dir / "records.jsonl"
    stage34_report = stage34_dir / "results.json"
    validator_outcomes = stage34_dir / "week3_validator_outcomes.jsonl"
    cross_verdicts = stage34_dir / "cross_cohort_verdicts.csv"
    cohort_dir = output / "cohort_characteristics"
    if compute_device == "cpu":
        week3_source = ROOT / "config/week3_adit_m4_cpu.yaml"
        model_config = ROOT / "config/model_m4_cpu.yaml"
    else:
        week3_source = (
            ROOT / "config/week3_adit_20gb.yaml"
            if args.gpu_memory_gb == "20"
            else ROOT / "config/week3_adit.yaml"
        )
        model_config = (
            ROOT / "config/model_a100_20gb.yaml"
            if args.gpu_memory_gb == "20"
            else ROOT / "config/model_a100_local.yaml"
        )
    week3_config, cross_config = _runtime_configs(
        output,
        week3_source=week3_source,
        validator_outcomes=validator_outcomes,
        cross_source=ROOT / "config/cross_cohort.yaml",
        cross_verdicts=cross_verdicts,
        deadline_hours=args.hours,
    )

    stages: list[tuple[str, list[str], tuple[int, ...]]] = []
    build_records = [
        python,
        "scripts/build_stage34_inputs_from_combined_data.py",
        "--mutations",
        str(mutation_join),
        "--output",
        str(records),
    ]
    if protein_evidence is not None:
        build_records.extend(("--protein-evidence", str(protein_evidence)))
    stages.extend(
        [
            (
                "cohort_characteristics",
                [
                    python,
                    "scripts/build_table_cohort.py",
                    "--output-txt",
                    str(cohort_dir / "cohort_characteristics.txt"),
                    "--output-tex",
                    str(cohort_dir / "cohort_characteristics.tex"),
                    "--output-json",
                    str(cohort_dir / "manifest.json"),
                ],
                (),
            ),
            (
                "donor_batch_audit",
                [
                    python,
                    "scripts/run_full_donor_batch_audit.py",
                    "--output",
                    str(output / "donor_batch_audit"),
                ],
                (),
            ),
            (
                "extract_tcga_sources",
                [
                    python,
                    "scripts/extract_tcga_sources.py",
                    "--archive-root",
                    "data",
                    "--output",
                    str(raw_tcga_dir),
                ],
                (),
            ),
            (
                "mutation_join",
                [
                    python,
                    "scripts/build_tcga_pilot_mutation_join.py",
                    "--mutations",
                    str(raw_tcga_dir / "data_mutations.txt"),
                    "--cna",
                    str(raw_tcga_dir / "data_cna.txt"),
                    "--output",
                    str(mutation_join),
                ],
                (),
            ),
            (
                "mutation_join_coverage",
                [
                    python,
                    "scripts/audit_mutation_join_coverage.py",
                    "--join",
                    str(mutation_join),
                    "--candidates",
                    "data/pilot/internal_candidate_universe.jsonl",
                    "--output",
                    str(stage34_dir / "mutation_join_coverage.json"),
                ],
                (),
            ),
            ("stage34_inputs", build_records, ()),
            (
                "stage34_validator",
                [
                    python,
                    "scripts/run_stage34_validation.py",
                    "--records",
                    str(records),
                    "--candidates",
                    "data/pilot/internal_candidate_universe.jsonl",
                    "--config",
                    str(args.stage34_config),
                    "--output",
                    str(stage34_report),
                ],
                (2,),
            ),
            (
                "week3_validator_outcomes",
                [
                    python,
                    "scripts/build_week3_validator_outcomes.py",
                    "--stage34-report",
                    str(stage34_report),
                    "--output",
                    str(validator_outcomes),
                ],
                (),
            ),
            (
                "validator_evidence_ablations",
                [
                    python,
                    "scripts/run_validator_evidence_ablations.py",
                    "--records",
                    str(records),
                    "--candidates",
                    "data/pilot/internal_candidate_universe.jsonl",
                    "--config",
                    str(args.stage34_config),
                    "--output",
                    str(stage34_dir / "evidence_ablations.json"),
                ],
                (),
            ),
            (
                "validator_coverage",
                [
                    python,
                    "run_coverage_audit.py",
                    "--stage34-report",
                    str(stage34_report),
                    "--output",
                    str(stage34_dir / "coverage.json"),
                ],
                (),
            ),
        ]
    )
    deadline = datetime.now(timezone.utc) + timedelta(hours=args.hours)
    week3_output = output / "week3_experiments"
    if not args.skip_compute:
        compute_command = [
            python,
            "scripts/run_a100_week3.py",
            "--config",
            str(model_config),
            "--results",
            str(output),
            "--session-id",
            "gpu" if compute_device == "cuda" else "cpu",
            "--deadline-utc",
            deadline.isoformat(),
            "--run-week3",
            "--week3-config",
            str(week3_config),
            "--week3-output",
            str(week3_output),
        ]
        if compute_device == "cpu":
            compute_command.append("--allow-deadline-overrun")
        stages.append(
            (
                "compute_week3",
                compute_command,
                (2,),
            )
        )
    stages.extend(
        [
            (
                "week3_evaluation",
                [
                    python,
                    "scripts/evaluate_week3_matrix.py",
                    "--week3-dir",
                    str(week3_output),
                    "--splits",
                    "splits/combined_full_cohort_neftel_patient_splits.json",
                    "--output",
                    str(output / "week3_evaluation"),
                ],
                (),
            ),
            (
                "cross_cohort_verdicts",
                [
                    python,
                    "scripts/build_cross_cohort_verdicts.py",
                    "--stage34-report",
                    str(stage34_report),
                    "--output",
                    str(cross_verdicts),
                ],
                (),
            ),
            (
                "cross_cohort",
                [
                    python,
                    "scripts/run_cross_cohort.py",
                    "--config",
                    str(cross_config),
                    "--output",
                    str(output / "cross_cohort"),
                ],
                (2,),
            ),
        ]
    )
    external_command = [
        python,
        "scripts/run_external_validator_metrics.py",
        "--output",
        str(output / "external_validator"),
        "--search-root",
        "data",
    ]
    for option, value in (
        ("--clinvar", args.clinvar),
        ("--dms", args.dms),
        ("--abstention", args.abstention_gold),
    ):
        if value is not None:
            external_command.extend((option, str(value)))
    stages.extend(
        [
            ("external_validator", external_command, ()),
            (
                "cross_cohort_significance",
                [
                    python,
                    "scripts/run_cross_cohort_significance.py",
                    "--runs",
                    str(output / "cross_cohort/runs.jsonl"),
                    "--output",
                    str(output / "cross_cohort/significance.json"),
                ],
                (1, 2),
            ),
            (
                "paper_results_manifest",
                [
                    python,
                    "scripts/build_paper_results_manifest.py",
                    "--output",
                    str(output / "paper_results.json"),
                    "--week3",
                    str(week3_output / "manifest.json"),
                    "--cross-cohort",
                    str(output / "cross_cohort/results.json"),
                    "--significance",
                    str(output / "cross_cohort/significance.json"),
                    "--validator",
                    str(stage34_report),
                    "--validator-ablations",
                    str(stage34_dir / "evidence_ablations.json"),
                    "--external-validator",
                    str(output / "external_validator/results.json"),
                    "--cohort-characteristics",
                    str(cohort_dir / "manifest.json"),
                ],
                (),
            ),
        ]
    )

    hard_failures = 0
    for name, command, partial_codes in stages:
        prior = manifest["stages"].get(name, {})
        if prior.get("status") in {"completed", "completed_with_blockers"}:
            continue
        manifest["stages"][name] = {"status": "running", "command": command}
        write_json_with_explanation(manifest_path, manifest)
        record = _command_stage(
            name,
            command,
            output=output,
            environment=environment,
            partial_codes=partial_codes,
        )
        manifest["stages"][name] = record
        write_json_with_explanation(manifest_path, manifest)
        if record["status"] == "failed":
            hard_failures += 1

    partial = any(
        stage.get("status") == "completed_with_blockers" for stage in manifest["stages"].values()
    )
    manifest["status"] = (
        "failed"
        if hard_failures
        else "completed_with_blockers"
        if partial or discovery_blockers
        else "completed"
    )
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["paper_results"] = str(output / "paper_results.json")
    manifest["compute_session"] = str(output / ("gpu" if compute_device == "cuda" else "cpu"))
    write_json_with_explanation(manifest_path, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 2 if hard_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
