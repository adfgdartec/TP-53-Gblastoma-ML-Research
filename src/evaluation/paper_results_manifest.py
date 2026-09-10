"""Assemble paper result readiness without turning missing evidence into results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


REQUIRED_ABLATIONS = {"all_on", "validator_off", "grn_off", "mc_dropout_off"}
UNAVAILABLE_PREFIXES = ("blocked", "not_run", "not run", "non-estimable", "non_estimable")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if path is None:
        return None, {"path": None, "exists": False, "sha256": None}
    path = path.resolve()
    artifact = {"path": str(path), "exists": path.is_file(), "sha256": None}
    if not path.is_file():
        return None, artifact
    artifact["sha256"] = _sha256(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Paper-result source must be a JSON object: {path}")
    artifact["reported_status"] = value.get("status")
    return value, artifact


def _first(mapping: Mapping[str, Any] | None, *paths: tuple[str, ...]) -> Any:
    for path in paths:
        value: Any = mapping
        for item in path:
            if not isinstance(value, Mapping) or item not in value:
                value = None
                break
            value = value[item]
        if value is not None:
            return value
    return None


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def _assessment(
    source: str,
    value: Any,
    *,
    missing_reason: str,
    limitations: list[str] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {"source": source, "value": value}
    if value is None:
        record.update(status="missing", reason=missing_reason)
    elif isinstance(value, str) and value.strip().lower().startswith(UNAVAILABLE_PREFIXES):
        record.update(status="non_estimable", reason=value)
    elif isinstance(value, Mapping) and str(value.get("status", "")).startswith("blocked"):
        record.update(
            status="non_estimable",
            reason=str(value.get("reason", value.get("status"))),
        )
    else:
        record["status"] = "completed_with_limitations" if limitations else "completed"
    if limitations:
        record["limitations"] = limitations
    return record


def _week3_assessment(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {
            "source": "week3",
            "status": "missing",
            "reason": "Week 3 experiment manifest is absent",
        }
    runs = value.get("runs")
    if not isinstance(runs, list):
        return {
            "source": "week3",
            "status": "non_estimable",
            "reason": "Week 3 manifest has no run ledger",
        }
    scgpt = [row for row in runs if isinstance(row, Mapping) and row.get("backbone") == "scGPT"]
    completed = [row for row in scgpt if row.get("status") == "completed"]
    completed_pairs = {
        (int(row["seed"]), str(_first(row, ("ablation", "name")))) for row in completed
    }
    seeds = sorted({seed for seed, _ in completed_pairs})
    missing = [
        {"seed": seed, "ablation": arm}
        for seed in seeds
        for arm in sorted(REQUIRED_ABLATIONS)
        if (seed, arm) not in completed_pairs
    ]
    if len(seeds) < 3:
        missing.append({"reason": f"only {len(seeds)} completed seed(s); at least 3 required"})
    status = "completed" if not missing and len(completed_pairs) >= 12 else "non_estimable"
    result: dict[str, Any] = {
        "source": "week3",
        "status": status,
        "completed_run_count": len(completed_pairs),
        "completed_seeds": seeds,
        "required_ablations": sorted(REQUIRED_ABLATIONS),
    }
    if status != "completed":
        result["reason"] = "The full three-seed, four-arm scGPT matrix is incomplete"
        result["missing_runs"] = missing
    return result


def _cohort_assessment(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {
            "source": "cohort_characteristics",
            "status": "missing",
            "reason": "Cohort characteristics manifest is absent",
        }
    complete = value.get("status") == "completed" and value.get("scientifically_complete") is True
    return {
        "source": "cohort_characteristics",
        "status": "completed" if complete else "non_estimable",
        "reason": None if complete else "Cohort table is not marked scientifically complete",
        "value": value.get("cohorts"),
    }


def _validator_assessment(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {
            "source": "validator",
            "status": "missing",
            "reason": "Full validator report is absent",
        }
    counts = value.get("bucket_counts")
    confirmed = 0
    if isinstance(counts, Mapping):
        confirmed = int(counts.get("destabilizing_driver", 0)) + int(
            counts.get("functional_driver", 0)
        )
    complete = value.get("scientifically_complete") is True and confirmed > 0
    return {
        "source": "validator",
        "status": "completed" if complete else "non_estimable",
        "confirmed_gene_count": confirmed,
        "value": counts,
        "reason": None
        if complete
        else "Validator has no scientifically complete confirmed-gene set",
    }


def _metric_assessment(
    cross: Mapping[str, Any] | None,
    name: str,
    *,
    required_endpoint: str | None = None,
) -> dict[str, Any]:
    value = _first(cross, ("proposal_metrics", name))
    result = _assessment(
        "cross_cohort",
        value,
        missing_reason=f"Cross-cohort report does not contain {name}",
    )
    actual_endpoint = cross.get("endpoint") if isinstance(cross, Mapping) else None
    if (
        required_endpoint is not None
        and result["status"] in {"completed", "completed_with_limitations"}
        and actual_endpoint != required_endpoint
    ):
        result["status"] = "non_estimable"
        result["reason"] = (
            f"Endpoint mismatch: report is {actual_endpoint!r}, required is {required_endpoint!r}"
        )
    return result


def _protein_ablation_assessment(source: Mapping[str, Any] | None) -> dict[str, Any]:
    if source is None:
        return {
            "source": "validator_ablations",
            "status": "missing",
            "reason": "pLDDT, ESM1b, and delta-delta-G ablation results are absent",
        }
    arms = source.get("arms")
    required = {"full_evidence", "drop_plddt", "drop_esm1b", "drop_ddg"}
    available = set(arms) if isinstance(arms, Mapping) else set()
    missing = sorted(required - available)
    if source.get("scientifically_complete") is not True or missing:
        return {
            "source": "validator_ablations",
            "status": "non_estimable",
            "value": arms,
            "reason": "Validator evidence-ablation matrix is not scientifically complete",
            "missing_arms": missing,
            "blockers": source.get("blockers", []),
        }
    assert isinstance(arms, Mapping)
    descriptive = [
        name
        for name, arm in arms.items()
        if isinstance(arm, Mapping)
        and _first(arm, ("estimability", "status")) == "descriptive_only"
    ]
    result: dict[str, Any] = {
        "source": "validator_ablations",
        "status": "completed_with_limitations" if descriptive else "completed",
        "value": arms,
    }
    if descriptive:
        result["limitations"] = [
            f"{name} is descriptive only because the full-evidence arm confirms no candidates"
            for name in descriptive
        ]
    return result


def _external_variant_assessment(source: Mapping[str, Any] | None) -> dict[str, Any]:
    if source is None:
        return {
            "source": "external_validator",
            "status": "missing",
            "reason": "ClinVar and DMS validation report is absent",
        }
    variants = source.get("variant_external_validation")
    if not isinstance(variants, Mapping):
        return {
            "source": "external_validator",
            "status": "non_estimable",
            "reason": "External-validator report lacks variant_external_validation",
        }
    missing = [name for name in ("clinvar", "dms") if name not in variants]
    non_estimable = [
        name
        for name in ("clinvar", "dms")
        if name in variants
        and (
            not isinstance(variants[name], Mapping)
            or variants[name].get("status") != "estimated"
            or not _finite(variants[name].get("value"))
        )
    ]
    if missing or non_estimable:
        return {
            "source": "external_validator",
            "status": "non_estimable",
            "value": variants,
            "reason": "Both independent ClinVar and DMS AUROCs must be estimable",
            "missing_sources": missing,
            "non_estimable_sources": non_estimable,
        }
    return {"source": "external_validator", "status": "completed", "value": variants}


def _abstention_assessment(source: Mapping[str, Any] | None) -> dict[str, Any]:
    if source is None:
        return {
            "source": "external_validator",
            "status": "missing",
            "reason": "Independent abstention validation report is absent",
        }
    abstention = source.get("abstention")
    if not isinstance(abstention, Mapping) or abstention.get("status") != "estimated":
        return {
            "source": "external_validator",
            "status": "non_estimable",
            "value": abstention,
            "reason": str(
                abstention.get("reason", "Abstention accuracy is not estimable")
                if isinstance(abstention, Mapping)
                else "External-validator report lacks abstention results"
            ),
        }
    groups = {
        str(row.get("group")): row
        for row in abstention.get("groups", [])
        if isinstance(row, Mapping)
    }
    required_groups = {"amplified_or_silenced", "missense"}
    unavailable = sorted(
        group
        for group in required_groups
        if group not in groups or groups[group].get("status") != "estimated"
    )
    calibration = abstention.get("calibration")
    plot = source.get("calibration_plot")
    calibration_ready = (
        isinstance(calibration, Mapping)
        and calibration.get("status") == "estimated"
        and isinstance(plot, Mapping)
        and plot.get("status") == "estimated"
    )
    if unavailable or not calibration_ready:
        return {
            "source": "external_validator",
            "status": "non_estimable",
            "value": abstention,
            "reason": "Required alteration groups and abstention calibration plot must be estimable",
            "non_estimable_groups": unavailable,
            "calibration_ready": calibration_ready,
        }
    return {"source": "external_validator", "status": "completed", "value": abstention}


def build_paper_results_manifest(
    sources: Mapping[str, Path | None],
    *,
    required_cross_endpoint: str = "patient_level_IDH_mutation_status",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Build a single machine-readable readiness record from result artifacts."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    loaded: dict[str, dict[str, Any] | None] = {}
    artifacts: dict[str, Any] = {}
    for name, path in sources.items():
        loaded[name], artifacts[name] = _load(path)
    week3 = loaded.get("week3")
    week3_path = sources.get("week3")
    if isinstance(week3, dict) and week3_path is not None:
        # Manifests written before run_matrix accumulated across --ablation
        # calls list only the last invocation's arms. The per-run records next
        # to the manifest are the authoritative count of what actually ran.
        # Imported here, not at module scope: experiments.week3 imports
        # evaluation.reporting, so a top-level import would close a cycle.
        from experiments.week3 import completed_run_records

        records = completed_run_records(Path(week3_path).parent)
        if len(records) > len(week3.get("runs") or []):
            week3["runs"] = records

    cross = loaded.get("cross_cohort")
    significance = loaded.get("significance")
    primary = _first(significance, ("headline",))
    significance_result = _assessment(
        "significance",
        primary,
        missing_reason="Patient-level confirmed-vs-unconfirmed significance result is absent",
    )
    if isinstance(primary, Mapping) and primary.get("status") == "completed":
        adjusted = _first(primary, ("permutation", "p_value_two_sided_holm"))
        interval = primary.get("bootstrap")
        if not _finite(adjusted) or not isinstance(interval, Mapping):
            significance_result.update(
                status="non_estimable",
                reason="Significance result lacks a finite Holm-adjusted p-value or bootstrap interval",
            )
        else:
            significance_result["holm_adjusted_p_value"] = float(adjusted)
            significance_result["alpha"] = alpha
            significance_result["claim_supported"] = bool(adjusted < alpha)

    external_validator = loaded.get("external_validator")

    requirements = {
        "cohort_characteristics": _cohort_assessment(loaded.get("cohort_characteristics")),
        "full_scgpt_ablation_matrix": _week3_assessment(loaded.get("week3")),
        "validator_confirmed_gene_set": _validator_assessment(loaded.get("validator")),
        "protein_evidence_ablations": _protein_ablation_assessment(
            loaded.get("validator_ablations")
        ),
        "external_macro_f1": _metric_assessment(
            cross, "macro_f1", required_endpoint=required_cross_endpoint
        ),
        "variant_auroc": _external_variant_assessment(external_validator),
        "abstention_accuracy_and_calibration": _abstention_assessment(external_validator),
        "grn_edge_auroc": _metric_assessment(cross, "grn_edge_auroc"),
        "internal_to_external_performance_drop": _metric_assessment(
            cross,
            "internal_to_external_performance_drop",
            required_endpoint=required_cross_endpoint,
        ),
        "confirmed_vs_unconfirmed_significance": significance_result,
    }
    blockers = [
        f"{name}: {value.get('reason', value['status'])}"
        for name, value in requirements.items()
        if value["status"] not in {"completed", "completed_with_limitations"}
    ]
    limitations = [
        f"{name}: {item}"
        for name, value in requirements.items()
        for item in value.get("limitations", [])
    ]
    paper_ready = all(value["status"] == "completed" for value in requirements.values())
    return {
        "status": "completed" if paper_ready else "completed_with_blockers",
        "paper_ready": paper_ready,
        "required_cross_endpoint": required_cross_endpoint,
        "requirements": requirements,
        "artifacts": artifacts,
        "blockers": blockers,
        "limitations": limitations,
        "scientific_rule": (
            "Missing, endpoint-mismatched, non-finite, or explicitly blocked values remain "
            "non-estimable and are never converted to zero."
        ),
        "next_actions": [
            f"Resolve each of the {len(blockers)} blocked requirements and rebuild this manifest.",
            "A null but estimable result is complete; report it rather than rerunning for significance.",
        ],
    }
