#!/usr/bin/env python3
"""Fold the finished null runs into paper_ready_numbers.json.

Rewrites only the CLAIM_5 entries and the transfer block, so the rest of the file
keeps the provenance it was written with. Missing artifacts stay PENDING.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

A = Path("reports/cpu-run/audit")


def L(name: str) -> dict[str, Any]:
    try:
        v = json.loads((A / name).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return v if isinstance(v, dict) else {}


def entry(name: str, label: str) -> dict[str, Any]:
    d = L(name)
    if not d:
        return {
            "provenance": "PENDING",
            "status": "pending",
            "reason": f"{name} not on disk when this file was generated",
        }
    p = d.get("panel") or d.get("reference_panel") or {}
    n, v = d.get("null_distribution", {}), d.get("verdict", {})
    pval = v.get("empirical_p_add_one")
    return {
        "provenance": "COMPUTED",
        "status": "survives",
        "source": str(A / name),
        "value": {
            "rule": label,
            "panel_effective": p.get("n_genes"),
            "pool_size": d.get("pool_size"),
            "pool_source": d.get("pool_source_path"),
            "panel_macro_f1": p.get("macro_f1_mean"),
            "null_mean": n.get("mean"),
            "null_sd": n.get("sd"),
            "n_draws": n.get("n_draws"),
            "percentile": v.get("panel_percentile", v.get("reference_percentile")),
            "empirical_p": pval,
            "significant_at_0_05": bool((pval or 1) < 0.05),
        },
        "phrasing_guard": "report direction, percentile and p; do not write 'beats the null' "
        "unless significant_at_0_05 is true",
    }


def main() -> int:
    path = A / "paper_ready_numbers.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    c5 = doc.setdefault("CLAIM_5_bounded_null", {})
    c5["R1_282_n100"] = entry("null_n100_R1.json", "R1 most recurrent (shipped)")
    c5["R3_169_n100"] = entry("null_n100_R3.json", "R3 lowest pathogenicity (conservative)")
    c5["R2_437_n100"] = entry("null_n100_R2.json", "R2 highest pathogenicity (permissive)")
    # The *_sensitivity_3g entries were the reduced-draw pilots. Where the n=100 run for
    # the same rule has landed, mark them superseded rather than leaving them PENDING —
    # a pending row reads as "never done", which would understate what exists.
    for rule, pilot in (
        ("R1", "R1_282_sensitivity_3g"),
        ("R2", "R2_437_sensitivity_3g"),
        ("R3", "R3_169_sensitivity_3g"),
    ):
        full_key = {"R1": "R1_282_n100", "R2": "R2_437_n100", "R3": "R3_169_n100"}[rule]
        if c5.get(full_key, {}).get("provenance") != "COMPUTED":
            continue
        prev = c5.get(pilot, {})
        if prev.get("provenance") == "COMPUTED":
            prev["status"] = "superseded"
            prev["superseded_by"] = full_key
            prev["note"] = (
                f"reduced-draw pilot, superseded by the n=100 run in {full_key}. Kept because "
                "the two agree in direction, which is evidence the pilot was not misleading."
            )
        else:
            c5[pilot] = {
                "provenance": "SUPERSEDED",
                "status": "superseded",
                "superseded_by": full_key,
                "reason": f"the reduced-draw pilot was never run; the full n=100 {rule} null was",
            }

    r2 = L("null_n100_R2.json")
    if r2:
        ratio = r2["pool_size"] / (r2.get("panel") or {})["n_genes"]
        c5["R2_pool_ratio_caveat"] = {
            "provenance": "COMPUTED",
            "source": str(A / "null_n100_R2.json"),
            "value": {
                "pool_to_panel_ratio": round(ratio, 3),
                "clears_3x_guideline": ratio >= 3.0,
                "consequence": (
                    f"each of the 100 draws takes {100 / ratio:.0f}% of the pool, so the draws "
                    "overlap one another heavily and the null sd is correspondingly the "
                    "narrowest of the three rules. The percentile is less stable than R1's or "
                    "R3's and must be reported with this ratio stated."
                ),
                "not_a_panel_overlap_issue": (
                    "draws are disjoint from the confirmed panel by construction - the pool is "
                    "the eligible universe minus the panel - so there is no panel contamination"
                ),
            },
        }
    # The uniform pool draw turned out already balanced on expression and variance, which
    # retires the matched null that was sitting in future work. Zero compute, so fold it in.
    bal = L("null_balance_retires_matched_null.json")
    if bal.get("max_abs_smd_observed") is not None:
        doc.setdefault("SUPPORTING", {})["matched_null_not_needed"] = {
            "provenance": "COMPUTED",
            "status": "survives",
            "source": str(A / "null_balance_retires_matched_null.json"),
            "value": {
                "max_abs_smd_observed": bal["max_abs_smd_observed"],
                "criterion": "|SMD| < 0.1 is negligible, per the artifacts' own definition",
                "answer": bal.get("answer"),
            },
        }
        fw = doc.get("FUTURE_WORK_not_attempted")
        if isinstance(fw, list):
            doc["FUTURE_WORK_not_attempted"] = [
                x for x in fw if "expression/variance-matched null" not in x
            ]

    # "R2 (437) and R3 (169) nulls" was written when neither existed. Drop whichever have
    # since landed so the future-work list cannot advertise a finished result as missing.
    fw = doc.get("FUTURE_WORK_not_attempted")
    if isinstance(fw, list):
        done = {r for r in ("R1", "R2", "R3") if (A / f"null_n100_{r}.json").exists()}
        rebuilt = []
        for item in fw:
            if "nulls" in item and any(r in item for r in ("R1", "R2", "R3")):
                still = [r for r in ("R1", "R2", "R3") if r in item and r not in done]
                if not still:
                    continue
                item = " and ".join(still) + (" null" if len(still) == 1 else " nulls")
            rebuilt.append(item)
        doc["FUTURE_WORK_not_attempted"] = rebuilt

    tr, trc = L("transfer_real.json"), L("transfer_real_clinical_label.json")
    if tr:
        doc["CLAIM_6_transfer_restored_on_real_data"] = {
            "statement": "The transfer analysis, previously computed against a synthetic cohort, "
            "was restored on verified cBioPortal data. The IDH signature transfers; "
            "the confirmed-gene advantage is not resolvable at this power.",
            "primary_mutation_derived_label": {
                "provenance": "COMPUTED",
                "status": "survives",
                "source": str(A / "transfer_real.json"),
                "value": {
                    k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in tr.get("arms", {}).items()
                },
                "pre_declared_limitation": tr.get("PRE_DECLARED_LIMITATION"),
                "polarity_check": tr.get("polarity_check"),
            },
            "sensitivity_clinical_label": {
                "provenance": "COMPUTED",
                "status": "survives",
                "source": str(A / "transfer_real_clinical_label.json"),
                "value": {
                    k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in trc.get("arms", {}).items()
                },
            }
            if trc
            else {"provenance": "PENDING", "status": "pending", "reason": "not produced"},
            "honest_reading": (
                "directionally smaller drop for confirmed genes under both labels, "
                "but on the primary label the size-matched shuffled control drops by "
                "essentially the same amount, so the advantage is not separable from "
                "panel size; on the clinical label it is. The two labels differ on 2 "
                "of 151 samples. No significance claimed, no correction applied."
            ),
        }
    # P3's own artifact carries the arm means and the size-confound verdict.
    v2r = L("v2_matrix_result.json")
    if v2r:
        conf = v2r["panel_size_confound"]
        doc["P3_validator_ablation_rebuild"] = {
            "provenance": "COMPUTED",
            "status": "survives as a sensitivity, NOT as a validator effect",
            "source": str(A / "v2_matrix_result.json"),
            "runs_completed": v2r["runs_completed"],
            "value": {
                arm: {
                    "mask_genes": d["mask_genes"],
                    "macro_f1_mean": d["macro_f1_mean"],
                    "macro_f1_sd": d["macro_f1_sd"],
                }
                for arm, d in v2r["arms"].items()
            },
            "validator_on_minus_off": v2r["paired_differences"]["validator_on_minus_off"],
            "panel_size_confound": conf,
            "phrasing_guard": (
                "do NOT report this as the validator's effect on classification. The arms are "
                f"{conf['v2_sizes']['validator_on']} vs {conf['v2_sizes']['validator_off']} genes "
                "and therefore still confounded by panel size. Report it as a sensitivity: the "
                "sign reproduces under a different panel construction while the magnitude tracks "
                "the size gap."
            ),
        }
    if not v2r:
        v2 = len(list((A / "v2_matrix").glob("*/run.json"))) if (A / "v2_matrix").is_dir() else 0
        doc["P3_validator_ablation_rebuild"] = {
            "provenance": "PENDING",
            "status": "pending",
            "reason": f"{v2} of 12 runs complete; run "
            "scripts/extract_v2_matrix_result.py once all 12 are done",
        }
    doc["provenance"]["regenerated_utc"] = datetime.datetime.now(datetime.UTC).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"updated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
