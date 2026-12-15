#!/usr/bin/env python3
"""Part E2 (mentor review of 10 November 2026): verify the registry.

Extends scripts/verify_mentor_numbers_2026-10-16.py (its leaves/resolve
helpers are reused unchanged) to the 11 November registry:

1. every registry entry equals the value at its JSON pointer in its source file
   (same type, same value) and the source file SHA-256 is unchanged;
2. every Part A record {value, source_file, key_path} equals the value in the
   original artifact it cites;
3. independent recomputations: Part 0 checks are all PASS; Part A ratios from
   their stored counts; Part B paired differences, Wilcoxon and Holm p values,
   percentiles and gap fractions recomputed from the panel plan and the scored
   checkpoints; Part D R2 - R3 = straddle identities where reported;
4. protected inputs keep the SHA-256 recorded by the Part 0 gate.
Writes reports/mentor_revision_2026-11-11/verification_results_2026-11-11.json.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-11-11"
TARGET = OUT / "verification_results_2026-11-11.json"

spec = importlib.util.spec_from_file_location("verify16", ROOT / "scripts/verify_mentor_numbers_2026-10-16.py")
verify16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify16)
resolve = verify16.resolve


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if TARGET.exists():
        raise FileExistsError(TARGET)
    paper = read(OUT / "paper_ready_numbers_2026-11-11.json")
    checks = []

    def check(name, passed, detail=None):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. registry entries.
    sources = {}
    passed, failed = 0, []
    for rel, digest in paper["provenance"]["source_sha256"].items():
        check("source_sha256_unchanged:" + rel, sha(ROOT / rel) == digest)
    for row in paper["registry"]:
        if row["source_file"] not in sources:
            sources[row["source_file"]] = read(ROOT / row["source_file"])
        observed = resolve(sources[row["source_file"]], row["source_key_path"])
        if type(observed) is type(row["value"]) and observed == row["value"]:
            passed += 1
        else:
            failed.append({"source": row["source_file"], "path": row["source_key_path"], "expected": row["value"], "observed": observed})

    # 2. Part A citations against the original artifacts.
    alignment = read(OUT / "number_alignment_2026-11-11.json")
    cited_pass, cited_fail = 0, []
    original = {}

    def walk(x):
        nonlocal cited_pass
        if isinstance(x, dict):
            if {"value", "source_file", "key_path"} <= set(x):
                rel = x["source_file"]
                if rel not in original:
                    original[rel] = read(ROOT / rel)
                value = original[rel]
                for part in x["key_path"].split("/"):
                    value = value[int(part)] if isinstance(value, list) else value[part]
                if value == x["value"]:
                    cited_pass += 1
                else:
                    cited_fail.append({"source": rel, "key_path": x["key_path"], "expected": x["value"], "observed": value})
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(alignment)
    check("partA_every_citation_matches_original_artifact", not cited_fail, {"passed": cited_pass, "failed": cited_fail})
    a3 = alignment["A3_rule_dependent_share_961"]
    for disease in ("GBM", "LUAD", "SKCM"):
        row = a3[disease]
        check(f"partA_A3_{disease}_ratio", row["share"] == row["numerator_rule_dependent_R1"] / row["denominator_R1"])
    a5 = alignment["A5_threshold_sweep"]
    for key in ("retained_R2_0.90_of_0.20", "retained_R3_0.90_of_0.20"):
        check("partA_A5_" + key, a5[key]["fraction"] == a5[key]["numerator"] / a5[key]["denominator"])

    # 3a. Part 0.
    gate = read(OUT / "reproduction_gate_2026-11-11.json")
    check("part0_status_PASS", gate["status"] == "PASS" and gate["fail_count"] == 0, {"pass_count": gate["pass_count"]})

    # 3b. Part B recomputation from plan + checkpoints.
    result_path = OUT / "expression_matched_classification_2026-11-11.json"
    if result_path.is_file():
        import numpy as np
        from scipy import stats

        result = read(result_path)
        plan = read(OUT / "expression_matched_panels_2026-11-11.json")
        stored = read(ROOT / "reports/cpu-run/audit/size_controlled_classification.json")
        cache = {}
        for path in (ROOT / "reports/cpu-run/audit/size_controlled_classification_checkpoint.jsonl", OUT / "expression_matched_checkpoint_2026-11-11.jsonl"):
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    cache[row["panel_hash"]] = row["result"]["macro_f1"]
        for design, block in result["B6_designs"].items():
            rule_rows = plan["designs"]["iii"]["rule_draws"] if design == "iii" else stored["draws"]
            raw = {}
            for rule, row in block["rules"].items():
                pairs = [(cache.get(r["panel_hash"]), cache.get(m["panel_hash"])) for r, m in zip(rule_rows[rule], plan["designs"][design]["matched"][rule])]
                pairs = [p for p in pairs if None not in p]
                if not pairs:
                    continue
                a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
                check(f"partB_{design}_{rule}_pairs_scored", len(pairs) == row["pairs_scored"])
                check(f"partB_{design}_{rule}_diff_mean", np.isclose((a - b).mean(), row["paired_diff_mean"], rtol=0, atol=1e-12))
                check(f"partB_{design}_{rule}_matched_mean", np.isclose(b.mean(), row["matched_null_mean_f1"], rtol=0, atol=1e-12))
                check(f"partB_{design}_{rule}_wilcoxon", np.isclose(stats.wilcoxon(a, b).pvalue, row["wilcoxon_p_raw"], rtol=1e-12, atol=0))
                check(f"partB_{design}_{rule}_percentile", float(np.mean(b < a.mean()) * 100) == row["percentile_rule_mean_in_matched_null"])
                check(f"partB_{design}_{rule}_gap_fraction", row["gap_retained_fraction"] is None or np.isclose(row["matched_gap"] / row["unmatched_gap"], row["gap_retained_fraction"], rtol=0, atol=1e-12))
                raw[rule] = row["wilcoxon_p_raw"]
            ordered = sorted(raw, key=raw.get)
            running = 0.0
            for rank, rule in enumerate(ordered):
                running = max(running, min(1.0, raw[rule] * (len(ordered) - rank)))
                check(f"partB_{design}_{rule}_holm", np.isclose(running, block["rules"][rule].get("wilcoxon_p_holm", -1), rtol=0, atol=1e-15))
        for label, row in result["B6_gene32"].items():
            unique = {r["panel_hash"] for r in plan["designs"][label]["matched"]}
            check(f"partB_{label}_unique_matched_panels", len(unique) == row["matched_unique_panels"], {"unique": len(unique)})
            check(f"partB_{label}_degenerate_flag_consistent", (len(unique) < 20) == str(row["panel_percentile_in_matched_null"]).startswith("NOT_COMPUTED"))
        for item in result["B5_scoring"]["determinism_check"]:
            check("partB_determinism_" + item["panel_hash"][:12], item["identical"])
        sensitivity = read(ROOT / "reports/cpu-run/audit/variant_selection_sensitivity.json")["confirmed_sets"]
        confirmed_union = set().union(*map(set, sensitivity.values()))
        for design in ("primary", "i", "ii", "iii"):
            for rule, rows in plan["designs"][design]["matched"].items():
                check(f"partB_{design}_{rule}_no_repeat_within_panel", all(len(set(r["genes"])) == len(r["genes"]) == 120 for r in rows))
                check(f"partB_{design}_{rule}_null_genes_outside_every_confirmed_set", all(not (set(r["genes"]) & confirmed_union) for r in rows))
    else:
        check("partB_result_present", False, "expression_matched_classification_2026-11-11.json not on disk")

    # 3c. Part D identities where reported.
    d_path = OUT / "second_validator_2026-11-11.json"
    if d_path.is_file():
        d = read(d_path)
        identities = []

        def find(x, path=""):
            if isinstance(x, dict):
                if "straddle_count" in x and "R2_minus_R3_equals_straddle_count" in x and "confirmed_counts" in x:
                    identities.append((path, x))
                for k, v in x.items():
                    find(v, path + "/" + k)

        find(d)
        for path, row in identities:
            counts = row["confirmed_counts"]
            recomputed = counts["R2_highest_pathogenicity"] - counts["R3_lowest_pathogenicity"] == row["straddle_count"]
            check("partD_identity" + path, row["R2_minus_R3_equals_straddle_count"] is True and recomputed)
        check("partD_identity_blocks_found", len(identities) > 0, {"n": len(identities)})

    # 4. Protected inputs.
    for rel, digest in gate["protected_input_sha256"].items():
        check("protected_" + rel, sha(ROOT / rel) == digest)

    payload = {
        "status": "DONE" if not failed and all(c["passed"] for c in checks) else "FAILED",
        "registry_entries": len(paper["registry"]),
        "registry_pass_count": passed, "registry_fail_count": len(failed),
        "check_pass_count": sum(c["passed"] for c in checks), "check_fail_count": sum(not c["passed"] for c in checks),
        "pass_count": passed + sum(c["passed"] for c in checks), "fail_count": len(failed) + sum(not c["passed"] for c in checks),
        "failures": failed + [c for c in checks if not c["passed"]],
        "check_names": [c["name"] for c in checks],
        "limits": "Registry equality verifies transcription against artifacts. Recomputations cover Part A ratios, Part B paired statistics and Part D identities; they do not refit Part C models or redownload Part D sources.",
    }
    with TARGET.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({k: payload[k] for k in ("status", "registry_entries", "registry_pass_count", "registry_fail_count", "check_pass_count", "check_fail_count")}, indent=2))
    for item in payload["failures"][:20]:
        print("FAIL", json.dumps(item)[:300])
    return 0 if payload["fail_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
