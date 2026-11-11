#!/usr/bin/env python3
"""Part A (mentor review of 10 November 2026): number and provenance alignment.

Reads every requested value from its source artifact (or from git history for
A8) and records it with its JSON key path and source file. Computes nothing new
except ratios and roundings of stored counts, each recorded with its inputs.
Writes reports/mentor_revision_2026-11-11/number_alignment_2026-11-11.json.
Usage: python3 scripts/number_alignment_2026-11-11.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-11-11"
TARGET = OUT / "number_alignment_2026-11-11.json"
M16 = "reports/mentor_revision_2026-10-16"
EXPORT16 = "export_for_claude_2026-10-16"
GATE = "reports/mentor_revision_2026-11-11/reproduction_gate_2026-11-11.json"
REVIEWER = "reports/mentor_revision_2026-11-11/reviewer_revision_2026-09-30_2026-11-11.json"
RULES4 = ["R1_most_recurrent", "R2_highest_pathogenicity", "R3_lowest_pathogenicity", "R4_lowest_integer_position"]
_cache: dict[str, Any] = {}


def load(rel: str) -> Any:
    if rel not in _cache:
        _cache[rel] = json.loads((ROOT / rel).read_text())
    return _cache[rel]


def get(rel: str, path: str) -> dict[str, Any]:
    """Read one value by '/'-separated key path; record file and key path."""
    value: Any = load(rel)
    for part in path.split("/"):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return {"value": value, "source_file": rel, "key_path": path}


def sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def commit_info(sha_: str) -> dict[str, str]:
    line = git("show", "-s", "--format=%H|%aI|%cI|%s", sha_)
    full, author, committer, subject = line.split("|", 3)
    utc = datetime.fromisoformat(author).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"commit": full, "author_date": author, "author_date_utc": utc, "committer_date": committer, "subject": subject}


def scan_numbers(lo: float, hi: float) -> list[dict[str, Any]]:
    hits = []
    files = sorted(set(glob.glob(str(ROOT / "reports/**/*.json"), recursive=True)) | set(glob.glob(str(ROOT / "export_for_claude_*/*.json"))))

    def walk(x: Any, path: str, f: str) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)) and lo <= x < hi:
            hits.append({"file": str(Path(f).relative_to(ROOT)), "key_path": path.lstrip("/"), "value": x})
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{path}/{k}", f)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}", f)

    for f in files:
        if "mentor_revision_2026-11-11" in f:
            continue
        try:
            walk(json.loads(Path(f).read_text()), "", f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return hits


def main() -> int:
    if TARGET.exists():
        raise FileExistsError(TARGET)
    out: dict[str, Any] = {}
    copies = {}
    for name in ("rule_envelope_2026-10-16.json", "rule_dependent_fractions_2026-10-16.json",
                 "provenance_followups_distinct_proteins_2026-10-16.json", "provenance_followups_verified_2026-10-16.json",
                 "nonfm_nomination_controls_2026-10-16.json", "prespecification_timeline_2026-10-16.json",
                 "reproduced_threshold_rule_sweep_2026-10-16.json"):
        copies[name] = {"repo": f"{M16}/{name}", "export": f"{EXPORT16}/{name}",
                        "identical_bytes": sha(f"{M16}/{name}") == sha(f"{EXPORT16}/{name}")}
    out["export_copy_identity"] = copies

    # A1 / A2: folds.
    folds = {}
    for disease in ("GBM", "LUAD", "SKCM"):
        rec = get(GATE, f"results/0.564/{disease}_common/fold_spread_R2_over_R3")
        counts = get(GATE, f"results/0.564/{disease}_common/counts_R1_R2_R3_R4")
        rev = get(REVIEWER, f"common_scored_candidate_intersection/cohorts/{disease}/fold_spread")
        folds[f"{disease}_961"] = {"fold_4dp": round(rec["value"], 4), "fold_2dp": round(rec["value"], 2), "fold_exact": rec["value"],
                                   "R2": counts["value"][1], "R3": counts["value"][2],
                                   "source_file": rec["source_file"], "key_path": rec["key_path"],
                                   "second_source": rev}
        full = get(REVIEWER, f"candidate_restricted_cohorts/{disease}/fold_spread")
        fc = get(REVIEWER, f"candidate_restricted_cohorts/{disease}/rule_confirmed_counts")
        folds[f"{disease}_1082_list"] = {"fold_4dp": round(full["value"], 4), "fold_2dp": round(full["value"], 2), "fold_exact": full["value"],
                                        "R2": fc["value"]["R2_highest_pathogenicity"], "R3": fc["value"]["R3_lowest_pathogenicity"],
                                        "scored_genes": get(REVIEWER, f"candidate_restricted_cohorts/{disease}/scored_candidate_count")["value"],
                                        "source_file": full["source_file"], "key_path": full["key_path"]}
    hits_3272 = scan_numbers(32.715, 32.725)
    out["A1_SKCM_fold_961"] = {**folds["SKCM_961"],
                               "paper_values": [32.72, 32.79],
                               "search_for_32.72": {"range_searched": "[32.715, 32.725) over every numeric value in reports/**/*.json and export_for_claude_*/*.json (excluding this task's folder)",
                                                    "hits": hits_3272, "result": "FOUND" if hits_3272 else "NOT_FOUND_IN_ANY_JSON_ARTIFACT"}}
    out["A2_folds"] = {k: v for k, v in folds.items() if k != "SKCM_961"}

    # A3: rule-dependent share on the 961 universe (R1 ∩ (R2 − R3)) / R1.
    a3 = {}
    for disease in ("GBM", "LUAD", "SKCM"):
        dep = get(GATE, f"results/0.564/{disease}_common/rule_dependent_R1")
        r1 = get(GATE, f"results/0.564/{disease}_common/counts_R1_R2_R3_R4")["value"][0]
        a3[disease] = {"numerator_rule_dependent_R1": dep["value"], "denominator_R1": r1, "share": dep["value"] / r1,
                       "percent_1dp": round(100 * dep["value"] / r1, 1), "source_file": dep["source_file"], "key_path": dep["key_path"],
                       "definition": "R1 genes not in R3 (equals R1 ∩ (R2 − R3) because R3 ⊆ R1 ⊆ R2 with zero envelope violations)"}
        try:
            alt = get(f"{M16}/rule_dependent_fractions_2026-10-16.json", f"cohorts/{disease}_common_961")
            a3[disease]["second_source_block_keys"] = sorted(alt["value"].keys())
        except KeyError:
            pass
    rdf = load(f"{M16}/rule_dependent_fractions_2026-10-16.json")
    a3["rule_dependent_fractions_2026-10-16_cohorts"] = sorted(rdf.get("cohorts", {}).keys())
    a3["paper_values_percent"] = [43.1, 71.9, 90.4]
    out["A3_rule_dependent_share_961"] = a3

    # A4: base rates.
    src = f"{M16}/provenance_followups_distinct_proteins_2026-10-16.json"
    out["A4_base_rates"] = {
        "random_substitutions_distinct_proteins": {k: get(src, f"E1_all_substitutions_distinct_proteins/{k}") for k in ("numerator", "denominator", "fraction", "percent")},
        "random_substitutions_distinct_accessions_count": get(src, "distinct_protein_accessions"),
        "observed_variants": {k: get(src, f"E1_observed_distinct_gene_variant_pairs/{k}") for k in ("numerator", "denominator", "fraction", "percent")},
        "quoted_older_percentages": get(src, "quoted_older_percentages"),
        "superseded_prior_sum": get(src, "prior_gene_labeled_table_sum"),
        "also_on_disk_loader_selected_pool": {k: get(f"{M16}/provenance_followups_verified_2026-10-16.json", f"E1_primary_selected_distinct_proteins/rate/{k}") for k in ("numerator", "denominator", "fraction", "percent")},
        "also_on_disk_loader_selected_pool_accessions": get(f"{M16}/provenance_followups_verified_2026-10-16.json", "E1_primary_selected_distinct_proteins/protein_accessions"),
        "note": "The task names provenance_followups_distinct_proteins_2026-10-16.json; START_HERE/READ_FIRST of 16 October name provenance_followups_verified_2026-10-16.json (loader-selected accessions, 1,714 proteins) as final. Both are reported.",
        "paper_values": {"random_substitutions": "about 43%", "observed": "28.6%"},
    }

    # A5: threshold sweep endpoints and retained counts.
    sweep = "reports/cpu-run/audit/threshold_rule_sweep.json"
    summary = load(sweep)["tab_sweep_summary"]
    cells = load(sweep)["cells"]
    by = {(c["threshold"], c["rule"]): c["confirmed_gene_count"] for c in cells}
    idx = {row["threshold"]: i for i, row in enumerate(summary)}
    a5 = {"source_file": sweep, "reproduced_copy": f"{M16}/reproduced_threshold_rule_sweep_2026-10-16.json",
          "reproduced_copy_tab_equal": load(f"{M16}/reproduced_threshold_rule_sweep_2026-10-16.json")["tab_sweep_summary"] == summary}
    for t in (0.2, 0.9):
        i = idx[t]
        a5[f"t_{t}"] = {"fold_spread": get(sweep, f"tab_sweep_summary/{i}/fold_spread"),
                        "max_confirmed_count": get(sweep, f"tab_sweep_summary/{i}/max_confirmed_count"),
                        "min_confirmed_count": get(sweep, f"tab_sweep_summary/{i}/min_confirmed_count"),
                        "R2_count": by[(t, "R2_highest_pathogenicity")], "R3_count": by[(t, "R3_lowest_pathogenicity")],
                        "fold_definition": "max/min over the six rules (stored); equals R2/R3 at this threshold: "
                                           + str(summary[i]["max_confirmed_count"] == by[(t, "R2_highest_pathogenicity")] and summary[i]["min_confirmed_count"] == by[(t, "R3_lowest_pathogenicity")])}
    a5["retained_R2_0.90_of_0.20"] = {"numerator": by[(0.9, "R2_highest_pathogenicity")], "denominator": by[(0.2, "R2_highest_pathogenicity")],
                                      "fraction": by[(0.9, "R2_highest_pathogenicity")] / by[(0.2, "R2_highest_pathogenicity")]}
    a5["retained_R3_0.90_of_0.20"] = {"numerator": by[(0.9, "R3_lowest_pathogenicity")], "denominator": by[(0.2, "R3_lowest_pathogenicity")],
                                      "fraction": by[(0.9, "R3_lowest_pathogenicity")] / by[(0.2, "R3_lowest_pathogenicity")]}
    a5["cells_key_path"] = "cells[threshold, rule].confirmed_gene_count"
    a5["paper_values"] = {"fold_0.20": 1.89, "fold_0.90": 3.01, "R2": "226 of 740", "R3": "75 of 392"}
    out["A5_threshold_sweep"] = a5

    # A6: random single-variant rule.
    env = f"{M16}/rule_envelope_2026-10-16.json"
    a6 = {}
    for label in ("GBM_frozen_1082", "GBM_common_961", "LUAD_common_961", "SKCM_common_961"):
        base = f"cohorts/{label}/random_single_variant"
        a6[label] = {k: get(env, f"{base}/{k}") for k in ("mean", "p2_5", "p50", "p97_5", "R1_count", "R1_empirical_percentile", "R4_count", "R4_empirical_percentile")}
        r1 = a6[label]["R1_count"]["value"]
        a6[label]["R1_inside_95_range"] = a6[label]["p2_5"]["value"] <= r1 <= a6[label]["p97_5"]["value"]
    a6["settings"] = {k: get(env, k) for k in ("seed", "draws", "threshold", "empirical_percentile_definition")}
    a6["paper_values"] = {"GBM": "mean 287, 95% range 272 to 301", "LUAD": "270 to 313", "SKCM": "266 to 311"}
    out["A6_random_single_variant_rule"] = a6

    # A7: the 32-gene check.
    c32 = "reports/cpu-run/audit/validator_on_32_expression_variance_null.json"
    out["A7_32_gene_check"] = {
        "panel_mean_expression": get(c32, "balance/panel_mean_expression"),
        "pool_mean_expression": get(c32, "balance/pool_mean_expression"),
        "panel_macro_f1": get(c32, "panel/macro_f1_mean"),
        "n_matched_panels": get(c32, "null_distribution/n_draws"),
        "matched_null_mean_macro_f1": get(c32, "null_distribution/mean"),
        "panel_percentile": get(c32, "verdict/panel_percentile"),
        "pool_size": get(c32, "pool_size"),
        "matching_method": get(c32, "provenance/matching_method"),
        "expression_statistics_split": get(c32, "provenance/expression_statistics_split"),
        "split_file": get(c32, "provenance/sources/4"),
        "producer_script": "scripts/run_matched_null.py (named in CLAUDE_RESEARCH_HANDOFF_2026-09-20.txt lines 138-143; working-tree copy has uncommitted edits)",
        "producer_script_git_status": git("status", "--short", "--", "scripts/run_matched_null.py") or "clean",
        "paper_values": {"panel_expression": 0.560, "pool_expression": 0.267, "panel_f1": "about 0.461", "n_panels": 20, "null_mean": 0.481},
        "recomputed_in_part_B": "reports/mentor_revision_2026-11-11/gene_expression_covariates_2026-11-11.json:definition_check_against_32_gene_artifact",
    }

    # A8: prespecification (git history and the 16 October timeline only).
    tl = f"{M16}/prespecification_timeline_2026-10-16.json"
    rows = load(tl)["rows"]
    item_index = {row["item"]: i for i, row in enumerate(rows)}
    gate_add = git("log", "--diff-filter=A", "--format=%H", "--", "gate.py").splitlines()[-1]
    gate_rprm = git("log", "--reverse", "--format=%H", "-S", "RPRM", "--", "gate.py").splitlines()[0]
    thr = git("log", "--reverse", "--format=%H", "-S", "0.564", "--", "config/validator_alphamissense.yaml").splitlines()[0]
    r1 = git("log", "--reverse", "--format=%H", "-S", "most recurrent", "--", "scripts/build_protein_evidence.py").splitlines()[0]
    allrule = git("log", "--diff-filter=A", "--format=%H", "--", "reports/cpu-run/audit/variant_selection_sensitivity.json").splitlines()[-1]
    out["A8_prespecification"] = {
        "a_gate_genes_and_expected_outcomes": {**commit_info(gate_rprm), "path": "gate.py", "command": "git log --reverse -S RPRM -- gate.py",
                                               "file_added_commit": gate_add,
                                               "timeline_row": get(tl, f"rows/{item_index['gate genes and expected outcomes']}/definition/commit")},
        "b_threshold_0.564": {**commit_info(thr), "path": "config/validator_alphamissense.yaml", "command": "git log --reverse -S 0.564 -- config/validator_alphamissense.yaml",
                              "timeline_row": get(tl, f"rows/{item_index['AlphaMissense threshold']}/definition/commit")},
        "c_R1_validator_default": {**commit_info(r1), "path": "scripts/build_protein_evidence.py", "command": "git log --reverse -S 'most recurrent' -- scripts/build_protein_evidence.py",
                                   "timeline_row": get(tl, f"rows/{item_index['R1 default']}/definition/commit")},
        "d_first_all_rule_comparison": {**commit_info(allrule), "path": "reports/cpu-run/audit/variant_selection_sensitivity.json",
                                        "command": "git log --diff-filter=A -- reports/cpu-run/audit/variant_selection_sensitivity.json",
                                        "timeline_first_result": get(tl, f"rows/{item_index['R1 default']}/first_result/path")},
        "c_and_d_same_commit": r1 == allrule,
        "external_registration": get(tl, "external_registration"),
        "registration_search_matches_16_october": get(tl, "registration_search_matches"),
        "registration_recheck_2026_11_11": {
            "commands": ["git log --all -i --grep='prereg\\|osf\\|registration'", "grep -rli 'osf.io|aspredicted|clinicaltrials.gov|preregist' (md/txt/yaml, excluding venvs, data, checkpoint_backups)"],
            "git_log_matches": git("log", "--all", "--format=%H", "-i", "--grep=prereg", "--grep=osf", "--grep=registration").splitlines(),
            "file_matches": ["CLAUDE_PAPER_REWRITE_BRIEF_2026-09-22.txt:164 (wording instruction)", "reports/poster/poster_text.md:16 (poster wording)",
                             "export_for_claude_2026-10-16/task_specification_2026-10-16.txt:10,50 (task wording)",
                             "reports/mentor_revision_2026-10-16/task_specification_2026-10-16.txt (same file)"],
            "result": "EXTERNAL_REGISTRATION: NONE_FOUND (matches are wording in briefs, poster text and task specifications, not registration records)",
        },
        "paper_values": {"gate_genes": "8/10/2026", "R1_default": "9/10/2026, same commit"},
    }

    # A9: instability model.
    vrs = "reports/cpu-run/audit/vrs_metric.json"
    coefs = load(vrs)["models"]["no_straddle"]["coefficients"]
    i_range = next(i for i, c in enumerate(coefs) if c["feature"] == "score_range")
    full_coefs = load(vrs)["models"]["full"]["coefficients"]
    j_range = next(i for i, c in enumerate(full_coefs) if c["feature"] == "score_range")
    hits_any_710 = scan_numbers(7.095, 7.105)
    hits_710 = [h for h in hits_any_710 if "coef" in h["key_path"].lower()]
    out["A9_instability_model"] = {
        "primary_model": get(vrs, "primary_model"),
        "no_straddle_score_range_coefficient": get(vrs, f"models/no_straddle/coefficients/{i_range}/coefficient"),
        "no_straddle_score_range_p": get(vrs, f"models/no_straddle/coefficients/{i_range}/p_value"),
        "full_model_score_range_coefficient": get(vrs, f"models/full/coefficients/{j_range}/coefficient"),
        "full_model_score_range_p": get(vrs, f"models/full/coefficients/{j_range}/p_value"),
        "no_straddle_auroc": get(vrs, "models/no_straddle/auroc"),
        "no_straddle_status": get(vrs, "models/no_straddle/status"),
        "full_status": get(vrs, "models/full/status"),
        "test_accuracy": get(REVIEWER, "held_out_gbm_instability/accuracy"),
        "test_confusion": get(REVIEWER, "held_out_gbm_instability/confusion"),
        "test_n": get(vrs, "split/test_n"),
        "separation_diagnosis": get(vrs, "separation_diagnosis"),
        "search_for_7.10": {"range_searched": "[7.095, 7.105) over every numeric value in reports/**/*.json and export_for_claude_*/*.json; a hit counts only if its key path contains 'coef'",
                            "coefficient_hits": hits_710, "non_coefficient_numeric_hits": len(hits_any_710) - len(hits_710),
                            "non_coefficient_hit_key_paths": sorted({h["key_path"] for h in hits_any_710 if h not in hits_710}),
                            "result": "FOUND" if hits_710 else "NOT_FOUND_AS_A_COEFFICIENT_IN_ANY_JSON_ARTIFACT"},
        "paper_values": {"coefficient": 7.10, "p": 0.14, "accuracy": "426 of 433", "auroc": 0.998},
    }

    # A10: OPC share among ranking cells.
    e2 = f"{M16}/provenance_followups_distinct_proteins_2026-10-16.json"
    opc = get(e2, "E2/OPC_ranking_cells")
    tot = get(e2, "E2/total_ranking_cells")
    out["A10_OPC_share"] = {"OPC_cells": opc, "total_cells": tot, "share": opc["value"] / tot["value"],
                            "percent_1dp": round(100 * opc["value"] / tot["value"], 1),
                            "ranking_split": get(e2, "E2/ranking_split"), "split_file": get(e2, "E2/split_file"),
                            "expression_file": get(e2, "E2/expression_file"),
                            "paper_values": {"current": "14.6%", "earlier_draft": "555 of 3,791"}}

    # A11: non-FM nominators.
    nf = f"{M16}/nonfm_nomination_controls_2026-10-16.json"
    nominators = {}
    folds_list, shares = [], []
    for method in ("PCA_logistic", "Wilcoxon"):
        for size in ("100", "250", "500", "full"):
            base = f"C3/{method}/results/{size}"
            fold = get(nf, f"{base}/fold_spread")
            share = get(nf, f"{base}/rule_dependent_fraction_R1")
            scored = get(nf, f"{base}/scored_genes")["value"]
            band = load(nf)["C3"]["random_lists"]["results_by_scored_size"][str(scored)]["summary"]
            row = {"scored_genes": scored, "fold_spread": fold, "rule_dependent_fraction_R1": share,
                   "random_band_key_path": f"C3/random_lists/results_by_scored_size/{scored}/summary",
                   "random_fold_p2_5_p97_5": [band["fold_spread"]["p2_5"], band["fold_spread"]["p97_5"]],
                   "random_share_p2_5_p97_5": [band["rule_dependent_fraction_R1"]["p2_5"], band["rule_dependent_fraction_R1"]["p97_5"]]}
            row["fold_inside_random_95"] = row["random_fold_p2_5_p97_5"][0] <= fold["value"] <= row["random_fold_p2_5_p97_5"][1]
            row["share_inside_random_95"] = row["random_share_p2_5_p97_5"][0] <= share["value"] <= row["random_share_p2_5_p97_5"][1]
            nominators[f"{method}_{size}"] = row
            folds_list.append(fold["value"]); shares.append(share["value"])
    out["A11_nonfm_nominators"] = {"lists": nominators, "fold_range": [min(folds_list), max(folds_list)],
                                   "rule_dependent_share_range": [min(shares), max(shares)],
                                   "all_inside_random_95_fold": all(r["fold_inside_random_95"] for r in nominators.values()),
                                   "all_inside_random_95_share": all(r["share_inside_random_95"] for r in nominators.values()),
                                   "random_settings": {"draws_per_size": get(nf, "C3/random_lists/draws_per_size"), "seed": get(nf, "C3/random_lists/seed")},
                                   "paper_values": {"fold": "1.77 to 2.58", "share": "24% to 39%", "inside_band": "yes"}}

    out["provenance"] = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "git_sha": git("rev-parse", "HEAD"),
                         "script": "scripts/number_alignment_2026-11-11.py",
                         "sources_sha256": {rel: sha(rel) for rel in sorted(_cache)}}
    with TARGET.open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
