#!/usr/bin/env python3
"""Create the immutable Part A Claude export and its checked key-number audit."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
import numpy as np
import yaml

from scripts.run_pi_revision_analyses import AUDIT, ROOT, RULES, choose_status, confirmed_sets, frozen_threshold, load_am_by_gene
from scripts.run_reviewer_revision import PATHS, candidate_variants

DATE = "2026-10-01"
EXPORT = ROOT / f"export_for_claude_{DATE}"
AUDIT_OUTPUT = AUDIT / f"part_a_key_numbers_{DATE}.json"
PAPER_OUTPUT = AUDIT / f"paper_ready_numbers_{DATE}.json"
OLD_PAPER = AUDIT / "paper_ready_numbers.json"
REVIEWER = AUDIT / "reviewer_revision_2026-09-30.json"
GENEFORMER = AUDIT / "geneformer_four_gate_rules_2026-09-30.json"
VRS = AUDIT / "vrs_metric.json"
VARIANT = AUDIT / "variant_selection_sensitivity.json"
SIZE = AUDIT / "size_controlled_classification.json"
BACKBONE = AUDIT / "backbone_comparison.json"


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        if isinstance(value, str):
            stream.write(value)
        else:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")


def cohort_stats(grouped: dict, genes: set[str], threshold: float) -> dict:
    subset = {gene: grouped[gene] for gene in sorted(genes)}
    sets = confirmed_sets(subset, threshold)
    assert sets[RULES[1]] == sets[RULES[4]]
    assert sets[RULES[2]] == sets[RULES[5]]
    counts = {rule: len(sets[rule]) for rule in RULES}
    ranges = [max(row["score"] for row in variants) - min(row["score"] for row in variants)
              for variants in subset.values() if len(variants) > 1]
    straddles = sum(min(row["score"] for row in variants) < threshold <= max(row["score"] for row in variants)
                    for variants in subset.values())
    minimum, maximum = min(counts.values()), max(counts.values())
    return {
        "scored_gene_count": len(subset),
        "confirmed_count_by_rule": counts,
        "max_rule_count": maximum,
        "min_rule_count": minimum,
        "fold_spread": maximum / minimum if minimum else "NOT_COMPUTED",
        "r2_vs_r3_jaccard": len(sets[RULES[1]] & sets[RULES[2]]) / len(sets[RULES[1]] | sets[RULES[2]]),
        "multi_variant_fraction": len(ranges) / len(subset),
        "median_within_gene_range_among_multi_variant_genes": float(np.median(ranges)) if ranges else "NOT_COMPUTED",
        "straddle_count": straddles,
        "max_minus_min": maximum - minimum,
        "max_minus_min_equals_straddle_count": maximum - minimum == straddles,
    }


def main() -> None:
    for path in (EXPORT, AUDIT_OUTPUT, PAPER_OUTPUT):
        if path.exists():
            raise FileExistsError(f"Will not overwrite existing output: {path}")
    threshold = frozen_threshold()
    reviewer, geneformer, vrs = read(REVIEWER), read(GENEFORMER), read(VRS)
    variant, size, backbone = read(VARIANT), read(SIZE), read(BACKBONE)
    candidates = {row["gene"] for row in vrs["feature_rows"]}
    assert candidates == set(reviewer["common_candidate_universe"].get("gene_symbols", candidates))
    assert len(candidates) == reviewer["common_candidate_universe"]["gene_count"]
    am, _, _ = load_am_by_gene(candidates)
    grouped = {name: candidate_variants(path, name, candidates, am) for name, path in PATHS.items()}
    common = set.intersection(*(set(values) for values in grouped.values()))
    assert common == set(reviewer["common_scored_candidate_intersection"]["gene_symbols"])
    restricted = {name: cohort_stats(values, set(values), threshold) for name, values in grouped.items()}
    shared = {name: cohort_stats(values, common, threshold) for name, values in grouped.items()}
    for name in PATHS:
        assert restricted[name]["scored_gene_count"] == reviewer["candidate_restricted_cohorts"][name]["scored_candidate_count"]
        assert restricted[name]["fold_spread"] == reviewer["candidate_restricted_cohorts"][name]["fold_spread"]
        assert shared[name]["fold_spread"] == reviewer["common_scored_candidate_intersection"]["cohorts"][name]["fold_spread"]

    held = reviewer["held_out_gbm_instability"]
    test_positive = sum(row["verdict_unstable"] for row in vrs["held_out_predictions"])
    test_negative = len(vrs["held_out_predictions"]) - test_positive
    train_positive = vrs["label_positive_count"] - test_positive
    train_negative = vrs["split"]["train_n"] - train_positive
    features = [row["feature"] for row in vrs["models"]["no_straddle"]["coefficients"] if row["feature"] != "intercept"]
    held_out = {
        "train_n": vrs["split"]["train_n"], "test_n": vrs["split"]["test_n"],
        "train_positive": train_positive, "train_negative": train_negative,
        "test_positive": test_positive, "test_negative": test_negative,
        **held["confusion"], "accuracy": held["accuracy"],
        "balanced_accuracy": held["balanced_accuracy"], "auroc": held["auroc"], "auprc": held["auprc"],
        "features": features,
        "label_definition": "verdict_unstable = 1 iff the six named rule verdicts are not all equal at threshold 0.564; equivalently min scored variant < 0.564 <= max scored variant",
        "source": str(VRS.relative_to(ROOT)),
    }
    assert train_positive + test_positive == vrs["label_positive_count"]
    assert held_out["TP"] + held_out["FN"] == test_positive
    assert held_out["TN"] + held_out["FP"] == test_negative

    panels = {}
    for rule, row in geneformer["rules"].items():
        key = ",".join(row["genes"])
        panel = panels.setdefault(key, {"genes": row["genes"], "panel_size": len(row["genes"]),
                                       "macro_f1": row["macro_f1"], "rules": []})
        assert panel["macro_f1"] == row["macro_f1"]
        panel["rules"].append(rule)
    rprm = reviewer["geneformer_four_gate_gene_check"]["genes"]["RPRM"]
    gate_result = {
        "unique_panels": list(panels.values()),
        "RPRM": {"in_geneformer_comparison_panel": rprm["in_geneformer_comparison_panel"],
                 "geneformer_ranked": rprm["geneformer_ranked"],
                 "status": "no_saved_ranking_row",
                 "reason": "No RPRM row occurs in backbone_comparison.json geneformer.classification_and_ranking.rankings; the filtering mechanism is NOT_COMPUTED."},
    }

    cfg = yaml.safe_load((ROOT / "reports/cpu-run/runtime_week3.yaml").read_text())
    h5ad_path = ROOT / cfg["cell_data_path"]
    vocab_path = ROOT / cfg["vocabulary_path"]
    data = ad.read_h5ad(h5ad_path, backed="r")
    h5ad_genes = {str(gene).upper() for gene in data.var_names}
    data.file.close()
    # scGPT token keys are case-sensitive. Uppercasing them creates false
    # matches such as C9ORF72 and disagrees with the frozen eligibility run.
    vocab = set(read(vocab_path))
    model_eligible = h5ad_genes & vocab
    alias = {"R4_lowest_integer_position": "R4_first_by_coordinate"}
    denominators = {}
    for rule in RULES:
        source_rule = alias.get(rule, rule)
        nominal_set = set(variant["confirmed_sets"][source_rule])
        eligible_count = len(nominal_set & model_eligible)
        assert len(nominal_set) == variant["confirmed_counts"][source_rule]
        assert eligible_count == size["effective_sizes_by_rule"][rule]
        denominators[rule] = {"nominal_confirmed_count": len(nominal_set),
                              "model_eligible_confirmed_count": eligible_count}
    result = {
        "date": DATE, "threshold": threshold,
        "source_paths": [str(p.relative_to(ROOT)) for p in (REVIEWER, GENEFORMER, VRS, VARIANT, SIZE, BACKBONE, h5ad_path, vocab_path)],
        "common_universe": {"universe_size": len(common), "cohorts": shared},
        "frozen_1082_symbol_restriction": {"universe_size": len(candidates), "cohorts": restricted},
        "held_out_vrs": held_out,
        "geneformer_four_gate": gate_result,
        "rule_denominators": denominators,
        "median_range_denominator": "genes with at least two scored variants",
        "jaccard_definition": "intersection/union of R2 and R3 confirmed gene sets",
    }
    write_new(AUDIT_OUTPUT, result)

    paper = read(OLD_PAPER)
    paper["provenance"] = {"generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                           "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                           "supersedes": str(OLD_PAPER.relative_to(ROOT)),
                           "revision_source": str(AUDIT_OUTPUT.relative_to(ROOT))}
    paper["cross_disease"]["status"] = "SUPERSEDED"
    paper["cross_disease"]["reason"] = "Mixed candidate-restricted and genome-wide disease universes; use reviewer_revision_common_universe."
    for key in ("vrs_metric", "CLAIM_8"):
        paper[key]["status"] = "COMPUTED_WITH_CIRCULARITY_CAVEAT"
        paper[key]["reason"] = "No-straddle features still include threshold-derived quantities; threshold-free test is pending Part B."
    paper["reviewer_revision_common_universe"] = {"value": result["common_universe"], "status": "COMPUTED",
                                                 "source": str(AUDIT_OUTPUT.relative_to(ROOT)), "key": "common_universe"}
    paper["reviewer_revision_frozen_1082"] = {"value": result["frozen_1082_symbol_restriction"], "status": "COMPUTED",
                                              "source": str(AUDIT_OUTPUT.relative_to(ROOT)), "key": "frozen_1082_symbol_restriction"}
    paper["reviewer_revision_held_out_vrs"] = {"value": held_out, "status": "COMPUTED_WITH_CIRCULARITY_CAVEAT",
                                              "source": str(AUDIT_OUTPUT.relative_to(ROOT)), "key": "held_out_vrs",
                                              "reason": "The saved no-straddle model still uses threshold-derived features; threshold-free test is pending Part B."}
    paper["reviewer_revision_geneformer_gate"] = {"value": gate_result, "status": "COMPUTED",
                                                  "source": str(AUDIT_OUTPUT.relative_to(ROOT)), "key": "geneformer_four_gate"}
    paper["reviewer_revision_rule_denominators"] = {"value": denominators, "status": "COMPUTED",
                                                     "source": str(AUDIT_OUTPUT.relative_to(ROOT)), "key": "rule_denominators"}
    paper["superseded_2_59x_as_headline"]["replacement"] = str(AUDIT_OUTPUT.relative_to(ROOT))
    write_new(PAPER_OUTPUT, paper)

    sources = [
        ROOT / "docs/REVIEWER_REVISION_RESULTS_2026-09-30.md", REVIEWER, GENEFORMER,
        ROOT / "scripts/run_reviewer_revision.py", ROOT / "scripts/run_geneformer_gate_rules.py",
        PAPER_OUTPUT, SIZE, BACKBONE,
    ]
    EXPORT.mkdir()
    for src in sources:
        dst = EXPORT / ("paper_ready_numbers.json" if src == PAPER_OUTPUT else src.name)
        shutil.copy2(src, dst)
        assert sha(src) == sha(dst)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = [f"Export date: {DATE}", f"Git SHA at export: {git_sha}",
                "Copied files (original path | export name | bytes | SHA-256 | source last-modified ISO time | git SHA):"]
    for src in sources:
        dst = EXPORT / ("paper_ready_numbers.json" if src == PAPER_OUTPUT else src.name)
        mtime = datetime.fromtimestamp(src.stat().st_mtime, timezone.utc).isoformat()
        manifest.append(f"{src.relative_to(ROOT)} | {dst.name} | {src.stat().st_size} | {sha(src)} | {mtime} | {git_sha}")
    write_new(EXPORT / "MANIFEST.txt", "\n".join(manifest) + "\n")

    lines = [f"Source: {AUDIT_OUTPUT.relative_to(ROOT)}", "Values below use exact JSON values; see the JSON for full precision.", ""]
    for section in ("common_universe", "frozen_1082_symbol_restriction"):
        block = result[section]
        lines.append(f"{section}.universe_size = {block['universe_size']}")
        for disease in PATHS:
            prefix = f"{section}.cohorts.{disease}"
            for key in ("scored_gene_count", "max_rule_count", "min_rule_count", "fold_spread",
                        "r2_vs_r3_jaccard", "multi_variant_fraction",
                        "median_within_gene_range_among_multi_variant_genes", "straddle_count",
                        "max_minus_min_equals_straddle_count"):
                lines.append(f"{prefix}.{key} = {block['cohorts'][disease][key]}")
        lines.append("")
    for key, value in held_out.items():
        lines.append(f"held_out_vrs.{key} = {json.dumps(value, sort_keys=True)}")
    lines.append("")
    for index, panel in enumerate(gate_result["unique_panels"]):
        for key, value in panel.items():
            lines.append(f"geneformer_four_gate.unique_panels[{index}].{key} = {json.dumps(value, sort_keys=True)}")
    for key, value in gate_result["RPRM"].items():
        lines.append(f"geneformer_four_gate.RPRM.{key} = {json.dumps(value)}")
    lines.append("")
    for rule in RULES:
        for key, value in denominators[rule].items():
            lines.append(f"rule_denominators.{rule}.{key} = {value}")
    write_new(EXPORT / "KEY_NUMBERS.txt", "\n".join(lines) + "\n")
    print(f"PART A DONE: {EXPORT}")
    print(f"key-number artifact: {AUDIT_OUTPUT.relative_to(ROOT)}")
    print(f"dated paper-ready artifact: {PAPER_OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
