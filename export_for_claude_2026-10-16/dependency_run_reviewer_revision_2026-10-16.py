#!/usr/bin/env python3
"""Reproduce the reviewer-requested common-candidate and four-gene checks."""
from __future__ import annotations

import hashlib
import json
import csv
from collections import defaultdict
from pathlib import Path

from scripts.run_pi_revision_analyses import (
    AUDIT, ROOT, RULES, GBM_JOIN, choose_status, confirmed_sets, frozen_threshold,
    load_am_by_gene, parse_position, short_variant, now, write_json,
)

GBM_CANDIDATES = AUDIT / "vrs_metric.json"
BACKBONE = AUDIT / "backbone_comparison.json"
PATHS = {
    "GBM": GBM_JOIN,
    "LUAD": ROOT / "data/external/cbioportal/luad_tcga_pan_can_atlas_2018/data_mutations.txt",
    "SKCM": ROOT / "data/external/cbioportal/skcm_tcga_pan_can_atlas_2018/data_mutations.txt",
}
GATE = ("TP53", "IDH1", "EGFR", "RPRM")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_variants(path: Path, disease: str, candidates: set[str], am: dict) -> dict:
    observations = defaultdict(int)
    positions = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as stream:
        if disease == "GBM":
            rows = csv.DictReader(stream)
        else:
            rows = csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t")
        for row in rows:
            if disease == "GBM":
                if row.get("alteration_type") != "missense":
                    continue
                gene = (row.get("gene_symbol") or "").upper()
            else:
                if row.get("Variant_Classification") != "Missense_Mutation":
                    continue
                gene = (row.get("Hugo_Symbol") or "").upper()
            if gene not in candidates:
                continue
            variant = short_variant(row.get("HGVSp_Short") or "")
            if not variant:
                continue
            observations[(gene, variant)] += 1
            position = parse_position(row.get("Protein_position") or "", variant)
            if position is not None:
                positions[(gene, variant)] = position
    grouped = defaultdict(list)
    for (gene, variant), count in observations.items():
        if gene in am and variant in am[gene]:
            grouped[gene].append({"variant": variant, "score": am[gene][variant],
                                  "position": positions.get((gene, variant), int(variant[1:-1])),
                                  "patient_count": count})
    for variants in grouped.values():
        variants.sort(key=lambda row: (row["position"], row["variant"]))
    return dict(grouped)


def main() -> int:
    threshold = frozen_threshold()
    vrs = json.loads(GBM_CANDIDATES.read_text())
    backbone = json.loads(BACKBONE.read_text())
    candidates = {row["gene"] for row in vrs["feature_rows"]}
    assert len(candidates) == 1082
    am, _, _ = load_am_by_gene(candidates)
    # The same frozen GBM candidate symbols are requested in each cohort.
    # Missing scored variants remain missing; they are never called negative.
    cohorts = {}
    grouped_by_disease = {}
    for disease, path in PATHS.items():
        grouped = candidate_variants(path, disease, candidates, am)
        grouped_by_disease[disease] = grouped
        eligible = {gene: grouped[gene] for gene in sorted(candidates & grouped.keys())}
        sets = confirmed_sets(eligible, threshold)
        assert sets[RULES[1]] == sets[RULES[4]]
        assert sets[RULES[2]] == sets[RULES[5]]
        counts = {rule: len(sets[rule]) for rule in RULES[:4]}
        minimum = min(counts.values())
        cohorts[disease] = {
            "source": str(path.relative_to(ROOT)),
            "source_sha256": sha256(path),
            "candidate_count": len(candidates),
            "scored_candidate_count": len(eligible),
            "candidate_scoring_coverage": len(eligible) / len(candidates),
            "unscored_candidate_count": len(candidates) - len(eligible),
            "rule_confirmed_counts": counts,
            "fold_spread": max(counts.values()) / minimum if minimum else None,
            "rule_dependent_count": sum(len(set(choose_status(v, threshold).values())) > 1 for v in eligible.values()),
            "multi_variant_count": sum(len(v) > 1 for v in eligible.values()),
            "r2_equals_r5": sets[RULES[1]] == sets[RULES[4]],
            "r3_equals_r6": sets[RULES[2]] == sets[RULES[5]],
        }

    common = set.intersection(*(set(grouped) for grouped in grouped_by_disease.values()))
    common_cohorts = {}
    for disease, grouped in grouped_by_disease.items():
        sets = confirmed_sets({gene: grouped[gene] for gene in sorted(common)}, threshold)
        counts = {rule: len(sets[rule]) for rule in RULES[:4]}
        common_cohorts[disease] = {
            "scored_gene_count": len(common),
            "rule_confirmed_counts": counts,
            "fold_spread": max(counts.values()) / min(counts.values()) if min(counts.values()) else None,
            "rule_dependent_count": sum(len(set(choose_status(grouped[gene], threshold).values())) > 1 for gene in common),
        }

    predictions = vrs["held_out_predictions"]
    confusion = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for row in predictions:
        truth = bool(row["verdict_unstable"])
        predicted = row["no_straddle_probability"] >= 0.5
        confusion["TP" if truth and predicted else "TN" if not truth and not predicted else "FP" if predicted else "FN"] += 1
    held_out = {
        "model": "no_straddle",
        "split": vrs["split"],
        "seed": vrs["seed"],
        "decision_threshold": 0.5,
        "confusion": confusion,
        "accuracy": (confusion["TP"] + confusion["TN"]) / len(predictions),
        "balanced_accuracy": ((confusion["TP"] / (confusion["TP"] + confusion["FN"])) +
                              (confusion["TN"] / (confusion["TN"] + confusion["FP"]))) / 2,
        "auroc": vrs["models"]["no_straddle"]["auroc"],
        "auprc": vrs["models"]["no_straddle"]["auprc"],
        "note": "Held-out genes from the same GBM mutation cohort; rule-defined label derives from the variant scores, so this is not independent biological validation.",
    }
    assert sum(confusion.values()) == vrs["split"]["test_n"]

    gf = backbone["geneformer"]["classification_and_ranking"]
    gf_panel = set(gf["comparison_panel_genes"])
    gf_ranked = {row["gene"] for row in gf["rankings"]}
    gate = {}
    for gene in GATE:
        gbm_variants = grouped_by_disease["GBM"].get(gene, [])
        gate[gene] = {
            "in_geneformer_comparison_panel": gene in gf_panel,
            "geneformer_ranked": gene in gf_ranked,
            "scored_variant_count": len(gbm_variants),
            "six_rule_verdicts": choose_status(gbm_variants, threshold) if gbm_variants else None,
            "note": "Variant verdicts are computed from the frozen GBM mutation and AlphaMissense data; Geneformer only defines the panel membership/ranking.",
        }
    payload = {
        "generated_utc": now(),
        "threshold": threshold,
        "common_candidate_universe": {
            "source": str(GBM_CANDIDATES.relative_to(ROOT)),
            "source_sha256": sha256(GBM_CANDIDATES),
            "gene_count": len(candidates),
            "policy": "Apply the identical frozen GBM 1,082-symbol list to each disease; analyze only candidates with a scored missense variant in that disease and report coverage.",
        },
        "four_distinct_rules": list(RULES[:4]),
        "algebraic_identities": {RULES[4]: RULES[1], RULES[5]: RULES[2]},
        "candidate_restricted_cohorts": cohorts,
        "common_scored_candidate_intersection": {
            "gene_count": len(common),
            "gene_symbols": sorted(common),
            "policy": "Exactly the same frozen GBM candidate symbols with scored missense variants in all three diseases; paired gene universe for the principal cross-disease magnitude comparison.",
            "gene_symbols_sha256": hashlib.sha256("\n".join(sorted(common)).encode()).hexdigest(),
            "cohorts": common_cohorts,
        },
        "held_out_gbm_instability": held_out,
        "geneformer_four_gate_gene_check": {
            "backbone_artifact": str(BACKBONE.relative_to(ROOT)),
            "backbone_artifact_sha256": sha256(BACKBONE),
            "genes": gate,
            "interpretation": "The six variant rules contain no embedding or model output. Their verdicts cannot change when scGPT is replaced with Geneformer on the same variants. This gate check documents panel mapping, not independent cross-backbone replication.",
        },
    }
    write_json(AUDIT / "reviewer_revision_2026-09-30.json", payload)
    print(json.dumps({"cohorts": cohorts, "held_out": held_out, "gate": gate}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
