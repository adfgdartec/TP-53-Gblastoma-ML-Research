#!/usr/bin/env python3
"""Score the distinct four-gate-gene rule panels with frozen Geneformer."""
from __future__ import annotations

import json

from scripts.run_backbone_comparison import GeneformerCohort, ROOT, now, sha, MODEL_PATH
from scripts.run_pi_revision_analyses import AUDIT, RULES, write_json

INPUT = AUDIT / "reviewer_revision_2026-09-30.json"
OUTPUT = AUDIT / "geneformer_four_gate_rules_2026-09-30.json"


def main() -> int:
    source = json.loads(INPUT.read_text())
    gates = source["geneformer_four_gate_gene_check"]["genes"]
    panels = {
        rule: tuple(sorted(gene for gene, row in gates.items() if row["six_rule_verdicts"][rule]))
        for rule in RULES
    }
    assert panels[RULES[1]] == panels[RULES[4]]
    assert panels[RULES[2]] == panels[RULES[5]]
    cohort = GeneformerCohort()
    scores = {}
    for panel in sorted(set(panels.values())):
        if not panel:
            scores[panel] = {"status": "not_scored_empty_panel"}
        else:
            scores[panel] = {"status": "completed", **cohort.score_panel(list(panel))}
        print(panel, scores[panel], flush=True)
    artifact = {
        "generated_utc": now(),
        "input_artifact": str(INPUT.relative_to(ROOT)),
        "geneformer_checkpoint": str(MODEL_PATH.relative_to(ROOT)),
        "geneformer_checkpoint_sha256": sha(MODEL_PATH / "model.safetensors"),
        "method": "Frozen Geneformer V1-10M mean-pooled embeddings; deterministic logistic probe on the existing patient split; only the four gate genes may enter each panel.",
        "rules": {rule: {"genes": list(panel), **scores[panel]} for rule, panel in panels.items()},
        "interpretation": "Tests downstream Geneformer state classification for rule-selected gate-gene panels. Variant verdicts themselves are backbone independent; this is an internal four-gene sensitivity check, not external replication.",
    }
    write_json(OUTPUT, artifact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
