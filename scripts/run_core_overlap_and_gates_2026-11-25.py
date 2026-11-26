"""Part A addition and Part C1 (2026-11-25).

A+: overlap of the rule-independent core (and of R1, R2) between AlphaMissense and
ESM1b in every cohort, plus the cross-validator core. Reads only the committed
Part A membership file; no model output.
C1: the four prespecified gate genes under every rule and every score.
"""
import csv, hashlib, json, collections, datetime, subprocess
SRC = "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
OUT = "reports/mentor_revision_2026-11-25"
import os; os.makedirs(OUT, exist_ok=True)
rows = list(csv.DictReader(open(SRC)))
sets = collections.defaultdict(set)
for r in rows:
    for k in ["R1", "R2", "R3", "R4", "core"]:
        if r[f"in_{k}"] == "1":
            sets[(r["cohort"], r["score"], k)].add(r["gene"])
cohorts = ["GBM_frozen_1082", "GBM_961", "LUAD_961", "SKCM_961", "GBM_model_eligible"]
overlap = []
for c in cohorts:
    for k in ["core", "R1", "R2"]:
        a, e = sets[(c, "AlphaMissense", k)], sets[(c, "ESM1b", k)]
        both = a & e
        overlap.append(dict(cohort=c, set=k, n_AlphaMissense=len(a), n_ESM1b=len(e),
            n_both=len(both), n_AM_only=len(a - e), n_ESM1b_only=len(e - a),
            jaccard=round(len(both) / len(a | e), 4) if a | e else None,
            share_of_AM_retained=round(len(both) / len(a), 4) if a else None))
with open(f"{OUT}/core_overlap_by_validator_2026-11-25.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(overlap[0])); w.writeheader(); w.writerows(overlap)
os.makedirs(f"{OUT}/core_gene_lists_2026-11-25", exist_ok=True)
for c in cohorts:
    for s in ["AlphaMissense", "ESM1b", "AND", "OR"]:
        core = sets[(c, s, "core")]; r2only = sets[(c, s, "R2")] - core
        open(f"{OUT}/core_gene_lists_2026-11-25/{c}_{s}_core.txt", "w").write("\n".join(sorted(core)) + "\n")
        open(f"{OUT}/core_gene_lists_2026-11-25/{c}_{s}_R2only.txt", "w").write("\n".join(sorted(r2only)) + "\n")
    xcore = sets[(c, "AlphaMissense", "core")] & sets[(c, "ESM1b", "core")]
    open(f"{OUT}/core_gene_lists_2026-11-25/{c}_cross_validator_core.txt", "w").write("\n".join(sorted(xcore)) + "\n")
gates = []
for r in rows:
    if r["gene"] in ("TP53", "IDH1", "EGFR", "RPRM"):
        place = "core" if r["in_core"] == "1" else ("R2-only" if r["in_R2"] == "1" else "none")
        gates.append(dict(gene=r["gene"], cohort=r["cohort"], score=r["score"], n_variants=r["n_variants"],
            score_min=r["score_min"], score_max=r["score_max"], straddles=r["straddles"],
            **{k: r[f"in_{k}"] for k in ["R1", "R2", "R3", "R4"]}, placement=place))
gates.sort(key=lambda d: (d["gene"], d["cohort"], d["score"]))
with open(f"{OUT}/gate_genes_every_rule_2026-11-25.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(gates[0])); w.writeheader(); w.writerows(gates)
json.dump(dict(script=__file__, source=SRC,
    source_sha256=hashlib.sha256(open(SRC, "rb").read()).hexdigest(),
    git_sha=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    generated_utc=datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"),
    open(f"{OUT}/provenance_core_overlap_and_gates_2026-11-25.json", "w"), indent=1)
