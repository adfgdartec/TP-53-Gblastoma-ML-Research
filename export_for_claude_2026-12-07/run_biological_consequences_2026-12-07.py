"""Part A of the final mentor round (7 December 2026): what the rule changes biologically.

A1 driver membership per rule, cohort and validator, with reasons for drivers absent
   from the scored universe.
A2 top-ranked scGPT (and Geneformer) candidates: verdict per rule.
A3 Neftel cell-state reading of each confirmed set.
A4 Neftel genotype-state anchor genes (EGFR, PDGFRA, CDK4, NF1).
A5 MSigDB Hallmark over-representation per confirmed set.

Inputs are read only; nothing older is edited. Outputs go to
reports/mentor_revision_2026-12-07/ with suffix _2026-12-07 and are never overwritten.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-12-07"
SUFFIX = "_2026-12-07"
MEMBERSHIP = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
BAILEY = ROOT / "data/external/bailey2018/NIHMS948705-supplement-8.xlsx"
INTOGEN = ROOT / "data/external/intogen/Unfiltered_drivers.tsv"
BACKBONE = ROOT / "reports/cpu-run/audit/backbone_comparison.json"
CANDIDATES = ROOT / "data/pilot/internal_candidate_universe.jsonl"
CONFIG = ROOT / "reports/cpu-run/runtime_week3.yaml"
CARE_MP = ROOT / "data/external/care/annotations/GBM-CARE-WT-main/data/nomura_supptables.xlsx"
HALLMARK = ROOT / "data/external/care/annotations/GBM-CARE-WT-main/data/msigdb/h.all.v7.4.symbols.gmt"
COHORTS = {"GBM_frozen_1082": "GBM", "GBM_961": "GBM", "LUAD_961": "LUAD", "SKCM_961": "SKCM"}
SCORES = ("AlphaMissense", "ESM1b")
SETS = ("R1", "R2", "R3", "R4", "core", "R2only")
STATES = ("AC", "MES", "NPC", "OPC")
ANCHORS = {"EGFR": "AC", "PDGFRA": "OPC", "CDK4": "NPC", "NF1": "MES"}
THRESH = {"AlphaMissense": 0.564, "ESM1b": 7.5}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        for b in iter(lambda: s.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_new(path: Path, text: str) -> None:
    with path.open("x") as s:
        s.write(text)


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def driver_lists() -> dict[str, dict[str, set[str]]]:
    raw = pd.read_excel(BAILEY, sheet_name="Table S1", header=None)
    h = next(i for i in range(10) if "Gene" in [str(x) for x in raw.iloc[i].tolist()])
    b = raw.iloc[h + 1:].copy()
    b.columns = raw.iloc[h]
    it = pd.read_csv(INTOGEN, sep="\t", low_memory=False)
    it = it[(it["DRIVER"].astype(str) == "True") & (it["FILTER"] == "PASS")]
    out = {}
    for cancer in ("GBM", "LUAD", "SKCM"):
        types = ["SKCM", "MEL"] if cancer == "SKCM" else [cancer]
        out[cancer] = {
            "Bailey_cancer": set(b.loc[b["Cancer"] == cancer, "Gene"].astype(str)),
            "Bailey_PANCAN": set(b.loc[b["Cancer"] == "PANCAN", "Gene"].astype(str)),
            "IntOGen_cancer": set(it.loc[it["CANCER_TYPE"].isin(types), "SYMBOL"].astype(str)),
        }
    return out


def membership() -> pd.DataFrame:
    m = pd.read_csv(MEMBERSHIP)
    m["in_R2only"] = ((m["in_R2"] == 1) & (m["in_core"] == 0)).astype(int)
    return m


def set_genes(m: pd.DataFrame, cohort: str, score: str) -> dict[str, set[str]]:
    s = m[(m.cohort == cohort) & (m.score == score)]
    return {k: set(s.loc[s[f"in_{k}"] == 1, "gene"]) for k in SETS} | {"universe": set(s.gene)}


def variant_share_above(data, cohort_key: str, score: str, gene: str) -> float | None:
    import importlib
    rd = sys.modules["rule_data_2026_11_23"]
    rows = rd.scored(data, cohort_key, score).get(gene)
    if not rows:
        return None
    t = THRESH[score]
    return float(np.mean([r["score"] >= t for r in rows]))


def load_rule_data():
    spec = importlib.util.spec_from_file_location("rule_data_2026_11_23", ROOT / "scripts/rule_data_2026-11-23.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rule_data_2026_11_23"] = mod
    spec.loader.exec_module(mod)
    return mod.load()


def neftel_context():
    import anndata as ad
    import yaml

    cfg = yaml.safe_load(CONFIG.read_text())
    cand = {json.loads(l)["gene"].upper() for l in CANDIDATES.read_text().splitlines() if l.strip()}
    vocab = {g.upper() for g in json.loads((ROOT / cfg["vocabulary_path"]).read_text())}
    data = ad.read_h5ad(ROOT / cfg["cell_data_path"], backed="r")
    var = [str(g).upper() for g in data.var_names]
    return cfg, cand, vocab, data, var


def state_means(cfg, data, var, genes: list[str]):
    spec = importlib.util.spec_from_file_location("em_2026_11_11", ROOT / "scripts/run_expression_matched_classification_2026-11-11.py")
    em = importlib.util.module_from_spec(spec)
    sys.modules["em_2026_11_11"] = em
    spec.loader.exec_module(em)
    patients = data.obs[str(cfg["patient_id_column"])].astype(str).to_numpy()
    states = data.obs[str(cfg["state_key"])].astype(str).to_numpy()
    mask = em.train_mask_for(ROOT / cfg["split_file"], patients)
    index = {g: i for i, g in enumerate(var)}
    present = [g for g in genes if g in index]
    pos = [index[g] for g in present]
    order = np.argsort(pos)
    block = np.asarray(data.X[:, [pos[i] for i in order]], dtype=np.float64)
    cols = np.empty_like(block)
    cols[:, order] = block
    tr = cols[mask]
    st = states[mask]
    means = {s: tr[st == s].mean(axis=0) for s in STATES}
    out = {}
    for i, g in enumerate(present):
        vals = {s: float(means[s][i]) for s in STATES}
        ranked = sorted(vals, key=vals.get, reverse=True)
        out[g] = {"means": vals, "dominant": ranked[0], "margin": vals[ranked[0]] - vals[ranked[1]],
                  "zero_in_all_states": all(v == 0 for v in vals.values())}
    return out, {"n_training_cells": int(mask.sum()), "cells_per_state": {s: int((st == s).sum()) for s in STATES},
                 "split_file": cfg["split_file"], "cell_data_path": cfg["cell_data_path"]}


def care_programs() -> dict[str, set[str]]:
    d = pd.read_excel(CARE_MP, sheet_name="TableS2", header=None)
    hdr = next(i for i in range(10) if str(d.iloc[i, 0]).startswith("MP_"))
    progs = {}
    for c in range(d.shape[1]):
        name = str(d.iloc[hdr, c])
        progs[name] = {str(x).upper() for x in d.iloc[hdr + 1:, c].dropna()}
    return progs


def hallmark() -> dict[str, set[str]]:
    sets = {}
    for line in HALLMARK.read_text().splitlines():
        parts = line.split("\t")
        sets[parts[0]] = {p.upper() for p in parts[2:] if p}
    return sets


def bh(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def jaccard(a: set, b: set) -> float | None:
    return len(a & b) / len(a | b) if a | b else None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    targets = {k: OUT / f"{k}{SUFFIX}.csv" for k in ("A1_driver_membership", "A1_driver_absence", "A2_top_ranked", "A3_gene_states", "A3_set_states", "A4_anchors", "A5_hallmark")}
    result_path = OUT / f"biological_consequences{SUFFIX}.json"
    for p in [result_path, *targets.values()]:
        if p.exists():
            raise FileExistsError(p)
    m = membership()
    drivers = driver_lists()
    data = load_rule_data()
    cfg, cand, vocab, adata, var = neftel_context()
    varset = set(var)
    cohort_key = {"GBM_frozen_1082": "GBM", "GBM_961": "GBM", "LUAD_961": "LUAD", "SKCM_961": "SKCM"}

    # ---------------------------------------------------------------- A1
    a1, absent = [], []
    summary_a1 = {}
    for cohort, cancer in COHORTS.items():
        for score in SCORES:
            sg = set_genes(m, cohort, score)
            for lst, genes in drivers[cancer].items():
                scored = sorted(genes & sg["universe"])
                summary_a1[f"{cohort}|{score}|{lst}"] = {
                    "drivers_in_list": len(genes), "drivers_scored": len(scored),
                    **{f"in_{k}": sum(g in sg[k] for g in scored) for k in SETS}}
                for g in scored:
                    row = m[(m.cohort == cohort) & (m.score == score) & (m.gene == g)].iloc[0]
                    a1.append({"cohort": cohort, "score": score, "list": lst, "gene": g, "n_variants": int(row.n_variants),
                               "score_min": row.score_min, "score_max": row.score_max,
                               "share_at_or_above_threshold": variant_share_above(data, cohort_key[cohort], score, g),
                               **{f"in_{k}": int(g in sg[k]) for k in SETS}})
                if score == "AlphaMissense":
                    for g in sorted(genes - sg["universe"]):
                        gu = g.upper()
                        if gu not in cand:
                            reason = "not in candidate universe (internal_candidate_universe.jsonl)"
                        elif cohort == "GBM_frozen_1082" or cohort.endswith("961"):
                            reason = ("in candidate universe; no AlphaMissense-scored observed missense variant in this cohort"
                                      if cohort == "GBM_frozen_1082" else
                                      "in candidate universe; not scored in all three cohorts (outside the 961-gene universe)")
                        absent.append({"cohort": cohort, "list": lst, "gene": g, "reason": reason,
                                       "in_neftel_matrix": gu in varset, "in_scgpt_vocab": gu in vocab})
    pd.DataFrame(a1).to_csv(targets["A1_driver_membership"], index=False, mode="x")
    pd.DataFrame(absent).to_csv(targets["A1_driver_absence"], index=False, mode="x")
    absence_counts = Counter((r["cohort"], r["list"], r["reason"]) for r in absent)

    # ---------------------------------------------------------------- A2
    bb = json.loads(BACKBONE.read_text())
    rankings = {"scGPT": bb["scgpt_reference"]["rankings"], "Geneformer": bb["geneformer"]["classification_and_ranking"]["rankings"]}
    a2_rows, a2 = [], {}
    for backbone, rows in rankings.items():
        best = {}
        for r in rows:
            g = r["gene"].upper()
            key = (r["rank"], -r["score"])
            if g not in best or key < best[g][0]:
                best[g] = (key, r["state"])
        overall = sorted(best, key=lambda g: (best[g][0], g))
        per_state = defaultdict(list)
        for r in sorted(rows, key=lambda r: (r["state"], r["rank"])):
            per_state[r["state"]].append(r["gene"].upper())
        for score in SCORES:
            sg = set_genes(m, "GBM_frozen_1082", score)
            scored_order = [g for g in overall if g in sg["universe"]]
            entry = {"ranked_genes": len(overall), "ranked_genes_with_scored_variant": len(scored_order), "by_k": {}}
            for k in (10, 20, 50, len(scored_order)):
                top = set(scored_order[:k])
                conf = {s: sorted(top & sg[s]) for s in SETS}
                entry["by_k"][str(k)] = {
                    "n": len(top),
                    "confirmed": {s: len(v) for s, v in conf.items()},
                    "jaccard": {f"{a}_{b}": jaccard(set(conf[a]), set(conf[b])) for a, b in combinations(("R1", "R2", "R3", "R4", "core"), 2)},
                    "R1_not_core": sorted(set(conf["R1"]) - set(conf["core"])),
                    "R2_not_core": sorted(set(conf["R2"]) - set(conf["core"])),
                }
                a2_rows.append({"backbone": backbone, "score": score, "k": k, "n": len(top), **{f"confirmed_{s}": len(v) for s, v in conf.items()},
                                "R1_not_core": ";".join(entry["by_k"][str(k)]["R1_not_core"]),
                                "R2_not_core": ";".join(entry["by_k"][str(k)]["R2_not_core"])})
            def first_change(rule):
                for i, g in enumerate(scored_order, 1):
                    if (g in sg[rule]) != (g in sg["core"]):
                        return {"rank_among_scored": i, "gene": g, "overall_rank_position": overall.index(g) + 1}
                return None
            entry["first_verdict_change_R1_vs_core"] = first_change("R1")
            entry["first_verdict_change_R2_vs_core"] = first_change("R2")
            entry["per_state_top10"] = {}
            for state, genes in per_state.items():
                top = [g for g in genes[:10]]
                entry["per_state_top10"][state] = {
                    "genes": top, "scored": [g for g in top if g in sg["universe"]],
                    "confirmed": {s: sorted(set(top) & sg[s]) for s in SETS}}
            entry["overall_order_first_20_scored"] = scored_order[:20]
            a2[f"{backbone}|{score}"] = entry
    pd.DataFrame(a2_rows).to_csv(targets["A2_top_ranked"], index=False, mode="x")

    # ---------------------------------------------------------------- A3
    frozen_genes = sorted(set(m.loc[m.cohort == "GBM_frozen_1082", "gene"]))
    smeans, sprov = state_means(cfg, adata, var, [g.upper() for g in frozen_genes])
    progs = care_programs()
    state_prog = {"AC": "MP_4_AC", "MES": "MP_6_MES", "NPC": "MP_7_NPC", "OPC": "MP_2_OPC"}
    gene_rows = []
    for g in frozen_genes:
        s = smeans.get(g.upper())
        gene_rows.append({"gene": g, "in_neftel_matrix": s is not None,
                          **({f"mean_{k}": s["means"][k] for k in STATES} if s else {}),
                          "dominant_state": s["dominant"] if s and not s["zero_in_all_states"] else None,
                          "margin": s["margin"] if s else None,
                          **{f"CARE_{k}": int(g.upper() in progs[state_prog[k]]) for k in STATES}})
    pd.DataFrame(gene_rows).to_csv(targets["A3_gene_states"], index=False, mode="x")
    dom = {r["gene"]: r["dominant_state"] for r in gene_rows}
    a3, set_rows = {}, []
    for score in SCORES:
        sg = set_genes(m, "GBM_frozen_1082", score)
        comp = {}
        for name in (*SETS, "universe"):
            c = Counter(dom[g] for g in sg[name] if dom.get(g))
            care = {k: sum(g.upper() in progs[state_prog[k]] for g in sg[name]) for k in STATES}
            n = sum(c.values())
            comp[name] = {"n_with_state": n, "n_without_state": len(sg[name]) - n,
                          "counts": {k: c.get(k, 0) for k in STATES},
                          "shares": {k: (c.get(k, 0) / n if n else None) for k in STATES},
                          "order": sorted(STATES, key=lambda k: (-c.get(k, 0), k)),
                          "CARE_program_members": care}
            set_rows.append({"score": score, "set": name, "n": len(sg[name]), "n_with_state": n,
                             **{k: c.get(k, 0) for k in STATES}, "most_common": comp[name]["order"][0],
                             **{f"CARE_{k}": care[k] for k in STATES}})
        table = np.array([[comp["core"]["counts"][k] for k in STATES], [comp["R2only"]["counts"][k] for k in STATES]])
        keep = table.sum(axis=0) > 0
        chi = stats.chi2_contingency(table[:, keep])
        a3[score] = {"composition": comp, "chi_square_core_vs_R2only": {"statistic": float(chi[0]), "p": float(chi[1]), "dof": int(chi[2]),
                     "min_expected": float(chi[3].min())},
                     "most_common_by_set": {k: comp[k]["order"][0] for k in SETS},
                     "state_order_identical_across_R1_R4_core": len({tuple(comp[k]["order"]) for k in ("R1", "R2", "R3", "R4", "core")}) == 1}
    pd.DataFrame(set_rows).to_csv(targets["A3_set_states"], index=False, mode="x")

    # ---------------------------------------------------------------- A4
    a4_rows = []
    for g, state in ANCHORS.items():
        for cohort in COHORTS:
            for score in ("AlphaMissense", "ESM1b", "AND", "OR"):
                row = m[(m.cohort == cohort) & (m.score == score) & (m.gene == g)]
                if len(row):
                    r = row.iloc[0]
                    a4_rows.append({"gene": g, "linked_state": state, "cohort": cohort, "score": score, "in_list": True,
                                    "n_variants": int(r.n_variants), "score_min": r.score_min, "score_max": r.score_max,
                                    **{f"in_{k}": int(r[f'in_{k}']) for k in SETS}, "reason_absent": None})
                else:
                    gu = g.upper()
                    reason = ("not in candidate universe" if gu not in cand else
                              "in candidate universe; no scored observed missense variant (or outside the 961 universe)")
                    a4_rows.append({"gene": g, "linked_state": state, "cohort": cohort, "score": score, "in_list": False,
                                    "reason_absent": reason, "in_neftel_matrix": gu in varset, "in_scgpt_vocab": gu in vocab})
    pd.DataFrame(a4_rows).to_csv(targets["A4_anchors"], index=False, mode="x")

    # ---------------------------------------------------------------- A5
    hm = hallmark()
    a5_rows, a5 = [], {}
    for score in SCORES:
        sg = set_genes(m, "GBM_frozen_1082", score)
        U = {g.upper() for g in sg["universe"]}
        sig = {}
        for name in SETS:
            S = {g.upper() for g in sg[name]}
            rows = []
            for term, members in hm.items():
                K = len(members & U)
                if K == 0:
                    continue
                k = len(members & S)
                p = stats.hypergeom.sf(k - 1, len(U), K, len(S)) if k else 1.0
                rows.append({"term": term, "overlap": k, "term_in_universe": K, "set_size": len(S), "universe": len(U),
                             "expected": K * len(S) / len(U), "p": float(p)})
            q = bh([r["p"] for r in rows])
            for r, qq in zip(rows, q):
                r["fdr"] = qq
                a5_rows.append({"score": score, "set": name, **r})
            rows.sort(key=lambda r: (r["p"], r["term"]))
            sig[name] = {r["term"] for r in rows if r["fdr"] < 0.05}
            a5.setdefault(score, {})[name] = {"top10": rows[:10], "significant_fdr_0.05": sorted(sig[name])}
        a5[score]["significant_in_one_rule_only"] = {
            f"{a}_not_{b}": sorted(sig[a] - sig[b]) for a in SETS for b in SETS if a != b and sig[a] - sig[b]}
    pd.DataFrame(a5_rows).to_csv(targets["A5_hallmark"], index=False, mode="x")

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(),
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (MEMBERSHIP, BAILEY, INTOGEN, BACKBONE, CANDIDATES, CARE_MP, HALLMARK)},
        "definitions": {
            "core": "intersection of R1-R6 (equals R3) from rule_membership_2026-11-23.csv",
            "R2only": "in R2 and not in the core",
            "driver_lists": "Bailey 2018 Table S1 Cancer = cohort cancer / PANCAN; IntOGen DRIVER = True and FILTER = PASS, CANCER_TYPE as in driver_test_criteria_addendum_2026-11-25.md",
            "A2_ranking": "backbone_comparison.json scgpt_reference.rankings (91-gene panel, validator_off, seed 17; one rank per state) and geneformer rankings; overall order = each gene's best per-state rank, ties by higher score",
            "A3_state": "state with the largest mean of the probe's log-normalised expression over training-patient cells (split from runtime_week3.yaml); margin = largest minus second-largest state mean",
            "A3_published_lists": "Neftel 2019 meta-module tables are not on disk: NOT_COMPUTED. Added instead: CARE malignant metaprograms (Nomura 2025 Table S2) MP_4_AC, MP_6_MES, MP_7_NPC, MP_2_OPC",
            "A5": "one-sided hypergeometric of each set against the scored GBM frozen universe, MSigDB Hallmark v7.4 (CARE repository copy), Benjamini-Hochberg within each set",
        },
        "A1": {"summary": summary_a1, "absent_counts": {"|".join(k): v for k, v in sorted(absence_counts.items())}},
        "A2": a2,
        "A3": {"provenance": sprov, "results": a3},
        "A4": {"rows": a4_rows},
        "A5": a5,
        "outputs": {k: str(v.relative_to(ROOT)) for k, v in targets.items()},
    }
    write_new(result_path, json.dumps(payload, indent=2, sort_keys=True, default=lambda o: None) + "\n")
    print("wrote", result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
