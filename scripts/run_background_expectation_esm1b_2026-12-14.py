"""E1 (ESM1b part) of criteria_2026-12-14.md. Resumable: `collect` appends per-gene reachable-substitution
damaging shares to a checkpoint (time-boxed), `finalize` writes the tables (new files only).
Usage: python scripts/run_background_expectation_esm1b_2026-12-14.py collect|finalize
"""
from __future__ import annotations
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-12-14"
SUB = ROOT / "data/external/alphamissense_hg19/subset_frozen1082_2026-12-14.tsv"
MEM = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
CKPT = OUT / "background_esm1b_checkpoint_2026-12-14.jsonl"
ESM_T = 7.5
BUDGET = 150
CLASSES = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def cls(ref, alt):
    if ref not in COMP or alt not in COMP or ref == alt:
        return None
    if ref in "AG":
        ref, alt = COMP[ref], COMP[alt]
    return f"{ref}>{alt}"


def load_sv():
    spec = importlib.util.spec_from_file_location("sv", ROOT / "scripts/run_second_validator_2026-11-11.py")
    m = importlib.util.module_from_spec(spec); sys.modules["sv"] = m; spec.loader.exec_module(m); return m


def collect():
    meta = json.loads((OUT / "background_meta_2026-12-14.json").read_text())
    W = {k: v["w"] for k, v in meta["spectrum"].items()}
    sv = load_sv()
    cfg = yaml.safe_load(sv.CONFIG.read_text()); esm = sv.Esm1b(ROOT / cfg["local_path"])
    mem = pd.read_csv(MEM); genes = set(mem[(mem.cohort == "GBM_961")].gene) | set(mem[mem.cohort.isin(["LUAD_961", "SKCM_961"])].gene)
    ev = pd.read_csv(SUB, sep="\t", header=None, names=["gene", "uniprot", "chrom", "pos", "ref", "alt", "pv", "score"])
    ev = ev[ev.gene.isin(genes)]
    done = set()
    if CKPT.exists():
        done = {json.loads(l)["gene"] for l in CKPT.read_text().splitlines() if l.strip()}
    t0 = time.time(); n = 0
    with CKPT.open("a") as out:
        for gene, g in ev.groupby("gene"):
            if gene in done:
                continue
            if time.time() - t0 > BUDGET:
                break
            acc = g.uniprot.iloc[0]
            refs, positions, alt_index, matrix = (None,) * 4
            vals = np.full(len(g), np.nan)
            if acc in esm.members:
                refs, positions, alt_index, matrix = esm.table(acc)
                for i, pv in enumerate(g.pv.values):
                    ref, pos, alt = pv[0], int(pv[1:-1]), pv[-1]
                    if pos in positions and refs[positions[pos]] == ref and alt in alt_index:
                        x = matrix[alt_index[alt], positions[pos]]
                        if np.isfinite(x):
                            vals[i] = -x
            ok = np.isfinite(vals)
            dam = (vals >= ESM_T).astype(float)
            c = [cls(a, b) for a, b in zip(g.ref.values, g.alt.values)]
            rec = {"gene": gene, "accession": acc, "n_events": int(len(g)), "n_mapped": int(ok.sum()),
                   "p_u": float(dam[ok].mean()) if ok.any() else None}
            for name in W:
                w = np.array([W[name].get(x, 0) if x else 0 for x in c], float)
                den = w[ok].sum()
                rec[f"p_s_{name}"] = float((dam * w)[ok].sum() / den) if den > 0 else None
            out.write(json.dumps(rec) + "\n"); n += 1
    total = ev.gene.nunique()
    done_now = len({json.loads(l)["gene"] for l in CKPT.read_text().splitlines() if l.strip()})
    print(f"collected {n} this call; {done_now}/{total} genes done; {round(time.time()-t0,1)} s")


def finalize():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("bg", ROOT / "scripts/run_background_expectation_2026-12-14.py")
    bg = importlib.util.module_from_spec(spec); spec.loader.exec_module(bg)
    rec = pd.DataFrame([json.loads(l) for l in CKPT.read_text().splitlines() if l.strip()]).set_index("gene")
    rec["cov"] = rec.n_mapped / rec.n_events
    mem = pd.read_csv(MEM); mem = mem[mem.score == "ESM1b"]
    rows = []; info = {}
    for cohort, spec_name in (("GBM_961", "GBM"), ("LUAD_961", "LUAD"), ("SKCM_961", "SKCM")):
        m = mem[mem.cohort == cohort].set_index("gene")
        d = m.join(rec, how="left")
        keep = d.p_u.notna() & (d["cov"] >= 0.95)
        info[cohort] = {"genes": len(d), "dropped_no_or_low_mapping": int((~keep).sum()), "dropped_genes": d.index[~keep].tolist()}
        d = d[keep]; k = d.n_variants.values.astype(int)
        for weighting, p in (("uniform", d.p_u.values), ("spectrum", d[f"p_s_{spec_name}"].values)):
            P = {"R1": p, "R4": p, "R2": 1 - (1 - p) ** k, "R3": p ** k}
            obs = {r: d[f"in_{r}"].values.astype(int) for r in ("R1", "R2", "R3", "R4")}
            E = {}
            for r in ("R1", "R2", "R3", "R4"):
                pmf = bg.poibin(P[r]); cdf = np.cumsum(pmf); o = int(obs[r].sum()); E[r] = float(P[r].sum())
                rows.append({"cohort": cohort, "weighting": weighting, "rule": r, "observed": o, "expected_background": round(E[r], 3),
                             "null_lo_2.5": int(np.searchsorted(cdf, 0.025)), "null_hi_97.5": int(np.searchsorted(cdf, 0.975)),
                             "excess": round(o - E[r], 3), "p_upper": float(pmf[o:].sum()), "n_genes": len(d)})
            rows.append({"cohort": cohort, "weighting": weighting, "rule": "fold_R2_over_R3", "observed": round(obs["R2"].sum() / obs["R3"].sum(), 3),
                         "expected_background": round(E["R2"] / E["R3"], 3), "n_genes": len(d)})
    pd.DataFrame(rows).to_csv(OUT / "background_expectation_esm1b_2026-12-14.csv", index=False, mode="x")
    with (OUT / "background_esm1b_meta_2026-12-14.json").open("x") as s:
        json.dump(info, s, indent=2)
    print(pd.DataFrame(rows).to_string()); print({k: (v["genes"], v["dropped_no_or_low_mapping"]) for k, v in info.items()})


if __name__ == "__main__":
    {"collect": collect, "finalize": finalize}[sys.argv[1]]()
