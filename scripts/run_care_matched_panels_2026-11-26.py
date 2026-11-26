"""Part F step 3: the 120-gene rule-panel comparison on the CARE subsample cohort.

Run from the repo root with .venv-scgpt/bin/python, in order:
  plan    build every panel (never overwritten); no model is run
  score   score every planned panel with the frozen scGPT backbone + probe; resumable
  report  summary, paired differences, Holm-corrected tests

Same design as the 2026-11-11 Neftel run, primary matching design only:
- rule sets: model-eligible R1-R4 sets (250/395/152/246 genes, AlphaMissense, GBM), restricted
  to genes measured in CARE with non-zero training mean and variance;
- pool: model-eligible genes outside every confirmed set (1,171), restricted the same way;
- 200 rule panels of 120 genes per rule (random.Random(1729)), 200 unmatched pool panels;
- each rule panel matched gene by gene to the pool on (log mean, log variance) of CARE training
  cells, Mahalanobis with pooled covariance over the usable eligible universe, greedy without
  replacement (match_panel from the 2026-11-11 script), numpy default_rng(1729);
- scoring: the same Cohort class, probe and seed (1729) as every earlier panel result.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, os, random, subprocess, sys, time, datetime
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports/mentor_revision_2026-11-26"
PLAN = OUT / "care_matched_panels_plan_2026-11-26.json"
CKPT = OUT / "care_matched_panels_checkpoint_2026-11-26.jsonl"
LOG = OUT / "care_matched_panels_score_2026-11-26.log"
RESULT = OUT / "care_matched_panels_2026-11-26.json"
H5AD = ROOT / "data/external/care/care_subsample_2026-11-26.h5ad"
SPLIT = ROOT / "splits/care_patient_splits_2026-11-26.json"
MEM = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
RULES = ["R1", "R2", "R3", "R4"]; N_PANELS = 200; PANEL = 120; SEED = 1729

def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m
sc = load("sc", "scripts/run_size_controlled_classification.py")
def care_cfg():
    cfg = sc.config()
    cfg.update(cell_data_path=str(H5AD.relative_to(ROOT)), split_file=str(SPLIT.relative_to(ROOT)),
               patient_id_column="patient", state_key="state", cpu_threads=1)
    return cfg
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(msg):
    line = f"{datetime.datetime.utcnow().isoformat(timespec='seconds')}Z {msg}"; print(line, flush=True)
    with LOG.open("a") as f: f.write(line + "\n")
def phash(genes): return hashlib.sha256("\n".join(sorted(genes)).encode()).hexdigest()

def plan(_):
    if PLAN.exists(): raise SystemExit(f"{PLAN} exists; plans are never overwritten")
    import anndata as ad
    em = load("em", "scripts/run_expression_matched_classification_2026-11-11.py")
    universe = sc.eligible_universe(sc.config())
    sets = {r: set() for r in RULES}
    for row in csv.DictReader(MEM.open()):
        if row["cohort"] == "GBM_model_eligible" and row["score"] == "AlphaMissense":
            for r in RULES:
                if row[f"in_{r}"] == "1": sets[r].add(row["gene"].upper())
    assert [len(sets[r]) for r in RULES] == [250, 395, 152, 246], [len(sets[r]) for r in RULES]
    pool = [g for g in universe if g not in sets["R2"]]; assert len(pool) == 1171
    data = ad.read_h5ad(H5AD)
    split = json.loads(SPLIT.read_text())["folds"][0]
    train = np.isin(data.obs["patient"].astype(str).to_numpy(), split["train"])
    idx = {g: i for i, g in enumerate(map(str, data.var_names))}
    present = [g for g in universe if g in idx]
    block = data[:, [idx[g] for g in present]].X
    block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
    tr = block[train].astype(np.float64)
    cov = {}
    for j, g in enumerate(present):
        m, v, d = tr[:, j].mean(), tr[:, j].var(), (tr[:, j] > 0).mean()
        if m > 0 and v > 0: cov[g] = {"mean": m, "variance": v, "detection_rate": d, "log_mean": float(np.log(m)), "log_variance": float(np.log(v))}
    usable = set(cov)
    rule_sets = {r: sorted(sets[r] & usable) for r in RULES}; pool_u = sorted(set(pool) & usable)
    names = ["log_mean", "log_variance"]
    allx = np.array([[cov[g][n] for n in names] for g in sorted(usable)])
    inverse = np.linalg.inv(np.cov(allx, rowvar=False))
    sds = {n: float(np.std([cov[g][n] for g in usable])) for n in ("log_mean", "log_variance", "detection_rate")}
    rnd = random.Random(SEED); rng = np.random.default_rng(SEED)
    panels = {r: [sorted(rnd.sample(rule_sets[r], PANEL)) for _ in range(N_PANELS)] for r in RULES}
    panels["pool"] = [sorted(rnd.sample(pool_u, PANEL)) for _ in range(N_PANELS)]
    matched, caliper = {}, {}
    for r in RULES:
        matched[r], caliper[r] = [], 0
        for p in panels[r]:
            chosen, pairs = em.match_panel(p, pool_u, cov, names, inverse, sds, rng)
            matched[r].append(chosen); caliper[r] += sum(x["outside_caliper"] for x in pairs)
    payload = {"panels": panels, "matched": matched, "caliper_violations": caliper,
               "sizes": {"universe": len(universe), "usable_in_CARE": len(usable), **{r: len(rule_sets[r]) for r in RULES}, "pool": len(pool_u)},
               "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (H5AD, SPLIT, MEM)},
               "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
               "generated_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"}
    PLAN.write_text(json.dumps(payload)); print(json.dumps({"sizes": payload["sizes"], "caliper_violations": caliper}, indent=1))

_C = None
def init(cfg):
    global _C
    os.chdir(ROOT)
    from scripts.run_shuffled_control_fast import Cohort
    _C = Cohort(cfg)
def task(genes): return phash(genes), _C.macro_f1(genes, SEED)

def score(args):
    p = json.loads(PLAN.read_text()); done = set()
    if CKPT.exists(): done = {json.loads(l)["panel_hash"] for l in CKPT.read_text().splitlines() if l.strip()}
    queue, seen = [], set(done)
    for grp in ("panels", "matched"):
        for key, lst in p[grp].items():
            for genes in lst:
                h = phash(genes)
                if h not in seen: seen.add(h); queue.append(genes)
    log(f"score start: pending={len(queue)} cached={len(done)} workers={args.workers}")
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=init, initargs=(care_cfg(),)) as pool, CKPT.open("a") as f:
        for i, (h, res) in enumerate(pool.imap(task, queue, chunksize=1), 1):
            f.write(json.dumps({"panel_hash": h, "result": res}) + "\n"); f.flush()
            if i % 25 == 0 or i == len(queue):
                rate = (time.perf_counter() - t0) / i
                log(f"scored {i}/{len(queue)}; {rate:.2f}s per panel aggregate; eta {rate * (len(queue) - i) / 3600:.1f}h")
    log("score end")

def report(_):
    from scipy.stats import wilcoxon, mannwhitneyu
    p = json.loads(PLAN.read_text())
    res = {json.loads(l)["panel_hash"]: json.loads(l)["result"]["macro_f1"] for l in CKPT.read_text().splitlines() if l.strip()}
    f1 = lambda lst: np.array([res[phash(g)] for g in lst])
    rng = np.random.default_rng(SEED); out = {"means": {}, "matched": {}, "unmatched_vs_pool": {}}
    pool = f1(p["panels"]["pool"]); out["means"]["pool"] = float(pool.mean())
    raw_m, raw_u = {}, {}
    for r in RULES:
        a, m = f1(p["panels"][r]), f1(p["matched"][r]); d = a - m
        boots = [rng.choice(d, d.size).mean() for _ in range(10000)]
        out["means"][r] = float(a.mean()); out["means"][f"{r}_matched_null"] = float(m.mean())
        out["matched"][r] = {"mean_paired_difference": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        raw_m[r] = float(wilcoxon(d, alternative="greater").pvalue)
        raw_u[r] = float(mannwhitneyu(a, pool, alternative="greater").pvalue)
        out["unmatched_vs_pool"][r] = {"difference": float(a.mean() - pool.mean())}
    for raw, key in ((raw_m, "matched"), (raw_u, "unmatched_vs_pool")):
        order = sorted(raw, key=raw.get); run = 0
        for k, r in enumerate(order):
            run = max(run, min(1.0, (len(order) - k) * raw[r])); out[key][r]["p_raw"] = raw[r]; out[key][r]["p_holm"] = run
    out["caliper_violations"] = p["caliper_violations"]; out["sizes"] = p["sizes"]
    out["n_scored"] = len(res); out["plan_sha256"] = sha(PLAN)
    out["generated_utc"] = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    RESULT.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan"); s = sub.add_parser("score"); s.add_argument("--workers", type=int, default=6); sub.add_parser("report")
    a = ap.parse_args(); {"plan": plan, "score": score, "report": report}[a.stage](a)
