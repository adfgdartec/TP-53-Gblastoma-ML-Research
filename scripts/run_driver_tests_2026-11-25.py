"""Part B (criteria e3f1c45a and addendum 92ea1085) and Part C2 (criteria d89371ab).

B1  Criterion 1: precision and recall of R1, R2, R3 (= core) and core+R2-only against the
    Bailey 2018 cancer-specific driver list, per cohort; also Bailey PANCAN and IntOGen (added).
B2  Criterion 2: share of each set unchanged when AlphaMissense is replaced by ESM1b.
B3  Criterion 3: percentile of each set's size and driver precision within the random
    single-variant rule (1,000 draws, seed 1729; one scored variant per gene, uniform).
B4  Added enrichment test: one-sided Fisher exact for core and R2-only vs scored genes in
    neither, Holm-corrected across the table.
C2  Narrow-range gate genes, exactly per gate_criteria_2026-11-23.md.
Reads only the committed membership file, the rule-data loader and the two driver files.
"""
from __future__ import annotations
import csv, hashlib, json, math, random, subprocess, sys, datetime
from collections import defaultdict
from pathlib import Path
import openpyxl
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/mentor_revision_2026-11-25"
MEM = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
BAILEY = ROOT / "data/external/bailey2018/NIHMS948705-supplement-8.xlsx"
INTOGEN = ROOT / "data/external/intogen/Unfiltered_drivers.tsv"
COHORT_CANCER = {"GBM_frozen_1082": "GBM", "GBM_961": "GBM", "LUAD_961": "LUAD", "SKCM_961": "SKCM"}
DATA_COHORT = {"GBM_frozen_1082": "GBM", "GBM_961": "GBM", "LUAD_961": "LUAD", "SKCM_961": "SKCM"}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

# ---- driver lists
ws = openpyxl.load_workbook(BAILEY, read_only=True)["Table S1"]
rows = list(ws.iter_rows(values_only=True))
hdr = next(i for i, r in enumerate(rows) if r and r[0] == "Gene")
bailey = defaultdict(set)
for r in rows[hdr + 1:]:
    if r and r[0] and r[1]:
        bailey[str(r[1]).strip()].add(str(r[0]).strip().upper())
bailey_any = set().union(*bailey.values())
intogen = defaultdict(set)
for r in csv.DictReader(INTOGEN.open(), delimiter="\t"):
    if r["DRIVER"] == "True" and r["FILTER"] == "PASS":
        intogen[r["CANCER_TYPE"]].add(r["SYMBOL"].upper())
INTO_MAP = {"GBM": {"GBM"}, "LUAD": {"LUAD"}, "SKCM": {"SKCM", "MEL"}}
def lists_for(cancer):
    return {"Bailey_cancer": bailey[cancer], "Bailey_PANCAN": bailey["PANCAN"],
            "IntOGen_cancer": set().union(*(intogen[c] for c in INTO_MAP[cancer]))}

# ---- membership
mem = defaultdict(lambda: defaultdict(set)); scored_genes = defaultdict(set); info = {}
for r in csv.DictReader(MEM.open()):
    key = (r["cohort"], r["score"]); scored_genes[key].add(r["gene"])
    info[(r["cohort"], r["score"], r["gene"])] = r
    for k in ("R1", "R2", "R3", "R4", "core"):
        if r[f"in_{k}"] == "1": mem[key][k].add(r["gene"])

def sets_for(key):
    m = mem[key]; core = m["core"]; r2only = m["R2"] - core
    return {"R1": m["R1"], "R2": m["R2"], "R3_core": core, "core_plus_R2only": m["R2"], "R2only": r2only, "R4": m["R4"]}

def fisher_greater(a, b, c, d):
    """P(X >= a) for 2x2 [[a,b],[c,d]], hypergeometric."""
    n1, n2, k = a + b, c + d, a + c; N = n1 + n2
    tot = math.comb(N, k)
    return min(1.0, sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / tot)

def odds(a, b, c, d):
    a, b, c, d = (x + 0.5 for x in (a, b, c, d)); o = a * d / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return o, math.exp(math.log(o) - 1.96 * se), math.exp(math.log(o) + 1.96 * se)

# ---- B1 + B2
b1, b4 = [], []
for cohort, cancer in COHORT_CANCER.items():
    for score in ("AlphaMissense", "ESM1b"):
        key = (cohort, score); univ = scored_genes[key]; S = sets_for(key)
        for lname, L in lists_for(cancer).items():
            Lu = L & univ
            for sname in ("R1", "R2", "R3_core", "R4", "R2only"):
                s = S[sname]; tp = len(s & Lu)
                b1.append(dict(cohort=cohort, score=score, driver_list=lname, set=sname, set_size=len(s),
                    drivers_in_universe=len(Lu), drivers_in_set=tp,
                    precision=round(tp / len(s), 4) if s else None, recall=round(tp / len(Lu), 4) if Lu else None,
                    universe_base_rate=round(len(Lu) / len(univ), 4)))
            neither = univ - S["R2"]
            for sname in ("R3_core", "R2only"):
                s = S[sname]; a = len(s & Lu); b = len(s) - a; c = len(neither & Lu); d = len(neither) - c
                o, lo, hi = odds(a, b, c, d)
                b4.append(dict(cohort=cohort, score=score, driver_list=lname, set=sname, a_set_driver=a, b_set_nondriver=b,
                    c_neither_driver=c, d_neither_nondriver=d, odds_ratio=round(o, 3), or_lo=round(lo, 3), or_hi=round(hi, 3),
                    p_one_sided=fisher_greater(a, b, c, d)))
m = len(b4)
order = sorted(range(m), key=lambda i: b4[i]["p_one_sided"]); running = 0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * b4[i]["p_one_sided"])); b4[i]["p_holm"] = running
b2 = []
for cohort in COHORT_CANCER:
    A, E = sets_for((cohort, "AlphaMissense")), sets_for((cohort, "ESM1b"))
    for sname in ("R1", "R2", "R3_core", "R4", "R2only"):
        a, e = A[sname], E[sname]
        b2.append(dict(cohort=cohort, set=sname, n_AM=len(a), n_ESM1b=len(e), n_both=len(a & e),
            share_AM_retained=round(len(a & e) / len(a), 4) if a else None,
            jaccard=round(len(a & e) / len(a | e), 4) if a | e else None))

# ---- B3 random single-variant rule (AlphaMissense, variant-level)
def run_b3():
    import importlib.util, types
    try:
        import scipy.stats  # noqa: F401  (only spearmanr is imported by the loader's module; loading never calls it)
    except ModuleNotFoundError:
        _sc = types.ModuleType("scipy"); _st = types.ModuleType("scipy.stats")
        def _unavailable(*a, **k): raise RuntimeError("scipy not installed")
        _st.spearmanr = _unavailable; _sc.stats = _st; sys.modules["scipy"] = _sc; sys.modules["scipy.stats"] = _st
    _spec = importlib.util.spec_from_file_location("rule_data", ROOT / "scripts/rule_data_2026-11-23.py")
    rd = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(rd)
    data = rd.load()
    TH = 0.564
    b3 = []
    for cohort, dcohort in DATA_COHORT.items():
        genes = scored_genes[(cohort, "AlphaMissense")]
        var = rd.scored(data, dcohort, "AlphaMissense", genes)
        assert set(var) == genes, (cohort, len(var), len(genes))
        L = lists_for(COHORT_CANCER[cohort])["Bailey_cancer"] & genes
        rng = random.Random(1729); sizes, precs = [], []
        gl = sorted(var)
        for _ in range(1000):
            s = {g for g in gl if rng.choice(var[g])["score"] >= TH}
            sizes.append(len(s)); precs.append(len(s & L) / len(s) if s else 0.0)
        S = sets_for((cohort, "AlphaMissense"))
        for sname in ("R1", "R2", "R3_core", "R4"):
            s = S[sname]; p = len(s & L) / len(s) if s else 0.0
            b3.append(dict(cohort=cohort, set=sname, size=len(s),
                size_percentile=round(100 * sum(x < len(s) for x in sizes) / 1000 + 50 * sum(x == len(s) for x in sizes) / 1000, 1),
                precision_Bailey=round(p, 4),
                precision_percentile=round(100 * sum(x < p for x in precs) / 1000 + 50 * sum(x == p for x in precs) / 1000, 1),
                random_size_median=sorted(sizes)[500], random_size_95=[sorted(sizes)[24], sorted(sizes)[974]],
                random_precision_median=round(sorted(precs)[500], 4),
                random_precision_95=[round(sorted(precs)[24], 4), round(sorted(precs)[974], 4)]))

    return b3
try:
    b3 = run_b3(); b3_status = "DONE"
except ModuleNotFoundError as e:
    b3 = []; b3_status = f"NOT RUN here ({e}); rerun with .venv-scgpt/bin/python"
print("B3:", b3_status)
TH = 0.564
# ---- C2 narrow-range gate genes (AlphaMissense, frozen 1,082 list, GBM)
gbm_list = bailey["GBM"]; rowsC = {g: info[("GBM_frozen_1082", "AlphaMissense", g)] for g in scored_genes[("GBM_frozen_1082", "AlphaMissense")]}
def rng_of(r): return float(r["score_max"]) - float(r["score_min"])
def pos(bound): return sorted([r for g, r in rowsC.items() if g in gbm_list and int(r["n_variants"]) >= 2
                               and rng_of(r) <= bound and float(r["score_min"]) >= TH], key=lambda r: (-int(r["n_variants"]), r["gene"]))
positives = pos(0.10); relaxed = False
if len(positives) < 2: positives = pos(0.20); relaxed = True
negatives = sorted([r for g, r in rowsC.items() if g not in bailey_any and int(r["n_variants"]) >= 2
                    and rng_of(r) <= 0.10 and float(r["score_max"]) < TH], key=lambda r: (-int(r["n_variants"]), r["gene"]))
c2 = []
for group, lst, expect in (("positive", positives[:4], 1), ("negative", negatives[:4], 0)):
    for r in lst:
        verdicts = {k: int(r[f"in_{k}"]) for k in ("R1", "R2", "R3", "R4")}
        c2.append(dict(group=group, gene=r["gene"], n_variants=r["n_variants"], score_min=r["score_min"], score_max=r["score_max"],
            **verdicts, expected=expect, passes_all_rules=all(v == expect for v in verdicts.values())))

def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
write("driver_precision_recall_2026-11-25.csv", b1)
write("driver_enrichment_2026-11-25.csv", b4)
write("set_stability_by_validator_2026-11-25.csv", b2)
if b3: write("random_rule_percentiles_2026-11-25.csv", b3)
write("narrow_gate_genes_2026-11-25.csv", c2)
json.dump(dict(script="scripts/run_driver_tests_2026-11-25.py", criteria=["e3f1c45a", "d89371ab", "92ea1085"],
    inputs={str(p.relative_to(ROOT)): sha(p) for p in (MEM, BAILEY, INTOGEN)},
    bailey_counts={k: len(v) for k, v in bailey.items() if k in ("GBM", "LUAD", "SKCM", "PANCAN")},
    intogen_counts={k: len(set().union(*(intogen[c] for c in v))) for k, v in INTO_MAP.items()},
    b3_status=b3_status, c2_relaxed_range=relaxed, n_positive_qualifying=len(positives), n_negative_qualifying=len(negatives),
    git_sha=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
    generated_utc=datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"),
    (OUT / "provenance_driver_tests_2026-11-25.json").open("w"), indent=1)
print("done")
