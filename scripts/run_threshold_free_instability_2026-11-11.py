#!/usr/bin/env python3
"""Part C: threshold-free instability model (mentor revision 2026-11-11).

Re-fits the GBM variant-rule instability classifier with features that are not
built from the AlphaMissense threshold, evaluates it on held-out GBM genes and
on LUAD / SKCM, compares it to simple baselines and to the original 8-feature
model.  Every number is computed here from files on disk.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import linprog
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_pi_revision_analyses as engine  # noqa: E402
from scripts.run_reviewer_revision import PATHS, candidate_variants  # noqa: E402

SEED = engine.SEED
B = 2000
OUT_DIR = ROOT / "reports/mentor_revision_2026-11-11"
OUT_JSON = OUT_DIR / "threshold_free_instability_2026-11-11.json"
VRS = engine.AUDIT / "vrs_metric.json"
T_LITERAL = 0.564
T_ORIG = 0.5643
THRESHOLDS = [0.30, 0.45, 0.564, 0.70, 0.85]
TF = ["n_variants", "mutation_count", "cds_length", "score_range", "score_iqr", "score_sd",
      "median_score", "score_skew"]
ORIG8 = [f for f in engine.FEATURES if f != "straddles_threshold"]
NC = "NOT_COMPUTED"
CONV_WARNINGS = {"count": 0}


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as s:
        for c in iter(lambda: s.read(1 << 20), b""):
            d.update(c)
    return d.hexdigest()


def conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------- data ------
def maf_mutation_count(path: Path, candidates: set[str]) -> dict[str, int]:
    """Same definition as engine.load_maf_variants, restricted to candidates."""
    count: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as stream:
        reader = csv.DictReader((l for l in stream if not l.startswith("#")), delimiter="\t")
        for row in reader:
            if row.get("Variant_Classification") != "Missense_Mutation":
                continue
            gene = (row.get("Hugo_Symbol") or "").upper()
            if gene not in candidates or not engine.short_variant(row.get("HGVSp_Short") or ""):
                continue
            count[gene] = count.get(gene, 0) + 1
    return count


def build_cohort(grouped, mcount, rows05643_check=None):
    """Feature arrays for one cohort. rows at 0.564 come from engine.feature_rows."""
    rows = engine.feature_rows(grouped, mcount, T_LITERAL)
    genes = [r["gene"] for r in rows]
    med, skew, conv_used = [], [], 0
    for r in rows:
        v = np.array([x["score"] for x in grouped[r["gene"]]], dtype=float)
        med.append(float(np.median(v)))
        sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        if len(v) < 3 or sd == 0.0:
            skew.append(0.0)
            conv_used += 1
        else:
            skew.append(float(stats.skew(v, bias=True)))
        r["median_score"] = med[-1]
        r["score_skew"] = skew[-1]
    feats = {n: np.array([float(r[n]) for r in rows]) for n in set(TF) | set(ORIG8)}
    return {"genes": genes, "rows": rows, "grouped": grouped, "feats": feats,
            "skew_convention_genes": conv_used,
            "gene_index": {g: i for i, g in enumerate(genes)}}


def labels_at(cohort, t):
    """Rule-disagreement label and straddle indicator at threshold t."""
    lab, strad = [], []
    for g in cohort["genes"]:
        v = cohort["grouped"][g]
        st = engine.choose_status(v, t)
        lab.append(int(len(set(st.values())) > 1))
        s = np.array([x["score"] for x in v], dtype=float)
        strad.append(int(s.min() < t <= s.max()))
    return np.array(lab), np.array(strad)


# -------------------------------------------------------------- metrics -----
def auroc_fast(y, p):
    n1 = int(y.sum())
    n0 = len(y) - n1
    r = stats.rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap_fast(y, p):
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tps = np.cumsum(ys)
    last = np.r_[np.where(np.diff(ps) != 0)[0], len(ps) - 1]
    tp = tps[last]
    prec = tp / (last + 1)
    rec = tp / ys.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def pipeline(C):
    if C is None:
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=5000)
    else:
        lr = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=5000)
    return make_pipeline(StandardScaler(), lr)


def fit(C, X, y):
    m = pipeline(C)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.fit(X, y)
    n = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    CONV_WARNINGS["count"] += n
    return m, n


def pct(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def evaluate(coh, train, t, tests, models, pairs, C):
    """train=(cohort_name, idx); tests={name:(cohort_name, idx)}; models={name:(features, C|None)}."""
    tr_c, tr_idx = train
    ytr = coh[tr_c]["lab"][t][tr_idx]
    desc = {"training_cohort": tr_c, "training_n_genes": int(len(tr_idx)),
            "training_n_positives": int(ytr.sum()), "threshold": t,
            "model_definitions": {k: {"features": v[0], "penalty": "none" if v[1] is None else "l2",
                                      "C": v[1]} for k, v in models.items()}}
    if ytr.sum() in (0, len(ytr)):
        return {**desc, "status": NC, "reason": "training set has a single class"}
    fitted, nwarn = {}, {}
    for name, (feat, c) in models.items():
        X = np.column_stack([coh[tr_c]["feats"][f][tr_idx] for f in feat])
        fitted[name], nwarn[name] = fit(c, X, ytr)
    desc["lbfgs_convergence_warnings_in_fit"] = nwarn
    out = {}
    for tname, (te_c, te_idx) in tests.items():
        y = coh[te_c]["lab"][t][te_idx]
        base = {"test_cohort": te_c, "n_genes": int(len(te_idx)), "n_positives": int(y.sum()),
                "positive_rate": float(y.mean()) if len(y) else None}
        if len(y) == 0 or y.sum() in (0, len(y)):
            out[tname] = {**base, "status": NC, "reason": "test set has a single class or is empty"}
            continue
        probs = {}
        for name, (feat, _) in models.items():
            X = np.column_stack([coh[te_c]["feats"][f][te_idx] for f in feat])
            probs[name] = fitted[name].predict_proba(X)[:, 1]
        # identical default_rng(SEED) draws for every CI of this test set (fresh generator each
        # time gives the same indices, so they are drawn once and shared: this also pairs models)
        idx = np.random.default_rng(SEED).integers(0, len(y), size=(B, len(y)))
        au = {m: np.full(B, np.nan) for m in probs}
        ap = {m: np.full(B, np.nan) for m in probs}
        skipped = 0
        for b in range(B):
            yb = y[idx[b]]
            s = int(yb.sum())
            if s == 0 or s == len(yb):
                skipped += 1
                continue
            for m in probs:
                pb = probs[m][idx[b]]
                au[m][b] = auroc_fast(yb, pb)
                ap[m][b] = ap_fast(yb, pb)
        ok = ~np.isnan(next(iter(au.values())))
        res = {}
        for m in probs:
            a0 = float(roc_auc_score(y, probs[m]))
            p0 = float(average_precision_score(y, probs[m]))
            assert abs(a0 - auroc_fast(y, probs[m])) < 1e-10 and abs(p0 - ap_fast(y, probs[m])) < 1e-10
            res[m] = {"auroc": a0, "auroc_ci95": pct(au[m][ok]), "auprc": p0,
                      "auprc_ci95": pct(ap[m][ok])}
        gains = {}
        for A, Bm in pairs:
            g = au[A][ok] - au[Bm][ok]
            gains[f"{A}_minus_{Bm}"] = {"auroc_gain": res[A]["auroc"] - res[Bm]["auroc"],
                                        "paired_bootstrap_ci95": pct(g)}
        out[tname] = {**base, "bootstrap": {"resamples": B, "skipped_single_class": skipped,
                                            "seed": SEED, "kind": "percentile, test genes"},
                      "models": res, "paired_auroc_gains": gains}
    return {**desc, "tests": out}


# ---------------------------------------------------------- separation ------
def separation(Xs, y):
    yp = np.where(y == 1, 1.0, -1.0)
    n, p = Xs.shape
    A = np.column_stack([Xs, np.ones(n)]) * yp[:, None]
    r1 = linprog(np.zeros(p + 1), A_ub=-A, b_ub=-np.ones(n), bounds=[(None, None)] * (p + 1),
                 method="highs")
    complete = r1.status == 0
    c = np.r_[np.zeros(p + 1), -np.ones(n)]
    A2 = np.hstack([-A, np.eye(n)])
    r2 = linprog(c, A_ub=A2, b_ub=np.zeros(n), bounds=[(-1e3, 1e3)] * (p + 1) + [(0, 1)] * n,
                 method="highs")
    s = r2.x[p + 1:] if r2.status == 0 else np.zeros(n)
    sum_s = float(s.sum())
    quasi = (not complete) and r2.status == 0 and sum_s > 1e-3 and float(s.max()) > 1e-3
    return {
        "lp1_complete_separation": {
            "problem": "find (w,b) with y'_i (w.x_i + b) >= 1 for all i, y' in {-1,+1}, x standardised (fit on these training genes); objective 0, free variables; scipy linprog method=highs",
            "status_code": int(r1.status), "status_message": r1.message, "feasible": bool(complete)},
        "lp2_quasi_complete": {
            "problem": "maximise sum_i s_i subject to y'_i (w.x_i + b) >= s_i, 0<=s_i<=1, |w_j|,|b|<=1e3 (all margins >=0 enforced by s_i>=0); quasi-complete declared only if LP1 infeasible and sum(s)>1e-3 and max(s)>1e-3 (tolerance far above HiGHS 1e-7 feasibility tolerance)",
            "status_code": int(r2.status), "status_message": r2.message, "max_sum_s": sum_s,
            "max_s": float(s.max()), "n_s_gt_1e-3": int((s > 1e-3).sum()), "quasi_complete": bool(quasi)},
        "complete_separation": bool(complete), "quasi_complete_separation": bool(quasi)}


def main() -> int:
    for p in (OUT_JSON, OUT_JSON.with_suffix(".json.tmp")):
        pass
    if OUT_JSON.exists():
        raise SystemExit(f"refusing to overwrite {OUT_JSON}")
    stored = json.loads(VRS.read_text())
    stored_rows = stored["feature_rows"]
    C_STORED = float(stored["models"]["regularised_full"]["C"])
    checks: dict = {}

    # 1. GBM freeze
    thr = engine.frozen_threshold()
    assert thr == T_ORIG, thr
    grouped, mcount, deficient = engine.load_gbm_variants()
    fg = {str(r["gene"]).upper() for r in stored_rows}
    grouped = {g: v for g, v in grouped.items() if g in fg}
    mcount = {g: c for g, c in mcount.items() if g in fg}
    assert len(grouped) == 1082, len(grouped)
    mism = []
    new_rows = engine.feature_rows(grouped, mcount, T_ORIG)
    assert len(new_rows) == len(stored_rows) == 1082
    for a, b in zip(new_rows, stored_rows):
        assert set(a) == set(b)
        for k in a:
            if isinstance(a[k], float) or isinstance(b[k], float):
                if abs(float(a[k]) - float(b[k])) > 1e-12:
                    mism.append((a["gene"], k))
            elif a[k] != b[k]:
                mism.append((a["gene"], k))
    assert not mism, mism[:5]
    checks["gbm_feature_rows_vs_stored"] = {"pass": True, "n_genes": 1082, "field_mismatches": 0,
                                           "float_tolerance": 1e-12, "frozen_threshold": thr}

    # 2. cohorts
    candidates = set(fg)
    am, lengths, _ = engine.load_am_by_gene(candidates)
    coh = {}
    coh["GBM"] = build_cohort(grouped, mcount)
    for X in ("LUAD", "SKCM"):
        gx = candidate_variants(PATHS[X], X, candidates, am)
        mc = maf_mutation_count(PATHS[X], set(gx))
        coh[X] = build_cohort(gx, mc)
    n_scored = {k: len(v["genes"]) for k, v in coh.items()}
    assert n_scored == {"GBM": 1082, "LUAD": 982, "SKCM": 1049}, n_scored
    common = set(coh["GBM"]["genes"]) & set(coh["LUAD"]["genes"]) & set(coh["SKCM"]["genes"])
    assert len(common) == 961, len(common)
    checks["cohort_gene_counts"] = {"pass": True, "scored": n_scored, "common_universe": len(common)}
    # GBM rows at 0.564 must also match T_ORIG on every non-threshold feature
    # 3. reproduce original model
    genes_s = np.array([r["gene"] for r in stored_rows])
    y_s = np.array([r["verdict_unstable"] for r in stored_rows], dtype=int)
    tr_all, te_all = train_test_split(np.arange(1082), test_size=0.40, random_state=SEED, stratify=y_s)
    assert (len(tr_all), len(te_all)) == (stored["split"]["train_n"], stored["split"]["test_n"]) == (649, 433)
    names8 = [f for f in engine.FEATURES if f != "straddles_threshold"]
    x_s = np.array([[float(r[n]) for n in names8] for r in stored_rows])
    _, orig_res = engine.fit_model(x_s[tr_all], y_s[tr_all], x_s[te_all], y_s[te_all], names8)
    assert abs(orig_res["auroc"] - stored["models"]["no_straddle"]["auroc"]) < 1e-12
    st_coef = {c["feature"]: c for c in stored["models"]["no_straddle"]["coefficients"]}
    new_coef = {c["feature"]: c for c in orig_res["coefficients"]}
    assert abs(new_coef["score_range"]["coefficient"] - 6.678517110260991) < 1e-9
    assert abs(new_coef["score_range"]["p_value"] - 0.01893386691578874) < 1e-9
    checks["original_primary_model_reproduction"] = {
        "pass": True, "refit_test_auroc": orig_res["auroc"], "stored_test_auroc": stored["models"]["no_straddle"]["auroc"],
        "tolerance": 1e-12, "train_n": len(tr_all), "test_n": len(te_all),
        "score_range_coefficient_refit": new_coef["score_range"]["coefficient"],
        "score_range_wald_p_refit": new_coef["score_range"]["p_value"]}

    # labels for all cohorts/thresholds + equivalence check
    allT = sorted(set(THRESHOLDS) | {T_ORIG})
    mismatch = {}
    for cn, c in coh.items():
        c["lab"], c["strad"] = {}, {}
        for t in allT:
            l, s = labels_at(c, t)
            c["lab"][t], c["strad"][t] = l, s
            mismatch[f"{cn}@{t}"] = int((l != s).sum())
    assert all(v == 0 for v in mismatch.values()), mismatch
    assert np.array_equal(coh["GBM"]["lab"][T_ORIG], y_s)
    diff = int((coh["GBM"]["lab"][T_LITERAL] != coh["GBM"]["lab"][T_ORIG]).sum())
    checks["label_equals_straddle"] = {"pass": True, "mismatch_counts_by_cohort_threshold": mismatch}
    checks["gbm_labels_0.564_vs_0.5643"] = {"n_differing": diff,
                                            "positives_0.564": int(coh["GBM"]["lab"][T_LITERAL].sum()),
                                            "positives_0.5643": int(coh["GBM"]["lab"][T_ORIG].sum())}
    checks["gbm_split"] = {"train_n": 649, "test_n": 433, "seed": SEED, "stratified_on": "labels at 0.5643",
                           "train_positives_0.564": int(coh["GBM"]["lab"][T_LITERAL][tr_all].sum()),
                           "test_positives_0.564": int(coh["GBM"]["lab"][T_LITERAL][te_all].sum())}

    # index sets
    nv = {k: v["feats"]["n_variants"] for k, v in coh.items()}
    tr_multi = tr_all[nv["GBM"][tr_all] >= 2]
    te_multi = te_all[nv["GBM"][te_all] >= 2]
    full_idx = {k: np.arange(len(v["genes"])) for k, v in coh.items()}
    com_idx = {k: np.array([i for i, g in enumerate(v["genes"]) if g in common]) for k, v in coh.items()}
    multi = lambda k, idx: idx[nv[k][idx] >= 2]  # noqa: E731
    checks["multi_variant_counts"] = {
        "gbm_train_multi": int(len(tr_multi)), "gbm_test_multi": int(len(te_multi)),
        **{f"{k}_{u}_multi": int(len(multi(k, ix[k]))) for k in ("LUAD", "SKCM")
           for u, ix in (("common961", com_idx), ("full", full_idx))}}

    # model definitions
    M_main = {"full_threshold_free": (TF, C_STORED), "n_variants_only": (["n_variants"], C_STORED),
              "score_range_only": (["score_range"], C_STORED),
              "n_variants_plus_score_range": (["n_variants", "score_range"], C_STORED)}
    M_ab = {**M_main, "full_threshold_free_unpenalised": (TF, None)}
    pairs_main = [("full_threshold_free", b) for b in M_main if b != "full_threshold_free"]
    pairs_ab = pairs_main + [("full_threshold_free", "full_threshold_free_unpenalised")]

    registry = []

    def reg(block, res):
        if "tests" in res:
            for tn, e in res["tests"].items():
                if "paired_auroc_gains" in e:
                    for k, g in e["paired_auroc_gains"].items():
                        if "_minus_n_variants" in k or "_minus_score_range" in k:
                            registry.append({"block": block, "training": res["training_cohort"],
                                             "training_n": res["training_n_genes"],
                                             "threshold": res["threshold"], "test_set": tn,
                                             "comparison": k, **g})
        return res

    # C3a / C3b
    C3_a = reg("C3_a", evaluate(coh, ("GBM", tr_all), T_LITERAL,
                               {"GBM_test_all": ("GBM", te_all)}, M_ab, pairs_ab, C_STORED))
    C3_a["description"] = "GBM test genes, t=0.564, all genes; trained on all GBM training genes"
    C3_b = reg("C3_b", evaluate(coh, ("GBM", tr_multi), T_LITERAL,
                               {"GBM_test_multi_variant": ("GBM", te_multi)}, M_ab, pairs_ab, C_STORED))
    C3_b["description"] = "HEADLINE: GBM test genes with n_variants>=2, t=0.564; trained on GBM training genes with n_variants>=2"

    # C3c
    def transfer_sets(multi_only):
        d = {}
        for X in ("LUAD", "SKCM"):
            for u, ix in (("common961", com_idx), ("full", full_idx)):
                if not multi_only:
                    d[f"{X}_{u}_all_genes"] = (X, ix[X])
                d[f"{X}_{u}_multi_variant"] = (X, multi(X, ix[X]))
        return d
    c_all = reg("C3_c", evaluate(coh, ("GBM", tr_all), T_LITERAL, transfer_sets(False), M_main, pairs_main, C_STORED))
    c_multi = reg("C3_c", evaluate(coh, ("GBM", tr_multi), T_LITERAL, transfer_sets(True), M_main, pairs_main, C_STORED))
    C3_c = {"description": "GBM-trained models at t=0.564 applied to LUAD/SKCM. Features and labels are recomputed from each cohort's own variants. all_gene_model: trained on all GBM training genes; multi_variant_model: GBM training genes with n_variants>=2 and evaluated on cohort genes with n_variants>=2.",
            "all_gene_model": c_all, "multi_variant_model": c_multi}

    # C3d
    C3_d = {"description": "Thresholds relabelled; multi-variant model retrained at each t on GBM multi-variant training genes. Score-based features are unchanged by t; only labels change.",
            "by_threshold": {}}
    for t in THRESHOLDS:
        tests = {"GBM_test_multi_variant": ("GBM", te_multi), **transfer_sets(True)}
        C3_d["by_threshold"][str(t)] = reg("C3_d", evaluate(coh, ("GBM", tr_multi), t, tests, M_main, pairs_main, C_STORED))
    C3_e = {"description": "Paired-bootstrap AUROC gain (full threshold-free model minus baseline) for every evaluation in C3_a-C3_d (same resampled test indices; 2000 resamples; default_rng(1729)). Baselines use the same pipeline and C as the full model.",
            "rows": registry}

    # C4
    Xtr = np.column_stack([coh["GBM"]["feats"][f][tr_multi] for f in TF])
    ytr = coh["GBM"]["lab"][T_LITERAL][tr_multi]
    m4, w4 = fit(C_STORED, Xtr, ytr)
    lr4 = m4.named_steps["logisticregression"]
    sc4 = m4.named_steps["standardscaler"]
    point = np.r_[lr4.intercept_, lr4.coef_[0]]
    rng = np.random.default_rng(SEED)
    boots, skipped4, nconv4 = [], 0, 0
    for _ in range(B):
        ix = rng.integers(0, len(ytr), len(ytr))
        if ytr[ix].sum() in (0, len(ix)):
            skipped4 += 1
            continue
        mb, nw = fit(C_STORED, Xtr[ix], ytr[ix])
        nconv4 += nw
        l = mb.named_steps["logisticregression"]
        boots.append(np.r_[l.intercept_, l.coef_[0]])
    boots = np.array(boots)
    labels = ["intercept", *TF]
    coefs = {n: {"standardised_coefficient": float(point[i]), "bootstrap_ci95": pct(boots[:, i])}
             for i, n in enumerate(labels)}
    Xs = sc4.transform(Xtr)
    sep = separation(Xs, ytr)
    mu, w_unpen = fit(None, Xtr, ytr)
    lru = mu.named_steps["logisticregression"]
    unpen = {"train_accuracy": float(mu.score(Xtr, ytr)),
             "coefficient_l2_norm_standardised_features": float(np.linalg.norm(lru.coef_[0])),
             "max_abs_coefficient": float(np.abs(lru.coef_[0]).max()),
             "intercept": float(lru.intercept_[0]),
             "lbfgs_n_iter": int(lru.n_iter_[0]), "max_iter": 5000,
             "lbfgs_converged": bool(w_unpen == 0 and lru.n_iter_[0] < 5000),
             "convergence_warnings": int(w_unpen)}
    wald = ("Wald p not reported: separation" if (sep["complete_separation"] or sep["quasi_complete_separation"])
            else engine.coefficient_inference(mu, Xtr, ytr, TF))
    C4 = {"model": "StandardScaler + LogisticRegression(l2, C=stored) on TF features", "C": C_STORED,
          "training_set": "GBM training genes with n_variants>=2 (split seed 1729)",
          "threshold": T_LITERAL, "training_n_genes": int(len(ytr)), "training_n_positives": int(ytr.sum()),
          "coefficients": coefs,
          "bootstrap": {"resamples": B, "skipped_single_class": skipped4, "resampled": "training genes",
                        "seed": SEED, "lbfgs_convergence_warnings_total": int(nconv4)},
          "separation_check": sep, "unpenalised_fit": unpen, "wald_inference_unpenalised": wald}

    # C5
    M5 = {"original8_unpenalised": (ORIG8, None), "original8_l2": (ORIG8, C_STORED),
          "threshold_free_l2": (TF, C_STORED), "threshold_free_unpenalised": (TF, None)}
    p5 = [("threshold_free_l2", "original8_l2"), ("threshold_free_unpenalised", "original8_unpenalised")]
    c5_all = evaluate(coh, ("GBM", tr_all), T_LITERAL,
                      {"GBM_test_all": ("GBM", te_all), **transfer_sets(False)}, M5, p5, C_STORED)
    c5_multi = evaluate(coh, ("GBM", tr_multi), T_LITERAL,
                        {"GBM_test_multi_variant": ("GBM", te_multi), **transfer_sets(True)}, M5, p5, C_STORED)
    # coefficient reproduction at 0.5643 and at 0.564, all-gene unpenalised
    def orig_fit_at(t):
        rows = engine.feature_rows(grouped, mcount, t)
        y = np.array([r["verdict_unstable"] for r in rows], dtype=int)
        x = np.array([[float(r[n]) for n in ORIG8] for r in rows])
        _, res = engine.fit_model(x[tr_all], y[tr_all], x[te_all], y[te_all], ORIG8)
        return res
    r0 = orig_fit_at(T_ORIG)
    r1 = orig_fit_at(T_LITERAL)
    pick = lambda r: {c["feature"]: {k: c[k] for k in ("coefficient", "standard_error", "p_value")} for c in r["coefficients"]}  # noqa: E731
    xa = np.column_stack([coh["GBM"]["feats"][f][tr_all] for f in ORIG8])
    sep8 = separation(StandardScaler().fit_transform(xa), coh["GBM"]["lab"][T_LITERAL][tr_all])
    C5 = {"description": "Original 8-feature model (FEATURES minus straddles_threshold; threshold-dependent features computed at t=0.564) vs threshold-free model, same splits and test sets.",
          "original8_features": ORIG8,
          "all_gene_training": c5_all, "multi_variant_training": c5_multi,
          "original8_unpenalised_all_gene_fit_at_0.5643": {"test_auroc": r0["auroc"], "coefficients": pick(r0),
                                                           "score_range_standardised_coefficient": new_coef["score_range"]["coefficient"],
                                                           "score_range_wald_p": new_coef["score_range"]["p_value"],
                                                           "stored_score_range_coefficient": st_coef["score_range"]["coefficient"],
                                                           "stored_score_range_wald_p": st_coef["score_range"]["p_value"]},
          "original8_unpenalised_all_gene_fit_at_0.564": {"test_auroc": r1["auroc"], "coefficients": pick(r1)},
          "stored_model_separation_flag_in_vrs_metric": {
              "no_straddle_status": stored["models"]["no_straddle"].get("status"),
              "no_straddle_has_separation_flag": any("separation" in str(v) for v in stored["models"]["no_straddle"].values()),
              "top_level_separation_diagnosis": stored["separation_diagnosis"],
              "note": "The stored separation flag concerns the straddles_threshold indicator (full and straddle_univariate models), not the no_straddle model."},
          "lp_separation_check_original8_all_gene_train_at_0.564": sep8}

    prov = {"generated_utc": engine.now(), "git_sha": engine.git_sha(),
            "script": "scripts/run_threshold_free_instability_2026-11-11.py",
            "source_files": {
                "gbm_join": {"path": engine.rel(engine.GBM_JOIN), "sha256": sha256(engine.GBM_JOIN)},
                "luad_maf": {"path": engine.rel(PATHS["LUAD"]), "sha256": sha256(PATHS["LUAD"])},
                "skcm_maf": {"path": engine.rel(PATHS["SKCM"]), "sha256": sha256(PATHS["SKCM"])},
                "vrs_metric": {"path": engine.rel(VRS), "sha256": sha256(VRS)},
                "frozen_config": {"path": engine.rel(engine.FROZEN_CONFIG), "sha256": sha256(engine.FROZEN_CONFIG)}},
            "total_lbfgs_convergence_warnings_all_fits": CONV_WARNINGS["count"]}
    settings = {
        "scaler": "StandardScaler inside make_pipeline, fit on training rows only (scripts/run_pi_revision_analyses.py fit_model / phase2)",
        "primary_original_model": "no_straddle: LogisticRegression(penalty=None, solver='lbfgs', max_iter=5000), UNPENALISED (fit_model in run_pi_revision_analyses.py; vrs_metric.json models.no_straddle)",
        "l2_strength_C": {"value": C_STORED, "read_from": "reports/cpu-run/audit/vrs_metric.json models.regularised_full.C (5-fold CV, neg_log_loss, grid logspace(-2,1,13); script phase2)"},
        "primary_threshold_free_model": "StandardScaler + LogisticRegression(penalty='l2', C=stored C, solver='lbfgs', max_iter=5000); unpenalised variant reported as sensitivity for (a),(b),(C5)",
        "split": "train_test_split(np.arange(1082), test_size=0.40, random_state=1729, stratify=y at 0.5643) (phase2); train_n=649, test_n=433 (vrs_metric.json split)",
        "frozen_threshold": f"{thr} from config/validator_alphamissense.yaml via engine.frozen_threshold(); evaluation threshold 0.564 per task",
        "bootstrap": f"{B} percentile resamples over test genes, default_rng(1729) (task specification, not in original)"}
    features = {
        "threshold_free_set": TF,
        "definitions": {"n_variants": "scored missense variants in gene", "mutation_count": "missense MAF/join rows",
                        "cds_length": "max AA position in AlphaMissense table (engine.load_am_by_gene)",
                        "score_range": "max-min", "score_iqr": "np.quantile 0.75 - 0.25", "score_sd": "ddof=1, 0.0 if single variant",
                        "median_score": "within-gene median AlphaMissense score",
                        "score_skew": "scipy.stats.skew(bias=True); convention 0.0 when n_variants<3 or sd==0"},
        "extra_features_added": ["median_score", "score_skew"],
        "extra_features_computable_for_all_genes": True,
        "skew_convention_genes": {k: {"n_genes": len(v["genes"]), "n_using_convention": v["skew_convention_genes"]} for k, v in coh.items()},
        "original8_features": ORIG8}
    payload = {"provenance": prov, "settings_read_from_original": settings, "data_checks": checks,
               "features": features, "C3_a": C3_a, "C3_b": C3_b, "C3_c": C3_c, "C3_d": C3_d, "C3_e": C3_e,
               "C4": C4, "C5": C5}
    with OUT_JSON.open("x") as f:
        f.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, default=conv) + "\n")
    print("wrote", OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
