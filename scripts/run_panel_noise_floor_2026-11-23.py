"""Part E (mentor review of 23 November 2026): noise floor for the 120-gene comparison.

Stages (run from the repo root with .venv-scgpt/bin/python):

  plan    build every panel, write the plan (never overwritten)
  score   score every planned panel not already cached; resumable checkpoint
  report  compute E1-E4 from the plan and the caches; works on any completed
          prefix of k and records the K it used

E1  For each gene set (R1-R4 model-eligible sets and the 1,171-gene pool) and
    k = 1..K: 200 panels of 120 genes from random.Random(260918 + k), consumed in
    R1, R2, R3, R4, pool order (as the stored experiment consumed its generator).
    Same-set noise = |mean_a - mean_b| over all pairs a < b of the K set means.
E2  Every pairwise gap between the six rule means of the stored 120-gene result,
    and its percentile in the pooled same-set null.
E3  Common random numbers: draw i (1..200) gives every model-eligible gene one key
    from numpy default_rng(260918); each rule's panel is its 120 lowest-key genes
    (a uniform 120-subset of the rule set, shared across rules).
E4  For each rule R1-R4 and k, the 200 E1 rule panels of set k are matched with
    scripts/run_expression_matched_classification_2026-11-11.py:match_panel
    (primary design: Mahalanobis on log mean and log variance, pooled covariance
    over the 1,566-gene universe, pool of 1,171, caliper 0.25 SD reported),
    targets visited with numpy default_rng(260918 + k) in rule then draw order.

R5 and R6 select the same model-eligible genes as R2 and R3 (asserted), so their
same-set noise is the R2 and R3 noise.

Scoring path: scripts/run_size_controlled_classification.py:score_task, i.e.
_COHORT.macro_f1(genes, PROBE_SEED=1729). Old checkpoints are read only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import multiprocessing as mp
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_size_controlled_classification as sc  # noqa: E402  (sets thread env vars)

import numpy as np  # noqa: E402

OUT = ROOT / "reports/mentor_revision_2026-11-23"
SUFFIX = "_2026-11-23"
PLAN = OUT / f"panel_noise_floor_plan{SUFFIX}.json"
PLAN_SHA = OUT / f"panel_noise_floor_plan{SUFFIX}.sha256.txt"
CHECKPOINT = OUT / f"panel_noise_floor_checkpoint{SUFFIX}.jsonl"
SCORE_LOG = OUT / f"panel_noise_floor_score{SUFFIX}.log"
RESULT = OUT / f"panel_noise_floor{SUFFIX}.json"
OLD_EM_CHECKPOINT = ROOT / "reports/mentor_revision_2026-11-11/expression_matched_checkpoint_2026-11-11.jsonl"
STORED_EM = ROOT / "reports/mentor_revision_2026-11-11/expression_matched_classification_2026-11-11.json"
COVARIATES = ROOT / "reports/mentor_revision_2026-11-11/gene_expression_covariates_2026-11-11.json"

DRAW_SEED = 260918
PROBE_SEED = sc.PROBE_SEED
BOOT_SEED = 1729
N_BOOT = 10_000
N_PANELS = 200
PANEL_N = sc.COMMON_N
K_TARGET = 20
K_MIN = 20
RULES6 = (
    "R1_most_recurrent", "R2_highest_pathogenicity", "R3_lowest_pathogenicity",
    "R4_lowest_integer_position", "R5_any_variant_passes", "R6_all_variants_pass",
)
RULES4 = RULES6[:4]
E1_SETS = (*RULES4, "pool")
SAME_SET = {"R5_any_variant_passes": "R2_highest_pathogenicity", "R6_all_variants_pass": "R3_lowest_pathogenicity"}


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_em():
    path = ROOT / "scripts/run_expression_matched_classification_2026-11-11.py"
    spec = importlib.util.spec_from_file_location("em_2026_11_11", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def rule_sets_and_pool() -> tuple[list[str], dict[str, list[str]], list[str]]:
    cfg = sc.config()
    eligible = sc.eligible_universe(cfg)
    eligible_set = set(eligible)
    sensitivity = json.loads((sc.AUDIT / "variant_selection_sensitivity.json").read_text())["confirmed_sets"]
    name_map = {"R4_lowest_integer_position": "R4_first_by_coordinate"}
    sets = {r: sorted(set(sensitivity[name_map.get(r, r)]) & eligible_set) for r in RULES6}
    union = set().union(*map(set, sets.values()))
    pool = sorted(eligible_set - union)
    stored = json.loads(sc.OUTPUT.read_text())
    assert len(pool) == stored["pool_size"] == 1171 and pool[:20] == stored["pool_first_20"], "pool drifted"
    assert {r: len(v) for r, v in sets.items()} == stored["effective_sizes_by_rule"], "rule sets drifted"
    assert sets["R5_any_variant_passes"] == sets["R2_highest_pathogenicity"], "R5 != R2 on the eligible universe"
    assert sets["R6_all_variants_pass"] == sets["R3_lowest_pathogenicity"], "R6 != R3 on the eligible universe"
    return eligible, sets, pool


# ------------------------------------------------------------------------ plan
def plan(args: argparse.Namespace) -> int:
    if PLAN.exists():
        raise FileExistsError(PLAN)
    OUT.mkdir(parents=True, exist_ok=True)
    em = load_em()
    eligible, sets, pool = rule_sets_and_pool()
    gene_sets = {**{r: sets[r] for r in RULES4}, "pool": pool}

    # E1 draws.
    e1: dict[str, dict[str, list[list[str]]]] = {}
    for k in range(1, args.k + 1):
        rng = random.Random(DRAW_SEED + k)
        e1[str(k)] = {name: [sorted(rng.sample(gene_sets[name], PANEL_N)) for _ in range(N_PANELS)] for name in E1_SETS}

    # E4 matched panels (primary design), paired to the E1 rule panels of the same k.
    cov = json.loads(COVARIATES.read_text())["genes"]
    names_all = ["log_mean", "log_variance", "detection_rate"]
    universe_x = em.matrix_of(eligible, cov, names_all)
    sds = {n: float(universe_x[:, i].std(ddof=1)) for i, n in enumerate(names_all)}
    names = ["log_mean", "log_variance"]
    inverse = np.linalg.inv(np.cov(universe_x[:, :2], rowvar=False))
    e4: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for k in range(1, args.k + 1):
        mrng = np.random.default_rng(DRAW_SEED + k)
        e4[str(k)] = {}
        for rule in RULES4:
            rows = []
            for genes in e1[str(k)][rule]:
                matched, pairs = em.match_panel(genes, pool, cov, names, inverse, sds, mrng)
                rows.append({"genes": matched, "pairs_outside_caliper": int(sum(p["outside_caliper"] for p in pairs)),
                             "mean_distance": float(np.mean([p["distance"] for p in pairs]))})
            e4[str(k)][rule] = rows
        print(f"{now()} planned k={k}", flush=True)

    # E3 common random numbers.
    crng = np.random.default_rng(DRAW_SEED)
    crn_sets = {**{r: sets[r] for r in RULES6}, "common_null": pool}
    position = {g: i for i, g in enumerate(eligible)}
    e3: dict[str, list[list[str]]] = {name: [] for name in crn_sets}
    for _ in range(N_PANELS):
        keys = crng.random(len(eligible))
        for name, members in crn_sets.items():
            order = sorted(members, key=lambda g: (keys[position[g]], g))
            e3[name].append(sorted(order[:PANEL_N]))

    payload = {
        "provenance": {
            "generated_utc": now(), "git_sha": git_sha(), "script": "scripts/run_panel_noise_floor_2026-11-23.py",
            "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
                sc.OUTPUT, sc.AUDIT / "variant_selection_sensitivity.json", COVARIATES, STORED_EM)},
            "draw_seeds": f"E1: random.Random({DRAW_SEED} + k), k = 1..{args.k}; E4 matching: numpy default_rng({DRAW_SEED} + k); E3: numpy default_rng({DRAW_SEED})",
            "matching": "scripts/run_expression_matched_classification_2026-11-11.py:match_panel, primary design (log mean, log variance), pooled covariance over the 1,566-gene universe",
            "caliper_sd": em.CALIPER_SD,
        },
        "K_planned": args.k, "panels_per_set": N_PANELS, "panel_size": PANEL_N,
        "gene_set_sizes": {name: len(v) for name, v in gene_sets.items()},
        "R5_equals_R2_and_R6_equals_R3_on_eligible_universe": True,
        "E1": e1, "E4": e4, "E3": e3,
    }
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
    with PLAN_SHA.open("x", encoding="utf-8") as stream:
        stream.write(f"{sha256(PLAN)}  {PLAN.relative_to(ROOT)}\n")
    print(f"{now()} wrote {PLAN} ({PLAN.stat().st_size} bytes)", flush=True)
    return 0


# ----------------------------------------------------------------------- score
def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["panel_hash"]] = row["result"]
    return out


def caches() -> dict[str, dict[str, Any]]:
    merged = {}
    merged.update(sc.load_checkpoint())        # read only
    merged.update(read_jsonl(OLD_EM_CHECKPOINT))  # read only
    merged.update(read_jsonl(CHECKPOINT))
    return merged


def ordered_panels(p: dict[str, Any], k_max: int) -> list[list[str]]:
    """E3 first, then for each k its E1 panels then its E4 panels."""
    out = [genes for name in sorted(p["E3"]) for genes in p["E3"][name]]
    for k in range(1, k_max + 1):
        out += [genes for name in E1_SETS for genes in p["E1"][str(k)][name]]
        out += [row["genes"] for rule in RULES4 for row in p["E4"][str(k)][rule]]
    return out


def log(text: str) -> None:
    line = f"{now()} {text}"
    print(line, flush=True)
    with SCORE_LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def score(args: argparse.Namespace) -> int:
    p = json.loads(PLAN.read_text())
    cached = caches()
    stored = json.loads(sc.OUTPUT.read_text())
    queue: list[tuple[str, list[str]]] = []
    own = read_jsonl(CHECKPOINT)
    # Determinism check: rescore three panels whose scores are stored from the original experiment.
    for row in (stored["draws"]["R1_most_recurrent"][0], stored["draws"]["R3_lowest_pathogenicity"][0], stored["draws"]["common_null"][0]):
        if "verify:" + row["panel_hash"] not in own:
            queue.append(("verify:" + row["panel_hash"], row["genes"]))
    seen = set(cached)
    for genes in ordered_panels(p, p["K_planned"]):
        key = sc.panel_hash(genes)
        if key not in seen:
            queue.append((key, genes))
            seen.add(key)
    log(f"score start: pending={len(queue)} cached={len(cached)} workers={args.workers}")
    if not queue:
        return 0
    started = time.perf_counter()
    context = mp.get_context("spawn")
    with context.Pool(processes=args.workers, initializer=sc.initialise_worker, initargs=(sc.config(),)) as pool:
        for done, (key, result) in enumerate(pool.imap(sc.score_task, queue, chunksize=1), start=1):
            with CHECKPOINT.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"panel_hash": key, "result": result}, sort_keys=True) + "\n")
            if done % 50 == 0 or done == len(queue):
                rate = (time.perf_counter() - started) / done
                log(f"scored {done}/{len(queue)}; {rate:.2f}s per panel aggregate; eta {rate * (len(queue) - done) / 3600:.1f}h")
    log(f"score end: wall_seconds_this_session={time.perf_counter() - started:.0f}")
    return 0


# ---------------------------------------------------------------------- report
def pct(null: np.ndarray, value: float) -> float:
    return float(100 * np.mean(null < value))


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {"p95": float(np.percentile(values, 95)), "p99": float(np.percentile(values, 99)),
            "max": float(values.max()), "n_pairs": int(len(values))}


def pair_diffs(means: list[float]) -> np.ndarray:
    return np.array([abs(a - b) for a, b in itertools.combinations(means, 2)])


def bootstrap_ci(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def wall_time() -> dict[str, Any]:
    if not SCORE_LOG.is_file():
        return {"status": "NOT_COMPUTED", "reason": "no score log"}
    sessions = [float(line.rsplit("=", 1)[1]) for line in SCORE_LOG.read_text().splitlines() if "wall_seconds_this_session=" in line]
    return {"scoring_sessions_completed": len(sessions), "wall_seconds_total": float(sum(sessions)),
            "wall_hours_total": float(sum(sessions)) / 3600, "source": str(SCORE_LOG.relative_to(ROOT))}


def report(args: argparse.Namespace) -> int:
    from scipy import stats

    p = json.loads(PLAN.read_text())
    cached = caches()
    own = read_jsonl(CHECKPOINT)

    def f1(genes):
        hit = cached.get(sc.panel_hash(genes))
        return None if hit is None else hit["macro_f1"]

    # Largest complete prefix of k (E1 and E4 both fully scored).
    k_used = 0
    for k in range(1, p["K_planned"] + 1):
        panels = [g for name in E1_SETS for g in p["E1"][str(k)][name]] + [r["genes"] for rule in RULES4 for r in p["E4"][str(k)][rule]]
        if any(f1(g) is None for g in panels):
            break
        k_used = k
    status = "DONE" if k_used >= K_MIN else "PARTIAL"
    stored = json.loads(sc.OUTPUT.read_text())
    stored_means = {r: stored["summary"][r]["mean"] for r in RULES6}

    # E1.
    e1_means = {name: [float(np.mean([f1(g) for g in p["E1"][str(k)][name]])) for k in range(1, k_used + 1)] for name in E1_SETS}
    e1_null = {name: pair_diffs(v) for name, v in e1_means.items()}
    unique_e1 = {sc.panel_hash(g) for k in range(1, k_used + 1) for name in E1_SETS for g in p["E1"][str(k)][name]}
    e1 = {"K_used": k_used, "status": status,
          "gene_sets": {name: {"set_means": e1_means[name], **(quantiles(e1_null[name]) if k_used >= 2 else {"status": "NOT_COMPUTED", "reason": "fewer than 2 complete sets"})} for name in E1_SETS}}
    pooled = np.concatenate([e1_null[n] for n in E1_SETS]) if k_used >= 2 else np.array([])
    if k_used >= 2:
        e1["pooled_same_set_null"] = quantiles(pooled)

    # E2.
    e2 = {"source": str(sc.OUTPUT.relative_to(ROOT)), "null": "pooled same-set |difference in set means| from E1 (R1-R4 and pool)", "pairs": {}}
    for a, b in itertools.combinations(RULES6, 2):
        gap = stored_means[a] - stored_means[b]
        row = {"observed_gap": gap, "abs_gap": abs(gap),
               "same_gene_set": SAME_SET.get(b) == a or SAME_SET.get(a) == b,
               "percentile_in_pooled_same_set_null": pct(pooled, abs(gap)) if len(pooled) else "NOT_COMPUTED: fewer than 2 complete sets"}
        set_a, set_b = SAME_SET.get(a, a), SAME_SET.get(b, b)
        if set_a == set_b and k_used >= 2:
            row["percentile_in_own_gene_set_null"] = pct(e1_null[set_a], abs(gap))
            row["own_gene_set"] = set_a
        e2["pairs"][f"{a}__vs__{b}"] = row
    e2["R2_vs_R5"] = e2["pairs"]["R2_highest_pathogenicity__vs__R5_any_variant_passes"]

    # E3.
    crn = {name: np.array([f1(g) if f1(g) is not None else np.nan for g in p["E3"][name]]) for name in p["E3"]}
    e3_complete = all(not np.isnan(v).any() for v in crn.values())
    e3: dict[str, Any] = {"status": "DONE" if e3_complete else "NOT_COMPUTED: E3 panels not all scored",
                          "draws": N_PANELS, "bootstrap": {"resamples": N_BOOT, "seed": BOOT_SEED, "statistic": "mean paired difference, percentile interval"}}
    if e3_complete:
        e3["rule_means"] = {name: float(v.mean()) for name, v in crn.items()}
        e3["identical_panels"] = {f"{a}__vs__{b}": all(x == y for x, y in zip(p["E3"][a], p["E3"][b])) for a, b in (("R2_highest_pathogenicity", "R5_any_variant_passes"), ("R3_lowest_pathogenicity", "R6_all_variants_pass"))}
        e3["paired_differences"] = {}
        for a, b in itertools.combinations([*RULES6, "common_null"], 2):
            d = crn[a] - crn[b]
            e3["paired_differences"][f"{a}__minus__{b}"] = {"mean": float(d.mean()), "ci95_bootstrap": bootstrap_ci(d), "all_zero": bool(np.all(d == 0))}
        fr6 = stats.friedmanchisquare(*(crn[r] for r in RULES6))
        fr4 = stats.friedmanchisquare(*(crn[r] for r in RULES4))
        e3["friedman_six_rules"] = {"statistic": float(fr6.statistic), "p_value": float(fr6.pvalue), "blocks": N_PANELS}
        e3["friedman_four_distinct_gene_sets_R1_R4"] = {"statistic": float(fr4.statistic), "p_value": float(fr4.pvalue), "blocks": N_PANELS}
        e3["unique_panels"] = len({sc.panel_hash(g) for v in p["E3"].values() for g in v})

    # E4.
    em_stored = json.loads(STORED_EM.read_text())["B6_designs"]["primary"]["rules"]
    e4: dict[str, Any] = {"K_used": k_used, "status": status, "design": "primary (Mahalanobis on log mean and log variance), caliper 0.25 SD", "rules": {}}
    unique_e4 = set()
    for rule in RULES4:
        means = [float(np.mean([f1(r["genes"]) for r in p["E4"][str(k)][rule]])) for k in range(1, k_used + 1)]
        gaps = [e1_means[rule][i] - means[i] for i in range(k_used)]
        distinct = [len({sc.panel_hash(r["genes"]) for r in p["E4"][str(k)][rule]}) for k in range(1, k_used + 1)]
        outside = [sum(r["pairs_outside_caliper"] for r in p["E4"][str(k)][rule]) for k in range(1, k_used + 1)]
        unique_e4 |= {sc.panel_hash(r["genes"]) for k in range(1, k_used + 1) for r in p["E4"][str(k)][rule]}
        block: dict[str, Any] = {"matched_set_means": means, "distinct_matched_panels_per_set": distinct,
                                 "gene_pairs_outside_caliper_per_set": outside, "gene_pairs_per_set": N_PANELS * PANEL_N,
                                 "matched_gap_per_set": gaps}
        if k_used >= 2:
            block["matched_same_rule_noise"] = quantiles(pair_diffs(means))
            block["matched_gap_noise"] = quantiles(pair_diffs(gaps))
        e4["rules"][rule] = block
    for rule in RULES6:
        source = SAME_SET.get(rule, rule)
        gap = em_stored[rule]["matched_gap"]
        row = {"matched_gap_2026_11_11": gap, "noise_from_gene_set": source}
        if k_used >= 2:
            p95 = e4["rules"][source]["matched_same_rule_noise"]["p95"]
            row.update({"matched_same_rule_noise_p95": p95, "exceeds_p95": abs(gap) > p95,
                        "matched_gap_noise_p95": e4["rules"][source]["matched_gap_noise"]["p95"],
                        "exceeds_matched_gap_noise_p95": abs(gap) > e4["rules"][source]["matched_gap_noise"]["p95"]})
        else:
            row["status"] = "NOT_COMPUTED: fewer than 2 complete sets"
        e4.setdefault("comparison_with_2026_11_11", {})[rule] = row

    # Determinism.
    det = []
    for row in (stored["draws"]["R1_most_recurrent"][0], stored["draws"]["R3_lowest_pathogenicity"][0], stored["draws"]["common_null"][0]):
        fresh = own.get("verify:" + row["panel_hash"])
        det.append({"panel_hash": row["panel_hash"], "stored_macro_f1": row["macro_f1"],
                    "rescored_macro_f1": None if fresh is None else fresh["macro_f1"],
                    "identical": None if fresh is None else fresh["macro_f1"] == row["macro_f1"]})

    artifact = {
        "provenance": {"generated_utc": now(), "git_sha": git_sha(), "script": "scripts/run_panel_noise_floor_2026-11-23.py",
                       "plan": str(PLAN.relative_to(ROOT)), "plan_sha256": sha256(PLAN), "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
                       "read_only_caches": [str(sc.CHECKPOINT.relative_to(ROOT)), str(OLD_EM_CHECKPOINT.relative_to(ROOT))],
                       "scorer": "scripts/run_size_controlled_classification.py:score_task -> _COHORT.macro_f1(genes, 1729)",
                       "plan_provenance": p["provenance"]},
        "K_planned": p["K_planned"], "K_used": k_used, "K_min_allowed": K_MIN, "status": status,
        "K_reason": "K = 20 chosen before scoring because K = 50 was estimated at about 167 hours of CPU scoring on this machine (6 workers is the memory ceiling); the task allows K >= 20",
        "unique_panels_scored": {"E1": len(unique_e1), "E4": len(unique_e4), "E3": e3.get("unique_panels"),
                                 "all_parts": len(unique_e1 | unique_e4 | {sc.panel_hash(g) for v in p["E3"].values() for g in v}),
                                 "new_in_this_task": len(own)},
        "wall_time": wall_time(),
        "determinism_check": det,
        "E1_within_rule_noise": e1, "E2_observed_gaps": e2, "E3_common_random_numbers": e3, "E4_matched_noise_floor": e4,
    }
    if RESULT.exists() and not args.overwrite_own:
        raise FileExistsError(RESULT)
    RESULT.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": status, "K_used": k_used, "unique_panels_scored": artifact["unique_panels_scored"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--k", type=int, default=K_TARGET)
    s = sub.add_parser("score")
    s.add_argument("--workers", type=int, default=6)
    r = sub.add_parser("report")
    r.add_argument("--overwrite-own", action="store_true")
    args = parser.parse_args()
    if args.stage == "plan" and args.k < K_MIN:
        raise SystemExit(f"K must be >= {K_MIN}")
    return {"plan": plan, "score": score, "report": report}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
