"""Verify the 14 Dec registry: (1) source SHA-256 unchanged, (2) every new entry equals its source cell,
(3) independent recomputations from the raw CSV/JSON of the headline numbers. Writes verification_results_2026-12-14.json (mode x)."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-12-14"
D = "2026-12-14"
TARGET = OUT / f"verification_results_{D}.json"


def resolve(v, pointer):
    for part in pointer.split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        v = v[int(part)] if isinstance(v, list) else v[part]
    return v


def main() -> int:
    paper = json.loads((OUT / f"paper_ready_numbers_{D}.json").read_text())
    checks = []
    def check(name, ok, detail=None):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})
    for rel, dg in paper["provenance"]["source_sha256"].items():
        p = ROOT / rel
        if p.exists():
            check("sha256:" + rel, hashlib.sha256(p.read_bytes()).hexdigest() == dg)
    cache, fails, n = {}, [], 0
    for row in paper["registry"]:
        if not row["part"].startswith(D):
            continue
        n += 1
        src = row["source_file"]
        if src not in cache:
            cache[src] = list(csv.DictReader((ROOT / src).open())) if src.endswith(".csv") else json.loads((ROOT / src).read_text())
        try:
            if src.endswith(".csv"):
                i, col = row["source_key_path"].split("/")[2:]
                obs = float(cache[src][int(i)][col])
            else:
                obs = resolve(cache[src], row["source_key_path"])
            ok = obs == row["value"] if not isinstance(obs, bool) else obs is row["value"]
        except Exception:
            ok = False
        if not ok:
            fails.append(row)
    check("new_registry_entries_match_sources", not fails, {"entries": n, "failed": len(fails), "first": fails[:5]})

    # independent recomputations
    ex = pd.read_csv(OUT / f"background_expectation_{D}.csv")
    ex = ex[ex.weighting == "spectrum"].set_index(["cohort", "rule"])
    es = pd.read_csv(OUT / f"background_expectation_esm1b_{D}.csv")
    es = es[es.weighting == "spectrum"].set_index(["cohort", "rule"])
    for coh in ("LUAD_961", "SKCM_961"):
        fold = ex.loc[(coh, "R2"), "observed"] / ex.loc[(coh, "R3"), "observed"]
        check(f"AM_{coh}_observed_fold", abs(fold - {"LUAD_961": 668 / 72, "SKCM_961": 784 / 24}[coh]) < 1e-9, fold)
    for coh in ("GBM_961", "LUAD_961", "SKCM_961"):
        r3 = es.loc[(coh, "R3")]
        check(f"ESM1b_{coh}_R3_excess", abs((r3.observed - r3.expected_background) - r3.excess) < 1e-6, float(r3.excess))
    check("ESM1b_GBM_R3_243_vs_204", es.loc[("GBM_961", "R3"), "observed"] == 243 and round(es.loc[("GBM_961", "R3"), "expected_background"]) == 204)
    for coh in ("GBM", "LUAD", "SKCM"):
        s = pd.read_csv(OUT / f"downsampling_summary_{coh}_{D}.csv")
        check(f"downsampling_{coh}_fold_monotone", s.fold_mean.is_monotonic_increasing, s.fold_mean.round(2).tolist())
    dr = pd.read_csv(OUT / f"downsampling_draws_GBM_{D}.csv")
    check("downsampling_GBM_200_draws_per_fraction", dr.groupby("fraction").size().eq(200).all(), dr.groupby("fraction").size().to_dict())
    t = pd.read_csv(OUT / f"rule_by_predictor_tests_{D}.csv")
    check("rule_tests_holm_ge_raw", (t.p_holm >= t.p_exact - 1e-300).all())
    w = pd.read_csv(OUT / f"worked_examples_selected_{D}.csv")
    tp = w[(w.gene == "TP53")].set_index("rule")
    check("TP53_R3_fails_others_pass", tp.loc["R3", "passes_0.564"] == 0 and all(tp.loc[r, "passes_0.564"] == 1 for r in ("R1", "R2", "R4")))
    g = json.loads((OUT / f"reproduction_gate_end_{D}.json").read_text())
    check("end_gate_present", bool(g))
    payload = {"checks": checks, "pass_count": sum(c["passed"] for c in checks), "fail_count": sum(not c["passed"] for c in checks)}
    with TARGET.open("x") as s:
        json.dump(payload, s, indent=2, default=str); s.write("\n")
    print(payload["pass_count"], "pass", payload["fail_count"], "fail")
    for c in checks:
        if not c["passed"]:
            print("FAIL", c["name"], str(c["detail"])[:300])
    return 0 if payload["fail_count"] == 0 else 2

if __name__ == "__main__":
    raise SystemExit(main())
