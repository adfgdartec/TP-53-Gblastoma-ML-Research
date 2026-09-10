#!/usr/bin/env python3
"""Extract the v2 ablation matrix (P3) into an audit artifact.

P3 was run to answer one question: does the validator on-vs-off difference survive when
the panel-size confound that got the original -0.1843 withdrawn is reduced? The answer is
recorded here rather than in prose, because the panel sizes came out 64 vs 100 - closer
than the original 32 vs 91, but still not matched.
"""

from __future__ import annotations

import datetime
import json
import statistics as stats
import subprocess
from pathlib import Path
from typing import Any

A = Path("reports/cpu-run/audit")
ROOT = A / "v2_matrix"
ARMS = ("all_on", "grn_off", "mc_dropout_off", "validator_off")


def main() -> int:
    by: dict[str, list[dict[str, Any]]] = {}
    for rj in sorted(ROOT.glob("*/run.json")):
        r = json.loads(rj.read_text(encoding="utf-8"))
        by.setdefault(r["ablation"]["name"], []).append(
            {
                "seed": r["seed"],
                "macro_f1": r["metrics"]["macro_f1"],
                "balanced_accuracy": r["metrics"]["balanced_accuracy"],
                "mask_genes": r["n_final_mask_genes"],
                "input_genes": r["n_input_genes"],
            }
        )
    if sorted(by) != sorted(ARMS):
        print(f"incomplete matrix: have {sorted(by)}")
        return 1

    arms: dict[str, Any] = {}
    for arm in ARMS:
        runs = sorted(by[arm], key=lambda x: int(x["seed"]))
        f1 = [float(x["macro_f1"]) for x in runs]
        arms[arm] = {
            "n_seeds": len(runs),
            "mask_genes": runs[0]["mask_genes"],
            "macro_f1_mean": stats.mean(f1),
            "macro_f1_sd": stats.stdev(f1) if len(f1) > 1 else 0.0,
            "per_seed": runs,
        }

    def paired(a: str, b: str) -> dict[str, Any]:
        seeds = sorted({int(x["seed"]) for x in by[a]} & {int(x["seed"]) for x in by[b]})
        diffs = [
            next(float(x["macro_f1"]) for x in by[a] if int(x["seed"]) == s)
            - next(float(x["macro_f1"]) for x in by[b] if int(x["seed"]) == s)
            for s in seeds
        ]
        return {
            "seeds": seeds,
            "differences": diffs,
            "mean_difference": stats.mean(diffs),
            "sd": stats.stdev(diffs) if len(diffs) > 1 else 0.0,
            "mask_genes_a": arms[a]["mask_genes"],
            "mask_genes_b": arms[b]["mask_genes"],
            "size_matched": arms[a]["mask_genes"] == arms[b]["mask_genes"],
        }

    v_on_off = paired("all_on", "validator_off")
    ratio_v2 = arms["validator_off"]["mask_genes"] / arms["all_on"]["mask_genes"]
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()

    out = {
        "provenance": {
            "generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": sha,
            "sources": [str(ROOT / "*" / "run.json"), str(ROOT / "manifest.json")],
            "question": "does the validator on-vs-off difference survive a reduced panel-size gap?",
        },
        "runs_completed": sum(len(v) for v in by.values()),
        "arms": arms,
        "paired_differences": {
            "validator_on_minus_off": v_on_off,
            "grn_on_minus_off": paired("all_on", "grn_off"),
            "mc_dropout_on_minus_off": paired("all_on", "mc_dropout_off"),
        },
        "panel_size_confound": {
            "verdict": "NOT RESOLVED - the arms are still not size-matched",
            "v2_sizes": {
                "validator_on": arms["all_on"]["mask_genes"],
                "validator_off": arms["validator_off"]["mask_genes"],
            },
            "v2_size_ratio": round(ratio_v2, 3),
            "original_sizes": {"validator_on": 32, "validator_off": 91},
            "original_size_ratio": round(91 / 32, 3),
            "original_difference": -0.1843,
            "v2_difference": v_on_off["mean_difference"],
            "reading": (
                "the size gap narrowed from 2.844x to "
                f"{ratio_v2:.3f}x and the apparent validator penalty shrank from -0.1843 to "
                f"{v_on_off['mean_difference']:.4f}. Two points are not a trend and no "
                "extrapolation to a matched panel is made here, but the direction is what a "
                "size artifact predicts and it is not what a genuine validator penalty of "
                "fixed magnitude would predict."
            ),
            "consequence": (
                "the validator on-vs-off difference stays WITHDRAWN as a validator effect. "
                "Report the v2 matrix as a sensitivity showing the sign is reproducible under a "
                "different panel construction while the magnitude tracks the size gap. A "
                "size-matched arm was never run and remains future work."
            ),
        },
        "incidental": {
            "mc_dropout_off_sd": arms["mc_dropout_off"]["macro_f1_sd"],
            "mc_dropout_off_note": (
                "exactly zero across three seeds - without dropout the path is fully "
                "deterministic, so the seed does not enter the computation"
            ),
            "grn_effect": (
                "GRN enabled scored slightly lower than GRN disabled "
                f"({arms['all_on']['macro_f1_mean']:.4f} vs {arms['grn_off']['macro_f1_mean']:.4f}), "
                "consistent with the earlier finding that the GRN prior's effect is within noise"
            ),
        },
    }
    (A / "v2_matrix_result.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {A / 'v2_matrix_result.json'}")
    for arm in ARMS:
        a = arms[arm]
        print(
            f"  {arm:<16} {a['mask_genes']:>4} genes  {a['macro_f1_mean']:.6f} +- {a['macro_f1_sd']:.6f}"
        )
    print(
        f"  validator on-off {v_on_off['mean_difference']:+.4f}  size_matched={v_on_off['size_matched']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
