"""E4 of criteria_2026-12-14.md: worked gene examples (data table and figure)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import run_pi_revision_analyses as engine  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("ds", ROOT / "scripts/run_downsampling_2026-12-14.py")
ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)

OUT = ROOT / "reports/mentor_revision_2026-12-14"
GENES = ["TP53", "EGFR", "PDGFRA", "IDH1"]
THR = 0.564


def main() -> int:
    am, _, _ = engine.load_am_by_gene(set(GENES))
    rows = ds.read_patient_variants("GBM", set(GENES), am)
    df = pd.DataFrame(rows, columns=["patient", "gene", "variant", "position"])
    cnt = df.groupby(["gene", "variant", "position"]).size().rename("patient_count").reset_index()
    cnt["score"] = [am[g][v] for g, v in zip(cnt.gene, cnt.variant)]
    probs = pd.read_csv(OUT / "background_gene_probs_2026-12-14.csv")
    probs = probs[(probs.cohort == "GBM_frozen_1082") & (probs.gene.isin(GENES))]
    out, sel_rows = [], []
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "font.size": 7.5, "axes.titlesize": 7, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
    marks = {"R1": ("o", "R1 most recurrent"), "R2": ("^", "R2 highest score"), "R3": ("v", "R3 lowest score"), "R4": ("s", "R4 lowest position")}
    for ax, gene in zip(axes, GENES):
        g = cnt[cnt.gene == gene].sort_values(["position", "variant"])
        variants = [{"variant": r.variant, "position": r.position, "patient_count": r.patient_count, "score": r.score} for r in g.itertuples()]
        recurrent = min(variants, key=lambda r: (-r["patient_count"], int(r["position"]), r["variant"]))
        highest = max(variants, key=lambda r: (r["score"], -int(r["position"]), r["variant"]))
        lowest = min(variants, key=lambda r: (r["score"], int(r["position"]), r["variant"]))
        first = min(variants, key=lambda r: (int(r["position"]), r["variant"]))
        chosen = {"R1": recurrent, "R2": highest, "R3": lowest, "R4": first}
        n_dam = int((g.score >= THR).sum())
        pr = {w: probs[(probs.gene == gene) & (probs.weighting == w)].iloc[0] for w in ("uniform", "spectrum")}
        for r, v in chosen.items():
            sel_rows.append({"gene": gene, "rule": r, "variant": v["variant"], "position": v["position"], "patient_count": v["patient_count"],
                             "score": v["score"], "passes_0.564": int(v["score"] >= THR)})
        out.append({"gene": gene, "k_variants": len(g), "n_damaging": n_dam, "patients_with_missense": int(g.patient_count.sum()),
                    "p_damaging_uniform": pr["uniform"].p_damaging, "p_damaging_spectrum": pr["spectrum"].p_damaging,
                    **{f"chance_{r}_spectrum": pr["spectrum"][f"chance_{r}"] for r in ("R1", "R2", "R3", "R4")},
                    **{f"chance_{r}_uniform": pr["uniform"][f"chance_{r}"] for r in ("R1", "R2", "R3", "R4")}})
        ax.axhline(THR, color="0.45", lw=0.7, ls="--")
        ax.scatter(g.position, g.score, s=6 + 5 * np.sqrt(g.patient_count), facecolor="0.75", edgecolor="0.35", lw=0.3, zorder=2)
        for i, (r, v) in enumerate(chosen.items()):
            m = marks[r][0]
            ax.scatter([v["position"]], [v["score"]], marker=m, s=34 + 10 * np.sqrt(v["patient_count"]), facecolor="none",
                       edgecolor=["#1b6ca8", "#c0392b", "#2e8b57", "#7d3c98"][i], lw=1.2, zorder=3, label=marks[r][1])
        ax.set_title(f"{gene}\n{len(g)} variants, {n_dam} damaging", fontsize=7)
        ax.set_xlabel("residue")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AlphaMissense score")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"fig_worked_examples_2026-12-14.{ext}", dpi=300, bbox_inches="tight", metadata={"Creator": None, "Producer": None, "Title": None} if ext == "pdf" else None)
    pd.DataFrame(out).to_csv(OUT / "worked_examples_genes_2026-12-14.csv", index=False, mode="x")
    pd.DataFrame(sel_rows).to_csv(OUT / "worked_examples_selected_2026-12-14.csv", index=False, mode="x")
    print(pd.DataFrame(sel_rows).to_string()); print(pd.DataFrame(out).round(4).T.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
