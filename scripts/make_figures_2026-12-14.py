"""E5 of criteria_2026-12-14.md: figures regenerated from committed result files. New files only."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-12-14"
FIG = OUT / "figures"
MEM = ROOT / "reports/mentor_revision_2026-11-23/rule_membership_2026-11-23.csv"
RC = ["#1b6ca8", "#c0392b", "#2e8b57", "#7d3c98"]
COH = {"GBM_961": ("Glioblastoma", "#1b6ca8"), "LUAD_961": ("Lung adenocarcinoma", "#c0392b"), "SKCM_961": ("Melanoma", "#2e8b57")}
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ("pdf", "png"):
        p = FIG / f"{name}_2026-12-14.{ext}"
        if p.exists():
            raise FileExistsError(p)
        fig.savefig(p, dpi=300, bbox_inches="tight", metadata={"Creator": None, "Producer": None, "Title": None} if ext == "pdf" else None)
    plt.close(fig)


def fig_background():
    be = pd.read_csv(OUT / "background_expectation_2026-12-14.csv"); be = be[be.weighting == "spectrum"]
    mem = pd.read_csv(MEM); mem = mem[mem.score == "AlphaMissense"]
    fig = plt.figure(figsize=(7.0, 2.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.1], wspace=0.55)
    for i, (c, (name, col)) in enumerate(COH.items()):
        ax = fig.add_subplot(gs[0, i]); d = be[(be.cohort == c) & (be.rule.isin(["R1", "R2", "R3", "R4"]))].set_index("rule")
        for j, r in enumerate(["R1", "R2", "R3", "R4"]):
            ax.plot([j, j], [d.loc[r, "null_lo_2.5"], d.loc[r, "null_hi_97.5"]], color="0.55", lw=5, solid_capstyle="butt", zorder=1)
            ax.plot([j - 0.25, j + 0.25], [d.loc[r, "expected_background"]] * 2, color="0.2", lw=1, zorder=2)
            ax.scatter([j], [d.loc[r, "observed"]], s=22, color=RC[j], zorder=3, edgecolor="white", lw=0.4)
        ax.set_xticks(range(4)); ax.set_xticklabels(["R1", "R2", "R3", "R4"]); ax.set_title(name, fontsize=7.5)
        if i == 0:
            ax.set_ylabel("Confirmed genes")
        ax.text(0.02, 0.97, "abcd"[i], transform=ax.transAxes, fontweight="bold", va="top")
    ax = fig.add_subplot(gs[0, 3])
    for c, (name, col) in COH.items():
        m = mem[mem.cohort == c]; share = (m.n_variants > 1).mean()
        f = be[(be.cohort == c) & (be.rule == "fold_R2_over_R3")].iloc[0]
        ax.scatter([share], [f.observed], s=26, color=col, zorder=3, edgecolor="white", lw=0.4)
        ax.scatter([share], [f.expected_background], s=30, facecolor="none", edgecolor="0.2", marker="D", lw=0.9, zorder=2)
        ax.plot([share, share], [f.observed, f.expected_background], color="0.7", lw=0.6, zorder=1)
        ax.annotate(name.split()[0], (share, f.observed), textcoords="offset points", xytext=((6, 4) if name.startswith("Glio") else (-5, 3)), fontsize=6.5, ha="left" if name.startswith("Glio") else "right")
    ax.set_yscale("log"); ax.set_yticks([3, 10, 30]); ax.set_yticklabels(["3", "10", "30"]); ax.minorticks_off()
    ax.set_xlim(0.5, 1.0); ax.set_xlabel("Genes with 2+ variants"); ax.set_ylabel("R2/R3 fold")
    ax.set_title("Fold", fontsize=7.5); ax.text(0.02, 0.97, "d", transform=ax.transAxes, fontweight="bold", va="top")
    fig.legend(handles=[plt.Line2D([], [], color="0.55", lw=5), plt.Line2D([], [], color="0.2", lw=1), plt.Line2D([], [], marker="o", color="k", ls="", ms=4),
                        plt.Line2D([], [], marker="D", color="0.2", mfc="none", ls="", ms=4)],
               labels=["background 95% range", "background mean", "observed", "background fold"], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.45, -0.1), columnspacing=1.4, handlelength=1.6)
    save(fig, "fig_cross_background")


def fig_downsampling():
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.3))
    for c, (name, col) in COH.items():
        s = pd.read_csv(OUT / f"downsampling_summary_{c.split('_')[0]}_2026-12-14.csv").sort_values("fraction")
        x = s.fraction.values * 100
        axes[0].plot(x, s.fold_mean, marker="o", ms=3, color=col, label=name)
        m = s.fraction < 1
        axes[0].fill_between(x[m.values], s.fold_lo[m], s.fold_hi[m], color=col, alpha=0.18, lw=0)
        axes[1].plot(x, s.core_precision_mean, marker="o", ms=3, color=col)
        axes[1].fill_between(x[m.values], s.core_precision_lo[m], s.core_precision_hi[m], color=col, alpha=0.18, lw=0)
    axes[0].set_yscale("log"); axes[0].set_ylabel("R2/R3 fold"); axes[1].set_ylabel("Core genes also core in full data")
    for a in axes:
        a.set_xlabel("Patients sampled (%)"); a.set_xticks([25, 50, 75, 100])
    axes[1].legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper left", fontsize=6.5); axes[0].text(0.02, 1.02, "a", transform=axes[0].transAxes, fontweight="bold")
    axes[1].text(0.02, 1.02, "b", transform=axes[1].transAxes, fontweight="bold")
    fig.tight_layout(w_pad=2.2); save(fig, "fig_downsampling")


def fig_heat():
    j = pd.read_csv(OUT / "rule_by_predictor_jaccard_2026-12-14.csv")
    order = [f"{r}-{p}" for p in ("AM", "ESM1b") for r in ("R1", "R2", "R3", "R4")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.08})
    for ax, (c, (name, _)) in zip(axes, COH.items()):
        d = j[j.cohort == c].pivot(index="a", columns="b", values="jaccard").loc[order, order]
        im = ax.imshow(d.values, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(8)); ax.set_yticks(range(8)); ax.set_xticklabels([o.replace("-", " ") for o in order], fontsize=5.5, rotation=90)
        ax.set_yticklabels([o.replace("-", " ") for o in order] if c == "GBM_961" else [], fontsize=5.5)
        for a in range(8):
            for b in range(8):
                ax.text(b, a, f"{d.values[a, b]:.2f}"[1:] if d.values[a, b] < 1 else "1", ha="center", va="center", fontsize=4.8, color="white" if d.values[a, b] > 0.6 else "black")
        ax.set_title(name, fontsize=7.5); ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="Jaccard")
    save(fig, "fig_rule_by_predictor")


def fig_workflow():
    fig, ax = plt.subplots(figsize=(3.4, 3.0)); ax.set_xlim(0, 10); ax.set_ylim(-1.2, 10); ax.axis("off")
    def box(x, y, w, h, t, fc="#eef3f8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.25", fc=fc, ec="0.25", lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7)
    def arrow(x0, y0, x1, y1, t=None):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "color": "0.25", "lw": 0.8})
        if t:
            ax.text((x0 + x1) / 2 + 0.15, (y0 + y1) / 2, t, fontsize=6.5, va="center")
    box(1.5, 8.3, 7, 1.3, "Observed missense variants\nof one gene")
    box(1.5, 6.2, 7, 1.3, "Score each variant\n(AlphaMissense, ESM1b)")
    box(1.5, 4.5, 7, 1.3, "Selection rule keeps one variant\nR1, R2, R3 or R4")
    arrow(5, 8.3, 5, 7.5); arrow(5, 6.2, 5, 5.8)
    ax.add_patch(Polygon([[5, 4.0], [7.6, 2.85], [5, 1.7], [2.4, 2.85]], fc="#f6efe6", ec="0.25", lw=0.8)); ax.text(5, 2.85, "score at or\nabove cutoff?", ha="center", va="center", fontsize=6.5)
    arrow(5, 4.1, 5, 4.0)
    box(0.2, 0.0, 3.3, 1.0, "Confirmed", "#e3f2e8"); box(6.5, 0.0, 3.3, 1.0, "Not confirmed", "#f7e4e1")
    arrow(3.4, 2.3, 1.9, 1.05, "yes"); arrow(6.6, 2.3, 8.1, 1.05, "no")
    ax.text(5, -0.55, "A gene with no scored variant is excluded.", ha="center", fontsize=6.5)
    save(fig, "fig_method2_workflow")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    todo = {"fig_background": fig_background, "fig_downsampling": fig_downsampling, "fig_heat": fig_heat, "fig_workflow": fig_workflow}
    for name in (sys.argv[1:] or todo):
        todo[name](); print("ok", name)
