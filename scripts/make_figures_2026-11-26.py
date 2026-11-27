"""Figures for the November 2026 revision, drawn only from committed result files.

fig_classification   (a) Neftel and (b) CARE gap over expression-matched panels,
                     (c) rule differences on shared draws against same-set noise
fig_cancers          (a) R2/R3 fold per cancer under both validators,
                     (b) share of known drivers per rule against random variant choice

Two-column width (6.9 in), serif 7.5 pt, teal/slate palette, PDF metadata blank.
"""
import csv, json, os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_2026-11-26")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-11-26/figures"; OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("fig_*"): old.unlink()
INK, TEAL, SLATE, MIST, GRID = "#36404d", "#3f6b5c", "#8997a2", "#dbe6ea", "#e9edf0"
WIDE = 6.9
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "mathtext.fontset": "dejavuserif", "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
RULES = ["R1_most_recurrent", "R2_highest_pathogenicity", "R3_lowest_pathogenicity", "R4_lowest_integer_position"]
SHORT = dict(zip(RULES, ["R1", "R2", "R3", "R4"]))

def jload(p): return json.loads((ROOT / p).read_text())
def titled(ax, tag, text): ax.set_title(r"$\mathbf{" + tag + "}$   " + text, loc="left", pad=5)
def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "Title": None})
    fig.savefig(OUT / f"{name}.png", dpi=300, metadata={"Software": None}); plt.close(fig)
def point(ax, x, y, lo, hi, clears):
    ax.plot([x, x], [lo, hi], color=SLATE, lw=1.0, solid_capstyle="butt", zorder=2)
    ax.scatter([x], [y], s=18, zorder=3, facecolor=TEAL if clears else "white", edgecolor=TEAL, linewidths=0.9)

# ---------------------------------------------------------------- classification
nef = jload("reports/mentor_revision_2026-11-11/expression_matched_classification_2026-11-11.json")["B6_designs"]["primary"]["rules"]
care = jload("reports/mentor_revision_2026-11-26/care_matched_panels_2026-11-26.json")["matched"]
e = jload("reports/mentor_revision_2026-11-23/panel_noise_floor_2026-11-23.json")
pdiff = e["E3_common_random_numbers"]["paired_differences"]; noise = e["E1_within_rule_noise"]["pooled_same_set_null"]["p95"]

fig = plt.figure(figsize=(WIDE, 1.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.45], wspace=0.42)
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
for ax, tag, title, pts in (
    (axes[0], "a", "Neftel, matched control", [(nef[r]["paired_diff_mean"], *nef[r]["paired_diff_ci95_bootstrap"]) for r in RULES]),
    (axes[1], "b", "CARE, matched control", [(care[SHORT[r]]["mean_paired_difference"], *care[SHORT[r]]["ci95"]) for r in RULES])):
    for i, (m, lo, hi) in enumerate(pts): point(ax, i, m, lo, hi, lo > 0)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(4), ["R1", "R2", "R3", "R4"]); ax.set_xlim(-0.6, 3.6); ax.tick_params(axis="x", length=0)
    titled(ax, tag, title)
axes[0].set_ylabel("Gap over matched panels\n(macro-F1)")
axes[1].set_ylim(0, 0.1)
pairs = [("R1", "R2"), ("R1", "R3"), ("R1", "R4"), ("R2", "R3"), ("R2", "R4"), ("R3", "R4")]
full = {v: k for k, v in SHORT.items()}
ax = axes[2]; ax.grid(False); ax.grid(True, axis="x", color=GRID, lw=0.6)
ax.axvspan(-noise, noise, color=MIST, lw=0, zorder=0)
ax.axvline(0, color=INK, lw=0.6, zorder=1)
for k, (a, b) in enumerate(pairs):
    d = pdiff[f"{full[a]}__minus__{full[b]}"]; lo, hi = d["ci95_bootstrap"]; yk = len(pairs) - 1 - k
    ax.plot([lo, hi], [yk, yk], color=SLATE, lw=1.0, zorder=2)
    ax.scatter([d["mean"]], [yk], s=18, zorder=3, facecolor=TEAL if (lo > 0 or hi < 0) else "white", edgecolor=TEAL, linewidths=0.9)
ax.set_yticks(range(len(pairs)), [f"{a} − {b}" for a, b in pairs][::-1]); ax.tick_params(axis="y", length=0)
ax.set_ylim(-0.7, len(pairs) - 0.3); ax.set_xlabel("Macro-F1 difference")
ax.set_xticks([-0.005, 0, 0.005, 0.01, 0.015], ["\u22120.005", "0", "0.005", "0.010", "0.015"])
titled(ax, "c", "Rule against rule (Neftel)")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=TEAL, ms=4.5, label="95% CI excludes 0"),
                    Line2D([], [], marker="o", ls="", mfc="white", mec=TEAL, ms=4.5, label="95% CI includes 0"),
                    Patch(color=MIST, label="same-set noise (95%)")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.04), handletextpad=0.3, columnspacing=1.6)
save(fig, "fig_classification")

# ---------------------------------------------------------------- cancers
st = [r for r in csv.DictReader((ROOT / "reports/mentor_revision_2026-11-23/straddle_table_2026-11-23.csv").open())
      if r["gene_set"] == "961_universe"]
rr = list(csv.DictReader((ROOT / "reports/mentor_revision_2026-11-25/random_rule_percentiles_2026-11-25.csv").open()))
order = ["GBM", "LUAD", "SKCM"]; share = {r["cohort"]: float(r["multi_variant_share"]) for r in st}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.0), gridspec_kw={"wspace": 0.3})
for score, color, fc, mk in (("AlphaMissense", TEAL, TEAL, "o"), ("ESM1b", SLATE, "white", "s")):
    v = [float(next(r for r in st if r["cohort"] == c and r["score"] == score)["fold_R2_over_R3"]) for c in order]
    a1.plot(range(3), v, color=color, lw=1.2, zorder=2, label=score, marker=mk, ms=4.5, mfc=fc, mec=color, mew=0.9)
    for i, val in enumerate(v):
        up = score == "AlphaMissense"
        a1.annotate(f"{val:.1f}", (i, val), xytext=(0, 5 if up else -6), textcoords="offset points",
                    ha="center", va="bottom" if up else "top", fontsize=6.5)
a1.set_yscale("log"); a1.set_ylim(1.4, 60); a1.set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"]); a1.minorticks_off()
a1.set_xticks(range(3), [f"{c}\n{share[c]:.2f}" for c in order]); a1.set_xlim(-0.4, 2.4); a1.tick_params(axis="x", length=0)
a1.set_ylabel("Fold difference R2 / R3"); a1.set_xlabel("Cancer and share of genes with several variants")
a1.legend(loc="upper left", handletextpad=0.4); titled(a1, "a", "Spread between the bounding rules")

cohorts = [("GBM_frozen_1082", "GBM"), ("LUAD_961", "LUAD"), ("SKCM_961", "SKCM")]
sets = [("R1", "o", TEAL, TEAL), ("R2", "s", "white", SLATE), ("R3_core", "^", "white", TEAL), ("R4", "D", SLATE, SLATE)]
labels = {"R1": "R1", "R2": "R2", "R3_core": "R3 (core)", "R4": "R4"}
for i, (key, lab) in enumerate(cohorts):
    sub = {r["set"]: r for r in rr if r["cohort"] == key}
    lo, hi = json.loads(sub["R1"]["random_precision_95"])
    a2.add_patch(plt.Rectangle((i - 0.34, lo * 100), 0.68, (hi - lo) * 100, color=MIST, lw=0, zorder=1))
    for j, (s, mk, fc, ec) in enumerate(sets):
        a2.scatter(i - 0.21 + 0.14 * j, float(sub[s]["precision_Bailey"]) * 100, marker=mk, s=17, facecolor=fc,
                   edgecolor=ec, linewidths=0.9, zorder=3)
a2.set_xticks(range(3), [c[1] for c in cohorts]); a2.set_xlim(-0.55, 2.55); a2.set_ylim(-0.08, 1.6)
a2.tick_params(axis="x", length=0); a2.set_ylabel("Known drivers in set (%)")
titled(a2, "b", "Driver content against random variant choice")
a2.legend(handles=[Line2D([], [], marker=mk, ls="", mfc=fc, mec=ec, mew=0.9, ms=4.5, label=labels[s]) for s, mk, fc, ec in sets]
          + [Patch(color=MIST, label="random choice, 95%")], loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5, handletextpad=0.25, columnspacing=1.1)
save(fig, "fig_cancers")
print(sorted(p.name for p in OUT.iterdir()))
