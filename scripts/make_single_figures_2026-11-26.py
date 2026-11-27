"""One figure per file, one column wide (3.3 in), in the paper's Times face."""
import csv, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

DATA = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyretermes-*.otf"):
    font_manager.fontManager.addfont(str(f))
INK, TEAL, SLATE, BAND = "#2f3a45", "#3f6b5c", "#94a1ab", "#e3eaed"
plt.rcParams.update({"font.family": "TeX Gyre Termes", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "pdf.fonttype": 42,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W, H = 3.3, 1.75
RULES = ["R1_most_recurrent", "R2_highest_pathogenicity", "R3_lowest_pathogenicity", "R4_lowest_integer_position"]
SHORT = dict(zip(RULES, ["R1", "R2", "R3", "R4"])); FULL = {v: k for k, v in SHORT.items()}

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "Title": None})
    fig.savefig(OUT / f"{name}.png", dpi=300, metadata={"Software": None}); plt.close(fig)

def dot(ax, x, y, filled, **kw):
    ax.scatter([x], [y], s=20, zorder=3, facecolor=TEAL if filled else "white", edgecolor=TEAL, linewidths=0.9, **kw)

def gap_plot(name, pts, ylim=None):
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axhline(0, color=INK, lw=0.6)
    for i, (m, lo, hi) in enumerate(pts):
        ax.plot([i, i], [lo, hi], color=SLATE, lw=1.1, solid_capstyle="butt", zorder=2)
        dot(ax, i, m, lo > 0)
    ax.set_xticks(range(4), ["R1", "R2", "R3", "R4"]); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, 3.6); ax.set_ylabel("Macro-F1 gap over\nmatched panels")
    if ylim: ax.set_ylim(*ylim)
    save(fig, name)

nef = json.loads((DATA / "expression_matched_classification_2026-11-11.json").read_text())["B6_designs"]["primary"]["rules"]
care = json.loads((DATA / "care_matched_panels_2026-11-26.json").read_text())["matched"]
gap_plot("fig_matched_neftel", [(nef[r]["paired_diff_mean"], *nef[r]["paired_diff_ci95_bootstrap"]) for r in RULES])
gap_plot("fig_matched_care", [(care[SHORT[r]]["mean_paired_difference"], *care[SHORT[r]]["ci95"]) for r in RULES], (0, 0.1))

e = json.loads((DATA / "panel_noise_floor_2026-11-23.json").read_text())
pdiff = e["E3_common_random_numbers"]["paired_differences"]; noise = e["E1_within_rule_noise"]["pooled_same_set_null"]["p95"]
pairs = [("R1", "R2"), ("R1", "R3"), ("R1", "R4"), ("R2", "R3"), ("R2", "R4"), ("R3", "R4")]
fig, ax = plt.subplots(figsize=(W, 1.95))
ax.axvspan(-noise, noise, color=BAND, lw=0, zorder=0)
ax.axvline(0, color=INK, lw=0.6, zorder=1)
for k, (a, b) in enumerate(pairs):
    d = pdiff[f"{FULL[a]}__minus__{FULL[b]}"]; lo, hi = d["ci95_bootstrap"]; y = len(pairs) - 1 - k
    ax.plot([lo, hi], [y, y], color=SLATE, lw=1.1, zorder=2); dot(ax, d["mean"], y, lo > 0 or hi < 0)
ax.set_yticks(range(len(pairs)), [f"{a} − {b}" for a, b in pairs][::-1]); ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False); ax.set_ylim(-0.6, len(pairs) - 0.4)
ax.set_xticks([-0.005, 0, 0.005, 0.01, 0.015], ["−0.005", "0", "0.005", "0.010", "0.015"])
ax.set_xlabel("Difference in macro-F1")
save(fig, "fig_shared_draws")

st = [r for r in csv.DictReader((DATA / "straddle_table_2026-11-23.csv").open()) if r["gene_set"] == "961_universe"]
order = ["GBM", "LUAD", "SKCM"]; share = {r["cohort"]: float(r["multi_variant_share"]) for r in st}
fig, ax = plt.subplots(figsize=(W, 1.9))
for score, color, fc, mk, side in (("AlphaMissense", TEAL, TEAL, "o", 1), ("ESM1b", SLATE, "white", "s", -1)):
    v = [float(next(r for r in st if r["cohort"] == c and r["score"] == score)["fold_R2_over_R3"]) for c in order]
    ax.plot(range(3), v, color=color, lw=1.2, marker=mk, ms=4.5, mfc=fc, mec=color, mew=0.9, zorder=2)
    for i, val in enumerate(v):
        ax.annotate(f"{val:.1f}", (i, val), xytext=(0, 5 * side), textcoords="offset points", ha="center",
                    va="bottom" if side > 0 else "top", fontsize=7)
    ax.annotate(score, (2, v[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.5, color=color)
ax.set_yscale("log"); ax.set_ylim(1.4, 60); ax.set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"]); ax.minorticks_off()
ax.set_xticks(range(3), [f"{c}\n({share[c]:.2f})" for c in order]); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.35, 2.75)
ax.set_ylabel("Fold difference R2/R3")
save(fig, "fig_fold_cancer")

rr = list(csv.DictReader((DATA / "random_rule_percentiles_2026-11-25.csv").open()))
cohorts = [("GBM_frozen_1082", "GBM"), ("LUAD_961", "LUAD"), ("SKCM_961", "SKCM")]
fig, ax = plt.subplots(figsize=(W, 1.85))
for i, (key, lab) in enumerate(cohorts):
    sub = {r["set"]: r for r in rr if r["cohort"] == key}
    lo, hi = json.loads(sub["R1"]["random_precision_95"])
    ax.add_patch(plt.Rectangle((i - 0.3, lo * 100), 0.6, (hi - lo) * 100, color=BAND, lw=0, zorder=1))
    ax.scatter(i - 0.1, float(sub["R1"]["precision_Bailey"]) * 100, s=22, color=TEAL, zorder=3, label="R1" if i == 0 else None)
    ax.scatter(i + 0.1, float(sub["R3_core"]["precision_Bailey"]) * 100, s=22, marker="^", facecolor="white",
               edgecolor=TEAL, linewidths=0.9, zorder=3, label="Core (R3)" if i == 0 else None)
ax.set_xticks(range(3), [c[1] for c in cohorts]); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.55, 2.55)
ax.set_ylim(-0.08, 1.6); ax.set_ylabel("Known drivers in set (%)")
ax.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1)
save(fig, "fig_driver_content")
print(sorted(p.name for p in OUT.iterdir()))
