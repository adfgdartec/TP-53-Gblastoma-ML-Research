"""Figures for the November 2026 revision, drawn only from committed result files.

fig_matched_gap      gap over expression-matched panels, Neftel and CARE (replaces Fig. 6)
fig_shared_draws     rule-vs-rule differences on shared random draws, with same-set noise
fig_driver_content   share of Bailey drivers in each rule's set against random variant choice
fig_fold_by_cancer   R2/R3 fold per cancer under AlphaMissense and ESM1b (replaces Fig. 9)

House style of the earlier figure scripts: serif 7.5 pt, teal/slate palette, open top and
right spines, PDF metadata blank. Column width 3.3 in (AAAI).
"""
import csv, json, os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_2026-11-26")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/mentor_revision_2026-11-26/figures"; OUT.mkdir(parents=True, exist_ok=True)
INK, TEAL, SLATE, MIST = "#495362", "#4b6d60", "#8997a2", "#d1dfe6"
W = 3.3
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
RULES = ["R1_most_recurrent", "R2_highest_pathogenicity", "R3_lowest_pathogenicity", "R4_lowest_integer_position"]
SHORT = {"R1_most_recurrent": "R1", "R2_highest_pathogenicity": "R2", "R3_lowest_pathogenicity": "R3",
         "R4_lowest_integer_position": "R4"}

def jload(p): return json.loads((ROOT / p).read_text())
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300,
                    metadata={"Creator": None, "Producer": None, "Title": None} if ext == "pdf" else {"Software": None})
    plt.close(fig)

# 1. gap over expression-matched panels, one panel per cohort (their scales differ ~6x)
nef = jload("reports/mentor_revision_2026-11-11/expression_matched_classification_2026-11-11.json")["B6_designs"]["primary"]["rules"]
care = jload("reports/mentor_revision_2026-11-26/care_matched_panels_2026-11-26.json")["matched"]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.55))
x = np.arange(4)
for ax, title, pts in (
    (axes[0], "Neftel", [(nef[r]["paired_diff_mean"], *nef[r]["paired_diff_ci95_bootstrap"]) for r in RULES]),
    (axes[1], "CARE", [(care[SHORT[r]]["mean_paired_difference"], *care[SHORT[r]]["ci95"]) for r in RULES])):
    m = np.array([p[0] for p in pts]); lo = np.array([p[1] for p in pts]); hi = np.array([p[2] for p in pts])
    clears = lo > 0
    ax.axhline(0, color=INK, lw=0.5, ls=(0, (2, 2)))
    ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=SLATE, elinewidth=0.9, capsize=0)
    ax.scatter(x[clears], m[clears], s=16, color=TEAL, zorder=3, linewidths=0)
    ax.scatter(x[~clears], m[~clears], s=16, facecolor="white", edgecolor=TEAL, linewidths=0.9, zorder=3)
    ax.set_xticks(x, ["R1", "R2", "R3", "R4"]); ax.set_xlim(-0.5, 3.5); ax.set_title(title, pad=3)
axes[0].set_ylabel("Macro-F1 gap over\nmatched panels")
axes[1].set_ylim(0, None)
fig.tight_layout(w_pad=1.2)
save(fig, "fig_matched_gap")

# 2. rule-vs-rule differences on shared random draws, against same-set noise
e = jload("reports/mentor_revision_2026-11-23/panel_noise_floor_2026-11-23.json")
pdiff = e["E3_common_random_numbers"]["paired_differences"]; noise = e["E1_within_rule_noise"]["pooled_same_set_null"]["p95"]
pairs = [("R1_most_recurrent", "R2_highest_pathogenicity"), ("R1_most_recurrent", "R3_lowest_pathogenicity"),
         ("R1_most_recurrent", "R4_lowest_integer_position"), ("R2_highest_pathogenicity", "R3_lowest_pathogenicity"),
         ("R2_highest_pathogenicity", "R4_lowest_integer_position"), ("R3_lowest_pathogenicity", "R4_lowest_integer_position")]
rows = [(f"{SHORT[a]} − {SHORT[b]}", pdiff[f"{a}__minus__{b}"]) for a, b in pairs]
fig, ax = plt.subplots(figsize=(W, 1.75))
y = np.arange(len(rows))[::-1]
ax.axvspan(-noise, noise, color=MIST, lw=0, zorder=0)
ax.axvline(0, color=INK, lw=0.5, ls=(0, (2, 2)), zorder=1)
for yi, (label, d) in zip(y, rows):
    lo, hi = d["ci95_bootstrap"]; clears = lo > 0 or hi < 0
    ax.plot([lo, hi], [yi, yi], color=SLATE, lw=0.9, zorder=2)
    ax.scatter([d["mean"]], [yi], s=16, zorder=3, color=TEAL if clears else "white", edgecolor=TEAL, linewidths=0.9)
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlabel("Difference in mean macro-F1 (shared draws)")
ax.text(noise, y[0] + 0.55, " same-set noise, 95%", va="center", ha="left", fontsize=6.5, color=SLATE)
ax.set_ylim(-0.6, len(rows) - 0.2)
save(fig, "fig_shared_draws")

# 3. share of Bailey drivers in each rule's set against 1,000 random single-variant rules
rr = list(csv.DictReader((ROOT / "reports/mentor_revision_2026-11-25/random_rule_percentiles_2026-11-25.csv").open()))
cohorts = [("GBM_frozen_1082", "GBM"), ("LUAD_961", "LUAD"), ("SKCM_961", "SKCM")]
marks = {"R1": ("o", TEAL, TEAL), "R2": ("s", "white", SLATE), "R3_core": ("^", "white", TEAL), "R4": ("D", SLATE, SLATE)}
names = {"R1": "R1", "R2": "R2", "R3_core": "R3 (core)", "R4": "R4"}
offs = {"R1": -0.18, "R2": -0.06, "R3_core": 0.06, "R4": 0.18}
fig, ax = plt.subplots(figsize=(W, 1.75))
for i, (key, lab) in enumerate(cohorts):
    sub = {r["set"]: r for r in rr if r["cohort"] == key}
    lo, hi = json.loads(sub["R1"]["random_precision_95"]); med = float(sub["R1"]["random_precision_median"])
    ax.add_patch(plt.Rectangle((i - 0.3, lo * 100), 0.6, (hi - lo) * 100, color=MIST, lw=0, zorder=0))
    ax.plot([i - 0.3, i + 0.3], [med * 100] * 2, color=SLATE, lw=0.6, zorder=1)
    for s, (mk, fc, ec) in marks.items():
        ax.scatter(i + offs[s], float(sub[s]["precision_Bailey"]) * 100, marker=mk, s=15, facecolor=fc,
                   edgecolor=ec, linewidths=0.8, zorder=3, label=names[s] if i == 0 else None)
ax.set_xticks(range(3), [c[1] for c in cohorts]); ax.set_xlim(-0.55, 2.55); ax.set_ylim(bottom=-0.05)
ax.set_ylabel("Known drivers in set (%)")
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, borderaxespad=0, labelspacing=0.5)
ax.text(1.0, 0.02, "band: 95% of random\nvariant choices", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=SLATE)
save(fig, "fig_driver_content")

# 4. R2/R3 fold per cancer, both validators, on the 961 shared genes (log scale)
st = [r for r in csv.DictReader((ROOT / "reports/mentor_revision_2026-11-23/straddle_table_2026-11-23.csv").open())
      if r["gene_set"] == "961_universe"]
order = ["GBM", "LUAD", "SKCM"]
share = {r["cohort"]: float(r["multi_variant_share"]) for r in st}
fig, ax = plt.subplots(figsize=(W, 1.7))
for score, color, mk, fc in (("AlphaMissense", TEAL, "o", TEAL), ("ESM1b", SLATE, "s", "white")):
    v = [float(next(r for r in st if r["cohort"] == c and r["score"] == score)["fold_R2_over_R3"]) for c in order]
    ax.plot(range(3), v, color=color, lw=1.2, zorder=2)
    ax.scatter(range(3), v, marker=mk, s=16, facecolor=fc, edgecolor=color, linewidths=0.9, zorder=3)
    for i, val in enumerate(v):
        above = score == "AlphaMissense"
        ax.annotate(f"{val:.2f}", (i, val), xytext=(0, 5 if above else -6), textcoords="offset points",
                    ha="center", va="bottom" if above else "top", fontsize=6.5, color=INK)
    ax.annotate(score, (2, v[-1]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=7, color=color)
ax.set_yscale("log"); ax.set_ylim(1.35, 60); ax.set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"]); ax.minorticks_off()
ax.set_xticks(range(3), [f"{c}\n({share[c]:.2f})" for c in order]); ax.set_xlim(-0.3, 3.05)
ax.set_xlabel("Cancer (share of genes with several variants)")
ax.set_ylabel("Fold difference R2 / R3")
save(fig, "fig_fold_by_cancer")
print("written:", sorted(p.name for p in OUT.iterdir()))
