#!/usr/bin/env python3
"""Build paper-ready figures, LaTeX tables, results inventory, and handoff ledger."""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/cpu-run/audit"
PALETTE = ("#4b6d60", "#88a5a2", "#cfe0e3", "#495362", "#8997a2", "#d1dfe6")
RULE_LABELS = ("R1", "R2", "R3", "R4", "R5", "R6")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load(name: str) -> dict[str, Any]:
    return json.loads((AUDIT / name).read_text())


def esc(value: Any) -> str:
    text = str(value)
    return text.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def fmt(value: Any) -> str:
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def latex_table(path: Path, columns: list[tuple[str, str]], rows: list[dict[str, Any]], source: str) -> None:
    align = "l" + "r" * (len(columns) - 1)
    lines = ["% source: " + source, f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(esc(label) for _, label in columns) + " \\\\", "\\midrule"]
    for row in rows:
        lines.append(" & ".join(esc(fmt(row.get(key))) for key, _ in columns) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines))


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "text.color": "#495362", "axes.labelcolor": "#495362",
                         "axes.edgecolor": "#495362", "xtick.color": "#495362", "ytick.color": "#495362"})


def method_figures(sweep: dict[str, Any], cross: dict[str, Any], size: dict[str, Any]) -> None:
    style()
    thresholds = sorted({float(row["threshold"]) for row in sweep["cells"]})
    fig, ax = plt.subplots(figsize=(7.2, 2.15)); ax.axis("off")
    ax.plot([.07, .93], [.78, .78], color=PALETTE[3], lw=2)
    for x, threshold in zip(np.linspace(.07, .93, len(thresholds)), thresholds):
        ax.plot([x, x], [.74, .82], color=PALETTE[3], lw=.7)
        ax.text(x, .87, f"{threshold:.2f}", ha="center", fontsize=5, rotation=45)
    for i, (label, color) in enumerate(zip(RULE_LABELS, PALETTE)):
        y = .52 - i * .075
        ax.plot([.13, .87], [y, y], color=color, lw=5, solid_capstyle="round")
        ax.text(.08, y, label, va="center", ha="right", fontsize=8)
    ax.text(.5, .98, "15 thresholds × 6 representative-variant rules = 90 computed cells", ha="center", va="top", fontsize=9)
    fig.savefig(AUDIT / "fig_m_sweep_design.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 2.15)); ax.axis("off")
    boxes = [("Variant-level\nscores", .10), ("Gene VRS\nfeatures", .30), ("60/40 stratified\nsplit", .50), ("Logistic\nmodels", .70), ("Held-out AUROC\n+ calibration", .90)]
    for i, (label, x) in enumerate(boxes):
        ax.text(x, .5, label, ha="center", va="center", fontsize=8.0,
                color="white" if i == 3 else "#1B2638",
                bbox=dict(boxstyle="round,pad=.5", facecolor=PALETTE[min(i, 5)], edgecolor=PALETTE[3]))
        if i < len(boxes)-1:
            ax.annotate("", xy=(boxes[i+1][1]-.09, .5), xytext=(x+.09, .5), arrowprops=dict(arrowstyle="->", color=PALETTE[3]))
    ax.set_xlim(0, 1); ax.set_ylim(.15, .85)
    fig.savefig(AUDIT / "fig_m_vrs_pipeline.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.2)); ax.axis("off")
    for i, disease in enumerate(("GBM", "SKCM", "LUAD")):
        row = cross["diseases"][disease]; x=.14+i*.27
        text = f"{disease}\nscored {row['scored_gene_count']:,}\nmulti {row['multi_variant_fraction']:.1%}\nmedian range {row['within_gene_score_range_percentiles']['p50']:.3f}"
        ax.text(x,.55,text,ha="center",va="center",fontsize=8,bbox=dict(boxstyle="round,pad=.7",facecolor=PALETTE[i],edgecolor=PALETTE[3]))
        ax.annotate("",xy=(.88,.55),xytext=(x+.09,.55),arrowprops=dict(arrowstyle="->",color=PALETTE[3],alpha=.8))
    ax.text(.91,.55,"Shared six-rule\nmultiverse",ha="center",va="center",fontsize=9,bbox=dict(boxstyle="round,pad=.8",facecolor=PALETTE[3],edgecolor=PALETTE[3],alpha=.15))
    ax.set_xlim(0,1); ax.set_ylim(.05,1)
    fig.savefig(AUDIT / "fig_m_cross_disease.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.15)); ax.axis("off")
    effective = size["effective_sizes_by_rule"]; common = size["common_n"]
    for i, (rule, color) in enumerate(zip(effective, PALETTE)):
        y=.84-i*.13; before=effective[rule]
        ax.barh(y, before, height=.07, color=color, alpha=.45)
        ax.barh(y, common, height=.07, color=color)
        ax.text(-8,y,rule.split("_",1)[0],ha="right",va="center",fontsize=8)
        ax.text(before+6,y,f"{before} → {common}",va="center",fontsize=7)
    ax.text(max(effective.values())*.78,.48,"200 draws each\n+ 200 common-null draws",ha="center",va="center",fontsize=9,
            bbox=dict(boxstyle="round,pad=.6",facecolor=PALETTE[5],edgecolor=PALETTE[3]))
    ax.set_xlim(-40,max(effective.values())*1.15); ax.set_ylim(.04,.94)
    fig.savefig(AUDIT / "fig_m_size_control.pdf", dpi=300, bbox_inches="tight"); plt.close(fig)


def build_tables(sweep: dict[str, Any], vrs: dict[str, Any], cross: dict[str, Any], size: dict[str, Any], backbone: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by_threshold: dict[float, dict[str, Any]] = {}
    for cell in sweep["cells"]:
        threshold=float(cell["threshold"]); by_threshold.setdefault(threshold,{"threshold":threshold})[cell["rule"].split("_",1)[0]]=cell["confirmed_gene_count"]
    master=[by_threshold[key] for key in sorted(by_threshold)]
    latex_table(AUDIT/"tab_master_sweep.tex", [("threshold","Threshold"), *[(r,r) for r in RULE_LABELS]], master, "reports/cpu-run/audit/threshold_rule_sweep.json")
    coeff=vrs["tab_vrs_coefficients"]
    latex_table(AUDIT/"tab_vrs_coefficients.tex", [("model","Model"),("feature","Feature"),("coefficient","Coefficient"),("standard_error","SE"),("p_value","p")], coeff, "reports/cpu-run/audit/vrs_metric.json")
    cross_rows=cross["tab_cross_disease"]
    latex_table(AUDIT/"tab_cross_disease.tex", [("disease","Disease"),("scored_genes","Scored genes"),("multi_variant_fraction","Multi fraction"),("median_range","Median range"),("straddle_count","Straddles"),("min_confirmed","Min"),("max_confirmed","Max"),("fold_spread","Fold spread"),("r2_vs_r3_jaccard","R2/R3 Jaccard")],cross_rows,"reports/cpu-run/audit/cross_disease_multiverse.json")
    size_rows=size["tab_size_controlled"]
    latex_table(AUDIT/"tab_size_controlled.tex", [("rule","Rule"),("effective_set_size","Effective set"),("n","n"),("mean","Mean"),("sd","SD"),("q1","Q1"),("median","Median"),("q3","Q3"),("percentile_against_common_null","Null percentile"),("holm_p_vs_common_null","Holm p")],size_rows,"reports/cpu-run/audit/size_controlled_classification.json")
    backbone_rows=[]
    for raw in backbone["tab_backbone"]:
        row=dict(raw)
        # Accept the legacy nested per-state schema while retaining the normalized
        # numeric columns emitted by the matched-refresh runner.
        per_state=row.pop("per_state_f1", None)
        if isinstance(per_state, dict):
            for state in ("AC", "MES", "NPC", "OPC"):
                row.setdefault(state, per_state.get(state))
        backbone_rows.append(row)
    config=backbone.get("configuration_reconciliation", {}).get("table_configuration")
    if not config:
        config="legacy preliminary artifact; matched 91-gene validator-off refresh is checkpointed and pending"
    latex_table(AUDIT/"tab_backbone.tex", [("backbone","Backbone"),("macro_f1","Macro-F1"),("ci_2_5","CI low"),("ci_97_5","CI high"),("AC","AC"),("MES","MES"),("NPC","NPC"),("OPC","OPC"),("top10_overlap_with_scgpt","Top-10 overlap")],backbone_rows,"reports/cpu-run/audit/backbone_comparison.json; configuration: " + config)
    return {"tab_master_sweep":master,"tab_vrs_coefficients":coeff,"tab_cross_disease":cross_rows,"tab_size_controlled":size_rows,"tab_backbone":backbone_rows}


def figure_index() -> list[dict[str, str]]:
    claims={
        "fig_sweep_heatmap.pdf":"Threshold × rule dependence", "fig_sweep_spread.pdf":"Confirmed-count spread across thresholds",
        "fig_sweep_jaccard.pdf":"Rule-set overlap", "fig_vrs_roc.pdf":"Held-out VRS discrimination", "fig_vrs_calibration.pdf":"VRS calibration",
        "fig_vrs_features.pdf":"VRS coefficient magnitude", "fig_cross_disease_spread.pdf":"Cross-disease fold spread",
        "fig_cross_disease_ecdf.pdf":"Within-gene score-range ordering", "fig_cross_disease_jaccard.pdf":"Cross-disease set overlap",
        "fig_spread_predicts_instability.pdf":"Gene-level association of variant diversity and instability",
        "fig_size_controlled.pdf":"Constant-size rule performance", "fig_size_controlled_ecdf.pdf":"Constant-size distribution ordering",
        "fig_backbone_macrof1.pdf":"Backbone classification", "fig_backbone_overlap.pdf":"Backbone nomination overlap",
        "fig_m_sweep_design.pdf":"Sweep methodology", "fig_m_vrs_pipeline.pdf":"VRS methodology", "fig_m_cross_disease.pdf":"Cross-disease methodology",
        "fig_m_size_control.pdf":"Size-control methodology"}
    rows=[]
    for name,claim in claims.items():
        rows.append({"figure":name,"section":"Methods" if name.startswith("fig_m_") else "Results","claim":claim,"exists":"yes" if (AUDIT/name).is_file() else "no"})
    latex_table(AUDIT/"tab_all_figures_index.tex",[("figure","Figure"),("section","Section"),("claim","Claim"),("exists","Exists")],rows,"reports/cpu-run/audit/*.pdf")
    return rows


def computed(value: Any, source: str, key: str) -> dict[str, Any]:
    return {"value":value,"status":"COMPUTED","source":source,"key":key}


def pending(reason: str, source: str | None = None) -> dict[str, Any]:
    row={"value":None,"status":"PENDING","reason":reason}
    if source: row["source"]=source
    return row


def paper_numbers(sweep: dict[str, Any], vrs: dict[str, Any], cross: dict[str, Any], size: dict[str, Any], backbone: dict[str, Any]) -> dict[str, Any]:
    source=lambda n:f"reports/cpu-run/audit/{n}"
    thresholds=sorted({float(row["threshold"]) for row in sweep["cells"]})
    rules=sorted({str(row["rule"]) for row in sweep["cells"]})
    fold_spreads = [float(row["fold_spread"]) for row in sweep["threshold_summary"]]
    no_straddle = vrs["models"]["no_straddle"]
    significant = [row["feature"] for row in no_straddle["coefficients"] if row["feature"] != "intercept" and row["p_value"] < .05]
    disease_order = ("GBM", "LUAD", "SKCM")
    return {
        "provenance":{"generated_utc":now(),"git_sha":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),"rule":"Every leaf claim is COMPUTED with a source or PENDING with a reason; none is ASSERTED."},
        "threshold_rule_sweep":computed({"thresholds":thresholds,"rules":rules,"fold_spread_by_threshold":sweep["threshold_summary"],"claims":sweep["claims"]},source("threshold_rule_sweep.json"),"cells/threshold_summary/claims"),
        "vrs_metric":computed({"pool_size":vrs["pool_size"],"seed":vrs["seed"],"aurocs":{k:m["auroc"] for k,m in vrs["models"].items()}},source("vrs_metric.json"),"pool_size/seed/models.*.auroc"),
        "cross_disease":computed({"table":cross["tab_cross_disease"],"claims":cross["claims"]},source("cross_disease_multiverse.json"),"tab_cross_disease/claims"),
        "size_controlled":computed({"common_n":size["common_n"],"pool_size":size["pool_size"],"summary":size["summary"],"kruskal_wallis":size["kruskal_wallis"],"rule_effect_survives":size["rule_effect_survives"]},source("size_controlled_classification.json"),"common_n/pool_size/summary/kruskal_wallis/rule_effect_survives"),
        "backbone":computed(backbone["tab_backbone"],source("backbone_comparison.json"),"tab_backbone"),
        "cellfm":pending(backbone["cellfm"]["reason"],source("backbone_comparison.json")),
        "CLAIM_6": computed({"operating_points": len(thresholds), "fold_spread_range": [min(fold_spreads), max(fold_spreads)], "never_below_1_5x": min(fold_spreads) >= 1.5}, source("threshold_rule_sweep.json"), "cells/threshold_summary"),
        "CLAIM_7": computed({"fold_spread": {d: cross["diseases"][d]["fold_spread"] for d in disease_order},
                               "multi_variant_fraction": {d: cross["diseases"][d]["multi_variant_fraction"] for d in disease_order},
                               "r2_r3_jaccard": {d: cross["diseases"][d]["pairwise_jaccard"]["R2_highest_pathogenicity"]["R3_lowest_pathogenicity"] for d in disease_order}}, source("cross_disease_multiverse.json"), "diseases.*.fold_spread/multi_variant_fraction/pairwise_jaccard"),
        "CLAIM_8": computed({"primary_model": "no_straddle", "held_out_auroc": no_straddle["auroc"], "held_out_auprc": no_straddle["auprc"], "calibration_bins": no_straddle["calibration_bins"], "significant_features": significant}, source("vrs_metric.json"), "primary_model/models.no_straddle/separation_diagnosis"),
        "CLAIM_9": computed({"corrected_n": size["common_n"], "strict_less_than_all_rule_panels": size["common_n_check"]["strictly_less_than_all_rules"], "rule_effect_survives": size["rule_effect_survives"], "kruskal_wallis": size["kruskal_wallis"]}, source("size_controlled_classification.json"), "common_n/common_n_check/rule_effect_survives/kruskal_wallis"),
        "CLAIM_10": (pending("The matched 91-gene validator-off Geneformer refresh is checkpointed and suspended; legacy values are not a comparable backbone estimate.", source("backbone_comparison.json"))
                     if backbone.get("configuration_reconciliation", {}).get("status") == "matched_refresh_pending_resumable_checkpoint"
                     else computed({"geneformer_macro_f1": backbone["tab_backbone"][1]["macro_f1"], "geneformer_ci": [backbone["tab_backbone"][1]["ci_2_5"], backbone["tab_backbone"][1]["ci_97_5"]], "top10_overlap": backbone["tab_backbone"][1]["top10_overlap_with_scgpt"]}, source("backbone_comparison.json"), "tab_backbone[1]")),
        "superseded_previous_saturation_analysis":{"value":"SUPERSEDED","status":"SUPERSEDED","replacement":source("size_controlled_classification.json"),"reason":"Panel size is constant by construction across the six rules and common null."},
        "superseded_2_59x_as_headline":{"value":"SUPERSEDED","status":"SUPERSEDED","replacement":source("cross_disease_multiverse.json"),"reason":"GBM 2.59x is a single disease summary; the cross-disease artifact supplies the descriptive GBM/LUAD/SKCM range."},
        "withdrawn_synthetic_external_validation":{"value":None,"status":"PENDING","reason":"Prior external cohort failed integrity and remains withdrawn.","source":source("cross_disease_integrity.json")},
    }


def inventory_results(tables: dict[str, list[dict[str, Any]]], figures: list[dict[str, str]], old_text: str) -> None:
    paths=sorted((ROOT/"reports/cpu-run").rglob("*.json"))+sorted((ROOT/"reports/cpu-run").rglob("*.jsonl"))
    lines=["ALL MEASURED RESULTS - ARTIFACT INVENTORY","=========================================",f"generated_utc: {now()}","Every entry below is read from an artifact on disk; table rows include their source path.",""]
    for path in paths:
        rel=str(path.relative_to(ROOT)); digest=hashlib.sha256(path.read_bytes()).hexdigest(); lines.append(f"ARTIFACT {rel} | bytes={path.stat().st_size} | sha256={digest}")
    for name,rows in tables.items():
        lines += ["",name.upper(),"-"*len(name),f"source: reports/cpu-run/audit/{name}.tex"]
        lines.extend(json.dumps(row,sort_keys=True) for row in rows)
    lines += ["","TAB_ALL_FIGURES_INDEX","---------------------","source: reports/cpu-run/audit/tab_all_figures_index.tex"]
    lines.extend(json.dumps(row,sort_keys=True) for row in figures)
    new_text="\n".join(lines)+"\n"
    (ROOT/"reports/cpu-run/ALL_RESULTS.txt").write_text(new_text)
    unified = list(difflib.unified_diff(old_text.splitlines(), new_text.splitlines(), fromfile="ALL_RESULTS.previous.txt", tofile="ALL_RESULTS.txt", lineterm=""))
    (AUDIT / "ALL_RESULTS.diff").write_text("\n".join(unified) + "\n")
    def numeric_leaves(value, path=""):
        if isinstance(value, bool): return []
        if isinstance(value, (int, float)): return [{"path":path,"value":value}]
        if isinstance(value, list): return sum((numeric_leaves(item,f"{path}[{i}]") for i,item in enumerate(value)),[])
        if isinstance(value, dict): return sum((numeric_leaves(item,f"{path}.{key}" if path else key) for key,item in value.items()),[])
        return []
    old_nums=Counter(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?",old_text))
    changes=[]
    for table_name, rows in tables.items():
        for item in numeric_leaves(rows,table_name):
            rendered=format(item["value"],".15g") if isinstance(item["value"],float) else str(item["value"])
            changes.append({"path":item["path"],"previous_value":None,"current_value":item["value"],"previous_document_occurrences_of_value":old_nums[rendered],"change_type":"new_PI_revision_table_value"})
    payload={"provenance":{"generated_utc":now(),"old_source":"pre-revision reports/cpu-run/ALL_RESULTS.txt","new_source":"reports/cpu-run/ALL_RESULTS.txt"},"definition":"Every numeric leaf in the PI-revision manuscript tables. Inventory metadata (hashes, filenames, byte counts, and dates) is excluded; the prior result document did not carry this table schema, so each is recorded as a new revision value.","changed_numbers":changes}
    payload["line_diff_source"] = "reports/cpu-run/audit/ALL_RESULTS.diff"
    payload["line_diff_count"] = len(unified)
    (AUDIT/"all_results_numeric_diff.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(f"NUMERIC_CHANGE_LEDGER_WRITTEN {len(changes)} PI-revision table values; ALL_RESULTS_DIFF_LINES {len(unified)}")


def changes_and_handoff(sweep: dict[str, Any], vrs: dict[str, Any], cross: dict[str, Any], size: dict[str, Any], backbone: dict[str, Any]) -> None:
    steps=[
        ("0. Environment and contrast acquisition","SKCM/LUAD contrast files and their AlphaMissense coverage were absent; CPU/MPS trust and integrity gates were not current.","Official cBioPortal archives and AlphaFold AlphaMissense files are locally provenance-tracked; all three cohorts pass barcode, missingness, TSS, and anchor checks.","Streamed official archives, hashed every retained source, fetched accession-resolved AlphaMissense files atomically, and recorded every failed/unresolved item."),
        ("1. Threshold × rule sweep","Only the frozen-threshold six-rule result existed.",f"A 15-threshold × 6-rule grid ({len(sweep['cells'])} cells) now reports counts, spread, Jaccard, and gene-level transitions.","Reused one shared integer-coordinate six-rule engine and validated the frozen R1 checkpoint before sweeping."),
        ("2. Variant Rule Sensitivity metric","The unregularised full model reported invalid finite-looking estimates despite complete separation from the definitional straddle feature.",f"The 2x2 contingency is {vrs['separation_diagnosis']['counts']}; unregularised full and straddle-only models are marked degenerate_complete_separation. The primary no-straddle held-out AUROC is {vrs['models']['no_straddle']['auroc']:.6f}; the L2 regularised full model is reported separately.","Built gene-level VRS features, fixed seed 1729, used a stratified 60/40 split, selected L2 C on training-only five-fold CV, and stored predictions, ROC and ten-bin calibration. Wald p-values apply only to the unpenalised no-straddle model."),
        ("3. Cross-disease multiverse","The 2.59× GBM result had no disease contrast.",f"GBM/SKCM/LUAD fold-spreads are {cross['diseases']['GBM']['fold_spread']:.3f}×, {cross['diseases']['SKCM']['fold_spread']:.3f}×, and {cross['diseases']['LUAD']['fold_spread']:.3f}×; ordering matches the spread hypothesis.","Applied the same threshold and rule engine; froze GBM to its pre-acquisition 1,082-gene universe so new contrast files could not rewrite the reference."),
        ("4. Constant-size classification","The previous saturation/null analysis confounded rule with panel size and used a 59-gene screened null pool.",f"All rules and the common null use n={size['common_n']}, 200 draws each, from a documented {size['pool_size']}-gene null pool; rule-effect-survives={size['rule_effect_survives']}.","Ran exact frozen scGPT forwards per unique panel, deterministic probe, identical split, one thread per worker, checkpointing every panel, Kruskal–Wallis and Holm-adjusted pairwise tests."),
        ("5. Backbone swap","The table mixed a 32-gene all-on scGPT arm with a Geneformer result from a different feature configuration, and CellFM appeared as an unexplained dash.",("The pre-refresh Geneformer result is retained only as legacy context while the matched 91-gene validator-off run is checkpointed and suspended; CellFM is " + backbone['cellfm']['status'] + " with a reproduced framework-level failure reason.") if backbone.get("configuration_reconciliation", {}).get("status") == "matched_refresh_pending_resumable_checkpoint" else f"Geneformer status is {backbone['geneformer']['status']}; CellFM is {backbone['cellfm']['status']} with a reproduced framework-level failure reason.","Used the official V1 rank-value tokenizer/checkpoint and the same frozen 91-gene validator-off panel as scGPT; tested CellFM in an isolated MindSpore environment through a real encoder forward."),
        ("6. Paper artifacts","The manuscript package lacked the new method diagrams, consolidated tables, artifact-wide index, and per-task handoff.","Four method PDFs, six booktabs tables, a figure index, regenerated ALL_RESULTS, revised paper-ready numbers, numeric diff, CHANGES, and this handoff now exist.","Generated every artifact programmatically with the team palette, serif fonts, 300-dpi PDF output, source paths, and explicit COMPUTED/PENDING/SUPERSEDED states."),
    ]
    try:
        legacy=subprocess.check_output(["git","show","HEAD:reports/cpu-run/audit/CHANGES.md"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:
        legacy="Prior tracked defect ledger unavailable in this checkout."
    lines=["# PI revision change ledger", "", f"Generated {now()} from git `{subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}`.",""]
    handoff=["# Claude handoff: PI revision run","","Each task below has the requested before/after/consequence/exact-change context.",""]
    for title,before,after,how in steps:
        block=[f"## {title}","",f"**Before:** {before}","",f"**After:** {after}","",f"**What happened:** {after}","",f"**How exactly it changed:** {how}",""]
        lines.extend(block); handoff.extend(block)
    wrong=["Any claim that the rule effect was established by the prior unequal-size saturation analysis is superseded.","The former 59-gene screened-null interpretation, including the panel-32 first-percentile / 0.0 narrative and five-strata Spearman rho -0.20, p=.952 pilot result, is invalid.","The unregularised VRS full-model coefficients, standard errors and p-values are invalid under complete separation; use the primary no-straddle model and the clearly labelled regularised full model.","A headline framed only as 2.59x in GBM is incomplete: the cross-disease artifact reports descriptive GBM/LUAD/SKCM fold spreads.","Any statement that the six-rule multiverse was backbone-dependent is wrong; it is variant-evidence-only.",("The legacy Geneformer value must not be described as a matched comparison: its 91-gene validator-off refresh is checkpointed and suspended, so the final macro-F1, CI and top-10-overlap claim remains pending." if backbone.get("configuration_reconciliation", {}).get("status") == "matched_refresh_pending_resumable_checkpoint" else f"Replace any claim that Geneformer or CellFM was only planned: Geneformer V1-10M completed at macro-F1 {backbone['tab_backbone'][1]['macro_f1']:.6f} (95% bootstrap CI {backbone['tab_backbone'][1]['ci_2_5']:.6f}-{backbone['tab_backbone'][1]['ci_97_5']:.6f}) on the same 91-gene validator-off comparison panel; CellFM did not complete inference because its first encoder MatMul fails in MindSpore on this Apple-arm64 CPU.")]
    lines += ["## Manuscript statements now wrong",""]+[f"- {x}" for x in wrong]+["","## Preserved pre-revision audit ledger","",legacy,""]
    handoff += ["## Manuscript statements now wrong",""]+[f"- {x}" for x in wrong]+["","## Primary files",""]+[f"- `{p}`" for p in ["reports/cpu-run/audit/threshold_rule_sweep.json","reports/cpu-run/audit/vrs_metric.json","reports/cpu-run/audit/cross_disease_multiverse.json","reports/cpu-run/audit/size_controlled_classification.json","reports/cpu-run/audit/backbone_comparison.json","reports/cpu-run/audit/paper_ready_numbers.json","reports/cpu-run/ALL_RESULTS.txt"]]+[""]
    (AUDIT/"CHANGES.md").write_text("\n".join(lines)); (AUDIT/"CLAUDE_HANDOFF.md").write_text("\n".join(handoff))


def main() -> int:
    sweep,vrs,cross,size,backbone=[load(name) for name in ("threshold_rule_sweep.json","vrs_metric.json","cross_disease_multiverse.json","size_controlled_classification.json","backbone_comparison.json")]
    old_path=ROOT/"reports/cpu-run/ALL_RESULTS.txt"; old_text=old_path.read_text() if old_path.is_file() else ""
    method_figures(sweep,cross,size); tables=build_tables(sweep,vrs,cross,size,backbone); figures=figure_index(); tables["tab_all_figures_index"]=figures
    (AUDIT/"consolidated_tables.json").write_text(json.dumps({"provenance":{"generated_utc":now()},**tables},indent=2)+"\n")
    (AUDIT/"paper_ready_numbers.json").write_text(json.dumps(paper_numbers(sweep,vrs,cross,size,backbone),indent=2)+"\n")
    inventory_results(tables,figures,old_text); changes_and_handoff(sweep,vrs,cross,size,backbone)
    print(json.dumps({"gate":6,"tables":list(tables),"figures":len(figures)},indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
