#!/usr/bin/env python3
"""Part G (mentor review of 10 November 2026): fill RESULTS_2026-11-11.md.

Every cell is read from the task's JSON files; a value that is absent prints
NOT_COMPUTED with the reason. Headings and table columns follow the template
in the task specification.
Usage: python3 scripts/render_results_2026-11-11.py --start <starting SHA>
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports/mentor_revision_2026-11-11"
TARGET = R / "RESULTS_2026-11-11.md"
RULES = ["R1_most_recurrent", "R2_highest_pathogenicity", "R3_lowest_pathogenicity", "R4_lowest_integer_position", "R5_any_variant_passes", "R6_all_variants_pass"]


def load(name):
    path = R / name
    return json.loads(path.read_text()) if path.is_file() else None


def f(x, d=4):
    if x is None:
        return "NOT_COMPUTED (value absent)"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}" if abs(x) >= 10000 else str(x)
    if isinstance(x, float):
        if x != 0 and abs(x) < 1e-3:
            return f"{x:.2e}"
        return f"{x:.{d}f}"
    return str(x)


def ci(v, lo_hi, d=4):
    return f"{f(v, d)} [{f(lo_hi[0], d)}, {f(lo_hi[1], d)}]"


def v(rec):
    return rec["value"] if isinstance(rec, dict) and "value" in rec else rec


def src(rec):
    return f"{rec['source_file']} : {rec['key_path']}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    args = parser.parse_args()
    if TARGET.exists():
        raise FileExistsError(TARGET)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    g0, g1 = load("reproduction_gate_2026-11-11.json"), load("reproduction_gate_end_2026-11-11.json")
    A, B, C, D = (load("number_alignment_2026-11-11.json"), load("expression_matched_classification_2026-11-11.json"),
                  load("threshold_free_instability_2026-11-11.json"), load("second_validator_2026-11-11.json"))
    ver = load("verification_results_2026-11-11.json")
    L = []
    w = L.append
    w("# Results, mentor review of 10 November 2026\n")
    w(f"Starting SHA: {args.start}    Ending SHA: {head}    Part 0 gate (start / end): {g0['status'] if g0 else 'NOT_COMPUTED'} / {g1['status'] if g1 else 'NOT_COMPUTED (end gate not on disk)'}\n")

    # ---------------- A
    w("## A. Number alignment")
    w("| item | value(s) in artifacts | source file : key path | paper currently says |")
    w("|---|---|---|---|")
    a1 = A["A1_SKCM_fold_961"]
    w(f"| SKCM fold, 961 universe | {a1['fold_4dp']:.4f} ({a1['R2']}/{a1['R3']}); 2 dp {a1['fold_2dp']:.2f}; 32.72 {a1['search_for_32.72']['result']} | {a1['source_file']} : {a1['key_path']} | 32.72 (abstract) / 32.79 (results) |")
    a2 = A["A2_folds"]
    w(f"| LUAD / GBM fold, 961 | {a2['LUAD_961']['fold_4dp']:.4f} ({a2['LUAD_961']['R2']}/{a2['LUAD_961']['R3']}) / {a2['GBM_961']['fold_4dp']:.4f} ({a2['GBM_961']['R2']}/{a2['GBM_961']['R3']}) | {a2['LUAD_961']['source_file']} : results/0.564/{{LUAD,GBM}}_common/fold_spread_R2_over_R3 | 9.19 / 2.79 |")
    w(f"| Folds, 1,082 list (GBM / LUAD / SKCM) | {a2['GBM_1082_list']['fold_4dp']:.4f} ({a2['GBM_1082_list']['R2']}/{a2['GBM_1082_list']['R3']}, {a2['GBM_1082_list']['scored_genes']} genes) / {a2['LUAD_1082_list']['fold_4dp']:.4f} ({a2['LUAD_1082_list']['R2']}/{a2['LUAD_1082_list']['R3']}, {a2['LUAD_1082_list']['scored_genes']} genes) / {a2['SKCM_1082_list']['fold_4dp']:.4f} ({a2['SKCM_1082_list']['R2']}/{a2['SKCM_1082_list']['R3']}, {a2['SKCM_1082_list']['scored_genes']} genes) | {a2['GBM_1082_list']['source_file']} : candidate_restricted_cohorts/{{GBM,LUAD,SKCM}}/fold_spread | 2.59 / 8.72 / 28.00 |")
    a3 = A["A3_rule_dependent_share_961"]
    w("| R1 rule-dependent share GBM / LUAD / SKCM | " + " / ".join(f"{a3[d]['percent_1dp']:.1f}% ({a3[d]['numerator_rule_dependent_R1']}/{a3[d]['denominator_R1']})" for d in ("GBM", "LUAD", "SKCM")) + f" | {a3['GBM']['source_file']} : results/0.564/{{GBM,LUAD,SKCM}}_common/rule_dependent_R1 | 43.1 / 71.9 / 90.4% |")
    a4 = A["A4_base_rates"]
    rs = a4["random_substitutions_distinct_proteins"]
    ls = a4["also_on_disk_loader_selected_pool"]
    w(f"| Random-substitution base rate (count) | {v(rs['percent']):.2f}% ({v(rs['numerator']):,}/{v(rs['denominator']):,}; {v(a4['random_substitutions_distinct_accessions_count']):,} distinct accessions). Loader-selected pool: {v(ls['percent']):.2f}% ({v(ls['numerator']):,}/{v(ls['denominator']):,}; {v(a4['also_on_disk_loader_selected_pool_accessions']):,} accessions) | {src(rs['percent'])}; {src(ls['percent'])} | about 43% |")
    ob = a4["observed_variants"]
    w(f"| Observed-variant base rate (count) | {v(ob['percent']):.2f}% ({v(ob['numerator'])}/{v(ob['denominator'])}); older quoted value {v(a4['quoted_older_percentages'])['observed']}% | {src(ob['percent'])} | 28.6% |")
    a5 = A["A5_threshold_sweep"]
    w(f"| Sweep fold at 0.20 / 0.90 | {v(a5['t_0.2']['fold_spread']):.6f} (R2 {a5['t_0.2']['R2_count']} / R3 {a5['t_0.2']['R3_count']}) / {v(a5['t_0.9']['fold_spread']):.6f} (R2 {a5['t_0.9']['R2_count']} / R3 {a5['t_0.9']['R3_count']}); retained R2 {a5['retained_R2_0.90_of_0.20']['numerator']} of {a5['retained_R2_0.90_of_0.20']['denominator']} ({a5['retained_R2_0.90_of_0.20']['fraction']:.4f}), R3 {a5['retained_R3_0.90_of_0.20']['numerator']} of {a5['retained_R3_0.90_of_0.20']['denominator']} ({a5['retained_R3_0.90_of_0.20']['fraction']:.4f}) | {src(a5['t_0.2']['fold_spread'])}; {src(a5['t_0.9']['fold_spread'])}; cells[threshold, rule].confirmed_gene_count | 1.89 / 3.01 |")
    a6 = A["A6_random_single_variant_rule"]
    parts = []
    for label in ("GBM_frozen_1082", "LUAD_common_961", "SKCM_common_961"):
        x = a6[label]
        parts.append(f"{label}: mean {v(x['mean']):.3f} [{v(x['p2_5']):.3f}, {v(x['p97_5']):.3f}], R1 {v(x['R1_count'])} (percentile {v(x['R1_empirical_percentile']):.1f}, inside range: {f(x['R1_inside_95_range'])})")
    w(f"| Random single-variant rule GBM / LUAD / SKCM (mean, 95% range) | {'; '.join(parts)} | {a6['GBM_frozen_1082']['mean']['source_file']} : cohorts/<label>/random_single_variant | 287 [272, 301] / [270, 313] / [266, 311] |")
    a7 = A["A7_32_gene_check"]
    w(f"| 32-gene panel: expression, F1, matched-null n and mean | panel {v(a7['panel_mean_expression']):.4f} vs pool {v(a7['pool_mean_expression']):.4f} (pool {v(a7['pool_size'])}); F1 {v(a7['panel_macro_f1']):.4f}; {v(a7['n_matched_panels'])} panels; null mean {v(a7['matched_null_mean_macro_f1']):.4f}; producer scripts/run_matched_null.py | {src(a7['panel_mean_expression'])} | 0.560 vs 0.267; 0.461; 20; 0.481 |")
    a8 = A["A8_prespecification"]
    ga, gb, gc, gd = (a8[k] for k in ("a_gate_genes_and_expected_outcomes", "b_threshold_0.564", "c_R1_validator_default", "d_first_all_rule_comparison"))
    w(f"| Gate genes defined (SHA, UTC) | {ga['commit']} {ga['author_date_utc']} (gate.py); threshold 0.564: {gb['commit'][:8]} {gb['author_date_utc']} | git log (commands in {Path(R / 'number_alignment_2026-11-11.json').relative_to(ROOT)} : A8_prespecification) | 8/10/2026 |")
    w(f"| R1 default defined (SHA, UTC); same commit as first all-rule comparison? | {gc['commit']} {gc['author_date_utc']}; first all-rule comparison {gd['commit'][:8]} {gd['author_date_utc']}; same commit: {f(a8['c_and_d_same_commit'])} | git log; reports/mentor_revision_2026-10-16/prespecification_timeline_2026-10-16.json : rows | 9/10/2026, same commit |")
    w(f"| External registration | {v(a8['external_registration'])} (rechecked 2026-11-11: {a8['registration_recheck_2026_11_11']['result']}) | {a8['external_registration']['source_file']} : external_registration | — |")
    a9 = A["A9_instability_model"]
    w(f"| Instability coefficient for score range, p; separation diagnosis | no_straddle (primary): {v(a9['no_straddle_score_range_coefficient']):.4f}, p = {v(a9['no_straddle_score_range_p']):.4f}; full model with straddle: {v(a9['full_model_score_range_coefficient']):.4f}, p = {v(a9['full_model_score_range_p']):.4f}; 7.10 {a9['search_for_7.10']['result']}; test accuracy {v(a9['test_confusion'])['TP'] + v(a9['test_confusion'])['TN']} of {v(a9['test_n'])} ({v(a9['test_accuracy']):.4f}); AUROC {v(a9['no_straddle_auroc']):.4f}; separation: straddles_threshold vs verdict_unstable counts {v(a9['separation_diagnosis'])['counts']}, complete_separation = {v(a9['separation_diagnosis'])['complete_separation']} (flags the full and straddle-only models; no_straddle status {v(a9['no_straddle_status'])}) | {src(a9['no_straddle_score_range_coefficient'])}; {src(a9['separation_diagnosis'])} | 7.10, p = 0.14 |")
    a10 = A["A10_OPC_share"]
    w(f"| OPC share among ranking cells (count) | {a10['percent_1dp']:.1f}% ({v(a10['OPC_cells'])} of {v(a10['total_cells']):,}; {v(a10['ranking_split'])} split of {v(a10['split_file'])}) | {src(a10['OPC_cells'])} | 14.6% |")
    a11 = A["A11_nonfm_nominators"]
    w(f"| Non-FM nominators: fold range, R1-dependent share range, inside random band? | {a11['fold_range'][0]:.4f}–{a11['fold_range'][1]:.4f}; {100 * a11['rule_dependent_share_range'][0]:.1f}–{100 * a11['rule_dependent_share_range'][1]:.1f}%; fold inside: {f(a11['all_inside_random_95_fold'])}, share inside: {f(a11['all_inside_random_95_share'])} (8 lists) | reports/mentor_revision_2026-10-16/nonfm_nomination_controls_2026-10-16.json : C3/{{PCA_logistic,Wilcoxon}}/results/<size> | 1.77–2.58; 24–39%; yes |")
    w("")

    # ---------------- B
    w("## B. Expression-matched 120-gene control")
    if B is None:
        w("NOT_COMPUTED: reports/mentor_revision_2026-11-11/expression_matched_classification_2026-11-11.json not on disk.\n")
    else:
        sup = B["B2_support"]
        w("Support before matching (SMD of each rule set vs pool, log mean / log variance / detection):")
        w("| rule | SMD mean | SMD var | SMD detect | genes above pool 99th pct |")
        w("|---|---|---|---|---|")
        for rule in RULES:
            s = sup["rules"][rule]
            w(f"| {rule.split('_')[0]} (n={s['n']}) | {s['smd_vs_pool']['log_mean']:.3f} | {s['smd_vs_pool']['log_variance']:.3f} | {s['smd_vs_pool']['detection_rate']:.3f} | {s['genes_above_pool_p99_mean_expression']} (above 95th: {s['genes_above_pool_p95_mean_expression']}) |")
        w(f"\nPool: {sup['pool_size']} genes; SMD = {sup['smd_definition']}. Covariates: {B['B1_definition']['cells']}.\n")
        cols = "| rule | rule F1 | unmatched null F1 | matched null F1 | paired diff mean [95% CI] | Wilcoxon p (Holm) | percentile vs matched null | gap retained | post-match mean abs SMD | pairs outside caliper |"
        sep = "|---|---|---|---|---|---|---|---|---|---|"

        def design_table(name):
            block = B["B6_designs"][name]
            w(cols); w(sep)
            for rule in RULES:
                r = block["rules"][rule]
                bal = r["balance"]
                smd_txt = " / ".join(f"{bal['after_mean_abs_panel_smd'][n]:.3f}" for n in ("log_mean", "log_variance", "detection_rate"))
                if "rule_mean_f1" not in r:
                    w(f"| {rule.split('_')[0]} | NOT_COMPUTED ({r['pairs_scored']} of {r['pairs_total']} pairs scored) | | | | | | | {smd_txt} | {bal['gene_pairs_outside_caliper']} of {bal['gene_pairs']} |")
                    continue
                partial = "" if r["pairs_scored"] == r["pairs_total"] else f" (PARTIAL: {r['pairs_scored']} of {r['pairs_total']} pairs)"
                w(f"| {rule.split('_')[0]}{partial} | {r['rule_mean_f1']:.4f} | {f(r['unmatched_null_mean_f1'])} | {r['matched_null_mean_f1']:.4f} | {ci(r['paired_diff_mean'], r['paired_diff_ci95_bootstrap'])} (median {r['paired_diff_median']:.4f}) | {f(r['wilcoxon_p_raw'])} ({f(r.get('wilcoxon_p_holm'))}) | {r['percentile_rule_mean_in_matched_null']:.1f} | {f(r['gap_retained_fraction'], 3) if r['gap_retained_fraction'] is not None else r.get('gap_retained_fraction_status', 'NOT_COMPUTED (value absent)')} | {smd_txt} | {bal['gene_pairs_outside_caliper']} of {bal['gene_pairs']} ({100 * bal['share_gene_pairs_outside_caliper']:.2f}%) |")
            w(f"\nStatus: {block['status']}. Post-match mean abs SMD is given as log mean / log variance / detection rate; caliper {B['provenance']['caliper_sd']} pooled SD on {', '.join(block['covariates'])}.\n")

        w("Primary design (Mahalanobis on log mean + log variance, paired):")
        design_table("primary")
        w("Secondary designs (one row per rule; same columns): (i) mean only, (ii) mean + variance + detection, (iii) common support (state the panel size used).\n")
        w("(i) mean only:"); design_table("i")
        w("(ii) mean + variance + detection:"); design_table("ii")
        iii = B["B6_designs"]["iii"]
        w(f"(iii) common support: panel size {iii['panel_size']}; mean-expression bounds [{iii['support_bounds_mean_expression']['p2_5']:.4f}, {iii['support_bounds_mean_expression']['p97_5']:.4f}]; restricted pool {iii['restricted_pool_size']}; restricted rule sizes " + ", ".join(f"{k.split('_')[0]} {n}" for k, n in iii['restricted_rule_sizes'].items()) + "; unmatched null = 200 random restricted-pool panels.")
        design_table("iii")
        g = B["B6_gene32"]
        txt = []
        for label in ("gene32_pool1171", "gene32_pool1534"):
            x = g[label]
            txt.append(f"pool {x['pool_size']}: panel F1 {f(x['panel_macro_f1_seed_1729_patient_splits'])} | matched-null mean {f(x['matched_null_mean'])} (n={x['matched_panels_scored']} draws, {x['matched_unique_panels']} distinct panel(s) scoring {', '.join(f(u) for u in x['matched_unique_panel_scores'])}; status {x['status']}) | percentile {f(x['panel_percentile_in_matched_null'], 1)} (add-one p for null >= panel {f(x['empirical_p_add_one_null_at_or_above'])})")
        w("32-gene check redone (≥200 matched panels): panel F1 | matched-null mean | percentile")
        w("; ".join(txt) + f". Framework: {g['gene32_pool1171']['framework']}.\n")
        reg = B["B7_pooled_regression"]
        we, wo = reg["with_expression_terms"], reg["without_expression_terms"]
        w(f"Pooled regression: confirmed-set coefficient [95% CI], p — with expression terms {ci(we['confirmed_coefficient'], we['confirmed_ci95'])}, p = {f(we['confirmed_p'])} | without {ci(wo['confirmed_coefficient'], wo['confirmed_ci95'])}, p = {f(wo['confirmed_p'])} (OLS, HC3; {reg['n_panels']} unique 120-gene panels, {reg['n_confirmed_panels']} from confirmed sets).\n")
        sc = B["B5_scoring"]
        w(f"Scoring: {sc['new_unique_panels_scored_this_task']} new unique panels scored in this task; {sc['unique_panels_referenced']} unique panels referenced by the B designs; determinism re-score of {len(sc['determinism_check'])} stored panels identical: {f(all(x['identical'] for x in sc['determinism_check']))}.\n")

    # ---------------- C
    w("## C. Threshold-free instability model")
    w("| evaluation | n genes (positives) | full threshold-free AUROC [CI] | AUPRC [CI] | n_variants only | score_range only | n_variants+range | original 8-feature model |")
    w("|---|---|---|---|---|---|---|---|")

    def crow(label, test, orig=None):
        m = test["models"]
        def au(k):
            return ci(m[k]["auroc"], m[k]["auroc_ci95"]) if k in m else "NOT_COMPUTED (model not in block)"
        o = ci(orig["auroc"], orig["auroc_ci95"]) if orig else "not run for this evaluation (C5 covers t = 0.564 only)"
        w(f"| {label} | {test['n_genes']} ({test['n_positives']}) | {au('full_threshold_free')} | {ci(m['full_threshold_free']['auprc'], m['full_threshold_free']['auprc_ci95'])} | {au('n_variants_only')} | {au('score_range_only')} | {au('n_variants_plus_score_range')} | {o} |")

    c5a, c5m = C["C5"]["all_gene_training"]["tests"], C["C5"]["multi_variant_training"]["tests"]
    crow("(a) GBM test, all genes, 0.564", C["C3_a"]["tests"]["GBM_test_all"], c5a["GBM_test_all"]["models"]["original8_unpenalised"])
    crow("(b) GBM test, multi-variant, 0.564", C["C3_b"]["tests"]["GBM_test_multi_variant"], c5m["GBM_test_multi_variant"]["models"]["original8_unpenalised"])
    cm, ca = C["C3_c"]["multi_variant_model"]["tests"], C["C3_c"]["all_gene_model"]["tests"]
    crow("(c) GBM→LUAD 961, multi-variant", cm["LUAD_common961_multi_variant"], c5m["LUAD_common961_multi_variant"]["models"]["original8_unpenalised"])
    crow("(c) GBM→SKCM 961, multi-variant", cm["SKCM_common961_multi_variant"], c5m["SKCM_common961_multi_variant"]["models"]["original8_unpenalised"])
    crow("(c) GBM→LUAD full list, multi-variant", cm["LUAD_full_multi_variant"], c5m["LUAD_full_multi_variant"]["models"]["original8_unpenalised"])
    crow("(c) GBM→SKCM full list, multi-variant", cm["SKCM_full_multi_variant"], c5m["SKCM_full_multi_variant"]["models"]["original8_unpenalised"])
    for key, label in (("LUAD_common961_all_genes", "(c) GBM→LUAD 961, all genes"), ("SKCM_common961_all_genes", "(c) GBM→SKCM 961, all genes"),
                       ("LUAD_full_all_genes", "(c) GBM→LUAD full list, all genes"), ("SKCM_full_all_genes", "(c) GBM→SKCM full list, all genes")):
        crow(label, ca[key], c5a[key]["models"]["original8_unpenalised"])
    for t, block in C["C3_d"]["by_threshold"].items():
        if t == "0.564":
            continue
        for key, name in (("GBM_test_multi_variant", "GBM"), ("LUAD_common961_multi_variant", "LUAD 961"), ("SKCM_common961_multi_variant", "SKCM 961"),
                          ("LUAD_full_multi_variant", "LUAD full"), ("SKCM_full_multi_variant", "SKCM full")):
            crow(f"(d) t = {t}, {name}, multi-variant", block["tests"][key])
    w("\nThe original 8-feature column is the unpenalised model as originally specified, retrained on the same training genes at t = 0.564. Paired AUROC gains of the full threshold-free model over each baseline:")
    w("| evaluation | test set | vs n_variants | vs score_range | vs n_variants+range |")
    w("|---|---|---|---|---|")
    gains = {}
    for row in C["C3_e"]["rows"]:
        gains.setdefault((row["block"], str(row["threshold"]), row["test_set"], row.get("training_n")), {})[row["comparison"]] = row
    for (block, t, test, n), comps in gains.items():
        cell = lambda k: ci(comps[k]["auroc_gain"], comps[k]["paired_bootstrap_ci95"]) if k in comps else "—"  # noqa: E731
        w(f"| {block} t={t} (train n={n}) | {test} | {cell('full_threshold_free_minus_n_variants_only')} | {cell('full_threshold_free_minus_score_range_only')} | {cell('full_threshold_free_minus_n_variants_plus_score_range')} |")
    c4 = C["C4"]
    w(f"\nStandardised coefficients (GBM, multi-variant, 0.564) with 95% CIs; separation check: trained on {c4['training_n_genes']} genes ({c4['training_n_positives']} positives), L2 C = {c4['C']}, {c4['bootstrap']['resamples']} bootstrap refits (seed {c4['bootstrap']['seed']}).")
    w("| feature | coefficient [95% CI] | Wald p (unpenalised fit) |")
    w("|---|---|---|")
    wald = c4["wald_inference_unpenalised"]
    wald_p = {r["feature"]: r["p_value"] for r in wald} if isinstance(wald, list) else {}
    for feat, row in c4["coefficients"].items():
        w(f"| {feat} | {ci(row['standardised_coefficient'], row['bootstrap_ci95'])} | {f(wald_p.get(feat)) if wald_p else wald} |")
    sep_ = c4["separation_check"]
    w(f"\nSeparation: complete = {f(sep_['complete_separation'])}, quasi-complete = {f(sep_['quasi_complete_separation'])} (LP tests in threshold_free_instability_2026-11-11.json : C4/separation_check). Unpenalised fit: training accuracy {c4['unpenalised_fit']['train_accuracy']:.4f}, coefficient L2 norm {c4['unpenalised_fit']['coefficient_l2_norm_standardised_features']:.4f}, lbfgs converged {c4['unpenalised_fit']['lbfgs_converged']} in {c4['unpenalised_fit']['lbfgs_n_iter']} iterations.\n")
    c5 = C["C5"]
    o = c5a["GBM_test_all"]["models"]
    w("C5 side by side at t = 0.564 (AUROC [CI]): GBM all genes — original 8 unpenalised " + ci(o["original8_unpenalised"]["auroc"], o["original8_unpenalised"]["auroc_ci95"]) + ", original 8 L2 " + ci(o["original8_l2"]["auroc"], o["original8_l2"]["auroc_ci95"]) + ", threshold-free L2 " + ci(o["threshold_free_l2"]["auroc"], o["threshold_free_l2"]["auroc_ci95"]) + "; GBM multi-variant — " + ", ".join(f"{k} {ci(c5m['GBM_test_multi_variant']['models'][k]['auroc'], c5m['GBM_test_multi_variant']['models'][k]['auroc_ci95'])}" for k in ("original8_unpenalised", "original8_l2", "threshold_free_l2")) + ".\n")

    # ---------------- D
    w("## D. Second validator")
    cfg = D["D1_source"]["config"]
    w(f"Score used, version, SHA-256, threshold, and why (ESM1b or REVEL fallback): ESM1b LLR (Brandes et al. 2023); {cfg['download_url']}; HF Space commit {D['provenance']['esm1b'].get('huggingface_commit_sha', cfg.get('version', {}).get('huggingface_commit_sha', 'see config'))}; SHA-256 {D['D1_source']['verified_sha256']}; {D['D1_source']['verified_size_bytes']:,} bytes; licence {cfg['license']['data']} (data), MIT (code); damaging if LLR ≤ −7.5; ESM1b downloaded and mapped, so REVEL was not used. Config: config/validator_esm1b_2026-11-11.yaml.")
    cov = D["D2_mapping_and_coverage"]
    lines = []
    for c in ("GBM", "LUAD", "SKCM"):
        x = cov["cohorts"][c]
        lines.append(f"{c}: {x['esm1b_mapped']} mapped / {x['esm1b_unmapped_total']} unmapped of {x['distinct_missense_variants_in_frozen_genes']} distinct variants (" + ", ".join(f"{k} {n}" for k, n in x["unmapped_by_reason"].items()) + f"); genes with ≥1 scored variant: frozen list {x['frozen_1082_genes_with_ge1_both_scored_variant']}, 961 universe {x['common_961_genes_with_ge1_both_scored_variant']}")
    w("Coverage: mapped / unmapped (reasons) per cohort; genes scored by both (1,082 list; 961 universe): " + "; ".join(lines) + f". Paired universe for (ii): {D['paired_universe']['size']} genes.")
    ag = []
    for c in ("GBM", "LUAD", "SKCM"):
        x = D["D3_score_agreement"][c]
        t = x["damaging_2x2"]
        ag.append(f"{c} (n={x['distinct_variants_scored_by_both']}): rho {x['spearman_rho_AM_vs_negLLR']:.4f} | kappa {x['cohen_kappa']:.4f} | both {t['both_damaging']}, AM only {t['AM_only']}, ESM1b only {t['ESM1b_only']}, neither {t['neither']}")
    w("Agreement per cohort: Spearman | kappa | 2×2 counts — " + "; ".join(ag) + ".\n")
    w("| cohort / gene set | score | R1 | R2 | R3 | R4 | fold R2/R3 | straddle | R2−R3 = straddle? | R1 rule-dependent share | envelope violations | R1 percentile in random rule |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    sets = D["D4_D5_D6_rule_analysis"]["gene_sets"]
    order = [("set_i_GBM_frozen_with_ge1_both_scored_variant", "GBM", "GBM 1,082 ∩ both")] + [
        ("set_ii_paired_universe_ge1_both_scored_variant_in_all_three_cohorts", c, f"{c} 961 ∩ both") for c in ("GBM", "LUAD", "SKCM")]
    names = {"AlphaMissense": "AlphaMissense", "ESM1b": "second score (ESM1b)", "AND": "AND", "OR": "OR"}
    for key, cohort, label in order:
        sc_ = sets[key]["cohorts"][cohort]["scorings"]
        for s, nm in names.items():
            x = sc_[s]
            cc = x["confirmed_counts"]
            fold = f"{x['fold_R2_over_R3']:.4f}" if x["fold_R2_over_R3"] is not None else f"NOT_COMPUTED ({x['fold_reason']})"
            w(f"| {label} | {nm} | {cc['R1_most_recurrent']} | {cc['R2_highest_pathogenicity']} | {cc['R3_lowest_pathogenicity']} | {cc['R4_lowest_integer_position']} | {fold} | {x['straddle_count']} | {f(x['R2_minus_R3_equals_straddle_count'])} | {x['rule_dependent_share_of_R1']:.4f} ({x['rule_dependent_count']}/{cc['R1_most_recurrent']}) | {x['envelope_violation_total']} | {x['random_single_variant']['R1_percentile']:.1f} (random mean {x['random_single_variant']['mean']:.2f} [{x['random_single_variant']['p2_5']:.3f}, {x['random_single_variant']['p97_5']:.3f}]) |")
    jac, dep = [], []
    for key, cohort, label in order:
        x = sets[key]["cohorts"][cohort]["D5_gene_level_agreement"]
        jac.append(f"{label}: " + " / ".join(f"{x['jaccard_AM_vs_ESM1b_by_rule'][r]:.4f}" for r in RULES[:4]))
        dep.append(f"{label}: {x['rule_dependent_under_both']} / {x['rule_dependent_under_exactly_one']} / {x['rule_dependent_under_neither']}")
    w("\nGene-level Jaccard AM vs second score per rule: (R1 / R2 / R3 / R4) " + "; ".join(jac) + ".")
    w("Rule dependent under both / one / neither: " + "; ".join(dep) + ".")
    nar = []
    for key, cohort, label in order:
        x = sets[key]["cohorts"][cohort]["D6_AND_narrowing"]
        nar.append(f"{label}: fold AND {x['fold_by_scoring']['AND']:.4f} vs AM {x['fold_by_scoring']['AlphaMissense']:.4f} / ESM1b {x['fold_by_scoring']['ESM1b']:.4f} (narrower than AM: {f(x['fold_AND_lt_fold_AM'])}, than ESM1b: {f(x['fold_AND_lt_fold_ESM1b'])}); straddle AND {x['straddle_by_scoring']['AND']} vs {x['straddle_by_scoring']['AlphaMissense']} / {x['straddle_by_scoring']['ESM1b']} (lower than AM: {f(x['straddle_AND_lt_straddle_AM'])}, than ESM1b: {f(x['straddle_AND_lt_straddle_ESM1b'])})")
    w("AND rule (D6): " + "; ".join(nar) + ".")
    lab = D["D7_independent_labels"]
    cl, tp = lab["clinvar"], lab["tp53_assay_dms"]
    def auc(x):
        return f"{x['auroc']:.4f} [{x['ci95_percentile_low']:.4f}, {x['ci95_percentile_high']:.4f}] (n={x['n']})"
    w(f"ClinVar AUROC [CI] (n) | TP53 assay AUROC [CI] (n): ESM1b {auc(cl['ESM1b_negLLR_on_mapped_subset'])} | {auc(tp['ESM1b_negLLR_on_mapped_subset'])}; AlphaMissense on the same variants {auc(cl['AM_on_ESM1b_mapped_subset'])} | {auc(tp['AM_on_ESM1b_mapped_subset'])}.")
    gg = []
    for gene in ("TP53", "IDH1", "EGFR", "RPRM"):
        x = D["D8_gate_genes"][gene]["ESM1b_both_scored_restricted"]
        gg.append(f"{gene}: {x['n_scored_variants']} variants, LLR [{x['min_LLR']}, {x['max_LLR']}], R1–R4 " + "/".join("yes" if x["confirmed"][r] else "no" for r in RULES[:4]))
    w("Gate genes under the second score (variants, range, R1–R4 yes/no): " + "; ".join(gg) + ".")
    sw = D["D9_threshold_sweep"]["rows"]
    w("Second-score sweep: threshold mapping and fold at each: " + "; ".join(
        f"t {r['am_threshold_t']:.2f} → q {r['q_fraction_AM_below_t']:.4f} → LLR {r['esm1b_LLR_threshold']:.3f}: ESM1b fold {r['ESM1b_fold_R2_over_R3']:.4f} (AM {r['AM_fold_R2_over_R3']:.4f})" for r in sw) + ".\n")

    # ---------------- Verification
    w("## Verification")
    if ver:
        outside = subprocess.check_output(["git", "diff", "--name-only", f"{args.start}..HEAD"], cwd=ROOT, text=True).split()
        other = [p for p in outside if not (p.startswith("scripts/") and "2026-11-11" in p) and not p.startswith("reports/mentor_revision_2026-11-11/") and p != "config/validator_esm1b_2026-11-11.yaml"]
        w(f"Registry entries: {ver['registry_entries']} — {ver['registry_pass_count']} pass / {ver['registry_fail_count']} fail; further checks {ver['check_pass_count']} pass / {ver['check_fail_count']} fail.   Files changed outside new scripts/configs/artifacts: {'none' if not other else ', '.join(other)}")
    else:
        w("Registry entries: NOT_COMPUTED (verification_results_2026-11-11.json not on disk)")
    TARGET.write_text("\n".join(L) + "\n")
    print(TARGET.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
