# Part D criteria: rule scoreboard (committed before the table is assembled)

Columns: R1, R2, R3 (= core), R4, R2-only. Primary cohort: GBM frozen 1,082 list, AlphaMissense; driver, percentile and stability rows repeated for GBM/LUAD/SKCM on the 961 universe where the source artifact has them.
Rows (each read from the named artifact; nothing recomputed except Part A-C outputs of this task):
1. set size (rule_membership_2026-11-23.csv)
2. driver recall and precision, Bailey cancer-specific and IntOGen (driver_precision_recall_2026-11-25.csv)
3. Holm p of driver enrichment, core and R2-only only (driver_enrichment_2026-11-25.csv)
4. random single-variant rule percentile of size and of Bailey precision (random_rule_percentiles_2026-11-25.csv)
5. original four-gene gate: per gene confirmed yes/no and whether all four expectations hold (gate_genes_every_rule_2026-11-25.csv; expected TP53 yes, IDH1 yes, EGFR no, RPRM no)
6. narrow-range gate pass (narrow_gate_genes_2026-11-25.csv)
7. Neftel 120-gene expression-matched gap with 95% CI, and whether it exceeds the matched same-rule noise p95 (expression_matched_classification_2026-11-11.json; panel_noise_floor_2026-11-23.json E4)
8. CARE 120-gene raw macro-F1, matched gap with 95% CI, caliper violations (care_matched_panels_2026-11-26.json)
9. AlphaMissense vs ESM1b Jaccard and share retained (set_stability_by_validator_2026-11-25.csv)
10. DepMap dependency enrichment p (Part C of this task)
11. CARE state-linked gene count (Part B of this task)
12. Part A rows: top-10 and top-20 scGPT candidates confirmed; most common Neftel state; Hallmark terms at FDR < 0.05
No criterion is combined into a single score.
Highest column per row: the largest value (for gate rows: the rules that pass). "Distinguishable" = for CI rows, the leader's lower CI bound exceeds every other column's upper bound; for test rows, Holm p < 0.05; for count rows with no test, "no test". Rows whose inputs are NOT_COMPUTED are carried as NOT_COMPUTED.
