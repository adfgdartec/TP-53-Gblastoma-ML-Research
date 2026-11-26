Addendum to rule_recommendation_criteria_2026-11-23.md (commit e3f1c45a) and gate_criteria_2026-11-23.md (commit d89371ab).
Committed before any driver file is read by analysis code. These additions were set after the 23 Nov criteria, so they are reported as added checks.

Inputs (SHA-256):
- Bailey et al. 2018, supplementary workbook, sheet "Table S1": data/external/bailey2018/NIHMS948705-supplement-8.xlsx  806a39951ab8c7caa6965ab7029b99498c9630e7508fe054b299168f16618790
- IntOGen unfiltered driver table: data/external/intogen/Unfiltered_drivers.tsv  c29b29108961bbd84237edb5c2d6eb41a5e305eedb9c32f9bd6cfd69eba767e9

Driver definitions:
- Bailey cancer-specific: rows of Table S1 with Cancer = GBM (GBM cohorts), LUAD (LUAD), SKCM (SKCM). Bailey PANCAN: Cancer = PANCAN. "Any Bailey": any row.
- IntOGen (added check): rows with DRIVER = True and FILTER = PASS; CANCER_TYPE GBM for GBM, LUAD for LUAD, SKCM or MEL for SKCM.

Added test (enrichment): for each cohort, score (AlphaMissense primary; ESM1b reported) and driver list, one-sided Fisher exact test of driver membership in the core and in the R2-only genes, each against scored genes in neither set; odds ratio with Haldane 0.5 correction for the 95% CI; Holm correction across all tests in the table.
Interpretation fixed in advance: the paper keeps "core primary, R2-only separate" in every outcome. R2-only genes are described as a second tier worth follow-up only if they are enriched (Holm p < 0.05) under both Bailey cancer-specific and IntOGen lists; otherwise as unsupported.
