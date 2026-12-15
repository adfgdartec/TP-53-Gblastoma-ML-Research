# Part C criteria: DepMap CRISPR dependency (committed before any test)

Data: DepMap public release CRISPRGeneEffect.csv (Chronos gene effect; columns "SYMBOL (EntrezID)") and Model.csv, licence CC BY 4.0, placed in data/external/depmap/. Release name and SHA-256 recorded at run time.
Cell lines: Model.csv rows with OncotreeLineage == "CNS/Brain" and OncotreePrimaryDisease in {"Glioblastoma", "Diffuse Glioma"} that have a row in CRISPRGeneEffect.csv. The exact count is reported.
Per gene: mean Chronos effect across those lines; fraction of lines with effect < -0.5. Genes without a DepMap column are reported and excluded.
Sets: R1, R2, R3, R4, core, R2-only (GBM frozen 1,082 list; AlphaMissense primary, ESM1b reported), and the scored universe, from rule_membership_2026-11-23.csv.
Statistic: share of set genes with mean effect < -0.5.
Null: 10,000 random sets of the same size from the scored universe (genes with a DepMap value), numpy default_rng(1729), stratified by expression decile. Deciles are of mean log-normalised expression over training-patient Neftel cells (the probe's matrix and split, as in Part A3) among universe genes in the Neftel matrix; genes absent from the matrix form an eleventh stratum. Each random set copies the set's count per stratum.
Empirical p: (1 + number of random sets with share >= observed) / 10,001, one-sided.
Second test: core vs R2-only, two-sided Wilcoxon rank-sum on per-gene mean effect.
Correction: Holm across the six sets within each validator for the empirical p.
Reading: a set is "dependency-enriched" at Holm p < 0.05.
