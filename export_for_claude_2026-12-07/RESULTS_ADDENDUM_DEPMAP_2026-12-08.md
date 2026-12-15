# Results addendum, 8 December 2026: Part C (DepMap)

Data: user-downloaded DepMap release (name not recorded at download). CRISPRGeneEffect.csv sha256 1e0c492944a7297c0eda179081a1e81a1cfe41a97628facd7eddbdda1a7504ee; Model.csv sha256 65eb1895800e71a963a3ab56e5d08c8d006cb0d9e7aa68f7e34a3810a2a3cbc7. Licence CC BY 4.0.
Criteria: depmap_criteria_2026-12-07.md (commit baac3ff9) plus depmap_criteria_amendment_2026-12-08.md (commit 6d9d5127, 2026-12-08T14:17:48Z), committed before any gene effect was read. The release labels IDH-wildtype GBM as OncotreeSubtype "Glioblastoma, IDH-Wildtype" under "Adult-Type Diffuse Glioma"; the original filter selects 2 gliosarcoma lines (SF539, GI-1).
Statistic: share of set genes with mean Chronos effect < -0.5; null = 10,000 expression-decile-stratified random sets (seed 1729); Holm across the six sets within each line set and validator. 60 of 1,082 frozen genes have no DepMap column.

| line set (n lines) | score | set | n | share dependent | random mean [95%] | empirical p | Holm p | top dependent genes |
|---|---|---|---|---|---|---|---|---|
| gbm_idhwt (85) | AlphaMissense | R1 | 269 | 0.108 | 0.078 [0.052, 0.104] | 0.0212 | 0.1086 | PCNA, PLK1, TOP2A, CDK1, CDC20 |
| gbm_idhwt (85) | AlphaMissense | R2 | 419 | 0.081 | 0.076 [0.057, 0.093] | 0.3191 | 0.6381 | PCNA, PLK1, TOP2A, CDK1, CDC20 |
| gbm_idhwt (85) | AlphaMissense | R2only | 257 | 0.054 | 0.072 [0.047, 0.101] | 0.9316 | 0.9316 | PLK1, TOP2A, CDC20, POP5, ALDOA |
| gbm_idhwt (85) | AlphaMissense | R3 | 162 | 0.123 | 0.081 [0.043, 0.117] | 0.0234 | 0.1086 | PCNA, CDK1, RPL13A, PRIM1, CDCA8 |
| gbm_idhwt (85) | AlphaMissense | R4 | 265 | 0.109 | 0.078 [0.053, 0.106] | 0.0181 | 0.1086 | PCNA, PLK1, TOP2A, CDK1, CDC20 |
| gbm_idhwt (85) | AlphaMissense | core | 162 | 0.123 | 0.082 [0.043, 0.117] | 0.0226 | 0.1086 | PCNA, CDK1, RPL13A, PRIM1, CDCA8 |
| gbm_idhwt (85) | ESM1b | R1 | 403 | 0.082 | 0.075 [0.055, 0.094] | 0.2731 | 1.0000 | PCNA, PLK1, TOP2A, CDK1, POLR1C |
| gbm_idhwt (85) | ESM1b | R2 | 576 | 0.069 | 0.073 [0.059, 0.085] | 0.7287 | 1.0000 | PCNA, PLK1, TOP2A, CDK1, POLR1C |
| gbm_idhwt (85) | ESM1b | R2only | 299 | 0.050 | 0.065 [0.043, 0.087] | 0.9142 | 1.0000 | PLK1, TOP2A, CDC20, GTF2B, NUF2 |
| gbm_idhwt (85) | ESM1b | R3 | 277 | 0.090 | 0.081 [0.054, 0.108] | 0.2896 | 1.0000 | PCNA, CDK1, POLR1C, RPL13A, PRIM1 |
| gbm_idhwt (85) | ESM1b | R4 | 397 | 0.083 | 0.075 [0.055, 0.096] | 0.2562 | 1.0000 | PCNA, PLK1, TOP2A, CDK1, POLR1C |
| gbm_idhwt (85) | ESM1b | core | 277 | 0.090 | 0.081 [0.054, 0.108] | 0.2838 | 1.0000 | PCNA, CDK1, POLR1C, RPL13A, PRIM1 |
| diffuse_glioma (109) | AlphaMissense | R1 | 269 | 0.108 | 0.078 [0.052, 0.104] | 0.0212 | 0.1086 | PCNA, PLK1, TOP2A, CDK1, CDC20 |
| diffuse_glioma (109) | AlphaMissense | R2 | 419 | 0.081 | 0.076 [0.057, 0.093] | 0.3191 | 0.6381 | PCNA, PLK1, TOP2A, CDK1, CDC20 |
| diffuse_glioma (109) | AlphaMissense | R2only | 257 | 0.054 | 0.072 [0.047, 0.101] | 0.9316 | 0.9316 | PLK1, TOP2A, CDC20, POP5, ALDOA |
| diffuse_glioma (109) | AlphaMissense | R3 | 162 | 0.123 | 0.081 [0.043, 0.117] | 0.0234 | 0.1086 | PCNA, CDK1, RPL13A, PRIM1, KIF23 |
| diffuse_glioma (109) | AlphaMissense | R4 | 265 | 0.109 | 0.078 [0.053, 0.106] | 0.0181 | 0.1086 | PCNA, PLK1, TOP2A, CDK1, CDC20 |
| diffuse_glioma (109) | AlphaMissense | core | 162 | 0.123 | 0.082 [0.043, 0.117] | 0.0226 | 0.1086 | PCNA, CDK1, RPL13A, PRIM1, KIF23 |
| diffuse_glioma (109) | ESM1b | R1 | 403 | 0.082 | 0.075 [0.055, 0.094] | 0.2731 | 1.0000 | PCNA, PLK1, TOP2A, CDK1, POLR1C |
| diffuse_glioma (109) | ESM1b | R2 | 576 | 0.069 | 0.073 [0.059, 0.085] | 0.7287 | 1.0000 | PCNA, PLK1, TOP2A, CDK1, POLR1C |
| diffuse_glioma (109) | ESM1b | R2only | 299 | 0.050 | 0.065 [0.043, 0.087] | 0.9142 | 1.0000 | PLK1, TOP2A, CDC20, GTF2B, NUF2 |
| diffuse_glioma (109) | ESM1b | R3 | 277 | 0.090 | 0.081 [0.054, 0.108] | 0.2896 | 1.0000 | PCNA, CDK1, POLR1C, RPL13A, PRIM1 |
| diffuse_glioma (109) | ESM1b | R4 | 397 | 0.083 | 0.075 [0.055, 0.096] | 0.2562 | 1.0000 | PCNA, PLK1, TOP2A, CDK1, POLR1C |
| diffuse_glioma (109) | ESM1b | core | 277 | 0.090 | 0.081 [0.054, 0.108] | 0.2838 | 1.0000 | PCNA, CDK1, POLR1C, RPL13A, PRIM1 |
| prespecified (2) | AlphaMissense | R1 | 269 | 0.119 | 0.078 [0.052, 0.104] | 0.0014 | 0.0084 | PCNA, PLK1, CDK1, TOP2A, KIF23 |
| prespecified (2) | AlphaMissense | R2 | 419 | 0.088 | 0.075 [0.057, 0.093] | 0.0976 | 0.1952 | PCNA, PLK1, CDK1, TOP2A, KIF23 |
| prespecified (2) | AlphaMissense | R2only | 257 | 0.058 | 0.072 [0.047, 0.097] | 0.8739 | 0.8739 | PLK1, TOP2A, POP5, ALDOA, CDC20 |
| prespecified (2) | AlphaMissense | R3 | 162 | 0.136 | 0.080 [0.043, 0.117] | 0.0041 | 0.0205 | PCNA, CDK1, KIF23, ACTL6A, RPL13A |
| prespecified (2) | AlphaMissense | R4 | 265 | 0.117 | 0.078 [0.053, 0.106] | 0.0041 | 0.0205 | PCNA, PLK1, CDK1, TOP2A, KIF23 |
| prespecified (2) | AlphaMissense | core | 162 | 0.136 | 0.081 [0.043, 0.117] | 0.0061 | 0.0205 | PCNA, CDK1, KIF23, ACTL6A, RPL13A |
| prespecified (2) | ESM1b | R1 | 403 | 0.087 | 0.075 [0.055, 0.094] | 0.1298 | 0.7787 | PCNA, PLK1, POLR1C, CDK1, TOP2A |
| prespecified (2) | ESM1b | R2 | 576 | 0.069 | 0.072 [0.059, 0.085] | 0.7058 | 1.0000 | PCNA, PLK1, POLR1C, CDK1, TOP2A |
| prespecified (2) | ESM1b | R2only | 299 | 0.050 | 0.065 [0.043, 0.090] | 0.9190 | 1.0000 | GTF2B, CDC20, ASNS, CNTN1, CDKN2AIP |
| prespecified (2) | ESM1b | R3 | 277 | 0.090 | 0.080 [0.054, 0.105] | 0.2609 | 1.0000 | PCNA, POLR1C, CDK1, KIF23, ACTL6A |
| prespecified (2) | ESM1b | R4 | 397 | 0.086 | 0.075 [0.055, 0.093] | 0.1700 | 0.8499 | PCNA, PLK1, POLR1C, CDK1, TOP2A |
| prespecified (2) | ESM1b | core | 277 | 0.090 | 0.080 [0.054, 0.105] | 0.2541 | 1.0000 | PCNA, POLR1C, CDK1, KIF23, ACTL6A |

Core vs R2-only, two-sided Wilcoxon on mean effect:

- gbm_idhwt, AlphaMissense: n core 162, n R2-only 257, p = 0.2930
- gbm_idhwt, ESM1b: n core 277, n R2-only 299, p = 0.1455
- diffuse_glioma, AlphaMissense: n core 162, n R2-only 257, p = 0.2995
- diffuse_glioma, ESM1b: n core 277, n R2-only 299, p = 0.1553
- prespecified, AlphaMissense: n core 162, n R2-only 257, p = 0.2877
- prespecified, ESM1b: n core 277, n R2-only 299, p = NaN (genes with missing effect in a 2-line set were not dropped before the test)

Notes: R3 and the core are the same gene set; their empirical p differ slightly because each set draws its own random stream. The gbm_idhwt and diffuse_glioma line sets give the same dependency calls for every set gene, so their shares and p values coincide.

Registry paper_ready_numbers_2026-12-08.json: 21,864 entries. Verification: 20 pass / 0 fail.
