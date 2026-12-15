# Part B criteria: matched-tumor linkage in CARE (committed before any test)

Inventory (B0, read before this file was written; no test run):
- Local CARE files hold mutation calls for a fixed driver panel only: driver_snv_status_care_20250220.RDS (per aliquot, 95 aliquots; TERT, EGFR, PTEN, NF1, TP53, PIK3R1, RB1, STAG2, PIK3CA; 0/1) and genetic_patient_gene_mutation.RDS (per patient, 46 patients; PTEN, TERT, EGFR, TP53, NF1, RB1, PIK3R1; with protein_change, time point not stated).
- Genome-wide CARE WXS calls are on Synapse (syn26464346) and need a Synapse login; they are not downloaded. Per the task rules this is reported as NOT_COMPUTED for every other gene.
- Of the panel genes, only EGFR and TP53 are in the frozen 1,082-gene list (both R2-only under AlphaMissense). No core gene can be tested. NF1 (Neftel MES anchor) is tested as an anchor although it is not in the frozen list.
- Malignant state labels: malignant_meta_data_2025_01_08.RDS (cell-level State; ID = sample, e.g. P3T2).

Unit: tumor sample at the first time point (ID ending T1) with both a driver_snv_status row and malignant cells in the meta data; one sample per patient.
Primary exposure: driver_snv_status = 1 for the gene at T1 (CARE's own SNV call; any nonsynonymous; not AlphaMissense-scored).
Secondary exposure: the patient carries a missense change in genetic_patient_gene_mutation.RDS whose AlphaMissense score (canonical-isoform table used by the validator) is >= 0.564. Time point unstated in that file, so this is reported as secondary only.
Outcome: fraction of the sample's malignant cells in each CARE state, for every state label present (AC, MES, NPC, OPC, GPC, Hypoxia, Neuron, Stress, Cilia, Unresolved).
Test: two-sided Wilcoxon rank-sum (Mann-Whitney U) per gene x state, mutated vs unmutated; only genes with >= 3 mutated and >= 3 unmutated samples.
Genes: EGFR, TP53 (R2-only tier), NF1 (anchor). PDGFRA and CDK4 are not in the CARE panel: NOT_COMPUTED.
Correction: Benjamini-Hochberg across all gene x state tests of the primary exposure; the secondary exposure is corrected separately.
Reading: a gene is "state-linked in matched tumors" at FDR < 0.10. The core vs R2-only Fisher test cannot be run (no core gene in the panel) and is reported as NOT_COMPUTED.
