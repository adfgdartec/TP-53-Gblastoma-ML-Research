# Part C criteria amendment (2026-12-08), committed before any DepMap result was computed

Reason: the downloaded DepMap release (CRISPRGeneEffect.csv sha256 1e0c4929...7504ee; Model.csv sha256 65eb1895...a3cbc7; release name not recorded at download, identified by these hashes) no longer uses OncotreePrimaryDisease "Glioblastoma". IDH-wildtype glioblastoma lines are labelled OncotreePrimaryDisease "Adult-Type Diffuse Glioma", OncotreeSubtype "Glioblastoma, IDH-Wildtype". The filter in depmap_criteria_2026-12-07.md ("Glioblastoma" or "Diffuse Glioma") selects only 2 lines with CRISPR data (SF539, GI-1; both gliosarcoma). This was seen from Model.csv metadata and the CRISPR row index only; no gene effect value was read.

All three line sets are run and reported; nothing else in the criteria changes:
1. prespecified: the original filter, as committed (2 lines).
2. gbm_idhwt (primary for interpretation, amended): OncotreeLineage "CNS/Brain" and OncotreeSubtype "Glioblastoma, IDH-Wildtype", matching the IDH-wildtype tumors in Neftel and CARE.
3. diffuse_glioma (secondary): OncotreeLineage "CNS/Brain" and OncotreePrimaryDisease in {"Adult-Type Diffuse Glioma", "Diffuse Glioma", "Pediatric-Type Diffuse High-Grade Glioma"}.
Holm correction stays within each line set and validator.
