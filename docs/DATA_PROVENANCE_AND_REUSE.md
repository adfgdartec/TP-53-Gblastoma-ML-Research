# Data provenance and reuse record

This record covers the PI revision analyses and their public-source inputs. It
does not grant rights beyond the upstream terms. The repository stores only the
de-identified public study files and derived aggregate results used here.

| Input | Cohort or scope | Official source | Local verification | Reuse record |
|---|---|---|---|---|
| Somatic mutation and clinical tables | TCGA GBM | cBioPortal PanCancer Atlas study files | `reports/cpu-run/audit/cross_disease_integrity.json` | Public, de-identified research data. Cite the TCGA PanCancer Atlas study and cBioPortal. |
| Somatic mutation, copy-number, and clinical tables | `skcm_tcga_pan_can_atlas_2018` | cBioPortal DataHub | `data/external/cbioportal/skcm_tcga_pan_can_atlas_2018/provenance.json` | Public DataHub study files. Preserve source study and cBioPortal attribution. |
| Somatic mutation, copy-number, and clinical tables | `luad_tcga_pan_can_atlas_2018` | cBioPortal DataHub | `data/external/cbioportal/luad_tcga_pan_can_atlas_2018/provenance.json` | Public DataHub study files. Preserve source study and cBioPortal attribution. |
| Missense pathogenicity tables | Canonical human proteins required by the analysis | AlphaFold DB AlphaMissense files | `reports/cpu-run/audit/alphamissense_contrast_fetch.json` | CC BY 4.0. Cite Cheng et al. (2023) and AlphaFold DB. |

## Acquisition and integrity rules

- The cBioPortal contrast cohorts came from the public DataHub study archives,
  using their Git LFS object SHA-256 values. The fetch script records source
  URLs, bytes, row counts, patient counts, tissue-source-site counts, and local
  SHA-256 values in each cohort's `provenance.json`.
- The analysis checks TCGA barcode structure, tissue-source-site diversity,
  clinical missingness, and broad driver-frequency anchors before using either
  contrast cohort. GBM, LUAD, and SKCM passed this gate in
  `reports/cpu-run/audit/gate0_environment_and_coverage.json`.
- AlphaMissense data are joined only after the source mutation table and the
  AlphaMissense table use the same protein-coordinate policy. Unmapped variants
  remain data-deficient and are not imputed.
- The GBM reference universe is frozen to the 1,082 genes recorded in
  `reports/cpu-run/audit/vrs_metric.json`. Later AlphaMissense acquisition for
  LUAD and SKCM cannot change the reported GBM checkpoint, threshold sweep, or
  VRS model.
- AlphaMissense provides pathogenicity estimates. It is not treated as a
  mutation-induced protein-stability or ΔΔG measurement.

## Reproduction commands

```bash
PYTHONPATH=src:. .venv-scgpt/bin/python scripts/fetch_cbioportal_contrasts.py --provenance-only
PYTHONPATH=src:. .venv-scgpt/bin/python scripts/run_gate0_integrity.py
PYTHONPATH=src:. .venv-scgpt/bin/python scripts/run_pi_revision_analyses.py --phase 1-2
PYTHONPATH=src:. .venv-scgpt/bin/python scripts/build_pi_revision_artifacts.py
```

The cross-disease artifact already contains the verified LUAD and SKCM result.
Its source file paths, expected coverage, and figure captions are stored in
`reports/cpu-run/audit/cross_disease_multiverse.json`.

## Citation and source links

- cBioPortal downloads: <https://docs.cbioportal.org/downloads/>
- cBioPortal DataHub study downloads: <https://datahub.assets.cbioportal.org/>
- TCGA PanCancer Atlas: <https://www.cancer.gov/ccg/research/genome-sequencing/tcga>
- AlphaFold DB / AlphaMissense: <https://alphafold.ebi.ac.uk/>
- AlphaFold DB license: <https://alphafold.ebi.ac.uk/assets/License-Disclaimer.pdf>

