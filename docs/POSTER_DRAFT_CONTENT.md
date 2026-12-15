# Poster draft content

## Poster title

**Variant-rule sensitivity changes gene selection across cancers and remains measurable before downstream modeling**

## Header

- **Left mark:** Stanford University logo
- **Right mark:** Algoverse AI Research logo
- **Authors:** Adit Rajaram, Ishaan Kodarapu, collaborators
- **Affiliations:** Stanford University and Algoverse AI Research

## Background

- **Representative-variant rules** select one missense variant per gene before downstream evidence filtering.
- **Rule choice** can change which genes enter a model even when the mutation cohort and pathogenicity threshold stay fixed.
- **Single-cell foundation models** offer a second test: whether the downstream state-classification signal survives a backbone swap.

## Objective and aims

- **Measure** rule-dependent gene-set instability across pathogenicity thresholds.
- **Predict** unstable verdicts from per-gene variant features without using the rule outcome as a feature.
- **Test** whether instability generalizes across GBM, LUAD, and SKCM.
- **Control** panel size before comparing downstream classification performance.
- **Compare** scGPT and Geneformer on the same frozen 91-gene, validator-off panel.

## Methods

- **Variant multiverse:** six representative-variant rules across 15 AlphaMissense thresholds.
- **VRS model:** within-gene score range, score dispersion, threshold distance, variant count, recurrence, and coding length.
- **Validation:** stratified 60/40 gene split; no-straddle logistic model is primary; L2 full model is descriptive.
- **Cross-disease analysis:** public TCGA PanCancer Atlas GBM, LUAD, and SKCM mutation cohorts with AlphaMissense joins.
- **Size control:** 120 genes per rule, 200 draws per rule, 200 common-null draws, patient-level split.
- **Backbone comparison:** frozen scGPT and Geneformer embeddings with matched panel, seed, and held-out labels.

## Results column

Use figures only, with short figure labels below each panel:

1. `fig_sweep_heatmap.pdf` and `fig_sweep_spread.pdf`
2. `fig_vrs_roc.pdf` and `fig_vrs_features.pdf`
3. `fig_cross_disease_spread.pdf` and `fig_cross_disease_jaccard.pdf`
4. `fig_size_controlled.pdf` and `fig_size_controlled_ecdf.pdf`
5. `fig_backbone_macrof1.pdf` and `fig_backbone_overlap.pdf`

## Limitations

- **Validator comparison:** 32 versus 91 genes confounds biological evidence with panel size in the original ablation.
- **Protein stability:** AlphaMissense measures pathogenicity, not mutation-induced ΔΔG.
- **Evidence coverage:** many candidate genes lack a scorable missense variant.
- **External endpoint:** bulk external data do not measure the same four cell states as the internal single-cell cohort.
- **Donor structure:** donor identity separates cells more strongly than cell state in the embedding audit.
- **CellFM:** the official checkpoint loaded, but a real CPU encoder forward failed in MindSpore and is reported as a runtime failure.

## Conclusion

- **Instability persists** across 15 operating points and across three cancers.
- **Cross-disease magnitude** rises from 2.59× in GBM to 8.83× in LUAD and 18.65× in SKCM.
- **Multi-variant fraction** follows the same ordering: 0.549, 0.856, and 0.946.
- **VRS predicts instability** on held-out genes without the definitional straddle feature.
- **Foundation-model classification** exceeds the tested PCA baseline on the matched cohort.

## Future directions

- **External validation:** freeze the panel before testing an independent glioblastoma cohort.
- **Evidence-source comparison:** add ClinVar, DMS, and measured or computed ΔΔG where valid mappings exist.
- **Larger benchmark:** extend the VRS evaluation to more cancer mutation structures and additional backbones.
- **Size-matched validator test:** run a larger full-cohort control before claiming a validator-specific performance effect.

## Acknowledgements

- **Algoverse AI Research**
- **Stanford University**
- **The Cancer Genome Atlas, cBioPortal, and AlphaFold DB**

## References QR target

Use the repository or archived supplement URL after it is assigned. Until then,
encode the public project repository URL and list the three primary sources:

- TCGA PanCancer Atlas
- cBioPortal DataHub
- Cheng et al., *Science* (2023), AlphaMissense

## Layout specification

- **Canvas:** 48 × 32 in landscape, matching the supplied three-column reference ratio.
- **Header:** 3.5 in high; Stanford logo at x=0.8 in, Algoverse logo at x=42.0 in.
- **Columns:** left 14.7 in, center 16.0 in, right 14.7 in; 0.3 in gutters.
- **Section bars:** Stanford cardinal `#8C1515`, white bold text.
- **Body:** white background, black text, serif body font, sans-serif section headings.
- **Results:** figures only in the center column; crop without changing aspect ratio; use labels below figures instead of paragraphs.
- **Footer:** references QR at bottom-right; data sources and figure provenance at bottom-center in 16 pt text.

