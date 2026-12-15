#!/usr/bin/env Rscript
# dNdScv positive-selection test per gene for TCGA GBM, LUAD and SKCM (MedWM review, 12 Dec 2026).
# Inputs: cBioPortal PanCancer Atlas data_mutations.txt (GRCh37), already in data/external/.
# Reference: dNdScv's bundled RefCDS for GRCh37/hg19 (default refdb).
# One tumor per patient: primary (01) if present, else recurrent (02) or metastatic (06).
# Outputs (never overwritten) in reports/mentor_revision_2026-12-12/:
#   dndscv_sel_cv_<cohort>_2026-12-12.csv   gene-level selection (dN/dS, p and q values)
#   dndscv_globaldnds_<cohort>_2026-12-12.csv
#   dndscv_inputs_<cohort>_2026-12-12.txt   samples used, mutation counts, excluded samples
#   refcds_hg19_cds_2026-12-12.tsv          gene, CDS sequence and flanking bases (for the
#                                           spectrum-weighted AlphaMissense background test)
#   dndscv_session_2026-12-12.txt           R and package versions
# Usage, from the repository root:  Rscript scripts/run_dndscv_2026-12-12.R
suppressPackageStartupMessages(library(dndscv))

out_dir <- "reports/mentor_revision_2026-12-12"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
suffix <- "_2026-12-12"
inputs <- c(
  GBM  = "data/external/cbioportal_gbm/data_mutations.txt",
  LUAD = "data/external/cbioportal/luad_tcga_pan_can_atlas_2018/data_mutations.txt",
  SKCM = "data/external/cbioportal/skcm_tcga_pan_can_atlas_2018/data_mutations.txt"
)

new_file <- function(name) {
  path <- file.path(out_dir, name)
  if (file.exists(path)) stop("refusing to overwrite ", path)
  path
}

for (cohort in names(inputs)) {
  maf <- read.delim(inputs[[cohort]], comment.char = "#", stringsAsFactors = FALSE, quote = "")
  stopifnot(all(maf$NCBI_Build == "GRCh37"))
  maf$patient <- substr(maf$Tumor_Sample_Barcode, 1, 12)
  maf$sample_type <- substr(maf$Tumor_Sample_Barcode, 14, 15)
  samples <- unique(maf[, c("patient", "Tumor_Sample_Barcode", "sample_type")])
  rank <- match(samples$sample_type, c("01", "02", "06"))
  rank[is.na(rank)] <- 99
  samples <- samples[order(samples$patient, rank, samples$Tumor_Sample_Barcode), ]
  keep <- samples[!duplicated(samples$patient), "Tumor_Sample_Barcode"]
  dropped <- setdiff(samples$Tumor_Sample_Barcode, keep)
  m <- maf[maf$Tumor_Sample_Barcode %in% keep, ]
  muts <- data.frame(sampleID = m$Tumor_Sample_Barcode, chr = as.character(m$Chromosome),
                     pos = m$Start_Position, ref = m$Reference_Allele, mut = m$Tumor_Seq_Allele2,
                     stringsAsFactors = FALSE)
  muts <- unique(muts)
  res <- dndscv(muts)  # defaults: refdb = "hg19", max_coding_muts_per_sample = 3000
  write.csv(res$sel_cv, new_file(paste0("dndscv_sel_cv_", cohort, suffix, ".csv")), row.names = FALSE)
  write.csv(res$globaldnds, new_file(paste0("dndscv_globaldnds_", cohort, suffix, ".csv")))
  writeLines(c(
    paste("cohort:", cohort), paste("input:", inputs[[cohort]]),
    paste("patients (one tumor each):", length(keep)), paste("tumors dropped as second sample of a patient:", length(dropped)),
    paste("mutations passed to dndscv:", nrow(muts)),
    paste("samples excluded by dndscv (hypermutated or other):", paste(res$exclsamples, collapse = ";")),
    paste("mutations excluded by dndscv:", if (is.null(res$wrongmuts)) 0 else nrow(res$wrongmuts)),
    paste("dropped tumors:", paste(dropped, collapse = ";"))
  ), new_file(paste0("dndscv_inputs_", cohort, suffix, ".txt")))
  message(cohort, ": done, ", sum(res$sel_cv$qglobal_cv < 0.1), " genes with qglobal_cv < 0.1")
}

# Coding sequences from the same RefCDS, for the trinucleotide-weighted background.
data("refcds_hg19", package = "dndscv")
cds <- data.frame(
  gene = vapply(RefCDS, function(x) x$gene_name, ""),
  cds = vapply(RefCDS, function(x) as.character(x$seq_cds), ""),
  cds1up = vapply(RefCDS, function(x) as.character(x$seq_cds1up), ""),
  cds1down = vapply(RefCDS, function(x) as.character(x$seq_cds1down), ""),
  stringsAsFactors = FALSE
)
write.table(cds, new_file(paste0("refcds_hg19_cds", suffix, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
writeLines(capture.output(sessionInfo()), new_file(paste0("dndscv_session", suffix, ".txt")))
message("all done")
