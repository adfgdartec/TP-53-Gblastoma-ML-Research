# Convert the CARE (GSE274546) R files into formats Python can read.
# Run on your Mac from the repo root:   Rscript scripts/convert_care_rds_2026-11-26.R
# Reads:  data/external/care/GSE274546/raw/*.RDS.gz   (extracted from GSE274546_RAW.tar)
#         data/external/care/annotations/malignant_meta_data_2025_01_08.RDS
# Writes: data/external/care/converted/  (ignored by git, like all of data/)
suppressPackageStartupMessages(library(Matrix))
# GEO's .RDS.gz files are gzip-compressed twice; readRDS undoes only one layer.
read_care <- function(f) {
  # Stream the outer gzip layer to a temp file in 64 MB chunks, then let readRDS
  # stream the inner layer. Nothing is decompressed whole in memory.
  tmp <- tempfile(fileext = ".rds")
  src <- gzfile(f, "rb"); dst <- file(tmp, "wb")
  repeat { b <- readBin(src, "raw", 67108864); if (length(b) == 0) break; writeBin(b, dst) }
  close(src); close(dst)
  m <- readRDS(tmp); unlink(tmp); gc()
  m
}
base <- "data/external/care"
out  <- file.path(base, "converted"); dir.create(out, showWarnings = FALSE, recursive = TRUE)
zips <- list.files(file.path(base, "annotations"), pattern = "\\.zip$", full.names = TRUE)
for (z in zips) unzip(z, exdir = file.path(base, "annotations"))
meta_path <- list.files(file.path(base, "annotations"), pattern = "^malignant_meta_data_2025_01_08\\.RDS$",
                        recursive = TRUE, full.names = TRUE)
if (length(meta_path) == 0) stop("malignant_meta_data_2025_01_08.RDS not found under data/external/care/annotations")
if (file.size(meta_path[1]) < 10000) stop("labels file is tiny: the ZIP probably holds a Git LFS pointer; use the direct download link instead")
meta <- readRDS(meta_path[1])
meta <- as.data.frame(meta)
cells <- if ("CellID" %in% names(meta)) meta$CellID else rownames(meta)
write.csv(cbind(cell = cells, meta), file.path(out, "malignant_meta.csv"), row.names = FALSE)
cat("metadata:", nrow(meta), "cells,", ncol(meta), "columns:", paste(names(meta), collapse = ", "), "\n")
files <- list.files(file.path(base, "GSE274546", "raw"), pattern = "umi_counts\\.RDS(\\.gz)?$", full.names = TRUE)
cat("sample files:", length(files), "\n")
kept_total <- 0
for (f in files) {
  sample <- sub("_umi_counts\\.RDS(\\.gz)?$", "", basename(f))
  if (file.exists(file.path(out, paste0(sample, "_cells.txt")))) {   # resume: already written
    n_done <- length(readLines(file.path(out, paste0(sample, "_cells.txt"))))
    kept_total <- kept_total + n_done
    cat(sample, ": already converted (", n_done, "cells )\n"); next
  }
  m <- read_care(f)
  if (!inherits(m, "dgCMatrix")) m <- as(as(m, "CsparseMatrix"), "dgCMatrix")
  n_all <- ncol(m)
  keep <- colnames(m) %in% cells
  sample <- sub("_umi_counts\\.RDS(\\.gz)?$", "", basename(f))
  if (any(keep)) {
    m <- m[, keep, drop = FALSE]
    writeMM(m, file.path(out, paste0(sample, ".mtx")))
    writeLines(rownames(m), file.path(out, paste0(sample, "_genes.txt")))
    writeLines(colnames(m), file.path(out, paste0(sample, "_cells.txt")))
  }
  kept_total <- kept_total + sum(keep)
  cat(sample, ": kept", sum(keep), "malignant cells of", n_all, "\n")
  rm(m); gc()
}
cat("total malignant cells written:", kept_total, "\n")
