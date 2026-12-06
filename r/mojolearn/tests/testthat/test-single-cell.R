# SPDX-License-Identifier: Apache-2.0
# The Bioconductor glue (R/single_cell.R; lane R-SCE): each helper stores what the package's own estimator function
# gives on the same matrix (identical(): the helper adds nothing numerically), with the cells' and genes' names, and
# a label follows its cell when the cells are reordered or subset.

# 20 genes x 30 cells of counts in three groups of ten cells; gene g is high in group (g - 1) %% 3. No random draw:
# the same experiment on every machine.
sc_counts <- function() {
  genes <- 20L
  cells <- 30L
  m <- outer(seq_len(genes), seq_len(cells), function(g, c) {
    ((g * 7 + c * 3) %% 5) + ifelse((c - 1L) %/% 10L == (g - 1L) %% 3L, 20, 0)
  })
  dimnames(m) <- list(paste0("gene", seq_len(genes)), paste0("cell", seq_len(cells)))
  m
}

sc_group <- function() rep(1:3, each = 10L)

# The experiment, with a "PCA" reduced dimension (any cells x components matrix: here six genes' counts per cell).
sc_sce <- function(counts = sc_counts()) {
  sce <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts))
  SingleCellExperiment::`reducedDim<-`(sce, "PCA", value = t(sc_counts()[1:6, ]))
}

sc_col <- function(x, name) SummarizedExperiment::colData(x)[[name]]
sc_labels <- function(x, name = "label") stats::setNames(as.character(sc_col(x, name)), colnames(x))

# ---- the missing package (runs without Bioconductor) -----------------------------------------------------------

test_that("a helper called without its Bioconductor package says how to install it", {
  local_mocked_bindings(.sce_has = function(pkg) FALSE)
  expect_error(sce_cluster(NULL), "BiocManager::install(\"SingleCellExperiment\")", fixed = TRUE)
  expect_error(sce_reduce(NULL), "BiocManager::install(\"SingleCellExperiment\")", fixed = TRUE)
  expect_error(sce_normalize(NULL), "BiocManager::install(\"SummarizedExperiment\")", fixed = TRUE)
  expect_error(sce_variable_genes(NULL), "BiocManager::install(\"SummarizedExperiment\")", fixed = TRUE)
})

# ---- 1. clustering ---------------------------------------------------------------------------------------------

test_that("sce_cluster stores the labels k_means gives on reducedDim PCA, one per cell", {
  skip_if_not_installed("SingleCellExperiment")
  sce <- sc_sce()
  out <- sce_cluster(sce, k_means(n_clusters = 3L, random_state = 0L))
  lab <- sc_col(out, "label")
  expect_s3_class(lab, "factor")
  expect_length(lab, ncol(sce))
  direct <- fit_predict(k_means(n_clusters = 3L, random_state = 0L), SingleCellExperiment::reducedDim(sce, "PCA"))
  expect_identical(as.integer(as.character(lab)), direct)
  # the three groups are three clusters
  expect_identical(sum(table(lab, sc_group()) > 0L), 3L)
  # the experiment is otherwise unchanged
  expect_identical(colnames(out), colnames(sce))
  expect_identical(SummarizedExperiment::assay(out, "counts"), SummarizedExperiment::assay(sce, "counts"))
  # the column name is the caller's
  expect_identical(sc_col(sce_cluster(sce, k_means(n_clusters = 3L, random_state = 0L), name = "km"), "km"), lab)
})

test_that("a label follows its cell: reordered cells give reordered labels, a subset the subset's labels", {
  skip_if_not_installed("SingleCellExperiment")
  sce <- sc_sce()
  fitted <- fit(k_means(n_clusters = 3L, random_state = 0L), SingleCellExperiment::reducedDim(sce, "PCA"))
  all <- sc_labels(sce_cluster(sce, fitted))
  perm <- c(17L, 3L, 30L, 1L, 22L, 9L, 12L, 25L, 6L, 28L, 14L, 19L, 2L, 27L, 8L,
            11L, 24L, 5L, 16L, 29L, 4L, 13L, 21L, 10L, 26L, 7L, 18L, 23L, 15L, 20L)
  shuffled <- sc_labels(sce_cluster(sce[, perm], fitted))
  expect_identical(names(shuffled), colnames(sce)[perm])
  expect_identical(shuffled, all[colnames(sce)[perm]])
  some <- c(4L, 15L, 27L, 3L)
  expect_identical(sc_labels(sce_cluster(sce[, some], fitted)), all[colnames(sce)[some]])
  # fitted here on the reordered cells: the wrapper's own labels on the reordered matrix, and the same partition
  refit <- sce_cluster(sce[, perm], k_means(n_clusters = 3L, random_state = 0L))
  direct <- fit_predict(k_means(n_clusters = 3L, random_state = 0L), SingleCellExperiment::reducedDim(sce[, perm], "PCA"))
  expect_identical(as.integer(as.character(sc_col(refit, "label"))), direct)
  same <- function(l) outer(l, l, "==")
  expect_identical(same(sc_labels(refit)), same(all[colnames(sce)[perm]]))
})

test_that("sce_cluster with dbscan, and on an assay of a SummarizedExperiment", {
  skip_if_not_installed("SingleCellExperiment")
  sce <- sc_sce()
  rd <- SingleCellExperiment::reducedDim(sce, "PCA")
  out <- sce_cluster(sce, dbscan(eps = 6, min_samples = 3L))
  expect_identical(as.integer(as.character(sc_col(out, "label"))), fit_predict(dbscan(eps = 6, min_samples = 3L), rd))
  se <- SummarizedExperiment::SummarizedExperiment(assays = list(counts = sc_counts()))
  out <- sce_cluster(se, k_means(n_clusters = 3L, random_state = 0L), assay = "counts")
  expect_identical(as.integer(as.character(sc_col(out, "label"))),
                   fit_predict(k_means(n_clusters = 3L, random_state = 0L), t(sc_counts())))
  expect_error(sce_cluster(se, k_means(n_clusters = 3L)), "as(x, \"SingleCellExperiment\")", fixed = TRUE)
  expect_error(sce_cluster(sce, k_means(), dimred = "UMAP"), "x has no reduced dimension 'UMAP'; it has: PCA",
               fixed = TRUE)
  expect_error(sce_cluster(sce, k_means(), dimred = "PCA", assay = "counts"), "give dimred or assay, not both",
               fixed = TRUE)
  expect_error(sce_cluster(sce, "kmeans"), "model must be a mojolearn model", fixed = TRUE)
})

# ---- 3. from counts --------------------------------------------------------------------------------------------

test_that("sce_normalize stores the wrappers' normalized and log assays, genes x cells, names kept", {
  skip_if_not_installed("SingleCellExperiment")
  sce <- sc_sce()
  out <- sce_normalize(sce)
  norm <- fit_transform(total_count_normalizer(), t(sc_counts()))
  logged <- fit_transform(log1p_transformer(), norm)
  expect_identical(SummarizedExperiment::assay(out, "normcounts"), t(norm))
  expect_identical(SummarizedExperiment::assay(out, "logcounts"), t(logged))
  expect_identical(dimnames(SummarizedExperiment::assay(out, "logcounts")), dimnames(sc_counts()))
  # the caller's names and parameters; NULL leaves an assay out
  out <- sce_normalize(sce, name = NULL, log_name = "lc", target_sum = 1e4, log_base = 2)
  expect_identical(SummarizedExperiment::assayNames(out), c("counts", "lc"))
  want <- fit_transform(log1p_transformer(base = 2),
                        fit_transform(total_count_normalizer(target_sum = 1e4), t(sc_counts())))
  expect_identical(SummarizedExperiment::assay(out, "lc"), t(want))
  # a SummarizedExperiment
  se <- SummarizedExperiment::SummarizedExperiment(assays = list(counts = sc_counts()))
  expect_identical(SummarizedExperiment::assay(sce_normalize(se), "logcounts"), t(logged))
})

test_that("a sparse assay is made dense below the limit and refused above it, in words", {
  skip_if_not_installed("SingleCellExperiment")
  skip_if_not_installed("Matrix")
  sparse <- Matrix::Matrix(sc_counts(), sparse = TRUE)
  expect_s4_class(sparse, "dgCMatrix")
  sce <- sc_sce(sparse)
  dense <- sce_normalize(sc_sce())
  out <- sce_normalize(sce)
  expect_identical(SummarizedExperiment::assay(out, "logcounts"), SummarizedExperiment::assay(dense, "logcounts"))
  options(mojolearn.densify_limit = 100)
  expect_error(sce_normalize(sce), "assay 'counts' is a dgCMatrix of 20 genes x 30 cells", fixed = TRUE)
  expect_error(sce_normalize(sce), "The package takes dense matrices only", fixed = TRUE)
  # a dense assay is never refused: it is transposed as it is
  expect_s4_class(sce_normalize(sc_sce()), "SingleCellExperiment")
  # the genes subset first (3 genes x 30 cells = 90 values) fit under the limit, and give what the dense subset gives
  sub <- sce_reduce(sce, pca(n_components = 2L), assay = "counts", subset_row = 1:3)
  want <- sce_reduce(sc_sce(), pca(n_components = 2L), assay = "counts", subset_row = 1:3)
  expect_identical(SingleCellExperiment::reducedDim(sub, "PCA"), SingleCellExperiment::reducedDim(want, "PCA"))
  options(mojolearn.densify_limit = NULL)
})

test_that("sce_variable_genes stores the flags and the flavor's statistics in rowData", {
  skip_if_not_installed("SingleCellExperiment")
  sce <- sce_normalize(sc_sce())
  out <- sce_variable_genes(sce, n_top_genes = 5L, n_bins = 2L)
  rd <- SummarizedExperiment::rowData(out)
  X <- t(SummarizedExperiment::assay(sce, "logcounts"))
  fitted <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), X)
  flags <- rd[["highly_variable"]]
  expect_type(flags, "logical")
  expect_identical(sum(flags), as.integer(attribute(fitted, "n_highly_variable_")))
  expect_identical(rownames(rd), rownames(sce))
  # the flagged genes are the columns the wrapper's transform keeps
  kept <- unname(predict(fitted, X))
  chosen <- unname(X[, flags, drop = FALSE])
  expect_identical(ncol(kept), ncol(chosen))
  for (j in seq_len(ncol(kept))) {
    expect_true(any(vapply(seq_len(ncol(chosen)), function(i) identical(chosen[, i], kept[, j]), logical(1))))
  }
  expect_identical(rd[["means"]], as.vector(attribute(fitted, "means_")))
  expect_identical(rd[["dispersions_norm"]], as.vector(attribute(fitted, "dispersions_norm_")))
  # batches from a colData column: the wrapper fitted with the same labels
  cd <- SummarizedExperiment::colData(sce)
  cd[["batch"]] <- rep(c("a", "b"), 15L)
  sce <- SummarizedExperiment::`colData<-`(sce, value = cd)
  out <- sce_variable_genes(sce, name = "hv", batch = "batch", n_top_genes = 5L, n_bins = 2L)
  fitted <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), X, rep(c("a", "b"), 15L))
  expect_identical(SummarizedExperiment::rowData(out)[["means"]], as.vector(attribute(fitted, "means_")))
  expect_identical(sum(SummarizedExperiment::rowData(out)[["hv"]]), as.integer(attribute(fitted, "n_highly_variable_")))
  expect_error(sce_variable_genes(sce, batch = "plate"), "colData(x) has no column 'plate'", fixed = TRUE)
})

# ---- 2. reduced dimensions -------------------------------------------------------------------------------------

test_that("sce_reduce stores PCA as scater does: coordinates per cell, rotation, varExplained, percentVar", {
  skip_if_not_installed("SingleCellExperiment")
  sce <- sce_normalize(sc_sce())
  out <- sce_reduce(sce, pca(n_components = 3L), name = "PCA3")
  rd <- SingleCellExperiment::reducedDim(out, "PCA3")
  X <- t(SummarizedExperiment::assay(sce, "logcounts"))
  fitted <- fit(pca(n_components = 3L), X)
  expect_identical(unname(rd[, , drop = FALSE]), unname(predict(fitted, X)))
  expect_identical(dimnames(rd[, , drop = FALSE]), list(colnames(sce), c("PC1", "PC2", "PC3")))
  rotation <- attr(rd, "rotation")
  expect_identical(dimnames(rotation), list(rownames(sce), c("PC1", "PC2", "PC3")))
  expect_identical(unname(rotation), unname(t(attribute(fitted, "components_"))))
  expect_identical(attr(rd, "varExplained"), as.vector(attribute(fitted, "explained_variance_")))
  expect_identical(attr(rd, "percentVar"), 100 * as.vector(attribute(fitted, "explained_variance_ratio_")))
  # the default name, and a genes subset
  out <- sce_reduce(sce, pca(n_components = 2L), subset_row = paste0("gene", 1:10))
  expect_identical(rownames(attr(SingleCellExperiment::reducedDim(out, "PCA"), "rotation")), paste0("gene", 1:10))
  # a SummarizedExperiment has no reduced dimensions
  se <- SummarizedExperiment::SummarizedExperiment(assays = list(logcounts = t(X)))
  expect_error(sce_reduce(se, pca(n_components = 2L)), "x must be a SingleCellExperiment", fixed = TRUE)
})

test_that("sce_reduce: truncated SVD, NMF (basis), UMAP and t-SNE (the fit's embedding_), on an assay or a dimred", {
  skip_if_not_installed("SingleCellExperiment")
  sce <- sce_normalize(sc_sce())
  X <- t(SummarizedExperiment::assay(sce, "logcounts"))
  coords <- function(x, name) {
    r <- SingleCellExperiment::reducedDim(x, name)
    expect_identical(rownames(r), colnames(sce))
    unname(r[, , drop = FALSE])
  }
  out <- sce_reduce(sce, truncated_svd(n_components = 2L))
  fitted <- fit(truncated_svd(n_components = 2L), X)
  expect_identical(coords(out, "SVD"), unname(predict(fitted, X)))
  expect_identical(colnames(SingleCellExperiment::reducedDim(out, "SVD")), c("SVD1", "SVD2"))
  out <- sce_reduce(sce, nmf(n_components = 2L, random_state = 0L))
  fitted <- fit(nmf(n_components = 2L, random_state = 0L), X)
  expect_identical(coords(out, "NMF"), unname(predict(fitted, X)))
  expect_identical(unname(attr(SingleCellExperiment::reducedDim(out, "NMF"), "basis")),
                   unname(t(attribute(fitted, "components_"))))
  out <- sce_reduce(sce, umap(n_neighbors = 5L, random_state = 0L))
  expect_identical(coords(out, "UMAP"), unname(attribute(fit(umap(n_neighbors = 5L, random_state = 0L), X), "embedding_")))
  out <- sce_reduce(sce, tsne(perplexity = 5, random_state = 0L), dimred = "PCA")
  rd <- SingleCellExperiment::reducedDim(sce, "PCA")
  expect_identical(coords(out, "TSNE"), unname(attribute(fit(tsne(perplexity = 5, random_state = 0L), rd), "embedding_")))
  expect_identical(colnames(SingleCellExperiment::reducedDim(out, "TSNE")), c("TSNE1", "TSNE2"))
})
