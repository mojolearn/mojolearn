# SPDX-License-Identifier: Apache-2.0
# The Bioconductor glue (R/single_cell.R; lanes R-SCE, AUDIT-RSCE): each helper stores what the package's own
# estimator function gives on the same matrix (identical(): the helper adds nothing numerically), with the cells' and
# genes' names, and a label follows its cell when the cells are reordered or subset. Every random estimator is given
# random_state: in identical mode the same fit on the same device gives the same bits, which is the product's contract.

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

# The experiment, with a "PCA" reduced dimension (any cells x components matrix: here six genes' dense counts per
# cell, its rows named as the experiment's cells: none, duplicated or unique).
sc_sce <- function(counts = sc_counts()) {
  sce <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = counts))
  pc <- sc_counts()[1:6, , drop = FALSE]
  dimnames(pc) <- list(NULL, colnames(counts))
  SingleCellExperiment::`reducedDim<-`(sce, "PCA", value = t(pc))
}

sc_skip <- function() {
  skip_if_not_installed("SingleCellExperiment")
  skip_if_not_installed("SummarizedExperiment")
}

sc_col <- function(x, name) SummarizedExperiment::colData(x)[[name]]
sc_labels <- function(x, name = "label") stats::setNames(as.character(sc_col(x, name)), colnames(x))
sc_cluster_numbers <- function(x, name = "label") as.integer(as.character(sc_col(x, name)))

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
  sc_skip()
  sce <- sc_sce()
  out <- sce_cluster(sce, k_means(n_clusters = 3L, random_state = 0L))
  lab <- sc_col(out, "label")
  expect_s3_class(lab, "factor")
  expect_length(lab, ncol(sce))
  direct <- fit_predict(k_means(n_clusters = 3L, random_state = 0L), SingleCellExperiment::reducedDim(sce, "PCA"))
  expect_identical(sc_cluster_numbers(out), direct)
  # the three groups are three clusters
  expect_identical(sum(table(lab, sc_group()) > 0L), 3L)
  # the experiment is otherwise unchanged
  expect_identical(colnames(out), colnames(sce))
  expect_identical(SummarizedExperiment::assay(out, "counts"), SummarizedExperiment::assay(sce, "counts"))
  # the column name is the caller's
  expect_identical(sc_col(sce_cluster(sce, k_means(n_clusters = 3L, random_state = 0L), name = "km"), "km"), lab)
})

test_that("a label follows its cell: reordered cells give reordered labels, a subset the subset's labels", {
  sc_skip()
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
  expect_identical(sc_cluster_numbers(refit), direct)
  same <- function(l) outer(l, l, "==")
  expect_identical(same(sc_labels(refit)), same(all[colnames(sce)[perm]]))
})

test_that("sce_cluster with dbscan, and on an assay of a SummarizedExperiment", {
  sc_skip()
  sce <- sc_sce()
  rd <- SingleCellExperiment::reducedDim(sce, "PCA")
  out <- sce_cluster(sce, dbscan(eps = 6, min_samples = 3L))
  expect_identical(sc_cluster_numbers(out), fit_predict(dbscan(eps = 6, min_samples = 3L), rd))
  se <- SummarizedExperiment::SummarizedExperiment(assays = list(counts = sc_counts()))
  out <- sce_cluster(se, k_means(n_clusters = 3L, random_state = 0L), assay = "counts")
  expect_s4_class(out, "SummarizedExperiment")
  expect_identical(sc_cluster_numbers(out), fit_predict(k_means(n_clusters = 3L, random_state = 0L), t(sc_counts())))
  expect_error(sce_cluster(se, k_means(n_clusters = 3L)), "as(x, \"SingleCellExperiment\")", fixed = TRUE)
  expect_error(sce_cluster(sce, k_means(), dimred = "UMAP"), "x has no reduced dimension 'UMAP'; it has: PCA",
               fixed = TRUE)
  expect_error(sce_cluster(sce, k_means(), dimred = "PCA", assay = "counts"), "give dimred or assay, not both",
               fixed = TRUE)
  expect_error(sce_cluster(sce, "kmeans"), "model must be a mojolearn model", fixed = TRUE)
})

test_that("cells and genes with no names keep their results by position", {
  sc_skip()
  counts <- unname(sc_counts())
  sce <- sc_sce(counts)
  expect_null(colnames(sce))
  out <- sce_cluster(sce, k_means(n_clusters = 3L, random_state = 0L))
  expect_identical(sc_cluster_numbers(out),
                   fit_predict(k_means(n_clusters = 3L, random_state = 0L), SingleCellExperiment::reducedDim(sce, "PCA")))
  expect_null(colnames(out))
  norm <- sce_normalize(sce)
  X <- t(counts)
  logged <- fit_transform(log1p_transformer(), fit_transform(total_count_normalizer(), X))
  expect_identical(SummarizedExperiment::assay(norm, "logcounts"), t(logged))
  red <- sce_reduce(norm, pca(n_components = 2L, random_state = 0L))
  rd <- SingleCellExperiment::reducedDim(red, "PCA")
  expect_null(rownames(rd))
  expect_identical(unname(rd[, , drop = FALSE]), unname(predict(fit(pca(n_components = 2L, random_state = 0L), logged), logged)))
  expect_null(rownames(attr(rd, "rotation")))
  vg <- sce_variable_genes(norm, n_top_genes = 5L, n_bins = 2L)
  fitted <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), logged)
  expect_identical(SummarizedExperiment::rowData(vg)[["highly_variable"]],
                   as.logical(attribute(fitted, "highly_variable_")))
})

test_that("duplicated cell and gene names: results stay with their position, reordering and subsetting included", {
  sc_skip()
  counts <- sc_counts()
  dimnames(counts) <- list(rep(paste0("g", 1:10), 2L), rep(c("a", "b", "c"), 10L))
  sce <- sc_sce(counts)
  fitted <- fit(k_means(n_clusters = 3L, random_state = 0L), SingleCellExperiment::reducedDim(sce, "PCA"))
  all <- sc_cluster_numbers(sce_cluster(sce, fitted))
  expect_identical(all, predict(fitted, SingleCellExperiment::reducedDim(sce, "PCA")))
  perm <- c(30:16, 1:15)
  out <- sce_cluster(sce[, perm], fitted)
  expect_identical(colnames(out), colnames(counts)[perm])
  expect_identical(sc_cluster_numbers(out), all[perm])
  expect_identical(sc_cluster_numbers(sce_cluster(sce[, c(2L, 2L, 9L)], fitted)), all[c(2L, 2L, 9L)])
  norm <- sce_normalize(sce)
  expect_identical(dimnames(SummarizedExperiment::assay(norm, "logcounts")), dimnames(counts))
  vg <- sce_variable_genes(norm, n_top_genes = 5L, n_bins = 2L)
  X <- t(SummarizedExperiment::assay(norm, "logcounts"))
  hv <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), X)
  expect_identical(rownames(SummarizedExperiment::rowData(vg)), rownames(counts))
  expect_identical(SummarizedExperiment::rowData(vg)[["highly_variable"]], as.logical(attribute(hv, "highly_variable_")))
  expect_identical(SummarizedExperiment::rowData(vg)[["means"]], as.vector(attribute(hv, "means_")))
})

test_that("text batch labels reach the core as TEXT; an estimator without classes_ keeps none (no SCE needed)", {
  # lane AUDIT-A2-R: highly_variable_genes' y is labels (its batches) but it has no classes_: the fit must not ask
  # for one. The batches as text and as a factor are the same labels, so the same fit.
  X <- log1p(t(sc_counts()))
  batch <- rep(c("a", "b"), 15L)
  by_text <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), X, batch)
  expect_null(by_text$classes)
  by_factor <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), X, factor(batch, levels = c("b", "a")))
  expect_identical(attribute(by_factor, "highly_variable_nbatches_"), attribute(by_text, "highly_variable_nbatches_"))
  expect_identical(attribute(by_factor, "means_"), attribute(by_text, "means_"))
})

# ---- 3. from counts --------------------------------------------------------------------------------------------

test_that("sce_normalize stores the wrappers' normalized and log assays, genes x cells, names kept", {
  sc_skip()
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
  out <- sce_normalize(se)
  expect_s4_class(out, "SummarizedExperiment")
  expect_identical(SummarizedExperiment::assay(out, "logcounts"), t(logged))
})

test_that("a sparse assay is made dense below the limit and refused above it, in words", {
  sc_skip()
  skip_if_not_installed("Matrix")
  sparse <- Matrix::Matrix(sc_counts(), sparse = TRUE)
  expect_s4_class(sparse, "dgCMatrix")
  sce <- sc_sce(sparse)
  dense <- sce_normalize(sc_sce())
  out <- sce_normalize(sce)
  expect_identical(SummarizedExperiment::assay(out, "logcounts"), SummarizedExperiment::assay(dense, "logcounts"))
  old <- options(mojolearn.densify_limit = 100)
  on.exit(options(old), add = TRUE)
  expect_error(sce_normalize(sce), "assay 'counts' is a dgCMatrix of 20 genes x 30 cells", fixed = TRUE)
  expect_error(sce_normalize(sce), "The package takes dense matrices only", fixed = TRUE)
  expect_error(sce_normalize(sce), "options(mojolearn.densify_limit = 600)", fixed = TRUE)
  expect_error(sce_variable_genes(sce, assay = "counts"), "sce_variable_genes(): assay 'counts' is a dgCMatrix",
               fixed = TRUE)
  expect_error(sce_reduce(sce, pca(n_components = 2L, random_state = 0L), assay = "counts"),
               "sce_reduce(): assay 'counts' is a dgCMatrix", fixed = TRUE)
  # a dense assay is never refused: it is transposed as it is
  expect_s4_class(sce_normalize(sc_sce()), "SingleCellExperiment")
  # the genes subset first (3 genes x 30 cells = 90 values) fit under the limit, and give what the dense subset gives
  sub <- sce_reduce(sce, pca(n_components = 2L, random_state = 0L), assay = "counts", subset_row = 1:3)
  want <- sce_reduce(sc_sce(), pca(n_components = 2L, random_state = 0L), assay = "counts", subset_row = 1:3)
  expect_identical(SingleCellExperiment::reducedDim(sub, "PCA"), SingleCellExperiment::reducedDim(want, "PCA"))
})

test_that("sce_variable_genes stores the core's flags and the flavor's statistics in rowData", {
  sc_skip()
  sce <- sce_normalize(sc_sce())
  out <- sce_variable_genes(sce, n_top_genes = 5L, n_bins = 2L)
  rd <- SummarizedExperiment::rowData(out)
  X <- t(SummarizedExperiment::assay(sce, "logcounts"))
  fitted <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), X)
  flags <- rd[["highly_variable"]]
  expect_type(flags, "logical")
  expect_identical(flags, as.logical(attribute(fitted, "highly_variable_")))
  expect_identical(sum(flags), as.integer(attribute(fitted, "n_highly_variable_")))
  expect_identical(rownames(rd), rownames(sce))
  # the flagged genes are the columns the wrapper's transform keeps, in order
  expect_identical(unname(predict(fitted, X)), unname(X[, flags, drop = FALSE]))
  expect_identical(rd[["means"]], as.vector(attribute(fitted, "means_")))
  expect_identical(rd[["dispersions"]], as.vector(attribute(fitted, "dispersions_")))
  expect_identical(rd[["dispersions_norm"]], as.vector(attribute(fitted, "dispersions_norm_")))
  expect_null(rd[["variances"]])
  # batches from a colData column: the wrapper fitted with the same labels
  cd <- SummarizedExperiment::colData(sce)
  cd[["batch"]] <- rep(c("a", "b"), 15L)
  sce <- SummarizedExperiment::`colData<-`(sce, value = cd)
  out <- sce_variable_genes(sce, name = "hv", batch = "batch", n_top_genes = 5L, n_bins = 2L)
  fitted <- fit(highly_variable_genes(n_top_genes = 5L, n_bins = 2L), X, rep(c("a", "b"), 15L))
  rd <- SummarizedExperiment::rowData(out)
  expect_identical(rd[["hv"]], as.logical(attribute(fitted, "highly_variable_")))
  expect_identical(rd[["means"]], as.vector(attribute(fitted, "means_")))
  expect_identical(rd[["highly_variable_nbatches"]], as.vector(attribute(fitted, "highly_variable_nbatches_")))
  expect_error(sce_variable_genes(sce, batch = "plate"), "colData(x) has no column 'plate'", fixed = TRUE)
  # 'seurat_v3' on the counts: its own statistics
  out <- sce_variable_genes(sce, assay = "counts", flavor = "seurat_v3", n_top_genes = 5L)
  fitted <- fit(highly_variable_genes(flavor = "seurat_v3", n_top_genes = 5L), t(sc_counts()))
  rd <- SummarizedExperiment::rowData(out)
  expect_identical(rd[["highly_variable"]], as.logical(attribute(fitted, "highly_variable_")))
  expect_identical(rd[["variances_norm"]], as.vector(attribute(fitted, "variances_norm_")))
  expect_identical(rd[["highly_variable_rank"]], as.vector(attribute(fitted, "highly_variable_rank_")))
  # a SummarizedExperiment
  se <- SummarizedExperiment::SummarizedExperiment(assays = list(logcounts = t(X)))
  out <- sce_variable_genes(se, n_top_genes = 5L, n_bins = 2L)
  expect_s4_class(out, "SummarizedExperiment")
  expect_identical(SummarizedExperiment::rowData(out)[["highly_variable"]], flags)
})

# ---- 2. reduced dimensions -------------------------------------------------------------------------------------

test_that("sce_reduce stores PCA as scater does: coordinates per cell, rotation, varExplained, percentVar", {
  sc_skip()
  sce <- sce_normalize(sc_sce())
  out <- sce_reduce(sce, pca(n_components = 3L, random_state = 0L), name = "PCA3")
  rd <- SingleCellExperiment::reducedDim(out, "PCA3")
  X <- t(SummarizedExperiment::assay(sce, "logcounts"))
  fitted <- fit(pca(n_components = 3L, random_state = 0L), X)
  expect_identical(unname(rd[, , drop = FALSE]), unname(predict(fitted, X)))
  expect_identical(dimnames(rd[, , drop = FALSE]), list(colnames(sce), c("PC1", "PC2", "PC3")))
  rotation <- attr(rd, "rotation")
  expect_identical(dimnames(rotation), list(rownames(sce), c("PC1", "PC2", "PC3")))
  expect_identical(unname(rotation), unname(t(attribute(fitted, "components_"))))
  expect_identical(attr(rd, "varExplained"), as.vector(attribute(fitted, "explained_variance_")))
  # percentVar is scater's unit (percent): 100 times the core's explained_variance_ratio_
  expect_identical(attr(rd, "percentVar"), 100 * as.vector(attribute(fitted, "explained_variance_ratio_")))
  # the default name, and a genes subset
  out <- sce_reduce(sce, pca(n_components = 2L, random_state = 0L), subset_row = paste0("gene", 1:10))
  expect_identical(rownames(attr(SingleCellExperiment::reducedDim(out, "PCA"), "rotation")), paste0("gene", 1:10))
  # a SummarizedExperiment has no reduced dimensions
  se <- SummarizedExperiment::SummarizedExperiment(assays = list(logcounts = t(X)))
  expect_error(sce_reduce(se, pca(n_components = 2L)), "x must be a SingleCellExperiment", fixed = TRUE)
})

test_that("sce_reduce: truncated SVD, NMF (basis), UMAP and t-SNE (the fit's embedding_), on an assay or a dimred", {
  sc_skip()
  sce <- sce_normalize(sc_sce())
  X <- t(SummarizedExperiment::assay(sce, "logcounts"))
  coords <- function(x, name) {
    r <- SingleCellExperiment::reducedDim(x, name)
    expect_identical(rownames(r), colnames(sce))
    unname(r[, , drop = FALSE])
  }
  out <- sce_reduce(sce, truncated_svd(n_components = 2L, random_state = 0L))
  fitted <- fit(truncated_svd(n_components = 2L, random_state = 0L), X)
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
