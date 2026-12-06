# SPDX-License-Identifier: Apache-2.0
# BIOCONDUCTOR GLUE (hand-written; lane R-SCE, Andrew 2026-12-06): a SingleCellExperiment (or, where no reduced
# dimension is involved, a SummarizedExperiment) in, the SAME experiment out with the result stored where
# Bioconductor tools read it. These functions compute nothing: they take a matrix out of the experiment, call the
# package's own estimator functions and generics (R/estimators_generated.R, R/model.R: the core does every
# computation, on the column the package was installed against, mojolearn_column()), and write the result back with
# the cell and gene names intact. What happens to the data here is conversion only: an assay is genes x cells and
# the package takes samples x features, so an assay is transposed once on the way in (t()) and a per-cell result
# once on the way out; a sparse or disk-backed assay is made dense (as.matrix) below a stated size, else refused.
#
# SingleCellExperiment and SummarizedExperiment are Suggests, not Imports: a default install downloads nothing for
# them, and each function checks for them (requireNamespace) only when it is called.
#
# Device: nothing here names a device; the estimator functions run on the core library's column (the CPU library by
# default, a GPU library when the package is installed against one: r/README.md).

# Is the package `pkg` installed? (one function, so that the tests can stand in for a missing package)
.sce_has <- function(pkg) requireNamespace(pkg, quietly = TRUE)

.sce_need <- function(fn, pkg) {
  if (!.sce_has(pkg)) {
    stop(sprintf("%s() needs the Bioconductor package '%s', which is not installed; install it with\n  BiocManager::install(\"%s\")",
                 fn, pkg, pkg), call. = FALSE)
  }
}

# x must be a SingleCellExperiment (sce = TRUE: the function reads or writes a reduced dimension) or any
# SummarizedExperiment (a SingleCellExperiment is one).
.sce_check <- function(fn, x, sce) {
  if (sce) {
    .sce_need(fn, "SingleCellExperiment")
    if (!inherits(x, "SingleCellExperiment")) {
      what <- if (inherits(x, "SummarizedExperiment")) {
        "; convert a SummarizedExperiment with as(x, \"SingleCellExperiment\")"
      } else {
        ""
      }
      stop(sprintf("%s(): x must be a SingleCellExperiment, got %s%s", fn, paste(class(x), collapse = "/"), what),
           call. = FALSE)
    }
  } else {
    .sce_need(fn, "SummarizedExperiment")
    if (!inherits(x, "SummarizedExperiment")) {
      stop(sprintf("%s(): x must be a SingleCellExperiment or a SummarizedExperiment, got %s", fn,
                   paste(class(x), collapse = "/")), call. = FALSE)
    }
  }
  invisible(NULL)
}

.sce_model <- function(fn, model) {
  if (!inherits(model, "mojolearn_model")) {
    stop(sprintf("%s(): model must be a mojolearn model, for example k_means(n_clusters = 10); got %s", fn,
                 paste(class(model), collapse = "/")), call. = FALSE)
  }
  invisible(NULL)
}

# The largest assay (genes x cells values) made dense here. A dense copy of a sparse assay takes 8 bytes per value,
# and the transpose a second copy of the same size; the default, 5e7 values, is about 0.8 GB at the peak.
.sce_densify_limit <- function() getOption("mojolearn.densify_limit", 5e7)

# An assay (genes x cells) as the package's samples x features matrix (cells x genes), dimnames carried. A base R
# matrix is transposed once. Anything else (a Matrix dgCMatrix, a DelayedArray, ...) is made dense with as.matrix()
# first, only up to .sce_densify_limit() values: the core's C interface takes dense matrices only today (r/README.md
# "What is copied at the boundary"; R/model.R `.check_x`), and a silent dense copy of a large sparse assay can take
# all of the machine's memory.
.sce_cells_by_genes <- function(fn, a, assay) {
  if (is.matrix(a)) return(t(a))
  n <- as.double(nrow(a)) * as.double(ncol(a))
  limit <- .sce_densify_limit()
  if (n > limit) {
    stop(sprintf(paste0(
      "%s(): assay '%s' is a %s of %d genes x %d cells (%.4g values). The package takes dense matrices only, ",
      "and a dense copy would need about %.1f GB, above the limit of %.4g values (options(mojolearn.densify_limit)). ",
      "Subset the genes first (for example x[rowData(x)$highly_variable, ] after sce_variable_genes()), or make ",
      "the assay dense yourself (assay(x, \"%s\") <- as.matrix(assay(x, \"%s\"))), or raise the limit with ",
      "options(mojolearn.densify_limit = %.4g)."),
      fn, assay, paste(class(a), collapse = "/"), nrow(a), ncol(a), n, 2 * 8 * n / 1e9, limit, assay, assay, n),
      call. = FALSE)
  }
  t(as.matrix(a))
}

# The samples x features matrix a function works on: the reduced dimension `dimred` (cells x components, as
# SingleCellExperiment stores it) or the assay `assay` (genes x cells, transposed), rows in the experiment's cell
# order and named by its cells. `subset_row` (genes: logical, integer or names) selects assay rows first.
.sce_input <- function(fn, x, dimred, assay, subset_row = NULL) {
  if (!is.null(dimred) && !is.null(assay)) {
    stop(sprintf("%s(): give dimred or assay, not both", fn), call. = FALSE)
  }
  if (is.null(dimred) && is.null(assay)) {
    stop(sprintf("%s(): give dimred (a reduced dimension) or assay (an assay name)", fn), call. = FALSE)
  }
  if (!is.null(dimred)) {
    .sce_check(fn, x, sce = TRUE)
    if (!is.null(subset_row)) stop(sprintf("%s(): subset_row selects genes of an assay, not of dimred", fn), call. = FALSE)
    have <- SingleCellExperiment::reducedDimNames(x)
    if (!(dimred %in% have)) {
      stop(sprintf("%s(): x has no reduced dimension '%s'; it has: %s", fn, dimred,
                   if (length(have) == 0L) "none" else paste(have, collapse = ", ")), call. = FALSE)
    }
    X <- as.matrix(SingleCellExperiment::reducedDim(x, dimred))
    # reducedDim()'s rows are the experiment's cells in its order (SingleCellExperiment keeps them aligned)
    rownames(X) <- colnames(x)
    return(X)
  }
  .sce_check(fn, x, sce = FALSE)
  have <- SummarizedExperiment::assayNames(x)
  if (!(assay %in% have)) {
    stop(sprintf("%s(): x has no assay '%s'; it has: %s", fn, assay,
                 if (length(have) == 0L) "none" else paste(have, collapse = ", ")), call. = FALSE)
  }
  a <- SummarizedExperiment::assay(x, assay)
  if (!is.null(subset_row)) a <- a[subset_row, , drop = FALSE]
  .sce_cells_by_genes(fn, a, assay)
}

# A cells x genes result written back as the assay `name` (genes x cells, the experiment's dimnames).
.sce_set_assay <- function(x, name, cells_by_genes) {
  value <- t(cells_by_genes)
  dimnames(value) <- dimnames(x)
  SummarizedExperiment::`assay<-`(x, name, value = value)
}

# ---- 1. clustering -------------------------------------------------------------------------------------------

#' Cluster the cells of a SingleCellExperiment
#'
#' Fits `model` (k_means(), dbscan() or any clustering model) on a reduced dimension (default "PCA") or an assay and
#' stores one label per cell in colData(x)[[name]] (default "label", the column SingleCellExperiment::colLabels()
#' reads), as a factor of cluster numbers from 1 (dbscan's noise cells are 0). A model already fitted is applied
#' with predict() instead: the same model labels a second experiment, cell by cell.
sce_cluster <- function(x, model = k_means(), dimred = "PCA", assay = NULL, name = "label") {
  fn <- "sce_cluster"
  .sce_model(fn, model)
  if (!is.null(assay) && missing(dimred)) dimred <- NULL
  X <- .sce_input(fn, x, dimred, assay)
  labels <- if (!is.null(model$state)) {
    predict(model, X)
  } else if (.ml_has(model, "fit_predict")) {
    fit_predict(model, X)
  } else {
    predict(fit(model, X), X)
  }
  cd <- SummarizedExperiment::colData(x)
  cd[[name]] <- factor(as.vector(labels))
  SummarizedExperiment::`colData<-`(x, value = cd)
}

# ---- 2. reduced dimensions -----------------------------------------------------------------------------------

# Bioconductor's names for the reductions the package offers (scater's runPCA / runNMF / runUMAP / runTSNE store
# reducedDim "PCA", "NMF", "UMAP", "TSNE" with columns PC1.., NMF1.., UMAP1.., TSNE1..). `embedding`: the fit's
# training embedding is the attribute embedding_ (UMAP's transform of the training rows is not its embedding, as in
# umap-learn; TSNE has no transform).
.sce_reductions <- list(
  PCA = list(name = "PCA", prefix = "PC", embedding = FALSE),
  TruncatedSVD = list(name = "SVD", prefix = "SVD", embedding = FALSE),
  NMF = list(name = "NMF", prefix = "NMF", embedding = FALSE),
  UMAP = list(name = "UMAP", prefix = "UMAP", embedding = TRUE),
  TSNE = list(name = "TSNE", prefix = "TSNE", embedding = TRUE))

#' Store a dimensionality reduction of a SingleCellExperiment
#'
#' Fits `model` (pca(), truncated_svd(), nmf(), umap(), tsne(), or any transformer) on an assay (default
#' "logcounts", optionally the genes `subset_row`) or on an existing reduced dimension, and stores the cells'
#' coordinates as reducedDim(x, name) with one row per cell (named by the cells). The loadings go where scater puts
#' them: PCA (scater::calculatePCA) the attributes "rotation" (genes x components), "varExplained" and "percentVar"
#' (percent of the total variance); NMF (scater::calculateNMF) the attribute "basis" (genes x factors); truncated SVD
#' "rotation". A model already fitted is applied with predict() instead.
sce_reduce <- function(x, model = pca(n_components = 50L), assay = "logcounts", dimred = NULL, name = NULL,
                       subset_row = NULL) {
  fn <- "sce_reduce"
  .sce_model(fn, model)
  .sce_check(fn, x, sce = TRUE)
  if (!is.null(dimred) && missing(assay)) assay <- NULL
  X <- .sce_input(fn, x, dimred, assay, subset_row)
  spec <- .sce_reductions[[model$estimator]]
  if (is.null(spec)) spec <- list(name = model$estimator, prefix = model$estimator, embedding = FALSE)
  if (is.null(name)) name <- spec$name
  fitted <- model
  if (is.null(model$state)) {
    fitted <- fit(model, X)
    coords <- if (spec$embedding) attribute(fitted, "embedding_") else predict(fitted, X)
  } else {
    coords <- predict(fitted, X)
  }
  coords <- as.matrix(coords)
  dimnames(coords) <- list(colnames(x), paste0(spec$prefix, seq_len(ncol(coords))))
  # the loadings, one row per input column (gene, or component of `dimred`) and one column per component
  loadings <- function() {
    # components_ is components x input columns (one row per component, as in scikit-learn)
    r <- t(matrix(attribute(fitted, "components_"), nrow = ncol(coords)))
    dimnames(r) <- list(colnames(X), colnames(coords))
    r
  }
  if (identical(model$estimator, "PCA")) {
    # scater::calculatePCA (scater >= 1.20, R/calculatePCA.R): attr "varExplained" (each component's variance),
    # "percentVar" (its percent of the total variance: the core's explained_variance_ratio_ in percent) and
    # "rotation" (the loadings)
    attr(coords, "varExplained") <- as.vector(attribute(fitted, "explained_variance_"))
    attr(coords, "percentVar") <- 100 * as.vector(attribute(fitted, "explained_variance_ratio_"))
    attr(coords, "rotation") <- loadings()
  } else if (identical(model$estimator, "TruncatedSVD")) {
    attr(coords, "rotation") <- loadings()
  } else if (identical(model$estimator, "NMF")) {
    # scater::calculateNMF: the attribute "basis", the genes' loadings on each factor
    attr(coords, "basis") <- loadings()
  }
  SingleCellExperiment::`reducedDim<-`(x, name, value = coords)
}

# ---- 3. from counts --------------------------------------------------------------------------------------------

#' Normalize the counts of a SingleCellExperiment or SummarizedExperiment
#'
#' Total-count normalization (total_count_normalizer(), Scanpy's pp.normalize_total) of assay `assay` (default
#' "counts"), stored as assay `name` (default "normcounts"; NULL: not stored), then log1p_transformer() (Scanpy's
#' pp.log1p: the natural logarithm of 1 + x unless `log_base` is given) of the normalized values, stored as assay
#' `log_name` (default "logcounts"; NULL: not computed). `...` goes to total_count_normalizer().
sce_normalize <- function(x, assay = "counts", name = "normcounts", log_name = "logcounts", target_sum = NULL,
                          log_base = NULL, ...) {
  fn <- "sce_normalize"
  X <- .sce_input(fn, x, NULL, assay)
  norm <- fit_transform(total_count_normalizer(target_sum = target_sum, ...), X)
  if (!is.null(name)) x <- .sce_set_assay(x, name, norm)
  if (!is.null(log_name)) x <- .sce_set_assay(x, log_name, fit_transform(log1p_transformer(base = log_base), norm))
  x
}

# The per-gene statistics of each flavor, as Scanpy names them in adata.var (the Python anndata adapter's names:
# bindings/mojolearn/adapters/anndata.py, pp.highly_variable_genes), and the attribute that holds each.
.sce_hvg_stats <- list(
  seurat = c(means = "means_", dispersions = "dispersions_", dispersions_norm = "dispersions_norm_"),
  cell_ranger = c(means = "means_", dispersions = "dispersions_", dispersions_norm = "dispersions_norm_"),
  seurat_v3 = c(means = "means_", variances = "variances_", variances_norm = "variances_norm_",
                highly_variable_rank = "highly_variable_rank_"))

#' Mark the highly variable genes of a SingleCellExperiment or SummarizedExperiment
#'
#' Fits highly_variable_genes() (Scanpy's pp.highly_variable_genes) on assay `assay` (default "logcounts"; the
#' "seurat_v3" flavor expects raw counts: assay = "counts") and stores in rowData(x) one logical column `name`
#' (default "highly_variable") and the flavor's statistics under Scanpy's names: means, dispersions and
#' dispersions_norm ("seurat", "cell_ranger"); means, variances, variances_norm and highly_variable_rank
#' ("seurat_v3"). `batch`: a colData column naming each cell's batch, scored separately and combined as Scanpy's
#' batch_key. `...` goes to highly_variable_genes().
sce_variable_genes <- function(x, assay = "logcounts", name = "highly_variable", batch = NULL, ...) {
  fn <- "sce_variable_genes"
  model <- highly_variable_genes(...)
  X <- .sce_input(fn, x, NULL, assay)
  y <- NULL
  if (!is.null(batch)) {
    cd <- SummarizedExperiment::colData(x)
    if (!(batch %in% colnames(cd))) {
      stop(sprintf("%s(): colData(x) has no column '%s'", fn, batch), call. = FALSE)
    }
    y <- cd[[batch]]
  }
  fitted <- fit(model, X, y)
  # Which genes are kept: the fitted model's transform of one row holding each gene's position 1..d keeps the
  # positions of the selected genes (positions up to 2^24 are exact in the core's float32). The core's state holds
  # the mask itself (core/prep_member.mojo PREP_KIND_SC_HVG: highly_variable_ in ANCHOR_KIND) but its C attribute
  # table does not list it yet (core/schema/prep.json HighlyVariableGenes "attributes"); once it does, this is
  # attribute(fitted, "highly_variable_") and the probe goes.
  d <- ncol(X)
  kept <- predict(fitted, matrix(as.double(seq_len(d)), nrow = 1L))
  rd <- SummarizedExperiment::rowData(x)
  rd[[name]] <- seq_len(d) %in% as.vector(kept)
  stats <- .sce_hvg_stats[[model$params$flavor]]
  for (column in names(stats)) rd[[column]] <- as.vector(attribute(fitted, stats[[column]]))
  SummarizedExperiment::`rowData<-`(x, value = rd)
}
