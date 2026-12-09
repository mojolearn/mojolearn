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

# The largest assay (genes x cells values) the core makes dense for a method that takes dense X only (the default,
# 5e7 values, is about 0.4 GB).
.sce_densify_limit <- function() getOption("mojolearn.densify_limit", 5e7)

# An assay (genes x cells) as the package's samples x features matrix (cells x genes), dimnames carried. A base R
# matrix is transposed once. A sparse Matrix assay stays sparse (its transpose, Matrix's t()) and is tagged
# "mojolearn_densify": ABI 14 (row 34; lane adapters2) the CORE makes it dense for a method that takes dense X only,
# up to .sce_densify_limit() values, and refuses a larger one in its words (MOJOLEARN_SPARSE_DENSIFY, the glue's
# ml_sparse); R makes no dense copy. Anything else (a DelayedArray, ...) is made a Matrix sparse matrix first.
.sce_cells_by_genes <- function(fn, a, assay) {
  if (is.matrix(a)) return(t(a))
  if (!methods::is(a, "sparseMatrix")) a <- methods::as(a, "CsparseMatrix")
  out <- Matrix::t(a)
  attr(out, "mojolearn_densify") <- as.double(.sce_densify_limit())
  out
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
    # components_ is a components x input columns matrix (one row per component, as in scikit-learn)
    r <- t(attribute(fitted, "components_"))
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

# The rowData columns Scanpy writes for each flavor (adata.var; the Python anndata adapter's names:
# bindings/mojolearn/adapters/anndata.py, pp.highly_variable_genes), and the core attribute that holds each. This is
# the framework's column naming only: the core serves each attribute for its flavors and refuses it for the others
# (core/schema/prep.json "when_word").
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
  # every value below is the core's fitted attribute, one per gene in the assay's row order (rowData's order);
  # as.logical() of the core's 0 / 1 mask is the conversion to R's flag column
  rd <- SummarizedExperiment::rowData(x)
  rd[[name]] <- as.logical(attribute(fitted, "highly_variable_"))
  # (the flavor as the core holds it: a value not given is the core's default, never sent from R; adapters-cost r2)
  stats <- .sce_hvg_stats[[.ml_param_value(.Call(C_ml_get_param, fitted$state, "flavor"), "flavor", fitted$params)]]
  for (column in names(stats)) rd[[column]] <- as.vector(attribute(fitted, stats[[column]]))
  # Scanpy's highly_variable_nbatches: only when the core gives it (several batches, or 'seurat_v3')
  nbatches <- attribute(fitted, "highly_variable_nbatches_")
  if (length(nbatches) > 0L) rd[["highly_variable_nbatches"]] <- as.vector(nbatches)
  SummarizedExperiment::`rowData<-`(x, value = rd)
}

# ---- 4. the single-cell plan: Scanpy's / Squidpy's functions on a SingleCellExperiment -------------------------------
#
# (audit of lane extras-into-core, 2026-12-09, section H: logic that more than one language's front-end needs is core.)
# The SAME core plan the Python AnnData / MuData front-end asks (adapters_single_cell$single_cell_plan, the C function
# adapters.single_cell.single_cell_plan; src/formats/single_cell_plan.mojo), with the container word "sce": every
# default, inherited neighbors value, input choice, refusal (in this front-end's words: the sce table of
# src/core/schema/adapters/single_cell_containers.json), output slot and key is the plan's. This code only DESCRIBES
# the experiment (slot names and flags, no data), makes the READS the plan names, makes the ONE call it names, and
# WRITES each result where it says. What is true only of a SingleCellExperiment stays here as container access:
# assays are genes x cells (transposed once in and once out), colData factors are codes plus levels, colPairs are
# sparse matrices, metadata is a nested list.
#
#   sce_pp$pca(x, n_comps = 30)           Scanpy's pp.pca on the logcounts assay, reducedDim(x, "PCA") written
#   sce_tl$umap(x)                        tl.umap on the stored neighbors graph, reducedDim(x, "UMAP")
#   sce_run(x, "gr.spatial_neighbors")    any row by its Scanpy / Squidpy name
#
# Arguments are Scanpy's names; a value that is no JSON value (a matrix, a model) is passed through untouched.

.sce_json <- function() {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("the single-cell front-end needs the package 'jsonlite', which is not installed; install it with\n  install.packages(\"jsonlite\")", call. = FALSE)
  }
  invisible(NULL)
}

# An argument as JSON (a scalar or a vector of scalars as it is; anything else the marker {"@object": i}, the object
# kept in `objects`). Returns list(value, objects).
.sce_encode <- function(value, objects) {
  if (is.null(value)) return(list(value = NULL, objects = objects))
  if (is.atomic(value) && is.null(dim(value)) && !is.raw(value) && !inherits(value, "integer64")) {
    v <- if (is.factor(value)) as.character(value) else value
    return(list(value = if (length(v) == 1L) jsonlite::unbox(v) else v, objects = objects))
  }
  objects[[length(objects) + 1L]] <- value
  list(value = list(`@object` = jsonlite::unbox(length(objects) - 1L),
                    sparse = jsonlite::unbox(methods::is(value, "sparseMatrix"))), objects = objects)
}

# The scalar members of a metadata entry and of its list members (keys and values only, no data).
.sce_meta_entry <- function(entry) {
  out <- list()
  for (k in names(entry)) {
    m <- entry[[k]]
    if (is.atomic(m) && length(m) == 1L) {
      out[[k]] <- jsonlite::unbox(m)
    } else if (is.list(m) && !is.null(names(m))) {
      inner <- list()
      for (j in names(m)) if (is.atomic(m[[j]]) && length(m[[j]]) == 1L) inner[[j]] <- jsonlite::unbox(m[[j]])
      out[[k]] <- if (length(inner)) inner else structure(list(), names = character(0))
    }
  }
  if (length(out)) out else structure(list(), names = character(0))
}

# What the experiment holds, under the sce table's slot names: names and flags only.
.sce_describe <- function(x) {
  cd <- SummarizedExperiment::colData(x)
  pairs <- if (exists("colPairNames", envir = asNamespace("SingleCellExperiment"))) {
    SingleCellExperiment::colPairNames(x)
  } else character(0)
  meta <- S4Vectors::metadata(x)
  empty <- structure(list(), names = character(0))
  list(reducedDims = I(SingleCellExperiment::reducedDimNames(x)),
       # every colPair is a sparse graph (SelfHits, read with asSparse = TRUE)
       colPairs = if (length(pairs)) lapply(stats::setNames(as.list(rep(TRUE, length(pairs))), pairs), jsonlite::unbox)
                  else empty,
       colData = if (ncol(cd)) lapply(stats::setNames(as.list(colnames(cd)), colnames(cd)),
                                      function(c) jsonlite::unbox(is.factor(cd[[c]]))) else empty,
       rowData = I(colnames(SummarizedExperiment::rowData(x))),
       assays = I(SummarizedExperiment::assayNames(x)),
       metadata = if (length(meta) && !is.null(names(meta))) {
         lapply(meta, function(v) if (is.list(v) && !is.null(names(v))) .sce_meta_entry(v) else jsonlite::unbox(TRUE))
       } else empty)
}

# slot[key] of the experiment, cells first (container access).
.sce_slot_get <- function(x, slot, key) {
  switch(slot,
         assays = Matrix::t(SummarizedExperiment::assay(x, key, withDimnames = TRUE)),
         reducedDims = SingleCellExperiment::reducedDim(x, key),
         colPairs = SingleCellExperiment::colPair(x, key, asSparse = TRUE),
         colData = SummarizedExperiment::colData(x)[[key]],
         rowData = SummarizedExperiment::rowData(x)[[key]],
         metadata = S4Vectors::metadata(x)[[key]],
         stop(sprintf("the single-cell plan names a slot this front-end does not know: %s", slot), call. = FALSE))
}

# One READ the plan names (src/formats/single_cell_plan.mojo, THE PLAN).
.sce_read <- function(x, op, objects) {
  kind <- op[["@read"]]
  if (kind %in% c("matrix", "embedding", "graph")) return(.sce_slot_get(x, op$slot, op$key))
  if (kind == "rep") {
    rep <- .sce_slot_get(x, op$slot, op$key)
    return(if (is.null(op$columns)) rep else rep[, seq_len(op$columns), drop = FALSE])
  }
  if (kind == "structure") {
    g <- methods::as(.sce_resolve(x, op$graph, objects), "CsparseMatrix")
    return(list(g@p, g@i, nrow(g)))  # every edge weighs 1 (a symmetric graph: its columns are its rows)
  }
  if (kind == "codes") return(as.integer(.sce_slot_get(x, op$slot, op$key)) - 1L)  # a factor's codes from 0
  if (kind == "columns") {
    cd <- SummarizedExperiment::colData(x)
    return(as.matrix(as.data.frame(cd[, unlist(op$keys), drop = FALSE])))
  }
  if (kind == "positions") {
    index <- if (identical(op[["in"]], "features")) rownames(x) else levels(.sce_slot_get(x, op[["in"]]$slot, op[["in"]]$categories))
    mask <- if (is.null(op$mask)) NULL else as.raw(as.logical(.sce_slot_get(x, op$mask$slot, op$mask$key)))
    names <- if (is.null(op$names)) NULL else vapply(op$names, as.character, character(1))
    at <- adapters_single_cell$name_positions(as.character(index), names = names, mask = mask, missing_text = op$text)
    at <- as.integer(at)
    return(if (isTRUE(op$one)) at[[1L]] else at)
  }
  stop(sprintf("the single-cell plan names a read this front-end does not know: %s", kind), call. = FALSE)
}

# A plan value as the call's value: a READ made, an @object marker as the caller's object, a JSON value as it is.
.sce_resolve <- function(x, value, objects) {
  if (is.list(value)) {
    if (!is.null(value[["@object"]])) return(objects[[value[["@object"]] + 1L]])
    if (!is.null(value[["@read"]])) return(.sce_read(x, value, objects))
    return(lapply(value, function(v) .sce_resolve(x, v, objects)))
  }
  value
}

# A CSR record answered by the core (a sparse Matrix already, or indptr / indices / data / shape) as a sparse matrix.
.sce_csr <- function(rec, shape = NULL) {
  if (methods::is(rec, "sparseMatrix")) return(rec)
  if (is.null(shape)) shape <- rec$shape
  t(Matrix::sparseMatrix(i = rec$indices, p = rec$indptr, x = as.double(rec$data), dims = rev(as.integer(shape)),
                         index1 = FALSE))
}

# One output's value: the plan's JSON answer, or the result in the container SingleCellExperiment stores.
.sce_pack <- function(x, pack, model, result, objects) {
  kind <- pack$kind
  what <- pack$what
  switch(kind,
         json = .sce_resolve(x, pack$value, objects),
         result = result,
         attr = attribute(model, what),
         `attr?` = tryCatch(attribute(model, what), error = function(e) NULL),
         attr_T = t(attribute(model, what)),
         mask = as.logical(attribute(model, what)),
         label_values = factor(as.vector(attribute(model, "labels_"))),
         labels = {
           n <- as.integer(attribute(model, "n_communities_"))
           factor(as.character(as.vector(attribute(model, "labels_"))), levels = as.character(seq_len(n) - 1L))
         },
         csr_item = .sce_csr(result[[what]], c(ncol(x), ncol(x))),
         csr_result = .sce_csr(result),
         csr_attr = .sce_csr(attribute(model, what)),
         csr_result_item = .sce_csr(result[[what]]),
         result_item = result[[what]],
         dict_result = result,
         attrs = stats::setNames(lapply(what, function(p) attribute(model, p[[2L]])), vapply(what, `[[`, character(1), 1L)),
         rank_genes = c(list(params = pack$params), result),
         ripley_frames = result,
         autocorr_frame = {
           keep <- setdiff(names(result), pack$drop)
           for (p in unlist(pack$drop_prefixes)) keep <- keep[!startsWith(keep, p)]
           out <- as.data.frame(result[keep])
           rownames(out) <- rownames(x)[as.integer(result$genes) + 1L]
           out
         },
         stop(sprintf("the single-cell plan names a pack this front-end does not know: %s", kind), call. = FALSE))
}

# One output written where the plan says (a metadata path's first part reset when the plan says so).
.sce_write <- function(x, output, item) {
  if (is.null(item)) return(x)
  slot <- output$slot
  key <- output$key
  if (slot == "assays") {
    value <- t(as.matrix(item))
    dimnames(value) <- dimnames(x)
    return(SummarizedExperiment::`assay<-`(x, key, value = value))
  }
  if (slot == "reducedDims") {
    item <- as.matrix(item)
    rownames(item) <- colnames(x)
    return(SingleCellExperiment::`reducedDim<-`(x, key, value = item))
  }
  if (slot == "colPairs") return(SingleCellExperiment::`colPair<-`(x, key, value = item))
  if (slot == "colData") {
    cd <- SummarizedExperiment::colData(x)
    cd[[key]] <- item
    return(SummarizedExperiment::`colData<-`(x, value = cd))
  }
  if (slot == "rowData") {
    rd <- SummarizedExperiment::rowData(x)
    rd[[key]] <- item
    return(SummarizedExperiment::`rowData<-`(x, value = rd))
  }
  if (slot == "metadata") {
    meta <- S4Vectors::metadata(x)
    path <- unlist(output$path)
    if (isTRUE(output$reset)) meta[[path[[1L]]]] <- list()
    meta[[path]] <- item  # a nested list path (R's [[ with a vector of names)
    S4Vectors::metadata(x) <- meta
    return(x)
  }
  stop(sprintf("the single-cell plan names a slot this front-end does not know: %s", slot), call. = FALSE)
}

# The public function `api` (a class or a function by its path) and ONE call of it (or its method).
.sce_call <- function(plan, inputs, keywords, extra) {
  api <- plan$api
  if (!is.null(.ml_spec(api))) {
    model <- .ml_model(api, keywords)
    X <- if (length(inputs) >= 1L) inputs[[1L]] else NULL
    y <- if (length(inputs) >= 2L) inputs[[2L]] else NULL
    fitted <- do.call(.ml_fit, c(list(model, plan$method, X, y, NULL), extra))
    return(list(model = fitted$model, result = if (identical(plan$method, "fit")) fitted$model else fitted$output))
  }
  path <- if (!is.null(.ml_fn_spec(api))) api else {
    found <- names(.ml_functions)[endsWith(names(.ml_functions), paste0(".", api))]
    if (length(found) != 1L) stop(sprintf("no public function %s", api), call. = FALSE)
    found
  }
  arrays_named <- .ml_fn_spec(path)$arrays
  arrays <- list()
  for (k in seq_along(inputs)) arrays[[arrays_named[[k]]]] <- inputs[[k]]
  values <- list()
  for (n in names(c(keywords, extra))) {
    v <- c(keywords, extra)[[n]]
    if (n %in% arrays_named) arrays[[n]] <- v else values[[n]] <- v
  }
  list(model = NULL, result = .ml_function_outputs(path, arrays, values, list()))
}

#' Run a Scanpy / Squidpy function on a SingleCellExperiment
#'
#' `fn` is the function's Scanpy or Squidpy name ("pp.normalize_total", "pp.pca", "pp.neighbors", "tl.umap",
#' "tl.leiden", "gr.spatial_neighbors", ...) and `...` its arguments by Scanpy's names. The core plans the call (its
#' defaults, inputs, refusals and outputs, the same plan the Python AnnData front-end follows) and the experiment is
#' returned with the results where Bioconductor reads them: the logcounts assay (another by layer =), reducedDims
#' ("PCA", "UMAP", ...), colData, rowData, colPairs and metadata.
sce_run <- function(x, fn, ...) {
  .sce_check("sce_run", x, sce = TRUE)
  .sce_json()
  args <- list(...)
  objects <- list()
  encoded <- list()
  for (n in names(args)) {
    e <- .sce_encode(args[[n]], objects)
    objects <- e$objects
    encoded[n] <- list(e$value)
  }
  arguments <- jsonlite::toJSON(if (length(encoded)) encoded else structure(list(), names = character(0)),
                                null = "null", na = "null", digits = NA, auto_unbox = FALSE)
  contents <- jsonlite::toJSON(.sce_describe(x), null = "null", digits = NA, auto_unbox = FALSE)
  plan <- adapters_single_cell$single_cell_plan(fn, as.character(arguments), as.character(contents), container = "sce")
  if (is.character(plan)) plan <- jsonlite::fromJSON(plan, simplifyVector = FALSE)
  keywords <- .sce_resolve(x, plan$keywords, objects)
  extra <- .sce_resolve(x, plan$extra, objects)
  inputs <- .sce_resolve(x, plan$inputs, objects)
  called <- .sce_call(plan, inputs, keywords, extra)
  for (output in plan$outputs) {
    x <- .sce_write(x, output, .sce_pack(x, output$pack, called$model, called$result, objects))
  }
  x
}

# sce_pp$<name>(x, ...), sce_tl$<name>(x, ...), sce_gr$<name>(x, ...): sce_run(x, "<ns>.<name>", ...); the core
# refuses a name it does not offer.
.sce_namespace <- function(ns) structure(list(ns = ns), class = "mojolearn_sce_namespace")

#' @export
`$.mojolearn_sce_namespace` <- function(x, name) {
  ns <- .subset2(x, "ns")
  function(sce, ...) sce_run(sce, paste0(ns, ".", name), ...)
}

#' Scanpy's preprocessing functions on a SingleCellExperiment (sce_pp$pca(x), sce_pp$neighbors(x), ...)
sce_pp <- .sce_namespace("pp")
#' Scanpy's tools on a SingleCellExperiment (sce_tl$umap(x), sce_tl$leiden(x), ...)
sce_tl <- .sce_namespace("tl")
#' Squidpy's graph functions on a SingleCellExperiment (sce_gr$spatial_neighbors(x), ...)
sce_gr <- .sce_namespace("gr")
