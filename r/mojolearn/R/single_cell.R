# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# BIOCONDUCTOR GLUE (hand-written): a SingleCellExperiment in, the SAME experiment out with the results stored where
# Bioconductor tools read them. One entry, sce_run() (and the namespaces sce_pp / sce_tl / sce_gr), puts the
# experiment onto the core's SingleCellData, asks the core to RUN the step (adapters_single_cell$run: the core plans,
# reads, runs the estimator or function and writes every result into the container: src/formats/single_cell_exec.mojo)
# and packages back exactly what the core says it wrote.
# The four hand-written helpers sce_normalize / sce_variable_genes / sce_reduce / sce_cluster were deleted
# (Andrew, 2026-12-09, decided item 6; lane thin6-g2): each chose its own defaults, input, refusals and output slots in
# R. What they did is now: sce_pp$normalize_total(x) then sce_pp$log1p(x); sce_pp$highly_variable_genes(x, ...);
# sce_pp$pca(x, ...), sce_tl$umap(x), sce_tl$tsne(x); sce_pp$neighbors(x) then sce_tl$leiden(x) / sce_tl$louvain(x).
# A model of the package's own (k_means(), dbscan(), nmf(), ...) is fitted on a matrix taken from the experiment
# (SingleCellExperiment::reducedDim(x, "PCA")) with the package's generics.
#
# SingleCellExperiment and SummarizedExperiment are Suggests, not Imports: a default install downloads nothing for
# them, and sce_run() checks for them (requireNamespace) only when it is called.
#
# Device: nothing here names a device; the calls run on the core library's column (the CPU library by default, a GPU
# library when the package is installed against one: r/README.md).

# Is the package `pkg` installed? (one function, so that the tests can stand in for a missing package)
.sce_has <- function(pkg) requireNamespace(pkg, quietly = TRUE)

.sce_need <- function(fn, pkg) {
  if (!.sce_has(pkg)) {
    stop(sprintf("%s() needs the Bioconductor package '%s', which is not installed; install it with\n  BiocManager::install(\"%s\")",
                 fn, pkg, pkg), call. = FALSE)
  }
}

# x must be a SingleCellExperiment (container access: the plan's slots are its slots).
.sce_check <- function(fn, x) {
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
  invisible(NULL)
}

# ---- Scanpy's / Squidpy's functions on a SingleCellExperiment, run by the core ----------------------------------
#
# (lane w657, 2026-12-23, task L9 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md; Andrew: "every
# integration is implemented once in Mojo ... Only the handling of language-specific objects should remain
# language-specific".) OBJECT PACKAGING ONLY. The plan interpreter that was here (.sce_describe, .sce_meta_entry,
# .sce_slot_get, .sce_read, .sce_resolve, .sce_csr, .sce_pack, .sce_write, .sce_call: a second interpreter of the plan
# the Python front-end also interpreted, the two diverging: a missing category code, the function's lookup, the
# covariates' stacking) is deleted. sce_run() describes the experiment (.sce_describe: names and flags), asks the
# core's plan which elements the step reads (adapters_single_cell$single_cell_plan's `reads`: one call), lends exactly
# those onto a SingleCellData (.sce_lend_read: under AnnData's slot names, cells as rows, BORROWED: a dgCMatrix assay's
# own arrays, a dense assay's own values; lane w657a: the lane's first form copied EVERY assay, reducedDim and colPair
# on every step), calls the ONE core function adapters_single_cell$run with the description and the container word "sce" (the sce table of src/core/schema/adapters/single_cell_containers.json: the 'logcounts' assay is
# the matrix, reducedDims are named 'PCA', 'UMAP', ...; the refusals in this front-end's words) and packages back the
# entries the core answers (.sce_package): layers as assays (genes x cells), obsm as reducedDims, obsp as colPairs,
# obs as colData, var as rowData (varm as rowData matrix columns), uns as metadata.
#
#   sce_pp$pca(x, n_comps = 30)           Scanpy's pp.pca on the logcounts assay, reducedDim(x, "PCA") written
#   sce_tl$umap(x)                        tl.umap on the stored neighbors graph, reducedDim(x, "UMAP")
#   sce_run(x, "gr.spatial_neighbors")    any row by its Scanpy / Squidpy name
#
# Arguments are Scanpy's names; a value that is no JSON value (a matrix) is set in the container under
# uns '@object/<i>' and named {"@object": i}.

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

# What the experiment holds, under the sce table's slot names: names and flags only (the plan's `contents`). Lane
# w657a: restored from the interpreter (c40cf23e52 single_cell.R:83-117): the step must learn which elements it reads
# BEFORE anything is lent, so the experiment is described as it is (object access, the language's part) and only
# the elements the plan's `reads` names are lent.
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

# One element the step reads (the plan's `reads`, in the sce table's slot words) lent to the container under
# AnnData's slot names, BORROWED (`keep`: the R objects lent, held by sce_run until the step is packaged): an assay as
# a layer (cells as rows: a dgCMatrix's own three arrays, a dense assay as its values read as the cells x genes matrix
# they already are), a reducedDim as obsm, a colPair as obsp, a colData / rowData column as obs / var, the gene names
# (rowData, key '') as var's index.
.sce_lend_read <- function(scd, x, slot, key, keep) {
  if (slot == "assays") {
    .scd_matrix(scd, "layers", key, SummarizedExperiment::assay(x, key, withDimnames = FALSE), TRUE, keep)
  } else if (slot == "reducedDims") {
    .scd_matrix(scd, "obsm", key, SingleCellExperiment::reducedDim(x, key), FALSE, keep)
  } else if (slot == "colPairs") {
    g <- methods::as(SingleCellExperiment::colPair(x, key, asSparse = TRUE), "CsparseMatrix")
    .scd_matrix(scd, "obsp", key, g, FALSE, keep)
  } else if (slot == "rowData" && identical(key, "")) {
    .scd_column(scd, "var", "", rownames(x), keep)
  } else if (slot == "colData") {
    .scd_column(scd, "obs", key, SummarizedExperiment::colData(x)[[key]], keep)
  } else if (slot == "rowData") {
    .scd_column(scd, "var", key, SummarizedExperiment::rowData(x)[[key]], keep)
  } else {
    stop(sprintf("the single-cell plan names a read this front-end does not lend: %s[%s]", slot, key), call. = FALSE)
  }
}

# The entries the core wrote (adapters_single_cell$run's answer) put into the experiment where Bioconductor reads
# them; returns the experiment. Loops over the entries written.
.sce_package <- function(x, scd, written) {
  slots <- as.character(written$slots)
  keys <- as.character(written$keys)
  forms <- as.character(written$forms)
  for (i in seq_along(slots)) {  # over the entries the step wrote (a few)
    slot <- slots[[i]]
    key <- keys[[i]]
    if (identical(forms[[i]], "uns")) {
      meta <- S4Vectors::metadata(x)
      meta[[key]] <- .scd_r_uns(scd, key)
      S4Vectors::metadata(x) <- meta
      next
    }
    if (!identical(forms[[i]], "element")) next  # (a record array is a data.frame in R: nothing more to do)
    parts <- .scd_get(scd, slot, key, transpose = slot == "layers")  # (an assay is genes x cells)
    if (slot == "layers") {
      value <- .scd_r_matrix(parts)
      dimnames(value) <- dimnames(x)
      x <- SummarizedExperiment::`assay<-`(x, key, value = value)
    } else if (slot == "obsm") {
      value <- .scd_r_matrix(parts)
      rownames(value) <- colnames(x)
      x <- SingleCellExperiment::`reducedDim<-`(x, key, value = value)
    } else if (slot == "obsp") {
      x <- SingleCellExperiment::`colPair<-`(x, key, value = .scd_r_matrix(parts))
    } else if (slot == "obs") {
      cd <- SummarizedExperiment::colData(x)
      cd[[key]] <- .scd_r_column(parts)
      x <- SummarizedExperiment::`colData<-`(x, value = cd)
    } else if (slot %in% c("var", "varm")) {
      rd <- SummarizedExperiment::rowData(x)
      rd[[key]] <- if (slot == "varm") .scd_r_matrix(parts) else .scd_r_column(parts)
      SummarizedExperiment::rowData(x) <- rd
    } else {
      stop(sprintf("the core wrote a slot this front-end does not package: %s", slot), call. = FALSE)
    }
  }
  x
}

#' Run a Scanpy / Squidpy function on a SingleCellExperiment
#'
#' `fn` is the function's Scanpy or Squidpy name ("pp.normalize_total", "pp.pca", "pp.neighbors", "tl.umap",
#' "tl.leiden", "gr.spatial_neighbors", ...) and `...` its arguments by Scanpy's names. The core runs the step (its
#' defaults, inputs, refusals and outputs, the same run every language makes) and the experiment is returned with the
#' results where Bioconductor reads them: the logcounts assay (another by layer =), reducedDims ("PCA", "UMAP", ...),
#' colData, rowData, colPairs and metadata.
sce_run <- function(x, fn, ...) {
  .sce_check("sce_run", x)
  .sce_json()
  args <- list(...)
  objects <- list()
  encoded <- list()
  for (n in names(args)) {
    e <- .sce_encode(args[[n]], objects)
    objects <- e$objects
    encoded[n] <- list(e$value)
  }
  arguments <- as.character(jsonlite::toJSON(if (length(encoded)) encoded else structure(list(), names = character(0)),
                                             null = "null", na = "null", digits = NA, auto_unbox = FALSE))
  contents <- as.character(jsonlite::toJSON(.sce_describe(x), null = "null", digits = NA, auto_unbox = FALSE))
  plan <- adapters_single_cell$single_cell_plan(fn, arguments, contents, container = "sce")
  if (is.character(plan)) plan <- jsonlite::fromJSON(plan, simplifyVector = FALSE)
  scd <- single_cell_data()
  # the R objects lent (borrowed: copy = FALSE), held here until the step is packaged (R does not move a vector)
  keep <- new.env(parent = emptyenv())
  keep$items <- list()
  for (r in plan$reads) {  # over the elements the step reads (one to four)
    .sce_lend_read(scd, x, as.character(r[[1L]]), as.character(r[[2L]]), keep)
  }
  for (i in seq_along(objects)) {  # over the call's non-JSON values (a few)
    .scd_matrix(scd, "uns", paste0("@object/", i - 1L), objects[[i]], FALSE, keep)
  }
  written <- adapters_single_cell$run(fn, arguments, scd, container_type = "sce", contents = contents)
  x <- .sce_package(x, scd, written)
  force(keep)  # (the lent objects are alive to here: the container read them in place)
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

# ---- the native container (lane w630, task L7 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md) ----------
#
# OBJECT PACKAGING ONLY: a SingleCellExperiment put onto the core's AnnData-compatible SingleCellData
# (core/schema/single_cell_data.json) and back, under the container table's names (single_cell_containers.json "sce":
# assays -> layers, the 'logcounts' assay also X; reducedDims -> obsm; colPairs -> obsp; colData -> obs; rowData ->
# var; metadata -> uns). Cells are rows in the container: a dgCMatrix assay (genes x cells, CSC) is the cells x genes
# CSR matrix its three arrays already are; every matrix goes as R holds it, an assay marked the element's transpose
# (SingleCellData.set's `transpose`: the core reads it in place). R's lifetime rule: sce_as_single_cell_data keeps
# copy = TRUE (its container outlives the call); sce_run's step borrows (copy = FALSE) and holds every R object it lent
# until the step is packaged (.scd_set's `keep`).
# R'S CONVENTIONS ARE STATED, NEVER CONVERTED HERE (lane w711): a factor goes as its own integer codes with
# code_base = 1 (NA, below 1, the missing code), a character vector as itself (NA a missing value), and codes come back
# from 1 with NA. (Deleted: `.scd_text`, the paste / charToRaw / separator replacement of a text column; the codes minus
# one and their NA replacement; t() of a reducedDim and of every dense answer; the names "1", "2", ... made up for a
# frame without names, which the container leaves out and write_h5ad names as AnnData does.)
# Loops run over the experiment's assays, dimensions, columns and metadata entries, never over values.

# NA_integer_'s word, by which the core answers a missing code (R holds no other name for it: NA itself is no number)
.scd_na_code <- -2147483648

# One set. `keep` NULL: the container keeps its own copy (copy = TRUE: sce_as_single_cell_data, whose container
# outlives the call). `keep` an environment (sce_run's step): the arrays are BORROWED (copy = FALSE) and held in
# keep$items until the step is packaged. Lane w657a: R's glue hands the core R's own vector memory (a double or
# integer vector by pointer; any array the core must convert is made the container's own at the set, the
# `copied` rule of formats/single_cell_data.mojo), and R never moves a vector, so a vector sce_run holds stays where
# the container reads it.
.scd_set <- function(scd, slot, key, ..., keep = NULL) {
  if (is.null(keep)) return(set(scd, slot = slot, key = key, ..., copy = TRUE))
  keep$items[[length(keep$items) + 1L]] <- list(...)
  set(scd, slot = slot, key = key, ..., copy = FALSE)
}

.scd_matrix <- function(scd, slot, key, m, cells_by_columns, keep = NULL) {
  # an assay (cells by columns, genes by rows: cells_by_columns TRUE, the element's transpose) or a cells-by-rows matrix
  # (a reducedDim), as R holds it: a sparse one its three arrays, a dense one itself
  if (methods::is(m, "sparseMatrix")) {
    if (!inherits(m, "dgCMatrix")) {
      # (another class of the Matrix package, its own conversion; it was made dense)
      m <- methods::as(methods::as(methods::as(m, "dMatrix"), "generalMatrix"), "CsparseMatrix")
    }
    .scd_set(scd, slot, key, data = m@x, indices = m@i, indptr = m@p, kind = "csc_matrix", shape = dim(m),
             transpose = cells_by_columns, keep = keep)
  } else {
    .scd_set(scd, slot, key, data = as.matrix(m), transpose = cells_by_columns, keep = keep)
  }
}

.scd_column <- function(scd, slot, key, column, keep = NULL) {
  if (is.factor(column)) {
    .scd_set(scd, slot, key, data = .ml_codes(column), categories = levels(column), ordered = is.ordered(column),
             code_base = 1L, keep = keep)
  } else {
    .scd_set(scd, slot, key, data = .scd_plain(column), keep = keep)  # (a character vector: a text column)
  }
}

# A column as a plain vector (a run-length column decoded by its own method); a bit64::integer64 as it is: as.vector()
# drops its class, and its words would be read as doubles.
.scd_plain <- function(v) if (inherits(v, "integer64")) v else as.vector(v)

# A data frame (colData, rowData): its names, when it has any, as the index (key ""), then each column.
.scd_frame <- function(scd, slot, frame, names) {
  if (!is.null(names)) .scd_column(scd, slot, "", names)
  for (col in colnames(frame)) {  # over the frame's columns
    .scd_column(scd, slot, col, frame[[col]])
  }
}

# One metadata entry by its path.
.scd_uns <- function(scd, path, value) {
  if (is.list(value) && length(value) == 0L) {
    .scd_set(scd, "uns", path, data = raw(0), kind = "dict")  # an empty list: an empty dict
  } else if (is.list(value) && !is.null(names(value))) {
    for (k in names(value)) .scd_uns(scd, paste0(path, "/", k), value[[k]])  # over the entry's members
  } else if (is.character(value) && length(value) == 1L && !is.na(value)) {
    .scd_set(scd, "uns", path, data = value, kind = "string")
  } else if (is.atomic(value) && !is.character(value) && length(value) == 1L) {
    # one number or flag: a rank-0 array (R/model.R `.ml_vector_shape`'s mark; array(value, dim = integer(0)), which was
    # here, is an error in R, so an experiment with a numeric metadata entry could not be converted)
    .scd_set(scd, "uns", path, data = structure(value, mojolearn_rank = 0L))
  } else if (is.atomic(value)) {
    .scd_set(scd, "uns", path, data = value)
  }
}

#' A SingleCellExperiment as a Mojolearn SingleCellData
#'
#' Puts the experiment's assays, reducedDims, colPairs, colData, rowData and metadata onto the core's
#' AnnData-compatible container (cells as rows), under AnnData's slot names: assays as layers (the 'logcounts'
#' assay also as X), reducedDims as obsm, colPairs as obsp, colData as obs, rowData as var, metadata as uns.
#' @param x A SingleCellExperiment.
#' @return A SingleCellData.
sce_as_single_cell_data <- function(x) {
  .sce_check("sce_as_single_cell_data", x)
  scd <- single_cell_data()
  for (a in SummarizedExperiment::assayNames(x)) {  # over the assays
    m <- SummarizedExperiment::assay(x, a, withDimnames = FALSE)
    if (identical(a, "logcounts")) .scd_matrix(scd, "X", "", m, TRUE)
    .scd_matrix(scd, "layers", a, m, TRUE)
  }
  .scd_frame(scd, "obs", SummarizedExperiment::colData(x), colnames(x))
  .scd_frame(scd, "var", SummarizedExperiment::rowData(x), rownames(x))
  for (r in SingleCellExperiment::reducedDimNames(x)) {  # over the reduced dimensions
    .scd_matrix(scd, "obsm", r, SingleCellExperiment::reducedDim(x, r), FALSE)
  }
  if (exists("colPairNames", envir = asNamespace("SingleCellExperiment"))) {
    for (p in SingleCellExperiment::colPairNames(x)) {  # over the cell pairings (sparse graphs)
      g <- methods::as(SingleCellExperiment::colPair(x, p, asSparse = TRUE), "CsparseMatrix")
      .scd_matrix(scd, "obsp", p, g, FALSE)
    }
  }
  meta <- S4Vectors::metadata(x)
  if (length(meta) && !is.null(names(meta))) {
    for (k in names(meta)) .scd_uns(scd, k, meta[[k]])  # over the metadata entries
  }
  scd
}

# One element's parts in R's conventions, stated to the core: codes from 1 with NA a missing one, a matrix as its
# transpose (genes x cells) when `transpose`.
.scd_get <- function(scd, slot, key, transpose = FALSE) {
  get_model(scd, slot = slot, key = key, code_base = 1L, missing_code = .scd_na_code, transpose = transpose)
}

# A part of indices as the Matrix package takes it: R's integers as they came, an int64 one through R's own numbers of it.
.scd_index <- function(v, what) if (is.integer(v)) as.vector(v) else as.integer(.ml_whole(v, what))

# A matrix element's parts as R's object: a dgCMatrix of the Matrix package (its constructor takes a CSC matrix by its
# row indices and a CSR one by its column indices), else the matrix the glue made. (A one-dimensional element, an obsm
# column, is a matrix of one column.)
.scd_r_matrix <- function(parts) {
  if (parts$kind %in% c("csr_matrix", "csc_matrix")) {
    at <- .scd_index(parts$indices, "the matrix's indices")
    p <- .scd_index(parts$indptr, "the matrix's indptr")
    dims <- .scd_index(parts$shape, "the matrix's shape")
    x <- as.numeric(parts$data)
    if (identical(parts$kind, "csr_matrix")) {
      return(Matrix::sparseMatrix(j = at, p = p, x = x, dims = dims, index1 = FALSE))
    }
    return(Matrix::sparseMatrix(i = at, p = p, x = x, dims = dims, index1 = FALSE))
  }
  if (is.null(dim(parts$data))) as.matrix(parts$data) else parts$data
}

.scd_r_column <- function(parts) {
  if (identical(parts$kind, "categorical")) {
    # the core's codes ARE a factor's: from 1, NA missing
    return(structure(as.vector(parts$data), levels = as.character(parts$categories),
                     class = if (identical(as.integer(.ml_whole(parts$ordered, "ordered")), 1L)) c("ordered", "factor")
                             else "factor"))
  }
  column <- .scd_plain(parts$data)
  # a nullable column's missing values are R's NA, which each R type has its own of (they came back as the values stored
  # beneath the mask)
  if (startsWith(parts$kind, "nullable")) is.na(column) <- which(as.logical(parts$mask))
  column
}

# The uns entries under the top-level key `root` as R's nested list (a step's answer, .sce_package): dicts as named
# lists, scalars and vectors as they are, CSR matrices as sparse matrices, a table (a data frame in uns) as a
# data.frame of its columns. Loops over the container's uns paths.
.scd_r_uns <- function(scd, root) {
  out <- list()
  frames <- list()
  for (path in keys(scd, slot = "uns")) {  # over uns's paths, in order
    if (!identical(path, root) && !startsWith(path, paste0(root, "/"))) next
    parts <- .scd_get(scd, "uns", path)
    names <- strsplit(path, "/", fixed = TRUE)[[1L]]
    kind <- parts$kind
    value <- if (kind %in% c("dict", "dataframe")) {
      list()
    } else if (kind %in% c("csr_matrix", "csc_matrix")) {
      .scd_r_matrix(parts)
    } else {
      .scd_r_column(parts)
    }
    if (identical(kind, "dataframe")) frames[[path]] <- as.character(parts$categories)
    if (!(kind %in% c("dict", "dataframe")) || is.null(out[[names]])) out[[names]] <- value
  }
  for (path in rev(names(frames))) {  # over uns's tables, innermost first
    names <- strsplit(path, "/", fixed = TRUE)[[1L]]
    members <- out[[names]]
    out[[names]] <- as.data.frame(members[frames[[path]]], check.names = FALSE, stringsAsFactors = FALSE)
  }
  out[[root]]
}

.scd_r_frame <- function(scd, slot) {
  keys <- keys(scd, slot = slot)
  cols <- setdiff(keys, "")
  frame <- S4Vectors::DataFrame(lapply(stats::setNames(cols, cols),
                                       function(k) .scd_r_column(.scd_get(scd, slot, k))), check.names = FALSE)
  names <- if ("" %in% keys) as.character(.scd_get(scd, slot, "")$data) else NULL
  list(frame = frame, names = names)
}

#' A Mojolearn SingleCellData as a SingleCellExperiment
#'
#' The inverse of sce_as_single_cell_data(): layers as assays (genes x cells), obsm as reducedDims, obs as colData,
#' var as rowData, uns's scalars and strings as metadata.
#' @param scd A SingleCellData (from adapters_h5ad$read_h5ad or sce_as_single_cell_data).
#' @return A SingleCellExperiment.
sce_from_single_cell_data <- function(scd) {
  .sce_need("sce_from_single_cell_data", "SingleCellExperiment")
  assays <- list()
  for (k in keys(scd, slot = "layers")) {  # over layers
    assays[[k]] <- .scd_r_matrix(.scd_get(scd, "layers", k, transpose = TRUE))
  }
  if ("" %in% keys(scd, slot = "X") && is.null(assays[["logcounts"]])) {
    assays[["X"]] <- .scd_r_matrix(.scd_get(scd, "X", "", transpose = TRUE))
  }
  obs <- .scd_r_frame(scd, "obs")
  var <- .scd_r_frame(scd, "var")
  reduced <- list()
  for (k in keys(scd, slot = "obsm")) reduced[[k]] <- .scd_r_matrix(.scd_get(scd, "obsm", k))  # over obsm
  meta <- list()
  for (path in keys(scd, slot = "uns")) {  # over uns's paths
    parts <- .scd_get(scd, "uns", path)
    if (parts$kind %in% c("string", "string-array", "numeric-scalar", "array")) {
      meta[[path]] <- if (parts$kind %in% c("string", "string-array")) as.character(parts$data) else .scd_plain(parts$data)
    }
  }
  x <- SingleCellExperiment::SingleCellExperiment(assays = assays, colData = obs$frame, rowData = var$frame,
                                                  reducedDims = reduced, metadata = meta)
  if (!is.null(obs$names)) colnames(x) <- obs$names
  if (!is.null(var$names)) rownames(x) <- var$names
  x
}
