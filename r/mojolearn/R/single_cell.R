# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# BIOCONDUCTOR GLUE (hand-written): a SingleCellExperiment in, the SAME experiment out with the results stored where
# Bioconductor tools read them. One entry, sce_run() (and the namespaces sce_pp / sce_tl / sce_gr), asks the core's
# container-neutral single-cell plan (section below) what to read, which ONE call to make and where to write.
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

# ---- the single-cell plan: Scanpy's / Squidpy's functions on a SingleCellExperiment -------------------------------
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
    names <- if (is.null(op$names)) NULL else vapply(op$names, as.character, character(1))
    if (identical(op[["in"]], "features")) {
      # the genes' positions, from 1 as R counts (the core gives name_positions' answer in R's index base and takes
      # spatial_autocorr's genes from it: nothing is added or subtracted here)
      # (the column as R's logical, lent as it is: the core takes a boolean mask and makes R's 4-byte logical one-byte
      # bools once, an NA refused in words; lane w603: was as.raw here, which turned an NA into 00 with a warning)
      mask <- if (is.null(op$mask)) NULL else as.logical(.sce_slot_get(x, op$mask$slot, op$mask$key))
      at <- adapters_single_cell$name_positions(as.character(rownames(x)), names = names, mask = mask,
                                                missing_text = op$text)
    } else {
      # a factor's level names as their codes (category_codes: values from 0 in every language, as the plan's
      # rank_genes_groups groups / reference take them)
      levels_of <- levels(.sce_slot_get(x, op[["in"]]$slot, op[["in"]]$categories))
      at <- adapters_single_cell$category_codes(as.character(levels_of), names = names, missing_text = op$text)
    }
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
  if (is.null(names(rec))) {
    # (a CSR container attribute, `csr_attr`: R/model.R `.ml_csr` answers it as the unnamed list (indptr, indices, data)
    # with no shape; every such attribute is square by its schema's csr_shape (PAGA's n_groups_ x n_groups_,
    # PhenoGraph's rows x rows), its rows the indptr's length - 1. Was: rec$indices of the unnamed list, NULL)
    rec <- list(indptr = rec[[1L]], indices = rec[[2L]], data = rec[[3L]])
    if (is.null(shape)) shape <- rep(length(rec$indptr) - 1L, 2L)
  }
  if (is.null(shape)) shape <- rec$shape
  # (indices are R integers (a position, core/schema/int_ranges/int_ranges.json "r_int32"); indptr and shape are int64
  # answers, a bit64::integer64 or their decimal texts: R's numbers of each, `.ml_whole`, never an integer64's double
  # bytes handed to Matrix)
  # (Matrix::t: base R's t has no method for a sparse matrix unless Matrix is attached)
  Matrix::t(Matrix::sparseMatrix(i = .ml_whole(rec$indices, "the CSR indices"), p = .ml_whole(rec$indptr, "the CSR indptr"),
                         x = as.double(rec$data), dims = rev(as.integer(.ml_whole(shape, "the CSR shape"))),
                         index1 = FALSE))
}

# One output's value: the plan's JSON answer, or the result in the container SingleCellExperiment stores.
.sce_pack <- function(x, pack, model, result, objects) {
  kind <- pack$kind
  what <- pack$what
  switch(kind,
         json = .sce_resolve(x, pack$value, objects),
         # (lane w603a: a CSR record answered for a sparse X (its indptr / indices / data / shape fields) is the sparse
         # matrix, as the Python front-end's `_pack` "result" wraps one; was written into the slot as the bare list)
         result = if (is.list(result) && !is.null(result$indptr) && !is.null(result$indices)) .sce_csr(result) else result,
         attr = attribute(model, what),
         # an optional statistic the fit did not make: absent, or answered EMPTY by the core ("empty when there is
         # none"): nothing is written, as the Python front-end does (lane w603: R wrote the empty vector into rowData,
         # whose length differs from the features')
         `attr?` = {
           item <- tryCatch(attribute(model, what), error = function(e) NULL)
           if (is.null(item) || length(item) == 0L) NULL else item
         },
         attr_T = t(attribute(model, what)),
         mask = as.logical(attribute(model, what)),
         # (labels_ and n_communities_ are int64 answers, a bit64::integer64 or their decimal texts: R's numbers of
         # them, `.ml_whole`, as R integers so a level reads "100000", never "1e+05")
         label_values = factor(as.integer(.ml_whole(attribute(model, "labels_"), "labels_"))),
         labels = {
           n <- as.integer(.ml_whole(attribute(model, "n_communities_"), "n_communities_"))
           factor(as.character(as.integer(.ml_whole(attribute(model, "labels_"), "labels_"))),
                  levels = as.character(seq_len(n) - 1L))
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
           # the frame's columns are the plan's, in its order (the core selects them; lane w603: was the result's names
           # filtered here by the plan's drop list and prefixes, as Python's front-end did too)
           keep <- intersect(unlist(pack$columns), names(result))
           out <- as.data.frame(result[keep])
           # (spatial_autocorr's genes are positions the core answers in R's index base, from 1: they index rownames
           # as they are. Was `+ 1L` here, when the core answered them from 0)
           rownames(out) <- rownames(x)[as.integer(.ml_whole(result$genes, "genes"))]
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
    # (lane w603a: a sparse answer (a Matrix sparse matrix, as .ml_fit answers a sparse X's transform) stays sparse,
    # cells x genes turned genes x cells, as the Python front-end writes a sparse X as it came; was t(as.matrix(item)),
    # which made every sparse assay dense)
    value <- if (methods::is(item, "sparseMatrix")) Matrix::t(item) else t(as.matrix(item))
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

# ---- the native container (lane w630, task L7 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md) ----------
#
# OBJECT PACKAGING ONLY: a SingleCellExperiment put onto the core's AnnData-compatible SingleCellData
# (core/schema/single_cell_data.json) and back, under the container table's names (single_cell_containers.json "sce":
# assays -> layers, the 'logcounts' assay also X; reducedDims -> obsm; colPairs -> obsp; colData -> obs; rowData ->
# var; metadata -> uns). Cells are rows in the container: a dgCMatrix assay (genes x cells, CSC) is the cells x genes
# CSR matrix its three arrays already are, passed as they are; a dense assay goes as its cells x genes transpose and a
# reducedDim (cells x k) as it is, each described column-major by the glue and laid out in C order once by the core.
# R's lifetime rule (the set's docs): R keeps the default copy = TRUE (the glue lends an R vector for one call only,
# so the core keeps its own copy). A factor's codes are 0-based in the container (-1 a missing value): R's codes minus one.
# Loops run over the experiment's assays, dimensions, columns and metadata entries, never over values.
#
# (Held for task L9, with its reason: sce_run's plan still reads `.sce_describe(x)` (:99); packaging the whole
# experiment onto a container on every call would copy every assay on every call (R's copy = TRUE), a cost the call
# did not have (AGENTS.md "Care"); L9 builds the container once per run and reads the call's inputs from it, so the
# core's describe_model(container = "sce") replaces .sce_describe there with no added work.)

.scd_text <- function(values) {
  # a text column as the container takes it (uint8): each value followed by one NUL byte. R strings hold no NUL, so
  # the values are joined by byte 1 (one paste) and the separators made NUL in the raw vector (one vectorized
  # replacement); a value that itself holds byte 1 is refused by the core's count of the values
  values <- as.character(values)
  if (!length(values)) return(raw(0))
  bytes <- charToRaw(enc2utf8(paste0(paste(values, collapse = "\001"), "\001")))
  bytes[bytes == as.raw(1L)] <- as.raw(0L)
  bytes
}

.scd_set <- function(scd, slot, key, ...) set(scd, slot = slot, key = key, ..., copy = TRUE)

.scd_matrix <- function(scd, slot, key, m, cells_by_columns) {
  # an assay (cells by columns, genes by rows: cells_by_columns TRUE) or a cells-by-rows matrix (a reducedDim)
  if (inherits(m, "dgCMatrix")) {
    if (cells_by_columns) {
      .scd_set(scd, slot, key, data = m@x, indices = m@i, indptr = m@p, kind = "csr_matrix",
               shape = c(ncol(m), nrow(m)))
    } else {
      .scd_set(scd, slot, key, data = m@x, indices = m@i, indptr = m@p, kind = "csc_matrix",
               shape = c(nrow(m), ncol(m)))
    }
  } else {
    # (audit lane w630a: R's glue describes a matrix as R holds it, column-major, and the core lays it out in C order
    # once at the set; an assay (genes x cells) goes as its cells x genes transpose, a reducedDim (cells x k) as it
    # is. Was the other way round, for a glue that describes no layout: the container refused every R matrix.)
    m <- as.matrix(m)
    .scd_set(scd, slot, key, data = if (cells_by_columns) t(m) else m)
  }
}

.scd_column <- function(scd, slot, key, column) {
  if (is.factor(column)) {
    codes <- as.integer(column) - 1L
    codes[is.na(codes)] <- -1L
    .scd_set(scd, slot, key, data = codes, categories = .scd_text(levels(column)), ordered = is.ordered(column))
  } else if (is.character(column)) {
    .scd_set(scd, slot, key, data = .scd_text(column), kind = "string-array")
  } else {
    .scd_set(scd, slot, key, data = as.vector(column))
  }
}

.scd_frame <- function(scd, slot, frame, names) {
  .scd_column(scd, slot, "", if (is.null(names)) as.character(seq_len(nrow(frame))) else names)
  for (col in colnames(frame)) .scd_column(scd, slot, col, frame[[col]])  # over the frame's columns
}

.scd_uns <- function(scd, path, value) {
  if (is.list(value) && !is.null(names(value))) {
    for (k in names(value)) .scd_uns(scd, paste0(path, "/", k), value[[k]])  # over the entry's members
  } else if (is.character(value) && length(value) == 1L) {
    .scd_set(scd, "uns", path, data = .scd_text(value), kind = "string")
  } else if (is.character(value)) {
    .scd_set(scd, "uns", path, data = .scd_text(value), kind = "string-array")
  } else if (is.atomic(value) && length(value) == 1L) {
    .scd_set(scd, "uns", path, data = array(value, dim = integer(0)))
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

.scd_get <- function(scd, slot, key) get_model(scd, slot = slot, key = key)

.scd_r_matrix <- function(parts, cells_by_columns) {
  # an element as R holds it: a dgCMatrix (genes x cells for an assay) or a dense matrix
  shape <- as.integer(parts$shape)
  if (parts$kind %in% c("csr_matrix", "csc_matrix")) {
    csr <- identical(parts$kind, "csr_matrix")
    if (cells_by_columns && csr) {
      return(Matrix::sparseMatrix(i = as.integer(parts$indices), p = as.integer(parts$indptr), x = as.numeric(parts$data),
                                  dims = rev(shape), index1 = FALSE))
    }
    m <- Matrix::sparseMatrix(i = as.integer(parts$indices), p = as.integer(parts$indptr), x = as.numeric(parts$data),
                              dims = if (csr) rev(shape) else shape, index1 = FALSE)
    return(if (csr) Matrix::t(m) else m)
  }
  # (audit lane w630a: a rank-2 part arrives as an R matrix of its (rows, cols), the glue writing it column-major as
  # every RESULT field; refilled byrow it was scrambled. A part without a dim, a vector, is laid out from its shape.)
  m <- parts$data
  if (is.null(dim(m))) {
    m <- matrix(m, nrow = shape[1], ncol = if (length(shape) > 1) prod(shape[-1]) else 1L, byrow = TRUE)
  }
  if (cells_by_columns) t(m) else m
}

.scd_r_column <- function(parts) {
  if (identical(parts$kind, "categorical")) {
    codes <- as.integer(parts$data)
    codes[codes < 0L] <- NA_integer_
    return(factor(as.character(parts$categories)[codes + 1L], levels = as.character(parts$categories),
                  ordered = isTRUE(as.integer(parts$ordered) == 1L)))
  }
  if (parts$kind %in% c("string-array", "string")) return(as.character(parts$data))
  as.vector(parts$data)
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
  for (k in keys(scd, slot = "layers")) assays[[k]] <- .scd_r_matrix(.scd_get(scd, "layers", k), TRUE)  # over layers
  if ("" %in% keys(scd, slot = "X") && is.null(assays[["logcounts"]])) {
    assays[["X"]] <- .scd_r_matrix(.scd_get(scd, "X", ""), TRUE)
  }
  obs <- .scd_r_frame(scd, "obs")
  var <- .scd_r_frame(scd, "var")
  reduced <- list()
  for (k in keys(scd, slot = "obsm")) reduced[[k]] <- .scd_r_matrix(.scd_get(scd, "obsm", k), FALSE)  # over obsm
  meta <- list()
  for (path in keys(scd, slot = "uns")) {  # over uns's paths
    parts <- .scd_get(scd, "uns", path)
    if (parts$kind %in% c("string", "string-array", "numeric-scalar", "array")) {
      meta[[path]] <- if (parts$kind %in% c("string", "string-array")) as.character(parts$data) else as.vector(parts$data)
    }
  }
  x <- SingleCellExperiment::SingleCellExperiment(assays = assays, colData = obs$frame, rowData = var$frame,
                                                  reducedDims = reduced, metadata = meta)
  if (!is.null(obs$names)) colnames(x) <- obs$names
  if (!is.null(var$names)) rownames(x) <- var$names
  x
}
