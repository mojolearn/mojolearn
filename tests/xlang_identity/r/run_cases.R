# SPDX-License-Identifier: Apache-2.0
# THE R RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane xlang-identity; contract:
# verification/records/cross_language_identity/README.md). Every case is made through the generated R constructors
# (r/mojolearn/R/estimators_generated.R: ridge(alpha = ...), fit, predict, predict_proba, transform, fit_transform,
# attribute), with R's own column-major double matrices; each output is written in the case's dtype, ROW-major (a
# matrix transposed back) and with R's idioms undone (cluster labels counted from 1 are written from 0), to
# <out_dir>/<case>.<output>.bin; <out_dir>/<case>.status is "ok" or the condition's message.
#
#     Rscript tests/xlang_identity/r/run_cases.R <cases_dir> <out_dir>     (mojolearn installed for the column)
#
# The cases are cases_generated.R (tools/ops/gen_xlang_identity.py). Serial by nature: eight small fits.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  message("usage: Rscript run_cases.R <cases_dir> <out_dir>")
  quit(status = 2L)
}
cases_dir <- args[[1L]]
out_dir <- args[[2L]]
suppressPackageStartupMessages(library(mojolearn))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])))
source(file.path(here, "cases_generated.R"))

xl_load <- function(a) {
  n <- prod(a$shape)
  con <- file(file.path(cases_dir, a$file), "rb")
  on.exit(close(con))
  v <- switch(a$dtype,
              F32 = readBin(con, "numeric", n = n, size = 4L, endian = "little"),
              I32 = readBin(con, "integer", n = n, size = 4L, endian = "little"),
              stop("input dtype ", a$dtype))
  if (length(v) != n) stop(a$file, " is short")
  if (length(a$shape) == 2L) matrix(v, nrow = a$shape[[1L]], ncol = a$shape[[2L]], byrow = TRUE) else v
}

# The values in row-major order: a matrix transposed back, anything else as a plain vector.
xl_rowmajor <- function(v) if (is.matrix(v)) as.vector(t(v)) else as.vector(unclass(v))

# The core's words, nothing converted by this runner. R holds numbers as double or integer only: the glue
# (r/mojolearn/src/mojolearn_glue.c `ml_result`, `ml_attribute_value`) has the CORE write a float32 output as float64
# and an int32 output as R integers. So an F32 output is a double here and is written back as 4-byte words only after
# proving the narrowing exact (every value read back from its 4-byte form must be the same double: a value that was
# not a float32 word fails the case instead of being rounded); an F64 output must be a double, an I32 output an R
# integer (never coerced). Another type fails the case, in words.
xl_put <- function(id, o, value) {
  v <- xl_rowmajor(value)
  # R counts cluster labels from 1 (r/mojolearn/R/model.R `.ml_output`: `as.vector(out) + 1L`); the core's are from 0.
  # Undone once, here, in integers.
  if (identical(o$role, "cluster_labels")) v <- v - 1L
  what <- paste0(id, ".", o$name)
  words <- switch(o$dtype,
    F32 = {
      if (!is.double(v)) stop(what, ": R returns ", typeof(v), ", an F32 output comes as double")
      w <- writeBin(v, raw(), size = 4L, endian = "little")
      if (!identical(readBin(w, "numeric", n = length(v), size = 4L, endian = "little"), v)) {
        stop(what, ": a value is not a float32 word (the 4-byte form would round it)")
      }
      w
    },
    F64 = {
      if (!is.double(v)) stop(what, ": R returns ", typeof(v), ", cases.json says F64")
      writeBin(v, raw(), size = 8L, endian = "little")
    },
    I32 = {
      if (!is.integer(v)) stop(what, ": R returns ", typeof(v), ", cases.json says I32")
      writeBin(v, raw(), size = 4L, endian = "little")
    },
    stop(what, ": no exact R form for an output of dtype ", o$dtype))
  writeBin(words, file.path(out_dir, paste0(what, ".bin")))
  invisible(NULL)
}

xl_call <- function(method, model, X) {
  switch(method,
         predict = predict(model, X),
         predict_proba = predict_proba(model, X),
         transform = transform(model, X),
         stop("the R runner has no call for method ", method))
}

# the function every public R fit method calls (fit, fit_transform, fit_predict: r/mojolearn/R/model.R): list(model =
# the fitted model, output = the fit's own output, as R gives it)
xl_fit_method <- get(".ml_fit", envir = asNamespace("mojolearn"))

xl_run <- function(c, inputs) {
  ctor <- get(c$ctor, envir = asNamespace("mojolearn"))
  model <- do.call(ctor, c$params)
  X <- inputs[[c$fit$X]]
  y <- if (is.null(c$fit$y)) NULL else inputs[[c$fit$y]]
  fit_out <- NULL
  for (o in c$outputs) if (isTRUE(o$fit)) fit_out <- o
  if (is.null(fit_out)) {
    model <- if (is.null(y)) fit(model, X) else fit(model, X, y)
  } else {
    # ONE fit gives the fit's output AND the model the attributes are read from. R's public fit_transform is
    # `.ml_fit(model, "fit_transform", X, y, sample_weight)$output` (r/mojolearn/R/model.R
    # `fit_transform.mojolearn_model`): R's value semantics drop the fitted model it made. The runner calls that same
    # function once and keeps both halves of its answer, so no second fit is needed (a second fit could hide a fit
    # that does not repeat itself).
    fitted <- xl_fit_method(model, c$fit$method, X, y, NULL)
    xl_put(c$id, fit_out, fitted$output)
    model <- fitted$model
  }
  for (o in c$outputs) {
    if (isTRUE(o$fit)) next
    value <- if (!is.null(o$method)) xl_call(o$method, model, inputs[[o$X]]) else attribute(model, o$attribute)
    xl_put(c$id, o, value)
  }
  invisible(NULL)
}

inputs <- lapply(xl_arrays, xl_load)
failures <- 0L
for (c in xl_cases) {
  status <- tryCatch({
    xl_run(c, inputs)
    "ok"
  }, error = function(e) conditionMessage(e))
  if (!identical(status, "ok")) failures <- failures + 1L
  writeBin(charToRaw(status), file.path(out_dir, paste0(c$id, ".status")))
  cat("xlang_r:", c$id, if (identical(status, "ok")) "ok" else "FAILED", "\n")
}

# thin3-g2 (thin2-core item 6, cases.json "digests"): a digest(value) case's value as R holds it, from its tagged
# literal (cases_generated.R `xl_digests`: each node list(tag = ..., ...)): a dict a NAMED list in the given order (an
# empty one `named list()`, still a dict for the packer), a list or a tuple an unnamed list (R has one list; the core
# hashes a list and a tuple alike), a text a character string from its UTF-8 bytes, an int an integer, a float a
# double, a bool a logical, a none NULL. AN R CHARACTER CANNOT HOLD A NUL BYTE: a text holding one is SKIPPED with its
# member (the dict entry or the list item), the line "xlang_r: <id> SKIPPED-MEMBER <path>" printed and the path written
# to <out_dir>/<id>.skipped, one per line (tools/ops/xlang_identity.py accounts for it); the rest is digested.
xl_skip <- structure(list(), class = "xl_skip")
xl_value <- function(t, path, skipped) {
  sub_path <- function(k) if (nzchar(path)) paste0(path, ".", k) else as.character(k)
  switch(t$tag,
    dict = , list = , tuple = {
      out <- list()
      keys <- character(0)
      for (i in seq_along(t$items)) {
        e <- t$items[[i]]
        key <- if (identical(t$tag, "dict")) e[[1L]] else as.character(i - 1L)
        v <- xl_value(if (identical(t$tag, "dict")) e[[2L]] else e, sub_path(key), skipped)
        if (inherits(v, "xl_skip")) next
        out[length(out) + 1L] <- list(v)  # (list(v): a NULL item stays an item)
        keys <- c(keys, key)
      }
      if (identical(t$tag, "dict")) names(out) <- keys
      out
    },
    text = {
      if (any(t$bytes == as.raw(0L))) {
        assign("paths", c(get("paths", envir = skipped), path), envir = skipped)
        return(xl_skip)
      }
      s <- rawToChar(t$bytes)
      Encoding(s) <- "UTF-8"
      s
    },
    int = as.integer(t$value),
    float = as.double(t$value),
    bool = as.logical(t$value),
    none = NULL,
    stop("xlang_r: a digest value node of tag ", t$tag))
}

# digest(value) through the generated R function (one TREE sent; the core writes the structure text and hashes it): its
# answer is the 64 lower-case hex digits (jsonlite parses the JSON text; without it the quotes are taken off here),
# written as their ASCII bytes to <out_dir>/<id>.digest.bin.
xl_digest <- function(d) {
  skipped <- new.env()
  assign("paths", character(0), envir = skipped)
  value <- xl_value(d$value, "", skipped)
  if (inherits(value, "xl_skip")) stop("xlang_r: ", d$id, ": the whole value is a text holding NUL")
  paths <- get("paths", envir = skipped)
  for (p in paths) cat("xlang_r:", d$id, "SKIPPED-MEMBER", p, "\n")
  if (length(paths) > 0L) writeLines(paths, file.path(out_dir, paste0(d$id, ".skipped")))
  text <- mojolearn::digest(value)
  h <- if (is.character(text) && length(text) == 1L) gsub('^"|"$', "", text) else ""
  if (!grepl("^[0-9a-f]{64}$", h)) stop("xlang_r: ", d$id, ": digest answered ", deparse(text), ", not 64 hex digits")
  writeBin(charToRaw(h), file.path(out_dir, paste0(d$id, ".digest.bin")))
  invisible(NULL)
}

for (d in if (exists("xl_digests")) xl_digests else list()) {
  status <- tryCatch({
    xl_digest(d)
    "ok"
  }, error = function(e) conditionMessage(e))
  if (!identical(status, "ok")) failures <- failures + 1L
  writeBin(charToRaw(status), file.path(out_dir, paste0(d$id, ".status")))
  cat("xlang_r:", d$id, if (identical(status, "ok")) "ok" else "FAILED", "\n")
}
quit(status = if (failures > 0L) 1L else 0L)
