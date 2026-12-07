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

xl_put <- function(id, o, value) {
  v <- xl_rowmajor(value)
  # R counts cluster labels from 1 (r/mojolearn/R/model.R `.ml_output`); the core's are from 0
  if (identical(o$role, "cluster_labels")) v <- v - 1L
  con <- file(file.path(out_dir, paste0(id, ".", o$name, ".bin")), "wb")
  on.exit(close(con))
  switch(o$dtype,
         F32 = writeBin(as.numeric(v), con, size = 4L, endian = "little"),
         F64 = writeBin(as.numeric(v), con, size = 8L, endian = "little"),
         I32 = writeBin(as.integer(v), con, size = 4L, endian = "little"),
         stop("no exact R form for an output of dtype ", o$dtype))
  invisible(NULL)
}

xl_call <- function(method, model, X) {
  switch(method,
         predict = predict(model, X),
         predict_proba = predict_proba(model, X),
         transform = transform(model, X),
         stop("the R runner has no call for method ", method))
}

xl_run <- function(c, inputs) {
  ctor <- get(c$ctor, envir = asNamespace("mojolearn"))
  model <- do.call(ctor, c$params)
  X <- inputs[[c$fit$X]]
  y <- if (is.null(c$fit$y)) NULL else inputs[[c$fit$y]]
  fit_xy <- function(m) if (is.null(y)) fit(m, X) else fit(m, X, y)
  for (o in c$outputs) {
    if (isTRUE(o$fit)) {
      # R's fit_transform returns the output only (r/mojolearn/R/model.R `fit_transform.mojolearn_model`), not the
      # fitted model: the output is taken from it, and the model the attributes are read from is fitted by `fit`
      xl_put(c$id, o, if (is.null(y)) fit_transform(model, X) else fit_transform(model, X, y))
    }
  }
  model <- fit_xy(model)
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
quit(status = if (failures > 0L) 1L else 0L)
