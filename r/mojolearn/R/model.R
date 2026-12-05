# SPDX-License-Identifier: Apache-2.0
# Shared pieces of the R adapter: argument checks, the native-state handle and
# the generics. Every computation happens in the core, reached through
# src/mojolearn_glue.c and the core's C API (mojolearn_core.h). Nothing here
# comes from the Python adapter.

#' Fit a model
#'
#' @param model an unfitted model from `standard_scaler()`, `linear_regression()`,
#'   `ridge()` or `random_forest()`.
#' @param ... the data: `X` (and `y`, `sample_weight` where the estimator takes them).
#' @return a NEW fitted model; `model` itself is unchanged.
fit <- function(model, ...) UseMethod("fit")

#' Cluster centers of a fitted KMeans model
centers <- function(model, ...) UseMethod("centers")

# ---- argument checks (shape and type only; no value policy) -----------------

# X is checked for TYPE and RANK only. NA / NaN / Inf are passed through to the
# core unchanged (the core refuses or accepts them as it does for every
# adapter); the column count is not compared with the fit here either: the
# core's own refusal text is what the user sees.
.check_x <- function(X, arg = "X") {
  if (is.data.frame(X)) {
    numeric_cols <- vapply(X, is.numeric, logical(1))
    if (!all(numeric_cols)) {
      stop(sprintf("%s: every column must be numeric; not numeric: %s", arg,
                   paste(names(X)[!numeric_cols], collapse = ", ")), call. = FALSE)
    }
    X <- as.matrix(X)
  }
  if (!is.matrix(X)) {
    if (is.numeric(X) && is.null(dim(X))) {
      stop(sprintf("%s must be a matrix (rows = samples, columns = features), not a vector; for one feature use matrix(x, ncol = 1)", arg),
           call. = FALSE)
    }
    stop(sprintf("%s must be a numeric matrix or a data frame of numeric columns; got %s",
                 arg, paste(class(X), collapse = "/")), call. = FALSE)
  }
  if (!(is.double(X) || is.integer(X))) {
    stop(sprintf("%s must be numeric (double or integer); got storage mode '%s'",
                 arg, storage.mode(X)), call. = FALSE)
  }
  # integer and double are both taken by the C glue: the one boundary copy
  # converts either (an integer NA becomes NaN there, as a double NA is).
  X
}

# A numeric vector (or one-column matrix): type only. Its length is not
# compared with X here: the library refuses a mismatch in its own words.
.check_vector <- function(v, arg) {
  one_column <- is.null(dim(v)) || (length(dim(v)) == 2L && ncol(v) == 1L)
  if (!is.numeric(v) || !one_column) {
    stop(sprintf("%s must be a numeric vector", arg), call. = FALSE)
  }
  as.vector(v)
}

.check_flag <- function(x, arg) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop(sprintf("%s must be TRUE or FALSE", arg), call. = FALSE)
  }
  x
}

.check_count <- function(x, arg, min = 1L) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || x != round(x) || x < min ||
      x > .Machine$integer.max) {
    stop(sprintf("%s must be one whole number >= %d", arg, min), call. = FALSE)
  }
  as.integer(x)
}

.check_number <- function(x, arg, min = -Inf) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x < min) {
    stop(sprintf("%s must be one finite number >= %s", arg, format(min)), call. = FALSE)
  }
  as.double(x)
}

.check_choice <- function(x, arg, choices) {
  if (!is.character(x) || length(x) != 1L || !(x %in% choices)) {
    stop(sprintf("%s must be one of: %s", arg, paste(sprintf("'%s'", choices), collapse = ", ")),
         call. = FALSE)
  }
  x
}

.check_seed <- function(x, arg = "random_state") {
  if (is.null(x)) return(NULL)
  # A seed travels to the core as an int64; R's numbers are doubles, so only
  # whole values up to 2^53 are taken exactly.
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) || x != round(x) ||
      abs(x) > 2^53) {
    stop(sprintf("%s must be NULL or one whole number (|value| <= 2^53)", arg), call. = FALSE)
  }
  as.double(x)
}

# ---- the native state -------------------------------------------------------

# `model$state` is an R external pointer holding the core's member handle. The
# glue registers a finalizer that frees the handle exactly once when the
# pointer is garbage collected (or at R exit). A pointer restored by
# readRDS() / load() has a NULL address: every glue entry refuses it with a
# clear error instead of dereferencing it.
.state <- function(model) {
  s <- model$state
  if (is.null(s)) {
    stop(sprintf("this %s is not fitted: call fit() first", model$estimator), call. = FALSE)
  }
  s
}

#' Is the model's native state usable in this session?
#'
#' FALSE for an unfitted model, and for a model restored with readRDS() or
#' load(): the core's state lives in this process only and is not serialized.
is_live <- function(model) {
  if (!inherits(model, "mojolearn_model") || is.null(model$state)) return(FALSE)
  .Call(C_ml_is_live, model$state)
}

.new_model <- function(estimator, class, params) {
  structure(list(estimator = estimator, params = params, state = NULL,
                 n_features_in = NA_integer_, n_samples_fit = NA_integer_),
            class = c(class, "mojolearn_model"))
}

print.mojolearn_model <- function(x, ...) {
  p <- x$params
  shown <- vapply(names(p), function(k) {
    v <- p[[k]]
    if (is.null(v)) "NULL" else if (is.character(v)) sprintf("'%s'", v) else format(v)
  }, character(1))
  cat(sprintf("<mojolearn %s>(%s)\n", x$estimator,
              paste(sprintf("%s = %s", names(p), shown), collapse = ", ")))
  if (is.null(x$state)) {
    cat("  not fitted\n")
  } else if (!isTRUE(is_live(x))) {
    cat(sprintf("  fitted on %d rows, but its native state is gone (restored from saveRDS/load?): ",
                x$n_samples_fit),
        "use mojolearn_save_state() / mojolearn_restore_state(), or refit\n", sep = "")
  } else {
    # the fitted shape is the library's (mojolearn_member_shape): features, outputs, classes
    shape <- .Call(C_ml_shape, x$state)
    cat(sprintf("  fitted on %d rows x %d features; %d output column%s%s\n", x$n_samples_fit,
                shape[[1L]], shape[[2L]], if (shape[[2L]] == 1L) "" else "s",
                if (shape[[3L]] > 0L) sprintf("; %d classes", shape[[3L]]) else ""))
    extra <- x$fitted_shape
    if (!is.null(extra)) cat(sprintf("  %s\n", extra))
  }
  invisible(x)
}

# The bookkeeping every fit method shares: rows seen, and the feature count
# read back from the library (mojolearn_member_shape).
.fitted <- function(model, X) {
  model$n_samples_fit <- nrow(X)
  model$n_features_in <- .Call(C_ml_shape, model$state)[[1L]]
  model$feature_names <- colnames(X)
  model
}

# Free the native state now instead of at garbage collection (tests use it;
# safe to call twice: the glue clears the pointer after the first free).
.free_state <- function(model) {
  if (!is.null(model$state)) .Call(C_ml_free, model$state)
  invisible(NULL)
}

# ---- load-time check ---------------------------------------------------------

.onLoad <- function(libname, pkgname) {
  # Refuses a libmojolearn_core of another C API version (its message names
  # both versions) before any model is made.
  .Call(C_ml_abi_check)
  invisible(NULL)
}

# ---- explicit save / restore -------------------------------------------------

#' Save a fitted model's native state as plain R data
#'
#' saveRDS() of a model writes its external pointer without the address, so
#' the restored model is refused. This pair is the supported way: every fitted
#' block of the core's state is exported (mojolearn_member_export by index)
#' into raw vectors that saveRDS() writes like any R data.
#'
#' @return a `mojolearn_saved_state`: the model's R fields and the core's blocks.
#'   The block bytes are in this machine's byte order and the core's C API
#'   version is recorded: restore on a machine of the same byte order, with a
#'   library of the same C API version.
mojolearn_save_state <- function(model) {
  if (!inherits(model, "mojolearn_model")) stop("model must be a mojolearn model", call. = FALSE)
  native <- .Call(C_ml_save, .state(model))
  model$state <- NULL
  structure(list(model = model, native = native), class = "mojolearn_saved_state")
}

#' Bring back a model saved by mojolearn_save_state()
#'
#' A new core state is made with the saved hyperparameter words and every saved
#' block is imported into it (mojolearn_member_import; the last block completes it).
mojolearn_restore_state <- function(saved) {
  if (!inherits(saved, "mojolearn_saved_state")) {
    stop("saved must come from mojolearn_save_state()", call. = FALSE)
  }
  n <- saved$native
  if (!identical(as.integer(n$abi), as.integer(.Call(C_ml_abi_check)))) {
    stop(sprintf("this state was saved with C API version %d; the loaded library has version %d",
                 as.integer(n$abi), as.integer(.Call(C_ml_abi_check))), call. = FALSE)
  }
  model <- saved$model
  model$state <- .Call(C_ml_restore, n$family, n$words, n$classes, n$blocks)
  model
}

print.mojolearn_saved_state <- function(x, ...) {
  cat(sprintf("<mojolearn saved %s state>: %d blocks, C API version %d; mojolearn_restore_state() brings it back\n",
              x$model$estimator, length(x$native$blocks), as.integer(x$native$abi)))
  invisible(x)
}
