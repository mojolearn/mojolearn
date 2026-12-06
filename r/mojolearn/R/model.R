# SPDX-License-Identifier: Apache-2.0
# THE R ADAPTER'S RUNTIME (hand-written, generic; lane ADAPTER-GEN). Every estimator function and the
# per-estimator data it reads are GENERATED from capi/mojolearn_api.json into R/estimators_generated.R
# (python3 tools/ops/gen_adapters.py --lang r). This file names no estimator, parameter, default, choice or
# attribute storage: the core makes each model BY NAME from named values (its defaults, checks, refusal texts and
# stages: the R error carries the core's text), fits and calls it by operation, and reads its attributes by name,
# through the generic glue src/mojolearn_glue.c. What stays here is R's idiom only: R values sorted into the core's
# value kinds, data frames to matrices (the core casts R's column-major doubles and writes R's outputs: ABI 6),
# labels handed to the core as they are (text packed once by the glue, numbers as doubles: the core encodes them and
# keeps classes_; ABI 9 amended) and a text fit's predicted class index looked up in classes_ as an R factor, cluster
# numbers from 1, S3 dispatch, and the external-pointer lifetime.
# THREADS (capi/mojolearn_core.h "THREADS"): R calls the core from its one main thread only, one call at a time, so
# one state is never used by two threads and the functions (mojolearn_function_describe's *flags without
# MOJOLEARN_GIL_FREE: one call at a time per process) are serialized by R itself; the package holds no lock and
# starts no thread.

#' Fit a model
#'
#' @param model an unfitted model from one of the estimator functions.
#' @param ... the data: `X` (and `y`, `sample_weight` where the estimator takes them).
#' @return a NEW fitted model; `model` itself is unchanged.
fit <- function(model, ...) UseMethod("fit")

#' Predict class probabilities
predict_proba <- function(model, ...) UseMethod("predict_proba")

#' Map transformed data back to the original space
inverse_transform <- function(model, ...) UseMethod("inverse_transform")

#' Fit, then predict the training rows in the same call
fit_predict <- function(model, ...) UseMethod("fit_predict")

#' Fit, then transform the training rows in the same call
fit_transform <- function(model, ...) UseMethod("fit_transform")

#' The estimator's default score on data
score <- function(model, ...) UseMethod("score")

#' Cluster centers of a fitted clustering model
centers <- function(model, ...) UseMethod("centers")

# ---- the core's ABI words (capi/mojolearn_core.h; generated into R/estimators_generated.R from the manifest) --

.ml_bit <- function(mask, bit) bitwAnd(as.integer(mask), as.integer(bit)) != 0L

# ---- argument checks (R types and shapes only; no value policy: the core refuses values) -----------------

# X is checked for TYPE and RANK only. NA / NaN / Inf are passed through to the core unchanged (the core refuses or
# accepts them as it does for every adapter; .ml_na_words names R's NA in its refusal); the column count is the
# core's to compare. A data frame (a tibble and a grouped_df are data frames) is read in its column order: double,
# integer and logical columns (TRUE 1, FALSE 0: R's own as.matrix / model.matrix reading, and the Python adapter's
# for a boolean column); any other column (factor, character, Date, date-time, list, bit64::integer64, a matrix
# column) is refused naming the column, never read as its codes. Row names, when the table has its own, stay on
# the matrix and so on every output (.ml_output).
.check_x <- function(X, arg = "X") {
  if (is.data.frame(X)) {
    kinds <- vapply(X, .ml_column_kind, character(1))
    bad <- nzchar(kinds)
    if (any(bad)) {
      stop(sprintf(paste0("%s: every column must be numeric or logical; %s. Encode %s as numbers first (for example ",
                          "with stats::model.matrix() or recipes::step_dummy(), or as integer codes for ",
                          "one_hot_encoder() / ordinal_encoder()): a factor is never read as its codes"),
                   arg, paste(sprintf("column '%s' is %s", names(X)[bad], kinds[bad]), collapse = "; "),
                   if (sum(bad) == 1L) "it" else "them"), call. = FALSE)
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
  if (inherits(X, "integer64")) {
    stop(sprintf("%s is a bit64::integer64 matrix: convert it with as.double() first", arg), call. = FALSE)
  }
  # a logical matrix (or a table of logical columns only) is read as 0 / 1, its NA as NA
  if (is.logical(X)) storage.mode(X) <- "double"
  if (!(is.double(X) || is.integer(X))) {
    stop(sprintf("%s must be numeric (double, integer or logical); got storage mode '%s'%s",
                 arg, storage.mode(X), if (is.character(X)) ": encode text as numbers first" else ""), call. = FALSE)
  }
  # the core takes R's column-major doubles as they are (one cast in the core, ABI 5); an integer matrix becomes
  # doubles here so that an NA stays NaN (R's integer NA is a number to every other reader)
  if (is.integer(X)) storage.mode(X) <- "double"
  X
}

# "" for a data frame column the core can read (double, integer, logical), else what the column is, in words.
.ml_column_kind <- function(col) {
  if (!is.null(dim(col))) return("a matrix column")
  if (inherits(col, "integer64")) return("bit64::integer64 (convert it with as.double())")
  if ((is.numeric(col) || is.logical(col)) && !is.factor(col)) return("")
  if (is.factor(col)) return("a factor")
  if (is.character(col)) return("character")
  if (inherits(col, "Date")) return("a Date")
  if (inherits(col, "POSIXt")) return("a date-time")
  if (is.list(col)) return("a list column")
  paste0("of class ", paste(class(col), collapse = "/"))
}

# A numeric vector (or one-column matrix): type only; its length is the core's to compare with X.
.check_vector <- function(v, arg) {
  one_column <- is.null(dim(v)) || (length(dim(v)) == 2L && ncol(v) == 1L)
  if (!is.numeric(v) || !one_column) {
    stop(sprintf("%s must be a numeric vector", arg), call. = FALSE)
  }
  as.double(as.vector(v))
}

# A regressor's y: a numeric vector, or, for an estimator whose fit takes a target axis (the manifest's y shape
# "[n,t]": Ridge), a numeric matrix of one column per target, handed to the core as R holds it (column-major doubles).
.check_targets <- function(model, y) {
  fit <- .ml_estimators[[model$estimator]]$methods[["fit"]]
  if (is.matrix(y) && ncol(y) > 1L && isTRUE(fit$y_targets)) {
    if (!is.numeric(y)) stop("y must be a numeric matrix", call. = FALSE)
    storage.mode(y) <- "double"
    return(y)
  }
  .check_vector(y, "y")
}

# ---- R values -> the core's named values ---------------------------------------------------------------------

# One R value per parameter becomes (kind, number, integer, text): NULL is None, TRUE / FALSE a bool, a string a
# str, an R integer an int, a bit64::integer64 an int carried as its exact int64 bits (`bits`), a double an int when
# the parameter's manifest value type takes an int and the double is whole (R writes 8 for 8L) and either the type
# takes no float or the double is above 1 in magnitude (a fraction is at most 1: `max_features = 3` is a count, as
# before the wrappers were generated), else a float. A whole double travels EXACT to the core as an int64 (every
# double above 2**53 is a whole number; the glue refuses one outside int64). Anything else is not one value the
# core can take: a vector, a matrix, a list or NA (a live R object the core cannot see: refused here), except that a
# numeric vector of other than one element is a tuple of numbers (MOJOLEARN_VALUE_NUMBERS: c(0, 1) for Python's
# (0, 1)) when the parameter's manifest value type takes a tuple; its length and values are the core's to check.
# ABI 9 (lane P3-W1; C_LIBRARY_PASS3_SPEC.md 3.3): A NESTED ESTIMATOR is a model of this package. Its core state is a
# STATE HANDLE: an unfitted model's settings travel as a fresh state made from them (`.ml_nested_state`; the core
# clones it at once, so R frees it at the next garbage collection), a fitted model's as its own state (a prefit
# estimator). A list of models, of (name, model) pairs (list(list("a", m1), list("b", m2))) or a named list of models
# (list(a = m1, b = m2)) is an ESTIMATOR_LIST, with "drop" / "passthrough" where the parameter takes them. A
# param_grid / param_distributions (the parameter's reading "param_grid": a named list of candidate vectors, or a list
# of them) is not a value: `.ml_values` returns it in `grids` and `.ml_state_new` hands it to the core entry by entry
# (mojolearn_estimator_grid) right after the construction, before any fit.
.ml_nested_state <- function(model) {
  if (!is.null(model$state) && isTRUE(.Call(C_ml_is_live, model$state))) model$state else .ml_state_new(model)
}

.ml_is_model <- function(v) inherits(v, "mojolearn_model")

.ml_is_pair <- function(v) is.list(v) && length(v) == 2L && is.character(v[[1L]]) && length(v[[1L]]) == 1L &&
  (.ml_is_model(v[[2L]]) || identical(v[[2L]], "drop") || identical(v[[2L]], "passthrough"))

.ml_values <- function(estimator, params, types = .ml_estimators[[estimator]]$values,
                       readings = .ml_estimators[[estimator]]$readings) {
  n <- length(params)
  # names() of an empty list is NULL; the glue takes a character vector for every n, zero included
  keys <- if (n == 0L) character(0) else names(params)
  kinds <- integer(n)
  numbers <- double(n)
  integers <- double(n)
  bits <- logical(n)
  texts <- rep(NA_character_, n)
  tuples <- vector("list", n)
  handles <- vector("list", n)
  grids <- list()
  drop <- logical(n)
  for (i in seq_len(n)) {
    key <- keys[[i]]
    v <- params[[i]]
    if (is.null(v)) {
      kinds[i] <- .ml_value_kinds[["None"]]
      next
    }
    reading <- if (is.null(readings) || is.na(readings[key])) "" else readings[[key]]
    if (identical(reading, "param_grid")) {
      grids[[key]] <- v
      drop[i] <- TRUE
      next
    }
    if (.ml_is_model(v)) {
      kinds[i] <- .ml_value_kinds[["estimator"]]
      handles[[i]] <- .ml_nested_state(v)
      next
    }
    # (a list counts as estimators only when at least one element IS a model: a plain list of the words "drop" /
    # "passthrough" stays the list value it was before ABI 9; audit P3-W1-AUDIT)
    if (is.list(v) && length(v) > 0L && !is.null(names(v)) && all(names(v) != "") &&
        any(vapply(v, .ml_is_model, logical(1))) &&
        all(vapply(v, function(e) .ml_is_model(e) || identical(e, "drop") || identical(e, "passthrough"), logical(1)))) {
      # a named list of models: (name, model) pairs
      kinds[i] <- .ml_value_kinds[["estimator_list"]]
      handles[[i]] <- lapply(v, function(e) if (.ml_is_model(e)) .ml_nested_state(e) else e)
      texts[i] <- paste(names(v), collapse = "\x1f")
      next
    }
    if (is.list(v) && length(v) > 0L && all(vapply(v, .ml_is_pair, logical(1))) &&
        any(vapply(v, function(p) .ml_is_model(p[[2L]]), logical(1)))) {
      kinds[i] <- .ml_value_kinds[["estimator_list"]]
      handles[[i]] <- lapply(v, function(p) if (.ml_is_model(p[[2L]])) .ml_nested_state(p[[2L]]) else p[[2L]])
      texts[i] <- paste(vapply(v, function(p) p[[1L]], character(1)), collapse = "\x1f")
      next
    }
    if (is.list(v) && length(v) > 0L && any(vapply(v, .ml_is_model, logical(1))) &&
        all(vapply(v, function(e) .ml_is_model(e) || identical(e, "drop") || identical(e, "passthrough"), logical(1)))) {
      kinds[i] <- .ml_value_kinds[["estimator_list"]]
      handles[[i]] <- lapply(v, function(e) if (.ml_is_model(e)) .ml_nested_state(e) else e)
      next
    }
    if (inherits(v, "integer64")) {
      # bit64's int64: the double vector holds the int64's bits (its NA is refused by the glue)
      if (length(v) != 1L || !is.null(dim(v))) {
        stop(sprintf("%s: integer64 of length %d is not one parameter value", key, length(v)), call. = FALSE)
      }
      kinds[i] <- .ml_value_kinds[["int"]]
      integers[i] <- unclass(v)
      bits[i] <- TRUE
      next
    }
    parts <- if (is.null(types) || is.na(types[key])) character(0) else strsplit(types[[key]], "|", fixed = TRUE)[[1L]]
    if ("array" %in% parts && is.numeric(v) && (!is.null(dim(v)) || length(v) != 1L)) {
      # ABI 8: an ARRAY (a matrix: its elements row-major and its column count; a vector: columns 0)
      if (!is.null(dim(v)) && length(dim(v)) != 2L) {
        stop(sprintf("%s: an array parameter is a matrix or a vector, not of %d dimensions", key, length(dim(v))),
             call. = FALSE)
      }
      kinds[i] <- .ml_value_kinds[["array"]]
      tuples[[i]] <- if (is.null(dim(v))) as.double(v) else as.double(t(v))
      numbers[i] <- if (is.null(dim(v))) 0 else ncol(v)
      integers[i] <- length(v)
      next
    }
    if ("dict" %in% parts && (is.list(v) || (is.numeric(v) && !is.null(names(v))))) {
      # ABI 8: a DICT from a named list or a named numeric vector: its keys joined by the unit separator, its values
      nm <- names(v)
      vals <- unlist(v, use.names = FALSE)
      if (length(v) > 0L && (is.null(nm) || any(nm == "") || !is.numeric(vals) || length(vals) != length(v))) {
        stop(sprintf("%s: a dict parameter is a named list (or named vector) of single numbers", key), call. = FALSE)
      }
      kinds[i] <- .ml_value_kinds[["dict"]]
      texts[i] <- paste(nm, collapse = "\x1f")
      tuples[[i]] <- as.double(vals)
      integers[i] <- length(vals)
      next
    }
    if (("tuple" %in% parts || "list" %in% parts) && is.numeric(v) && is.null(dim(v)) && length(v) != 1L) {
      kinds[i] <- .ml_value_kinds[["tuple"]]
      tuples[[i]] <- as.double(v)
      integers[i] <- length(v)
      next
    }
    if (!is.atomic(v) || length(v) != 1L || !is.null(dim(v)) || !(is.logical(v) || is.numeric(v) || is.character(v))) {
      stop(sprintf("%s: %s of length %d is not one parameter value (a number, a string, TRUE / FALSE or NULL)",
                   key, paste(class(v), collapse = "/"), length(v)), call. = FALSE)
    }
    if (is.na(v)) {
      stop(sprintf("%s is NA: give a value (NULL for None)", key), call. = FALSE)
    }
    if (is.logical(v)) {
      kinds[i] <- .ml_value_kinds[["bool"]]
      numbers[i] <- if (v) 1 else 0
      integers[i] <- numbers[i]
    } else if (is.character(v)) {
      kinds[i] <- .ml_value_kinds[["str"]]
      texts[i] <- v
    } else if (is.integer(v)) {
      kinds[i] <- .ml_value_kinds[["int"]]
      numbers[i] <- as.double(v)
      integers[i] <- as.double(v)
    } else {
      whole <- is.finite(v) && v == round(v)
      if ("int" %in% parts && whole && (!("float" %in% parts) || abs(v) > 1)) {
        kinds[i] <- .ml_value_kinds[["int"]]
        integers[i] <- v
      } else {
        kinds[i] <- .ml_value_kinds[["float"]]
      }
      numbers[i] <- v
    }
  }
  keep <- !drop
  list(keys = keys[keep], kinds = kinds[keep], numbers = numbers[keep], integers = integers[keep], bits = bits[keep],
       texts = texts[keep], tuples = tuples[keep], handles = handles[keep], grids = grids)
}

# The entries of a param_grid (one dict: a named list of candidate vectors / lists; several: a list of such dicts),
# handed to the core once per (dict, key) on the search's new state (mojolearn_estimator_grid: the core checks every
# candidate against the nested estimator's parameter in its words). The candidates' value types are the nested
# estimator's (its model among the search's params).
.ml_grids <- function(model, state, grids) {
  if (length(grids) == 0L) return(invisible(NULL))
  nested <- Filter(.ml_is_model, model$params)
  types <- if (length(nested) > 0L) .ml_estimators[[nested[[1L]]$estimator]]$values else NULL
  for (key in names(grids)) {
    g <- grids[[key]]
    dicts <- if (is.list(g) && !is.null(names(g))) list(g) else g
    for (d in seq_along(dicts)) {
      for (k in names(dicts[[d]])) {
        candidates <- dicts[[d]][[k]]
        values <- if (is.list(candidates)) candidates else as.list(candidates)
        names(values) <- rep(k, length(values))
        vt <- if (is.null(types) || is.na(types[k])) NULL else types[k]
        if (!is.null(vt)) names(vt) <- k
        v <- .ml_values(model$estimator, values, vt, readings = NULL)
        .Call(C_ml_grid, state, d - 1L, k, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts, v$tuples,
              v$handles)
      }
    }
  }
  invisible(NULL)
}

# The `...` of a generated constructor (its keyword-only parameters come after it): a NAMED extra is passed on, so
# the core refuses an unknown name in Python's words ("got an unexpected keyword argument"); an unnamed one is a
# positional value beyond Python's positional parameters, refused here, never moved onto a keyword-only one.
.ml_extra <- function(fn, n_positional, ...) {
  extra <- list(...)
  if (length(extra) > 0L) {
    nm <- names(extra)
    if (is.null(nm) || any(nm == "")) {
      stop(sprintf("%s() takes %d positional argument%s; give the others by name", fn, n_positional,
                   if (n_positional == 1L) "" else "s"), call. = FALSE)
    }
  }
  extra
}

# A new native state of the model's estimator from its named values (the core's NEW by name).
.ml_state_new <- function(model) {
  v <- .ml_values(model$estimator, model$params)
  # ABI 9: `v$handles` holds the nested models' states (kept alive by `v` until the call returns: the core clones
  # them); a search's grid entries go to the new state before any fit
  state <- .Call(C_ml_new_named, model$estimator, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts, v$tuples,
                 v$handles)
  .ml_grids(model, state, v$grids)
  state
}

# ABI 9: the warnings the core kept for a fit (UMAP's n_neighbors truncation, a forest's ignored max_samples, ...),
# raised as R warnings with the Python warning's words, in Python's order (mojolearn_estimator_notice).
.ml_warn_notices <- function(state) {
  notes <- .Call(C_ml_notices, state)
  for (text in notes$text) warning(text, call. = FALSE)
  invisible(NULL)
}

# The unfitted model of a generated estimator function. The constructor's checks (the schema's construct stage)
# run NOW, as the Python constructor's: the core makes a state from the named values and it is freed at once (one
# NEW and one FREE per R construction; no data is read). Every other check runs at fit, as in Python.
.ml_model <- function(estimator, params) {
  model <- structure(list(estimator = estimator, params = params, state = NULL,
                          n_features_in = NA_integer_, n_samples_fit = NA_integer_),
                     class = c(.ml_estimators[[estimator]]$r_class, "mojolearn_model"))
  .Call(C_ml_free, .ml_state_new(model))
  model
}

# ---- the native state ----------------------------------------------------------------------------------------

# `model$state` is an R external pointer holding the core's member handle. The glue registers a finalizer that
# frees the handle exactly once when the pointer is garbage collected (or at R exit). A pointer restored by
# readRDS() / load() has a NULL address: every glue entry refuses it with a clear error.
.state <- function(model) {
  s <- model$state
  if (is.null(s)) {
    stop(sprintf("this %s is not fitted: call fit() first", model$estimator), call. = FALSE)
  }
  s
}

#' Is the model's native state usable in this session?
#'
#' FALSE for an unfitted model, and for a model restored with readRDS() or load(): the core's state lives in this
#' process only and is not serialized.
is_live <- function(model) {
  if (!inherits(model, "mojolearn_model") || is.null(model$state)) return(FALSE)
  .Call(C_ml_is_live, model$state)
}

# Free the native state now instead of at garbage collection (tests use it; safe to call twice).
.free_state <- function(model) {
  if (!is.null(model$state)) .Call(C_ml_free, model$state)
  invisible(NULL)
}

# ---- labels: THE CORE'S (capi/mojolearn_core.h "THE LABELS RULE": no adapter encodes labels) -------------------

# A classifier's labels as the core takes them (a fit's y, a score's y): character labels as they are (the glue packs
# them once into one UTF-8 TEXT buffer); a factor as its labels (as.character: classes_ is then the core's SORTED
# order of the labels, code point order as Python sorts str, not the factor's level order, and a level with no row
# is no class); a logical vector as numbers 0 / 1 (FALSE < TRUE, as Python sorts bools; predictions come back
# logical, .ml_output); numbers as numbers. The core encodes, predicts and scores them and keeps classes_.
.ml_labels <- function(y) {
  if (!is.null(dim(y)) && !(length(dim(y)) == 2L && ncol(y) == 1L)) {
    stop("y must be a vector of labels, one per row", call. = FALSE)
  }
  if (is.factor(y)) return(as.character(y))
  if (is.character(y)) return(as.vector(y))
  if (is.logical(y)) return(as.double(as.vector(y)))
  .check_vector(y, "y")
}

# The classes of a classifier fitted on labels: text labels' classes_ were read ONCE after the fit (model$classes, a
# character vector in the core's order); numeric labels' are the core's classes_ (sorted, in the labels' own values).
.ml_classes <- function(model) {
  if (!is.null(model$classes)) model$classes else if (isTRUE(model$core_labels)) attribute(model, "classes_") else NULL
}

# ---- fit and call (by the core's operation words; roles from the core) ---------------------------------------

# c(op, fit_output, inputs, output, output_dtype, role) of `method`; the core refuses an unknown method with
# Python's AttributeError words.
.ml_method <- function(model, method) .Call(C_ml_method, model$estimator, method)

# An output matrix as R gives it, by the method's role and the manifest's shape rule: a classifier's predictions (the
# class role) of a fit on text labels -> a factor whose levels are classes_ (the core writes each row's class INDEX;
# here it is looked up in classes_, read once after the fit: an index, not an encoding), of a fit on logical labels
# -> logical, of a fit on numbers -> the numbers the core wrote; clusters from 1 (cluster labels); else numbers: a
# "[n]" output (and a one-target "[n,t]") -> a vector named by the rows of X; a "[n,d]" output -> a matrix with the
# dimnames of X; any other -> a matrix with the rows' names.
.ml_output <- function(model, method, role, out, X) {
  # every output keeps the rows' names of X (a data frame's own row names; none for a tibble or an unnamed matrix)
  if (role == .ml_roles[["class_codes"]] && !is.null(model$classes)) {
    f <- factor(model$classes[as.vector(out) + 1L], levels = model$classes)
    names(f) <- rownames(X)
    return(f)
  }
  if (role == .ml_roles[["class_codes"]] && isTRUE(model$logical_labels)) {
    v <- as.vector(out) != 0
    names(v) <- rownames(X)
    return(v)
  }
  if (role == .ml_roles[["cluster_labels"]]) {
    v <- as.vector(out) + 1L
    names(v) <- rownames(X)
    return(v)
  }
  shape <- .ml_estimators[[model$estimator]]$methods[[method]]$shape
  dims <- strsplit(gsub("[][]", "", shape), ",", fixed = TRUE)[[1L]]
  if (length(dims) == 1L || (dims[[2L]] == "t" && ncol(out) == 1L)) {
    v <- as.vector(out)
    names(v) <- rownames(X)
    return(v)
  }
  if (dims[[2L]] == "d" && ncol(out) == ncol(X)) dimnames(out) <- dimnames(X) else rownames(out) <- rownames(X)
  out
}

# The fit method's keywords (`...` of fit, fit_predict, fit_transform; the manifest's "params" of the estimator's fit
# method): NULL when none are given, else the named values the glue hands the core (its checks and words: an unknown
# name is refused in Python's words). An unnamed one is a positional value fit does not take.
.ml_keywords <- function(model, method, ...) {
  extra <- list(...)
  if (length(extra) == 0L) return(NULL)
  nm <- names(extra)
  if (is.null(nm) || any(nm == "")) {
    stop(sprintf("%s() takes X, y and sample_weight positionally; give the others by name", method), call. = FALSE)
  }
  types <- .ml_estimators[[model$estimator]]$methods[["fit"]]$params
  v <- .ml_values(model$estimator, extra, if (is.null(types)) character(0) else types)
  unname(v[c("keys", "kinds", "numbers", "integers", "bits", "texts", "tuples")])
}

# FIT by method name ("fit", "fit_predict", "fit_transform"): a new native state from the named values (refusals
# at the core's stages), the inputs the method takes (a classifier's labels, text or numbers, handed to the core,
# which encodes them, keeps classes_ and predicts them back: `.ml_labels`; no y where none is given: the core refuses
# a missing required y in Python's words, ABI 9 amended, and fits without an optional one, HighlyVariableGenes'
# batches; a y given to an estimator that takes none is ignored, scikit-learn's convention), the fit keywords, and the
# training rows' output of a fit method (sized by the core: the glue asks the unfitted state).
.ml_fit <- function(model, method, X, y, sample_weight, ...) {
  X <- .check_x(X)
  m <- .ml_method(model, method)
  inputs <- m[[3L]]
  classes <- 0L
  core_labels <- FALSE
  logical_labels <- FALSE
  if (!.ml_bit(inputs, .ml_inputs[["y"]])) {
    y <- NULL
  } else if (!is.null(y) && .ml_bit(inputs, .ml_inputs[["y_codes"]])) {
    logical_labels <- is.logical(y)
    y <- .ml_labels(y)
    classes <- .ml_classes_labels
    core_labels <- TRUE
  } else if (!is.null(y)) {
    y <- .check_targets(model, y)
  }
  if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, "sample_weight")
  keywords <- .ml_keywords(model, method, ...)
  state <- .ml_state_new(model)
  out <- .ml_na_words(.Call(C_ml_fit, state, X, y, sample_weight, classes, m[[2L]], m[[5L]], keywords),
                      X = X, y = y, sample_weight = sample_weight)
  .ml_warn_notices(state)  # ABI 9: the fit's warnings, as Python raises them at fit
  model$state <- state
  # text labels: classes_ read ONCE here (TEXT, the core's order); predict maps each returned index through it. Only
  # an estimator that HAS classes_ (a classifier, LabelEncoder): HighlyVariableGenes' text batch labels are labels too
  # (y:labels) but keep no classes_, and asking for one would refuse its fit (lane AUDIT-A2-R)
  model$classes <- if (is.character(y) && "classes_" %in% .ml_estimators[[model$estimator]]$attributes) {
    .Call(C_ml_attribute, state, "classes_")
  } else NULL
  model$core_labels <- core_labels
  model$logical_labels <- logical_labels
  model$n_samples_fit <- nrow(X)
  model$n_features_in <- .Call(C_ml_shape, state)[[1L]]
  model$feature_names <- .ml_feature_names(X)
  list(model = model, output = if (is.null(out)) NULL else .ml_output(model, method, m[[6L]], out, X))
}

# One method over a fitted model (predict, transform, inverse_transform, predict_proba, score).
.ml_apply <- function(model, method, X, y = NULL, sample_weight = NULL) {
  state <- .state(model)
  X <- .ml_by_name(model, method, .check_x(X, "newdata"))
  m <- .ml_method(model, method)
  if (m[[4L]] == .ml_outputs[["scalar"]]) {
    if (!is.null(y) && .ml_bit(m[[3L]], .ml_inputs[["y_codes"]])) {
      y <- .ml_labels(y)                       # the labels a classifier scores: text (TEXT) or numbers, as at fit
    } else if (!is.null(y)) {
      y <- .check_vector(y, "y")              # a regressor's targets
    }
    # ABI 8 (lane PASS2-WIRE): score's sample_weight, handed to the core (the weighted accuracy or R^2)
    if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, "sample_weight")
    return(.ml_na_words(.Call(C_ml_call, state, m[[1L]], X, y, m[[7L]], sample_weight),
                        newdata = X, y = y, sample_weight = sample_weight))
  }
  # m[[7L]]: the method's query (-1 none; ABI 8), handed to the core as the call's query field
  out <- .ml_na_words(.Call(C_ml_call, state, m[[1L]], X, NULL, m[[7L]], NULL), newdata = X)
  .ml_output(model, method, m[[6L]], out, X)
}

.ml_has <- function(model, method) method %in% names(.ml_estimators[[model$estimator]]$methods)

# `...`: the fit method's keywords by name (RandomForest's feature_importances = TRUE), checked by the core.
fit.mojolearn_model <- function(model, X, y = NULL, sample_weight = NULL, ...) {
  .ml_fit(model, "fit", X, y, sample_weight, ...)$model
}

fit_predict.mojolearn_model <- function(model, X, y = NULL, sample_weight = NULL, ...) {
  .ml_fit(model, "fit_predict", X, y, sample_weight, ...)$output
}

fit_transform.mojolearn_model <- function(model, X, y = NULL, sample_weight = NULL, ...) {
  .ml_fit(model, "fit_transform", X, y, sample_weight, ...)$output
}

# predict() of a transformer is its transform (R's idiom: one verb for "apply the fitted model").
predict.mojolearn_model <- function(object, newdata, ...) {
  .ml_apply(object, if (.ml_has(object, "predict")) "predict" else "transform", newdata)
}

transform.mojolearn_model <- function(`_data`, X, ...) .ml_apply(`_data`, "transform", X)

inverse_transform.mojolearn_model <- function(model, X, ...) .ml_apply(model, "inverse_transform", X)

predict_proba.mojolearn_model <- function(model, X, ...) {
  out <- .ml_apply(model, "predict_proba", X)
  classes <- .ml_classes(model)
  if (is.matrix(out) && !is.null(classes) && ncol(out) == length(classes)) colnames(out) <- classes
  out
}

score.mojolearn_model <- function(model, X, y = NULL, sample_weight = NULL, ...) {
  .ml_apply(model, "score", X, y, sample_weight)
}

#' A fitted attribute by its name (as the Python attribute: "coef_", "cluster_centers_", "n_features_in_", ...)
#'
#' The core says where it is stored and refuses an unknown name.
attribute <- function(model, name) .Call(C_ml_attribute, .state(model), name)

# As stats::coef for lm: "(Intercept)" first, then one per feature (named by the fit's column names when it had
# them); several targets: one row per target.
.ml_coef_lm <- function(object, coef_name, intercept_name) {
  b <- attribute(object, coef_name)
  b0 <- attribute(object, intercept_name)
  if (is.matrix(b) && nrow(b) == 1L) b <- as.vector(b)
  nm <- object$feature_names
  if (is.matrix(b)) {
    if (is.null(nm) || length(nm) != ncol(b)) nm <- paste0("x", seq_len(ncol(b)))
    out <- cbind(b0, b)
    colnames(out) <- c("(Intercept)", nm)
    return(out)
  }
  if (is.null(nm) || length(nm) != length(b)) nm <- paste0("x", seq_along(b))
  out <- c(b0, b)
  names(out) <- c("(Intercept)", nm)
  out
}

# ---- printing ------------------------------------------------------------------------------------------------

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
  }
  invisible(x)
}

# ---- the public functions (ABI 9, lane P3-W1; C_LIBRARY_PASS3_SPEC.md 4.2, 9.5) -----------------------------------

# The ids of the functions called in this session, by path: each found ONCE (mojolearn_function_find), then called
# by id (no name lookup per call).
.ml_function_ids <- new.env(parent = emptyenv())

# One array as the glue hands it to the core: its data (doubles, or integers: a logical vector becomes 0 / 1
# integers), its shape and whether it is column-major. R is column-major: a vector is rank 1, a matrix rank 2 passed
# as R holds it (MOJOLEARN_LAYOUT_COLUMN_MAJOR: the core reads it once, no copy here); an array of rank above 2 is
# given ROW-MAJOR (one aperm: the core reads a volume row-major only).
.ml_function_array <- function(a) {
  if (is.logical(a)) a <- array(as.integer(a), dim = dim(a))
  if (!is.numeric(a)) stop("an array argument is numeric", call. = FALSE)
  d <- dim(a)
  if (is.null(d)) {
    return(list(if (is.integer(a)) as.vector(a) else as.double(a), as.integer(length(a)), FALSE))
  }
  if (length(d) == 2L) {
    return(list(if (is.integer(a)) as.vector(a) else as.double(a), as.integer(d), TRUE))
  }
  flat <- aperm(a, rev(seq_along(d)))  # row-major: the last axis varies fastest
  list(if (is.integer(flat)) as.vector(flat) else as.double(flat), as.integer(d), FALSE)
}

# An output of rank above 2 comes back row-major with its extents ("ml_row_major_dims"): the R array of those
# extents (one aperm). Every other output is as the glue made it.
.ml_function_output <- function(x) {
  d <- attr(x, "ml_row_major_dims")
  if (is.null(d)) return(x)
  aperm(array(as.vector(x), dim = rev(d)), rev(seq_along(d)))
}

# ONE CALL of the function at `path` (the generated `.ml_functions` wrappers): NULL arrays (an absent optional one)
# are dropped; every param of the function is passed as given (defaults included: the core treats them as given,
# with the defaults' own values); `extra` (the wrapper's `...`) reaches the core, which refuses an unknown keyword in
# Python's words. Returns the visible outputs: one output as itself, several as a named list.
.ml_function_call <- function(path, arrays, values, extra) {
  out <- .ml_function_outputs(path, arrays, values, extra)
  if (length(out) == 1L) out[[1L]] else out
}

# The call of `.ml_function_call`, its visible outputs ALWAYS as a named list (an output absent for these values is
# not in it): the conformance replay (tests/testthat/test-function-conformance.R) reads each output by name.
.ml_function_outputs <- function(path, arrays, values, extra) {
  id <- .ml_function_ids[[path]]
  if (is.null(id)) {
    id <- .Call(C_ml_function_find, path)
    assign(path, id, envir = .ml_function_ids)
  }
  arrays <- arrays[!vapply(arrays, is.null, logical(1))]
  if (length(extra) > 0L) {
    nm <- names(extra)
    if (is.null(nm) || any(nm == "")) {
      stop(sprintf("%s() takes its other arguments by name", sub(".*\\.", "", path)), call. = FALSE)
    }
  }
  given <- c(values, extra)
  types <- .ml_functions[[path]]$values
  v <- .ml_values(path, given, if (is.null(types)) character(0) else types, readings = NULL)
  # names() of an empty list is NULL; the glue takes a character vector for every count, zero included
  array_keys <- if (length(arrays) == 0L) character(0) else names(arrays)
  out <- .Call(C_ml_function_call, id, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts, v$tuples, v$handles,
               array_keys, lapply(arrays, .ml_function_array))
  out <- lapply(out, .ml_function_output)
  out[!vapply(out, is.null, logical(1))]
}

# ---- load-time check -----------------------------------------------------------------------------------------

.onLoad <- function(libname, pkgname) {
  # Refuses a libmojolearn_core of another C API version or another estimator schema (its message names both)
  # before any model is made.
  .Call(C_ml_abi_check, .ml_schema_hash)
  # the tidymodels engine and the generics::fit method (R/tidymodels.R): registered when parsnip / generics load
  .ml_tidymodels_onload(pkgname)
  invisible(NULL)
}

# ---- the column and the identity digest (ABI 7, lane CAPI-DEVICES) -------------------------------------------

#' The identity digest of a fitted model
#'
#' 64 lowercase hex digits over the fitted state (mojolearn_member_digest: the core's fitted digest). In identical
#' mode the same fit gives the same digest on the CPU and on every GPU.
fitted_digest <- function(model) .Call(C_ml_digest, .state(model))

#' The column this package runs on
#'
#' The device, vendor and numeric mode of the core library the package was installed against (MOJOLEARN_LIB_NAME,
#' r/mojolearn/configure): every model is made, fitted and called there.
mojolearn_column <- function() .Call(C_ml_column)

# ---- explicit save / restore ---------------------------------------------------------------------------------

#' Save a fitted model's native state as plain R data
#'
#' saveRDS() of a model writes its external pointer without the address, so the restored model is refused. This
#' pair is the supported way: every fitted block of the core's state is exported (mojolearn_member_export by
#' index) into raw vectors that saveRDS() writes like any R data; the model's named values come back with it.
#'
#' @return a `mojolearn_saved_state`. The block bytes are in this machine's byte order and the core's C API version
#'   is recorded: restore on a machine of the same byte order, with a library of the same C API version.
mojolearn_save_state <- function(model) {
  if (!inherits(model, "mojolearn_model")) stop("model must be a mojolearn model", call. = FALSE)
  native <- .Call(C_ml_save, .state(model))
  # a fit on labels keeps its classes in the core, not in the exported blocks: save them beside the blocks (text
  # labels: the classes_ read after the fit, a character vector; numbers: classes_ as doubles)
  labels <- if (!is.null(model$classes)) model$classes else if (isTRUE(model$core_labels)) {
    as.double(attribute(model, "classes_"))
  } else NULL
  model$state <- NULL
  structure(list(model = model, native = native, labels = labels), class = "mojolearn_saved_state")
}

#' Bring back a model saved by mojolearn_save_state()
#'
#' A new core state is made BY NAME from the saved model's named values and every saved block is imported into it
#' (mojolearn_member_import; the last block completes it).
mojolearn_restore_state <- function(saved) {
  if (!inherits(saved, "mojolearn_saved_state")) {
    stop("saved must come from mojolearn_save_state()", call. = FALSE)
  }
  n <- saved$native
  abi <- .Call(C_ml_abi_check, .ml_schema_hash)
  if (!identical(as.integer(n$abi), as.integer(abi))) {
    stop(sprintf("this state was saved with C API version %d; the loaded library has version %d",
                 as.integer(n$abi), as.integer(abi)), call. = FALSE)
  }
  model <- saved$model
  v <- .ml_values(model$estimator, model$params)
  model$state <- .Call(C_ml_restore, model$estimator, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts,
                       v$tuples, n$classes, n$blocks)
  # the labels the saved fit took (numbers, or text as TEXT), given back to the core (else the restored model would
  # predict codes and serve no classes_)
  if (!is.null(saved$labels)) .Call(C_ml_labels_restore, model$state, saved$labels)
  model
}

print.mojolearn_saved_state <- function(x, ...) {
  cat(sprintf("<mojolearn saved %s state>: %d blocks, C API version %d; mojolearn_restore_state() brings it back\n",
              x$model$estimator, length(x$native$blocks), as.integer(x$native$abi)))
  invisible(x)
}
