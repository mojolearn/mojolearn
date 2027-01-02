# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE R ADAPTER'S RUNTIME (hand-written, generic; lane ADAPTER-GEN). Every estimator function and the
# per-estimator data it reads are GENERATED from capi/mojolearn_api.json into R/estimators_generated.R
# (python3 tools/ops/gen_adapters.py --lang r). This file names no estimator, parameter, default, choice or
# attribute storage: the core makes each model BY NAME from named values (its defaults, checks, refusal texts and
# stages: the R error carries the core's text), fits and calls it by operation, and reads its attributes by name,
# through the generic glue src/mojolearn_glue.c. What stays here is R's idiom only: R values sorted into the core's
# value kinds, data frames to matrices (the core casts R's column-major doubles and writes R's outputs: ABI 6),
# labels handed to the core as they are (text packed once by the glue, numbers as doubles: the core encodes them and
# keeps classes_; ABI 9 amended) and a text fit's predicted class index looked up in classes_ as an R factor, S3
# dispatch, and the external-pointer lifetime.
# THREADS (capi/mojolearn_core.h "THREADS", ABI 10): R calls the core from its one main thread only, one call at a
# time, so one state is never used by two threads, and the ONE PROCESS-WIDE LOCK the header asks for every kind
# without MOJOLEARN_GIL_FREE and every function (decision (b)) is R's single thread itself; the package holds no lock
# and starts no thread.

#' Fit a model
#'
#' @param .model an unfitted model from one of the estimator functions.
#' @param ... the data: `X` (and `y`, `sample_weight` where the estimator takes them).
#' @return a NEW fitted model; `.model` itself is unchanged, except a built model (`.ml_new_state_model`, an in-place
#'   method's): that one is fitted on its own state, which the returned model shares (`.ml_fit`).
# lane w80-r-adapter (FOLLOWUPS w65-r-last2): R matches a named argument to a formal before `...` exactly or by
# PREFIX, in the generic first (UseMethod dispatches on what the generic's first formal took), so a method keyword
# `mode` or `m` (a prefix of `model`) passed to fit(est, X, y, mode = ...) took the model formal and the model went into
# `...`, as set_params' did (cpc1-0009). Every generic of this file and its mojolearn_model method takes `.model` first,
# as set_params, `.ml_apply_any` and the generated generics do: no keyword's name is a prefix of a dotted name. Called
# positionally as before; nothing else changes (one assignment per call where the body names `model`)
fit <- function(.model, ...) UseMethod("fit")

#' Predict class probabilities
predict_proba <- function(.model, ...) UseMethod("predict_proba")

#' Map transformed data back to the original space
inverse_transform <- function(.model, ...) UseMethod("inverse_transform")

#' Fit, then predict the training rows in the same call
fit_predict <- function(.model, ...) UseMethod("fit_predict")

#' Fit, then transform the training rows in the same call
fit_transform <- function(.model, ...) UseMethod("fit_transform")

#' The estimator's default score on data
score <- function(.model, ...) UseMethod("score")

#' One more batch of training data over the model's state (Python's partial_fit)
partial_fit <- function(.model, ...) UseMethod("partial_fit")

#' Cluster centers of a fitted clustering model
centers <- function(.model, ...) UseMethod("centers")

# ---- the core's ABI words (capi/mojolearn_core.h; generated into R/estimators_generated.R from the manifest) --

.ml_bit <- function(mask, bit) bitwAnd(as.integer(mask), as.integer(bit)) != 0L

# ---- argument checks (R types and shapes only; no value policy: the core refuses values) -----------------

# X is checked for TYPE and RANK only. NA / NaN / Inf are passed through to the core unchanged (the core refuses or
# accepts them as it does for every adapter, in its own words); the column count is the
# core's to compare. A data frame (a tibble and a grouped_df are data frames) is read in its column order: double,
# integer and logical columns (TRUE 1, FALSE 0: R's own as.matrix / model.matrix reading, and the Python adapter's
# for a boolean column); a data frame is THE TABLE X (`.ml_table`, R/frames.R: lane forms-c, lent to the core column by
# column), of numbers or with character and factor columns; any other column (Date, date-time, list, bit64::integer64, a
# matrix column) is refused naming the column. Row names, when the table has its own, stay on the matrix (or the
# table) and so on every output (.ml_output).
# (lane del-g2, core12: the `table` argument is deleted: a table X goes for every method and the core refuses it in its
# words for a method that takes X as an array, SchemaMethod.x_table)
.check_x <- function(X, arg = "X") {
  # ABI 10 (decision (g)): a sparse matrix of the Matrix package (dgCMatrix, dgRMatrix, dgTMatrix and their pattern
  # forms) goes to the core AS IT IS, its slots read in place by the glue (src/mojolearn_glue.c `ml_sparse`: no copy);
  # the glue names any other S4 class in its refusal, and the core refuses sparse X where the method takes none
  if (isS4(X)) return(X)
  # lane interchange (capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE"): Arrow columns as R's nanoarrow
  # hands them over (nanoarrow_array objects: nanoarrow::as_nanoarrow_array() of an arrow or nanoarrow column), one or
  # a list of them, are THE TABLE X: the glue passes each one's ArrowArray / ArrowSchema through (src/mojolearn_glue.c
  # `ml_table`), the core reads them. Nothing is converted here
  if (inherits(X, "nanoarrow_array")) X <- list(X)
  if (is.list(X) && !is.data.frame(X) && length(X) > 0L &&
      all(vapply(X, inherits, logical(1), "nanoarrow_array"))) {
    class(X) <- unique(c("mojolearn_table", class(X)))
    return(X)
  }
  # a rank-3 array (rows x steps x features: a sequence model's X) is the core's MOJOLEARN_X_STEPS form (`.ml_x3`);
  # thin5-g2: an array of any higher rank goes as R holds it too (the glue's ml_x: one strided descriptor), the core
  # taking it in the method's x form (x_lead_rows, x_any_rank) or refusing its rank in its words (was refused here)
  if (is.array(X) && length(dim(X)) >= 3L) return(X)
  if (is.data.frame(X)) {
    kinds <- vapply(X, .ml_column_kind, character(1))
    # lane forms-c (ABI 15, THE TABLE X): the text and factor columns gradient boosting reads as categories
    # (cat_features); any other estimator's core refuses such a column in words
    cells <- kinds %in% .ml_table_kinds
    bad <- nzchar(kinds) & !cells
    if (any(bad)) {
      stop(sprintf(paste0("%s: every column must be numeric, logical, character or a factor; %s. Convert %s first ",
                          "(for example as.numeric() or as.character())"),
                   arg, paste(sprintf("column '%s' is %s", names(X)[bad], kinds[bad]), collapse = "; "),
                   if (sum(bad) == 1L) "it" else "them"), call. = FALSE)
    }
    # lane w711a: a data frame of numbers goes as its columns too, lent as R holds them; the core reads them as the matrix
    # they spell, in their own type (as.matrix, a copy of every column here, is deleted). (No columns: nothing to lend)
    if (!length(X)) return(matrix(numeric(0), nrow(X), 0L))
    class(X) <- unique(c("mojolearn_table", class(X)))
    return(X)
  }
  if (!is.matrix(X)) {
    # thin4-g2 (thin3-core rows 23 / D2: MOJOLEARN_FEATURES_VECTOR): a VECTOR X (double, integer or logical, no dim)
    # goes as R holds it, a rank-1 X (the glue's ml_x: one rank-1 strided descriptor, sized with
    # MOJOLEARN_FEATURES_VECTOR); the core reads it in the method's vector form (one row or one column) and refuses
    # it, in its words, for a method that takes none, as Python's 1-D X. (Deleted: R's own refusal of every vector X,
    # a difference from Python the inventory found.)
    # (a bit64::integer64 vector too: the glue lends its words as int64, its NA flagged for the core)
    if ((is.double(X) || is.integer(X) || is.logical(X) || is.complex(X) || is.raw(X)) && is.null(dim(X)) &&
        !is.factor(X)) {
      return(X)
    }
    stop(sprintf("%s must be a numeric matrix or a data frame of numeric columns; got %s",
                 arg, paste(class(X), collapse = "/")), call. = FALSE)
  }
  # (a bit64::integer64 matrix goes as any int64 X: the glue's ml_x lends its words as MOJOLEARN_DTYPE_I64 with
  # MOJOLEARN_STRIDED_INT_NA, the core casts it once and reads its NA. Was refused here, the only adapter that did)
  # (lane last-g2: a complex X goes too, R's Rcomplex pairs described as C128 by the glue; the core takes it for a
  # method of complex X and refuses it for any other in its words. Was refused here for every estimator)
  # lane w54-r (run ea51e7676f, the tanimoto fingerprint cases: "got storage mode 'raw'"): a raw matrix is R's bytes,
  # passed as uint8 (the glue's ml_x), Python's uint8 X; the core takes or refuses it in its words
  if (!(is.double(X) || is.integer(X) || is.logical(X) || is.complex(X) || is.raw(X))) {
    stop(sprintf("%s must be numeric (double, integer, logical, complex or raw); got storage mode '%s'%s",
                 arg, storage.mode(X), if (is.character(X)) ": encode text as numbers first" else ""), call. = FALSE)
  }
  # the core takes R's column-major doubles as they are (one cast in the core, ABI 5), and an integer or logical
  # matrix as R's own int32 (lane old-python-core r3 NA: the glue lends it with MOJOLEARN_STRIDED_INT_NA and the CORE
  # reads TRUE / FALSE as 1 / 0 and NA as NaN; the double copy made here before is gone)
  X
}

# X of rank 3 (rows x steps x features: R's array, column-major) and its step count (capi/mojolearn_core.h
# MOJOLEARN_X_STEPS): the array itself, which the glue (src/mojolearn_glue.c `ml_x`) passes as one strided descriptor
# of rank 3 for the core's one conversion (lane adapters-cost: no aperm copy). A matrix: as it is, steps 0. The
# callers keep a rank-3 X's dimnames off the column names (they name steps, not features).
.ml_x3 <- function(X) {
  if (is.null(X) || isS4(X) || length(dim(X)) < 3L) return(list(X = X, steps = 0))
  d <- dim(X)
  if (!is.numeric(X) && !is.logical(X) && !is.complex(X)) {
    stop(sprintf("X of rank %d must be numeric", length(d)), call. = FALSE)
  }
  if (length(d) > 3L) return(list(X = X, steps = 0))  # (thin5-g2: no steps word: the core reads the descriptor)
  # lane adapters-cost: the array AS R HOLDS IT (the glue's ml_x describes it to the core, which converts it once; the
  # aperm copy into the X3 columns is gone). An integer or logical array goes as R's int32 too (lane old-python-core r3
  # NA: MOJOLEARN_STRIDED_INT_NA, the core reads NA as NaN), as `.check_x` does for a matrix; no array is copied here.
  list(X = X, steps = d[[2L]])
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

# A numeric or logical vector (or one-column matrix: R's idiom of a vector), AS R HOLDS IT: the glue describes it
# (`ml_weights`) and the core converts it once and compares its length with X. (Lane last-g2: the `as.double` copy is
# deleted.)
.check_vector <- function(v, arg) {
  # lane w37-audit: a matrix sample_weight goes to the core with its shape (src/mojolearn_glue.c `ml_weights`), which
  # takes it for a sequence estimator (one weight a step) and refuses it for any other naming the shape; was refused
  # here as "not a vector" (an adapter's own check)
  if (!(is.numeric(v) || is.logical(v)) || inherits(v, "integer64") || length(dim(v)) > 2L) {
    stop(sprintf("%s must be a numeric vector", arg), call. = FALSE)
  }
  v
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
# of them) is ONE TREE value (`.ml_tree`; ABI 14), checked by the core in the construction itself.
.ml_nested_state <- function(model) {
  if (!is.null(model$state) && isTRUE(.Call(C_ml_is_live, model$state))) model$state else .ml_state_new(model)
}

.ml_is_model <- function(v) inherits(v, "mojolearn_model")

.ml_is_pair <- function(v) is.list(v) && length(v) == 2L && is.character(v[[1L]]) && length(v[[1L]]) == 1L &&
  (.ml_is_model(v[[2L]]) || identical(v[[2L]], "drop") || identical(v[[2L]], "passthrough"))

# A reserved keyword of texts this runtime adds itself (X's column names as "feature_names_by_name", partial_fit's text
# classes): a list of texts even of one (`.ml_values` sends it as TEXTS), no parameter's type reading it.
.ml_texts <- function(x) structure(as.character(x), class = "mojolearn_texts")

# A cv's rows (audit w90a-seq of lane w80a-r): explicit folds list(list(train, test), ...) hold ROW NUMBERS, and R's
# own index vectors often carry names (which() on a named mask, a subset of a named vector). Since lane w80a-r a named
# numeric vector inside a nested value is a dict node (R's other map, `.ml_tree`), so such a fold side went as a
# mapping where the core reads row numbers (and a named vector given alone went as a dict, `.ml_values` below). A cv
# takes no mapping: its atomic vectors go without their names (the list structure, a model, a list's own names and any
# classed value are kept as given). Once per construction or call: the walk is over the value's nodes; a named vector
# is copied once without its names (R's `unname`).
.ml_unname_rows <- function(x) {
  if (.ml_is_model(x) || is.object(x)) return(x)
  if (is.list(x)) return(lapply(x, .ml_unname_rows))  # driver-loop: over the value's nodes (its structure)
  if (is.atomic(x) && !is.null(names(x))) return(unname(x))
  x
}

.ml_values <- function(estimator, params, readings = .ml_spec(estimator)$readings) {
  # POSITIONS GIVEN IN (orchestrator decision, audit-a3-r; lane wiring-core: no adapter shifts an index): a parameter
  # whose integers are positions (the manifest's "positions": a GBDT's categorical_features column indices) is sent AS
  # GIVEN, from 1, and the core takes it from the base: a construction's by "__index_base__", set_params' and a method's
  # keywords by the state's base (lane last-g2, core11 `_call_named_body`), a function's by "__index_base__"; `x[[i]]`'s
  # index too (core12: ParameterGrid's `ind` is a positions keyword). "No position" is the core's -1 in every base
  # (decided item 4): given as -1; R's NA is not mapped (thin6-g2: the NA -> 0 map is deleted). (Deleted, lane last-g2:
  # `pos_params`, the per-value BASE1 mark of a method keyword of positions; lane del-g2: the attr "ml_base1" scan and
  # its MOJOLEARN_VALUE_BASE1 mark, which core12 would shift twice.)
  # (lane adapters-thin K7 row 35: a delivered value sent as the named block only, `.ml_delivered_value`)
  if (length(params) > 0L) params <- params[!vapply(params, inherits, logical(1), "mojolearn_unsent")]
  n <-length(params)
  # names() of an empty list is NULL; the glue takes a character vector for every n, zero included
  keys <- if (n == 0L) character(0) else names(params)
  kinds <- integer(n)
  numbers <- double(n)
  integers <- double(n)
  bits <- logical(n)
  texts <- rep(NA_character_, n)
  tuples <- vector("list", n)
  handles <- vector("list", n)
  # (lane adopt-r-matlab, core-forms B1 / B3 / B4: the nested models given and the states sent for them, in order: the
  # record `.ml_state_new` keeps, by which `.ml_given` answers a handle the core gives back as the model it came from)
  sent <- list(states = list(), models = list())
  keep <- function(states, models) {
    sent$states <<- c(sent$states, states)
    sent$models <<- c(sent$models, models)
  }
  for (i in seq_len(n)) {
    key <- keys[[i]]
    v <- params[[i]]
    if (is.null(v)) {
      kinds[i] <- .ml_value_kinds[["None"]]
      next
    }
    reading <- if (is.null(readings) || is.na(readings[key])) "" else readings[[key]]
    if (identical(reading, "cv") || identical(key, "cv")) {
      # a cv's rows go without R's names (`.ml_unname_rows`): the schema's cv reading where the estimator's generated
      # entry carries it, and the parameter named cv where it carries none (a function's entry has no readings)
      v <- .ml_unname_rows(v)
    }
    # lane wire-gen (ABI 13, C52): a session tensor (a mojolearn_tensor, or its id) is an INT; a list of them (the
    # param's "list") a TENSORS value, its ids in `handles` (the glue's ml_handles_of)
    if (reading %in% c("tensor", "tensor_list") || inherits(v, "mojolearn_tensor")) {
      ids <- .ml_tensor_ids(v)
      if (identical(reading, "tensor_list") && (is.list(v) || length(ids) != 1L) && !inherits(v, "mojolearn_tensor")) {
        kinds[i] <- .ml_kind("tensors", 10L)
        handles[[i]] <- as.double(ids)
      } else {
        kinds[i] <- .ml_value_kinds[["int"]]
        numbers[i] <- as.double(ids[[1L]])
        integers[i] <- as.double(ids[[1L]])
      }
      next
    }
    # (ABI 13, A3.3: a list of byte strings that may hold NUL: an R list of raw vectors, a BYTES value)
    if (is.list(v) && length(v) > 0L && all(vapply(v, is.raw, logical(1)))) {
      kinds[i] <- .ml_kind("bytes", 15L)
      handles[[i]] <- v
      next
    }
    if (inherits(v, "mojolearn_tree")) {
      # lane adapters-thin (K5): digest(value)'s ONE TREE, already laid out (`.ml_digest_tree`)
      kinds[i] <- .ml_kind("tree", 16L)
      # (thin4-g2: a 4th part, digest's raw BYTES leaves by node, where the value holds any: the glue packs them)
      tuples[[i]] <- if (length(v$raws) > 0L) list(v$words, v$numbers, v$texts, v$raws) else
        list(v$words, v$numbers, v$texts)
      integers[i] <- length(v$numbers)
      if (length(v$states) > 0L) {  # (lane w885: a session function's arguments may hold a model)
        handles[[i]] <- v$states
        keep(v$states, v$models)
      }
      next
    }
    if (identical(reading, "param_grid")) {
      # ABI 14 (core-params row 22; lane adapters2): a param_grid is ONE TREE value (`.ml_tree`): the core checks every
      # candidate against the nested estimator's parameter in its words (no entry-by-entry grid calls)
      # (lane thin8-g2: a candidate's double goes UNTYPED; the nested estimator's value types are no longer read here)
      t <- .ml_tree(key, v)
      kinds[i] <- .ml_kind("tree", 16L)
      tuples[[i]] <- list(t$words, t$numbers, t$texts)
      integers[i] <- length(t$numbers)
      if (length(t$states) > 0L) {
        handles[[i]] <- t$states
        keep(t$states, t$models)
      }
      next
    }
    if (.ml_is_model(v)) {
      kinds[i] <- .ml_value_kinds[["estimator"]]
      handles[[i]] <- .ml_nested_state(v)
      keep(list(handles[[i]]), list(v))
      next
    }
    # (a list counts as estimators only when at least one element IS a model: a plain list of the words "drop" /
    # "passthrough" stays the list value it was before ABI 9; audit P3-W1-AUDIT). Each item is a model or a word, a
    # (name, model) pair, or a named list's element. ABI 15 (lane adapters-thin, K7 row 36): the names are sent AS
    # GIVEN ("" for an unnamed item); the core decides all-or-none in its words.
    if (is.list(v) && length(v) > 0L) {
      items <- lapply(v, function(e) if (.ml_is_pair(e)) e[[2L]] else e)
      is_item <- function(e) .ml_is_model(e) || identical(e, "drop") || identical(e, "passthrough")
      # ((name, item) pairs or a named list count whenever every item is a model or a word, all "drop" included: the
      # core answers scikit-learn's all-dropped words; a plain unnamed list counts only with one model in it)
      paired <- all(vapply(v, .ml_is_pair, logical(1))) || (!is.null(names(v)) && all(nzchar(names(v))))
      if ((paired || any(vapply(items, .ml_is_model, logical(1)))) && all(vapply(items, is_item, logical(1)))) {
        given <- if (is.null(names(v))) rep("", length(v)) else names(v)
        nm <- vapply(seq_along(v), function(k) if (.ml_is_pair(v[[k]])) v[[k]][[1L]] else given[[k]], character(1))
        kinds[i] <- .ml_value_kinds[["estimator_list"]]
        handles[[i]] <- lapply(items, function(e) if (.ml_is_model(e)) .ml_nested_state(e) else e)
        made <- vapply(items, .ml_is_model, logical(1))
        keep(handles[[i]][made], items[made])
        if (any(nzchar(nm))) tuples[[i]] <- nm  # (the names as they are: the glue packs and describes them)
        next
      }
    }
    if (inherits(v, "integer64") && length(v) == 1L && is.null(dim(v))) {
      # bit64's int64 (one element): an INT, its exact bits; its NA (no value) the core's OBJECT "NA", refused at the
      # parameter's stage in the core's words (was refused by the glue)
      if (is.na(v)) {
        kinds[i] <- .ml_value_kinds[["object"]]
        texts[i] <- "NA"
        next
      }
      kinds[i] <- .ml_value_kinds[["int"]]
      integers[i] <- unclass(v)
      bits[i] <- TRUE
      next
    }
    if (is.numeric(v) && !is.null(names(v)) && is.null(dim(v)) && !inherits(v, "integer64")) {
      # a named numeric vector is a mapping (R's names are its keys): ONE TREE whose root is a dict node (`.ml_tree`:
      # each name a key node, then its value node); the core reads it as the DICT value and refuses it in the
      # parameter's words where the type takes none (lane core12; lane adopt-r-matlab: no longer chosen by the value type)
      t <- .ml_tree(key, as.list(v))
      kinds[i] <- .ml_kind("tree", 16L)
      tuples[[i]] <- list(t$words, t$numbers, t$texts)
      integers[i] <- length(t$numbers)
      next
    }
    if ((is.numeric(v) || is.logical(v)) && !is.factor(v) && (length(v) != 1L || !is.null(dim(v)))) {
      # lane adopt-r-matlab (core-forms B5): ONE NUMERIC CONTAINER, UNTYPED: a vector or a matrix as R holds it (doubles,
      # R integers with their NA, R's logicals as BOOL32, a bit64::integer64's exact words) described by the glue as one
      # mojolearn_strided (MOJOLEARN_VALUE_NUMBERS | MOJOLEARN_VALUE_STRIDED | MOJOLEARN_VALUE_UNTYPED); the CORE reads
      # it by the parameter's stated type: a mask (INTEGERS | BOOLS) from logicals, exact INTEGERS from integers, an
      # ARRAY (rank 1 a vector, rank 2 a matrix), a tuple / list's NUMBERS, positions as whole numbers, refused in the
      # parameter's words otherwise. (Deleted: the manifest's value type read here to choose ARRAY, NUMBERS, INTEGERS
      # or a BOOLS mask, the bools_mask / integers / array / tuple branches.)
      # lane w51-adapters: a 1-d array (`array(x, 1)`) is a vector, R's way to give an array, tuple or list of ONE
      # element (a plain length-1 vector is one number, below); the glue describes it rank 1. Was refused with a rank-2
      # check, so no value of one element could be sent (GaussianMixture's weights_init, NLME's sigma, a one-item
      # cat_features / groups / continuous_cols)
      # lane w54-r (run ea51e7676f, BatchFeed's rank-4 batches): an array of rank 3 .. 8 goes too, one descriptor of its
      # rank (the glue); the core takes the rank the parameter takes and refuses another in its words. Deleted: R's own
      # refusal of a rank above 2, an adapter check
      kinds[i] <- bitwOr(as.integer(.ml_value_kinds[["tuple"]]), 64L + 1024L)
      tuples[[i]] <- if (inherits(v, "integer64")) unclass(v) else v
      bits[i] <- inherits(v, "integer64")
      numbers[i] <- if (length(dim(v)) == 2L) ncol(v) else 0
      integers[i] <- length(v)
      next
    }
    if (is.character(v) && is.null(dim(v)) && (length(v) != 1L || inherits(v, "mojolearn_texts"))) {
      # ABI 16 (lane w663, task L2): a LIST OF TEXTS (Harmony's reference values, a categories list, a partial_fit's
      # text classes, an index's names) as ONE TEXT COLUMN: the values as they are, packed once by the glue into their
      # bytes and int64 offsets (`ml_text_column`), width 8 in numbers[i]; the core checks the kind. A reserved keyword
      # of texts this runtime adds itself (feature_names_by_name, partial_fit's classes) is marked "mojolearn_texts"
      # (`.ml_texts`): a list even of one, as no parameter type reads it
      kinds[i] <- .ml_value_kinds[["text_column"]]
      tuples[[i]] <- as.vector(unclass(v))
      numbers[i] <- 8
      next
    }
    if (is.list(v) && !is.data.frame(v)) {
      # ABI 14 / 15 (lane adapters-thin, K7 rows 7, 8): any other nested value (a list of lists, a named list of mixed
      # values, explicit folds list(list(train, test), ...)) is ONE TREE value (`.ml_tree`), sent as given (R's rows
      # count from 1); the core recognises explicit folds and shifts their rows once by the CALL's base (lane core12:
      # the state's base, or the construction's / function's "__index_base__" 1). (Deleted: `.ml_is_side`,
      # `.ml_is_fold_pairs`, `.ml_fold_words`: the folds detection and THE FOLDS WORDS; lane del-g2: the
      # MOJOLEARN_VALUE_BASE1 mark on the TREE.)
      t <- .ml_tree(key, v)
      kinds[i] <- .ml_kind("tree", 16L)
      tuples[[i]] <- list(t$words, t$numbers, t$texts)
      integers[i] <- length(t$numbers)
      if (length(t$states) > 0L) {
        handles[[i]] <- t$states
        keep(t$states, t$models)
      }
      next
    }
    if (!is.atomic(v) || length(v) != 1L || !is.null(dim(v)) || !(is.logical(v) || is.numeric(v) || is.character(v))) {
      stop(sprintf("%s: %s of length %d is not one parameter value (a number, a string, TRUE / FALSE or NULL)",
                   key, paste(class(v), collapse = "/"), length(v)), call. = FALSE)
    }
    # lane w51-adapters (job 0105: "power is NA", "dt is NA" for a NaN the case gives): NaN is a double value (Python's
    # float('nan')), sent as it is; the core refuses it in the parameter's words. Only NA is no value
    if (is.na(v) && !(is.double(v) && is.nan(v))) {
      # NA (no value): the core's OBJECT "NA", refused at the parameter's stage in the core's words, as any value the
      # parameter does not take (was refused here in R's own words)
      kinds[i] <- .ml_value_kinds[["object"]]
      texts[i] <- "NA"
      next
    }
    if (is.logical(v)) {
      kinds[i] <- .ml_value_kinds[["bool"]]
      numbers[i] <- if (v) 1 else 0
      integers[i] <- numbers[i]
    } else if (is.character(v)) {
      # (lane adopt-r-matlab, core-forms B5: ONE text, UNTYPED: the core makes it a list of one where the parameter's
      # type takes texts and not a str, get_feature_names_out's input_features; was the manifest's value type read here)
      kinds[i] <- bitwOr(as.integer(.ml_value_kinds[["str"]]), 1024L)
      texts[i] <- v
    } else if (is.integer(v)) {
      kinds[i] <- .ml_value_kinds[["int"]]
      numbers[i] <- as.double(v)
      integers[i] <- as.double(v)
    } else {
      # ABI 15 (lane adapters-thin, K7 row 25): R's double is UNTYPED (8 is a double): a FLOAT marked
      # MOJOLEARN_VALUE_UNTYPED, and the core applies the int-or-float rule by the parameter's value type (moved there
      # verbatim: a whole double is an int where the type takes an int and either no float or |v| > 1). (Deleted: that
      # rule here. Inside a TREE R keeps its own reading: open decision 3.)
      kinds[i] <- bitwOr(as.integer(.ml_value_kinds[["float"]]), 1024L)
      numbers[i] <- v
    }
  }
  list(keys = keys, kinds = kinds, numbers = numbers, integers = integers, bits = bits, texts = texts, tuples = tuples,
       handles = handles, sent = sent)
}

# A NESTED VALUE as ONE TREE (ABI 14, capi/mojolearn_core.h MOJOLEARN_VALUE_TREE; lane adapters2): its nodes in
# pre-order, each two structure words (kind | count << 8, and the exact int or the position of a nested model in
# `states`), a number and a text: NULL None, TRUE / FALSE a bool, a string a str, an R integer an int, an R double a
# FLOAT marked MOJOLEARN_VALUE_UNTYPED (the core's int-or-float rule, lane thin8-g2), a named list a dict (each key node then its value node), an unnamed list or a vector of other
# than one element a list, a model a nested estimator (its state in `states`; the glue lays its handle in). Structure
# only, never data: the walk is over the value's nodes.
# ABI 15 (lane adapters-thin, K5 row 6): `leaves` (digest(value) only, `.ml_digest_tree`) takes ANY R value: a raw
# vector is MOJOLEARN_TREE_BYTES (its lower-case hex), a numeric / logical vector of other than one element (or with
# dims) an ARRAY node (item k of `items`, passed as it is), a result object (class "mojolearn_result") a
# MOJOLEARN_TREE_RECORD (its Python class, then every field as a key node and its value node), a length-one integer an
# int and a length-one double a float (R's own types, as the digest read them), any other value MOJOLEARN_TREE_OTHER
# (its class). The core writes the structure text. (Deleted: `.ml_digest_parts`, the structure encoder; its reading of
# every value is kept in the `leaves` branch, in its order: thin-g2 audit.)
# A TEXT node's word 2 (its UTF-8 byte length + 1, capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH") is written by
# the glue from the bytes it packs (src/mojolearn_glue.c, the TREE branch), so it is 0 here; an R string holds no NUL.
.ml_tree <- function(key, x, leaves = FALSE) {
  words <- double(0)
  numbers <- double(0)
  texts <- character(0)
  states <- list()
  models <- list()
  items <- list()
  raws <- list()  # (digest's BYTES leaves by node: the raw vector, sent as it is)
  vk <- .ml_value_kinds
  node <- function(x) {  # driver-loop: over the value's nodes (its structure)
    j <- length(numbers) + 1L
    numbers[j] <<- 0
    texts[j] <<- ""
    kind <- 0
    count <- 0
    exact <- 0
    record <- NULL
    if (leaves) {
      # digest(value) (thin-g2 audit): the old encoder's reading (`.ml_digest_parts` at ff270fa293), branch for branch
      # in its order, so every value keeps the digest it had: a length-one logical (NA as FALSE, as isTRUE read it),
      # integer or double (a double's NA kept: its bits; a Date a double) and a length-one string are scalars (an
      # integer or character NA is an OTHER node "NA", which the core refuses in its words, never the text "NA" a real
      # "NA" digests as; was refused here); then raw, numeric / logical arrays, result objects, a list with names a dict
      # (an empty name a key too; a model is its fields), any other list or a character vector a list, anything else
      # (a factor, a Date vector) OTHER. The node words below are the TREE's; the core writes the structure text.
      one <- length(x) == 1L && is.null(dim(x))
      if (is.null(x)) {
        kind <- vk[["None"]]
      } else if (is.logical(x) && one) {
        kind <- vk[["bool"]]
        numbers[j] <<- if (isTRUE(x)) 1 else 0
      } else if ((is.integer(x) || is.character(x)) && one && is.na(x)) {
        # an integer or character NA (no value): an OTHER node "NA", refused by the core in its words (was refused
        # here; a real "NA" text stays a text, so the two never digest alike)
        kind <- 27  # MOJOLEARN_TREE_OTHER
        texts[j] <<- "NA"
      } else if (is.integer(x) && one) {
        kind <- vk[["int"]]
        exact <- x
        numbers[j] <<- as.double(x)
      } else if (is.double(x) && one) {
        kind <- vk[["float"]]
        numbers[j] <<- as.vector(unclass(x))
      } else if (is.character(x) && one) {
        # (lane w675, item 2: the ONE rule of a length-one vector, `one`, as for the numbers above: with a dim,
        # as.array("a"), it is a list of one string, below, as the other languages' ["a"]; it was a string at any dim)
        kind <- vk[["str"]]
        texts[j] <<- enc2utf8(as.vector(x))
      } else if (is.raw(x)) {
        # thin4-g2 (thin3-core, MOJOLEARN_TREE_BYTES with word 2 = its byte count + 1): the bytes RAW (the glue packs
        # them and sets word 2), the core writes their hex: the same digest. (Deleted: the hex text written here.)
        kind <- 24  # MOJOLEARN_TREE_BYTES
        raws[[j]] <<- x
      } else if (is.numeric(x) || is.logical(x)) {
        items[[length(items) + 1L]] <<- x
        kind <- 23  # MOJOLEARN_TREE_ARRAY
        exact <- length(items) - 1L
      } else if (inherits(x, "mojolearn_result")) {
        cls <- attr(x, "python_class")
        if (is.null(cls) || !nzchar(cls)) cls <- class(x)[[1L]]
        kind <- 26  # MOJOLEARN_TREE_RECORD
        count <- length(x)
        texts[j] <<- cls
        record <- x
      } else if (is.list(x) && !is.null(names(x))) {
        kind <- 22  # MOJOLEARN_TREE_DICT
        count <- length(x)
        record <- x
      } else if (is.list(x) || is.character(x)) {
        kind <- 20  # MOJOLEARN_TREE_LIST
        count <- length(x)
      } else {
        kind <- 27  # MOJOLEARN_TREE_OTHER
        texts[j] <<- class(x)[[1L]]
      }
    } else if (is.null(x)) {
      kind <- vk[["None"]]
    } else if (inherits(x, "mojolearn_tensor")) {
      # (lane w885) a session's tensor, told from a number: a function's argument, load_weights' pairs
      kind <- 28  # MOJOLEARN_TREE_TENSOR
      exact <- x$id
    } else if (inherits(x, "mojolearn_block_item")) {
      # (lane w897) an array of a session's call, in the call's array block (its place there, from 0)
      kind <- 23  # MOJOLEARN_TREE_ARRAY
      exact <- x$place
    } else if (.ml_is_model(x)) {
      states[[length(states) + 1L]] <<- .ml_nested_state(x)
      models[[length(models) + 1L]] <<- x  # (lane adopt-r-matlab: the given model beside its state, `.ml_given`)
      kind <- vk[["estimator"]]
      exact <- length(states) - 1L
    } else if (is.list(x) && !is.null(names(x)) && all(names(x) != "")) {
      kind <- 22  # MOJOLEARN_TREE_DICT
      count <- length(x)
      # lane w80-r-adapter (capi/mojolearn_core.h "A DICT NODE'S KEYS"): word 2 = 1, the keys are NAMES: R's only
      # map is a named list, whose keys are its names, always text; the core then reads a name that spells a number as
      # that numeric class (class_weight = list("0" = 1, "1" = 2) on labels 0 / 1), where a Python str key names none.
      # A fact of the language only, no decision; digest's tree (`leaves`) keeps word 2 = 0
      exact <- 1
    } else if (is.numeric(x) && !is.object(x) && is.null(dim(x)) && !is.null(names(x)) && all(nzchar(names(x)))) {
      # lane w80a-r: a NAMED numeric vector inside a nested value is R's other map, as `.ml_values` reads one given
      # alone (`as.list`): the same marked dict node, so a multi-output class_weight = list(c("0" = 1, "1" = 5), ...)
      # keeps its names (they were dropped: the vector went as a LIST of numbers, or one number)
      x <- as.list(x)
      kind <- 22  # MOJOLEARN_TREE_DICT
      count <- length(x)
      exact <- 1
    } else if (is.atomic(x) && is.matrix(x)) {
      # lane w709: a matrix inside a nested value (metric_params = list(V = V)) is the LIST of its rows, as Python's
      # list of lists (it went as one LIST of its elements, column by column, its two extents lost)
      m <- unname(x)
      x <- lapply(seq_len(nrow(m)), function(i) as.list(m[i, ]))
      kind <- 20  # MOJOLEARN_TREE_LIST
      count <- length(x)
    } else if (is.list(x) || (is.atomic(x) && length(x) != 1L)) {
      kind <- 20  # MOJOLEARN_TREE_LIST
      count <- length(x)
    } else if (is.na(x) && !(is.double(x) && is.nan(x))) {
      # NA (no value): an OTHER node "NA", refused by the core in its words where the value meets its parameter (was
      # refused here; NaN is a float, below, as at the top level)
      kind <- 27  # MOJOLEARN_TREE_OTHER
      texts[j] <<- "NA"
    } else if (is.logical(x)) {
      kind <- vk[["bool"]]
      numbers[j] <<- if (x) 1 else 0
    } else if (is.character(x)) {
      kind <- vk[["str"]]
      texts[j] <<- x
    } else if (is.numeric(x)) {
      # lane thin8-g2 (core8 g2 #4, core9 item 12): an R integer is an INT; an R double is a FLOAT marked
      # MOJOLEARN_VALUE_UNTYPED (1024, or-ed into the node's kind word): the core applies the int-or-float rule by the
      # nested parameter's value type (core/member_param_tree.mojo `tree_node_value`), reads a whole one as a fold's row
      # and writes it as a JSON int. (Deleted: the whole-double rule here, with the nested estimator's value types.)
      if (is.integer(x)) {
        kind <- vk[["int"]]
        exact <- x
      } else {
        kind <- bitwOr(as.integer(vk[["float"]]), 1024L)
      }
      numbers[j] <<- as.double(x)
    } else {
      stop(sprintf("%s: %s is not a value the core takes inside a nested value", key, paste(class(x), collapse = "/")),
           call. = FALSE)
    }
    words[2L * j - 1L] <<- kind + count * 256
    words[2L * j] <<- exact
    if (kind == 22 && is.null(record)) {
      for (k in names(x)) {
        node(k)
        node(x[[k]])
      }
    } else if (kind == 26 || kind == 22) {
      # (a result object's fields, and digest's dict: by position, every name as given, "" and repeats included)
      nm <- names(record)
      for (k in seq_along(record)) {
        node(if (is.null(nm)) "" else nm[[k]])
        node(record[[k]])
      }
    } else if (kind == 20) {
      for (e in if (is.list(x)) x else as.list(x)) node(e)
    }
  }
  node(x)
  list(words = words, numbers = numbers, texts = texts, states = states, models = models, items = items, raws = raws)
}

# digest(value)'s ONE TREE (lane adapters-thin K5; the generated digest sends it under its structure param and its
# arrays as the items list): `.ml_tree` with the leaf kinds, classed so `.ml_values` sends it as laid out.
.ml_digest_tree <- function(value) structure(.ml_tree("value", value, leaves = TRUE), class = "mojolearn_tree")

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

# lane w664: the `...` of a constructor whose first parameter takes its items as the arguments themselves (the
# manifest's class-level "varargs": sequential(nn_linear(4, 8), nn_relu(), numeric_mode = "identical"), as the torch
# package for R writes nn_sequential(...)). The UNNAMED arguments are the items, sent as ONE value under `name`: the
# list `.ml_values` sends as one estimator list of handles, the same C call as `layers = list(...)`. The list given by
# name instead (`listed`, when `given`) is sent as given, the list form's own call; both given are refused in the
# words every language's varargs form uses (lane w664a; was: the two lists joined). Nothing is sent when neither is
# given (the core's default holds); a NAMED extra is passed on, as `.ml_extra` passes it, so the core refuses an
# unknown name in Python's words. Paid once per construction; the items are declarations the core copies
# (temporaries are fine).
.ml_varargs <- function(cls, name, listed, given, ...) {
  dots <- list(...)
  nm <- names(dots)
  unnamed <- if (is.null(nm)) rep(TRUE, length(dots)) else !nzchar(nm)
  out <- dots[!unnamed]
  if (any(unnamed)) {
    if (given) {
      stop(sprintf("TypeError: %s() got %s twice: as the arguments and by name; give them once", cls, name),
           call. = FALSE)
    }
    out[name] <- list(unname(dots[unnamed]))
  } else if (given) {
    out[name] <- list(listed)
  }
  out
}

# (Deleted, lane adopt-r-matlab: `.ml_lend`, the MOJOLEARN_VALUE_LENT flag or-ed into a construction's or set_params'
# ARRAY values: since core-forms B5 R sends no ARRAY kind (every numeric container goes untyped and the core copies it
# once), so it flagged nothing; and the core kept a view of a dense float32 value only, which R never holds, so no R
# value was ever kept by pointer: no copy is added.)

# The named values of a CONSTRUCTION (lane thin8-g2, capi-root2 J3): every value as given and the reserved
# "__index_base__" 1 (as every function call sends it): the core takes the schema's position params from 1 once (-1 "no
# position" kept) and the state answers its positions from 1. (Deleted: the construction's position marks,
# MOJOLEARN_VALUE_BASE1 per position param.)
.ml_construct_values <- function(estimator, params) {
  .ml_values(estimator, c(params, list(`__index_base__` = 1L)))
}

# A new native state of the model's estimator from its named values (the core's NEW by name).
.ml_state_new <- function(model) {
  v <- .ml_construct_values(model$estimator, model$params)
  # ABI 9: `v$handles` holds the nested models' states (kept alive by `v` until the call returns: the core clones
  # them); a search's grid is one TREE value among them (ABI 14)
  state <- .ml_classed(.Call(C_ml_new_named, model$estimator, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts,
                             v$tuples, v$handles))
  if (length(v$sent$states) > 0L) {
    # (lane adopt-r-matlab, core-forms B1 / B3 / B4: the record of the models this state was made with, their state
    # words beside them, kept alive with it so no word is reused while the state lives; `.ml_given` answers a handle the
    # core gives back by it. One state-word read per nested model, once per construction that has any)
    attr(state, "ml_given") <- list(words = vapply(v$sent$states, function(s) .Call(C_ml_state_word, s), character(1)),
                                    models = v$sent$models, states = v$sent$states)
  }
  state
}

# ABI 9: the warnings the core kept for a fit (UMAP's n_neighbors truncation, a forest's ignored max_samples, ...),
# raised as R warnings with the Python warning's words, in Python's order (mojolearn_estimator_notice).
.ml_warn_notices <- function(state) {
  notes <- .Call(C_ml_notices, state)
  # (each with its Python warning class: the one warning loop `.ml_warn_all`, R/frames.R)
  .ml_warn_all(notes$text, notes$category)
}

# `call`, a fit's core call (`fit` FALSE: any other, as it is): when the core refuses it, the warnings its members gave
# before the refusal are raised first, then the refusal, as Python does.
.ml_fitting <- function(state, call, fit = TRUE) {
  if (!fit) return(call)
  tryCatch(call, error = function(e) {
    notes <- .Call(C_ml_refused_notices, state)
    if (!is.null(notes)) .ml_warn_all(notes$text, notes$category)
    stop(e)
  })
}

# adapters3 (wire6 W6-2, the per-call notice channel): a method call's answer the glue marked "ml_noticed" (the call
# made with MOJOLEARN_CALL_NOTICES answered MOJOLEARN_NOTICED: success, warnings left on the state) has its warnings
# raised here with their Python classes; the mark is dropped. An unmarked answer is returned as it is (an attribute
# read, no C call).
.ml_noticed <- function(out, state) {
  if (is.null(attr(out, "ml_noticed", exact = TRUE))) return(out)
  attr(out, "ml_noticed") <- NULL
  .ml_warn_notices(state)
  out
}

# The unfitted model of a generated estimator function. The constructor's checks (the schema's construct stage)
# run NOW, as the Python constructor's: the core makes a state from the named values and it is freed at once (one
# NEW and one FREE per R construction; no data is read). Every other check runs at fit, as in Python.
.ml_model <- function(estimator, params) {
  model <- structure(list(estimator = estimator, params = params, state = NULL,
                          n_features_in = NA_integer_, n_samples_fit = NA_integer_),
                     class = c(.ml_spec(estimator)$r_class, "mojolearn_model"))
  if (isTRUE(.ml_spec(estimator)$persistent)) {
    # lane wire-gen (ABI 13): an object whose state IS the object (an ops Session, a block, a tokenizer, a class with
    # no fit made from a saved model's fields: the manifest's admit / predict_only / named-constructor families):
    # the state made now is kept for the object's life (freed by its finalizer), never remade per call
    model$state <- .ml_state_new(model)
    if (identical(estimator, "Session")) return(.ml_session_modules(model))
    return(model)
  }
  .Call(C_ml_free, .ml_state_new(model))
  model
}

# ---- lane wire-gen (ABI 13; docs/plans/WIRE_WAVE1_CONTRACT.md G2): tensors, named constructors, the rich call ------

# The value kind `name` of the manifest's words, or its number in the header when the manifest has none yet.
.ml_kind <- function(name, number) {
  k <- .ml_value_kinds[name]
  if (is.null(k) || is.na(k)) number else unname(k)
}

# A session tensor: the session (the ops Session model whose state holds it) and its id (C52). Every operation of the
# session takes and returns these; the id is the core's, the R object only carries it.
.ml_tensor <- function(session, id) structure(list(session = session, id = id), class = "mojolearn_tensor")

print.mojolearn_tensor <- function(x, ...) {
  cat(sprintf("<mojolearn tensor %.0f of a %s>\n", x$id, x$session$estimator))  # (every digit: an id may be near 2^53)
  invisible(x)
}

# ---- lanes w885, w897: the library in an ops Session, as its references write it: s$fft$rfft(x, n = 8),
# s$signal$find_peaks(x, height = 0.5), s$PCA(n_components = 3)$fit(x). A session holds one entry a module and one a class
# (made once, with the session), each entry and each name read from one a function of the path so far; the core reads the
# path and binds the arguments.
.ml_session_names <- new.env(parent = emptyenv())

.ml_session_modules <- function(model) {
  if (is.null(.ml_session_names$modules)) {
    .ml_session_names$modules <- unique(sub("[.].*", "", c(names(.ml_functions), names(.ml_estimators))))
  }
  whole <- model
  new <- setdiff(.ml_session_names$modules, names(model))
  model[new] <- lapply(new, function(name) .ml_session_function(whole, name))
  model
}

.ml_session_function <- function(session, path, model = NULL) {
  force(model)
  structure(function(...) .ml_session_call(session, path, list(...), model), session = session, path = path,
            class = "mojolearn_session_function")
}

`$.mojolearn_session_function` <- function(x, name) {
  .ml_session_function(attr(x, "session", exact = TRUE), paste(attr(x, "path", exact = TRUE), name, sep = "."))
}

print.mojolearn_session_function <- function(x, ...) {
  cat(sprintf("<mojolearn %s of a Session>\n", attr(x, "path", exact = TRUE)))
  invisible(x)
}

# An estimator of a session (man/session_estimator.Rd): the session, its class and the tensor that is the estimator now, in
# an environment, so that fit() changes the object as it does the class's own. A fitted attribute is read when it is named.
.ml_session_estimator <- function(session, class, state) {
  structure(list2env(list(session = session, class = class, state = state), parent = emptyenv()),
            class = "mojolearn_session_estimator")
}

`$.mojolearn_session_estimator` <- function(x, name) {
  session <- .subset2(x, "session")
  class <- .subset2(x, "class")
  path <- paste(class, name, sep = ".")
  # (feature_names_in_: every class's, the names of the columns it was fitted on; no class's own list has it)
  if (name %in% c(.ml_spec(class)$attributes, "feature_names_in_")) return(.ml_session_call(session, path, list(), x))
  .ml_session_function(session, path, x)
}

print.mojolearn_session_estimator <- function(x, ...) {
  cat(sprintf("<mojolearn %s of a Session>\n", .subset2(x, "class")))
  invisible(x)
}

# THE ONE CALL a session makes of a function, a class or a class's member at `path`: the arguments as they were written, by
# position and by name; the core binds them. `model`: the session's estimator it was called on.
.ml_session_call <- function(session, path, args, model = NULL) {
  as_tree <- function(name, v) structure(.ml_tree(name, v), class = "mojolearn_tree")
  block <- new.env(parent = emptyenv())
  block$items <- list()
  nm <- names(args)
  if (is.null(nm)) nm <- rep("", length(args))
  given <- list(path)
  names(given) <- "function"
  if (!is.null(model)) args[] <- lapply(args, .ml_session_frame)
  args[] <- lapply(args, .ml_session_given, block = block)
  positional <- c(if (!is.null(model)) list(.subset2(model, "state")), unname(args[nm == ""]))
  if (length(positional) > 0L) given$positional <- as_tree("positional", positional)
  if (any(nm != "")) given$arguments <- as_tree("arguments", args[nm != ""])
  if (length(block$items) > 0L) given$arrays <- block$items
  got <- .ml_call_rich(session, "function", given)
  .ml_session_answer(session, model, got)
}

# A data frame given to an estimator of a session, with its columns' names: one of numbers as the matrix it is, any other
# column by column, one of texts or a factor as the list of its cells (NA: none). Layout only: the core keeps the names and
# reads the columns. Any other value as it is; so is a frame with a column of another kind (a date), which goes as a call
# without a session gives it.
.ml_session_frame <- function(a) {
  if (!is.data.frame(a) || length(a) == 0L) return(a)
  plain <- vapply(a, function(v) is.numeric(v) || is.logical(v), logical(1))
  texts <- vapply(a, function(v) is.character(v) || is.factor(v), logical(1))
  if (!all(plain | texts)) return(a)
  given <- if (all(plain)) list(as.list(names(a)), a) else list(Map(function(v, number) {
    if (number) as.array(v) else lapply(as.character(v), function(cell) if (is.na(cell)) NULL else cell)
  }, a, plain))
  names(given) <- c("@table", "@array")[seq_along(given)]
  given
}

# Whether a value is an array where a call takes one: numbers or logicals with an extent (one number alone is a number, and
# a named vector the mapping it is), or an array of a class `.ml_function_array` takes, a data frame or a factor among them.
.ml_session_array <- function(a) {
  if (inherits(a, c("integer64", "mojolearn_float", "mojolearn_dlpack", "data.frame", "factor"))) return(TRUE)
  if (isS4(a)) return(methods::is(a, "sparseMatrix"))
  (is.numeric(a) || is.logical(a) || is.complex(a)) &&
    (!is.null(dim(a)) || (length(a) != 1L && is.null(names(a))))
}

# An argument of a session's call: an array of the caller's an entry of the call's block, an object that stands for the array
# it holds (BFGS()) that array under the core's mark (autograd/function_bind.mojo "@held"), an estimator of the session the
# tensor it is, any other value as it is.
.ml_session_given <- function(a, block) {
  if (inherits(a, "mojolearn_object")) {
    given <- .ml_object_given[[attr(a, "kind", exact = TRUE)]]
    if (is.null(given)) stop(sprintf("a %s is not an array", attr(a, "kind", exact = TRUE)), call. = FALSE)
    held <- attr(a, "held", exact = TRUE)
    goes <- .ml_object_beside[[attr(a, "kind", exact = TRUE)]]  # (NULL: nothing goes with it)
    return(c(list("@held" = .ml_session_given(held[[given]], block)),
             lapply(goes$arrays, function(name) .ml_session_given(held[[name]], block)), goes$values))
  }
  if (inherits(a, "mojolearn_session_estimator")) return(.subset2(a, "state"))
  if (.ml_session_array(a)) {
    block$items[[length(block$items) + 1L]] <- a
    return(structure(list(place = length(block$items) - 1L), class = "mojolearn_block_item"))
  }
  if (is.list(a) && !is.object(a) && !.ml_is_model(a)) a[] <- lapply(a, .ml_session_given, block = block)
  a
}

# An answer in a session as R holds it: one output itself, several a named list; the parts of one output ("lap.indptr",
# "coeffs.0") put together; an output the core names a class of an estimator of it; output `state` the one `model` is from
# here on, and `model` itself the answer when there is no other (fit). Layout only.
.ml_session_answer <- function(session, model, got) {
  tensors <- got$outputs
  names <- got$names
  for (k in which(nzchar(got$classes))) {  # small-loop(one answer's tensors)
    tensors[[k]] <- .ml_session_estimator(session, got$classes[[k]], tensors[[k]])
  }
  state <- .ml_tensor_id(got$state)
  if (state > 0) {
    assign("state", .subset2(tensors[[state]], "state"), envir = model)
    tensors <- tensors[-state]
    names <- names[-state]
    if (length(tensors) == 0L) return(model)
  }
  for (k in which(endsWith(names, ".@texts"))) {  # (it stands for texts, which the session's function_value of it answers)
    tensors[[k]] <- .ml_call_rich(session, "function_value", list(h = tensors[[k]]))
    names[[k]] <- substr(names[[k]], 1L, nchar(names[[k]]) - 7L)
  }
  whole <- sub("[.].*", "", names)
  answer <- lapply(unique(whole), function(name) {
    at <- which(whole == name)
    if (length(at) == 1L && identical(names[[at]], name)) return(tensors[[at]])
    part <- substring(names[at], nchar(name) + 2L)
    fields <- tensors[at]
    if (setequal(part, c("data", "indices", "indptr", "shape"))) {
      names(fields) <- part
      return(sparse_tensor(fields$data, fields$indices, fields$indptr, fields$shape))
    }
    if (!all(grepl("^[0-9]+$", part))) names(fields) <- part
    fields
  })
  names(answer) <- unique(whole)
  if (length(answer) == 1L) answer[[1L]] else answer
}

# A sparse matrix whose parts are a session's tensors, by the names of SciPy's parts (man/sparse_tensor.Rd).
sparse_tensor <- function(data, indices, indptr, shape, format = "csr") {
  parts <- list(format, data, indices, indptr, shape)
  names(parts) <- if (identical(format, "coo")) c("@sparse", "data", "col", "row", "shape") else
    c("@sparse", "data", "indices", "indptr", "shape")
  parts
}

# A session tensor's id (or ids) as the core answered it (the glue's exact carrier, or a list of them), as the plain
# number the R tensor carries and sends back. The largest id a session gives a float64 tensor is 2^53 - 1
# (autograd/ops_api.mojo `_WIDE_TAG`), exact as an R number; one past 2^53 has no exact R number and is refused in words (`.ml_whole`), never rounded to another tensor's id. NULL stays NULL.
.ml_tensor_id <- function(v) {
  if (is.null(v)) return(NULL)
  if (is.list(v)) return(unlist(lapply(v, .ml_tensor_id), use.names = FALSE))
  as.vector(.ml_whole(v, "a session tensor id"))
}

# The ids of a tensor, of a list of tensors, or of ids given as numbers (one conversion, no arithmetic).
.ml_tensor_ids <- function(v) {
  if (inherits(v, "mojolearn_tensor")) return(v$id)
  if (is.list(v)) return(vapply(v, function(t) as.double(.ml_tensor_ids(t))[[1L]], double(1)))
  as.double(v)
}

# A byte value the core answers as a text (the manifest's "text"): "utf8" the R string, "json" the parsed value when
# jsonlite is installed (else the JSON text itself), "bool" logical, "uint8" integers; any other form as it came.
.ml_text_value <- function(x, form) {
  if (is.null(x) || is.null(form)) return(x)
  # (thin4-g2: a text output of several values is ONE TEXT value from the core, member_result_text_join /
  # FUNCTION_TEXT_STRING; the join of a character vector here is deleted)
  if (form %in% c("utf8", "json")) {
    text <- if (is.raw(x)) { s <- rawToChar(x[x != as.raw(0L) | seq_along(x) < length(x)]); Encoding(s) <- "UTF-8"; s }
            else x
    if (form == "json" && requireNamespace("jsonlite", quietly = TRUE)) {
      return(jsonlite::fromJSON(text, simplifyVector = FALSE))
    }
    return(text)
  }
  if (form == "bool") return(if (is.raw(x)) as.logical(as.integer(x)) else as.logical(x))
  if (form == "uint8") return(if (is.raw(x)) as.integer(x) else as.integer(x))
  x
}

# The model of a NEW state the core made for an output (a "state" output's handle, adopted by the glue), of class
# `name`, its values not read back (a session's program, a decode session: their constructor values are the core's).
.ml_new_state_model <- function(state, name) {
  # (lane adapt2, lm3c (2): a state the manifest names no one class of (a block of one of several kinds, another
  # family's): the class the core answers for it)
  if (is.null(name) || !nzchar(name)) name <- .ml_state_class(state)
  .Call(C_ml_name_state, state, name)
  # lane w64-r-misc-core (box job cpc1-0006, conv_c.py3_sequential_export_refuses_training_state call 11: the fresh fit
  # of Sequential.load's model (lane w685: was from_checkpoint) refused "add at least one layer before fit"; call 9's expected ValueError was
  # the same refusal): a state the CORE made (a named constructor's: a checkpoint's layers; an output's: a session's
  # program) holds what no named value describes, and the core's clone remakes a state from the named values alone
  # (core/member_host_door.mojo member_host_clone), so `.ml_fit`'s refit-by-clone dropped the layers. Such a model is
  # `built`: its fits run on its own state, as Python's and the C runner's fit of the same object (one flag per model)
  structure(list(estimator = name, params = list(), state = state, n_features_in = NA_integer_,
                 n_samples_fit = NA_integer_, built = TRUE),
            class = c(.ml_spec(name)$r_class, "mojolearn_model"))
}

# A NAMED CONSTRUCTOR (C56: the manifest's "constructs" / "constructor": BpeTokenizer.from_files): the state made by
# the ENTRY's name from its values (the core makes a state of `cls`), kept as a `cls` model.
.ml_construct_named <- function(entry, cls, params) {
  v <- .ml_construct_values(entry, params)
  state <- .ml_classed(.Call(C_ml_new_named, entry, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts, v$tuples,
                             v$handles))
  model <- .ml_new_state_model(state, cls)
  model$params <- params
  model
}

# THE ONE-CALL CONSTRUCTION (ABI 14 mojolearn_estimator_new_with_block, the glue's ml_new_block; lane adapters2): the
# state made from the named values AND the construction's array block in ONE core call; the core hands the block to every
# method the schema delivers it to (a block's weights, an optimizer's params) and, for a class that fits on its data,
# fits it (on `x`, or on the block's arrays); it frees the state on any refusal. The block: `arrays` (a named list: the
# manifest's "construct_with" weights), `input` under `input_name` (a construct_input's data: each item of a list under
# that one name), `held` under `held_name` (HELD ARRAYS, offer.held_arrays: R has no float32 vector and no in-place
# update of a caller's vector, so the model keeps its OWN copies in an environment, `model$held$params` (float32 values
# given with as_float32(): computation is float32, and the core refuses any other array it would write), passed as
# every "held" array of a later call in the form "inout" and written in place by the core; `held_params(model)` reads
# them). `x`: the constructor's data (construct_input "data": a vector is one signal, one row).
.ml_construct <- function(estimator, params, arrays = NULL, input = NULL, input_name = NULL, held = NULL,
                          held_name = NULL, x = NULL) {
  model <- structure(list(estimator = estimator, params = params, state = NULL, n_features_in = NA_integer_,
                          n_samples_fit = NA_integer_),
                     class = c(.ml_spec(estimator)$r_class, "mojolearn_model"))
  if (is.null(arrays) && is.null(input) && is.null(held) && is.null(x)) {
    # lane w54-r (run ea51e7676f, p3nn3_properties_*: "Mamba1Block refused: CausalLM: weight dict mismatch; missing
    # block tensor norm.weight"): NO block given (weights = NULL, Python's None: the weights come by a later
    # load_state_dict) is the construction by name, the C make's mojolearn_estimator_new_named. Was: an EMPTY block sent
    # to mojolearn_estimator_new_with_block, which is Python's weights={} and refused as a mismatch. A given empty list
    # still goes as the empty block
    model$state <- .ml_state_new(model)
    return(model)
  }
  block <- if (is.null(arrays)) list() else arrays
  if (!is.null(input)) {
    items <- if (is.list(input) && !is.data.frame(input)) unname(input) else list(input)
    block <- c(block, stats::setNames(items, rep(input_name, length(items))))
  }
  keys <- names(block)
  # (lane w675a: each array with its key, which a refusal names)
  forms <- Map(.ml_function_array, block, if (is.null(keys)) rep("", length(block)) else keys)
  if (!is.null(held)) {
    items <- if (is.list(held) && !is.data.frame(held)) held else list(held)
    env <- new.env(parent = emptyenv())
    env$params <- lapply(items, .ml_own_inout)   # (the model's own copies, never the caller's: written in place)
    model$held <- env
    keys <- c(keys, rep(held_name, length(items)))
    forms <- c(forms, lapply(env$params, .ml_held_array))
  }
  # (lane thin8-g2, capi-root2 thin7 FOR 6: a vector of data goes as R holds it, the glue's rank-1 descriptor, and the
  # core reads a construction's rank-1 data as ONE row. Deleted: the one-row double matrix copy here.)
  if (!is.null(x)) x <- .check_x(x)
  v <- .ml_construct_values(estimator, params)
  model$state <- .ml_classed(.Call(C_ml_new_block, estimator, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts,
                                   v$tuples, v$handles, as.character(if (is.null(keys)) character(0) else keys),
                                   unname(forms), x))
  if (!is.null(x) || !is.null(input)) {
    # a class that fits on its data is fitted by the construction
    model$n_samples_fit <- if (is.null(x) || is.null(dim(x))) NA_integer_ else nrow(x)
    model$n_features_in <- tryCatch(.Call(C_ml_shape, model$state)[[1L]], error = function(e) NA_integer_)
  }
  model
}

# ---- lane adapt2 (2026-12-07): the second wave's forms (tools/ops/adapter_templates/offer.py names each) -------------

#' The arrays a model keeps (an optimizer's params), as its steps left them
#'
#' @param model a model made with held arrays (SGD, Adam, ...).
#' @return a list of numeric vectors (or matrices), one per array given at construction, each value the float32 the
#'   optimizer keeps (computation is float32: give the arrays with as_float32()).
held_params <- function(model) {
  if (is.null(model$held)) NULL else lapply(model$held$params, function(p) {
    if (inherits(p, "mojolearn_float")) .ml_float_array(p) else p
  })
}

# An array the core may write in place (an optimizer's held params, step's grads), as the call's OWN value, so the
# caller's R value is never written (R values are copy-on-modify; R has no in-place update of a caller's vector): a
# float32 value's bytes copied as they are (no conversion); any other value as R holds it, the core's to take or refuse
# in its words (a float64 gradient of a step that writes nothing into it is converted once by the core; a float64
# array the core would write is refused: computation is float32). Nothing is rounded here. (Was: R's doubles rounded to
# float32 by as_float32 here, before that by the glue's "f32io" narrowing and write-back.) Once per held array at
# construction and clone, once per in-place array per call.
.ml_own_inout <- function(p) {
  if (inherits(p, "mojolearn_float32")) {
    b <- unclass(p)
    # (an index subset allocates fresh bytes and drops the attributes: the core writes these, never the caller's)
    return(.ml_float(b[seq_along(b)], "mojolearn_float32", dim(p), attr(p, "mojolearn_rank", exact = TRUE)))
  }
  p
}

# One in-place array of a call: the model's (or the call's) own value itself, by pointer (the core writes a float32 one
# in place), row-major extents (a matrix's dims reversed: R holds it column by column), in the glue's "inout" form (a
# float32 value's bytes, R's doubles or R's integers as they are). A float16 value goes in its own form ("f16"), which
# the core refuses for an optimizer in its words.
.ml_held_array <- function(v) {
  if (inherits(v, "mojolearn_float16")) return(.ml_function_array(v))
  d <- dim(v)
  list(v, as.integer(if (is.null(d)) length(v) else rev(d)), FALSE, "inout")
}

# A construction value whose DICT form (a named list of arrays) goes to the delivering method's named array block
# (lm2b GEN 3, offer.dict_delivered). adapters3 (wire6 W6-4): in the ONE construction call: the value sent is the DICT
# naming each array's element count (leftovers3 W-LO13, `.ml_named_counts`), the arrays the construction's named block
# (`.ml_named_arrays`), which mojolearn_estimator_new_with_block delivers to the method itself; any other value is sent
# as it is with no block. (Deleted: .ml_deliver_named, the second delivering call.) Layout only: names and sizes.
.ml_is_named_arrays <- function(value) is.list(value) && !is.data.frame(value) && !is.null(names(value))
# ABI 15 (lane adapters-thin, K7 row 35): the named list of arrays goes AS GIVEN, as the construction's named block only
# (`.ml_named_arrays`): its value is not sent (the "mojolearn_unsent" mark `.ml_values` drops); the core counts and
# delivers the arrays. (Deleted: `.ml_named_counts`, the DICT of element counts.)
.ml_delivered_value <- function(value) {
  if (!.ml_is_named_arrays(value)) return(value)
  structure(list(), class = "mojolearn_unsent")
}
.ml_named_arrays <- function(value) if (.ml_is_named_arrays(value)) value else NULL

# (lane thin8-g2, core8 g2 #5: `tuple_texts`, a list of tuples as "\x1f"-joined texts, is deleted: a list of tuples,
# list(list("w", 1), list("b", 2)), is a nested value, ONE TREE (`.ml_values` -> `.ml_tree`), which the core decodes.)

# The array of a C54 block as the glue takes it (`.ml_function_array`): R's doubles AS R HOLDS THEM. An array the method
# declares float32 only is a model's weights or state: the core refuses it as doubles by its name and never rounds it
# (capi/mojolearn_core.h, mojolearn_member_call_named's ARRAY BLOCK; lane w65-f32-weights): the user gives it with
# as_float32(), which the glue passes as float32 words.
# An R integer array goes as R holds it, its NA flagged for the core (the glue's MOJOLEARN_STRIDED_INT_NA): the core
# reads NA as NaN where the method takes floats and refuses it in its words where it takes whole numbers. (Deleted:
# the double copy of an integer array made here where the method takes float32 and no integer dtype.)
.ml_rich_array <- function(a, dtypes) .ml_function_array(a)

# THE RICH CALL (C54 arrays, C55 outputs, C59 admit): `args` the R call's arguments (unnamed ones fill the method's
# Python positions in order: its arrays, then its values; more go to a *args array list). Returns one output as itself,
# several as a named list in Python's order, the model for "self", invisible NULL for "none".
.ml_call_rich <- function(model, method, args, rich = NULL, held_names = character(0)) {
  meth <- .ml_spec(model$estimator)$methods[[method]]
  # (lane wire-gen2, lack-a2 W10: `rich` a fit's keyword-array form, `rich_kw`, used when those keywords are given)
  if (is.null(rich)) rich <- meth$rich
  state <- .ml_live_state(model)
  m <- .ml_method(model, method)
  nm <- names(args)
  if (is.null(nm)) nm <- rep("", length(args))
  given <- args[nm != ""]
  # an input given by its Python name (the manifest's "input_names": encode(text = ...) is X)
  for (n in intersect(names(given), names(rich$aliases))) names(given)[names(given) == n] <- rich$aliases[[n]]
  pos <- args[nm == ""]
  slots <- setdiff(rich$order, names(given))
  k <- min(length(pos), length(slots))
  if (k > 0L) given[slots[seq_len(k)]] <- pos[seq_len(k)]
  extra <- if (length(pos) > k) pos[(k + 1L):length(pos)] else list()
  # (adapters4, difference 2: a value given in an unused slot is dropped, as Python's `name=None` passes nothing)
  if (length(rich$unused) > 0L) given[intersect(names(given), rich$unused)] <- NULL
  variadic <- Filter(function(a) isTRUE(a$variadic), rich$arrays)
  if (length(extra) > 0L && length(variadic) == 0L) {
    stop(sprintf("%s() takes %d positional arguments (%d given)", method, length(rich$order), length(pos)),
         call. = FALSE)
  }
  # lane w56-r (run 2: Sequential.train_step / train_steps / evaluate / loss_and_grads "missing 1 required positional
  # argument: 'X'", SplitConformalRegressor.predict_interval and Tree/KernelExplainer.shap_values "missing required
  # argument: 'X'", SCVI.get_latent_representation / get_elbo "X is required", Conv2d / BatchNorm2d.transform: about 30
  # calls): an X the method DECLARES among its arrays is the block's entry "X" in its declared place (the members read
  # it as block array 0: src/sequence/sequential_member.mojo seq_array(call, 0), conformal_member.mojo `_array`), as
  # Python's `_block_arrays`, the C runner and Julia (runtime.jl `x_in_block`, wave 17) send it; it was taken here as
  # the call's X. A ragged X keeps its items. One scan of the declared arrays (a handful) per call
  x_in_block <- is.null(rich$ragged) && length(rich$arrays) > 0L &&
    "X" %in% vapply(rich$arrays, function(a) a$name, character(1))
  X <- if (x_in_block) NULL else given[["X"]]
  sample_weight <- given[["sample_weight"]]
  # (lane mlb-fix: y is taken as the call's y after the declared arrays, below: a method whose array is named "y" (THE
  # LABEL SETS, MultiLabelBinarizer: one block entry "y" per sample) has its value in the block. Was: taken here
  # first, so the sets went as one y and the block was empty)
  given[intersect(names(given), c(if (!x_in_block) "X", "sample_weight"))] <- NULL
  steps <- 0
  # thin4-g2 (thin3-core row 31, core/member_call_forms.mojo member_call_ragged): a RAGGED X (lm1 G4: a list of texts,
  # byte strings or id vectors) is the array block's entries named "X", one vector per item (raw bytes "u8", or ids as
  # R holds them: lane thin8-g2, capi-root2 g2 #1 / R5: the core casts double / int32 ids to int64 once in its
  # parallel join and refuses a non-whole id or R's NA in words; the glue's "i64" conversion is deleted), no y; the
  # core joins them once. (Deleted: the join here and the items' lengths sent as y.)
  ragged <- list()
  if (!is.null(rich$ragged) && !is.null(X)) {
    items <- if (is.list(X)) X else as.list(X)
    ragged <- if (identical(rich$x_dtype, "U8")) {
      lapply(items, function(s) {
        b <- if (is.raw(s)) s else charToRaw(enc2utf8(as.character(s)))
        list(b, as.integer(length(b)), FALSE, "u8")
      })
    } else {
      lapply(items, function(s) list(if (is.integer(s) || is.double(s)) s else as.double(s), as.integer(length(s)),
                                     FALSE))
    }
    X <- NULL
  } else if (identical(rich$x_dtype, "U8") && !is.null(X)) {
    X <- if (is.raw(X)) X else charToRaw(enc2utf8(as.character(X)))
  } else if (identical(rich$x_dtype, "I64") && !is.null(X)) {
    # (lane thin9-g2, core10 item 4: ids as R holds them, a double or an integer vector; the core casts them to int64
    # once. A tensor or a list of tensors gives its ids. Deleted: the as.double copy)
    X <- structure(if (is.numeric(X) && !is.list(X)) as.vector(X) else .ml_tensor_ids(X), mojolearn_dtype = "I64")
  } else if (!is.null(X)) {
    x3 <- .ml_x3(.check_x(X))
    X <- x3$X
    steps <- x3$steps
  }
  if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, "sample_weight")
  # the array block: the declared arrays in order (an absent optional one is not given), a variadic list last; an
  # "arrays_named" list keeps the caller's names (a ragged X's items first, each keyed "X")
  keys <- rep("X", length(ragged))
  arrays <- ragged
  held_more <- list()  # lane w667: the arrays of the method's "holds" list (none for every other method)
  # lane w646 (method parity): the call's own copies of the caller's arrays a method writes in place (rich$returns:
  # zero_grad's grads, an optimizer step's params), RETURNED after the call (R's copy-on-modify idiom)
  written <- NULL   # (no allocation for a call that returns none: made by the first returned array)
  for (a in rich$arrays) {
    if (a$name %in% c(rich$held, held_names) && !is.null(model$held)) {
      # lane adapt2 (nn2b2 W1): the model's held arrays, in the declared place, written back after the call
      keys <- c(keys, rep(a$name, length(model$held$params)))
      arrays <- c(arrays, lapply(model$held$params, .ml_held_array))
      next
    }
    if (!is.null(rich$held_by) && a$name %in% names(rich$held_by)) {
      # adapters4 (genfix4 G4-2): the held arrays of the model given as that param (GradScaler's step(optimizer, ...):
      # the optimizer's own, written back in its environment); the param itself is still sent as the model's handle
      owner <- given[[rich$held_by[[a$name]]]]
      if (!is.null(owner) && is.environment(owner$held)) {
        keys <- c(keys, rep(a$name, length(owner$held$params)))
        arrays <- c(arrays, lapply(owner$held$params, .ml_held_array))
      }
      next
    }
    gv <- given[[a$name]]
    v <- if (isTRUE(a$variadic)) c(if (is.null(gv)) list() else if (is.list(gv)) gv else list(gv), extra) else gv
    given[[a$name]] <- NULL
    if (is.null(v) || (is.list(v) && length(v) == 0L)) {
      # lane fix-julia-r audit (fix-cpp-args finding, as C++ / Rust / Go): a REQUIRED declared array not given keeps
      # its slot as the one None form (.ml_none_item: no data, rank 0): the core reads some blocks by POSITION
      # (conformal X_train, y_train, X_conformalize, y_conformalize), so leaving it out put the next array in its slot,
      # read as the wrong argument; a None slot is the core's "missing required argument" in its words. (sample_weight,
      # and an X the method does not declare, go as the call's X and weights, never in the block; an absent OPTIONAL
      # one is still not given)
      if (!isTRUE(a$optional) && !isTRUE(a$variadic) && (a$name != "X" || x_in_block) && a$name != "sample_weight") {
        keys <- c(keys, a$name)
        arrays <- c(arrays, list(.ml_function_array(.ml_none_item)))
      }
      next
    }
    if (a$name %in% rich$inout) {
      # lane w56-r (run 2, test-second-wave.R:28 SGD step: "grads is written in place, so it must be float32 in C
      # order (the core writes it without a cast)"): an array the core writes in place that is not the model's held
      # one (step's grads, clipped in place by max_norm) goes as the held arrays go, the glue's "inout" form (the
      # call's OWN value, `.ml_own_inout`: a float32 one copied, R's doubles as they are), so the caller's vector is
      # never written (R values are copy-on-modify). The core converts a float64 gradient once where the step writes
      # nothing into it and refuses it where max_norm clips in place; R rounds nothing
      items <- if (is.list(v) && !is.data.frame(v)) unname(v) else list(v)
      # lane w646 (method parity; was LEFT "R writes no caller's array in place"): an array the method RETURNS
      # (rich$returns: the method's whole effect is on the caller's arrays) goes as the call's own float32 copy, which
      # the core writes in place, and that copy is the call's answer: R's doubles converted once by as_float32 (the
      # core writes float32 in place, never R's doubles), a mojolearn_float32 copied once (.ml_own_inout). One copy
      # per array per call, which R's copy-on-modify requires; nothing for a method without rich$returns
      returned <- a$name %in% rich$returns
      owned <- lapply(items, function(p) {
        if (returned && !inherits(p, "mojolearn_float32")) as_float32(p) else .ml_own_inout(p)
      })
      if (returned) {
        # (lane w646b audit: the list made here, once, by the first returned array: `[[<-` on NULL makes an atomic
        # vector, not a list, for a value of length 0 or 1, so an empty array's raw bytes were not kept as one item)
        if (is.null(written)) written <- list()
        written[[a$name]] <- if (is.list(v) && !is.data.frame(v)) owned else owned[[1L]]
      }
      if (a$name %in% rich$holds) {
        # lane w667 (task O, the manifest's "holds"): the arrays the call ADDS to the model's held ones (an
        # optimizer's add_param_group), the model's own copies kept in its environment after the call
        held_more <- c(held_more, owned)
      }
      keys <- c(keys, rep(a$name, length(items)))
      arrays <- c(arrays, lapply(owned, .ml_held_array))
      next
    }
    if (isTRUE(rich$arrays_named) && is.list(v)) {
      # (lane w56-r, run 2 py153 LanguageModel.load_registry(parameters = <array>): "the call's arrays are malformed":
      # a list without names gave no key for its items, so the keys and the arrays differed in length. An item
      # without a name goes under the declared array's own name, as Julia's)
      nm <- names(v)
      if (is.null(nm)) nm <- rep(a$name, length(v)) else nm[is.na(nm) | !nzchar(nm)] <- a$name
      keys <- c(keys, nm)
      arrays <- c(arrays, lapply(unname(v), .ml_rich_array, a$dtypes))
    } else if (isTRUE(a$variadic) || (isTRUE(a$tuple) && is.list(v))) {
      # (lane wire-gen2, lack-a2 W10: a fit's tuple keyword, eval_set = list(X_val, y_val) or a list of such lists:
      # each array under the repeated key)
      if (isTRUE(a$tuple) && length(v) > 0L && all(vapply(v, is.list, logical(1)))) v <- do.call(c, v)
      keys <- c(keys, rep(a$name, length(v)))
      arrays <- c(arrays, lapply(unname(v), .ml_rich_array, a$dtypes))
    } else {
      keys <- c(keys, a$name)
      arrays <- c(arrays, list(.ml_rich_array(v, a$dtypes)))
    }
  }
  # the call's y: what the declared arrays left (lane mlb-fix: moved here from before the block)
  # (thin4-g2: no y is int64-tagged any more: the ragged X's lengths were the only one)
  y <- given[["y"]]
  given[["y"]] <- NULL
  if (!is.null(y)) y <- .ml_y(y)
  kw <- if (length(given) > 0L) .ml_value_parts(model$estimator, given, rich$readings) else NULL
  outs <- rich$outputs
  kinds <- vapply(outs, function(o) if (o$kind %in% c("tensor", "int")) 1L else if (o$kind == "state") 3L else 0L,
                  integer(1))
  classes <- vapply(outs, function(o) if (is.null(o$cls)) "" else o$cls, character(1))
  # (a rows / array output of a rich method is kept in the RESULT too: n_dst covers the int64 outputs only)
  # (an output that exists for some calls only, o$when: the RESULT is asked so the core's "@present" says whether this
  # call has it)
  want <- any(vapply(outs, function(o) o$kind %in% c("tensors", "data", "array") || isTRUE(o$when), logical(1)))
  raw <- unlist(lapply(outs, function(o) if (isTRUE(o$raw)) o$name))
  flags <- .ml_call_flags(m, steps)
  r <- .ml_noticed(.ml_fitting(state, .ml_classed(.Call(C_ml_call_rich, state, m[[1L]], X, y, sample_weight, kw, flags,
                                                        keys, arrays, as.integer(kinds), classes, want,
                                                        if (is.null(raw)) character(0) else raw)),
                               m[[1L]] == .ml_op_fit || m[[1L]] == .ml_op_partial_fit),
                   state)
  if (length(held_more) > 0L && is.environment(model$held)) {
    # lane w667: the added arrays held from here on, after the others (a refusal stopped above)
    model$held$params <- c(model$held$params, held_more)
  }
  fields <- r$fields
  if (!is.null(fields)) {
    .ml_warn_result(fields)
    # lane w56-r (run 2, p3nn1b_control_case_load_control: Program.run "the call answers no output"): an output the
    # core answers NESTED (run's list of output arrays: the fields "outputs.0", "outputs.1" and their "@nesting") has
    # no field of its own name; the fields are read by the one nested reader once, so `fields[[name]]` is the output
    # whole. One attribute read per call; a flat RESULT is read as before
    form <- attr(fields, "ml_form")
    # (its int64 fields kept in the glue's carrier: the tensor ids below read their numbers; the rest are answered by
    # name below, `.ml_int_outs`)
    if (length(form) >= 2L && form[[2L]] != 0L) fields <- .ml_result_read(fields, answer = FALSE)
  }
  values <- list()
  # the outputs the core marked absent for this call (the RESULT's "@present", one byte per output in the method's
  # output order; NULL: every output exists): read as absent, as the core says
  present <- r$present
  for (i in seq_along(outs)) {
    o <- outs[[i]]
    if (!is.null(present) && i <= length(present) && present[[i]] == 0L) next
    # (an int64 the glue read is its exact carrier, a nested one too: an int, data or array output is answered by its
    # name's schema range, `.ml_int_outs` (a nested output's items each); a tensor id is the R tensor's own number,
    # `.ml_tensor_id`, read from the carrier, never from an answered integer64, whose bytes are no numbers)
    val <- switch(o$kind,
      tensor = {
        id <- .ml_tensor_id(r$dsts[[i]])
        if (identical(id, 0)) NULL else .ml_tensor(model, id)
      },
      int = .ml_int_out(r$dsts[[i]], o$name, o$name %in% meth$position_outputs),
      state = if (is.null(r$dsts[[i]])) NULL else .ml_new_state_model(r$dsts[[i]], o$cls),
      tensors = if (is.null(fields[[o$name]])) NULL
                else lapply(.ml_tensor_id(fields[[o$name]]), function(id) .ml_tensor(model, id)),
      data = .ml_text_value(.ml_int_outs(fields[[o$name]], o$name, o$name %in% meth$position_outputs), o$text),
      scalar = r$value,
      array = .ml_int_outs(fields[[o$name]], o$name, o$name %in% meth$position_outputs),
      NULL)
    if (o$kind %in% c("self", "none")) next
    if (!is.null(val)) values[[o$name]] <- val
  }
  if (!is.null(written)) {
    # lane w646 (method parity): the arrays the core wrote (rich$returns) are the answer, R's idiom for an in-place
    # method (`grads <- zero_grad(opt, grads)`): one array itself, else a named list beside the call's other outputs
    values <- c(values, written)
    return(if (length(values) == 1L) values[[1L]] else values)
  }
  if (length(values) == 0L) {
    if (any(vapply(outs, function(o) o$kind == "self", logical(1)))) {
      # lane w56-r: the model answered holds the state the call changed (one made for this call when it had none,
      # `.state`), and an in-place method other than a fit (load_state_dict, set_weights) marks it built: its fit runs
      # on this state (`.ml_fit`). Was: the model as given, so a model without a state lost the change
      model$state <- state
      if (m[[1L]] != .ml_op_fit) model$built <- TRUE
      return(invisible(model))
    }
    return(invisible(NULL))
  }
  # lane w64-r-misc-core (box job cpc1-0006, csmoke_c.p3nnscvi_fit_case_elbo call 1: "no output value (the call answers
  # elbo)"): the method's outputs are counted by NAME: two declared outputs of one name are alternatives under their
  # `when` (SCVI.get_elbo's scalar mean, or each cell's data with return_mean = FALSE), one answer, as Python returns the
  # one value. Was: counted by declaration, so get_elbo answered list(elbo = ...). One pass over the few outputs
  answered <- unique(vapply(Filter(function(o) !(o$kind %in% c("self", "none")), outs), function(o) o$name, character(1)))
  if (length(values) == 1L && length(answered) == 1L) values[[1L]]
  else values
}

# The generated generics' entry: a method of the rich form (`.ml_call_rich`) takes every argument as R gives it; any
# other method keeps `.ml_apply`'s X, y and keywords.
# lane w54-r (run ea51e7676f, ParallelQueries.query(method = "kneighbors"): "'ParallelQueries' object has no attribute
# 'kneighbors'"): the method's name is the formal `.method`, never a name a caller's keyword can take: a keyword
# `method` in `...` matched the formal `method` by name, so the call went to the method the keyword named and the
# generated "query" fell into `...`. Same for `.ml_apply_xy`
# lane w56-r (run 2 at 7764edaa35, p3nbr_radius_neighbors_graph mode = "weights" / p3rand_qmc_sobol random_base2(m =
# 2): "$ operator is invalid for atomic vectors"): R matches a named argument to a formal before `...` by PREFIX, so a
# keyword `mode` or `m` took the formal `model` (the generated generic's `.model` went to `.method`, the method name
# into `...`). These entries' first formal is `.model` too, as the generated generics' (w54-r), and `.ml_windows`'
# second `.it`: no caller's keyword is a prefix of a dotted name
.ml_apply_any <- function(.model, .method, ...) {
  model <- .model
  method <- .method
  spec <- .ml_spec(model$estimator)
  pub <- spec$public
  if (!is.null(pub) && ...length() > 0L) {
    # lane w51-adapters (job 0105: LayerNorm / MoEBlock "forward refused: x = -0.25 is not a whole number an int64
    # holds"): a public name that is ALSO the class's own C method (a layer's forward / backward on data, beside its
    # forward_tensor / backward_tensor on session tensors, both "forward" in Python's words) is that C method unless
    # the first argument is a session tensor (or a list of them): one class test per call. Was: always the tensor form,
    # so a layer's forward of a matrix sent the data as a tensor id and was refused, and the data form had no R name
    own <- names(pub)[pub == method]
    if (length(own) == 1L && !is.null(spec$methods[[own]])) {
      a <- ..1
      if (!(inherits(a, "mojolearn_tensor") || (is.list(a) && length(a) > 0L && inherits(a[[1L]], "mojolearn_tensor")))) {
        method <- own
      }
    }
  }
  meth <- spec$methods[[method]]
  # lane w54-r (r_template.py `fit_forms`): a fit under another public name, reached by a generic its name shares with a
  # method that is no fit (seqmc's filter fits, KalmanFilter's filter predicts), fits as its own generic would
  if (!is.null(meth$fit)) return(.ml_fit_any(model, method, meth, ...))
  # (thin3-g2: a method answered lazily, the manifest's "iterated": `.ml_windows`)
  if (!is.null(meth$iterated)) return(.ml_windows(model, meth$iterated, ...))
  if (!is.null(meth$rich)) return(.ml_call_rich(model, method, list(...)))
  .ml_apply_xy(model, method, ...)
}

.ml_apply_xy <- function(.model, .method, X = NULL, y = NULL, ...) .ml_apply(.model, .method, X, y, keywords = list(...))

# A fit-like method by its method data's `fit` ("model": the fitted model, as `.ml_fitted`; "output": the fit's outputs)
# and `partial`: the body a generic of that method alone has (r_template.py generic_text)
.ml_fit_any <- function(.model, .method, .meth, X = NULL, y = NULL, sample_weight = NULL, ...) {
  fitted <- .ml_fit(.model, .method, X, y, sample_weight, ..., .partial = isTRUE(.meth$partial))
  if (identical(.meth$fit, "model")) .ml_fitted(fitted, .method) else fitted$output
}

# ---- the native state ----------------------------------------------------------------------------------------

# `model$state` is an R external pointer holding the core's member handle. The glue registers a finalizer that
# frees the handle exactly once when the pointer is garbage collected (or at R exit). A pointer restored by
# readRDS() / load() has a NULL address: every glue entry refuses it with a clear error.
# A model with no state yet (an unfitted lazy model) is read through a state made from its values for this call (freed
# by its finalizer): the CORE answers it, a read an unfitted state serves (a kernel's n_dims, a parameter-shaped answer)
# or its own refusal in Python's words (NotFittedError, the member's "call fit() before forecast", ...), as Python's
# object, which holds its state from construction, is answered.
# lane w54-r (run ea51e7676f: about 60 member-case calls "refused with got: this X is not fitted: call fit() first,
# want: <the core's words>"): was R's own refusal here, an adapter check the core makes in its words
.state <- function(model) {
  s <- model$state
  if (is.null(s)) .ml_state_new(model) else s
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

# Any y (a fit's, a score's) in the R type the glue passes, nothing routed (ABI 14, lane adapters2: the core routes y
# by the method's schema, MOJOLEARN_CLASSES_GIVEN): character labels as they are (the glue packs them once into one
# UTF-8 TEXT buffer; a character matrix, or a data frame of text and factor columns, is the labels of several outputs,
# one column each); a factor as its labels (as.character: classes_ is the core's sorted order); a logical vector as
# R holds it (BOOL32: classes_ and predictions come back logical); integers as R holds them (int32); other numbers, a vector or a matrix, as doubles (a matrix keeps its rank: the glue's MOJOLEARN_LAYOUT_Y_MATRIX). Shapes are the core's to refuse.
.ml_y <- function(y) {
  if (is.factor(y)) {
    labels <- as.character(y)
    dim(labels) <- dim(y)
    return(labels)
  }
  if (is.data.frame(y) && length(y) > 0L && all(vapply(y, function(v) is.character(v) || is.factor(v), logical(1)))) {
    return(as.matrix(y))
  }
  if (is.character(y)) return(y)
  # adapters-a-owed (capi/mojolearn_core.h MOJOLEARN_TEXT_MIXED): a plain list (Python's object array) goes as R holds
  # it, read value by value by the glue (`ml_text`); the core refuses a value that is no string among the labels in
  # np.unique's words. A data frame is no list of labels.
  if (is.list(y) && !is.data.frame(y) && is.null(dim(y))) return(y)
  # a y of rank 3 or more (TransformerBlock.backward's dy of (2, 3, 8)) goes as R holds it, as a rank-3 X does (the glue's
  # ml_y: one strided descriptor); the core takes or refuses the rank (lane w711: the aperm / matrix / t copies deleted)
  if (length(dim(y)) > 2L && (is.double(y) || is.integer(y) || is.logical(y))) return(y)
  if (!(is.numeric(y) || is.logical(y)) || (!is.null(dim(y)) && length(dim(y)) != 2L)) {
    stop("y must be a numeric or logical vector or matrix, a character vector, a factor or a list of strings",
         call. = FALSE)
  }
  # thin5-g2 (thin4-core D2): a logical y goes as R holds it, its 4-byte storage as MOJOLEARN_DTYPE_BOOL32 (the glue's
  # ml_y, no copy): a classifier keeps logical labels (classes_ and predict answer logical), a regressor's targets are
  # cast to 0 / 1 by the core, an NA is refused in the core's words. (Was: a double copy, and the logical answer mapped
  # back here, `logical_labels`.)
  if (is.logical(y)) return(y)
  # lane w54-r (run ea51e7676f: 54 member cases refused "a MultinomialNB member reads y as one host int32 or int64
  # column of class codes", and the MLP / NB refusals printed the label 5 as 5.0): an integer y goes as R holds it,
  # int32 as R holds it (the glue's ml_y, no copy, its NA flagged: MOJOLEARN_STRIDED_INT_NA), as Python and Julia send
  # an integer y; the core encodes or casts it and refuses an NA in its words. Was: every integer y copied to doubles
  # here, later only one holding NA
  if (is.integer(y)) return(y)
  storage.mode(y) <- "double"
  y
}

# The classes of a classifier fitted on labels: text labels' classes_ were read ONCE after the fit (model$classes, a
# character vector in the core's order); else the core's classes_ (its own presented form).
.ml_classes <- function(model) {
  if (!is.null(model$classes)) return(model$classes)
  if ("classes_" %in% .ml_spec(model$estimator)$attributes) attribute(model, "classes_") else NULL
}

# ---- fit and call (by the core's operation words; roles from the core) ---------------------------------------

# c(op, fit_output, inputs, output, output_dtype, role, query) of `method`; the core refuses an unknown method with
# Python's AttributeError words. Read from the core ONCE per (estimator, method) per session and kept (lane A3-R: was
# one mojolearn_estimator_method call per fit and per predict; the core's answer is a fact of the schema).
.ml_method_cache <- new.env(parent = emptyenv())

# An estimator's generated entry (`.ml_spec(name)`), through a hashed environment filled on first use (lane
# adapters-cost: `[[` on the generated list scans its several hundred names, and a fit or a call read it about ten
# times by name). NULL for a name the list does not hold (not kept).
.ml_spec_cache <- new.env(parent = emptyenv())

.ml_spec <- function(name) {
  # (anything but one non-empty name: the list's own answer, as before)
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name)) return(.ml_estimators[[name]])
  s <- .ml_spec_cache[[name]]
  if (is.null(s)) {
    # (lane mrun-g2: was `.ml_spec(name)`, a call of itself: every first read of a name recursed until R's stack
    # ran out; the generated list read once, as `.ml_fn_spec` reads `.ml_functions`)
    s <- .ml_estimators[[name]]
    if (!is.null(s)) assign(name, s, envir = .ml_spec_cache)
  }
  s
}

# A function's generated entry (`.ml_functions[[path]]`), through the same kind of hashed cache (three reads by path
# per function call).
.ml_fn_spec_cache <- new.env(parent = emptyenv())

.ml_fn_spec <- function(path) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) return(.ml_functions[[path]])
  s <- .ml_fn_spec_cache[[path]]
  if (is.null(s)) {
    s <- .ml_functions[[path]]
    if (!is.null(s)) assign(path, s, envir = .ml_fn_spec_cache)
  }
  s
}

.ml_method <- function(model, method) {
  key <- paste0(model$estimator, ".", method)
  m <- .ml_method_cache[[key]]
  if (is.null(m)) {
    m <- .Call(C_ml_method, model$estimator, method)
    assign(key, m, envir = .ml_method_cache)
  }
  m
}

# The outputs of `method` (mojolearn_estimator_method_output, read once per (estimator, method) per session):
# list(n, names, dtypes, ranks).
.ml_method_outputs <- function(model, method) {
  key <- paste0(model$estimator, ".", method, "#outputs")
  o <- .ml_method_cache[[key]]
  if (is.null(o)) {
    v <- .Call(C_ml_method_outputs, model$estimator, method)
    n <- v[[1L]]
    o <- list(n = n, names = attr(v, "output_names"), dtypes = v[seq_len(n) * 2L], ranks = v[seq_len(n) * 2L + 1L])
    assign(key, o, envir = .ml_method_cache)
  }
  o
}

# The state a method runs on: the fitted one; for an estimator with no fit (a splitter, a ParameterGrid: role "spec" /
# "splitter") a state made from its named values for this call (freed by its finalizer, as `.ml_model`'s).
# (lane w54-r: the spec / splitter branch folded into `.state`, which makes that state for every model without one)
.ml_live_state <- function(model) .state(model)

# An output as R gives it, in the core's presented form (ABI 14 mojolearn_member_output_form: its rank, a vector or a
# matrix, and its dtype; lane adapters2): a classifier's predictions (the class role) of a fit on text labels -> a
# factor whose levels are classes_ (the core answers the labels themselves, read once after the fit for the levels),
# of a fit on the text labels of several outputs -> a character matrix, one column per output,
# of a fit on logical labels -> logical, of a fit on numbers -> the numbers the core wrote; cluster labels as the core
# wrote them; a vector -> named by the rows of X; a matrix of X's width under the manifest's "[n,d]" -> X's dimnames;
# any other matrix -> the rows' names.
.ml_output <- function(model, method, role, out, X) {
  # every output keeps the rows' names of X (a data frame's own row names; none for a tibble or an unnamed matrix).
  # lane forms-c: a table X (a data frame) names them as its matrix would: its own row names only (`.ml_table_rows`)
  rn <- if (is.data.frame(X)) .ml_table_rows(X) else rownames(X)
  if (role == .ml_roles[["class_codes"]] && is.character(out) && is.matrix(out)) {
    if (!is.null(X) && nrow(out) == NROW(X)) rownames(out) <- rn
    return(out)
  }
  if (role == .ml_roles[["class_codes"]] && !is.null(model$classes)) {
    f <- factor(as.vector(out), levels = model$classes)
    names(f) <- rn
    return(f)
  }
  # (thin5-g2: the `logical_labels` branch, `as.vector(out) != 0`, is deleted: a fit on logical labels answers R's
  # logical itself, MOJOLEARN_DTYPE_BOOL32 into an R logical, the glue's ml_result)
  # (thin6-g2, decided items 3 and 4: cluster labels are the core's values, 0-based ids, no `+ 1L`; positions come in
  # the state's index base from the core, its "none" -1, no NA map: the `cluster_labels` branch and `.ml_positions`
  # are deleted)
  if (!is.matrix(out)) {
    if (!is.null(X) && length(out) == NROW(X)) names(out) <- rn
    return(out)
  }
  shape <- .ml_spec(model$estimator)$methods[[method]]$shape
  d_shaped <- !is.null(shape) && grepl(",d]", shape, fixed = TRUE)
  # (a sparse X keeps its dimnames too: Matrix's dimnames(); none without X)
  # (a rank-3 X's dimnames name its steps: only its row names carry over)
  if (d_shaped && length(dim(X)) == 2L && isTRUE(ncol(out) == ncol(X))) {
    # (wave 2, test-frames.R: the core matches a named X's columns BY NAME and answers them in the fit's order, so the
    # columns are named as the fit's (`model$feature_names`, R's record of them), not X's order: a transform of
    # df[, c("b", "a")] named its fit-ordered columns "b", "a". No core call: the names are the fit's record.)
    fn <- model$feature_names
    cn <- colnames(X)
    if (!is.null(fn) && !is.null(cn) && length(fn) == length(cn)) cn <- fn
    # (wave 27, box job cpc1-0097, test-frames.R:223: an unnamed X got dimnames list(NULL, NULL), which R keeps as an
    # attribute, so the answer was not identical to the plain matrix; set only when X names its rows or columns)
    if (!is.null(rn) || !is.null(cn)) dimnames(out) <- list(rn, cn)
  } else {
    rownames(out) <- rn
  }
  out
}

# The fit method's keywords (`...` of fit, fit_predict, fit_transform; the manifest's "params" of the estimator's fit
# method): NULL when none are given, else the named values the glue hands the core (its checks and words: an unknown
# name is refused in Python's words). An unnamed one is a positional value fit does not take.
.ml_keywords <- function(.model, .method, ..., .classes = NULL, .names = NULL) {
  model <- .model  # (lane w56-r: a keyword `mode` / `m` never matches the model formal, `.ml_apply_any`'s rule)
  method <- .method  # (lane w54-r: a keyword `method` in `...` never matches the method's name, `.ml_fit`'s rule)
  extra <- list(...)
  # partial_fit's `classes` (ABI 10: the labels of the first call travel as the keyword `classes`: numbers as an
  # array, R integers or bit64::integer64 as INTEGERS, characters as TEXTS)
  # (lane adopt-r-matlab, core-forms B5: text classes marked a list even of one, `.ml_texts`; numbers go untyped)
  if (!is.null(.classes)) {
    extra <- c(extra, list(classes = if (is.factor(.classes) || is.character(.classes)) .ml_texts(.classes)
                                     else .classes))
  }
  # X's column names as the core's reserved TEXTS keyword "feature_names_by_name" (ABI 14 row 32; lane adapters2;
  # adapters3, wire6 W6-1: R's convention, matched by name and reordered, never warned; "feature_names_in" is Python's):
  # the fit keeps them and the core matches a later call's X by name, in R's rule and words (R/frames.R)
  if (!is.null(.names)) extra <- c(extra, list(feature_names_by_name = .ml_texts(.names)))
  if (length(extra) == 0L) return(NULL)
  nm <- names(extra)
  if (is.null(nm) || any(nm == "")) {
    stop(sprintf("%s() takes X, y and sample_weight positionally; give the others by name", method), call. = FALSE)
  }
  # (the method's own position keywords go from 1, unmarked: the core takes them from the state's base, lane last-g2.
  # Lane adopt-r-matlab, core-forms B5: no value type is read here; deleted: the fit method's types merged with
  # classes "array|list" and feature_names_by_name "texts")
  # (lane thin8-g2: the nested models' states too, the 8th part: a fit given models as keywords goes through
  # mojolearn_member_call_named, the entry that carries handles; mojolearn_member_fit takes the first 7)
  .ml_value_parts(model$estimator, extra, .ml_spec(model$estimator)$readings)
}

# The glue's 8-part keyword list (keys, kinds, numbers, integers, bits, texts, tuples, handles) of named values
# (`.ml_values`). Lane w56-r: ONE body for the four call sites that each built it (`.ml_keywords`, `.ml_call_rich`,
# `.ml_call_named`, `.ml_sparse_answer`); once per call given keywords, as before
.ml_value_parts <- function(estimator, values, readings = NULL) {
  unname(.ml_values(estimator, values, readings = readings)[c("keys", "kinds", "numbers", "integers", "bits", "texts",
                                                               "tuples", "handles")])
}

# A member call's flags word: the query field and the step count (<< 16). The query field of a FIT-op method called
# by name is its FIT OUTPUT (m[[2L]], what `.ml_fit` sends: CrostonClassic.forecast, a FIT whose fit output is its
# PREDICT; the core sizes and writes that output), else the method's query + 1 (0: none). Lane w56-r: ONE body for the
# three call sites (`.ml_call_rich`, `.ml_call_named`, `.ml_sparse_answer`), which each sent query + 1, so a FIT
# method under another name was refused "a FIT without a fit output (its query field) writes no output to size"
.ml_call_flags <- function(m, steps) {
  (if (m[[1L]] == .ml_op_fit) m[[2L]] else if (m[[7L]] >= 0L) m[[7L]] + 1 else 0) + steps * 65536
}

# FIT by method name ("fit", "fit_predict", "fit_transform"): a new native state from the named values (refusals
# at the core's stages), the inputs the method takes (a classifier's labels, text or numbers, handed to the core,
# which encodes them, keeps classes_ and predicts them back: `.ml_labels`; no y where none is given: the core refuses
# a missing required y in Python's words, ABI 9 amended, and fits without an optional one, HighlyVariableGenes'
# batches; a y given to an estimator that takes none is ignored, scikit-learn's convention), the fit keywords, and the
# training rows' output of a fit method (sized by the core: the glue asks the unfitted state).
# (lane w54-r: the method's name is the formal `.method`, which no fit keyword can match: a keyword `method` (a
# statsmodels-style fit's) in `...` was matched to it, as at `.ml_apply_any`)
.ml_fit <- function(.model, .method, X, y, sample_weight, ..., .partial = FALSE, .classes = NULL) {
  model <- .model  # (lane w56-r: a fit keyword `mode` / `m` never matches the model formal, `.ml_apply_any`'s rule)
  method <- .method
  m <- .ml_method(model, method)
  meth <- .ml_spec(model$estimator)$methods[[method]]
  live <- !is.null(model$state) && isTRUE(.Call(C_ml_is_live, model$state))
  state <- if ((.partial || isTRUE(model$in_place) || isTRUE(model$built)) && live) {
    # partial_fit: one more batch over the SAME state (Python's in-place update; the model shares it). A fit AFTER an
    # in-place step runs on that state too, as Python's fit runs on the object the step changed (AutoARIMA's search,
    # then fit: the search is the fit's first stage; capi/tests/capi_smoke.c case_fit_call `before_fit`; lane
    # audit-w2-gen: a clone here dropped the search). Lane w56-r: also a model an in-place method BUILT (Sequential's
    # linear / relu / compile, Prophet's add_seasonality: an answer of the "self" form sets `built`, kept for the model's
    # life), whose layers and settings live in that state only: the core's clone remakes a state from the named values
    # alone (core/member_host_door.mojo member_host_clone), so the fit after them was refused "add at least one layer
    # before fit" (18 member cases of run 2) and Prophet's weekly seasonality was dropped; every later fit of such a
    # model runs on its state, as Python's refit of the same object
    model$state
  } else if (live && !("param_grid" %in% .ml_spec(model$estimator)$readings) &&
             !identical(.ml_spec(model$estimator)$family, "ENSEMBLE")) {
    # ABI 10 (decision (e)): a refit of a fitted model's settings is the core's clone of its state (no named values
    # re-sorted, no nested state remade); an estimator with nested readings (a search's grid) is remade from its values,
    # and so is a meta-estimator (family ENSEMBLE: the core refuses its clone, core/member_host_door.mojo
    # member_host_clone "is made by the META core"; audit-a3-r)
    .Call(C_ml_clone, model$state)
  } else {
    .ml_state_new(model)
  }
  # lane w56-r (run 2: BatchFeed.fit(batches = rank-4 int32) "batches must have 1 or 2 dimensions, got 4", p1c2_worker
  # and p1c_feed_rank3; MultiLabelBinarizer.fit / fit_transform of label sets "X must be a numeric matrix ...; got
  # NULL", p3prep_multilabel and lack_b2_mlb; GradientBoosting's eval_set pairs sent as one keyword value, core10
  # eval_set_two_pairs): a fit whose declared array block holds an array the call gives (BatchFeed's batches, a GBDT's
  # eval_set: `rich_kw`), its y (the label sets) or its X, is the RICH call on the chosen state, as `.ml_apply`'s
  # `rich_kw` branch makes it for a fit called by name; was: X and y checked as the plain fit's and every other array
  # sent as a keyword VALUE (refused by the value admission, or by R's own X check before the core)
  dots <- list(...)
  rich <- if (!is.null(meth$rich_kw) && any(names(dots) %in% meth$array_kw & !vapply(dots, is.null, logical(1)))) {
    meth$rich_kw
  } else if (!is.null(meth$rich) && length(meth$rich$arrays) > 0L) {
    block <- vapply(meth$rich$arrays, function(a) a$name, character(1))
    if (any(names(dots) %in% block) || "y" %in% block || (is.null(meth$rich$ragged) && "X" %in% block)) meth$rich
  }
  if (!is.null(rich)) {
    model$state <- state
    given <- list(X = X, y = y, sample_weight = sample_weight,
                  classes = if (is.factor(.classes) || is.character(.classes)) .ml_texts(.classes) else .classes)
    out <- .ml_call_rich(model, method, c(given[!vapply(given, is.null, logical(1))], dots), rich)
    model$in_place <- .partial
    model$n_samples_fit <- NA_integer_
    model$n_features_in <- tryCatch(.Call(C_ml_shape, state)[[1L]], error = function(e) NA_integer_)
    return(list(model = model, output = if (inherits(out, "mojolearn_model")) NULL else out))
  }
  # ABI 10 (lane A3-R): a fit WITHOUT X (a forecaster's series, a label transformer's labels) passes none; a rank-3 X (a
  # sequence model) goes as the X3 form with its step count. Lane w56-r (run 2, py194 TLearner.fit(y, T) with no X: got
  # R's "X must be a numeric matrix ...; got NULL", want the core's "ValueError ... X is required"): no X given goes as
  # none for EVERY fit, and the core refuses a missing required X in its words (was: R's own refusal, an adapter
  # check, for a fit whose inputs lack MOJOLEARN_INPUT_NO_X)
  x3 <- if (is.null(X)) list(X = NULL, steps = 0) else .ml_x3(.check_x(X))
  X <- x3$X
  # ABI 14 (core-labels-out row 4; lane adapters2): y AS R HOLDS IT (`.ml_y`: R's types only), with classes
  # MOJOLEARN_CLASSES_GIVEN (the glue's ml_fit): the core routes it by the method's schema (labels encoded, targets
  # cast, a y taken as given kept, a forecaster's series, a fixed column count) and refuses in its words. (Lane
  # thin8-g2, capi-root2 J1: a y given to a method that reads none is sent too; the core ignores it, scikit-learn's
  # convention, in mojolearn_member_fit and _call_named. Deleted: the inputs-bit test here.)
  y <- if (!is.null(y)) .ml_y(y) else NULL
  if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, "sample_weight")
  # X's column names go to the core (reserved keyword "feature_names_by_name", through mojolearn_member_call_named) for a fit
  # without a training-rows output; a fit_predict / fit_transform is taken by position
  names_in <- if (is.null(X) || isS4(X) || m[[2L]] != 0L || length(dim(X)) != 2L) NULL else .ml_feature_names(X)
  keywords <- .ml_keywords(model, method, ..., .classes = .classes, .names = names_in)
  flags <- (if (.partial) .ml_op_partial_fit else 0) + x3$steps * 65536
  # lane w481: a fit output of a sparse X that keeps its sparse form (fit_transform of Log1pTransformer,
  # TotalCountNormalizer, HighlyVariableGenes): the RESULT asked (no dst: the core refuses a dense dst for a sparse X),
  # answered sparse as transform is (`.ml_sparse_of`). One test per fit
  sparse_fit <- isTRUE(meth$sparse_out) && m[[1L]] == .ml_op_fit && m[[2L]] != 0L && methods::is(X, "sparseMatrix")
  # (lane adopt-r-matlab, core-forms B2: a fit whose Python method returns a result object, the manifest's
  # "result_object" (STL's DecomposeResult), answers it in the same call's RESULT: one call, no attribute reads after)
  if (sparse_fit) {
    r <- .ml_fitting(state, .ml_classed(.Call(C_ml_call_named, state, m[[1L]], X, y, sample_weight,
                                              keywords, m[[2L]] + x3$steps * 65536, 0L, integer(0), integer(0), TRUE)))
    .ml_warn_result(r$fields)
    out <- .ml_sparse_of(X, r$fields)
  } else if ((m[[4L]] == .ml_outputs[["result"]] || identical(meth$call, "result") || !is.null(meth$result_object)) &&
      m[[1L]] == .ml_op_fit) {
    # ABI 10: a FIT method whose outputs are a RESULT (RandomTreesEmbedding's fit_transform: its width is known only
    # after the fit; lane W2-GEN: a fit method of several or data-sized outputs, the template's call "result"):
    # mojolearn_member_call_named with op FIT and the fit_output in the flags' query field
    r <- .ml_fitting(state, .ml_classed(.Call(C_ml_call_named, state, m[[1L]], X, y, sample_weight,
                                              keywords, m[[2L]] + x3$steps * 65536, 0L, integer(0), integer(0), TRUE)))
    .ml_warn_result(r$fields)
    out <- if (.ml_is_csr(r$fields)) .ml_form_answer(r$fields) else .ml_result_value(r$fields, meth)
    if (!is.null(meth$result_object) && !(is.list(out) && !is.null(names(out)))) {
      out <- stats::setNames(list(out), meth$result_object[[1L]])  # (a result object of one field: still its fields)
    }
  } else if (!is.null(names_in) ||
             (m[[2L]] == 0L && !is.null(keywords) && !all(vapply(keywords[[8L]], is.null, logical(1))))) {
    # (the fit that keeps X's names, or (lane thin8-g2, capi-root2 thin7 FOR 8, core8 item 1) a fit / partial_fit
    # given models as keywords: mojolearn_member_call_named, op FIT or PARTIAL_FIT, no output; the handles carried.
    # Deleted, lane del2: the "__classes__" route here; mojolearn_member_fit takes that keyword too since lane
    # core-audit3 C1, so a class count goes on either entry)
    .ml_fitting(state, .ml_classed(.Call(C_ml_call_named, state, m[[1L]], X, y, sample_weight, keywords,
                                         x3$steps * 65536, 0L, integer(0), integer(0), FALSE)))
    out <- NULL
  } else {
    out <- .ml_fitting(state, .ml_classed(.Call(C_ml_fit, state, X, y, sample_weight, m[[2L]],
                                                if (is.null(keywords)) NULL else keywords[1:7], flags)))
    # (lane adapters-thin K2: a training-rows output the core presents in a RESULT, read nested; a list form stays a list)
    # (an int64 training-rows output, the core's words in the dst: answered by the output's name before anything
    # reads it, `.ml_int_answer`; one attribute read for every other output)
    if (is.list(out) && !is.null(attr(out, "ml_form"))) out <- .ml_form_answer(out)
    else if (!is.null(attr(out, "ml_int64", exact = TRUE))) out <- .ml_int_answer(out, .ml_output_name(model, method))
  }
  .ml_warn_notices(state)  # ABI 9: the fit's warnings, as Python raises them at fit
  model$state <- state
  # text labels: classes_ read ONCE here (TEXT, the core's order), the LEVELS of the factor predict returns (the core
  # answers the labels themselves). Only an estimator that HAS classes_ (a classifier, LabelEncoder): HighlyVariableGenes'
  # text batch labels keep no classes_ (lane AUDIT-A2-R). Of several outputs: a list of one character vector an output
  model$classes <- if (is.character(y) && "classes_" %in% .ml_spec(model$estimator)$attributes) {
    .Call(C_ml_attribute, state, "classes_")
  } else if (.partial) model$classes else NULL
  model$in_place <- .partial
  # (thin4-g2: a vector X's rows are the method's form, the core's: NA here)
  model$n_samples_fit <- if (is.null(X)) NROW(y) else if (is.atomic(X) && is.null(dim(X))) NA_integer_ else nrow(X)
  model$n_features_in <- .Call(C_ml_shape, state)[[1L]]
  model$feature_names <- names_in  # (R's record for naming coefficients; the core keeps and matches them)
  # lane wire-gen (G0 "result_class"): a fitted model is also of Python's results class (GEEResults): its R class
  rc <- .ml_spec(model$estimator)$result_r_class
  if (!is.null(rc)) class(model) <- unique(c(rc, class(model)))
  output <- if (is.null(out)) NULL else if (sparse_fit || isS4(out) || is.list(out) || is.null(X)) out else {
    .ml_output(model, method, m[[6L]], out, X)
  }
  list(model = model, output = output)
}

# (lane thin8-g2: `.ml_named_keywords`, the fit keywords padded with NULL handles, is deleted: `.ml_keywords` gives the
# glue's 8-part list, the nested models' states included)

# The fields of a method's RESULT (the glue copied each out in R's layout at every rank: lane adopt-r-matlab, B6), read
# by the one nested reader (`.ml_result_read`): one field (VALUE) as itself, several as a named list (dotted names
# nested: a nested_result method's "a.b" is result$a$b; ABI 15, lane adapters-thin K6: `.ml_nest` and its "a__b" split
# deleted). (Deleted, lane adopt-r-matlab: the per-field `.ml_function_output` reshape and its attribute copy.)
.ml_result_value <- function(fields, meth = NULL) {
  if (is.null(fields)) return(NULL)
  # (several outputs arrive in Python's tuple order: lane thin8-g2, core8 g2b J6, the core keeps a RESULT's fields in
  # the schema's output order, `_result_in_output_order`; deleted: the reorder by the manifest's outputs here)
  .ml_result_read(fields, pairs = meth$pairs, positions = meth$position_outputs)
}

# THE ONE NESTED RESULT READER (ABI 15, lane adapters-thin K1; capi/mojolearn_core.h mojolearn_result_form, the
# "@nesting" grammar of core/result_store.mojo): a RESULT's public fields as the glue read them (src/mojolearn_glue.c
# `ml_result_list`: attr "ml_form" = c(form, nested) and, nested, "ml_nesting" / "ml_nesting_forms" /
# "ml_nesting_counts"). VALUE (not nested): the one field itself (NULL for Python's None); FIELDS: a named list, dotted
# names nested, each "@nesting" path an unnamed list of its items (a tuple too: R has one list); CSR: the list of its
# three arrays (`.ml_csr`). Every container attribute, list answer, nested_result method and cut / list function output arrives
# this way. (Deleted: the "one field -> the value" rule of its own, `.ml_nest`, `.ml_contain`, `.ml_split_outputs`, the
# function cut.)
# `answer` FALSE (a call's nested outputs, `.ml_call_rich` and `.ml_function_outputs`): every int64 field stays the
# glue's carrier, because the tensor ids, state handles and state rows read its numbers and its exact words first;
# the caller answers what is left by name (`.ml_int_outs`), once.
# THE NAME AN int64 FIELD IS ANSWERED BY (`.ml_int_answer`): its key's last segment that is not an item's position (an
# item "<output>.<i>" of a list output is its output's), "" where every segment is one; `pairs` (the method's, a
# splitter's split: c("train", "test")) names a pair's sides "<j>.0" / "<j>.1" (core member_result.mojo
# `member_result_pairs`), both positions by the schema: an R integer; a field named in `positions` (the method's
# `position_outputs`: RandomStream.permutation's "values") is a position too.
.ml_result_read <- function(fields, answer = TRUE, pairs = NULL, positions = NULL) {
  form <- attr(fields, "ml_form")
  kind <- if (is.null(form)) 1L else form[[1L]]
  nested <- !is.null(form) && form[[2L]] != 0L
  take <- if (answer) .ml_int_answer else function(x, name, position) x
  if (kind == 0L && !nested) {
    if (length(fields) == 0L) return(NULL)
    one <- if (is.null(names(fields))) "" else names(fields)[[1L]]
    return(take(fields[[1L]], one, nzchar(one) && one %in% positions))
  }
  out <- list()
  for (k in names(fields)) {
    segments <- .ml_segments(k)
    item <- grepl("^[0-9]+$", segments)
    side <- !is.null(pairs) && length(segments) == 2L && all(item)
    leaf <- if (side) pairs[[as.integer(segments[[2L]]) + 1L]]
            else if (any(!item)) as.character(segments[!item][[sum(!item)]]) else ""
    out <- .ml_place(out, segments, take(fields[[k]], leaf, side || (nzchar(leaf) && leaf %in% positions)))
  }
  if (nested) out <- .ml_nesting(out, attr(fields, "ml_nesting"), attr(fields, "ml_nesting_forms"),
                                 attr(fields, "ml_nesting_counts"))
  if (kind == 5L) out <- .ml_csr(out)  # MOJOLEARN_RESULT_FORM_CSR
  out
}

# THE KEY SEGMENTS (capi/mojolearn_core.h beside MOJOLEARN_NESTING_MAPPING): a dotted path's segments, each decoded BY
# THE CORE (mojolearn_result_key, through the glue's ml_keys: one .Call per path): the key's text, an int key's digits,
# a float key's repr; a bool key R's "TRUE" / "FALSE" and None R's "NULL" (R's names for them, by the key's value kind).
# A path is decoded once per process and then read from `.ml_key_memo` (one hashed lookup), as Python's `_segment`
# keeps each decoded segment: get_params, cv_results_ and keyed attributes read in a user's loop over folds or models
# make no core call for a path already decoded (was: one .Call per path on every read). The decoding is a function of
# the path's bytes and the answer is an immutable character vector; a refusal raises and is not kept. Bounded: past
# 4096 paths the memory starts again empty.
.ml_key_memo <- new.env(parent = emptyenv())
.ml_key_memo$keys <- new.env(hash = TRUE, parent = emptyenv())
.ml_key_memo$count <- 0L
.ml_key_forget <- function() {
  .ml_key_memo$keys <- new.env(hash = TRUE, parent = emptyenv())
  .ml_key_memo$count <- 0L
  invisible(NULL)
}
.ml_segments <- function(path) {
  memo <- .ml_key_memo$keys
  if (nzchar(path)) {
    kept <- memo[[path]]
    if (!is.null(kept)) return(kept)
  }
  keys <- .Call(C_ml_keys, strsplit(path, ".", fixed = TRUE)[[1L]])
  kind <- attr(keys, "kind")
  attr(keys, "kind") <- NULL
  logical_key <- kind == .ml_value_kinds[["bool"]]
  keys[logical_key] <- toupper(keys[logical_key])
  keys[kind == .ml_value_kinds[["None"]]] <- "NULL"
  if (nzchar(path)) {
    if (.ml_key_memo$count >= 4096L) {
      .ml_key_forget()
      memo <- .ml_key_memo$keys
    }
    assign(path, keys, envir = memo)
    .ml_key_memo$count <- .ml_key_memo$count + 1L
  }
  keys
}

# AN INTEGER ANSWER BY ITS SCHEMA RANGE (Andrew, 2026-12-14: "Preserve exact integer semantics. Put the intended
# attribute type and range in the schema. Avoid data-dependent public type changes where possible. Never silently lose
# integer precision in R."). `x` an int64 the glue read, in one of its two exact forms; `name` the attribute's, the
# parameter's or the output's name:
#   THE CARRIER (`ml_int64_carrier`: every int64 of a RESULT, an attribute or a function's scalar): R's doubles, the
#   exact words in attr "ml_int64" (a double vector whose bytes are the words);
#   A DST THE CORE WROTE AS int64 (`ml_result`: a method's output of rows): attr "ml_int64" is TRUE and x's OWN bytes
#   are the words, in x's dim. It holds no numbers, so it is answered here before anything reads it.
# The type is the schema's for that name, the same on every dataset and on every path (an attribute, a parameter, a
# method's or a function's output, by a dst or a RESULT):
#   a name of `.ml_int32_names` (core/schema/int_ranges/int_ranges.json: its "int32", whose definition bounds it to 32
#   bits, a count or an iteration number; and its "r_int32", a POSITION R indexes by: a bit64::integer64 or a double
#   index silently selects nothing), or `position` TRUE (a position by its method or function: a splitter's pair, a
#   function's `position_outputs`), an R integer; a value outside int32, or INT_MIN (R's NA), is refused in words,
#   never passed off as a number (an R vector has at most 2^31 - 1 elements, so a position past it indexes nothing)
#   every other name (64-bit exact) a bit64::integer64 of the words where bit64 is installed, else the exact decimal
#   texts (a character vector); never a double, which rounds past 2^53
# Every other field as it is. The words are read by the glue only for the two answers that need a pass over them
# (`ml_int64_read`: their doubles for an int32 name of a dst, their texts without bit64); a bit64::integer64 takes them
# as they are. (Was: the texts made by the glue for every answer, attr "ml_words"; a method's or a function's output a
# plain double; before that an R integer chosen when every value fitted one.)
.ml_int_answer <- function(x, name = "", position = FALSE) {
  bits <- attr(x, "ml_int64", exact = TRUE)
  if (is.null(bits)) {
    # (an int32 field read as R's integer: INT_MIN, the core's value, would read as R's NA: refused, never shown as NA)
    if (typeof(x) == "integer" && !is.factor(x) && anyNA(x)) {
      stop(sprintf("mojolearn core: %s holds -2147483648, which R's integer cannot hold (it is R's NA)", name),
           call. = FALSE)
    }
    return(x)
  }
  d <- dim(x)
  own <- isTRUE(bits)
  if (own) {
    bits <- x
    attributes(bits) <- NULL  # (the words alone: no dim, no mark)
  }
  if (isTRUE(position) || (length(name) == 1L && !is.na(name) && name %in% .ml_int32_names)) {
    v <- if (own) .Call(C_ml_int64_read, bits, FALSE) else as.vector(unclass(x))
    attributes(v) <- NULL
    if (any(v > 2147483647 | v < -2147483647)) {
      stop(sprintf(paste0("mojolearn: %s holds %s, outside the 32-bit range of R's integer (a count its schema bounds ",
                          "to 32 bits, or a position: an R vector has at most 2^31 - 1 elements); refused, never ",
                          "rounded"), if (nzchar(name)) name else "a position output",
                   .ml_words(x, bits)[which(v > 2147483647 | v < -2147483647)[[1L]]]), call. = FALSE)
    }
    out <- as.integer(v)
    if (!is.null(d)) dim(out) <- d
    return(out)
  }
  if (requireNamespace("bit64", quietly = TRUE)) {
    if (!is.null(d)) dim(bits) <- d
    return(structure(bits, class = "integer64"))
  }
  words <- .ml_words(x, bits)
  if (!is.null(d)) dim(words) <- d
  words
}

# The exact decimal texts of an int64 answer `x` whose words are `bits`: the texts the glue attached where it reads a
# handful of handles (attr "ml_words": a given handle), else made from the words by the glue (`ml_int64_read`).
.ml_words <- function(x, bits) {
  words <- attr(x, "ml_words", exact = TRUE)
  if (is.null(words)) .Call(C_ml_int64_read, bits, TRUE) else words
}

# An output of a call, answered by its name where the glue read it as an int64 (`.ml_int_answer`), as it is otherwise:
# the one place every method's and function's output passes on its way to the caller. One attribute read per output.
.ml_int_out <- function(v, name, position = FALSE) {
  if (is.null(attr(v, "ml_int64", exact = TRUE))) v else .ml_int_answer(v, name, position)
}

# `.ml_int_out` of a function's output: a named list of fields (an output of one RESULT field per key) each by its own
# name; an unnamed item (a list output's item, a fold of default_folds' train, a cluster of butina_clustering's
# members) by its output's name and mark, as it is one of its values. A model, a result object or a data frame is not
# walked (a classed list is one value).
.ml_int_outs <- function(v, name, position = FALSE) {
  if (is.list(v) && !is.object(v) && length(v) > 0L) {
    nm <- names(v)
    for (i in seq_along(v)) {
      own <- !is.null(nm) && !is.na(nm[[i]]) && nzchar(nm[[i]])
      v[i] <- list(.ml_int_outs(v[[i]], if (own) nm[[i]] else name, !own && isTRUE(position)))
    }
    return(v)
  }
  .ml_int_out(v, name, position)
}

# The name of output `k` of `method` as the core declares it (`.ml_method_outputs`, read once per method per session):
# the name an int64 output's range is stated under ("" where the method declares none).
.ml_output_name <- function(model, method, k = 1L) {
  o <- .ml_method_outputs(model, method)
  if (o$n >= k && length(o$names) >= k) o$names[[k]] else ""
}

# An integer answer of this package (an R integer, a bit64::integer64, its decimal texts, or the glue's carrier) as
# R's own numbers, its dim kept, where R itself needs numbers (a sparse matrix's i and p, a shape, a tensor id, a
# label's level): exact below 2^53; a value past it has no R number and is refused in words, never rounded. An
# integer64's words are read by the glue (`ml_int64_read`), never through its double bytes. Once per answer.
.ml_whole <- function(x, what) {
  d <- dim(x)
  if (inherits(x, "integer64")) {
    bits <- unclass(x)
    attributes(bits) <- NULL
    v <- .Call(C_ml_int64_read, bits, FALSE)
  } else {
    v <- as.double(x)  # (a carrier's doubles, R's integers or the decimal texts; attributes dropped)
  }
  if (any(abs(v) >= 9007199254740992, na.rm = TRUE)) {
    stop(sprintf("mojolearn: %s holds an integer past 2^53, which R cannot index by", what), call. = FALSE)
  }
  if (!is.null(d)) dim(v) <- d
  v
}

# GIVEN HANDLES (lane adopt-r-matlab; core-forms B1 / B3 / B4 and the AUDIT ADDENDA): a MOJOLEARN_DTYPE_ESTIMATOR field
# of present, get_params or a grid candidate is the handle the CALLER GAVE (the glue reads its word, class
# "mojolearn_given_handle", and never adopts it): each is answered as the R model it came from, by the record the state
# keeps of the models it was made with (attr "ml_given" of its pointer: their state words and the models,
# `.ml_state_new`). A top-level value holding a handle not in that record (a state cloned since, or remade from its
# values) is the value R holds under that key in `params` (as `.ml_param_value` answered a nested estimator). A walk
# over the answer's structure only.
# THE EXACT WORD OF A STATE HANDLE: element `i` of an int64 field in the glue's carrier, as its decimal text: the text
# the glue attached (attr "ml_words": a given handle), else the text of its exact word (attr "ml_int64", element `i`
# in the carrier's own order: column-major for a matrix; the glue's `ml_int64_read`), else, for a plain number, the
# double's own text ("%.0f", exact below 2^53). ml_adopt_state takes it; `.ml_given` compares it with ml_state_word's
# text.
.ml_word <- function(v, i) {
  # (element i must exist: R's `bits[i]` past the end is NA, whose bytes would read as another word)
  if (i < 1L || i > length(v)) stop(sprintf("mojolearn: a handle word at %d of %d", i, length(v)), call. = FALSE)
  words <- attr(v, "ml_words", exact = TRUE)
  if (!is.null(words)) return(words[[i]])
  bits <- attr(v, "ml_int64", exact = TRUE)
  if (is.double(bits)) return(.Call(C_ml_int64_read, bits[i], TRUE)[[1L]])
  # (an answered integer: a bit64::integer64's word read by the glue, never its double bytes; a decimal text as it is)
  if (inherits(v, "integer64")) return(.Call(C_ml_int64_read, as.vector(unclass(v))[i], TRUE)[[1L]])
  if (is.character(v)) return(v[[i]])
  sprintf("%.0f", as.double(unclass(v))[[i]])
}

.ml_given <- function(out, state, params) {
  given <- attr(state, "ml_given", exact = TRUE)
  walk <- function(v) {
    if (inherits(v, "mojolearn_given_handle")) {
      # (the handle's EXACT decimal text against the given states' texts: a handle past 2^53 has no exact double)
      at <- if (is.null(given)) NA_integer_ else match(.ml_word(v, 1L), given$words)
      if (is.na(at)) stop(structure(class = c("mojolearn_unmapped", "condition"), list(message = "", call = NULL)))
      return(given$models[[at]])
    }
    if (is.list(v) && !inherits(v, "mojolearn_model") && length(v) > 0L) v[] <- lapply(v, walk)
    v
  }
  for (k in names(out)) {
    out[k] <- list(tryCatch(walk(out[[k]]), mojolearn_unmapped = function(e) params[[k]]))
  }
  out
}

.ml_is_csr <- function(fields) {
  form <- attr(fields, "ml_form")
  !is.null(form) && form[[1L]] == 5L  # MOJOLEARN_RESULT_FORM_CSR
}

# The answer of a call the core presents in a RESULT (src/mojolearn_glue.c `ml_first_field`: TEXT labels, THE LIST
# FORM): the nested reading; a list form's FIELDS root {"<output>": [arrays]} answers the list itself.
.ml_form_answer <- function(fields) {
  # a method's CSR answer (sparse_output = TRUE) is a Matrix dgRMatrix with its shape, as a sparse X's answer is; the
  # container attributes keep the list of three arrays (`.ml_csr`)
  if (.ml_is_csr(fields)) {
    if (!requireNamespace("Matrix", quietly = TRUE)) {
      stop("a sparse answer needs the package Matrix", call. = FALSE)
    }
    return(.ml_sparse_of(NULL, fields))
  }
  out <- .ml_result_value(fields)
  if (is.list(out) && length(out) == 1L && !is.null(names(out))) out[[1L]] else out
}

.ml_place <- function(x, parts, value) {
  if (length(parts) == 1L) {
    x[parts] <- list(value)  # (list(): a NULL field stays a field)
    return(x)
  }
  head <- parts[[1L]]
  inner <- if (is.list(x[[head]])) x[[head]] else list()
  x[[head]] <- .ml_place(inner, parts[-1L], value)
  x
}

# The "@nesting" paths applied in the core's order, the deepest first and the root "" last (lane w712a: the sort by depth
# deleted): a container path's items by position ("0" .. "n-1", an item with no field an empty list), a leaf field's
# elements as they are (an R vector already is its list).
.ml_nesting <- function(out, paths, forms, counts) {
  if (is.null(paths)) return(out)
  for (k in seq_along(paths)) {  # driver-loop: over the RESULT's nesting paths (a handful)
    path <- as.character(paths[[k]])
    parts <- if (nzchar(path)) .ml_segments(path) else character(0)
    if (isTRUE(as.integer(forms[[k]]) == 3L)) {
      # MOJOLEARN_NESTING_MAPPING (count 0; core-forms AUDIT ADDENDA): an EMPTY mapping at that path, R's empty named
      # list (lane adopt-r-matlab; it has no field of its own)
      made <- structure(list(), names = character(0))
      if (length(parts) == 0L) out <- made else out <- .ml_place(out, parts, made)
      next
    }
    node <- if (length(parts) == 0L) out else tryCatch(out[[parts]], error = function(e) NULL)
    if (is.null(node)) node <- list()  # (a container with no field of its own: its items are empty)
    n <- as.integer(counts[[k]])
    if (!is.list(node)) next  # a leaf's elements: the R vector itself
    made <- lapply(seq_len(n) - 1L, function(i) {
      v <- node[[as.character(i)]]
      if (is.null(v) && !(as.character(i) %in% names(node))) list() else v
    })
    if (length(parts) == 0L) out <- made else out[[parts]] <- made
  }
  out
}

# A CSR RESULT (data, indices, indptr: the logical matrix's 0-based CSR; shape; only a "csr" container attribute) as
# the unnamed list of its three arrays, in the one order of every sparse answer (lane w907a: data, indices, indptr; it was
# indptr first here alone), each as stored (an int64 one by its schema range, `.ml_int_answer`: indptr and indices exact, a
# bit64::integer64 or their decimal texts; `.ml_whole` gives R's numbers of them). No sparse class of the base language
# takes the shape (plan.py RUNTIME_CARRIED_KEYS "csr_shape"). The shape field is not part of it.
.ml_csr <- function(f) list(f$data, f$indices, f$indptr)

# ROW / COLUMN / NODE POSITIONS: the core writes them in the state's index base (1 for R:
# mojolearn_estimator_index_base on every adopted state, "__index_base__" on every function call; src/core/index_base.mojo)
# and answers "none" (OPTICS' predecessor_ of the first row, a search's missing neighbour) as -1 in every base
# (Andrew, 2026-12-09, decided item 4). R reads them as written: `.ml_positions` (its NA map of the "none" word) and the
# generated `positions` lists it read are deleted (thin6-g2).

# The core's operation words this runtime names (capi/mojolearn_core.h MOJOLEARN_OP_FIT / _PARTIAL_FIT).
.ml_op_fit <- 3L
.ml_op_partial_fit <- 11L

# One method over a fitted model (predict, transform, inverse_transform, predict_proba, score, and every generated
# method). ABI 10 (lane A3-R): X may be NULL (a method without X: get_depth, sample, __len__), sparse or of rank 3;
# y is a classifier's labels (text or numbers, as at fit), a label transformer's labels or a regressor's targets;
# `keywords` the method's keywords by name (the core checks them in Python's words). A method with keywords, without
# X, with several outputs or whose outputs are a RESULT goes through mojolearn_member_call_named (`.ml_call_named`);
# every other one keeps mojolearn_member_call (one call, no keyword packing).
.ml_apply <- function(model, method, X, y = NULL, sample_weight = NULL, keywords = list()) {
  spec <- .ml_spec(model$estimator)$methods[[method]]
  if (!is.null(spec$rich_kw) && any(names(keywords) %in% spec$array_kw &
                                    !vapply(keywords, is.null, logical(1)))) {
    # lane wire-gen2 (lack-a2 W10): a fit GIVEN keyword arrays (eval_set, group_id, ...) sends them in the array block
    given <- list(X = X, y = y, sample_weight = sample_weight)
    return(.ml_call_rich(model, method, c(given[!vapply(given, is.null, logical(1))], keywords), spec$rich_kw))
  }
  if (!is.null(.ml_spec(model$estimator)$methods[[method]]$rich)) {
    # lane wire-gen (ABI 13): a method of the rich form (array block, C55 outputs, a typed admission)
    given <- list(X = X, y = y, sample_weight = sample_weight)
    return(.ml_call_rich(model, method, c(given[!vapply(given, is.null, logical(1))], keywords)))
  }
  state <- .ml_live_state(model)
  m <- .ml_method(model, method)
  x3 <- list(X = NULL, steps = 0)
  if (!is.null(X)) x3 <- .ml_x3(.check_x(X, "newdata"))
  X <- x3$X
  # thin5-g2 (thin4-core D1 a): a method stating an x form takes a vector or an array in that form (the glue asks
  # mojolearn_member_call_form, lane behind-c-b E2): no steps word. (Wave 32: the answer of every described X is in X's
  # terms, the glue's rule for every method; `xform` is no longer handed to the glue)
  if (isTRUE(spec$xform)) x3$steps <- 0
  # ABI 14 (row 32; lane adapters2): a model fitted on named columns hands X's names to the core (reserved keyword
  # "feature_names_by_name", R's convention: adapters3, wire6 W6-1), which matches the columns by name in R's rule and
  # words; a method whose X is not in the fit's feature space (R/frames.R `.ml_positional_methods`) is taken by position
  if (!is.null(model$feature_names) && !is.null(X) && !isS4(X) && length(dim(X)) == 2L && !is.null(colnames(X)) &&
      !(method %in% .ml_positional_methods)) {
    keywords <- c(keywords, list(feature_names_by_name = .ml_texts(colnames(X))))
  }
  if (!is.null(y)) y <- .ml_y(y)  # as R holds it: the core reads it in the form its fit took (lane adapters2)
  # ABI 8 (lane PASS2-WIRE): score's sample_weight, handed to the core (the weighted accuracy or R^2)
  if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, "sample_weight")
  form <- m[[4L]]
  outs <- .ml_method_outputs(model, method)
  meth <- .ml_spec(model$estimator)$methods[[method]]
  if (isTRUE(meth$sparse_out) && methods::is(X, "sparseMatrix")) {
    # lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): the answer kept in a RESULT, returned sparse
    return(.ml_sparse_answer(model, state, method, m, X, keywords, x3$steps))
  }
  if (form == .ml_outputs[["self"]]) {
    # lane w54-r (r_template.py r_method_reason: an in-place method answering the model, Sequential's linear / relu /
    # ...): the call changes `state`, and the model returned holds it (a model with no state yet gets the one made for
    # this call, `.state`), R's `m <- linear(m, units = 4L)`. One call, as before for every other method
    .ml_call_named(model, state, method, m, outs, X, y, sample_weight, keywords, x3$steps)
    model$state <- state
    model$built <- TRUE  # (lane w56-r: its fit runs on this state, `.ml_fit`)
    return(invisible(model))
  }
  if (length(keywords) > 0L || is.null(X) || form == .ml_outputs[["result"]] || outs$n > 1L || !is.null(meth$call)) {
    # (lane adopt-r-matlab, core-forms B2: a method returning Python's result object, the manifest's "result_object",
    # is a FIT, answered by the core in its RESULT through `.ml_fit` / `.ml_fitted`; the schema states it for no other
    # method (STL.fit only), so the branch here that read its attributes after the call is gone)
    return(.ml_call_named(model, state, method, m, outs, X, y, sample_weight, keywords, x3$steps))
  }
  if (form == .ml_outputs[["scalar"]]) {
    return(.ml_noticed(.ml_classed(.Call(C_ml_call, state, m[[1L]], X, y, m[[7L]], sample_weight, x3$steps)), state))
  }
  # m[[7L]]: the method's query (-1 none; ABI 8), handed to the core as the call's query field
  out <- .ml_noticed(.ml_classed(.Call(C_ml_call, state, m[[1L]], X, y, m[[7L]], NULL, x3$steps)), state)
  # ABI 15 (lane adapters-thin K2): an answer the core presents in a RESULT (TEXT labels; THE LIST FORM of a fit of
  # several outputs: a list of one matrix per output) is read by the one nested reader; the list is the answer.
  # (Deleted: `.ml_split_outputs`, the counts read after the call and the column cut.)
  if (is.list(out) && !is.null(attr(out, "ml_form"))) {
    out <- .ml_form_answer(out)
    if (is.list(out) || isS4(out)) return(out)  # (S4: a CSR answer, a dgRMatrix)
  }
  # (an int64 output, the core's words in the dst: answered by the output's name before `.ml_output` names it)
  first <- if (outs$n >= 1L) outs$names[[1L]] else ""
  .ml_output(model, method, m[[6L]], .ml_int_out(out, first, first %in% meth$position_outputs), X)
}

# thin3-g2 (manifest "iterated": LeavePOut.split over split_window; put back after thin2-core, whose split_window
# answers each window's splits as (train, test) pairs): R's lazy form of the METHOD (the generic, `.ml_apply_any`), an
# iterator FUNCTION: each call answers the next pair, list(train, test) as `.ml_result_read` reads the core's pair
# (positions from 1: the state's index base, as every R position output), and NULL past the end; the count read once
# (`total`), the window method called once per `chunk` pairs as they are asked (nothing cut or shifted here). The
# method asked by name (`.ml_apply(model, "split", ...)`) keeps its whole answer.
.ml_windows <- function(.model, .it, X = NULL, y = NULL, ...) {
  model <- .model  # (lane w56-r: a split keyword never matches these formals by prefix, `.ml_apply_any`'s rule)
  it <- .it
  keywords <- list(...)
  total <- .ml_apply(model, it$total, X, y, keywords = keywords)
  n <- as.integer(if (length(total) > 0L) total[[1L]] else 0L)
  start <- 0L
  buffer <- list()
  function() {
    if (length(buffer) == 0L) {
      if (start >= n) return(NULL)
      buffer <<- as.list(.ml_apply(model, it$window, X, keywords = list(start = start, count = it$chunk)))
      start <<- start + it$chunk
      if (length(buffer) == 0L) return(NULL)
    }
    item <- buffer[[1L]]
    buffer <<- buffer[-1L]
    item
  }
}

# lane wire-gen2 (C60 "output" "same" / "csr", contract A3.6): a method whose result keeps a sparse X's form, called with
# the sparse X and its answer kept in a RESULT. The fields: `data` (in X's stored order when the core keeps X's
# structure: X itself with those values, a numeric Matrix of X's class), else the logical matrix's 0-based CSR
# (`indptr`, `indices`, `shape`): a dgRMatrix. Decoding, never computing.
.ml_sparse_answer <- function(model, state, method, m, X, keywords, steps) {
  meth <- .ml_spec(model$estimator)$methods[[method]]
  kw <- if (length(keywords) > 0L) .ml_value_parts(model$estimator, keywords) else NULL
  flags <- .ml_call_flags(m, steps)
  r <- .ml_noticed(.ml_classed(.Call(C_ml_call_named, state, m[[1L]], X, NULL, NULL, kw, flags, 0L, integer(0),
                                     integer(0), TRUE)), state)
  .ml_warn_result(r$fields)
  .ml_sparse_of(X, r$fields)
}

# The sparse answer of a RESULT's fields data / indices / indptr / shape in X's Matrix form (absent structure: X's own),
# for transform (`.ml_sparse_answer`) and a fit output (`.ml_fit`; lane w481).
.ml_sparse_of <- function(X, f) {
  if (is.null(f$indptr) || is.null(f$indices)) {
    out <- methods::as(X, "dMatrix")
    out@x <- as.numeric(f$data)
    return(out)
  }
  # (the slots of the Matrix package's dgRMatrix written by the core, the glue's `ml_sparse_slots`: an index or an offset
  # past int32, which that class holds, is refused in its words)
  dims <- if (is.null(f$shape)) dim(X) else as.integer(.ml_whole(f$shape, "the sparse answer's shape"))
  slots <- .ml_classed(.Call(C_ml_sparse_slots, f$data, f$indices, f$indptr, dims))
  methods::new("dgRMatrix", j = slots$j, p = slots$p, x = slots$x, Dim = dims)
}

# mojolearn_member_call_named of `method` (`.ml_apply`): its keywords as named values of the method's parameter types
# (nested models as their states), the query (+ 1) and the step count as the flags; a RESULT method's fields, a
# scalar's value, or its one or two outputs of rows (sized by the core; the first one's dtype the core's answer, a
# second its own), the first as `.ml_output` gives it, two as a named list.
.ml_call_named <- function(model, state, method, m, outs, X, y, sample_weight, keywords, steps) {
  kw <- NULL
  meth <- .ml_spec(model$estimator)$methods[[method]]
  call <- if (is.null(meth$call)) "" else meth$call
  if (length(keywords) > 0L) {
    nm <- names(keywords)
    if (is.null(nm) || any(nm == "")) {
      stop(sprintf("%s() takes its keywords by name", method), call. = FALSE)
    }
    # (lane adopt-r-matlab, core-forms B5: no value type read here: one text goes untyped and the core makes it a list
    # of one where the parameter takes texts, get_feature_names_out's input_features (was the "names" call's own
    # "texts|None" type); the reserved names keyword is marked by `.ml_apply`, `.ml_texts`)
    kw <- .ml_value_parts(model$estimator, keywords)
  }
  form <- m[[4L]]
  # (lane w56-r, run 2 CrostonClassic.forecast(y, h = 4): "a FIT without a fit output (its query field) writes no
  # output to size": a FIT-op method's query field is its fit output, `.ml_call_flags`)
  flags <- .ml_call_flags(m, steps)
  # lane W2-GEN (features 2, 3): the template's call form "result" (several, data-sized, X-less or keyword-sized
  # outputs) and "names" (op NAMES) take every output from a RESULT, n_dst 0 (ABI 11: mojolearn_member_call_named
  # keeps every output of a rows method in the RESULT); "rows" keeps the sized dsts
  result <- form == .ml_outputs[["result"]] || call %in% c("result", "names")
  n_dst <- if (!result && form == .ml_outputs[["rows"]]) min(max(outs$n, 1L), 2L) else 0L
  dtypes <- if (n_dst > 0L) c(-1L, if (n_dst > 1L) outs$dtypes[[2L]])[seq_len(n_dst)] else integer(0)
  ranks <- if (n_dst > 0L) {
    r <- if (outs$n >= n_dst) outs$ranks[seq_len(n_dst)] else rep(2L, n_dst)
    as.integer(ifelse(r == 1L, 1L, 2L))
  } else integer(0)
  # (want_result: 1 the RESULT kept (wave 32: no 2, the x form mark: the glue presents every described X in X's terms); lane
  # adopt-r-matlab, core-forms B3: 4 or-ed in for a grid candidate's values, the glue reading a nested estimator as the
  # handle the caller gave, never adopted)
  grid <- meth$grid_candidates
  r <- .ml_noticed(.ml_classed(.Call(C_ml_call_named, state, m[[1L]], X, y, sample_weight, kw, flags, n_dst,
                                     as.integer(dtypes), ranks,
                                     as.integer(result) + (if (is.null(grid)) 0L else 4L))), state)
  .ml_warn_result(r$fields)  # a method's RESULT warnings (mojolearn_result_notice), as Python raises them
  if (call == "names") {
    # get_feature_names_out: the RESULT's TEXT field "names", a character vector
    return(if (is.null(r$fields$names)) character(0) else as.character(r$fields$names))
  }
  if (!is.null(grid)) {
    # lane adopt-r-matlab (core-forms B3, A PUBLIC CHANGE: README): ParameterGrid / ParameterSampler `x[[i]]` and
    # their list are the candidates' VALUES, as Python's ParameterGrid[i]: a named list of parameter -> value ("one"),
    # or a list of them ("list"); a nested estimator the model R gave (`.ml_given`). Was the positions of each value in
    # its candidate list, the core's "choices".
    f <- r$fields
    if (identical(grid, "one")) {
      form <- attr(f, "ml_form")
      if (!is.null(form)) form[[1L]] <- 1L  # (a mapping by name, of one parameter too)
      attr(f, "ml_form") <- form
      return(.ml_given(.ml_result_value(f), state, list()))
    }
    return(lapply(.ml_result_value(f), function(one) .ml_given(one, state, list())))
  }
  if (result) {
    if (.ml_is_csr(r$fields)) return(.ml_form_answer(r$fields))
    out <- .ml_result_value(r$fields, meth)
    # one output of rows by the method's role (a label transformer's labels, a row vector)
    if (!is.list(out) && !is.null(out) && form == .ml_outputs[["rows"]]) {
      out <- .ml_output(model, method, m[[6L]], out, X)
    }
    return(out)
  }
  if (form != .ml_outputs[["rows"]]) return(r$value)
  if (n_dst == 1L) {
    # (ABI 14: an output the core presents in a RESULT field, TEXT labels, comes back as that field, no dst; ABI 15,
    # lane adapters-thin K2: THE LIST FORM, a list of one matrix per output, read by the one nested reader)
    # (an int64 output, the core's words in the dst: answered by the output's name, `.ml_int_out`, here and below)
    one <- if (length(r$outputs) == 0L && !is.null(r$fields)) .ml_form_answer(r$fields)
           else .ml_int_out(r$outputs[[1L]], if (outs$n >= 1L) outs$names[[1L]] else "",
                            outs$n >= 1L && outs$names[[1L]] %in% meth$position_outputs)
    if (isS4(one) || (is.list(one) && !is.data.frame(one))) return(one)
    return(.ml_output(model, method, m[[6L]], one, X))
  }
  out <- r$outputs
  names(out) <- outs$names[seq_len(n_dst)]
  for (k in seq_along(out)) {
    out[k] <- list(.ml_int_out(out[[k]], names(out)[[k]], names(out)[[k]] %in% meth$position_outputs))
  }
  out
}

.ml_has <- function(model, method) method %in% names(.ml_spec(model$estimator)$methods)

# `x[[i]]` of a class whose Python class has __getitem__ (the generated `[[.<class>`; R_PROTOCOL): a name reads the
# model's own field (R's list access, which the runtime uses); a position counts from 1, as R's [[ does, and is sent as
# given: the core takes it from the state's base (lane core12: the getitem keyword is a positions keyword; lane del-g2
# deleted its attr "ml_base1", the MOJOLEARN_VALUE_BASE1 mark that now shifted it twice).
.ml_getitem <- function(x, method, keyword, i) {
  if (is.character(i)) return(.subset2(x, i))
  if (!is.numeric(i) || length(i) != 1L || is.na(i) || i < 1 || i != round(i)) {
    stop(sprintf("[[ of a %s takes one position from 1", x$estimator), call. = FALSE)
  }
  .ml_apply(x, method, NULL, keywords = stats::setNames(list(as.integer(i)), keyword))
}

# `...`: the fit method's keywords by name (RandomForest's feature_importances = TRUE), checked by the core. X NULL:
# a fit without X (ABI 10: a forecaster's series, a label transformer's labels, given as y); elsewhere the core
# refuses the missing X in its words.
fit.mojolearn_model <- function(.model, X = NULL, y = NULL, sample_weight = NULL, ...) {
  model <- .model  # (lane w80-r-adapter: a fit keyword `mode` / `m` never matches the model formal, the generic's rule)
  # lane w54-r (run ea51e7676f, p1c2_distributed_part: "fit refused: DistributedProgram is not made by its constructor"):
  # a class whose `fit` is NO fit of the core's (DistributedProgram.fit, a training loop over its own state: op
  # PREDICT, a rich call) is called as its method, on the model's own state; a fit made a clone or a new state by
  # name, which such a state refuses. One cached read of the core's op word per fit (`.ml_method`)
  if (!(.ml_method(model, "fit")[[1L]] %in% c(.ml_op_fit, .ml_op_partial_fit))) {
    given <- list(X = X, y = y, sample_weight = sample_weight)
    return(do.call(.ml_apply_any, c(list(model, "fit"), given[!vapply(given, is.null, logical(1))], list(...))))
  }
  .ml_fitted(.ml_fit(model, "fit", X, y, sample_weight, ...), "fit")
}

# What a fit returns: the fitted model, or (lane W2-GEN, feature 6: the manifest's "result_object", STL's fit returning
# a DecomposeResult) Python's result object: its fields as the core answered them in the fit's RESULT (lane
# adopt-r-matlab, core-forms B2: `.ml_fit`), classed by the Python class's snake name, the fitted model as its
# attribute "model". (Deleted: `.ml_result_object`, one attribute() read per field after the fit.)
.ml_fitted <- function(fitted, method) {
  meth <- .ml_spec(fitted$model$estimator)$methods[[method]]
  if (is.null(meth$result_object)) return(fitted$model)
  cls <- if (is.null(meth$result_class) || !nzchar(meth$result_class)) character(0)
         else paste0("mojolearn_", tolower(gsub("([a-z0-9])([A-Z])", "\\1_\\2", meth$result_class)))
  structure(fitted$output, class = c(cls, "mojolearn_result"), model = fitted$model, python_class = meth$result_class)
}

# A public method name (offer.public_name: MCMC's fit is Python's `run`) as the estimator's C method name.
.ml_public <- function(model, name) {
  c_name <- .ml_spec(model$estimator)$public[name]
  if (is.null(c_name) || is.na(c_name)) name else unname(c_name)
}

# `x$name` of a class whose Python class has __call__ (the generated `$.<class>`; R_PROTOCOL): x$call(...) calls the
# model (Python's model(...)); every other name is the model's own field, read exactly as the runtime reads it.
.ml_dollar <- function(x, name, method) {
  if (identical(name, "call")) return(function(X = NULL, ...) .ml_apply(x, method, X, keywords = list(...)))
  .subset2(x, name)
}

# lane thin8-g2 (core8 "R: fit_transform / fit_predict keep the fitted model"; mrun-g2's R skip): R models are values,
# so the answer carries the model the call fitted as its attribute "model" (`attr(out, "model")`): predict / transform
# on it go on from that fit, as Python's fit_transform leaves its object fitted. The output itself is unchanged.
.ml_fitted_output <- function(fitted) {
  out <- fitted$output
  if (is.null(out)) return(fitted$model)
  attr(out, "model") <- fitted$model
  out
}

# (lane w56-r, run 2 p3prep_multilabel: "fit_transform refused: argument "X" is missing, with no default": a fit with no
# X, MultiLabelBinarizer's label sets given as y, as `fit` takes it: X defaults to NULL, the core refuses a missing
# required X in its words)
fit_predict.mojolearn_model <- function(.model, X = NULL, y = NULL, sample_weight = NULL, ...) {
  .ml_fitted_output(.ml_fit(.model, "fit_predict", X, y, sample_weight, ...))
}

fit_transform.mojolearn_model <- function(.model, X = NULL, y = NULL, sample_weight = NULL, ...) {
  .ml_fitted_output(.ml_fit(.model, "fit_transform", X, y, sample_weight, ...))
}

# predict() of a transformer is its transform (R's idiom: one verb for "apply the fitted model").
# ABI 10 (lane A3-R): `...` is the method's keywords by name (a GP's return_std = TRUE: two outputs, a named list),
# checked by the core in Python's words.
# (lane w56-r, run 2: Sequential.predict(X = ...) "argument "newdata" is missing, with no default": the data is also
# taken by its Python name X, as every other method of the package takes it; `newdata` stays R's name)
predict.mojolearn_model <- function(object, newdata = X, ..., X = NULL) {
  .ml_apply(object, if (.ml_has(object, "predict")) "predict" else "transform", newdata, keywords = list(...))
}

# X NULL and y given: a label transformer's transform of labels (ABI 10: TEXT y for TRANSFORM)
transform.mojolearn_model <- function(`_data`, X = NULL, y = NULL, ...) {
  .ml_apply(`_data`, "transform", X, y, keywords = list(...))
}

inverse_transform.mojolearn_model <- function(.model, X = NULL, y = NULL, ...) {
  .ml_apply(.model, "inverse_transform", X, y, keywords = list(...))
}

# (lane w56-r: `...`, the method's keywords by name, reach the core, as predict's; they were dropped here and at score)
predict_proba.mojolearn_model <- function(.model, X, ...) {
  out <- .ml_apply(.model, "predict_proba", X, keywords = list(...))
  classes <- .ml_classes(.model)
  if (is.matrix(out) && !is.null(classes) && ncol(out) == length(classes)) colnames(out) <- classes
  out
}

# (lane w56-r, run 2 p3seqss_hmm_lengths_case / _empty: GaussianHMM.score(X, lengths = c(6, 6)) answered the whole
# series' score and score(X, lengths = numeric(0)) was not refused: `...` (lengths) was dropped here; it reaches the
# core as the method's keywords, which reads or refuses them in its words)
score.mojolearn_model <- function(.model, X, y = NULL, sample_weight = NULL, ...) {
  .ml_apply(.model, "score", X, y, sample_weight, keywords = list(...))
}

# ABI 10 (lane A3-R): Python's partial_fit: one more batch over the model's state. The first call (an unfitted model)
# makes the state; every later call updates THAT state in place, as Python's does (the model returned and the model
# given share it: keep using the returned one). `classes` (a classifier's labels, Python's classes=) on the first call.
partial_fit.mojolearn_model <- function(.model, X = NULL, y = NULL, classes = NULL, sample_weight = NULL, ...) {
  .ml_fit(.model, "partial_fit", X, y, sample_weight, ..., .partial = TRUE, .classes = classes)$model
}

#' A fitted attribute by its name (as the Python attribute: "coef_", "cluster_centers_", "n_features_in_", ...)
#'
#' The core says where it is stored and refuses an unknown name. ABI 10: a list attribute (MLPClassifier's coefs_) is
#' an R list of its items; an attribute a setting shapes (GaussianMixture's covariances_) has the state's own rank (a
#' rank-3 one an R array); an attribute whose value is a fitted estimator (best_estimator_, estimators_, kernel_) is a
#' fitted mojolearn model (a list of them for a list attribute) that owns its own state. An integer attribute has one
#' type on every dataset: a position (a row or column index) and a count bounded by its definition (n_features_in_,
#' n_iter_) are R integers, any other integer is its exact value, a bit64::integer64 where bit64 is installed, else its
#' decimal text.
attribute <- function(model, name) {
  info <- .ml_spec(model$estimator)
  answer <- info$answers[[name]]
  # R's own answers, no core read: the class's constant (lane adapt2), the hidden method's JSON document behind an
  # attribute Python builds from it (a method call), the model itself (lane wire-gen, the manifest's "self":
  # UnobservedComponents' model)
  if (identical(answer$form, "class_value")) return(answer$value)
  if (identical(answer$form, "json_of")) return(.ml_call_rich(model, answer$method, list()))
  if (name %in% info$selves) return(model)
  # (Deleted, lane w712a: a vector zipped with the manifest's "dict_keys", which no attribute carries. Its test,
  # `answer$keys`, matched a keyed attribute's `keys_from` by R's partial matching, so fitters_ never reached the
  # core's one answer below)
  if (is.null(answer) && is.null(info$texts[[name]]) && !(name %in% c(info$raggeds, info$states, info$results)) &&
      is.null(info$composes[[name]])) {
    # A PLAIN attribute, read straight into R's own object (one core copy: core-forms AUDIT ADDENDA "COPIES"), in the
    # core's presented form (ABI 14 mojolearn_estimator_attribute_form, the glue's `ml_attribute`: NULL for NONE, an R
    # list of a list's items, NULL items of an optional one; a container attribute the core's nested RESULT, read by
    # the one nested reader)
    value <- .ml_classed(.Call(C_ml_attribute, .state(model), name))
    if (!is.null(attr(value, "ml_form"))) return(.ml_result_value(value))
    # (an integer attribute by its schema range, `.ml_int_answer`: the same type on every dataset; a list's items each)
    return(if (is.list(value)) lapply(value, .ml_int_answer, name = name) else .ml_int_answer(value, name))
  }
  # lane adopt-r-matlab (core-forms B1): EVERY OTHER ANSWER IS THE CORE'S, one mojolearn_estimator_present (the glue's
  # `ml_present`): the construction's value as get_params writes it (on the state the model runs on: it needs no fit),
  # keyed states named by their keys, a composed object (monitor_) as the named list of its fields, a U8 text, a list of
  # byte strings (raw vectors), a meta-estimator's RESULT attribute, a handle-valued attribute's fitted models. (Deleted:
  # this function's manifest dispatch, `.ml_compose`'s 1 + 2k reads, the keyed answer's two reads and its naming, the
  # glue's ml_attribute_raw / ml_attribute_result / ml_attribute_states.)
  param <- identical(answer$form, "param")
  bytes <- !is.null(info$texts[[name]]) || name %in% info$raggeds
  state <- if (param) .ml_used_state(model) else .state(model)
  # (mode: 1 the construction's value, whose nested estimator is the handle R gave; 2 a byte text or byte strings, R's
  # raw; every other answer's estimators are NEW states, adopted)
  r <- .ml_classed(.Call(C_ml_present, state, name, (if (param) 1L else 0L) + (if (bytes) 2L else 0L)))
  if (is.null(attr(r, "ml_form"))) return(.ml_attribute_models(model, r))
  if (attr(r, "ml_form")[[1L]] == 6L) {
    attr(r, "ml_form") <- NULL
    names(r) <- vapply(names(r), function(key) .ml_segments(key)[[1L]], character(1), USE.NAMES = FALSE)
    return(r)
  }
  out <- .ml_result_value(r)
  if (param) {
    # (the construction's value: the field named as the attribute, a nested one under it; a nested estimator the
    # model R was given, `.ml_given`)
    if (is.list(out) && identical(names(out), name)) out <- out[[1L]]
    return(.ml_given(stats::setNames(list(out), name), state, model$params)[[1L]])
  }
  # (a text's form is R's to present: "json" parsed when jsonlite is installed, `.ml_text_value`)
  if (!is.null(info$texts[[name]])) out <- .ml_text_value(out, info$texts[[name]])
  # (audit adopt-r-matlab, the ownership rule: a composed object's params may hold an estimator the model was given,
  # read by the glue as a given handle, never adopted: answered as the R model it came from, `.ml_given`)
  if (is.list(out) && !is.null(names(out))) out <- .ml_given(out, state, model$params)
  out
}

# Lane thin9-g2 (api-fix "FOR THE LANGUAGE LANES": every attribute the core declares assignable, the 19 new ones
# included): ONE mojolearn_estimator_set_attribute of the value as R holds it (the glue's `ml_set_attribute`); the core
# decides which attribute is assignable and checks the shape and type in Python's words.
set_attribute <- function(model, name, value) {
  .ml_classed(.Call(C_ml_set_attribute, .state(model), name, value))
  invisible(model)
}

# (thin3-g2: `.ml_rows_container`, a "container_rows" attribute's flat read made R lists, is deleted: the core's
# container_rows RESULT, read by `.ml_result_read`, is the same R value: one unnamed list per row of its items in their
# stated types, an int item an R integer by the glue's ints flag, as `as.integer` made it. Last at 5b26618883.)

# (Deleted, lane adopt-r-matlab (core-forms B1): `.ml_compose`, a "compose" attribute (monitor_) assembled from 1 + 2k
# reads: the core answers it whole, `attribute()`'s ml_present.)

# The class of a state the core made (made by name, loaded, cloned or minted by a fit: record.name), read from the core
# (ABI 11, decision (m): mojolearn_estimator_class through the glue's `ml_class`, registered in src/init.c as
# {"ml_class", 1}; there is no `ml_estimator_class` symbol: calling it failed every load_model and handed-out model).
.ml_state_class <- function(state) .Call(C_ml_class, state)

# The models of an answer of states (`r`: the glue's `ml_present` for a handle-valued attribute, mojolearn_estimator_
# present's NEW states, adopted by the glue), each of ITS class as the core names it (ABI 11: no family matching). A
# nested model the parent was given of that class lends its R values; any other is a model of that class whose values
# are read from the core (as load_model's). Each model carries the parent's label bookkeeping (its estimators were
# fitted on the parent's y). Keyed states (the core's NAMED_STATES, SurvivalX fitters_ by causes_) are named by the
# names the core answers (lane adopt-r-matlab, B1: was the keyed attribute's own read and the naming here).
.ml_attribute_models <- function(model, r) {
  # (one state or a list of them: the core's presented form, the glue's "list" attribute; lane adapters2)
  is_list <- isTRUE(attr(r, "list"))
  nested <- .ml_nested_models(model$params)
  given <- vapply(nested, function(m) m$estimator, character(1))
  out <- lapply(seq_along(r$states), function(i) {
    state <- r$states[[i]]
    cls <- .ml_state_class(state)
    .Call(C_ml_name_state, state, cls)
    at <- match(cls, given)
    m <- if (!is.na(at)) nested[[at]] else .ml_wrap_state(state, cls)
    m$state <- state
    m$classes <- model$classes
    m$n_features_in <- model$n_features_in
    m$feature_names <- model$feature_names
    m
  })
  if (!is.null(r$names)) names(out) <- r$names
  if (is_list) out else out[[1L]]
}

# An R model around a state of class `name` the core made (a loaded model, an attribute's model): its values read from
# the core (get_params), its R class the generated one (a class this package does not offer is a plain mojolearn model).
.ml_wrap_state <- function(state, name) {
  known <- !is.null(.ml_spec(name))
  params <- if (known) .ml_get_params(state, list()) else list()
  structure(list(estimator = name, params = params, state = state, n_features_in = NA_integer_,
                 n_samples_fit = NA_integer_),
            class = c(if (known) .ml_spec(name)$r_class, "mojolearn_model"))
}

# The models among a params list (a model, a list of models, of (name, model) pairs or a named list of them), in order.
.ml_nested_models <- function(params) {
  out <- list()
  for (v in params) {
    if (.ml_is_model(v)) {
      out <- c(out, list(v))
    } else if (is.list(v)) {
      for (e in v) {
        if (.ml_is_model(e)) out <- c(out, list(e)) else if (.ml_is_pair(e) && .ml_is_model(e[[2L]])) out <- c(out, list(e[[2L]]))
      }
    }
  }
  out
}


# ---- ABI 10: digests, what a model runs on, parameters, model files ------------------------------------------

#' The training digest of a fitted model
#'
#' 64 lowercase hex digits over how the model was trained (its iteration counts, losses, convergence records:
#' mojolearn_member_training_digest), beside fitted_digest() of what it learned.
training_digest <- function(model) .Call(C_ml_training_digest, .state(model))

#' The numeric mode a model runs in ("identical" or "fast"; Python's numeric_mode_used())
numeric_mode_used <- function(model) .Call(C_ml_used, .ml_used_state(model))$numeric_mode

#' The vendor a model runs on ("cpu", "metal", "cuda" or "hip"; Python's vendor_used())
vendor_used <- function(model) .Call(C_ml_used, .ml_used_state(model))$vendor

# The state mojolearn_member_used reads (it needs no fit): the model's own live one, else one made from its values.
# (lane w54-r fold: the same body as `.ml_nested_state`, which it now is)
.ml_used_state <- .ml_nested_state

# (Deleted, lane adopt-r-matlab (core-forms B4): `.ml_param_value`, get_param's answer decoded kind by kind into R's
# value: the core answers every parameter whole, `.ml_get_params`.)

# (Deleted, lane adopt-r-matlab (core-forms B4): `.ml_tree_value`, a TREE / DICT get_param's nodes walked into R's
# value: the core answers a nested value as its fields, read by the one nested reader, `.ml_get_params`.)

#' An unfitted copy of a model (scikit-learn's clone())
#'
#' A new, unfitted model with the same parameters: a model with a native state is cloned by the core
#' (mojolearn_estimator_clone: nested models as the core cloned them, a construction's arrays kept); a model without
#' one is its values (the next fit makes its state from them). `model` is not changed.
#' @param model a mojolearn model.
#' @return the new, unfitted model.
clone_model <- function(model) {
  if (!inherits(model, "mojolearn_model")) stop("model must be a mojolearn model", call. = FALSE)
  out <- structure(list(estimator = model$estimator, params = model$params, state = NULL,
                        n_features_in = NA_integer_, n_samples_fit = NA_integer_),
                   class = c(.ml_spec(model$estimator)$r_class, "mojolearn_model"))
  if (!is.null(model$held)) {
    # (an optimizer's own copies of its held arrays, never shared: the clone's are its own)
    out$held <- new.env(parent = emptyenv())
    out$held$params <- lapply(model$held$params, .ml_own_inout)  # (fresh bytes: the core writes each in place)
  }
  if (is_live(model)) out$state <- .ml_classed(.Call(C_ml_clone, model$state))
  out
}

#' The model's parameters as the core holds them (scikit-learn's get_params())
#'
#' Every parameter of the estimator, its value as the model was made with, else its default (the core's). An integer
#' parameter whose definition bounds it to 32 bits (a count: n_clusters, max_iter) is an R integer; any other is its
#' exact value: a bit64::integer64 where bit64 is installed, else its decimal text.
get_params <- function(model) {
  if (!inherits(model, "mojolearn_model")) stop("model must be a mojolearn model", call. = FALSE)
  .ml_get_params(.ml_used_state(model), model$params)
}

# lane adopt-r-matlab (core-forms B4): get_params() of a state WHOLE, ONE core call (mojolearn_estimator_get_params
# through the glue's `ml_get_params`): a named list of every parameter in the core's order, each value as the core
# answers it (an int an R integer, a bit64::integer64 beyond R's integers; a float a double; a bool a logical; a text a
# string; None NULL; a tuple / list / array its numbers, a matrix R's matrix; texts a character vector; a dict a named
# list; date-times POSIXct; a position in the state's index base), read by the one nested reader as a mapping even of one
# parameter; a nested estimator the model R was given (`.ml_given`; `params` the R values the model holds). (Deleted:
# `.ml_param_values`, one core read per parameter named by the manifest's value table, and its per-kind decoding.)
.ml_get_params <- function(state, params) {
  r <- .ml_classed(.Call(C_ml_get_params, state, FALSE))
  form <- attr(r, "ml_form")
  if (!is.null(form)) form[[1L]] <- 1L  # (MOJOLEARN_RESULT_FORM_FIELDS: a mapping by name, one key too)
  attr(r, "ml_form") <- form
  .ml_given(.ml_result_value(r), state, params)
}

#' A model with some parameters changed (scikit-learn's set_params)
#'
#' Returns a NEW model; `model` is unchanged. A fitted model's copy keeps its fit, as scikit-learn's does (the core
#' carries the fitted blocks into the new settings, or refuses in words where the new values change what they mean).
set_params <- function(.model, ...) {
  # lane w65-r-last2 (box job cpc1-0009, csmoke_a.w22_wavelet_packet_set_params_axis_needs_a_new_fit call 2:
  # "set_params refused: model must be a mojolearn model"): `...` is the ESTIMATOR'S parameters, and R matches a named
  # argument to a formal before `...` exactly or by PREFIX, so WaveletPacket's `mode = "zero"` (a prefix of `model`)
  # took the model formal and the model went into `...`; a parameter named `model` itself (Pelt's, the explainers')
  # could never be set. The first formal is `.model`, as `.ml_apply_any`'s and the generated generics': no
  # parameter's name is a prefix of a dotted name. Called positionally as before; one assignment per call
  model <- .model
  if (!inherits(model, "mojolearn_model")) stop("model must be a mojolearn model", call. = FALSE)
  new <- list(...)
  nm <- names(new)
  if (length(new) == 0L) return(model)
  if (is.null(nm) || any(nm == "")) stop("set_params() takes its parameters by name", call. = FALSE)
  out <- model
  for (k in nm) out$params[k] <- list(new[[k]])
  # (ABI 14: a param_grid is a TREE value like any other; lane adopt-r-matlab: no value is offered lent, `.ml_lend` gone)
  # (lane thin8-g2, core9 item 3: the core takes a 1-based state's position params in its base at set_params too;
  # deleted: their MOJOLEARN_VALUE_BASE1 marks here)
  v <- .ml_values(model$estimator, new)
  if (is_live(model)) {
    # R values are not shared: the fit is copied into a state of its own (save, restore), then set in place there
    copy <- mojolearn_restore_state(mojolearn_save_state(model))
    .Call(C_ml_set_params, copy$state, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts, v$tuples, v$handles)
    out$state <- copy$state
  } else {
    # the core's set_params on a state of the old values (scikit-learn's words for an unknown key; the construct
    # checks of the new values); the R model keeps its values too.
    # lane w54-r (run ea51e7676f, cases2_core_params_nested_voting: "lr__C refused: VotingClassifier.__init__() got an
    # unexpected keyword argument 'lr__C'"): the state the core set the new values on is KEPT as the new model's own
    # (the model given is unchanged), so a nested key (`lr__C`, set on the nested estimator by the core) reaches every
    # later read through that state; was freed here and the key kept only in the values, which a state made from them
    # later took as a constructor keyword and refused
    st <- .ml_state_new(model)
    .Call(C_ml_set_params, st, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts, v$tuples, v$handles)
    out$state <- st
  }
  out
}

#' Save a fitted model as a model file (the Python package's format)
#'
#' The bytes of the file the Python package's save writes (mojolearn_model_save): a model saved here loads in Python
#' and in every other language of the core, and back with load_model().
#'
#' @param model a fitted model made by one of the estimator functions.
#' @param file NULL (return the bytes, a raw vector), or a path to write them to.
save_model <- function(model, file = NULL) {
  if (!inherits(model, "mojolearn_model")) stop("model must be a mojolearn model", call. = FALSE)
  bytes <- .Call(C_ml_model_save, .state(model))
  if (is.null(file)) return(bytes)
  writeBin(bytes, file)
  invisible(file)
}

# (thin6-g2: `.ml_model_file`, the refusal of a class without model files by the manifest's "model_file", and
# load_model's class check after the load are deleted: the core refuses the save, core/seam_archive.mojo, and
# mojolearn_model_load_as a file of another class, in its words)

# The bytes of a model file: a raw vector as it is, or the file at a path.
.ml_file_bytes <- function(file) {
  if (is.raw(file)) return(file)
  if (!is.character(file) || length(file) != 1L || is.na(file)) {
    stop("file is a path or the raw bytes of a model file", call. = FALSE)
  }
  readBin(file, "raw", n = file.info(file)$size)
}

#' Load a model file (saved here, by the Python package or by any language of the core)
#'
#' As Python's `Class.load(path)`: `estimator` names the class the file holds: its Python class name ("KMeans"), an
#' unfitted model of it (k_means()) or its constructor (k_means). `device`: NULL (the loaded library's own column),
#' "gpu" or "cpu"; any other value is refused with the core's words.
load_model <- function(file, estimator, device = NULL) {
  name <- if (is.function(estimator)) estimator()$estimator else if (.ml_is_model(estimator)) estimator$estimator
          else estimator
  if (!is.character(name) || length(name) != 1L || is.null(.ml_spec(name))) {
    stop("estimator is the class the file holds: its Python class name, an unfitted model or its constructor",
         call. = FALSE)
  }
  # (adapters3: `device` as the core's device word, mojolearn_device_word in the glue; nothing decided here; the glue's
  # mojolearn_model_load_as refuses a file of another class in the core's words)
  state <- .Call(C_ml_model_load, .ml_file_bytes(file), name, device)
  # ABI 15 (lane forms-c item 2d): the load's warnings (a .npy header's invalid escape: DeprecationWarning), kept on the
  # state until its first call or fit, read once here (none: one count call)
  .ml_warn_notices(state)
  model <- .ml_wrap_state(state, name)
  model$n_features_in <- tryCatch(.Call(C_ml_shape, state)[[1L]], error = function(e) NA_integer_)
  if ("classes_" %in% .ml_spec(name)$attributes) {
    cl <- tryCatch(.Call(C_ml_attribute, state, "classes_"), error = function(e) NULL)
    if (is.character(cl)) model$classes <- cl
  }
  model
}

#' The format tag of a model file ("mojolearn-kmeans-1", ...), without loading it
model_format <- function(file) .Call(C_ml_model_format, .ml_file_bytes(file))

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
# as R holds it (MOJOLEARN_LAYOUT_COLUMN_MAJOR: the core reads it once, no copy here); an array of rank above 2 as R
# holds it too (the glue's one strided descriptor; lane thin8-g2).
# An ARRAY LIST's NULL item (`.ml_array_lists`): the glue's form "none", an entry with no data and RANK 0 (lane core12:
# the ONE None form; an empty array, rank 1 of 0 elements, is an array; lane del-g2: was rank 1)
.ml_none_item <- structure(list(), class = "mojolearn_none_item")

# A FACTOR'S INTEGER CODES AS R HOLDS THEM (lane w711): the glue's form "codes", its int32 storage by pointer (no copy;
# as.integer() of a factor copies it), NA_integer_ an ordinary word there: the core counts the codes from the code_base
# the call states and reads the ones below it as missing. (A factor given as it is goes as its LABELS, below.)
.ml_codes <- function(f) structure(list(f), class = "mojolearn_codes")

# The extents of an array R holds with no dim (a vector): its length, rank 1. (wave 2) A RANK-0 array, numpy's scalar
# array, has no R form (one element is a vector of rank 1): a length-one vector carrying the attribute
# mojolearn_rank = 0L is described with no extents, and the core reads it as the scalar array it is (its answer then
# has the scalar's shape, not a row's). Read once per array argument.
.ml_vector_shape <- function(a) {
  if (length(a) == 1L && identical(attr(a, "mojolearn_rank"), 0L)) integer(0) else as.integer(length(a))
}

# ---- float32 and float16 values (lane w22-r) ------------------------------------------------------------------
# R has no float32 or float16 vector, so a function that takes float32 (or float16) only and refuses float64 by design
# (the exact-bits cross_vendor.ordered_fold, parallel_training.ordered_sum_gradients, the lowbit pack
# family's float32 weights, models_safetensors$widen_f16's half bits) could not be called from R. A value of class
# c("mojolearn_float32" | "mojolearn_float16", "mojolearn_float") is the elements' IEEE bytes, little-endian, in R's
# column-major order, as a raw vector; its extents (rank 2 and above) in attr "ml_dim"; a rank-0 array keeps
# mojolearn_rank = 0L. The glue sends it as that dtype with no cast (`.ml_function_array`, form "f32" / "f16"), and a
# float32 / float16 output of a call given one comes back in it (src/mojolearn_glue.c `ml_float_value`). Every change
# of width is the core's (array_astype: round to nearest even; NaN and infinities travel; float16 refuses a finite value
# past its range): nothing is rounded here.

#' Float32 and float16 values
#'
#' R holds numbers as doubles. as_float32() and as_float16() make a value whose elements are float32 (or float16)
#' numbers, for the functions that take only that type; their float32 results come back as such a value too.
#' as.numeric() gives the doubles back exactly.
as_float32 <- function(x) .ml_float_of(x, "float32")

#' The same for float16 (IEEE half) elements.
as_float16 <- function(x) .ml_float_of(x, "float16")

# the bytes per element of a float value
.ml_float_size <- function(x) if (inherits(x, "mojolearn_float16")) 2L else 4L

# a float value of class `cls` from its plain bytes, its extents `d` (kept from rank 2) and rank-0 mark
.ml_float <- function(bytes, cls, d = NULL, rank0 = NULL) {
  structure(bytes, class = c(cls, "mojolearn_float"), ml_dim = if (length(d) >= 2L) as.integer(d) else NULL,
            mojolearn_rank = rank0)
}

# the value's elements as one rank-1 value of its class (no extents)
.ml_float_flat <- function(x) .ml_float(as.vector(unclass(x)), class(x)[[1L]])

# the elements of `a` (doubles, or a float value) converted by the core to `to` ("float32", "float16", "float64"): their
# bytes, in storage order (core array_astype; one call)
.ml_astype_bytes <- function(a, to) {
  if (length(a) == 0L) return(raw(0))
  v <- .ml_function_outputs("array_astype", list(a = a), list(dtype = to), list())$value
  if (is.raw(v)) as.vector(v) else as.raw(v)
}

.ml_float_of <- function(x, to) {
  cls <- paste0("mojolearn_", to)
  if (inherits(x, cls)) return(x)
  if (!is.numeric(x) && !is.logical(x) && !inherits(x, "mojolearn_float")) {
    stop(sprintf("as_%s() takes numbers, got %s", to, class(x)[[1L]]), call. = FALSE)
  }
  d <- dim(x)
  rank0 <- attr(x, "mojolearn_rank", exact = TRUE)
  # (a float value of the other width goes to the core as it is; anything else as R's doubles, NA a NaN)
  a <- if (inherits(x, "mojolearn_float")) .ml_float_flat(x) else as.double(x)
  .ml_float(.ml_astype_bytes(a, to), cls, d, rank0)
}

# the value's elements as R's doubles, exactly (the core widens them), in storage order, no extents
.ml_float_doubles <- function(x) {
  n <- length(x)
  readBin(.ml_astype_bytes(.ml_float_flat(x), "float64"), "double", n = n, size = 8L, endian = "little")
}

# the value as R's doubles with its extents (a vector, or an array of its dim)
.ml_float_array <- function(x) {
  v <- .ml_float_doubles(x)
  d <- dim(x)
  if (!is.null(d)) dim(v) <- d
  v
}

as.double.mojolearn_float <- function(x, ...) .ml_float_doubles(x)

length.mojolearn_float <- function(x) length(unclass(x)) %/% .ml_float_size(x)

dim.mojolearn_float <- function(x) attr(x, "ml_dim", exact = TRUE)

# elements picked as R picks them from a vector or an array of the same extents: their bytes taken, nothing converted
`[.mojolearn_float` <- function(x, ..., drop = TRUE) {
  d <- dim(x)
  at <- if (is.null(d)) seq_len(length(x))[...] else array(seq_len(length(x)), d)[..., drop = drop]
  size <- .ml_float_size(x)
  bytes <- as.vector(unclass(x))[as.vector(outer(seq_len(size), (as.vector(at) - 1L) * size, "+"))]
  .ml_float(bytes, class(x)[[1L]], dim(at))
}

print.mojolearn_float <- function(x, ...) {
  d <- dim(x)
  cat(sprintf("<%s [%s]>\n", sub("mojolearn_", "", class(x)[[1L]], fixed = TRUE),
              if (is.null(d)) length(x) else paste(d, collapse = " x ")))
  print(.ml_float_array(x), ...)
  invisible(x)
}

# ---- lane w687 (task L4 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md; ABI 17): DLPACK TENSORS. R has no
# standard GPU array type, so the form is the raw one: an external pointer whose address is a DLManagedTensor (torch for
# R's own DLPack export: not verified here). Its owner is an external pointer of class "mojolearn_dlpack" with a C
# finalizer (src/mojolearn_glue.c ml_dlpack_own) that calls the tensor's deleter exactly once.
dlpack_tensor <- function(ptr, versioned = FALSE) .Call(C_ml_dlpack_own, ptr, versioned)
dlpack_out <- function(tensor) {
  if (!inherits(tensor, "mojolearn_dlpack")) stop("dlpack_out() takes a DLPack tensor (dlpack_tensor())")
  structure(list(tensor), class = "mojolearn_dlpack_out")
}
dlpack_free <- function(tensor) invisible(.Call(C_ml_dlpack_close, tensor))
# lane w691 (ABI 17): a CPU DLPack tensor over a double or integer vector, matrix or array as R holds it, made by the
# core (src/mojolearn_glue.c ml_dlpack_lend, mojolearn_dlpack_lend: no copy); the owner keeps x while the tensor lives
# (lane w691a: x read by `.ml_function_array`, the one form table of a call's array, so an integer64 is lent as int64
# words and a float32 / float16 value as its own bytes, as the call would take them; was: double or integer only)
dlpack_lend <- function(x) {
  if (!inherits(x, "integer64") && (is.double(x) || is.integer(x))) {
    # R's own doubles or integers, lent where R holds them (no copy), column-major at any rank
    d <- dim(x)
    return(.Call(C_ml_dlpack_lend, x, x, as.integer(if (is.null(d)) length(x) else d), ""))
  }
  f <- .ml_function_array(x)
  form <- if (length(f) >= 4L) f[[4L]] else ""
  if (!(form %in% c("", "int64", "f32", "f16"))) {
    stop("dlpack_lend() takes a double, integer, integer64, float32 or float16 vector, matrix or array", call. = FALSE)
  }
  .Call(C_ml_dlpack_lend, x, f[[1L]], as.integer(f[[2L]]), form)
}
dlpack_release <- function(tensor) .Call(C_ml_dlpack_release, tensor)

# lane w1232a (the schema's "mask_of", stats_mstats): the mask that goes with the array `x`: `mask` as given, else the places
# of x's NA (a value that is missing, as scipy.stats.mstats' masked ones; a NaN is a value), none where it has none. Of a
# list of samples, one each.
.ml_missing <- function(x) is.na(x) & !is.nan(x)
.ml_has_missing <- function(x) (is.numeric(x) || is.logical(x)) && anyNA(x) && any(.ml_missing(x))
.ml_mask_given <- function(x, mask, name) {
  if (is.data.frame(x)) x <- as.matrix(x)
  each <- is.list(x)
  if (!(if (each) any(vapply(x, .ml_has_missing, NA)) else .ml_has_missing(x))) return(mask)
  if (!is.null(mask)) stop(sprintf("%s is given twice: the array has NA, which are its mask", name), call. = FALSE)
  if (each) unname(lapply(x, function(v) .ml_missing(v) + 0)) else .ml_missing(x) + 0
}

.ml_function_array <- function(a, key = NULL) {
  if (inherits(a, "mojolearn_none_item")) return(list(NULL, integer(0), FALSE, "none"))
  # lane w813: an object where a function takes an array (minimize's hess_strategy = BFGS()) is the array of its class
  if (inherits(a, "mojolearn_object")) {
    given <- .ml_object_given[[attr(a, "kind", exact = TRUE)]]
    if (is.null(given)) stop(sprintf("a %s is not an array", attr(a, "kind", exact = TRUE)), call. = FALSE)
    a <- attr(a, "held", exact = TRUE)[[given]]
  }
  if (inherits(a, "mojolearn_codes")) return(list(a[[1L]], as.integer(length(a[[1L]])), FALSE, "codes"))
  # lane w687 (L4; ABI 17): a DLPack tensor (`dlpack_tensor()`'s owner, or a run's device output) goes AS ITSELF, the
  # glue's form "dlpack" ("dlpack_out": a run's own output, MOJOLEARN_ARRAY_INOUT): its address with
  # MOJOLEARN_LAYOUT_DLPACK; the core reads its device, type and shape. One class test for any other array
  if (inherits(a, "mojolearn_dlpack")) return(list(a, integer(0), FALSE, "dlpack"))
  if (inherits(a, "mojolearn_dlpack_out")) return(list(a[[1]], integer(0), FALSE, "dlpack_out"))
  # (lane w22-r) a float32 / float16 value (`as_float32`, `as_float16`): its IEEE bytes AS R HOLDS THEM (the raw vector
  # itself, no copy), the glue's form "f32" / "f16": MOJOLEARN_DTYPE_F32 / _F16 by pointer, column-major, no cast, so
  # a function that takes float32 or float16 only (cross_vendor.ordered_fold, models.safetensors.widen_f16, ...) is
  # reached from R
  if (inherits(a, "mojolearn_float")) {
    d <- attr(a, "ml_dim", exact = TRUE)
    return(list(a, if (is.null(d)) .ml_vector_shape(a) else d, !is.null(d),
                if (inherits(a, "mojolearn_float16")) "f16" else "f32"))
  }
  # lane forms-c (ABI 15): a data frame given as an array (a fit's eval_set X) is THE TABLE X (`.ml_table`; the glue's
  # form "table": rank 2, rows x cols, MOJOLEARN_X_TABLE); the core refuses a table given as any other array in words
  if (is.data.frame(a)) return(list(.ml_table(a, "an array argument"), as.integer(dim(a)), FALSE, "table"))
  # lane w791: a sparse matrix of the Matrix package goes to a function as its descriptor (the glue's form "sparse"),
  # and a function's own sparse answer (the list of its CSR parts: splu's L and U) as the dgRMatrix the core writes of
  # it, so it goes back in as it came
  if (is.list(a) && all(c("data", "indices", "indptr", "shape") %in% names(a))) {
    if (!requireNamespace("Matrix", quietly = TRUE)) {
      stop(sprintf("%sa sparse array needs the package Matrix", if (is.null(key) || !nzchar(key)) "" else paste0(key, ": ")),
           call. = FALSE)
    }
    a <- .ml_sparse_of(NULL, a)
  }
  if (isS4(a) && methods::is(a, "sparseMatrix")) return(list(a, as.integer(a@Dim), TRUE, "sparse"))
  # ABI 10 (decision (c)): text labels (a character vector or a factor's labels) as the TEXT form, packed once by the
  # glue; a bit64::integer64 vector or matrix as exact int64 words, as they are (no copy)
  if (is.factor(a)) a <- as.character(a)
  # lane W2-GEN (feature 10): the dtypes R has a type for beyond doubles and integers, each tagged for the glue (its
  # 5th element, src/mojolearn_glue.c `ml_function_call`, W2-CAPI's): an R complex vector or array (C128; C64 when the
  # array carries the attribute mojolearn_dtype = "C64": R holds complex as double pairs, the glue converts once), a
  # raw vector (U8), an integer vector tagged "I8" / "U32" (R has no such integer type: the glue converts once), a
  # POSIXct date-time as R holds it (double SECONDS since the epoch; adapters5, core-asks CA-1: the glue describes
  # them by pointer as one MOJOLEARN_DTYPE_DATETIME_F64 strided descriptor, unit 's', in R's own column-major order at
  # any rank, and the CORE makes the int64 nanoseconds once; nothing converted or permuted here or in the glue)
  tag <- attr(a, "mojolearn_dtype")
  # (lane adapters2, ABI 14 row 11: a logical array is described as MOJOLEARN_DTYPE_BOOL, form "bool": the glue lays
  # R's logicals out as one byte each, NA refused; never read as integers)
  if (is.complex(a) || is.raw(a) || is.logical(a) || inherits(a, "POSIXct") ||
      (!is.null(tag) && tag %in% c("I8", "U32", "C64"))) {
    form <- if (is.complex(a)) (if (identical(tag, "C64")) "c64" else "c128") else if (is.raw(a)) "u8"
            else if (is.logical(a)) "bool" else if (inherits(a, "POSIXct")) "datetime" else tolower(tag)
    d <- dim(a)
    if (form == "datetime") {
      # the third word TRUE: R's column-major order at any rank (the glue's descriptor strides; no aperm copy)
      return(list(as.vector(unclass(a)), if (is.null(d)) .ml_vector_shape(a) else as.integer(d), !is.null(d), form))
    }
    if (is.null(d)) return(list(as.vector(a), .ml_vector_shape(a), FALSE, form))
    if (length(d) == 2L) return(list(as.vector(a), as.integer(d), TRUE, form))
    # (lane thin8-g2: rank above 2 as R holds it, the third word TRUE: the glue describes it; the aperm copy is deleted)
    return(list(a, as.integer(d), TRUE, form))
  }
  if (is.character(a)) {
    # (lane w675a: ONE rule of a text array in every language: a one-column matrix is its values; a matrix of texts goes
    # with its extents, taken by the core as the labels of several outputs (cross_val_predict's y, train_test_split's
    # stratify) and refused by it for every other array; an array of more axes is refused here, naming the argument)
    d <- dim(a)
    if (length(d) == 2L && d[[2L]] != 1L) return(list(as.vector(a), as.integer(d), TRUE, "text"))
    if (length(d) > 2L) {
      stop(sprintf("%sa text array is a character vector or matrix; a %s array of texts is not taken",
                   if (is.null(key) || !nzchar(key)) "" else paste0(key, ": "), paste(d, collapse = " x ")),
           call. = FALSE)
    }
    return(list(as.vector(a), as.integer(length(a)), FALSE, "text"))
  }
  if (inherits(a, "integer64")) {
    d <- dim(a)
    if (!is.null(d) && length(d) > 2L) stop("an integer64 array argument is a vector or a matrix", call. = FALSE)
    return(list(unclass(a), as.integer(if (is.null(d)) length(a) else d), !is.null(d), "int64"))
  }
  if (!is.numeric(a)) stop("an array argument is numeric", call. = FALSE)
  d <- dim(a)
  # (lane w682b: R's doubles and integers AS R HOLDS THEM at every rank, as rank 3+ already went: the glue reads their
  # type and elements only, never a name or a dim. Was `as.vector` / `as.double`, a copy of every matrix and every
  # named vector on every call, that stripped attributes the glue never reads)
  if (is.null(d)) {
    return(list(if (is.integer(a) || is.double(a)) a else as.double(a), .ml_vector_shape(a), FALSE))
  }
  if (length(d) == 2L) {
    return(list(if (is.integer(a) || is.double(a)) a else as.double(a), as.integer(d), TRUE))
  }
  # (lane thin8-g2, mrun-g2's R gap: an array of rank above 2 goes AS R HOLDS IT, column-major, the third word TRUE: the
  # glue describes it, one strided descriptor, and the core converts it once. Deleted: the row-major aperm copy.)
  list(if (is.integer(a) || is.double(a)) a else as.double(a), as.integer(d), TRUE)
}

# (Deleted, lane adopt-r-matlab (core-forms B6): `.ml_function_output`, the aperm of an output or attribute the glue
# read row-major with "ml_row_major_dims": the core writes every rank column-major into the R array, a complex one as
# two planes, so the glue sets the dim itself.)

# ONE CALL of the function at `path` (the generated `.ml_functions` wrappers): NULL arrays (an absent optional one)
# are dropped; every param of the function is passed as given (defaults included: the core treats them as given,
# with the defaults' own values); `extra` (the wrapper's `...`) reaches the core, which refuses an unknown keyword in
# Python's words. Returns the visible outputs: one output as itself, several as a named list.
.ml_function_call <- function(path, arrays, values, extra) {
  out <- .ml_function_outputs(path, arrays, values, extra)
  # (a result class keeps its object whatever its output count: lane wire-gen)
  if (length(out) == 1L && is.null(.ml_fn_spec(path)$result_class)) out[[1L]] else out
}

# lane w818 (the manifest's "python_frame"): a data frame given for the column names (`keys[1]`) is its names, and its
# columns' types by the names pandas prints (`keys[2]`, unless given). The names and types are read, never the data.
.ml_frame_given <- function(given, keys) {
  X <- given[[keys[[1L]]]]
  if (!is.data.frame(X) || !is.null(given[[keys[[2L]]]])) return(given)
  given[[keys[[1L]]]] <- names(X)
  given[[keys[[2L]]]] <- vapply(X, .ml_frame_dtype, character(1), USE.NAMES = FALSE)
  given
}

.ml_frame_dtype <- function(column) {
  if (is.factor(column)) return("category")
  if (inherits(column, c("POSIXct", "Date"))) return("datetime64[ns]")
  if (inherits(column, "difftime")) return("timedelta64[ns]")
  if (inherits(column, "integer64")) return("int64")
  switch(typeof(column), integer = "int32", double = "float64", logical = "bool", complex = "complex128", "object")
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
  for (k in which(vapply(arrays, inherits, NA, "mojolearn_object"))) {  # small-loop(the function's arrays)
    # lane w1325: what goes with an object that is one of its arrays (cde$cdeint(path, func, z0, t): the path's knots and its
    # interpolation). An array the call gives itself stands; a value is the object's own (the call's is there as a default)
    goes <- .ml_object_beside[[attr(arrays[[k]], "kind", exact = TRUE)]]
    held <- attr(arrays[[k]], "held", exact = TRUE)
    for (name in setdiff(names(goes$arrays), names(arrays))) arrays[[name]] <- held[[goes$arrays[[name]]]]
    values[names(goes$values)] <- goes$values
  }
  if (length(extra) > 0L) {
    nm <- names(extra)
    if (is.null(nm) || any(nm == "")) {
      stop(sprintf("%s() takes its other arguments by name", sub(".*\\.", "", path)), call. = FALSE)
    }
  }
  # (lane wiring-core: R counts from 1; the library adds the base to the function's position outputs and takes its
  # position params from 1. Lane thin9-g2, core10: those values go unmarked; a MOJOLEARN_VALUE_BASE1 mark shifted them
  # twice)
  given <- c(values, extra, list(`__index_base__` = 1L))
  info <- .ml_fn_spec(path)
  if (!is.null(info$frame)) given <- .ml_frame_given(given, info$frame)  # lane w818 (compose$column_selection alone)
  v <- .ml_values(path, given, readings = NULL)
  # lane W2-GEN (feature 9): an ARRAY LIST argument is an R list of arrays: its key once per item, in order (a
  # "named" list: each item keyed "<list>.<name>" by the list's names); the case replay may give the repeated keys
  # itself (a list of arrays of one name each)
  if (length(info$lists) > 0L && length(arrays) > 0L) arrays <- .ml_array_lists(arrays, info$lists, info$named)
  # names() of an empty list is NULL; the glue takes a character vector for every count, zero included
  array_keys <- if (length(arrays) == 0L) character(0) else names(arrays)
  # lane wire-gen (G2): an output of bytes ("uint8") comes back raw. (thin3-g2, thin2-core row 32: a "utf8" / "json"
  # output is the core's one TEXT value, a character string, and a "bool" one BOOL, a logical: read as fields)
  raw <- names(info$texts)[vapply(info$texts, function(t) identical(t, "uint8"), logical(1))]
  packed <- Map(.ml_function_array, arrays, array_keys)  # (lane w675a: the key names the argument in a refusal)
  # lane w682b: an array the core WRITES (the schema's "inplace": nn.init's tensor, clip_grad_norm_'s grads) goes as a
  # FRESH buffer, never the caller's vector: R values are never changed in place (`y <- x; f(x)` leaves y as it was,
  # and a constant is never written), so the core writes a buffer only this call holds. One length test per call for
  # every other function (`info$inplace` is NULL for it); was the caller's own vector, which the core wrote, every R
  # binding that shares it included
  if (length(info$inplace) > 0L) packed <- .ml_fresh_arrays(packed, array_keys, info)
  out <- .ml_classed(.Call(C_ml_function_call, id, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts, v$tuples,
                           v$handles, array_keys, packed,
                           if (is.null(raw)) character(0) else as.character(raw)))
  # the function's warnings (its RESULT's notices: ABI 11 mojolearn_result_notice), raised as Python raises them
  .ml_warn_result(out)
  tree <- attr(out, "ml_tree")
  attributes(out) <- list(names = names(out))  # (the outputs alone: the glue's tree and notice attributes are read)
  # (wave 2, the reader rule of the Go, Rust, C++ and Lean adapters: an output the RESULT keeps only as dotted fields and
  # no field of its own name, a CSR output's .indptr / .indices / .data / .shape, neighbors_graph's distances, is nested
  # too whether or not the manifest lists it; it was answered NULL, 'no output named distances.indptr')
  want <- union(info$nested, names(out)[vapply(out, is.null, logical(1))])
  if (!is.null(tree) && length(want) > 0L) {
    # ABI 15 (lane adapters-thin K3): the outputs the core answers NESTED (a cut output, a list output's items), each
    # read by its name from the one nested reading of the RESULT (the glue's attr "ml_tree"); nothing is cut or parsed.
    # Its int64 fields stay the glue's carrier (`answer = FALSE`): a nested state handle or state row is read below
    # from the carrier's numbers and exact words, and every integer left is answered by name at the end, once
    nested <- .ml_result_read(tree, answer = FALSE)
    for (k in intersect(want, names(nested))) out[k] <- list(nested[[k]])
  }
  # (the sizes outputs the core cut by and left out of the RESULT: never offered, plan "sizes_outputs")
  if (length(info$sizes) > 0L) out <- out[setdiff(names(out), info$sizes)]
  # ABI 11: an output that is an estimator (MOJOLEARN_DTYPE_ESTIMATOR: from_nmtran, check_cv, get_scorer) is a NEW
  # state the caller owns: the glue adopts each handle into an external pointer with its finalizer (one, or a list);
  # here each becomes a model of the class the core names (`.ml_wrap_state`), as load_model's
  for (k in seq_along(out)) {
    o <- out[[k]]
    if (typeof(o) == "externalptr") {
      out[[k]] <- .ml_wrap_state(o, .ml_state_class(o))
    } else if (is.list(o) && length(o) > 0L && all(vapply(o, typeof, character(1)) == "externalptr")) {
      out[[k]] <- lapply(o, function(s) .ml_wrap_state(s, .ml_state_class(s)))
    }
  }
  # lane wire-gen (G2): text outputs decoded; a "state" output (two int64 words: family, handle) a model of its class
  for (k in intersect(names(out), names(info$texts))) out[[k]] <- .ml_text_value(out[[k]], info$texts[[k]])
  for (k in intersect(names(out), names(info$states))) {
    w <- out[[k]]
    if (is.numeric(w) && length(w) == 2L && w[[2L]] != 0) {
      out[[k]] <- .ml_new_state_model(.Call(C_ml_adopt_state, w[[1L]], .ml_word(w, 2L), info$states[[k]]),
                                      info$states[[k]])
    }
  }
  out <- .ml_function_forms(out, info, given)
  # AN int64 OUTPUT (a scalar, a RESULT field, a field of an output by key, a nested output's items) is the glue's exact
  # carrier until here: the handles and state words above read its numbers and its exact words (`.ml_word`); every one
  # left is an integer the caller reads, answered by its name (`.ml_int_outs`: the schema's range, `.ml_int_answer`;
  # a nested item by its own key). Was R's double.
  # (an int64 output the schema marks as positions under a name that is not always one, `info$position_outputs`:
  # default_folds' train and test, an R integer)
  for (k in names(out)) out[k] <- list(.ml_int_outs(out[[k]], k, k %in% info$position_outputs))
  out <- out[!vapply(out, is.null, logical(1))]
  # lane w682b: an array the core wrote that is not "overwrite" (clip_grad_norm_'s grads: read, then written) is
  # returned under its own name, the copy the core wrote (`grads <- clip_grad_norm_(grads, 1)$grads`): R cannot
  # change the caller's vector. An "overwrite" array's values are the function's own output (nn.init's `result`)
  if (length(info$inplace) > 0L) out <- c(out, .ml_written_arrays(packed, array_keys, info))
  .ml_result_classed(out, info$result_class)
}

# lane w682b: THE FRESH BUFFERS of a call's arrays the core writes (the function's "inplace", R's value semantics:
# `.ml_function_outputs`). Each packed array of such a key (a list's items keyed "<list>.<name>" by their list) gets a
# buffer of its own of the same type, attributes and extents: for an "overwrite" array (the entry writes every element
# and reads none: nn.init's tensor) a new zeroed vector, nothing of the caller's copied in, lent in C order (the third
# word FALSE: the core takes it by pointer whatever its rank, with no write-back pass; its values are never read, the
# function returns them as its output); for any other one copy of the caller's values, in R's order (the core's
# write-back, lane w682c). A None item or a table is left as it is
# (nothing of the caller's is lent: the core refuses it in its words). Once per array per call of such a function.
.ml_fresh_arrays <- function(packed, keys, info) {
  base <- sub("\\..*$", "", keys)
  for (i in which(base %in% info$inplace)) {
    p <- packed[[i]]
    v <- p[[1L]]
    if (length(p) >= 4L && identical(p[[4L]], "dlpack")) {
      # lane w701: a producer's DLPack tensor is written where it lies, marked as dlpack_out() marks one: the core
      # refuses a read-only one, a lent one included (dlpack_lend: an R vector, never changed in place)
      p[[4L]] <- "dlpack_out"
      packed[[i]] <- p
      next
    }
    if (is.null(v) || !is.atomic(v)) next
    float <- inherits(v, "mojolearn_float")
    if (base[[i]] %in% info$overwrite) {
      fresh <- vector(typeof(v), if (float) length(v) * .ml_float_size(v) else length(v))
      attributes(fresh) <- attributes(v)
      p[[3L]] <- FALSE
    } else {
      # one copy: a float value's bytes (unclass duplicates the shared vector), any other vector or array by an index
      # subset, its attributes (dim) kept, lent in R's own order as `.ml_function_array` described it (lane w682c: the
      # core copies a column-major matrix or array once into C order and writes it back into R's order after the call;
      # deleted: the aperm into C order here and the aperm back in `.ml_written_arrays`)
      fresh <- if (float) unclass(v) else v[seq_along(v)]
      attributes(fresh) <- attributes(v)
    }
    p[[1L]] <- fresh
    packed[[i]] <- p
  }
  packed
}

# The written copies of the in-place arrays that are not "overwrite", as outputs by their array's name: one array as
# itself (in R's order: the core wrote it back so, lane w682c), an array list's items as a list
# (`.ml_function_outputs`).
.ml_written_arrays <- function(packed, keys, info) {
  base <- sub("\\..*$", "", keys)
  out <- list()
  for (name in setdiff(intersect(info$inplace, base), info$overwrite)) {
    items <- lapply(packed[base == name], function(p) p[[1L]])
    out[[name]] <- if (name %in% info$lists) unname(items) else items[[1L]]
  }
  out
}

# lane wiring-core (manifest-only forms, layout only): a handle the call answers ("handles": check_cv's cv, get_scorer's scorer) as the caller's own model when it is the one given, NULL for
# 0, else a NEW model of the class the core names (the caller owns it); an output of state handles the core answers as
# (family, handle) rows ("state_rows"), a list of models.
.ml_function_forms <- function(out, info, given) {
  # (thin6-g2, thin6-core M3: a scalar flag output is the core's MOJOLEARN_DTYPE_BOOL, read by the glue as R's logical;
  # the "bools" map of 0 / 1 to TRUE / FALSE is deleted)
  for (k in intersect(names(out), names(info$handles))) {
    h <- out[[k]]
    if (is.character(h)) {
      mine <- given[[h]]
      if (!.ml_is_model(mine)) stop(sprintf("missing caller model for %s", h), call. = FALSE)
      out[[k]] <- mine
      next
    }
    hf <- info$handles[[k]]
    # (the handle is the glue's exact carrier, a scalar's too: its word `.ml_word`'s text, never the double past 2^53.
    # Deleted: the 8 raw bytes of class "mojolearn_int64", the scalar's form of its own past 2^53)
    if (!is.numeric(h) || length(h) == 0L) next
    word <- .ml_word(h, 1L)  # (exact: never the double past 2^53)
    h <- as.vector(h)[[1L]]
    if (h == 0) {
      out[k] <- list(NULL)
    } else {
      s <- .Call(C_ml_adopt_state, hf$family, word, "")
      out[[k]] <- .ml_new_state_model(s, NULL)
    }
  }
  for (k in intersect(names(out), info$state_rows)) {
    # an output of NEW state handles the caller owns (cross_validate's estimator), answered by the core as rows
    # (family, handle) (thin2-core rows 16-17): each a model of the class the core names (adopted: freed by its
    # finalizer; handle 0, a failed fit: NULL). (thin3-g2: the families output and its pairing are gone)
    rows <- out[[k]]
    if (is.null(rows)) next
    given_rows <- rows  # (the carrier: its exact words, attr "ml_int64", in its own order: column-major for a matrix)
    if (!is.matrix(rows)) rows <- matrix(as.vector(rows), ncol = 2L, byrow = TRUE)  # (one row read as a vector)
    n_rows <- nrow(rows)
    out[[k]] <- lapply(seq_len(n_rows), function(i) {
      # row i's handle: element i + n of a column-major (n, 2) matrix, element 2 of the one row read as a vector
      at <- if (is.matrix(given_rows)) i + n_rows else 2L
      if (rows[i, 2L] == 0) NULL else
        .ml_new_state_model(.Call(C_ml_adopt_state, rows[i, 1L], .ml_word(given_rows, at), ""), NULL)
    })
  }
  # (lane adapters-thin K3: the "splits" cut by lengths / ends / offsets is gone: the core cuts, `.ml_function_outputs`)
  out
}

#' check() of a result object (Python's check(result)): the core's report for a result of that class
#'
#' @param result a result object of this package (its class is read), or the class name as one string.
#' @param ... check()'s other arguments by name (method, max_rows, library, ...).
#' @return check()'s report, as check() returns it.
check_result_object <- function(result, ...) {
  # (genfix3 G3-3; lane adapters2: estimator None and result_class = the class; the core sets the form itself)
  cls <- if (is.character(result)) result else attr(result, "python_class")
  if (is.null(cls) || !nzchar(cls)) cls <- class(result)[[1L]]
  .ml_function_call("check", list(X = NULL, fit = NULL), list(estimator = NULL, result_class = cls), list(...))
}

# lane wire-gen (G0 "result_class"): a function's outputs as Python's result object: the outputs' list of R class
# mojolearn_<snake name>, each "part" (Python's nested result: QPResult.info) a list of its fields of its own class.
# `when`: the class only when that output was answered (make_classification's Bunch with return_X_y = FALSE).
.ml_result_classed <- function(out, rc) {
  if (is.null(rc) || (!is.null(rc$when) && !(rc$when %in% names(out)))) return(out)
  for (p in rc$parts) {
    fields <- p$fields
    part <- lapply(fields, function(f) out[[f]])
    names(part) <- names(fields)
    out[[p$attribute]] <- structure(part, class = c(p$r_class, "mojolearn_result"))
  }
  structure(out, class = c(rc$r_class, "mojolearn_result"))
}

# The arrays of a call with each ARRAY LIST argument (an R list of arrays, not a data frame) spread into one entry per
# item under the list's key (named lists: "<key>.<name>"), in order; every other array as it is. Once per call, no copy
# of an array.
.ml_array_lists <- function(arrays, lists, named) {
  out <- list()
  for (i in seq_along(arrays)) {
    key <- names(arrays)[[i]]
    a <- arrays[[i]]
    if (key %in% lists && is.list(a) && !is.data.frame(a)) {
      item_keys <- if (key %in% named && !is.null(names(a))) paste0(key, ".", names(a)) else rep(key, length(a))
      # (lane last-g2, core11 R7, schema "none_item_text": a NULL item goes as an entry with no data,
      # `.ml_function_array`'s form "none"; the core refuses it in the list's words or reads it as its spec says)
      a <- lapply(a, function(e) if (is.null(e)) .ml_none_item else e)
      out <- c(out, stats::setNames(unname(a), item_keys))
    } else {
      out <- c(out, stats::setNames(list(a), key))
    }
  }
  out
}

# ---- load-time check -----------------------------------------------------------------------------------------

.onLoad <- function(libname, pkgname) {
  # The Mojolearn library is found and opened here (R/library.R .ml_open_library): a library of another C API version
  # or another estimator schema is not used (the glue's check, ml_abi_check, against `.ml_abi_version` and
  # `.ml_schema_hash`, the manifest's). The package loads with no library at all: every call then refuses in one
  # sentence saying how to get it, and mojolearn_available() is FALSE. Under R CMD check the library's host threads
  # are held to two first (.ml_limit_check_threads).
  .ml_limit_check_threads()
  .ml_open_library()
  # the tidymodels engine and the generics::fit method (R/tidymodels.R): registered when parsnip / generics load
  .ml_tidymodels_onload(pkgname)
  .ml_objects_ready(asNamespace(pkgname))
  invisible(NULL)
}

# lane w1232a (the schema's "ready"): an object that needs no argument is a value of its module, odr$unilinear, as the
# reference's. The generated constructor under the name becomes a binding that calls it when it is first read (so loading
# the package calls nothing, nor does installing it) and answers that object from then on.
.ml_objects_ready <- function(ns) {
  for (at in .ml_object_ready) .ml_object_binding(get(at[[1L]], envir = ns), at[[2L]])  # small-loop(a few names)
}

.ml_object_binding <- function(module, name) {
  make <- get(name, envir = module, inherits = FALSE)
  made <- NULL
  rm(list = name, envir = module)
  makeActiveBinding(name, function(value) {
    if (!missing(value)) stop(sprintf("%s is not to be assigned", name), call. = FALSE)
    if (is.null(made)) made <<- make()
    made
  }, module)
}

# ---- the column and the identity digest (ABI 7, lane CAPI-DEVICES) -------------------------------------------

#' The identity digest of a fitted model
#'
#' 64 lowercase hex digits over the fitted state (mojolearn_member_digest: the core's fitted digest). In identical
#' mode the same fit gives the same digest on the CPU and on every GPU.
fitted_digest <- function(model) .Call(C_ml_digest, .state(model))

#' The column this package runs on
#'
#' The device, vendor and numeric mode of the core library the package loaded (R/library.R: MOJOLEARN_LIB_NAME, else
#' the selector's choice): every model is made, fitted and called there.
mojolearn_column <- function() .Call(C_ml_column)

#' The Mojolearn version this package was made for
#'
#' The version of the Mojolearn core whose manifest the estimator functions were generated from (the manifest's
#' package_version).
mojolearn_version <- function() .ml_package_version

# ---- explicit save / restore ---------------------------------------------------------------------------------

#' Save a fitted model's native state as plain R data
#'
#' saveRDS() of a model writes its external pointer without the address, so the restored model is refused. This
#' pair is the supported way: the core's ONE state blob (mojolearn_state_save, fitted or not; the saved-state form of
#' every language) as a raw vector saveRDS() writes like any R data; the model's R fields come back with it.
#'
#' @return a `mojolearn_saved_state`. Restore it with a library of the same build (the core refuses another, in its
#'   words).
mojolearn_save_state <- function(model) {
  if (!inherits(model, "mojolearn_model")) stop("model must be a mojolearn model", call. = FALSE)
  blob <- .Call(C_ml_save, .state(model))
  model$state <- NULL
  structure(list(model = model, blob = blob), class = "mojolearn_saved_state")
}

#' Bring back a model saved by mojolearn_save_state()
#'
#' The core makes the state the blob holds (mojolearn_state_load: another class or another library build is refused
#' in its words); its labels come with it.
mojolearn_restore_state <- function(saved) {
  if (!inherits(saved, "mojolearn_saved_state")) {
    stop("saved must come from mojolearn_save_state()", call. = FALSE)
  }
  model <- saved$model
  model$state <- .Call(C_ml_restore, model$estimator, saved$blob)
  model
}

# ---- THE OBJECTS THAT HOLD A FIT (lane w779: scipy.interpolate's classes; the generated tables .ml_objects and
# .ml_object_kinds, from the manifest's "objects"). An object is a function of the points, `s(t)`, that holds what its fit
# answered and the arguments its methods take: `s$derivative()`, `s$c`. Each method is one call of a public function of
# the core with them; nothing is computed here, and an object costs what the function's own call costs.

# One function called with the arguments `given` (a named list): its outputs by name.
.ml_object_ask <- function(path, given) {
  array <- names(given) %in% .ml_fn_spec(path)$arrays
  .ml_function_outputs(path, given[array], given[!array], list())
}

# What an argument that was not given is: the first rule about it that holds (`when`: an argument and its text).
.ml_object_rules <- function(held, rules, seen, over = FALSE) {
  done <- if (over) character(0) else names(held)[!vapply(held, is.null, logical(1))]
  for (r in rules) {  # small-loop(the schema's rules, at most two)
    if (r$param %in% done || (!is.null(r$when) && !identical(seen[[r$when[[1L]]]], r$when[[2L]]))) next
    held[[r$param]] <- r$value
    done <- c(done, r$param)
  }
  held
}

# The outputs that a row's fit, or a method's function, leaves in the object (`by`: the row or the method).
.ml_object_keep <- function(held, by, answer) {
  for (k in by$keeps) held[[k]] <- if (k %in% by$numbers) as.integer(answer[[k]]) else answer[[k]]
  held
}

# An object made: `name` its row, `args` the arguments the caller gave.
.ml_object_new <- function(name, args, ...) {
  if (...length() > 0L) stop(sprintf("%s takes its other arguments by name", sub(".*\\.", "", name)), call. = FALSE)
  o <- .ml_objects[[name]]
  if (!is.null(o$takes_frozen)) {  # (lane w805: a distribution itself in the place of its name)
    given <- args[[o$takes_frozen]]
    if (inherits(given, "mojolearn_object")) return(given)
    if (inherits(given, "mojolearn_frozen")) args <- .ml_object_law(name, given, args, o$takes_frozen)
  }
  held <- .ml_object_rules(args[intersect(o$holds, names(args))], o$defaults, args)
  if (!is.null(o$fit)) held <- .ml_object_keep(held, o, .ml_object_ask(o$fit, args[intersect(o$fit_takes, names(args))]))
  .ml_object_made(o$makes, held)
}

# The arguments of `name` for a frozen distribution given in the place of its name (stats$make_distribution(
# stats_gamma$frozen(2, loc = 1))): its name in `text`, and what it holds under the arguments its `law` names.
.ml_object_law <- function(name, given, args, text) {
  law <- given$law
  if (is.null(law)) stop(sprintf("%s takes a distribution of one variable", sub(".*\\.", "", name)), call. = FALSE)
  held <- given$args
  nm <- if (is.null(names(held))) rep("", length(held)) else names(held)
  nm[nm == ""] <- setdiff(law$names, nm)[seq_len(sum(nm == ""))]
  args[[text]] <- law$name
  for (i in seq_along(held)) args[law$targets[match(nm[[i]], law$names)]] <- held[i]  # small-loop(what it holds)
  args
}

.ml_object_made <- function(kind, held) {
  structure(function(...) .ml_object_call(kind, held, "__call__", list(...)), kind = kind, held = held,
            class = c(.ml_object_bases[[kind]], "mojolearn_object"))  # (lane w1332: inherits(x, "spmatrix"))
}

# lane w1332: whether `x` is an object of one of these kinds (sparse$isspmatrix).
.ml_object_is <- function(x, kinds) inherits(x, "mojolearn_object") && attr(x, "kind", exact = TRUE) %in% kinds

# A method's call: its arguments by position or by name, one that is also held standing for the held one when given.
.ml_object_call <- function(kind, held, name, args) {
  # (lane w1232a: p(q), another object where the points stand, is the method the schema names for "()")
  if (name == "__call__" && length(args) == 1L && inherits(args[[1L]], "mojolearn_object")) {
    row <- .ml_object_operators[[kind]]
    lent <- .ml_object_lent(row, args[[1L]])
    if (!is.null(row$forms[["()"]]) && !is.null(lent)) {
      name <- row$forms[["()"]]$object
      args <- lent
    }
  }
  m <-.ml_object_kinds[[kind]][[name]]
  where <- if (name == "__call__") sub(".*\\.", "", kind) else name
  # (several arguments of a method that takes a list of coordinate arrays, s(X, Y), are that list's)
  if (isTRUE(m$varargs)) {
    bare <- if (is.null(names(args))) rep(TRUE, length(args)) else names(args) == ""
    if (sum(bare) > 1L) args <- c(list(unname(args[bare])), args[!bare])
  }
  nm <- if (is.null(names(args))) rep("", length(args)) else names(args)
  free <- setdiff(names(m$own), nm)
  blank <- which(nm == "")
  if (length(blank) > length(free)) {
    stop(sprintf("%s takes at most %d arguments", where, length(m$own)), call. = FALSE)
  }
  nm[blank] <- free[seq_along(blank)]
  if (length(setdiff(nm, names(m$own))) > 0L) {
    stop(sprintf("%s got an unexpected argument '%s'", where, setdiff(nm, names(m$own))[[1L]]), call. = FALSE)
  }
  if (length(setdiff(m$required, nm)) > 0L) {
    stop(sprintf("argument \"%s\" is missing, with no default", setdiff(m$required, nm)[[1L]]), call. = FALSE)
  }
  given <- held[intersect(m$held, names(held))]
  for (i in seq_along(args)) {  # small-loop(the method's arguments)
    if (!(nm[[i]] %in% m$falls && is.null(args[[i]]))) given[m$own[[nm[[i]]]]] <- args[i]
  }
  if (is.null(m$answers)) given <- .ml_object_rules(given, m$sets, given)  # (derivative(x) is of order 1)
  out <- .ml_object_ask(m$path, given)
  if (is.null(m$answers)) return(if (length(out) == 1L) out[[1L]] else out)
  # another object: what this one holds less what the method drops, the method's own arguments where they stand for held
  # ones (set_yi's yi), what its rules say, and its outputs
  changed <- held[setdiff(names(held), m$drops)]
  given <- given[intersect(m$replaces, names(given))]
  changed[names(given)] <- given
  .ml_object_made(m$answers, .ml_object_keep(.ml_object_rules(changed, m$sets, held, TRUE), m, out))
}

`$.mojolearn_object` <- function(x, name) {
  held <- attr(x, "held", exact = TRUE)
  kind <- attr(x, "kind", exact = TRUE)
  if (name %in% names(held)) return(held[[name]])
  if (is.null(.ml_object_kinds[[kind]][[name]])) {
    stop(sprintf("a %s has no '%s'", sub(".*\\.", "", kind), name), call. = FALSE)
  }
  function(...) .ml_object_call(kind, held, name, list(...))
}

# lane w813: the reference's operators of an object that has them (StateSpace's), each its method (.ml_object_operators).
# What an operator of two objects gives the first one's method of the second, NULL where that one lacks it.
.ml_object_lent <- function(row, object) {
  other <- attr(object, "held", exact = TRUE)
  names_held <- intersect(names(row$operand), names(other))
  if (length(setdiff(names(row$operand), c(names_held, "dt"))) > 0L) return(NULL)
  stats::setNames(other[names_held], unname(row$operand[names_held]))
}

# lane w1232a (numpy.poly1d's p[k]): the method the schema names for "[]", given k as it is: no place counted from 1.
`[.mojolearn_object` <- function(x, i) {
  kind <- attr(x, "kind", exact = TRUE)
  method <- .ml_object_operators[[kind]]$forms[["[]"]]$value
  if (is.null(method)) stop(sprintf("a %s has no x[i]", sub(".*\\.", "", kind)), call. = FALSE)
  # (R's 2 is a double: a whole one is the integer it says)
  if (is.double(i) && length(i) == 1L && is.finite(i) && i == trunc(i) && abs(i) <= .Machine$integer.max) i <- as.integer(i)
  .ml_object_call(kind, attr(x, "held", exact = TRUE), method, list(i))
}

Ops.mojolearn_object <- function(e1, e2) {
  is_object <- function(x) inherits(x, "mojolearn_object")
  form <- if (missing(e2)) "alone" else if (is_object(e1) && is_object(e2)) "object" else if (is_object(e1)) "value" else "reflected"
  own <- if (form == "reflected") e2 else e1
  kind <- attr(own, "kind", exact = TRUE)
  row <- .ml_object_operators[[kind]]
  method <- row$forms[[if (.Generic == "!=") "==" else .Generic]][[form]]
  args <- switch(form, alone = list(), value = list(e2), reflected = list(e1), object = .ml_object_lent(row, e2))
  if (is.null(method) || is.null(args)) {
    stop(sprintf("no operator %s of a %s here", .Generic, sub(".*\\.", "", kind)), call. = FALSE)
  }
  out <- .ml_object_call(kind, attr(own, "held", exact = TRUE), method, args)
  switch(.Generic, "==" = as.logical(out), "!=" = !as.logical(out), out)
}

print.mojolearn_object <- function(x, ...) {
  kind <- attr(x, "kind", exact = TRUE)
  cat(sprintf("<mojolearn %s>: x(points); its methods: %s\n", kind,
              paste(setdiff(names(.ml_object_kinds[[kind]]), "__call__"), collapse = ", ")))
  invisible(x)
}

print.mojolearn_saved_state <- function(x, ...) {
  cat(sprintf("<mojolearn saved %s state>: %d bytes; mojolearn_restore_state() brings it back\n",
              x$model$estimator, length(x$blob)))
  invisible(x)
}
