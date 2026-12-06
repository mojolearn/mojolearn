# SPDX-License-Identifier: Apache-2.0
# TABLES IN, TABLES' NAMES KEPT (hand-written runtime, R's idiom only; lane R-FRAMES). A model fitted from a table
# with column names remembers them (scikit-learn's feature_names_in_; kept in the R model, the core's schema carries
# no feature names); a later call with a named table is matched to them BY NAME. Glue: no arithmetic on data, no
# loop over rows; per call one integer match over the columns, and a column copy only when the order differs.

# The names a fit remembers: the columns' names of X when every one is present, non-empty and distinct (else the
# model is taken by position, as an unnamed matrix always is). Called once per fit.
.ml_feature_names <- function(X) {
  nm <- colnames(X)
  if (is.null(nm) || anyNA(nm) || !all(nzchar(nm)) || anyDuplicated(nm) > 0L) return(NULL)
  nm
}

# The methods whose X is NOT in the fit's feature space (inverse_transform reads the transformed columns; Cholesky's
# solve the right-hand sides): their columns are never matched by name.
.ml_positional_methods <- c("inverse_transform", "solve")

# X of a call on a fitted model, in the order of the names the fit remembered. By position (unchanged, no copy)
# when the model or X has no names, or the method's X is not in feature space; unchanged (no copy) when the names
# are already in the fitted order; reordered (one column copy) when they are the same set in another order; refused
# naming every missing and every unseen column otherwise. Called once per predict / transform / score / ... call.
.ml_by_name <- function(model, method, X) {
  fitted <- model$feature_names
  given <- colnames(X)
  if (is.null(fitted) || is.null(given) || method %in% .ml_positional_methods) return(X)
  if (identical(given, fitted)) return(X)
  dup <- unique(given[duplicated(given)])
  if (length(dup) > 0L) {
    stop(sprintf("newdata names the column%s %s more than once", if (length(dup) == 1L) "" else "s",
                 paste(sprintf("'%s'", dup), collapse = ", ")), call. = FALSE)
  }
  idx <- match(fitted, given)
  missing <- fitted[is.na(idx)]
  unseen <- given[!(given %in% fitted)]
  if (length(missing) > 0L || length(unseen) > 0L) {
    parts <- c(if (length(missing) > 0L) sprintf("missing: %s", paste(sprintf("'%s'", missing), collapse = ", ")),
               if (length(unseen) > 0L) sprintf("not seen at fit: %s", paste(sprintf("'%s'", unseen), collapse = ", ")))
    stop(sprintf("newdata's columns do not match the names this %s was fitted with (%s)",
                 model$estimator, paste(parts, collapse = "; ")), call. = FALSE)
  }
  X[, idx, drop = FALSE]
}

# Runs one core call; when the core refuses a NaN and one of the named inputs holds R's NA (NA_real_, an integer or
# logical NA: all reach the core as NaN), the refusal says so in R's words. The core's text is kept whole and first;
# every other error is re-raised unchanged. The inputs are scanned only on that refusal, never on success.
.ml_na_words <- function(expr, ...) {
  tryCatch(expr, error = function(e) {
    msg <- conditionMessage(e)
    if (grepl("NaN", msg, fixed = TRUE)) {
      inputs <- list(...)
      has_na <- vapply(inputs, function(v) is.numeric(v) && any(is.na(v) & !is.nan(v)), logical(1))
      if (any(has_na)) {
        msg <- sprintf("%s [R: %s hold%s NA, which reaches the core as NaN; remove or impute those rows first, for example with simple_imputer()]",
                       msg, paste(names(inputs)[has_na], collapse = " and "), if (sum(has_na) == 1L) "s" else "")
      }
    }
    stop(.ml_condition(msg, e))
  })
}

# THE EXCEPTION CLASS (ABI 11, decision (n): a refusal of the core begins with the Python exception class of the
# existing Python package's refusal and a colon): the R error carries that word as its first condition class, then
# "mojolearn_error", so tryCatch(..., ValueError = ) catches what Python's `except ValueError` catches. The message is
# the core's text unchanged. Built only on a refusal (the tryCatch costs nothing on success); one per public call.
.ml_condition <- function(msg, e = NULL) {
  if (inherits(e, "mojolearn_error") && identical(msg, conditionMessage(e))) return(e)
  word <- regmatches(msg, regexpr("^[A-Z][A-Za-z0-9]*(Error|Exception|Warning|Interrupt)(?=: )", msg, perl = TRUE))
  structure(class = c(word, "mojolearn_error", "error", "condition"), list(message = msg, call = NULL))
}

# One core call whose refusal is raised with its exception class (`.ml_condition`).
.ml_classed <- function(expr) tryCatch(expr, error = function(e) stop(.ml_condition(conditionMessage(e), e)))

# A WARNING of the core (a fit's notices, a RESULT's: mojolearn_estimator_notice / mojolearn_result_notice) raised with
# its Python class as its first condition class (category 1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning:
# MOJOLEARN_NOTICE_CATEGORY_*), then "mojolearn_warning"; the text is the core's.
.ml_warning_classes <- c("UserWarning", "RuntimeWarning", "UndefinedMetricWarning")

.ml_warn <- function(text, category = NA_integer_) {
  cls <- if (isTRUE(category >= 1L && category <= length(.ml_warning_classes))) .ml_warning_classes[[category]]
         else character(0)
  warning(structure(class = c(cls, "mojolearn_warning", "warning", "condition"), list(message = text, call = NULL)))
}

# The warnings a RESULT carried, set by the glue on the object it returns (the attributes "ml_notices" and
# "ml_notice_categories": src/mojolearn_glue.c `ml_result_notices`), raised in Python's order. Nothing when none.
.ml_warn_result <- function(x) {
  texts <- attr(x, "ml_notices", exact = TRUE)
  if (is.null(texts)) return(invisible(NULL))
  cats <- attr(x, "ml_notice_categories", exact = TRUE)
  for (i in seq_along(texts)) .ml_warn(texts[[i]], if (is.null(cats)) NA_integer_ else cats[[i]])
  invisible(NULL)
}
