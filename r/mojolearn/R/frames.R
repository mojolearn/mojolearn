# SPDX-License-Identifier: Apache-2.0
# TABLES IN, TABLES' NAMES KEPT (hand-written runtime, R's idiom only; lane R-FRAMES). A model fitted from a table
# with column names remembers them (scikit-learn's feature_names_in_): ABI 14 (row 32; lane adapters2) the CORE keeps
# them (the reserved TEXTS keyword "feature_names_by_name", R's convention) and matches a later call's named table BY NAME, in R's rule and
# words. Glue: no arithmetic on data, no loop over rows, no match here.

# The names a fit hands the core: X's column names as they are (the core decides which name sets it keeps).
.ml_feature_names <- function(X) colnames(X)

# The methods whose X is NOT in the fit's feature space (inverse_transform reads the transformed columns; Cholesky's
# solve the right-hand sides): their columns are never matched by name.
.ml_positional_methods <- c("inverse_transform", "solve")

# (lane adapters2, ABI 14 row 32: the match of a later call's columns BY NAME, its reorder and its refusal naming the
# missing and unseen columns are the core's: X's names travel as the reserved keyword "feature_names_by_name",
# R/model.R `.ml_apply`; the R copy `.ml_by_name` is gone)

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
