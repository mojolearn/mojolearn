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

# THE TABLE X (lane forms-c, ABI 15; capi/mojolearn_core.h "A TABLE X", plan TABLE_FORM "r"): a data frame with a
# character or factor column goes to the core as ONE table, column by column (src/mojolearn_glue.c `ml_table`):
# double columns by pointer, integer and logical columns by pointer as R's int32 (MOJOLEARN_STRIDED_INT_NA: the core
# reads NA as NaN; lane old-python-core r3 NA, no double copy here), factors by their integer codes (from 1, NA
# missing: MOJOLEARN_COLUMN_ONE_BASED) and their levels, character columns laid out once by the glue as text cells
# (NA_character_ the missing category). Here only R's idiom: the class "mojolearn_table" marks it for the glue. Nothing is encoded, sorted or matched: the core keys the
# categories (gradient boosting's cat_features) and refuses a text column for any other estimator in its words. The
# data frame is an argument of the .Call: alive until the core call returns; a fitted model keeps its own categories.
.ml_table_kinds <- c("a factor", "character")

.ml_table <- function(X, arg = "X") {
  kinds <- vapply(X, .ml_column_kind, character(1))
  bad <- nzchar(kinds) & !(kinds %in% .ml_table_kinds)
  if (any(bad)) {
    stop(sprintf("%s: a table's columns are numeric, logical, character or factors; %s", arg,
                 paste(sprintf("column '%s' is %s", names(X)[bad], kinds[bad]), collapse = "; ")), call. = FALSE)
  }
  class(X) <- unique(c("mojolearn_table", class(X)))
  X
}

# The row names an output of a table X carries: the data frame's own, none for automatic ones (as.matrix's rule,
# so a table's outputs are named as a numeric data frame's are)
.ml_table_rows <- function(X) if (.row_names_info(X) > 0L) row.names(X) else NULL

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
      has_na <- vapply(inputs, function(v) (is.numeric(v) || is.logical(v)) && any(is.na(v) & !is.nan(v)),
                       logical(1))
      if (any(has_na)) {
        note <- sprintf(" [R: %s hold%s NA, which reaches the core as NaN; remove or impute those rows first, for example with simple_imputer()]",
                        paste(names(inputs)[has_na], collapse = " and "), if (sum(has_na) == 1L) "s" else "")
        # (the note ends the message: before the refusal's field lines, if it has any)
        at <- regexpr("\n@", msg, fixed = TRUE)
        msg <- if (at > 0L) paste0(substring(msg, 1L, at - 1L), note, substring(msg, at)) else paste0(msg, note)
      }
    }
    stop(.ml_condition(msg, e))
  })
}

# THE EXCEPTION CLASS (ABI 11, decision (n): a refusal of the core begins with the Python exception class of the
# existing Python package's refusal and a colon): the R error carries that word as its first condition class, then
# "mojolearn_error", so tryCatch(..., ValueError = ) catches what Python's `except ValueError` catches. The message is
# the core's text unchanged. Built only on a refusal (the tryCatch costs nothing on success); one per public call.
# A refusal's FIELD LINES (core/refusal_fields.mojo: one "\n@<name>: <value>" line per named value after the message,
# an import refusal's `source`) are taken off the message and offered as fields of the condition (`e$source`).
# Lane thin9-g2 (core10 M2): the repeated "@problem" lines ("<name>\t<op>\t<why>", op empty for a value;
# autograd/import_refusal.mojo) collect in order into `e$problems`, a list of list(name, op (NULL for a value), why).
.ml_condition <- function(msg, e = NULL) {
  if (inherits(e, "mojolearn_error") && identical(msg, conditionMessage(e))) return(e)
  fields <- list()
  at <- regexpr("\n@", msg, fixed = TRUE)
  if (at > 0L) {
    problems <- list()
    for (line in strsplit(substring(msg, at + 1L), "\n", fixed = TRUE)[[1L]]) {  # (the refusal's few field lines)
      sep <- regexpr(": ", line, fixed = TRUE)
      if (!startsWith(line, "@") || sep <= 0L) next
      name <- substring(line, 2L, sep - 1L)
      value <- substring(line, sep + 2L)
      if (identical(name, "problem")) {
        p <- strsplit(value, "\t", fixed = TRUE)[[1L]]
        if (length(p) >= 3L) {
          problems[[length(problems) + 1L]] <- list(name = p[[1L]], op = if (nzchar(p[[2L]])) p[[2L]] else NULL,
                                                    why = paste(p[-(1:2)], collapse = "\t"))
        }
      } else {
        fields[[name]] <- value
      }
    }
    if (length(problems) > 0L) fields$problems <- problems
    msg <- substring(msg, 1L, at - 1L)
  }
  # (lane thin9-g2, core9 "FOR THE LANGUAGE LANES": every refusal of the core starts with its class word, the core's
  # own when it named none: the word is taken as it is, whatever it ends in (UnsupportedModel, StopIteration, ...);
  # was: only a word ending Error / Exception / Warning / Interrupt, an adapter rule)
  word <- regmatches(msg, regexpr("^[A-Z][A-Za-z0-9_]*(?=: )", msg, perl = TRUE))
  structure(class = c(word, "mojolearn_error", "error", "condition"), c(list(message = msg, call = NULL), fields))
}

# One core call whose refusal is raised with its exception class (`.ml_condition`).
.ml_classed <- function(expr) tryCatch(expr, error = function(e) stop(.ml_condition(conditionMessage(e), e)))

# A WARNING of the core (a fit's notices, a RESULT's: mojolearn_estimator_notice / mojolearn_result_notice) raised with
# its Python class as its first condition class (category 1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning,
# 4 DataConversionWarning, 5 DeprecationWarning, 6 ComplexWarning, 7 NumericProfileSpeedWarning, 8 FitFailedWarning:
# MOJOLEARN_NOTICE_CATEGORY_* of capi/mojolearn_estimators.h), then "mojolearn_warning"; the text is the core's.
.ml_warning_classes <- c("UserWarning", "RuntimeWarning", "UndefinedMetricWarning", "DataConversionWarning",
                         "DeprecationWarning", "ComplexWarning", "NumericProfileSpeedWarning", "FitFailedWarning")

.ml_warn <- function(text, category = NA_integer_) {
  cls <- if (isTRUE(category >= 1L && category <= length(.ml_warning_classes))) .ml_warning_classes[[category]]
         else character(0)
  warning(structure(class = c(cls, "mojolearn_warning", "warning", "condition"), list(message = text, call = NULL)))
}

# The warnings a RESULT carried, set by the glue on the object it returns (the attributes "ml_notices" and
# "ml_notice_categories": src/mojolearn_glue.c `ml_result_notices`), raised in Python's order. Nothing when none.
.ml_warn_result <- function(x) {
  .ml_warn_all(attr(x, "ml_notices", exact = TRUE), attr(x, "ml_notice_categories", exact = TRUE))
}

# THE ONE WARNING LOOP (lane thin9-g2, py-thin's `_warn`): texts with their categories (NULL: none), raised in order;
# a RESULT's (`.ml_warn_result`) and a state's (`.ml_warn_notices`, R/model.R) warnings both go through it.
.ml_warn_all <- function(texts, cats) {
  for (i in seq_along(texts)) .ml_warn(texts[[i]], if (is.null(cats)) NA_integer_ else cats[[i]])
  invisible(NULL)
}
