# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# TABLES IN, TABLES' NAMES KEPT (hand-written runtime, R's idiom only; lane R-FRAMES). A model fitted from a table
# with column names remembers them (scikit-learn's feature_names_in_): ABI 14 (row 32; lane adapters2) the CORE keeps
# them (the reserved TEXTS keyword "feature_names_by_name", R's convention) and matches a later call's named table BY NAME, in R's rule and
# words. Glue: no arithmetic on data, no loop over rows, no match here.

# The names a fit hands the core: X's column names as they are (the core decides which name sets it keeps).
.ml_feature_names <- function(X) colnames(X)

# The methods whose X is NOT in the fit's feature space (inverse_transform reads the transformed columns; Cholesky's
# solve the right-hand sides): their columns are never matched by name.
.ml_positional_methods <- c("inverse_transform", "solve")

# THE TABLE X (lane forms-c, ABI 15; capi/mojolearn_core.h "A TABLE X", plan TABLE_FORM "r"): a data frame goes to the
# core as ONE table, column by column (src/mojolearn_glue.c `ml_table`); one of numbers alone is read there as the matrix
# its columns spell (lane w711a):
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

# (Deleted: `.ml_na_words`, R's own note added to the core's NaN refusal when an input held R's NA, and its scan of
# every input on that refusal. R lends an integer, logical or integer64 input with its NA flagged
# (MOJOLEARN_STRIDED_INT_NA), so the core reads the NA itself and refuses it in its words, as for every language; the
# calls raise through `.ml_classed`.)

# THE EXCEPTION CLASS (ABI 11, decision (n)): a refusal of the core is raised by the glue (src/mojolearn_glue.c
# `ml_raise_core_freeing`) from the core's PARTS of it (lane adopt-r-matlab, core-forms B8 / B8b:
# mojolearn_core_last_error_result, read by the one RESULT reader): `parts` "kind" (the Python exception class of the
# existing Python package's refusal: the condition's first class, then "mojolearn_error", so tryCatch(..., ValueError =)
# catches what Python's `except ValueError` catches), "message" (the text before its field lines), "text" (the whole
# text), one field per "@<name>" line (an import refusal's `source`: `e$source`) and "problems" (core10 M2: the
# "@problem" lines as TUPLEs name, op (None for a value), why: `e$problems`, a list of list(name, op, why)). Built only on
# a refusal; one per public call. The warnings a refused function gave before its refusal come with the parts, as a
# RESULT's do, and are raised first. (Deleted: `.ml_condition`, the parse of the text into these parts.)
.ml_raise <- function(parts) {
  .ml_warn_result(parts)
  p <- .ml_result_read(parts)
  fields <- p[setdiff(names(p), c("kind", "message", "text", "problems"))]
  cond <- c(list(message = p$message, call = NULL, code = .ml_code(fields[["error"]], p$kind)), fields)
  if (length(p$problems) > 0L) {
    cond$problems <- lapply(p$problems, function(t) list(name = t[[1L]], op = t[[2L]], why = t[[3L]]))
  }
  stop(structure(class = c(p$kind, "mojolearn_error", "error", "condition"), cond))
}

# WHAT A REFUSAL IS, FOR A PROGRAM: `e$code`, the core's stable identifier ("INVALID_ARGUMENT", "NOT_FITTED", ...), from
# the refusal's own "error" field, else what its class word alone says. A refusal of the core also has e$operation,
# e$argument, e$reason, e$supported and e$see, "" where it states none.
.ml_code <- function(own, kind) {
  if (length(own) == 1L && nzchar(own)) return(own)
  if (length(kind) == 1L && kind %in% names(.ml_error_kinds)) .ml_error_kinds[[kind]] else "INTERNAL"
}

# An error of the glue as R's condition: the core's refusal as `.ml_raise` raised it; any other (the glue's own words,
# R's: an input it cannot lend to the core) as a "mojolearn_error" with its message (no class word is read from it) and
# the code of an argument's fault.
.ml_error_of <- function(e) {
  if (inherits(e, "mojolearn_error")) return(e)
  structure(class = c("mojolearn_error", "error", "condition"),
            list(message = conditionMessage(e), call = NULL, code = .ml_code(NULL, "ValueError")))
}

# One core call whose refusal is raised as `.ml_error_of` gives it.
.ml_classed <- function(expr) tryCatch(expr, error = function(e) stop(.ml_error_of(e)))

# A WARNING of the core (a fit's notices, a RESULT's: mojolearn_estimator_notice / mojolearn_result_notice) raised with
# its Python class as its first condition class (.ml_warning_classes: the manifest's notice_categories, generated into
# R/estimators_generated.R; was a fixed vector here), then "mojolearn_warning"; the text is the core's. What it is, for a
# program: `w$code`, the core's stable identifier ("NOT_CONVERGED"; "" for a warning about none of their conditions), and
# w$operation, w$argument, w$reason, w$supported and w$see, as a refusal has them (mojolearn_notice_details).

.ml_warn <- function(text, category = NA_integer_) {
  cls <- if (isTRUE(category >= 1L && category <= length(.ml_warning_classes))) .ml_warning_classes[[category]]
         else character(0)
  told <- .Call(C_ml_notice_details, text)
  told <- if (is.null(told)) list(error = "") else .ml_result_read(told)
  warning(structure(class = c(cls, "mojolearn_warning", "warning", "condition"),
                    c(list(message = text, call = NULL, code = told$error), told[setdiff(names(told), "error")])))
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
