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
    if (!grepl("NaN", msg, fixed = TRUE)) stop(e)
    inputs <- list(...)
    has_na <- vapply(inputs, function(v) is.numeric(v) && any(is.na(v) & !is.nan(v)), logical(1))
    if (!any(has_na)) stop(e)
    stop(sprintf("%s [R: %s hold%s NA, which reaches the core as NaN; remove or impute those rows first, for example with simple_imputer()]",
                 msg, paste(names(inputs)[has_na], collapse = " and "), if (sum(has_na) == 1L) "s" else ""),
         call. = FALSE)
  })
}
