# SPDX-License-Identifier: Apache-2.0
# RandomForest: the core's forest member (kind 0 classifier, 1 regressor),
# host CPU. Names and defaults as the Python classes RandomForestClassifier /
# RandomForestRegressor for the settings this slice passes:
#   n_estimators = 100, criterion = "gini" (classifier) / "squared_error"
#   (regressor), max_depth = NULL, min_samples_split = 2, min_samples_leaf = 1,
#   max_features = "sqrt" (classifier) / 1.0 (regressor), bootstrap = TRUE,
#   random_state = NULL.
# Not in this slice: the other settings of the Python classes (class_weight,
# oob_score, max_samples, ccp_alpha, n_bins, ...), feature importances,
# predict_proba. See r/README.md for what the C API must offer first.

.forest_criteria <- list(classifier = c("gini", "entropy"),
                         regressor = c("squared_error"))

#' A random forest
#'
#' @param type "classifier" (y a factor, character or integer vector) or
#'   "regressor" (y numeric).
#' @return an unfitted model; `fit(model, X, y)` returns the fitted one;
#'   `predict()` gives a factor (classifier, with the levels of the fit's y) or
#'   a numeric vector (regressor).
random_forest <- function(type = c("classifier", "regressor"), n_estimators = 100,
                          criterion = NULL, max_depth = NULL, min_samples_split = 2,
                          min_samples_leaf = 1, max_features = NULL, bootstrap = TRUE,
                          random_state = NULL) {
  type <- match.arg(type)
  if (is.null(criterion)) criterion <- .forest_criteria[[type]][[1L]]
  if (is.null(max_features)) max_features <- if (type == "classifier") "sqrt" else 1.0
  if (is.character(max_features)) {
    .check_choice(max_features, "max_features", c("sqrt", "log2"))
  } else if (!(is.numeric(max_features) && length(max_features) == 1L && is.finite(max_features) &&
               max_features > 0)) {
    stop("max_features must be 'sqrt', 'log2', a fraction in (0, 1] or a whole count >= 1", call. = FALSE)
  }
  params <- list(type = type,
                 n_estimators = .check_count(n_estimators, "n_estimators"),
                 criterion = .check_choice(criterion, "criterion", .forest_criteria[[type]]),
                 max_depth = if (is.null(max_depth)) NULL else .check_count(max_depth, "max_depth"),
                 min_samples_split = .check_count(min_samples_split, "min_samples_split", 2L),
                 min_samples_leaf = .check_count(min_samples_leaf, "min_samples_leaf"),
                 max_features = max_features,
                 bootstrap = .check_flag(bootstrap, "bootstrap"),
                 random_state = .check_seed(random_state))
  name <- if (type == "classifier") "RandomForestClassifier" else "RandomForestRegressor"
  .new_model(name, c(paste0("mojolearn_random_forest_", type), "mojolearn_random_forest"), params)
}

fit.mojolearn_random_forest <- function(model, X, y, sample_weight = NULL, ...) {
  X <- .check_x(X)
  p <- model$params
  levels <- NULL
  if (p$type == "classifier") {
    if (is.numeric(y) && any(y != round(y), na.rm = TRUE)) {
      stop("y of a classifier must be a factor, character or whole-number vector", call. = FALSE)
    }
    f <- if (is.factor(y)) droplevels(y) else factor(y)
    if (anyNA(f)) stop("y has NA labels", call. = FALSE)
    if (length(f) != nrow(X)) stop(sprintf("y has length %d; X has %d rows", length(f), nrow(X)), call. = FALSE)
    if (nlevels(f) < 2L) stop("y of a classifier needs at least two classes", call. = FALSE)
    levels <- levels(f)
    y_codes <- as.integer(f) - 1L      # the core's class codes are 0..classes-1, int32
  } else {
    y_codes <- .check_vector(y, nrow(X), "y")
  }
  if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, nrow(X), "sample_weight")
  mf <- p$max_features
  # As scikit-learn: an integer is a count, a double in (0, 1] a fraction of
  # the features. R writes 3 for 3L, so a whole double above 1 is a count too.
  mf_form <- if (is.character(mf)) {
    mf
  } else if (is.integer(mf) || mf > 1) {
    if (mf != round(mf)) stop("max_features above 1 must be a whole count", call. = FALSE)
    "count"
  } else {
    "fraction"
  }
  model$state <- .Call(C_ml_forest_fit, X, y_codes, sample_weight,
                       if (p$type == "classifier") 0L else 1L,
                       length(levels),
                       p$n_estimators, p$criterion,
                       if (is.null(p$max_depth)) -1L else p$max_depth,
                       p$min_samples_split, p$min_samples_leaf,
                       mf_form, if (is.character(mf)) 0 else as.double(mf),
                       p$bootstrap, p$random_state)
  model$classes <- levels
  model$n_samples_fit <- nrow(X)
  model$n_features_in <- ncol(X)
  model$fitted_shape <- if (p$type == "classifier") {
    sprintf("%d trees, %d classes", p$n_estimators, length(levels))
  } else {
    sprintf("%d trees, one target", p$n_estimators)
  }
  model
}

predict.mojolearn_random_forest <- function(object, newdata, ...) {
  X <- .check_x(newdata, "newdata")
  out <- as.vector(.Call(C_ml_predict, .state(object), X))
  if (object$params$type == "classifier") {
    factor(object$classes[out + 1L], levels = object$classes)
  } else {
    out
  }
}
