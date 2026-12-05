# SPDX-License-Identifier: Apache-2.0
# RandomForest: the core's forest member (kind 0 classifier, 1 regressor),
# host CPU. The hyperparameter words start from the library's own constructor
# defaults (mojolearn_member_defaults: the Python classes' defaults); only the
# settings given here are written over them. Names and defaults as the Python
# RandomForestClassifier / RandomForestRegressor: n_estimators = 100,
# min_samples_split = 2, min_samples_leaf = 1, bootstrap = TRUE; criterion,
# max_features, max_depth and random_state left NULL keep the library's
# default ("gini" / "squared_error", "sqrt" / 1.0, unlimited, seed 0: the
# library's reading of Python's random_state=None).
# Not in this slice: the other settings of the Python classes (class_weight,
# oob_score, max_samples, ccp_alpha, n_bins, ...: the library's defaults hold),
# feature importances, predict_proba.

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
  if (!is.null(max_features)) {
    if (is.character(max_features)) {
      .check_choice(max_features, "max_features", c("sqrt", "log2"))
    } else if (!(is.numeric(max_features) && length(max_features) == 1L && is.finite(max_features) &&
                 max_features > 0)) {
      stop("max_features must be 'sqrt', 'log2', a fraction in (0, 1] or a whole count >= 1", call. = FALSE)
    }
  }
  # Hyperparameter ranges are checked here: the library does not check them
  # (capi/README.md "Admission": the Python constructors' validation is missing on the C path).
  params <- list(type = type,
                 n_estimators = .check_count(n_estimators, "n_estimators"),
                 criterion = if (is.null(criterion)) NULL else .check_choice(criterion, "criterion", .forest_criteria[[type]]),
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
    # Labels to codes is the adapter's (the C API takes codes 0 .. classes-1).
    # The class count and the row count are the library's to refuse.
    if (is.numeric(y) && any(y != round(y), na.rm = TRUE)) {
      stop("y of a classifier must be a factor, character or whole-number vector", call. = FALSE)
    }
    f <- if (is.factor(y)) droplevels(y) else factor(y)
    if (anyNA(f)) stop("y has NA labels: a label must be a class", call. = FALSE)
    levels <- levels(f)
    y_codes <- as.integer(f) - 1L      # int32 codes 0 .. classes-1
  } else {
    y_codes <- .check_vector(y, "y")
  }
  if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, "sample_weight")
  mf <- p$max_features
  # As scikit-learn: an integer is a count, a double in (0, 1] a fraction of
  # the features. R writes 3 for 3L, so a whole double above 1 is a count too.
  mf_form <- if (is.null(mf)) {
    NULL
  } else if (is.character(mf)) {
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
                       p$n_estimators, p$criterion, p$max_depth,
                       p$min_samples_split, p$min_samples_leaf,
                       mf_form, if (is.numeric(mf)) as.double(mf) else 0,
                       p$bootstrap, p$random_state)
  model$classes <- levels
  .fitted(model, X)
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
