# SPDX-License-Identifier: Apache-2.0
# LinearRegression and Ridge: the core's linear member (kind 0 OLS, 1 Ridge),
# host CPU, one target. Names and defaults as the Python classes:
# LinearRegression(fit_intercept = TRUE); Ridge(alpha = 1.0, fit_intercept = TRUE).
# Not in this slice: Ridge's solver / normalize, a 2-D y, numeric_mode, device.

linear_regression <- function(fit_intercept = TRUE) {
  .new_model("LinearRegression", c("mojolearn_linear_regression", "mojolearn_linear"),
             list(fit_intercept = .check_flag(fit_intercept, "fit_intercept")))
}

ridge <- function(alpha = 1.0, fit_intercept = TRUE) {
  .new_model("Ridge", c("mojolearn_ridge", "mojolearn_linear"),
             list(alpha = .check_number(alpha, "alpha", 0),
                  fit_intercept = .check_flag(fit_intercept, "fit_intercept")))
}

fit.mojolearn_linear <- function(model, X, y, sample_weight = NULL, ...) {
  X <- .check_x(X)
  y <- .check_vector(y, nrow(X), "y")
  if (!is.null(sample_weight)) sample_weight <- .check_vector(sample_weight, nrow(X), "sample_weight")
  kind <- if (inherits(model, "mojolearn_ridge")) 1L else 0L
  alpha <- if (kind == 1L) model$params$alpha else 0
  model$state <- .Call(C_ml_linear_fit, X, y, sample_weight, kind,
                       model$params$fit_intercept, alpha)
  model$n_samples_fit <- nrow(X)
  model$n_features_in <- ncol(X)
  model$feature_names <- colnames(X)
  model$fitted_shape <- sprintf("coef: %d, intercept: 1", ncol(X))
  model
}

predict.mojolearn_linear <- function(object, newdata, ...) {
  X <- .check_x(newdata, "newdata")
  out <- as.vector(.Call(C_ml_predict, .state(object), X))
  names(out) <- rownames(X)
  out
}

# As stats::coef for lm: "(Intercept)" first, then one per feature (named by the
# fit's column names when it had them).
coef.mojolearn_linear <- function(object, ...) {
  cf <- .Call(C_ml_linear_coef, .state(object))
  b <- cf[[1L]]
  nm <- object$feature_names
  if (is.null(nm) || length(nm) != length(b)) nm <- paste0("x", seq_along(b))
  out <- c(cf[[2L]], b)
  names(out) <- c("(Intercept)", nm)
  out
}
