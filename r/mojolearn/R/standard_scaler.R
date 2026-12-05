# SPDX-License-Identifier: Apache-2.0
# StandardScaler: the core's scaler member (kind 0), host CPU.
# Names and defaults as the Python class (with_mean = TRUE, with_std = TRUE);
# `copy`, `numeric_mode` and `device` are not part of this slice.

#' Standardize features: (x - mean) / std (population std)
#'
#' @param with_mean center each column (default TRUE)
#' @param with_std scale each column to unit variance (default TRUE)
#' @return an unfitted model; `fit(model, X)` returns the fitted one.
standard_scaler <- function(with_mean = TRUE, with_std = TRUE) {
  .new_model("StandardScaler", "mojolearn_standard_scaler",
             list(with_mean = .check_flag(with_mean, "with_mean"),
                  with_std = .check_flag(with_std, "with_std")))
}

fit.mojolearn_standard_scaler <- function(model, X, ...) {
  X <- .check_x(X)
  p <- model$params
  model$state <- .Call(C_ml_scaler_fit, X, p$with_mean, p$with_std)
  model$n_samples_fit <- nrow(X)
  model$n_features_in <- ncol(X)
  model$fitted_shape <- sprintf("transform: n x %d", ncol(X))
  model
}

transform.mojolearn_standard_scaler <- function(`_data`, X, ...) {
  model <- `_data`
  X <- .check_x(X)
  out <- .Call(C_ml_transform, .state(model), X)
  dimnames(out) <- dimnames(X)
  out
}

predict.mojolearn_standard_scaler <- function(object, newdata, ...) {
  transform(object, newdata)
}
