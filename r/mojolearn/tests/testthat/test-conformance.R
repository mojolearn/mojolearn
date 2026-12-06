# SPDX-License-Identifier: Apache-2.0
# Replays the language-neutral conformance cases (capi/tests/conformance.json, as R data in
# helper-conformance_generated.R): every estimator constructs with its defaults, and one invalid value per estimator
# is refused with the core's exact text at the stage Python refuses it (construct: the constructor; else: fit).

test_that("the conformance cases are of the package's schema", {
  expect_identical(conformance_cases$schema_hash, mojolearn:::.ml_schema_hash)
})

test_that("every estimator constructs with its defaults and refuses as the core does", {
  fx <- conformance_cases$fixture
  X <- matrix(fx$x, nrow = fx$rows, ncol = fx$cols, byrow = TRUE)
  for (case in conformance_cases$cases) {
    est <- case$estimator
    expect_s3_class(mojolearn:::.ml_model(est, list()), "mojolearn_model")
    params <- stats::setNames(list(case$value), case$param)
    if (identical(case$stage, "construct")) {
      expect_error(mojolearn:::.ml_model(est, params), case$text, fixed = TRUE)
    } else {
      model <- mojolearn:::.ml_model(est, params)
      inputs <- .Call(mojolearn:::C_ml_method, est, "fit")[[3L]]
      y <- if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y_codes"]])) {
        factor(fx$y_codes)
      } else if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y"]])) {
        fx$y
      } else {
        NULL
      }
      expect_error(fit(model, X, y), case$text, fixed = TRUE)
    }
  }
})

test_that("a keyword-only parameter is never filled positionally; a misspelled name is the core's refusal", {
  # Python's StandardScaler(*, copy, with_mean, ...) / Ridge(alpha, *, solver, ...): R takes the keyword-only ones
  # after `...` (the manifest's keyword_only mark), so standard_scaler(FALSE) is refused instead of setting copy
  expect_error(standard_scaler(FALSE), "standard_scaler() takes 0 positional arguments", fixed = TRUE)
  expect_error(ridge(1, FALSE), "ridge() takes 1 positional argument;", fixed = TRUE)
  expect_error(standard_scaler(with_maen = FALSE),
               "TypeError: StandardScaler.__init__() got an unexpected keyword argument 'with_maen'", fixed = TRUE)
  expect_s3_class(ridge(2, fit_intercept = FALSE), "mojolearn_model")
})

test_that("the ABI 6 cases: an unknown fit keyword, numeric labels in the core, a target axis", {
  # every adapter replays these (capi/tests/conformance.json; lane CORE-ADMIT)
  fx <- conformance_cases$fixture
  X <- matrix(fx$x, nrow = fx$rows, ncol = fx$cols, byrow = TRUE)
  for (case in conformance_cases$cases) {
    est <- case$estimator
    inputs <- .Call(mojolearn:::C_ml_method, est, "fit")[[3L]]
    y <- if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y_codes"]])) {
      factor(fx$y_codes)
    } else if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y"]])) {
      fx$y
    } else {
      NULL
    }
    model <- mojolearn:::.ml_model(est, list())
    expect_error(fit(model, X, y, bogus = TRUE), case$unknown_keyword, fixed = TRUE)
    if (isTRUE(case$labels)) {
      # numeric labels: the core encodes them, predicts them back as numbers and keeps classes_
      labels <- fx$y_codes * 10
      fitted <- fit(model, X, labels)
      expect_equal(attribute(fitted, "classes_"), c(0, 10))
      p <- predict(fitted, X)
      expect_type(p, "double")
      expect_true(all(p %in% c(0, 10)))
      expect_equal(score(fitted, X, labels), mean(p == labels))
    }
    if (case$targets > 0L) {
      Y <- cbind(fx$y, 2 * fx$y)
      fitted <- fit(model, X, Y)
      p <- predict(fitted, X)
      expect_equal(dim(p), c(fx$rows, 2L))
      expect_length(attribute(fitted, "intercept_"), 2L)
    }
  }
})

test_that("a forest fit keyword serves feature_importances_; float64 weights reach the core", {
  x <- smoke_kmeans_x()
  y <- factor(rep(c("low", "high"), each = 6L))
  m <- fit(random_forest("classifier", n_estimators = 5L, random_state = 1L), x, y, feature_importances = TRUE)
  imp <- attribute(m, "feature_importances_")
  expect_length(imp, ncol(x))
  expect_equal(sum(imp), 1, tolerance = 1e-4)
  expect_error(attribute(fit(random_forest("classifier", n_estimators = 5L), x, y), "feature_importances_"))
  w <- rep(c(1, 2, 3), 4L)
  m1 <- fit(random_forest("regressor", n_estimators = 5L, random_state = 1L), x, seq_len(12), sample_weight = w)
  m2 <- fit(random_forest("regressor", n_estimators = 5L, random_state = 1L), x, seq_len(12),
            sample_weight = as.integer(w))
  expect_identical(predict(m1, x), predict(m2, x))
})

test_that("KMeans accepts tol = Inf, as scikit-learn and the core do", {
  # the pre-ADAPTER-GEN R check refused it (audit-o1); the core takes tol >= 0, Inf included, and refuses a negative or NaN
  # tol (cluster/impl/kmeans_params.mojo `kmeans_validate_params`); Inf stops after the first iteration (the shift
  # threshold is +Inf on the host and the device, `kmeans_shift_threshold`), as scikit-learn's tol = Inf does
  expect_s3_class(fit(k_means(n_clusters = 2L, tol = Inf, random_state = 7L), smoke_kmeans_x()), "mojolearn_model")
})
