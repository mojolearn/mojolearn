# SPDX-License-Identifier: Apache-2.0
# Replays the language-neutral conformance cases (capi/tests/conformance.json, as R data in
# helper-conformance_generated.R): every estimator constructs with its defaults, and one invalid value per estimator
# is refused with the core's exact text at the stage Python refuses it (construct: the constructor; else: fit).

test_that("the conformance cases are of the package's schema", {
  expect_identical(conformance_cases$schema_hash, mojolearn:::.ml_schema_hash)
})

# The fixture of a case (spec C29: "shared", or "counts" for the count-data estimators; capi/tests/conformance.json
# "fixtures"), and its X as a matrix.
case_fixture <- function(case) conformance_cases$fixtures[[case$fixture]]
case_x <- function(fx) matrix(fx$x, nrow = fx$rows, ncol = fx$cols, byrow = TRUE)
# a classifier's y of a case: its class codes as NUMERIC labels (the core encodes them; lane A2-R: was a factor of
# the codes, which is now text labels, whose fit has no digest_, as Python's fit on str labels has none)
case_labels <- function(fx) as.double(fx$y_codes)
# a case's construct values (spec C29 conformance_construct: the values every construct of its cases passes, e.g.
# CNNClassifier's input_shape, an MLP's random_state) with `extra` added, `extra` winning; a NULL value is kept (None)
case_params <- function(case, extra = list()) {
  params <- case$construct
  for (k in names(extra)) params[k] <- list(extra[[k]])
  params
}

test_that("every estimator constructs with its defaults and refuses as the core does", {
  for (case in conformance_cases$cases) {
    fx <- case_fixture(case)
    X <- case_x(fx)
    est <- case$estimator
    expect_s3_class(mojolearn:::.ml_model(est, case_params(case)), "mojolearn_model")
    # a served estimator with no refusal the generic case can state (skip kind no_refusal): its other cases replay
    if (is.null(case$param)) next
    params <- case_params(case, stats::setNames(list(case$value), case$param))
    if (identical(case$stage, "construct")) {
      expect_error(mojolearn:::.ml_model(est, params), case$text, fixed = TRUE)
    } else {
      model <- mojolearn:::.ml_model(est, params)
      inputs <- .Call(mojolearn:::C_ml_method, est, "fit")[[3L]]
      y <- if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y_codes"]])) {
        case_labels(fx)
      } else if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y"]])) {
        fx$y
      } else {
        NULL
      }
      expect_error(fit(model, X, y), case$text, fixed = TRUE)
    }
  }
})

test_that("an estimator the C path does not serve yet is refused by name at construction (spec C27, C31)", {
  # conformance.json "skip": c_pending (the core's words for the estimator) or unrouted (its family has no route
  # in this library): mojolearn_estimator_new_named refuses it before any parameter is read
  pending <- conformance_cases$skipped[conformance_cases$skipped %in% c("c_pending", "unrouted")]
  for (est in names(pending)) {
    expect_error(mojolearn:::.ml_model(est, list()))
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
  for (case in conformance_cases$cases) {
    fx <- case_fixture(case)
    X <- case_x(fx)
    est <- case$estimator
    inputs <- .Call(mojolearn:::C_ml_method, est, "fit")[[3L]]
    y <- if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y_codes"]])) {
      case_labels(fx)
    } else if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y"]])) {
      fx$y
    } else {
      NULL
    }
    model <- mojolearn:::.ml_model(est, case_params(case))
    expect_error(fit(model, X, y, bogus = TRUE), case$unknown_keyword, fixed = TRUE)
    if (isTRUE(case$labels)) {
      # numeric labels: the core encodes them, predicts them back as numbers and keeps classes_
      labels <- fx$y_codes * 10
      fitted <- fit(model, X, labels)
      expect_equal(attribute(fitted, "classes_"), c(0, 10))
      p <- predict(fitted, X)
      expect_type(p, "double")
      expect_true(all(p %in% c(0, 10)))
      # score where the class has one (the schema lists the Python class's methods: CNNClassifier has none, as
      # bindings/mojolearn/_cnn_classifier.py has none); elsewhere the core's AttributeError, as Python raises it
      if (mojolearn:::.ml_has(fitted, "score")) {
        expect_equal(score(fitted, X, labels), mean(p == labels))
      } else {
        expect_error(score(fitted, X, labels), paste0("AttributeError: '", est, "' object has no attribute 'score'"),
                     fixed = TRUE)
      }
    }
    if (case$targets > 0L) {
      Y <- cbind(fx$y, 2 * fx$y)
      fitted <- fit(model, X, Y)
      p <- predict(fitted, X)
      expect_equal(dim(p), c(fx$rows, 2L))
      # one intercept per target, where the estimator has an intercept_ (KernelRidge has none, as in scikit-learn)
      if ("intercept_" %in% mojolearn:::.ml_estimators[[est]]$attributes) {
        expect_length(attribute(fitted, "intercept_"), 2L)
      } else {
        expect_error(attribute(fitted, "intercept_"),
                     paste0("AttributeError: '", est, "' object has no attribute 'intercept_'"), fixed = TRUE)
      }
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

test_that("the ABI 7 cases: the library's column, device and numeric_mode by its rule, the fitted digest", {
  # every adapter replays these (capi/tests/conformance.json `column_cases`; lane CAPI-DEVICES)
  col <- mojolearn_column()
  expect_true(col$device %in% c("cpu", "gpu"))
  expect_true(col$numeric_mode %in% c("identical", "fast"))
  for (case in conformance_cases$cases) {
    fx <- case_fixture(case)
    X <- case_x(fx)
    est <- case$estimator
    inputs <- .Call(mojolearn:::C_ml_method, est, "fit")[[3L]]
    y <- if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y_codes"]])) {
      case_labels(fx)
    } else if (mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["y"]])) {
      fx$y
    } else {
      NULL
    }
    if (isTRUE(case$digest) && identical(col$numeric_mode, "fast")) {
      # a fast library's model has no digest, in digest_'s words (fast promises no identical bits)
      expect_error(fitted_digest(fit(mojolearn:::.ml_model(est, case_params(case)), X, y)),
                   "digest_ exists in identical mode only", fixed = TRUE)
    } else if (isTRUE(case$digest)) {
      a <- fitted_digest(fit(mojolearn:::.ml_model(est, case_params(case)), X, y))
      b <- fitted_digest(fit(mojolearn:::.ml_model(est, case_params(case)), X, y))
      expect_match(a, "^[0-9a-f]{64}$")
      expect_identical(a, b)  # the digest is a function of the fit (one column; the columns: the release's verify)
    }
    if (!is.null(case$device)) {
      own <- case_params(case, stats::setNames(list(col$device), case$device$param))
      expect_s3_class(mojolearn:::.ml_model(est, own), "mojolearn_model")
      other <- if (identical(col$device, "cpu")) "gpu" else "cpu"
      text <- if (identical(col$device, "cpu")) case$device$on_cpu else case$device$on_gpu
      bad <- case_params(case, stats::setNames(list(other), case$device$param))
      if (identical(case$device$stage, "construct")) {
        expect_error(mojolearn:::.ml_model(est, bad), text, fixed = TRUE)
      } else {
        expect_error(fit(mojolearn:::.ml_model(est, bad), X, y), text, fixed = TRUE)
      }
    }
    if (!is.null(case$mode)) {
      other <- if (identical(col$numeric_mode, "fast")) "identical" else "fast"
      params <- case_params(case, stats::setNames(list(other), case$mode$param))
      if (identical(col$numeric_mode, "fast")) {
        expect_error(fit(mojolearn:::.ml_model(est, params), X, y), case$mode$on_fast, fixed = TRUE)
      } else {
        # an identical library answers `fast` with its identical kernels, on every platform: the fit runs
        if (identical(est, "Nystroem")) {
          # the fixture has fewer rows than Nystroem's default n_components (100): the core keeps scikit-learn's
          # UserWarning for the fit (core/member_notice_text.mojo MEMBER_NOTICE_NYSTROEM_COMPONENTS) and R raises it
          expect_warning(fitted <- fit(mojolearn:::.ml_model(est, params), X, y),
                         "n_components > n_samples. This is not possible.", fixed = TRUE)
          expect_s3_class(fitted, "mojolearn_model")
        } else {
          expect_s3_class(fit(mojolearn:::.ml_model(est, params), X, y), "mojolearn_model")
        }
      }
    }
  }
})
