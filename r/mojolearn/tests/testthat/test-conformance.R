# SPDX-License-Identifier: Apache-2.0
# Replays the language-neutral conformance cases (src/capi/tests/conformance.cases, the one case file every language
# reads, MOJOLEARN_CASES to name another; read by helper-conformance_cases.R): every estimator constructs with its
# defaults, and one invalid value per estimator is refused with the core's exact text at the stage Python refuses it
# (construct: the constructor; else: fit).

test_that("the case file is read whole: every record, the counts as its header states", {
  expect_false(is.null(mlc_file), info = sprintf("no case file at '%s' (set MOJOLEARN_CASES)", mlc_path))
  for (k in c("F", "E", "S", "V", "X", "M")) {
    cat(sprintf("cases %s %d\n", k, length(mlc_file$records[[k]])))
    expect_identical(length(mlc_file$records[[k]]), mlc_file$counts[[k]])
  }
  cat(sprintf("skipped %d\n", mlc_skipped))
  expect_identical(length(conformance_cases$cases) + length(conformance_cases$skipped), length(mlc_file$records$E))
})

test_that("the conformance cases are of the package's schema", {
  expect_identical(conformance_cases$schema_hash, mojolearn:::.ml_schema_hash)
})

# The fixture of a case (spec C29: "shared", or "counts" for the count-data estimators; capi/tests/conformance.cases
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

# The case's fit data as its fit takes it (ABI 10, W1C-GEN section 3 (6); capi/tests/capi_smoke.c case_fit_of):
# y = the labels (a classifier's, a label transformer's), the targets, or none; X = the fixture's matrix, NULL for a
# fit without X ("y_only": the labels or the series alone), a column of ones for "label_counts" (each row's label
# count), or the fixture as rows x steps x 1 for a fit of rank-3 X (MOJOLEARN_INPUT_X3: one feature a step).
case_xy <- function(case, fx) {
  inputs <- .Call(mojolearn:::C_ml_method, case$estimator, "fit")[[3L]]
  bit <- function(name) mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[[name]])
  y <- if (bit("y_codes")) case_labels(fx) else if (bit("y")) fx$y else NULL
  X <- case_x(fx)
  # (lane r8-jrlo, round 8: an OPTIONAL X, "X:F32[n,d]?", sets NO_X beside X (IPWEstimator, the AFT fitters'
  # covariates, the recurrent classifiers): the C runner keeps the fixture's X there and drops it only for a fit with
  # no X input at all (capi_smoke.c case_fit_of); dropping it on NO_X alone made IPWEstimator's fit refuse "X is
  # required when p is not given")
  # (wave 17, box job cpc1-0092: a fit of NO data input at all, VAR's, its endog the constructor's, is given no X either,
  # as testsets.jl `no_x_at_all` and capi_smoke.c case_fit_call pass none; the fixture's X went and the core refused it,
  # "VAR.fit() takes no data", 2 errors)
  if (identical(case$fit_form, "y_only") || (bit("no_x") && !bit("X"))) X <- NULL
  # (w12-audit: a forecaster's series y ("y:F32[s,o]") goes as the fixture's vector, as a user passes it: the core
  # takes a rank-1 y as ONE series, 1 x n (core/member_state_ops.mojo `member_state_y_series`); wave 10's reshape
  # here is reverted)
  # (wave 64, box job cpc1-0006, test-conformance.R:168 / :204 / :283 MultiLabelBinarizer: "y is given as its samples'
  # label sets (an array list): give no X and no y beside it"): the C form of "label_counts" (X each row's label count,
  # ones; y the labels back to back) is R's label sets, ONE list of each sample's labels and no X, as Python's
  # MultiLabelBinarizer.fit(y) takes them (python_capi/tests/test_conformance.py `python_inputs`), the MATLAB runner
  # (run_tests.m, num2cell) and the Julia runner (testsets.jl `label_sets`) cut them, and the member cases
  # p3prep_multilabel / lack_b2_mlb pass them (each set a block entry keyed y, R/model.R `.ml_call_rich`). Was: a
  # column of ones as X beside the labels as y, which the core refuses
  if (identical(case$fit_form, "label_counts")) {
    X <- NULL
    y <- as.list(y)  # one label a sample (the fixture's codes): each sample's set is its one label
  }
  # (wave 2, as capi_smoke.c case_fit_of's FIT_EPOCHS: an epochs x channels x times fit that takes each epoch's
  # covariance (SPoC) reads the fixture as n epochs of ONE channel x cols samples; the generic n x cols x 1 gave every
  # epoch one sample and the core refused B as not positive definite, 2 R failures)
  if (!is.null(X) && bit("x3")) {
    X <- if (identical(case$fit_form, "epochs")) array(X, dim = c(nrow(X), 1L, ncol(X)))
         else array(X, dim = c(nrow(X), ncol(X), 1L))
  }
  # lane SFIX-CORE's conformance fit forms (capi/tests/capi_smoke.c case_fit_of; lane audit-w2-gen): "y_column" no X,
  # y the fixture's float y, rows x 1 (KaplanMeierFitter's durations); "y_pairs" the fixture's X, y rows x 2 (each
  # row's class code, its float y: RandomSurvivalForest's (event, time))
  if (identical(case$fit_form, "y_column")) {
    X <- NULL
    y <- matrix(as.double(fx$y), ncol = 1L)
  } else if (identical(case$fit_form, "y_pairs")) {
    y <- cbind(as.double(fx$y_codes), as.double(fx$y))
  }
  list(X = X, y = y)
}

# The X-less PARTIAL_FIT method a case's fit needs first (the case's before_fit: the entry's `before_fit_method`,
# AutoARIMA's "search"), by its name; NULL when the case names none. (Lane last-g2: was a scan of the offered methods
# for the core's op MOJOLEARN_OP_PARTIAL_FIT and the no-X input bit.)
case_before_method <- function(case) {
  if (is.null(case$before_fit)) return(NULL)
  if (!(case$before_fit %in% names(mojolearn:::.ml_estimators[[case$estimator]]$methods))) {
    stop(sprintf("%s: its case runs %s first, and R does not offer it", case$estimator, case$before_fit))
  }
  case$before_fit
}

# EVERY FIT OF A CASE (capi/tests/capi_smoke.c case_fit_call; lane audit-w2-gen: the replay passed neither): first the
# case's X-less partial fit when it names one (before_fit, on the model's own state), then the fit with the case's
# fit keywords (fit_keywords: OrderedRMSE's permutation, NonlinearMixedEffects' AMT, the survival models'
# event_observed) and `...` (the replay's own keyword, `bogus`).
case_fit <- function(case, model, X, y, ...) {
  before <- case_before_method(case)
  if (!is.null(before)) model <- mojolearn:::.ml_fit(model, before, NULL, NULL, NULL, .partial = TRUE)$model
  fitted <- do.call(fit, c(list(model, X, y), case$fit_keywords, list(...)))
  # (wave 27, box job cpc1-0097, test-conformance.R:153 and :269: a fit whose manifest entry has a result_object, STL's
  # fit returning Python's DecomposeResult, returns that result (R/model.R `.ml_fitted`), its fitted model as the
  # attribute "model"; the replay reads the MODEL, so it takes that attribute, which must be a fitted model)
  if (inherits(fitted, "mojolearn_result")) {
    model <- attr(fitted, "model")
    if (!inherits(model, "mojolearn_model")) {
      stop(sprintf("%s: its fit returned a %s whose attribute 'model' is a %s, not the fitted model", case$estimator,
                   class(fitted)[1L], paste(class(model), collapse = "/")))
    }
    return(model)
  }
  fitted
}

# A fit and the warnings it raised (the core's notices, as R/model.R `.ml_warn_notices` raises them), collected
# instead of left to testthat: a case whose fixture is small for its defaults warns as Python does (Nystroem's
# n_components > n_samples), and two fits of one case must warn alike.
fit_noting <- function(case, model, X, y) {
  notes <- character(0)
  fitted <- withCallingHandlers(case_fit(case, model, X, y), warning = function(w) {
    notes <<- c(notes, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(model = fitted, notes = notes)
}

# ABI 10: an estimator whose kernels exist on a GPU column only (the case's gpu_only: IVFIndex) on a CPU library
on_cpu_only <- function(case) isTRUE(case$gpu_only) && identical(mojolearn_column()$device, "cpu")

mlc_conf_test("every estimator constructs with its defaults and refuses as the core does", {
  for (case in conformance_cases$cases) {
    mlc_conf_at(paste("E", case$estimator))  # (the one comparable unit, helper-conformance_cases.R)
    fx <- case_fixture(case)
    est <- case$estimator
    expect_s3_class(mojolearn:::.ml_model(est, case_params(case)), "mojolearn_model")
    if (on_cpu_only(case)) next  # its own test below
    # a served estimator with no refusal the generic case can state (skip kind no_refusal): its other cases replay
    if (is.null(case$param)) next
    params <- case_params(case, stats::setNames(list(case$value), case$param))
    if (identical(case$stage, "construct")) {
      expect_error(mojolearn:::.ml_model(est, params), case$text, fixed = TRUE)
    } else {
      model <- mojolearn:::.ml_model(est, params)
      d <- case_xy(case, fx)
      expect_error(case_fit(case, model, d$X, d$y), case$text, fixed = TRUE)
    }
  }
})

mlc_conf_test("ABI 10: an estimator with GPU kernels only constructs on a CPU library and its fit is refused", {
  # capi/tests/capi_smoke.c case_gpu_only_here (audit-p3-m-nbr SHARED NEED 3): the fit refused in Python's words
  cases <- Filter(on_cpu_only, conformance_cases$cases)
  if (length(cases) == 0L) skip("no gpu_only case, or this library is a GPU column")
  for (case in cases) {
    mlc_conf_at(paste("E", case$estimator))
    d <- case_xy(case, case_fixture(case))
    expect_error(case_fit(case, mojolearn:::.ml_model(case$estimator, case_params(case)), d$X, d$y), "needs a GPU",
                 fixed = TRUE)
  }
})

mlc_conf_test("ABI 10: the fit forms of the cases (y alone, label counts, rank-3 X) reach the core as their fits take them", {
  # the deciding replay of case_xy: every such case fits with its construct values (lane A3-R)
  seen <- 0L
  for (case in conformance_cases$cases) {
    mlc_conf_at(paste("E", case$estimator))
    if (on_cpu_only(case)) next
    inputs <- .Call(mojolearn:::C_ml_method, case$estimator, "fit")[[3L]]
    special <- !identical(case$fit_form, "xy") || mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["x3"]]) ||
      mojolearn:::.ml_bit(inputs, mojolearn:::.ml_inputs[["no_x"]])
    if (!special) next
    seen <- seen + 1L
    d <- case_xy(case, case_fixture(case))
    expect_s3_class(fit_noting(case, mojolearn:::.ml_model(case$estimator, case_params(case)), d$X, d$y)$model,
                    "mojolearn_model")
  }
  if (seen == 0L) skip("no case of another fit form in this schema")
})

test_that("an estimator the C path does not serve yet is refused by name at construction (spec C27, C31)", {
  # conformance.cases "skip": c_pending (the core's words for the estimator) or unrouted (its family has no route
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

mlc_conf_test("the ABI 6 cases: an unknown fit keyword, numeric labels in the core, a target axis", {
  # every adapter replays these (capi/tests/conformance.cases; lane CORE-ADMIT)
  for (case in conformance_cases$cases) {
    mlc_conf_at(paste("E", case$estimator))
    fx <- case_fixture(case)
    est <- case$estimator
    if (on_cpu_only(case)) next
    d <- case_xy(case, fx)
    X <- d$X
    y <- d$y
    model <- mojolearn:::.ml_model(est, case_params(case))
    expect_error(case_fit(case, model, X, y, bogus = TRUE), case$unknown_keyword, fixed = TRUE)
    if (isTRUE(case$labels) && !is.null(X) && length(dim(X)) == 2L) {
      # numeric labels: the core encodes them, predicts them back as numbers and keeps classes_
      labels <- fx$y_codes * 10
      fitted <- case_fit(case, model, X, labels)
      # (the core's container where its schema declares one, decided 2026-12-09: GaussianProcessClassifier's and
      # ExtraTreesClassifier's classes_ are "container": "list", an R list of the labels; lane r8-jrlo: compared as a
      # vector, those two failed)
      expect_equal(unlist(attribute(fitted, "classes_")), c(0, 10))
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
    if (case$targets > 0L && !is.null(X) && length(dim(X)) == 2L) {
      Y <- cbind(fx$y, 2 * fx$y)
      fitted <- case_fit(case, model, X, Y)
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

mlc_conf_test("the ABI 7 cases: the library's column, device and numeric_mode by its rule, the fitted digest", {
  # every adapter replays these (capi/tests/conformance.cases `column_cases`; lane CAPI-DEVICES)
  col <- mojolearn_column()
  expect_true(col$device %in% c("cpu", "gpu"))
  expect_true(col$numeric_mode %in% c("identical", "fast"))
  for (case in conformance_cases$cases) {
    mlc_conf_at(paste("E", case$estimator))
    fx <- case_fixture(case)
    est <- case$estimator
    if (on_cpu_only(case)) next
    d <- case_xy(case, fx)
    X <- d$X
    y <- d$y
    if (isTRUE(case$digest) && identical(col$numeric_mode, "fast")) {
      # a fast library's model has no digest, in digest_'s words (fast promises no identical bits)
      expect_error(fitted_digest(fit_noting(case, mojolearn:::.ml_model(est, case_params(case)), X, y)$model),
                   "digest_ exists in identical mode only", fixed = TRUE)
    } else if (isTRUE(case$digest)) {
      # the fit's warnings (round two: Nystroem's n_components > n_samples on this fixture, the core's notice) are
      # collected, and the two fits must raise the same ones (lane A3-R: they were testthat WARNs)
      fa <- fit_noting(case, mojolearn:::.ml_model(est, case_params(case)), X, y)
      fb <- fit_noting(case, mojolearn:::.ml_model(est, case_params(case)), X, y)
      expect_identical(fa$notes, fb$notes)
      a <- fitted_digest(fa$model)
      b <- fitted_digest(fb$model)
      expect_match(a, "^[0-9a-f]{64}$")
      expect_identical(a, b)  # the digest is a function of the fit (one column; the columns: the release's verify)
      # ABI 10 (lane M-DIGEST): the training digest, of the same form and a function of the fit too
      ta <- training_digest(fa$model)
      expect_match(ta, "^[0-9a-f]{64}$")
      expect_identical(ta, training_digest(fb$model))
    }
    if (!is.null(case$device)) {
      own <- case_params(case, stats::setNames(list(col$device), case$device$param))
      expect_s3_class(mojolearn:::.ml_model(est, own), "mojolearn_model")
      other <- if (identical(col$device, "cpu")) "gpu" else "cpu"
      text <- if (identical(col$device, "cpu")) case$device$on_cpu else case$device$on_gpu
      bad <- case_params(case, stats::setNames(list(other), case$device$param))
      if (!identical(col$device, "cpu") && isTRUE(case$device$on_gpu_served)) {
        # device='cpu' on a GPU library is SERVED (core/column_forward.mojo: the CPU column's library beside it
        # answers): the model is made, and fitted where the device is read at the fit
        made <- mojolearn:::.ml_model(est, bad)
        expect_s3_class(made, "mojolearn_model")
        if (!identical(case$device$stage, "construct")) {
          expect_s3_class(case_fit(case, made, X, y), "mojolearn_model")
        }
      } else if (identical(case$device$stage, "construct")) {
        expect_error(mojolearn:::.ml_model(est, bad), text, fixed = TRUE)
      } else {
        expect_error(case_fit(case, mojolearn:::.ml_model(est, bad), X, y), text, fixed = TRUE)
      }
    }
    if (!is.null(case$mode)) {
      other <- if (identical(col$numeric_mode, "fast")) "identical" else "fast"
      params <- case_params(case, stats::setNames(list(other), case$mode$param))
      if (identical(col$numeric_mode, "fast")) {
        expect_error(case_fit(case, mojolearn:::.ml_model(est, params), X, y), case$mode$on_fast, fixed = TRUE)
      } else {
        # an identical library answers `fast` with its identical kernels, on every platform: the fit runs
        if (identical(est, "Nystroem")) {
          # the fixture has fewer rows than Nystroem's default n_components (100): the core keeps scikit-learn's
          # UserWarning for the fit (core/member_notice_text.mojo MEMBER_NOTICE_NYSTROEM_COMPONENTS) and R raises it
          expect_warning(fitted <- case_fit(case, mojolearn:::.ml_model(est, params), X, y),
                         "n_components > n_samples. This is not possible.", fixed = TRUE)
          expect_s3_class(fitted, "mojolearn_model")
        } else {
          expect_s3_class(case_fit(case, mojolearn:::.ml_model(est, params), X, y), "mojolearn_model")
        }
      }
    }
  }
})

# lane adapter-split-key: a fit on rows x outputs labels answers a split method (split_by_attribute) as a list of one
# (n, k_j) matrix per output, k_j the core's counts; one output answers the whole (n, k) matrix
mlc_conf_test("a split method answers one matrix per output", {
  for (k in seq_along(conformance_cases$split_cases)) {
    case <- conformance_cases$split_cases[[k]]
    mlc_conf_at(sprintf("S %d %s.%s", k, case$estimator, case$method))
    X <- matrix(case$x, nrow = case$rows, ncol = case$cols, byrow = TRUE)
    Y <- matrix(case$y, nrow = case$rows, ncol = case$outputs, byrow = TRUE)
    make <- getExportedValue("mojolearn", case$fn)
    call <- getExportedValue("mojolearn", case$method)
    args <- list()
    if (!is.null(case$nested_param)) {
      # lane fault-arms (2026-12-09): a META made from a nested base (multi_output_classifier(estimator = ...)): the
      # base made with its defaults and handed over (the core clones it at construction)
      args[[case$nested_param]] <- getExportedValue("mojolearn", case$nested_fn)()
    }
    parts <- call(mojolearn::fit(do.call(make, args), X, Y), X)
    expect_true(is.list(parts) && !is.matrix(parts))
    expect_identical(length(parts), as.integer(case$outputs))
    expect_identical(lapply(parts, dim), lapply(case$counts, function(k) c(case$rows, k)))
    if (isFALSE(case$whole)) next  # a META fits a 2-D label matrix only: no one-output answer to compare
    whole <- call(mojolearn::fit(make(), X, Y[, 1]), X)
    expect_true(is.matrix(whole))
    expect_identical(dim(whole), c(case$rows, case$counts[[1]]))
  }
})
