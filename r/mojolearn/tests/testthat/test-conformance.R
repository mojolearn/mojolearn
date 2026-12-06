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
