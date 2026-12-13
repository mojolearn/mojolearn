# SPDX-License-Identifier: Apache-2.0
test_that("MinMaxScaler maps each column onto feature_range (a tuple value) and refuses as Python's fit does", {
  x <- smoke_scaler_x()
  m <- fit(min_max_scaler(feature_range = c(2, 3)), x)
  z <- transform(m, x)
  expect_equal(unname(apply(z, 2L, min)), rep(2, ncol(x)), tolerance = 1e-6)
  expect_equal(unname(apply(z, 2L, max)), rep(3, ncol(x)), tolerance = 1e-6)
  expect_equal(attribute(m, "data_max_"), unname(apply(x, 2L, max)), tolerance = 1e-6)
  expect_identical(attribute(m, "n_features_in_"), ncol(x))
  # the checks run at fit (Python's MinMaxScaler checks its configuration in fit), with the Python door's words
  expect_error(fit(min_max_scaler(feature_range = c(1, 1)), x),
               "feature_range must have lower < upper after Float32 conversion", fixed = TRUE)
  expect_error(fit(min_max_scaler(feature_range = c(0, 1, 2)), x),
               "feature_range must contain two numeric endpoints", fixed = TRUE)
  # (lane w51-adapters, job 0105: R's 0.5 is a vector of one, sent UNTYPED (core-forms B5), which the core reads as
  # the tuple the parameter takes: refused as one endpoint, in the core's words. Python's "must be a reusable tuple"
  # is for a Python float, a form R does not have)
  expect_error(fit(min_max_scaler(feature_range = 0.5), x),
               "feature_range must contain two numeric endpoints", fixed = TRUE)
  expect_error(fit(min_max_scaler(clip = 1L), x), "clip must be a bool", fixed = TRUE)
})
