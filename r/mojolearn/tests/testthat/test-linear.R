# SPDX-License-Identifier: Apache-2.0
test_that("LinearRegression solves an exact system", {
  # y = 1 + 2 x1 - 3 x2 exactly; dyadic values, exact in float32
  X <- cbind(c(1, 2, 3, 4, 0.5), c(2, 1, 5, 3, 0.25))
  y <- 1 + 2 * X[, 1] - 3 * X[, 2]
  m <- fit(linear_regression(), X, y)
  cf <- coef(m)
  expect_equal(names(cf), c("(Intercept)", "x1", "x2"))
  expect_equal(unname(cf), c(1, 2, -3), tolerance = 1e-4)
  expect_equal(predict(m, X), y, tolerance = 1e-4)
  # non-symmetric query rows: a transposition would change the answer
  q <- rbind(c(10, 0), c(0, 10))
  expect_equal(predict(m, q), c(21, -29), tolerance = 1e-4)
})

test_that("Ridge with fit_intercept = FALSE matches the closed form", {
  # X'X = 2 I, X'y = (4, 6): coef = X'y / (2 + alpha) = (1, 1.5) at alpha = 2
  X <- rbind(c(1, 0), c(0, 1), c(1, 0), c(0, 1))
  y <- c(1, 2, 3, 4)
  m <- fit(ridge(alpha = 2, fit_intercept = FALSE), X, y)
  expect_equal(unname(coef(m)), c(0, 1, 1.5), tolerance = 1e-5)
})

test_that("linear wrong column count at predict gives the library's message", {
  X <- cbind(c(0, 1, 0, 1, 2, 1), c(0, 0, 1, 1, 1, 3))
  m <- fit(linear_regression(), X, 1 + 2 * X[, 1] - 3 * X[, 2])
  # the text capi/tests/capi_smoke.c sees for the same refusal
  expect_error(predict(m, cbind(X, 1)),
               "X has 3 features, but LinearRegression is expecting 2 features as input.", fixed = TRUE)
})

test_that("the library's admission refuses NaN in X with the Python door's words", {
  X <- cbind(c(0, 1, 0, 1, 2, 1), c(0, 0, 1, 1, 1, 3))
  m <- fit(linear_regression(), X, 1 + 2 * X[, 1] - 3 * X[, 2])
  bad <- rbind(c(1, NaN), c(0, 1))
  expect_error(predict(m, bad), "Input X contains NaN or infinity (LinearRegression).", fixed = TRUE)
  # an R NA reaches the core as NaN: the same refusal, no R-side policy
  expect_error(predict(m, rbind(c(1, NA), c(0, 1))), "Input X contains NaN or infinity (LinearRegression).",
               fixed = TRUE)
  expect_error(fit(linear_regression(), rbind(X, c(NaN, 1)), c(1, 2, 3, 4, 5, 6, 7)),
               "Input X contains NaN or infinity (LinearRegression).", fixed = TRUE)
})

test_that("linear argument checks: R types here, values and lengths in the library's words", {
  X <- cbind(1:4, c(2, 1, 5, 3))
  # alpha is checked at fit, after X and y, as Python's Ridge.fit does (core/schema/linear.json stage fit_xy)
  expect_error(fit(ridge(alpha = -1), X, c(1, 2, 3, 4)), "alpha must be non-negative, got -1.0", fixed = TRUE)
  expect_error(fit(linear_regression(), X, 1:3), "X and y have different numbers of rows")
  # (lane w51-adapters, job 0105: R's own "y must be a numeric vector" check is gone, the core admits y: a text y is
  # the core's labels form, refused by a regressor in the core's words)
  expect_error(fit(linear_regression(), X, letters[1:4]), "a LinearRegression member reads y as a dense host float32 view",
               fixed = TRUE)
})

test_that("a LinearRegression saved and restored predicts the same (also through saveRDS)", {
  X <- cbind(c(0, 1, 0, 1, 2, 1), c(0, 0, 1, 1, 1, 3))
  m <- fit(linear_regression(), X, 1 + 2 * X[, 1] - 3 * X[, 2])
  q <- rbind(c(2, 2), c(3, 0))
  before <- predict(m, q)
  expect_equal(before, c(-1, 7), tolerance = 1e-4)
  saved <- mojolearn_save_state(m)
  expect_s3_class(saved, "mojolearn_saved_state")
  f <- tempfile(fileext = ".rds")
  saveRDS(saved, f)
  back <- mojolearn_restore_state(readRDS(f))
  unlink(f)
  expect_true(is_live(back))
  expect_identical(predict(back, q), before)
  expect_identical(coef(back), coef(m))
})
