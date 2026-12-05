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

test_that("linear wrong column count at predict gives the core's message", {
  X <- cbind(c(1, 2, 3, 4), c(2, 1, 5, 3), c(0, 1, 0, 1))
  m <- fit(linear_regression(), X, c(1, 2, 3, 5))
  # glm/linear_member.mojo: "X has 2 features, but LinearRegression is expecting 3 features as input."
  expect_error(predict(m, X[, 1:2]), "X has 2 features, but LinearRegression is expecting 3 features")
})

test_that("linear argument checks", {
  expect_error(ridge(alpha = -1), "alpha must be one finite number >= 0")
  X <- cbind(1:4, c(2, 1, 5, 3))
  expect_error(fit(linear_regression(), X, 1:3), "y has length 3; X has 4 rows")
  expect_error(fit(linear_regression(), X, letters[1:4]), "y must be a numeric vector")
})
