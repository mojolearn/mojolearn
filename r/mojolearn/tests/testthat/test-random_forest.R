# SPDX-License-Identifier: Apache-2.0
test_that("RandomForest classifier separates two clean groups and keeps the labels", {
  x <- smoke_kmeans_x()
  y <- factor(rep(c("low", "high"), each = 6L), levels = c("low", "high"))
  m <- fit(random_forest("classifier", n_estimators = 10, random_state = 3), x, y)
  p <- predict(m, rbind(c(9.5, 10.25, 10.0), c(0.25, -0.5, 0.0)))
  expect_s3_class(p, "factor")
  expect_equal(as.character(p), c("high", "low"))
  expect_equal(levels(p), c("low", "high"))
})

test_that("RandomForest regressor predicts a constant target exactly", {
  x <- smoke_kmeans_x()
  m <- fit(random_forest("regressor", n_estimators = 5, random_state = 3), x, rep(2.5, 12L))
  expect_equal(predict(m, x[1:3, ]), rep(2.5, 3L))
})

test_that("RandomForest argument checks", {
  expect_error(random_forest("classifier", criterion = "squared_error"), "criterion must be one of")
  expect_error(random_forest(max_features = "all"), "max_features must be one of")
  expect_error(fit(random_forest(), smoke_kmeans_x(), rep(1, 12L)), "at least two classes")
})
