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

test_that("the forest from the library's defaults matches the C smoke test's case", {
  # capi_smoke.c forest_case: 20 rows split by x0 >= 10, 10 trees, the library's other defaults
  x <- cbind(0:19, ((0:19) * 7) %% 5)
  y <- factor(ifelse(0:19 >= 10, "b", "a"))
  m <- fit(random_forest("classifier", n_estimators = 10), x, y)
  expect_equal(as.character(predict(m, rbind(c(1, 2), c(18, 2)))), c("a", "b"))
  expect_output(print(m), "fitted on 20 rows x 2 features.*2 classes")
  expect_error(predict(m, cbind(x, 0)[1, , drop = FALSE]), "X has 3 features, but RandomForest(Classifier)? is expecting 2 features")
})

test_that("RandomForest argument checks", {
  # criterion is checked by the constructor (as Python's), max_features at fit after the data (as Python's)
  expect_error(random_forest("classifier", criterion = "squared_error"),
               "criterion='squared_error' is not a classifier criterion here", fixed = TRUE)
  expect_error(fit(random_forest(max_features = "all"), smoke_kmeans_x(), rep(c("a", "b"), each = 6L)),
               "max_features='all' is not a recognised form", fixed = TRUE)
  # the class count is the library's to refuse (core/forest_member_run.mojo)
  expect_error(fit(random_forest(), smoke_kmeans_x(), rep(1, 12L)), "y has fewer than 2 classes")
  # a NaN in X: the library's admission, in the Python door's words
  x <- smoke_kmeans_x(); x[1, 1] <- NaN
  expect_error(fit(random_forest("regressor"), x, rep(1, 12L)), "Input X contains NaN or infinity")
})
