# SPDX-License-Identifier: Apache-2.0
test_that("StandardScaler matches the smoke test's oracle (core_member_smoke.mojo scaler_case)", {
  x <- smoke_scaler_x()
  m <- fit(standard_scaler(), x)
  got <- transform(m, x)
  want <- scaler_oracle(x)
  expect_equal(dim(got), c(8L, 3L))
  # the core computes in float32: the smoke test's tolerance, 1e-5 + 1e-5 * |want|
  expect_true(all(abs(got - want) <= 1e-5 + 1e-5 * abs(want)))
  expect_equal(predict(m, x), got)
})

test_that("with_mean = FALSE, with_std = FALSE leave the data as it was", {
  x <- smoke_scaler_x()   # dyadic values: exact in float32
  m <- fit(standard_scaler(with_mean = FALSE, with_std = FALSE), x)
  expect_equal(transform(m, x), x)
})

test_that("column-major R data reaches the core as the right rows (non-symmetric X)", {
  # A transposition bug at the boundary would mix the columns: column 2 is
  # not a multiple of column 1, and the matrix is not square.
  x <- cbind(c(0, 1, 2, 3, 4), c(5, -1, 7, 0, 2))
  m <- fit(standard_scaler(), x)
  got <- transform(m, x)
  want <- scaler_oracle(x)
  expect_true(all(abs(got - want) <= 1e-5 + 1e-5 * abs(want)))
  # with_std = FALSE: the centered values, to float32 precision (the core computes in float32)
  m2 <- fit(standard_scaler(with_std = FALSE), x)
  expect_equal(transform(m2, x), sweep(x, 2L, colMeans(x)), tolerance = 1e-6)
  # an integer matrix is taken (converted in the same boundary copy)
  xi <- matrix(as.integer(x), nrow(x))
  expect_equal(transform(fit(standard_scaler(), xi), xi), got)
})

test_that("a data frame of numeric columns is taken; dimnames are kept", {
  df <- data.frame(a = c(1, 2, 3, 4), b = c(2, 0, 2, 8))
  m <- fit(standard_scaler(), df)
  out <- transform(m, df)
  expect_equal(colnames(out), c("a", "b"))
})

test_that("argument checks speak plainly", {
  expect_error(standard_scaler(with_mean = NA), "with_mean is NA")
  # a value of the wrong kind: the core's words, at fit (Python's StandardScaler checks its bools at fit)
  expect_error(fit(standard_scaler(with_mean = 1L), smoke_scaler_x()), "copy, with_mean and with_std must be bools",
               fixed = TRUE)
  expect_error(fit(standard_scaler(), letters), "numeric matrix")
  # (lane w51-adapters, job 0105: R's own vector refusal is gone (thin4-g2: a vector X goes rank 1, the core refuses
  # it in its words for a method that takes none); the core's words, as Python's 1-D X. Job 0105 reached the call's
  # argument check instead ("x: negative shape (3, -1)"): wave51-cross.md A1, the core's, fixed by lane w52-core. The
  # words are the core's admission's (core/admission_array.mojo `admission_rank_text`), not scikit-learn's own text)
  expect_error(fit(standard_scaler(), c(1, 2, 3)), "Expected a 2D array for X, got a 1D array instead", fixed = TRUE)
  # a text column is refused naming it. (Lane w56-r, run 2 test-standard_scaler.R:54 ERROR: since lane forms-c a data
  # frame with a text column is THE TABLE X, which the core refuses for an estimator that takes numbers, naming the
  # column by its position, in its words; R's own "column 'b' is character" check is gone from `.check_x`)
  expect_error(fit(standard_scaler(), data.frame(a = 1:3, b = letters[1:3])),
               "X column 1 holds text, Python cells or categories", fixed = TRUE)
  expect_error(transform(standard_scaler(), smoke_scaler_x()), "not fitted")
})

test_that("the wrong column count at transform gives the core's message", {
  m <- fit(standard_scaler(), smoke_scaler_x())
  # core/scaler_member.mojo: "<estimator> input feature count differs from fit"
  expect_error(transform(m, smoke_scaler_x()[, 1:2]), "feature count differs from fit")
})

test_that("a StandardScaler saved and restored transforms the same", {
  x <- smoke_scaler_x()
  m <- fit(standard_scaler(), x)
  back <- mojolearn_restore_state(mojolearn_save_state(m))
  expect_identical(transform(back, x), transform(m, x))
  expect_output(print(mojolearn_save_state(m)), "saved StandardScaler state")
})

test_that("the scalers take NaN as data (the library's admission lets it through)", {
  x <- smoke_scaler_x()
  m <- fit(standard_scaler(), x)
  x[2, 1] <- NaN
  out <- transform(m, x)
  expect_true(is.nan(out[2, 1]))
  expect_false(anyNA(out[-2, ]))
})

test_that("print names the estimator and its fitted shape", {
  expect_output(print(standard_scaler()), "StandardScaler.*not fitted")
  expect_output(print(fit(standard_scaler(), smoke_scaler_x())), "fitted on 8 rows x 3 features")
})
