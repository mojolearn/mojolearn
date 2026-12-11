# SPDX-License-Identifier: Apache-2.0
test_that("check_cv returns its caller's splitter object", {
  fresh <- model_selection$check_cv(2L)$cv
  expect_identical(model_selection$check_cv(fresh)$cv, fresh)
  invisible(gc())
  expect_identical(model_selection$check_cv(fresh)$cv, fresh)
})

test_that("1,000 models created and dropped are freed by their finalizers", {
  x <- smoke_scaler_x()
  for (k in seq_len(1000L)) {
    m <- fit(standard_scaler(), x)
  }
  rm(m)
  invisible(gc())
  invisible(gc())
  # the core's store still works after 1,000 frees (a leaked store would refuse:
  # "too many live scaler member states")
  m <- fit(standard_scaler(), x)
  expect_true(is_live(m))
  expect_equal(dim(transform(m, x)), dim(x))
})

test_that("an explicitly freed state is refused, never dereferenced; a second free is a no-op", {
  m <- fit(standard_scaler(), smoke_scaler_x())
  mojolearn:::.free_state(m)
  expect_false(is_live(m))
  # (lane del-g2, core12: the core's closed words for the class, mojolearn_estimator_closed_text)
  expect_error(transform(m, smoke_scaler_x()), "RuntimeError: this StandardScaler has been closed", fixed = TRUE)
  expect_silent(mojolearn:::.free_state(m))
  invisible(gc())  # the finalizer runs on a cleared pointer: nothing happens
})

test_that("a model restored by saveRDS/readRDS is refused with a clear error", {
  m <- fit(standard_scaler(), smoke_scaler_x())
  f <- tempfile(fileext = ".rds")
  saveRDS(m, f)
  r <- readRDS(f)
  unlink(f)
  expect_false(is_live(r))
  expect_error(transform(r, smoke_scaler_x()), "saveRDS")
  expect_output(print(r), "native state is gone")
  # the original is untouched
  expect_true(is_live(m))
})
