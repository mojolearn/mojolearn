# SPDX-License-Identifier: Apache-2.0
# THE TWO-CALL PROTOCOL and THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h, ABI 9 amended; lane A2-R): every output
# is sized by the core before the call (mojolearn_member_outputs with the call's flags and rows), never by an
# adapter-side guess of its width; a text the core writes is asked again at its length when the buffer is short.

test_that("a query method is sized by its own rule: predict_log_proba as predict_proba", {
  x <- smoke_kmeans_x()
  y <- rep(c("a", "b", "c"), 4L)
  m <- fit(linear_discriminant_analysis(), x, y)
  p <- predict_proba(m, x)
  lp <- predict_log_proba(m, x)
  expect_identical(dim(lp), dim(p))
  expect_identical(dim(predict_joint_log_proba(m, x)), dim(p))
  expect_identical(ncol(p), 3L)
  # transform's width is the core's (n_components: classes - 1), asked with the call's rows.
  # (lane w51-adapters, job 0105: 12 x 0. On smoke_kmeans_x the within-class scatter is the one direction (1, 1, 1)
  # and every class mean projects onto it at 0, so the projection's rank is 0 and scikit-learn's transform is (12, 0)
  # (capi MOJOLEARN_COLS_ZERO_WIDTH), as the core answered. A generic X, whose projection has the full rank 2, checks
  # the width rule)
  xg <- x + matrix(sin(seq_len(length(x))), nrow(x)) * 0.1
  mg <- fit(linear_discriminant_analysis(), xg, y)
  expect_identical(dim(transform(mg, xg)), c(nrow(x), 2L))
  expect_identical(dim(transform(m, x)), c(nrow(x), 0L))
})

test_that("a fit output is sized by asking the unfitted state: KMeans fit_transform has n_clusters columns", {
  # was not offered in R: the runtime sized a training output by X's or y's columns only (".ml_fit_output_cols")
  x <- smoke_kmeans_x()
  d <- fit_transform(k_means(n_clusters = 3L, random_state = 7L), x)
  expect_identical(dim(d), c(nrow(x), 3L))
  expect_true(all(d >= 0))
  # fit_predict: one cluster label a row, the core's ids (0-based, as in every language)
  labels <- fit_predict(k_means(n_clusters = 3L, random_state = 7L), x)
  expect_length(labels, nrow(x))
  expect_true(all(labels %in% 0:2))
})

test_that("the text buffer protocol: a short buffer is refused with the length written, then the length + 1 fits", {
  paths <- names(get0(".ml_functions", envir = asNamespace("mojolearn"), ifnotfound = list()))
  if (length(paths) == 0L) skip("the library's schema has no public function yet (no name to ask for)")
  id <- .Call(mojolearn:::C_ml_function_find, paths[[1L]])
  full <- .Call(mojolearn:::C_ml_text_protocol, id, 0L, 256L)
  expect_identical(full$rc, 0)
  expect_identical(full$length, as.double(nchar(full$name, type = "bytes")))
  short <- .Call(mojolearn:::C_ml_text_protocol, id, 0L, as.integer(full$length))  # no room for the NUL
  expect_false(short$rc == 0)
  expect_identical(short$length, full$length)
  expect_identical(short$name, "")  # nothing written into a refused buffer
  exact <- .Call(mojolearn:::C_ml_text_protocol, id, 0L, as.integer(full$length) + 1L)
  expect_identical(exact$rc, 0)
  expect_identical(exact$name, full$name)
})
