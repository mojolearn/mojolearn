# SPDX-License-Identifier: Apache-2.0
test_that("KMeans matches the smoke test (core_member_smoke.mojo kmeans_case)", {
  x <- smoke_kmeans_x()
  # the smoke test's words: n_clusters 2, k-means++, n_init 1, max_iter 300, tol 1e-4, seed 7,
  # euclidean, oversampling 2
  m <- kmeans_fit(x, n_clusters = 2, init = "k-means++", n_init = 1, max_iter = 300,
                  tol = 1e-4, random_state = 7, metric = "euclidean", oversampling_factor = 2)
  first <- m$cluster[1L]; second <- m$cluster[7L]
  # cluster labels are the core's ids, from 0, in every language (decided item 3); a center's row is its id + 1
  expect_true(first != second && first %in% 0:1 && second %in% 0:1)
  expect_equal(m$cluster, c(rep(first, 6L), rep(second, 6L)))
  query <- rbind(c(9.5, 10.25, 10.0), c(0.25, -0.5, 0.0))
  expect_equal(predict(m, query), c(second, first))
  cen <- centers(m)
  expect_equal(dim(cen), c(2L, 3L))
  want_first <- colMeans(x[1:6, ]); want_second <- colMeans(x[7:12, ])
  expect_true(all(abs(cen[first + 1L, ] - want_first) <= 1e-5))
  expect_true(all(abs(cen[second + 1L, ] - want_second) <= 1e-5))
})

test_that("a KMeans saved and restored keeps its centers and predictions", {
  m <- kmeans_fit(smoke_kmeans_x(), n_clusters = 2, random_state = 7)
  back <- mojolearn_restore_state(mojolearn_save_state(m))
  q <- rbind(c(9.5, 10.25, 10.0), c(0.25, -0.5, 0.0))
  expect_identical(predict(back, q), predict(m, q))
  expect_identical(centers(back), centers(m))
})

test_that("KMeans wrong column count at predict gives the core's message", {
  m <- kmeans_fit(smoke_kmeans_x(), n_clusters = 2, random_state = 7)
  # core/kmeans_member.mojo: "mojolearn: X has 2 features, KMeans was fitted with 3"
  expect_error(predict(m, matrix(0, 2, 2)), "X has 2 features, KMeans was fitted with 3")
})

test_that("KMeans argument checks: the core's refusals and texts, at the Python stage", {
  x <- smoke_kmeans_x()
  # n_clusters < 1: the member's own words (core/kmeans_member.mojo NEW), refused at fit as Python refuses it
  expect_error(kmeans_fit(x, n_clusters = 0), "ValueError: n_clusters must be at least 1, got 0", fixed = TRUE)
  expect_error(kmeans_fit(x, init = "spectral"), "init must be one of")
  # explicit starting centres (ABI 8: a matrix is an ARRAY value, init's array form = Python's KMeans(init=array)):
  # the shape is checked against (n_clusters, features of X) in Python's words (core/kmeans_member.mojo
  # `_start_check`, bindings/member_kmeans_boundary_door.mojo `_public_start_words`)
  expect_error(kmeans_fit(x, init = x[1:2, ]), "mojolearn: init_centroids must be (8, 3), got (2, 3)", fixed = TRUE)
  expect_error(kmeans_fit(x, n_clusters = 2, init = x[1:3, ]), "mojolearn: init_centroids must be (2, 3), got (3, 3)",
               fixed = TRUE)
  expect_error(kmeans_fit(x, n_clusters = 2, init = x[1:2, 1:2]),
               "mojolearn: init_centroids must be (2, 3), got (2, 2)", fixed = TRUE)
  # random_state is read as Python's int() (bindings/kmeans_native_unpack.mojo `kmeans_fit_scalars`): 1.5 is taken
  # (as 1), a string is refused in int()'s words
  expect_silent(kmeans_fit(x, n_clusters = 2, random_state = 1.5))
  expect_error(kmeans_fit(x, random_state = "a"), "invalid literal for int() with base 10: 'a'", fixed = TRUE)
})

test_that("KMeans starts from explicit centres given as a matrix (init's array form)", {
  x <- smoke_kmeans_x()  # rows 1..6 near 0, rows 7..12 near 10
  # the centres in the reverse order of the groups: cluster 0 (the first centre) starts at the far group, so the labels
  # show that the given centres (row-major, as R's matrix rows) were used, not a k-means++ draw. The labels are the
  # core's ids, from 0 (decided item 3; audit r8-jrlo: the test still expected R's old 1-based labels 2 / 1)
  start <- rbind(c(10, 10, 10), c(0, 0, 0))
  m <- kmeans_fit(x, n_clusters = 2, init = start, n_init = 1, max_iter = 1)
  expect_equal(m$cluster, c(rep(1L, 6L), rep(0L, 6L)))
  cen <- centers(m)
  expect_equal(dim(cen), c(2L, 3L))
  expect_true(all(abs(cen[1L, ] - 10) <= 1) && all(abs(cen[2L, ]) <= 1))
})

test_that("KMeans attributes are read by name", {
  m <- kmeans_fit(smoke_kmeans_x(), n_clusters = 2, random_state = 7)
  expect_identical(attribute(m, "cluster_centers_"), centers(m))
  expect_identical(attribute(m, "n_features_in_"), 3L)
  expect_error(attribute(m, "coef_"), "'KMeans' object has no attribute 'coef_'", fixed = TRUE)
})
