# SPDX-License-Identifier: Apache-2.0
test_that("KMeans matches the smoke test (core_member_smoke.mojo kmeans_case)", {
  x <- smoke_kmeans_x()
  # the smoke test's words: n_clusters 2, k-means++, n_init 1, max_iter 300, tol 1e-4, seed 7,
  # euclidean, oversampling 2
  m <- kmeans_fit(x, n_clusters = 2, init = "k-means++", n_init = 1, max_iter = 300,
                  tol = 1e-4, random_state = 7, metric = "euclidean", oversampling_factor = 2)
  first <- m$cluster[1L]; second <- m$cluster[7L]
  expect_true(first != second && first %in% 1:2 && second %in% 1:2)
  expect_equal(m$cluster, c(rep(first, 6L), rep(second, 6L)))
  query <- rbind(c(9.5, 10.25, 10.0), c(0.25, -0.5, 0.0))
  expect_equal(predict(m, query), c(second, first))
  cen <- centers(m)
  expect_equal(dim(cen), c(2L, 3L))
  want_first <- colMeans(x[1:6, ]); want_second <- colMeans(x[7:12, ])
  expect_true(all(abs(cen[first, ] - want_first) <= 1e-5))
  expect_true(all(abs(cen[second, ] - want_second) <= 1e-5))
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
  # an R matrix is not one parameter value (explicit starting centers are not served on the C path)
  expect_error(kmeans_fit(x, init = x[1:2, ]), "is not one parameter value")
  # random_state is read as Python's int() (bindings/kmeans_native_unpack.mojo `kmeans_fit_scalars`): 1.5 is taken
  # (as 1), a string is refused in int()'s words
  expect_silent(kmeans_fit(x, n_clusters = 2, random_state = 1.5))
  expect_error(kmeans_fit(x, random_state = "a"), "invalid literal for int() with base 10: 'a'", fixed = TRUE)
})

test_that("KMeans attributes are read by name", {
  m <- kmeans_fit(smoke_kmeans_x(), n_clusters = 2, random_state = 7)
  expect_identical(attribute(m, "cluster_centers_"), centers(m))
  expect_identical(attribute(m, "n_features_in_"), 3L)
  expect_error(attribute(m, "coef_"), "'KMeans' object has no attribute 'coef_'", fixed = TRUE)
})
