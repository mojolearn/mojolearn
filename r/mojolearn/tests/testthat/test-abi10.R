# SPDX-License-Identifier: Apache-2.0
# THE ABI 10 CAPABILITIES OF THE R ADAPTER (lane A3-R; capi/mojolearn_core.h ABI 10): one test per capability, each
# failing when the capability is wrong. A test that needs an optional package skips with its reason.

two_groups <- function() {
  x <- smoke_kmeans_x()
  list(x = x, y = rep(c(0, 1), each = 6L), labels = rep(c("b", "a"), each = 6L))
}

test_that("the training digest: 64 hex digits, a function of the fit (mojolearn_member_training_digest)", {
  d <- two_groups()
  a <- fit(k_means(n_clusters = 2L, random_state = 7L), d$x)
  b <- fit(k_means(n_clusters = 2L, random_state = 7L), d$x)
  expect_match(training_digest(a), "^[0-9a-f]{64}$")
  expect_identical(training_digest(a), training_digest(b))
  expect_error(training_digest(k_means(n_clusters = 2L)), "not fitted", fixed = TRUE)
})

test_that("numeric_mode_used / vendor_used are the column the model runs on (mojolearn_member_used), fit or not", {
  col <- mojolearn_column()
  m <- k_means(n_clusters = 2L)
  expect_identical(numeric_mode_used(m), col$numeric_mode)
  expect_identical(vendor_used(m), col$vendor)
  f <- fit(m, smoke_kmeans_x())
  expect_identical(numeric_mode_used(f), col$numeric_mode)
  expect_identical(vendor_used(f), col$vendor)
})

test_that("model files: save to bytes and to a path, load back as the class, the format tag (mojolearn_model_*)", {
  d <- two_groups()
  m <- fit(k_means(n_clusters = 2L, random_state = 7L), d$x)
  bytes <- save_model(m)
  expect_type(bytes, "raw")
  expect_identical(model_format(bytes), "mojolearn-kmeans-1")
  back <- load_model(bytes, "KMeans")
  expect_s3_class(back, "mojolearn_k_means")
  expect_identical(predict(back, d$x), predict(m, d$x))
  expect_equal(centers(back), centers(m))
  expect_identical(get_params(back)$n_clusters, 2L)  # the file's hyperparameters, read from the loaded state
  path <- tempfile(fileext = ".mojolearn")
  on.exit(unlink(path), add = TRUE)
  save_model(m, path)
  expect_identical(model_format(path), "mojolearn-kmeans-1")
  expect_identical(predict(load_model(path, k_means), d$x), predict(m, d$x))
  # another family's class is refused in words, the loaded state freed
  # (the core's words, src/core/member_meta_archive.mojo; lane r8-jrlo: was the older "load it with the class it was
  # saved from")
  expect_error(load_model(bytes, "StandardScaler"),
               "TypeError: the model file holds a KMeans, not a StandardScaler: load it as a KMeans", fixed = TRUE)
  expect_error(save_model(k_means(n_clusters = 2L)), "not fitted", fixed = TRUE)
})

test_that("a refit of a fitted model's settings is the core's clone of its state (mojolearn_estimator_clone)", {
  d <- two_groups()
  x2 <- d$x * 2 + 1
  first <- fit(k_means(n_clusters = 2L, random_state = 7L), d$x)
  refit <- fit(first, x2)               # cloned from first's state
  fresh <- fit(k_means(n_clusters = 2L, random_state = 7L), x2)
  expect_identical(fitted_digest(refit), fitted_digest(fresh))
  expect_identical(predict(first, d$x), predict(fit(k_means(n_clusters = 2L, random_state = 7L), d$x), d$x))
  # the clone is unfitted and independent: refitting did not change `first`
  expect_identical(fitted_digest(first), fitted_digest(fit(k_means(n_clusters = 2L, random_state = 7L), d$x)))
})

test_that("set_params: a new model; a fitted copy keeps its fit; an unfitted one checks the new values", {
  d <- two_groups()
  s <- fit(standard_scaler(), d$x)
  s2 <- set_params(s, copy = FALSE)
  expect_identical(get_params(s)$copy, TRUE)    # the original is unchanged (R values are not shared)
  expect_identical(get_params(s2)$copy, FALSE)
  expect_identical(transform(s2, d$x), transform(s, d$x))  # the fit carried into the new settings
  expect_identical(s2$params$copy, FALSE)
  # the new values are checked where Python checks them: KMeans's n_clusters at fit (the conformance cases' stage
  # "fit"; lane r8-jrlo: the test expected set_params to refuse it, which the core no longer does, as scikit-learn)
  bad <- set_params(k_means(n_clusters = 2L), n_clusters = -1L)
  expect_error(fit(bad, d$x), "n_clusters", fixed = TRUE)
  expect_error(set_params(standard_scaler(), bogus = 1), "Invalid parameter", fixed = TRUE)
})

test_that("get_params: every parameter as the core holds it, the given ones and the defaults", {
  p <- get_params(min_max_scaler(feature_range = c(0, 2)))
  expect_identical(p$feature_range, c(0, 2))
  expect_identical(p$copy, TRUE)
  k <- get_params(k_means(n_clusters = 3L, random_state = 11L))
  expect_identical(k$n_clusters, 3L)
  expect_identical(k$random_state, 11L)
  # a default: Mojolearn's KMeans random_state is 0 (src/core/schema/kmeans.json); a None default reads as NULL
  # (init_centroids). (lane r8-jrlo: the test expected random_state NULL, scikit-learn's default, not the core's)
  expect_identical(get_params(k_means(n_clusters = 3L))$random_state, 0L)
  expect_null(get_params(k_means(n_clusters = 3L))$init_centroids)
})

test_that("an attribute a setting shapes has the state's rank (mojolearn_estimator_attribute_shape)", {
  x <- smoke_kmeans_x()
  full <- fit(gaussian_mixture(n_components = 2L, covariance_type = "full", random_state = 0L), x)
  expect_identical(dim(attribute(full, "covariances_")), c(2L, ncol(x), ncol(x)))
  diag <- fit(gaussian_mixture(n_components = 2L, covariance_type = "diag", random_state = 0L), x)
  expect_identical(dim(attribute(diag, "covariances_")), c(2L, ncol(x)))
  tied <- fit(gaussian_mixture(n_components = 2L, covariance_type = "tied", random_state = 0L), x)
  expect_identical(dim(attribute(tied, "covariances_")), c(ncol(x), ncol(x)))
  # the rank-3 array holds the row-major words in R's order: component 1's matrix is symmetric
  cov <- attribute(full, "covariances_")
  expect_equal(cov[1L, , ], t(cov[1L, , ]))
})

test_that("a list attribute is an R list of its items (mojolearn_estimator_attribute_items / _item)", {
  d <- two_groups()
  m <- suppressWarnings(fit(mlp_classifier(hidden_layer_sizes = c(4, 3), max_iter = 5L, random_state = 0L),
                            d$x, d$labels))
  w <- attribute(m, "coefs_")
  expect_type(w, "list")
  expect_length(w, 3L)
  expect_identical(dim(w[[1L]]), c(ncol(d$x), 4L))
  expect_identical(dim(w[[2L]]), c(4L, 3L))
})

test_that("a method of RESULT outputs: a splitter's split and get_n_splits, with no fit (role splitter)", {
  x <- smoke_kmeans_x()
  folds <- split_model(k_fold(n_splits = 3L), x)
  # the core's container (decided 2026-12-09): one (train, test) pair per split, read by the one nested reader (lane
  # r8-jrlo: was the flat train / train_ends / test / test_ends fields, which the core no longer answers)
  expect_length(folds, 3L)
  expect_true(all(vapply(folds, length, integer(1)) == 2L))
  tests <- unlist(lapply(folds, function(f) f[[2L]]))
  expect_length(tests, nrow(x))                        # every row is tested once
  # ROW POSITIONS FROM 1, as R counts (orchestrator decision, audit-a3-r): x[tests, ] subscripts R's rows
  expect_setequal(tests, seq_len(nrow(x)))
  expect_identical(as.numeric(get_n_splits(k_fold(n_splits = 3L))), 3)
})

test_that("row positions come back from 1: DBSCAN's core_sample_indices_ subscript R's rows", {
  # deciding (audit-a3-r SHARED NEED 3: the schema's "positions" mark): every row is a core sample at this eps, so
  # x[core_sample_indices_, ] is components_; from 0 the first row would be dropped and the last one shifted
  x <- smoke_kmeans_x()
  m <- fit(dbscan(eps = 1e6, min_samples = 2L), x)
  idx <- attribute(m, "core_sample_indices_")
  expect_true(all(idx >= 1L & idx <= nrow(x)))
  expect_equal(unname(x[idx, , drop = FALSE]), unname(attribute(m, "components_")), tolerance = 1e-5)
})

test_that("a refit of a fitted meta-estimator remakes it from its values (the core refuses a META clone)", {
  if (is.null(mojolearn:::.ml_estimators[["VotingClassifier"]])) skip("the manifest has no VotingClassifier yet")
  d <- two_groups()
  v <- fit(voting_classifier(estimators = list(a = gaussian_nb(), b = gaussian_nb(var_smoothing = 1e-3))), d$x, d$y)
  again <- fit(v, d$x, d$y)  # was mojolearn_estimator_clone: "a clone of the meta-estimator ... META core"
  expect_identical(predict(again, d$x), predict(v, d$x))
})

test_that("a given empty y is given: X's empty refusal, not the missing-y one (Python's order)", {
  # deciding (audit-a3-r SHARED NEED 1): the glue passes numeric(0) as a non-NULL y of 0 rows
  x0 <- smoke_kmeans_x()[0, , drop = FALSE]
  expect_error(fit(linear_regression(), x0, numeric(0)), "0 sample(s)", fixed = TRUE)
})

test_that("ABI 11: a core refusal is an R error of its Python class; a lent value is only one R holds as the elements", {
  # decision (n): the refusal's first word is the condition class (lane audit-w2-gen)
  x0 <- smoke_kmeans_x()[0, , drop = FALSE]
  err <- tryCatch(fit(linear_regression(), x0, numeric(0)), error = function(e) e)
  expect_s3_class(err, "mojolearn_error")
  word <- sub(":.*", "", conditionMessage(err))
  if (grepl("^[A-Z][A-Za-z]*Error$", word)) expect_s3_class(err, word)
  expect_error(standard_scaler(with_maen = FALSE), class = "TypeError")
  # a refusal's field lines (core/refusal_fields.mojo) are the condition's fields, never its message: the core's PARTS
  # of the refusal (lane adopt-r-matlab, core-forms B8: mojolearn_core_last_error_result), as the glue's one RESULT
  # reader hands them to `.ml_raise` (was `.ml_condition`'s parse of the text, deleted)
  parts <- structure(list(kind = "ValueError", message = "ValueError: no reader\n  line two",
                          text = "ValueError: no reader\n  line two\n@source: /m/a.onnx", source = "/m/a.onnx"),
                     ml_form = c(1L, 0L))
  f <- tryCatch(mojolearn:::.ml_raise(parts), error = function(e) e)
  expect_identical(conditionMessage(f), "ValueError: no reader\n  line two")
  expect_identical(f$source, "/m/a.onnx")
  expect_s3_class(f, "ValueError")
  expect_s3_class(f, "mojolearn_error")
  # (lane thin9-g2, core10 M2) an import refused construct by construct: the "problems" LIST of (name, op, why) TUPLEs
  # into e$problems, in order, op NULL for a value; any class word is the condition's class (core9)
  parts <- structure(list(kind = "UnsupportedModel", message = "UnsupportedModel: 2 nodes cannot be imported:",
                          text = "", source = "m.onnx", "problems.0.0" = "a", "problems.0.1" = "Foo",
                          "problems.0.2" = "no lowering", "problems.1.0" = "w", "problems.1.1" = NULL,
                          "problems.1.2" = "a dtype"),
                     ml_form = c(1L, 1L), ml_nesting = c("problems", "problems.0", "problems.1"),
                     ml_nesting_forms = c(1, 2, 2), ml_nesting_counts = c(2, 3, 3))
  p <- tryCatch(mojolearn:::.ml_raise(parts), error = function(e) e)
  expect_s3_class(p, "UnsupportedModel")
  expect_identical(p$problems, list(list(name = "a", op = "Foo", why = "no lowering"),
                                    list(name = "w", op = NULL, why = "a dtype")))
  expect_identical(p$source, "m.onnx")
  # decision (q); ABI 15 (lane adapters-thin K7 row 9): every ARRAY vector is offered lent, whatever its size; the core
  # decides view or copy. A MATRIX is DESCRIBED as R holds it (MOJOLEARN_VALUE_STRIDED 64, column-major, no row-major
  # copy in R: lane del-g2, core12, as the integers below), which the core reads in one pass and copies (it keeps a view
  # of a dense float32 value only; R has none). An integer list is not an ARRAY. (lane r8-jrlo: the test expected the
  # matrix as a lent row-major copy, the form before the described matrix)
  flag <- 256L  # MOJOLEARN_VALUE_LENT
  big <- matrix(seq_len(80) / 2, nrow = 8L)
  v <- mojolearn:::.ml_lend(mojolearn:::.ml_values("KMeans", list(a = big, s = c(1.5, 2.5), b = 1:3),
                                                   types = c(a = "array", s = "array", b = "list"), readings = NULL))
  kinds <- mojolearn:::.ml_value_kinds
  # (lane del-g2, core12: an integer list DESCRIBED, MOJOLEARN_VALUE_STRIDED 64)
  expect_identical(v$kinds, c(bitwOr(kinds[["array"]], 64L), bitwOr(kinds[["array"]], flag),
                              bitwOr(kinds[["integers"]], 64L)))
  expect_identical(v$tuples[[1L]], big)  # as R holds it (column-major), no copy
})

test_that("a method without X: a tree's get_depth (mojolearn_member_call_named, x NULL)", {
  d <- two_groups()
  t <- fit(decision_tree_classifier(random_state = 0L), d$x, d$y)
  depth <- get_depth(t)
  expect_true(is.numeric(depth) && length(depth) == 1L && depth >= 1)
})

test_that("two outputs of one shape: PLS transform(X, y) gives x_scores and y_scores", {
  d <- two_groups()
  y <- d$x[, 1L] * 2
  m <- fit(pls_regression(n_components = 1L), d$x, y)
  s <- transform(m, d$x, y)
  expect_named(s, c("x_scores", "y_scores"))
  expect_identical(NROW(s$x_scores), nrow(d$x))
  expect_identical(NROW(s$y_scores), nrow(d$x))
})

test_that("get_feature_names_out: a TEXT result field as a character vector", {
  # deciding: the C library must accept the NAMES op (64) in mojolearn_member_call_named (SHARED NEED, lane A3-R)
  m <- fit(pca(n_components = 2L), smoke_kmeans_x())
  expect_identical(get_feature_names_out(m), c("pca0", "pca1"))
})

test_that("partial_fit updates the state in place; classes as INTEGERS or TEXTS reach the core", {
  d <- two_groups()
  a <- partial_fit(standard_scaler(), d$x[1:6, ])
  a <- partial_fit(a, d$x[7:12, ])
  whole <- fit(standard_scaler(), d$x)
  expect_equal(attribute(a, "mean_"), attribute(whole, "mean_"), tolerance = 1e-6)
  nb <- partial_fit(gaussian_nb(), d$x, as.integer(d$y), classes = 0:1)  # INTEGERS
  expect_true(all(predict(nb, d$x) %in% c(0, 1)))
  tb <- partial_fit(gaussian_nb(), d$x, d$labels, classes = c("a", "b"))  # TEXTS
  expect_identical(levels(predict(tb, d$x)), c("a", "b"))
})

test_that("R values sort into the INTEGERS and TEXTS kinds (ABI 10, decision (c))", {
  v <- mojolearn:::.ml_values("KMeans", list(a = 1:3, b = c("x", "y"), c = matrix(1:4, 2L)),
                              types = c(a = "list", b = "list", c = "array"), readings = NULL)
  # (lane del-g2, core12: R's integers DESCRIBED as R holds them, MOJOLEARN_VALUE_STRIDED 64; a matrix column-major)
  k <- unname(mojolearn:::.ml_value_kinds[c("integers", "texts", "integers")])
  expect_identical(v$kinds, c(bitwOr(k[[1L]], 64L), k[[2L]], bitwOr(k[[3L]], 64L)))
  expect_identical(v$tuples[[3L]], matrix(1:4, 2L))   # as R holds it
  expect_identical(v$numbers[[3L]], 2)                 # its columns
  skip_if_not_installed("bit64")
  big <- bit64::as.integer64(c("9007199254740993", "1"))
  w <- mojolearn:::.ml_values("KMeans", list(a = big), types = c(a = "list"), readings = NULL)
  expect_identical(w$kinds, unname(mojolearn:::.ml_value_kinds["integers"]))
  expect_true(w$bits[[1L]])
})

test_that("sparse X from the Matrix package: taken where the method takes it, refused in words elsewhere", {
  skip_if_not_installed("Matrix")
  x <- smoke_kmeans_x()
  dense <- Matrix::Matrix(x, sparse = TRUE)  # a dgCMatrix
  expect_error(fit(standard_scaler(), dense))  # the core's words: StandardScaler takes no sparse X
  # UMAP on precomputed k-NN distances (CSR; Matrix's dgRMatrix read in place)
  d <- as.matrix(stats::dist(x))
  k <- 4L
  ij <- do.call(rbind, lapply(seq_len(nrow(d)), function(r) {
    o <- order(d[r, ])[seq_len(k)]
    cbind(r, o, d[r, o])
  }))
  g <- Matrix::sparseMatrix(i = ij[, 1L], j = ij[, 2L], x = ij[, 3L], dims = dim(d), repr = "R")
  expect_s4_class(g, "dgRMatrix")
  m <- fit(umap(n_neighbors = k, metric = "precomputed", random_state = 0L), g)
  expect_identical(dim(attribute(m, "embedding_")), c(nrow(x), 2L))
})

test_that("a ParameterGrid as R's protocols: length, as.list and [[ (from 1)", {
  g <- parameter_grid(param_grid = list(a = c(1, 2), b = c(3, 4, 5)))
  expect_identical(length(g), 6L)
  all <- as.list(g)
  expect_true(is.list(all) && length(all) >= 1L)
  first <- g[[1]]
  expect_true(is.list(first) || is.numeric(first))
  expect_identical(g[["estimator"]], "ParameterGrid")  # a name is the model's own field
  expect_error(g[[0]], "takes one position from 1", fixed = TRUE)
})

test_that("functions take TEXT labels and int64 arrays (ABI 10, decision (c))", {
  paths <- names(get0(".ml_functions", envir = asNamespace("mojolearn"), ifnotfound = list()))
  if (!("metrics.accuracy_score" %in% paths)) skip("the library's schema has no metrics.accuracy_score")
  f <- get("metrics", envir = asNamespace("mojolearn"))$accuracy_score
  # TEXT labels reach the core in both forms, as scikit-learn serves them: the default fraction (src/metrics/
  # metrics_fn_cls.mojo `_accuracy_text_fraction`, audit r8-jrlo: the int32 loader refused text before) and the
  # COUNT form (`_accuracy_count`); a factor reaches the core as its labels (R/model.R `.ml_function_array`)
  expect_equal(f(c("a", "b", "b", "a"), c("a", "a", "b", "a")), 0.75)
  expect_equal(f(factor(c("x", "y")), c("x", "y")), 1)
  expect_equal(f(c("a", "b", "b", "a"), c("a", "a", "b", "a"), normalize = FALSE), 3)
  expect_equal(f(factor(c("x", "y")), c("x", "y"), normalize = FALSE), 2)
  expect_equal(f(c(0L, 1L, 1L, 0L), c(0L, 0L, 1L, 0L)), 0.75)
})
