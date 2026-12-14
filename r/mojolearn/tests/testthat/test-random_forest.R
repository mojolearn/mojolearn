# SPDX-License-Identifier: Apache-2.0
test_that("RandomForest classifier separates two clean groups and keeps the labels", {
  x <- smoke_kmeans_x()
  y <- factor(rep(c("low", "high"), each = 6L), levels = c("low", "high"))
  m <- fit(random_forest("classifier", n_estimators = 10, random_state = 3), x, y)
  p <- predict(m, rbind(c(9.5, 10.25, 10.0), c(0.25, -0.5, 0.0)))
  expect_s3_class(p, "factor")
  expect_equal(as.character(p), c("high", "low"))
  # the classes are the core's: the labels sorted as Python sorts str (scikit-learn's classes_ = np.unique(y)), not
  # the factor's level order (capi/mojolearn_core.h "THE LABELS RULE"; lane A2-R: was the factor's own c("low", "high"))
  expect_equal(levels(p), c("high", "low"))
  expect_equal(attribute(m, "classes_"), c("high", "low"))
})

test_that("text labels go to the core as TEXT: classes_ in code point order, predict, score, save / restore", {
  x <- smoke_kmeans_x()
  # "B" < "a" < "b" by code point (Python's sort of str), where R's sort() in an English locale gives a < B < b
  y <- rep(c("b", "B", "a"), 4L)
  m <- fit(random_forest("classifier", n_estimators = 10, random_state = 3), x, y)
  expect_identical(attribute(m, "classes_"), c("B", "a", "b"))
  p <- predict(m, x)
  expect_s3_class(p, "factor")
  expect_identical(levels(p), c("B", "a", "b"))
  expect_true(all(as.character(p) %in% y))
  # predict_proba's columns are classes_, in its order
  expect_identical(colnames(predict_proba(m, x)), c("B", "a", "b"))
  # score takes the text labels (a label the fit did not see is a miss): the accuracy of the model's own predict
  expect_equal(score(m, x, y), mean(as.character(p) == y))
  expect_equal(score(m, x, factor(y)), score(m, x, y))
  # a factor is read as its labels: the same fit as the character vector, whatever its level order
  f <- fit(random_forest("classifier", n_estimators = 10, random_state = 3), x, factor(y, levels = c("a", "b", "B")))
  expect_identical(levels(predict(f, x)), c("B", "a", "b"))
  expect_identical(as.character(predict(f, x)), as.character(p))
  # UTF-8 labels: one buffer of NUL-ended UTF-8 values, sorted by code point ("é" > "z")
  u <- fit(random_forest("classifier", n_estimators = 5, random_state = 3), x, rep(c("z", "é"), 6L))
  expect_identical(attribute(u, "classes_"), c("z", "é"))
  # save / restore carries classes_ as TEXT (mojolearn_member_labels_restore): the restored model predicts the labels
  back <- mojolearn_restore_state(mojolearn_save_state(m))
  expect_identical(predict(back, x), p)
  expect_identical(attribute(back, "classes_"), c("B", "a", "b"))
  expect_equal(score(back, x, y), score(m, x, y))
  # an NA label travels as the missing label (MOJOLEARN_TEXT_NA) and a number in a list of labels as the core's word for
  # a value that is no string (MOJOLEARN_TEXT_MIXED): the core refuses both in np.unique's words (adapters-a-owed: was
  # the glue's own NA refusal, deleted by thin8-g2, and R's refusal of a list y)
  expect_error(fit(random_forest("classifier", n_estimators = 5), x, replace(y, 2L, NA)),
               "not supported between instances of 'NoneType' and 'str'", fixed = TRUE)
  expect_error(fit(random_forest("classifier", n_estimators = 5), x, replace(as.list(y), 2L, list(1))),
               "not supported between instances of 'double' and 'str'", fixed = TRUE)
})

test_that("logical labels go to the core as BOOL and come back logical: classes_ and predict", {
  x <- smoke_kmeans_x()
  y <- rep(c(FALSE, TRUE), each = 6L)
  m <- fit(random_forest("classifier", n_estimators = 10, random_state = 3), x, y)
  # the core's answer (BOOL -> R logical), the same rule as MATLAB's (thin6-g2)
  expect_identical(as.vector(attribute(m, "classes_")), c(FALSE, TRUE))
  p <- predict(m, x)
  expect_type(p, "logical")
  expect_equal(score(m, x, y), mean(p == y))
})

test_that("a missing y is the core's refusal, in Python's words", {
  # ABI 9 amended: the core refuses a fit method's missing required y (no adapter check)
  expect_error(fit(random_forest("classifier", n_estimators = 5), smoke_kmeans_x()),
               "TypeError: RandomForestClassifier.fit() missing 1 required positional argument: 'y'", fixed = TRUE)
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

test_that("a classifier fitted on numeric labels predicts them after save / restore (the core keeps no codes table in the blocks)", {
  x <- cbind(0:19, ((0:19) * 7) %% 5)
  y <- ifelse(0:19 >= 10, 20, 10)
  m <- fit(random_forest("classifier", n_estimators = 10), x, y)
  q <- rbind(c(1, 2), c(18, 2))
  expect_equal(as.vector(predict(m, q)), c(10, 20))
  back <- mojolearn_restore_state(mojolearn_save_state(m))
  expect_equal(as.vector(predict(back, q)), c(10, 20))
  expect_equal(as.vector(attribute(back, "classes_")), c(10, 20))
  # score is the accuracy of the model's own predict (scikit-learn ClassifierMixin.score): a bootstrapped 10-tree
  # forest need not fit every training row (the C smoke scored 0.95 on this fixture), so it is counted, not assumed 1
  p <- as.vector(predict(back, x))
  expect_true(all(p %in% c(10, 20)))
  expect_equal(score(back, x, y), mean(p == y))
  expect_gte(mean(p == y), 0.9)
  expect_equal(score(back, x, y), score(m, x, y))
})

test_that("class_weight as a named list: R's names name the numeric labels they spell; an unweighted class is refused", {
  # lane w80-r-adapter (FOLLOWUPS w64a-keys-runner): R's only map is a named list, so the package marks its dict node as
  # the language's NAMES (capi/mojolearn_core.h "A DICT NODE'S KEYS") and the core reads the name "7" as the label 7
  # (a Python str key '7' names no int class: scikit-learn). The weighted fit is the fit with each row's weight; keys
  # naming no class while a class is left unweighted are scikit-learn's refusal, the labels printed as R prints them
  # ([1, 7], never [1.0, 7.0]: core/member_host_door.mojo `_cw_class_repr`). Fail-proof: send the dict node's word 2 as
  # 0 (`.ml_tree`): the weighted fit is then refused "The classes, [1, 7], are not in class_weight"
  x <- matrix(c(-2, 1, -1, 2, 0, 0, 1, 0, 2, 1, 3, 0, 4, 2, 5, 1), ncol = 2L, byrow = TRUE)
  y <- c(1, 1, 7, 7, 7, 7, 7, 7)
  make <- function(...) random_forest_classifier(n_estimators = 3, max_depth = 2, bootstrap = FALSE, random_state = 7, ...)
  weighted <- fit(make(class_weight = list("7" = 0.25)), x, y)
  expected <- fit(make(), x, y, sample_weight = c(1, 1, rep(0.25, 6L)))
  expect_identical(predict_proba(weighted, x), predict_proba(expected, x))
  expect_error(fit(make(class_weight = list("3" = 1, "5" = 2)), x, y),
               "The classes, [1, 7], are not in class_weight", fixed = TRUE)
})

test_that("class_weight as a named numeric vector is the same dict of R's names, alone or inside a list", {
  # lane w80a-r (audit of w80-r-adapter): R users write class_weight = c("1" = 1, "7" = 0.25); given alone it is the
  # named list's marked dict (`.ml_values`), and inside a nested value (a multi-output list of dicts) `.ml_tree` lays it
  # out as the same marked DICT node, word 2 = 1. Fail-proof: drop the named numeric branch of `.ml_tree` (the inner
  # vector is then a LIST node of two numbers, 20 + 2 * 256, its names lost)
  x <- matrix(c(-2, 1, -1, 2, 0, 0, 1, 0, 2, 1, 3, 0, 4, 2, 5, 1), ncol = 2L, byrow = TRUE)
  y <- c(1, 1, 7, 7, 7, 7, 7, 7)
  make <- function(...) random_forest_classifier(n_estimators = 3, max_depth = 2, bootstrap = FALSE, random_state = 7, ...)
  by_vector <- fit(make(class_weight = c("1" = 1, "7" = 0.25)), x, y)
  by_list <- fit(make(class_weight = list("1" = 1, "7" = 0.25)), x, y)
  expect_identical(predict_proba(by_vector, x), predict_proba(by_list, x))
  t <- mojolearn:::.ml_tree("class_weight", list(c("0" = 1, "1" = 5), list("0" = 2, "1" = 3)))
  # nodes: the LIST (2 items); the vector's DICT (2 entries, marked) and its 4 key / value nodes; the list's DICT
  expect_identical(t$words[c(1L, 3L, 4L, 13L, 14L)], c(20 + 2 * 256, 22 + 2 * 256, 1, 22 + 2 * 256, 1))
  expect_identical(t$texts[c(3L, 5L)], c("0", "1"))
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

test_that("an integer above 2**53 reaches the core exact (a whole double, or a bit64::integer64), never zeroed", {
  # random_state is an int64 slot word: 2^60 is a whole double and travels as the int64 2^60 (the glue sent 0 for
  # any whole double above 2**53 before lane AUDIT-GEN); outside int64 it is refused in words
  x <- smoke_kmeans_x()
  y <- factor(rep(c("low", "high"), each = 6L))
  expect_s3_class(fit(random_forest("classifier", n_estimators = 5L, random_state = 2^60), x, y), "mojolearn_model")
  # (lane w51-adapters, job 0105: since core-forms B5 R's double goes UNTYPED and the CORE reads it (the glue's INT
  # check no longer sees it); random_state is read at fit (its schema stage fit_xy), where the core refuses a whole
  # double outside int64 in its own words (core/member_schema.mojo `_int64_overflow`; lane w52-core: the test asked
  # for the R glue's INT-kind words, which an untyped double never meets): wave51-cross.md A3)
  expect_error(fit(random_forest("classifier", n_estimators = 5L, random_state = 2^64), x, y),
               "does not fit the member's int64 word", fixed = TRUE)
  # max_features = 3 is a count (a whole double above 1 for a parameter taking int and float), as before the
  # wrappers were generated; 0.5 a fraction
  expect_s3_class(fit(random_forest("classifier", n_estimators = 5L, max_features = 3), x, y), "mojolearn_model")
  expect_s3_class(fit(random_forest("classifier", n_estimators = 5L, max_features = 0.5), x, y), "mojolearn_model")
  skip_if_not_installed("bit64")
  seed <- bit64::as.integer64("9007199254740993")
  expect_s3_class(fit(random_forest("classifier", n_estimators = 5L, random_state = seed), x, y), "mojolearn_model")
  expect_error(random_forest("classifier", random_state = bit64::NA_integer64_), "random_state is NA", fixed = TRUE)
})
