# ABI 15 (lane wiring-core): explicit folds (MOJOLEARN_VALUE_FOLD_PAIRS) travel as THE FOLDS WORDS, rows from 1 in R and
# from 0 in the core; layout only (no library call).

test_that("a list of (train, test) pairs is explicit folds; a list of index vectors is not", {
  folds <- list(list(1:3, 4L), list(c(2, 3, 4), 1))
  expect_true(mojolearn:::.ml_is_fold_pairs(folds))
  expect_false(mojolearn:::.ml_is_fold_pairs(list(1:2, 3:4)))
  expect_false(mojolearn:::.ml_is_fold_pairs(list(a = list(1L, 2L))))
  expect_false(mojolearn:::.ml_is_fold_pairs(list(list(1.5, 2))))
})

test_that("the folds words: P, train counts, test counts, train rows, test rows, from 0", {
  folds <- list(list(1:3, 4L), list(c(2, 3, 4), 1))
  expect_equal(mojolearn:::.ml_fold_words("cv", folds), c(2, 3, 3, 1, 1, 0, 1, 2, 1, 2, 3, 3, 0))
  expect_error(mojolearn:::.ml_fold_words("cv", list(list(0:1, 2L))), "count from 1")
  expect_error(mojolearn:::.ml_fold_words("cv", list(list(c(1L, NA), 2L))), "NA")
})

test_that("a cv given as folds is packed with the FOLD_PAIRS kind", {
  v <- mojolearn:::.ml_values("KFold", list(cv = list(list(1:3, 4L))), types = NULL, readings = NULL,
                              pos_params = character(0))
  expect_equal(v$kinds[[1L]], 17L)
  expect_equal(v$tuples[[1L]], c(1, 3, 1, 0, 1, 2, 3))
  expect_equal(v$integers[[1L]], 7)
})
