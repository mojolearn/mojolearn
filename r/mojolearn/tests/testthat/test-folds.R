# ABI 15 (lane adapters-thin, K7 rows 7, 8): explicit folds travel as ONE TREE (a LIST of pairs, each side a LIST of
# INT nodes), R's 1-based rows as given; the core recognises the folds and shifts their rows once by the call's base
# (lane core12; lane del-g2: no MOJOLEARN_VALUE_BASE1 on the TREE kind). Layout only (no library call).

test_that("a cv given as folds is packed as a TREE, unmarked", {
  v <- mojolearn:::.ml_values("KFold", list(cv = list(list(1:3, 4:5))), types = NULL, readings = NULL)
  expect_equal(v$kinds[[1L]], 16L)
  words <- v$tuples[[1L]][[1L]]
  # pre-order: the LIST of 1 pair (20 | 1 << 8), the pair (20 | 2 << 8), the train side (20 | 3 << 8), its 3 INT nodes,
  # the test side (20 | 2 << 8), its 2 INT nodes
  expect_equal(words[c(1L, 3L, 5L, 13L)], c(20 + 256, 20 + 512, 20 + 768, 20 + 512))
  expect_equal(words[c(8L, 10L, 12L, 16L, 18L)], c(1, 2, 3, 4, 5))
  expect_equal(v$integers[[1L]], 9)
})
