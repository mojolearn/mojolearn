# SPDX-License-Identifier: Apache-2.0
# lane adapt2: one light case per second-wave form (tools/ops/adapter_templates/offer.py names each)

test_that("a list of tuples is one text per tuple, its fields joined by the unit separator", {
  expect_identical(tuple_texts(list(list("w", 1), list("b", 2))), c("w\x1f1", "b\x1f2"))
})

test_that("a 'lent' construction param is lent at any size, a plain small array is not", {
  v <- list(keys = c("a", "b"), kinds = rep(mojolearn:::.ml_value_kinds[["array"]], 2L), integers = c(2, 2))
  lent <- mojolearn:::.ml_lend(v, always = "a")
  flag <- mojolearn:::.ml_value_flags[["lent"]]
  expect_true(bitwAnd(as.integer(lent$kinds[[1L]]), flag) != 0L)
  expect_true(bitwAnd(as.integer(lent$kinds[[2L]]), flag) == 0L)
})

test_that("digest's encoder writes the core's structure text and lends the arrays inside", {
  parts <- mojolearn:::.ml_digest_parts(list(NULL, TRUE, 3L, "ab", as.raw(c(0, 1)), 1, list(k = c(1, 2))))
  expect_null(parts$whole)
  expect_identical(parts$structure, "l7;NTi3;s6162;b0001;f3ff0000000000000d1;s6b;a0;")
  expect_length(parts$items, 1L)
  expect_false(is.null(mojolearn:::.ml_digest_parts(c(1, 2))$whole))
})

test_that("an optimizer keeps its arrays and steps them; a class constant and a construction value read back", {
  opt <- sgd(list(c(0.5, -1, 0.25)), lr = 0.5)
  step(opt, list(c(0.25, 0.5, -0.5)))
  expect_equal(held_params(opt)[[1L]], c(0.375, -1.25, 0.5))
  expect_equal(attribute(opt, "momentum"), 0)
  expect_identical(attribute(constant_lr(), "kind"), "constant")
})
