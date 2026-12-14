# SPDX-License-Identifier: Apache-2.0
# lane adapt2: one light case per second-wave form (tools/ops/adapter_templates/offer.py names each)

test_that("a list of tuples is ONE TREE value (lane thin8-g2: tuple_texts deleted)", {
  v <- mojolearn:::.ml_values("KMeans", list(named = list(list("w", 1), list("b", 2))), readings = NULL)
  expect_identical(bitwAnd(as.integer(v$kinds[[1L]]), 255L), 16L)
})

# (lane adopt-r-matlab: the test of `.ml_lend` is deleted with it: R offers no value lent since core-forms B5)

test_that("digest's value is ONE TREE with the leaf kinds; its arrays are the items list", {
  t <- mojolearn:::.ml_digest_tree(list(NULL, TRUE, 3L, "ab", as.raw(c(0, 1)), 1, list(k = c(1, 2))))
  kinds <- t$words[seq(1L, length(t$words), by = 2L)] %% 256
  # LIST, None, bool, int, str, BYTES (24), float, DICT, its key, its ARRAY (23, item 0)
  expect_equal(kinds, c(20, mojolearn:::.ml_value_kinds[["None"]], mojolearn:::.ml_value_kinds[["bool"]],
                        mojolearn:::.ml_value_kinds[["int"]], mojolearn:::.ml_value_kinds[["str"]], 24,
                        mojolearn:::.ml_value_kinds[["float"]], 22, mojolearn:::.ml_value_kinds[["str"]], 23))
  # (lane w51-adapters, job 0105: thin4-g2 sends a BYTES leaf's bytes RAW, `raws` by node, and the core writes their
  # hex; the hex text written here was deleted with it, so the node's text is empty)
  expect_identical(t$raws[[6L]], as.raw(c(0, 1)))
  expect_identical(t$texts[[6L]], "")
  expect_length(t$items, 1L)
})

test_that("an optimizer keeps its arrays and steps them; a class constant and a construction value read back", {
  opt <- sgd(list(c(0.5, -1, 0.25)), lr = 0.5)
  # (lane fix-julia-r: an optimizer's `step` is R's `step_model`, stats::step left unmasked: r_template.py R_BASE_NAMES)
  step_model(opt, list(c(0.25, 0.5, -0.5)))
  expect_equal(held_params(opt)[[1L]], c(0.375, -1.25, 0.5))
  expect_equal(attribute(opt, "momentum"), 0)
  # (wave 64, box job cpc1-0006 test-second-wave.R:31: "argument "peak_lr" is missing": ConstantLR's peak_lr is
  # required, as Python's ConstantLR(peak_lr, ...) and the core's schema (src/core/schema/nn_schedule.json, "required"
  # since 06700fd27b) have it; the MATLAB and Julia tests pass peak_lr = 0.1 too. Was constant_lr() with no rate)
  expect_identical(attribute(constant_lr(peak_lr = 0.1), "kind"), "constant")
})
