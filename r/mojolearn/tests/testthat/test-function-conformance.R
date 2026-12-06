# SPDX-License-Identifier: Apache-2.0
# Replays the public functions' conformance cases (capi/tests/function_conformance.json, their cases INLINE since lane
# P3-W1B; as R data in helper-function_conformance_generated.R, lane A2-R): per function, the unknown keyword in
# Python's words, the refusal the schema states, every inline case (refused with its exact text, or each expected
# output by name within its tolerance, 0 meaning the same bits, as capi/tests/function_smoke.c compares them), and the
# same call twice giving the same outputs. A function the C library does not serve, or R does not offer, is a skip
# with its reason; so is a case R cannot pass as given.

test_that("the function conformance cases are of the package's schema", {
  expect_identical(function_conformance$schema_hash, mojolearn:::.ml_schema_hash)
})

# an output read row-major (the order of the expectations): a vector as it is; a matrix or an R array with its last
# axis varying fastest
fc_row_major <- function(v) {
  d <- dim(v)
  if (is.null(d)) as.double(as.vector(v)) else as.double(as.vector(aperm(v, rev(seq_along(d)))))
}

# one call of the function: its outputs as a named list
fc_call <- function(path, arrays, values, extra = list()) {
  mojolearn:::.ml_function_outputs(path, arrays, values, extra)
}

# within `tolerance` (absolute; an infinite expectation must be met exactly, a NaN one by a NaN), or the same bits for
# tolerance 0
fc_close <- function(got, want, tolerance) {
  if (tolerance == 0) return(identical(got, want))
  if (length(got) != length(want)) return(FALSE)
  ok <- ifelse(is.nan(want), is.nan(got), ifelse(is.infinite(want), got == want, abs(got - want) <= tolerance))
  all(!is.na(ok) & ok)
}

for (fc in function_conformance$functions) local({
  fc <- fc
  test_that(sprintf("function %s replays its conformance cases", fc$path), {
    if (!is.null(fc$skip)) skip(sprintf("%s: %s", fc$path, fc$skip))
    left <- character(0)
    runnable <- Filter(function(c) is.null(c$skip), fc$cases)
    left <- c(left, vapply(Filter(function(c) !is.null(c$skip), fc$cases), function(c) c$skip, character(1)))
    # the arrays and values of the first case that succeeds: the call the keyword checks are made on (a refusal of a
    # value is met after the arrays' keys, gen_function_schema.py conformance_entry)
    good <- Filter(function(c) is.null(c$refusal), runnable)
    base <- if (length(good) > 0L) good[[1L]] else list(arrays = list(), values = list())
    if (fc$required_arrays > 0L && length(good) == 0L) {
      left <- c(left, sprintf("%s takes %d arrays and has no succeeding case to take them from: the unknown keyword and the stated refusal are not replayed",
                              fc$path, fc$required_arrays))
    } else {
      expect_error(fc_call(fc$path, base$arrays, base$values, list(bogus = TRUE)), fc$unknown_keyword, fixed = TRUE)
      if (!is.null(fc$refusal)) {
        values <- base$values
        values[fc$refusal$param] <- list(fc$refusal$value)
        expect_error(fc_call(fc$path, base$arrays, values), fc$refusal$text, fixed = TRUE)
      }
    }
    for (case in runnable) {
      if (!is.null(case$refusal)) {
        expect_error(fc_call(fc$path, case$arrays, case$values), case$refusal, fixed = TRUE)
        next
      }
      out <- fc_call(fc$path, case$arrays, case$values)
      for (x in case$expect) {
        expect_true(x$name %in% names(out), info = sprintf("%s (%s): no output named %s", fc$path, case$source, x$name))
        got <- fc_row_major(out[[x$name]])
        expect_length(got, length(x$values))
        expect_true(fc_close(got, x$values, x$tolerance),
                    info = sprintf("%s (%s): %s differs from its expectation (tolerance %g)", fc$path, case$source,
                                   x$name, x$tolerance))
      }
      if (isTRUE(fc$twice)) {
        # the same call twice: the same outputs, bit for bit
        expect_identical(fc_call(fc$path, case$arrays, case$values), out)
      }
    }
    if (isTRUE(fc$owes_case)) left <- c(left, sprintf("%s owes a case (no inline case in the schema)", fc$path))
    if (length(left) > 0L) skip(paste(left, collapse = "; "))
  })
})
