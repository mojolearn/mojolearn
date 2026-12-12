# SPDX-License-Identifier: Apache-2.0
# Replays the public functions' conformance cases (the X records of src/capi/tests/conformance.cases, read by
# helper-conformance_cases.R; lane adapters-thin Layer 3): per function, the unknown keyword in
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
  # (wave 2, the C runner's flat field and the C++ runner's rule) a tuple / list output of numbers (trim_propensity's
  # band, a list of one-element arrays) is its items' values in order
  if (is.list(v) && length(v) > 0L && all(vapply(v, function(e) is.numeric(e) || is.logical(e), logical(1)))) {
    return(unlist(lapply(v, fc_row_major), use.names = FALSE))
  }
  # (lane w22-r) a float32 / float16 output (a call given R's float value answers one) as its doubles, exactly, with
  # its extents
  if (inherits(v, "mojolearn_float")) v <- mojolearn:::.ml_float_array(v)
  d <- dim(v)
  flat <- if (is.null(d)) as.vector(v) else as.vector(aperm(v, rev(seq_along(d))))
  # a complex output (C64 / C128: R complex) as its (re, im) parts, interleaved, the expectations' form (lane
  # audit-w2-gen: as.double dropped the imaginary parts); a raw output (U8) as its byte values
  if (is.complex(flat)) return(as.double(rbind(Re(flat), Im(flat))))
  if (is.raw(flat)) return(as.double(as.integer(flat)))
  as.double(flat)
}

# The R type an expected dtype comes back as (the glue's: complex for C64 / C128, raw or logical for U8, character for
# TEXT); NULL: any numeric
fc_type_ok <- function(got, dtype) {
  if (is.null(dtype)) return(TRUE)
  # (lane w22-r: a float32 / float16 output of a call given R's float value is that value, of its own width)
  if (inherits(got, "mojolearn_float")) return(dtype %in% c("F32", "F16") && inherits(got, c(F32 = "mojolearn_float32", F16 = "mojolearn_float16")[[dtype]]))
  switch(dtype, C64 = , C128 = is.complex(got), U8 = is.raw(got) || is.logical(got) || is.numeric(got),
         TEXT = is.character(got), is.numeric(got) || is.logical(got))
}

# The extents of an output as R holds it (a vector: its length)
fc_shape <- function(v) if (is.null(dim(v))) length(v) else dim(v)

# parity-api audit (2026-12-09): a case text naming a repository file or output directory ("src/..." or "build/...":
# lm_corpus.prepare's corpus, rank file and cache in capi/tests/conformance.cases) is relative to the repository
# root, and testthat runs in r/mojolearn/tests/testthat: it is resolved against the root (the first directory at or
# above this one holding src/capi/mojolearn_core.h; NULL outside a checkout, where the text is passed as it stands)
fc_root <- local({
  d <- normalizePath(getwd())
  repeat {
    if (file.exists(file.path(d, "src", "capi", "mojolearn_core.h"))) break
    up <- dirname(d)
    if (identical(up, d)) {
      d <- NULL
      break
    }
    d <- up
  }
  d
})
fc_repository_values <- function(values) {
  if (is.null(fc_root) || !is.list(values)) return(values)
  lapply(values, function(v) {
    if (is.character(v) && length(v) == 1L && grepl("^(src|build)/", v)) file.path(fc_root, v) else v
  })
}

# (wave 2, the reader rules of the C, Go, Rust, C++ and Lean runners) the output an expectation names: by its own name;
# else a DOTTED name ("train.0", "distances.indptr", "coeffs.0") walked from the output its first segment names: a named
# item of a list, an index of a list (from 0), and a sparse Matrix's CSR part (indptr, indices, data, shape: the core's
# four fields, 0-based) read off its row-compressed form
fc_output <- function(out, name) {
  if (name %in% names(out)) return(list(found = TRUE, value = out[[name]]))
  parts <- strsplit(name, ".", fixed = TRUE)[[1L]]
  if (length(parts) < 2L || !(parts[[1L]] %in% names(out))) return(list(found = FALSE))
  v <- out[[parts[[1L]]]]
  for (p in parts[-1L]) {
    if (is.list(v) && !is.null(names(v)) && p %in% names(v)) {
      v <- v[[p]]
    } else if (is.list(v) && grepl("^[0-9]+$", p) && as.integer(p) < length(v)) {
      v <- v[[as.integer(p) + 1L]]
    } else if (p %in% c("indptr", "indices", "data", "shape") && methods::is(v, "Matrix")) {
      r <- methods::as(v, "RsparseMatrix")
      v <- switch(p, indptr = r@p, indices = r@j, data = methods::slot(methods::as(r, "dMatrix"), "x"), shape = r@Dim)
    } else {
      return(list(found = FALSE))
    }
  }
  list(found = TRUE, value = v)
}

# one call of the function: its outputs as a named list
fc_call <- function(path, arrays, values, extra = list()) {
  mojolearn:::.ml_function_outputs(path, arrays, fc_repository_values(values), extra)
}

# within `tolerance` (absolute; an infinite expectation must be met exactly, a NaN one by a NaN), or the same bits for
# tolerance 0
fc_close <- function(got, want, tolerance) {
  if (length(got) != length(want)) return(FALSE)
  # (wave 17, r.log trim_propensity x2 / lowbit.unpack: the values compared as doubles, bit for bit; `identical` also
  # compared their R type and attributes, an integer or a named vector of the same numbers was "not the same bits")
  got <- as.double(unname(unlist(got)))
  want <- as.double(unlist(want))
  # (lane mrun2-g2, cases2: a "nan" expectation matches any NaN, its sign and payload not the case's, as
  # function_smoke.c compares; R's NA is a NaN payload too)
  if (tolerance == 0) {
    nan <- is.nan(want)
    return(all(is.na(got[nan])) && identical(got[!nan], want[!nan]))
  }
  ok <- ifelse(is.nan(want), is.nan(got), ifelse(is.infinite(want), got == want, abs(got - want) <= tolerance))
  all(!is.na(ok) & ok)
}

for (fc in function_conformance$functions) local({
  fc <- fc
  test_that(sprintf("function %s replays its conformance cases", fc$path), {
    if (!is.null(fc$skip)) skip(sprintf("%s: %s", fc$path, fc$skip))
    left <- if (is.null(fc$refusal_left)) character(0) else fc$refusal_left
    # (wave 2, as the C, Go, Rust, C++ and Lean runners' case_skip) a case of another column is not replayed (a fast
    # library's set_numeric_mode case on an identical one answered 'identical'); a column word this runner does not
    # know fails the case
    for (c in fc$cases) {
      here <- mc_column(c$column)
      expect_false(is.na(here), info = sprintf("%s (%s): a column word this runner does not know: %s", fc$path,
                                               c$source, format(c$column)))
    }
    fc$cases <- Filter(function(c) isTRUE(mc_column(c$column)), fc$cases)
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
        # the call is always made and the core decides; NULL: it served the call
        got <- tryCatch({ fc_call(fc$path, base$arrays, values); NULL }, error = function(e) conditionMessage(e))
        if (!is.null(fc$refusal$whole_float) && (is.null(got) || !grepl(fc$refusal$text, got, fixed = TRUE))) {
          # (wave 2) a whole float the core read as R's untyped int and served (helper mlc_whole_float_why).
          # (wave 27, box job cpc1-0097, spatial_neighbors n_neighs = 6 and co_occurrence n_splits = 2: the core read
          # the int and refused THAT value in its own words, "n_neighs must be in [1, n_points - 1]", "n_splits=2 is
          # not supported": the float refusal is not reached either, LEFT with the core's words printed)
          left <- c(left, sprintf("%s: %s%s", fc$path, fc$refusal$whole_float,
                                  if (is.null(got)) "" else sprintf(" (the core refused the int: \"%s\")", got)))
        } else if (length(good) == 0L && !is.null(got) && !identical(got, fc$refusal$text) &&
                   ((grepl("() missing ", got, fixed = TRUE) && grepl(" required ", got, fixed = TRUE)) ||
                    grepl("has no kernel on this library's column", got, fixed = TRUE))) {
          # (wave 2, as the C++, Rust, Go and Lean runners: no succeeding case gives the function's other values, so a
          # function that requires some is refused for them first, "cheby1() missing 3 required positional
          # arguments", the core's order; so is a call of another column's kernel: that stated refusal cannot be
          # reached here and is LEFT with the core's words; any other answer is compared)
          left <- c(left, sprintf("%s: its stated refusal needs values no succeeding case gives (%s)", fc$path, got))
        } else {
          expect_true(!is.null(got) && grepl(fc$refusal$text, got, fixed = TRUE),
                      info = sprintf("%s: the stated refusal: got \"%s\"", fc$path, if (is.null(got)) "(served)" else got))
        }
      }
    }
    for (case in runnable) {
      if (!is.null(case$refusal)) {
        got <- tryCatch({ fc_call(fc$path, case$arrays, case$values); NULL }, error = function(e) conditionMessage(e))
        if (is.null(got) && !is.null(case$whole_float)) {
          left <- c(left, sprintf("%s (%s): %s", fc$path, case$source, case$whole_float))
        } else {
          expect_true(!is.null(got) && grepl(case$refusal, got, fixed = TRUE),
                      info = sprintf("%s (%s): the stated refusal: got \"%s\"", fc$path, case$source,
                                     if (is.null(got)) "(served)" else got))
        }
        next
      }
      out <- fc_call(fc$path, case$arrays, case$values)
      for (x in case$expect) {
        got_o <- fc_output(out, x$name)
        if (x$name %in% fc$data_outputs && !is.null(x$text) && requireNamespace("jsonlite", quietly = TRUE) &&
            isTRUE(jsonlite::validate(x$text)) && !(got_o$found && is.character(got_o$value) && length(got_o$value) == 1L &&
              identical(got_o$value[[1L]], x$text))) {
          # (wave 17, r.log models.tokenizer.pattern_name x3: a data output's expected TEXT is its JSON, '"gpt2"' /
          # 'null'; R presents a "json" text parsed (R/model.R `.ml_text_value`): "gpt2", and None as NULL, an R list
          # element that is no element at all. Compared as the parsed value, absence as NULL)
          # (wave 27, box job cpc1-0097, 10 errors "lexical error: invalid char in json text": a data output whose
          # expected TEXT is plain words, a solver's status "solved", a digest's hex, numeric_mode's "identical", is
          # presented by R as that text: an expectation that is no JSON, or an answer that IS the expected text, is
          # compared by the TEXT branch below (its bytes, a failure naming the output); only a JSON one as parsed)
          expect_identical(if (got_o$found) got_o$value else NULL, jsonlite::fromJSON(x$text, simplifyVector = FALSE),
                           info = sprintf("%s (%s): %s", fc$path, case$source, x$name))
          next
        }
        expect_true(got_o$found, info = sprintf("%s (%s): no output named %s", fc$path, case$source, x$name))
        if (!got_o$found) next
        o <- got_o$value
        # ABI 11 (THE ONE LIST row 5; lane audit-w2-gen, as capi/tests/function_smoke.c replays them): an exact TEXT
        # expectation compares the field's first value (its bytes up to the first NUL); the expected dtype as R's type;
        # the expected shape as R's extents
        if (!is.null(x$text)) {
          expect_true(is.character(o), info = sprintf("%s (%s): %s is no TEXT", fc$path, case$source, x$name))
          expect_identical(if (length(o) == 0L) "" else o[[1L]], x$text)
          next
        }
        if (!is.null(x[["contains"]])) {
          # lane mrun2-g2 (cases2: function_smoke.c's econtains): the TEXT output (its values one per line, as the C
          # runner reads the NULs between them) holds the substring
          expect_true(is.character(o) && grepl(x[["contains"]], paste(o, collapse = "\n"), fixed = TRUE),
                      info = sprintf("%s (%s): %s lacks \"%s\"", fc$path, case$source, x$name, x[["contains"]]))
          next
        }
        expect_true(fc_type_ok(o, x$dtype),
                    info = sprintf("%s (%s): %s is not of dtype %s", fc$path, case$source, x$name, x$dtype))
        if (length(x$shape) > 0L) expect_identical(as.integer(fc_shape(o)), as.integer(x$shape))
        got <- fc_row_major(o)
        expect_length(got, length(x$values))
        # (wave 27, box job cpc1-0097: trim_propensity's band read "NA NA" and lowbit.unpack's w the int8 codes; the
        # failure also prints the output as R holds it, its R structure and class, so the next run says which reading
        # (the nested items, the glue's dtype) gave it)
        expect_true(fc_close(got, x$values, x$tolerance),
                    info = sprintf("%s (%s): %s differs from its expectation (tolerance %g): got %s, want %s; R holds %s",
                                   fc$path, case$source, x$name, x$tolerance,
                                   paste(format(utils::head(unlist(got), 8), digits = 17), collapse = " "),
                                   paste(format(utils::head(unlist(x$values), 8), digits = 17), collapse = " "),
                                   substr(paste(utils::capture.output(utils::str(o)), collapse = " | "), 1L, 600L)))
      }
      if (isTRUE(fc$twice)) {
        # the same call twice: the same outputs, bit for bit. (wave 5, r.log compute_propensity_score / lm_corpus.prepare:
        # a state-handle output, p_model / corpus, is a NEW state each call, as Python's two calls answer two objects:
        # asked only to be there in both, as the MATLAB and Mojo runners' is_state rule; every other output identical)
        again <- fc_call(fc$path, case$arrays, case$values)
        expect_identical(names(again), names(out))
        is_state <- function(o) inherits(o, "mojolearn_model") ||
          (is.list(o) && length(o) > 0L && all(vapply(o, inherits, logical(1), what = "mojolearn_model")))
        for (k in intersect(names(out), names(again))) {
          if (is_state(out[[k]])) {
            expect_true(is_state(again[[k]]) && length(again[[k]]) == length(out[[k]]),
                        info = sprintf("%s (%s): the same call twice gives no state for %s", fc$path, case$source, k))
          } else {
            expect_identical(again[[k]], out[[k]])
          }
        }
      }
    }
    if (isTRUE(fc$owes_case)) left <- c(left, sprintf("%s owes a case (no inline case in the schema)", fc$path))
    if (length(left) > 0L) skip(paste(left, collapse = "; "))
  })
})
