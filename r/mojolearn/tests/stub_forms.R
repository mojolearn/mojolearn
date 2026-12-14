# SPDX-License-Identifier: Apache-2.0
#
# THE LIGHT FORMS TEST of the R adapter (lane w18-stub, 2026-12-12): the package installed against the STUB core library
# (src/capi/tests/stub/mojolearn_stub.c, built by tools/ops/adapter_forms.sh into a directory of its own and named by
# MOJOLEARN_LIB_DIR at R CMD INSTALL, as configure reads it for the real library). No estimator math, no fixture: what
# the adapter SENDS is checked in the stub's record of the call (stub.echo's TEXT output: R reaches no symbol outside
# the glue), what it READS in the canned answers of the stub's functions. Not a testthat file of tests/testthat (the
# suite's own run is unchanged):
#
#     Rscript r/mojolearn/tests/stub_forms.R
#
# What it cannot catch: anything the core computes or decides (that stays with the conformance cases).
library(testthat)
library(mojolearn)

stub_call <- function(path, arrays = list(), values = list()) {
  mojolearn:::.ml_function_outputs(path, arrays, values, list())
}

echo <- function(arrays = list(), values = list()) stub_call("stub.echo", arrays, values)$call

record_line <- function(record, head) {
  lines <- strsplit(record, "\n", fixed = TRUE)[[1L]]
  hit <- lines[startsWith(lines, paste0(head, " "))]
  if (length(hit) == 0L) stop(sprintf("no line '%s' in the record:\n%s", head, record))
  hit[[1L]]
}

has <- function(line, ...) all(vapply(c(...), function(p) grepl(p, line, fixed = TRUE), logical(1)))

test_that("the library is the stub", {
  rec <- echo()
  expect_true(startsWith(rec, "function stub.echo"))
})

test_that("arrays sent: a matrix as R holds it, every R type, ranks 0 to 3, text labels", {
  m <- matrix(c(1, 4, 2, 5, 3, 6), nrow = 2)  # rows (1 2 3), (4 5 6), column-major
  l <- record_line(echo(list(a = m)), "array a")
  # (R sends a matrix as ONE rank-2 strided descriptor of its own column-major doubles: byte strides 8, 16; the stub's
  # row0 proves the core reads it in R's order. lane w20-forms: the first run's expectation of layout=F was the test's)
  expect_true(has(l, "dtype=F64", "layout=strided", "rank=2 shape=2x3", "strides=8,16", "sum=21", "row0=1,2,3"),
              info = l)
  expect_true(has(record_line(echo(list(a = c(1L, 0L, 1L))), "array a"), "dtype=I32 ", "sum=2"))
  expect_true(has(record_line(echo(list(a = c(TRUE, FALSE, TRUE))), "array a"), "dtype=BOOL ", "sum=2"))
  expect_true(has(record_line(echo(list(a = as.raw(c(1, 0, 1)))), "array a"), "dtype=U8 ", "sum=2"))
  expect_true(has(record_line(echo(list(a = complex(real = c(1, 0, 1), imaginary = 0))), "array a"), "dtype=C128",
                  "sum=2"))
  expect_true(has(record_line(echo(list(a = structure(2.5, mojolearn_rank = 0L))), "array a"), "rank=0", "sum=2.5"))
  expect_true(has(record_line(echo(list(a = array(0:7 + 0, dim = c(2, 2, 2)))), "array a"), "rank=3 shape=2x2x2",
                  "sum=28"))
  expect_true(has(record_line(echo(list(a = c("x", "yy"))), "array a"), "dtype=TEXT", "texts=x|yy"))
  t <- as.POSIXct(c(0, 86400), origin = "1970-01-01", tz = "UTC")
  expect_true(has(record_line(echo(list(a = t)), "array a"), "dtype=DATETIME_F64", "unit=7"))
})

test_that("float32 and float16 values: sent in their dtype with no cast; a float32 output answered in one", {
  # (lane w22-r) R's float value (R/model.R `.ml_float`), made here from its IEEE bytes: as_float32 / as_float16 ask the
  # core's array_astype, which the stub does not serve. 1.5 and -2 as float32, and as float16 (0x3E00, 0xC000)
  f32 <- mojolearn:::.ml_float(writeBin(c(1.5, -2), raw(), size = 4L, endian = "little"), "mojolearn_float32")
  f16 <- mojolearn:::.ml_float(as.raw(c(0x00, 0x3e, 0x00, 0xc0)), "mojolearn_float16")
  expect_equal(length(f32), 2L)
  expect_equal(length(f16), 2L)
  expect_null(dim(f32))
  l <- record_line(echo(list(a = f32)), "array a")
  expect_true(has(l, "dtype=F32 ", "rank=1 shape=2", "strides=4", "sum=-0.5"), info = l)
  l <- record_line(echo(list(a = f16)), "array a")
  expect_true(has(l, "dtype=F16 ", "rank=1 shape=2", "strides=2", "sum=-0.5"), info = l)
  # a 2 x 3 float32 value, rows (1 2 3), (4 5 6), in R's column-major order: one descriptor of byte strides 4, 8
  m <- mojolearn:::.ml_float(writeBin(c(1, 4, 2, 5, 3, 6), raw(), size = 4L, endian = "little"), "mojolearn_float32",
                             c(2L, 3L))
  expect_equal(dim(m), c(2L, 3L))
  expect_equal(length(m), 6L)
  l <- record_line(echo(list(a = m)), "array a")
  expect_true(has(l, "dtype=F32 ", "rank=2 shape=2x3", "strides=4,8", "sum=21", "row0=1,2,3"), info = l)
  # `[` takes the elements' bytes, as R picks them from a matrix: column 2, then row 2
  expect_true(inherits(m[, 2], "mojolearn_float32"))
  expect_identical(as.vector(unclass(m[, 2])), writeBin(c(2, 5), raw(), size = 4L, endian = "little"))
  expect_identical(as.vector(unclass(m[2, ])), writeBin(c(4, 5, 6), raw(), size = 4L, endian = "little"))
  expect_equal(dim(m[, 2:3, drop = FALSE]), c(2L, 2L))
  # a call given a float value answers its float32 outputs in one: a DST (stub.ranks r2, float32 2 x 3, written
  # column-major) and a RESULT field (stub.dtypes f32); its float64 outputs stay doubles
  r <- stub_call("stub.ranks", list(a = f32))
  expect_true(inherits(r$r2, "mojolearn_float32"))
  expect_equal(dim(r$r2), c(2L, 3L))
  expect_equal(readBin(as.vector(unclass(r$r2)), "double", n = 6L, size = 4L, endian = "little"), c(1, 4, 2, 5, 3, 6))
  expect_equal(as.numeric(r$r1), c(1, 2, 3))
  expect_false(inherits(r$r1, "mojolearn_float"))
  d <- stub_call("stub.dtypes", list(a = f32))
  expect_true(inherits(d$f32, "mojolearn_float32"))
  expect_equal(readBin(as.vector(unclass(d$f32)), "double", n = 2L, size = 4L, endian = "little"), c(1.5, -2))
  expect_equal(as.numeric(d$f64), c(1.5, -2))
})

test_that("values sent: numbers, integers, text, logical, NULL, tuples", {
  rec <- echo(values = list(alpha = 0.5, n = 3L, name = "hi", flag = TRUE, pair = c(1, 2)))
  expect_true(has(record_line(rec, "value alpha"), "number=0.5"))
  expect_true(has(record_line(rec, "value n"), "kind=INT", "integer=3"))
  expect_true(has(record_line(rec, "value name"), "kind=TEXT", "text=hi"))
  expect_true(has(record_line(rec, "value flag"), "kind=BOOL"))
  expect_true(has(record_line(rec, "value pair"), "sum=3"))
})

test_that("every dtype read", {
  d <- stub_call("stub.dtypes")
  expect_equal(as.numeric(d$f32), c(1.5, -2))
  expect_equal(as.numeric(d$f64), c(1.5, -2))
  expect_equal(as.numeric(d$i32), c(7, -3))
  expect_equal(as.numeric(d$u8), c(0, 255))
  expect_equal(as.numeric(d$i8), c(-128, 127))
  expect_equal(as.numeric(d$u16), c(0, 65535))
  expect_equal(as.logical(d$bool), c(TRUE, FALSE))
  expect_equal(as.complex(d$c128), complex(real = c(1, 3), imaginary = c(2, -4)))
  expect_equal(d$text, c("a", "bc", ""))
  expect_false(is.null(d$datetime))
  expect_false(is.null(d$timedelta))
  expect_true(is.null(d$none) || length(d$none) == 0L)
})

test_that("scalar, dst, absent, rank 3 column-major, zero width", {
  r <- stub_call("stub.ranks")
  expect_equal(r$r0, 1.5)
  expect_equal(as.numeric(r$r1), c(1, 2, 3))
  expect_equal(unname(r$r2), matrix(c(1, 4, 2, 5, 3, 6), nrow = 2))
  expect_equal(dim(r$r3), c(2L, 2L, 2L))
  expect_equal(r$r3[2, 2, 2], 7)
  expect_equal(r$r3[1, 1, 2], 1)  # element (0, 0, 1) of the row-major 0 .. 7
  expect_true(is.null(r$absent))
  expect_equal(dim(r$zw), c(2L, 0L))
})

test_that("nested, sparse, byte strings, label forms", {
  n <- stub_call("stub.nested")
  expect_equal(as.numeric(n$a[[1L]]), c(1, 2))
  expect_equal(n$a[[2L]], "x")
  expect_equal(n$b$k, 7)
  expect_false(is.null(stub_call("stub.sparse")$m))
  items <- stub_call("stub.bytes")$items
  expect_equal(length(items), 2L)
  expect_equal(as.integer(items[[1L]]), c(97L, 0L, 98L))
  expect_equal(length(items[[2L]]), 0L)
  l <- stub_call("stub.labels")
  expect_equal(l$fixed, c("cat", "dog"))
  expect_equal(l$objects, c("cat", "dog"))
})

test_that("a state handle, warnings, every error class word", {
  # the core's form of a function's NEW state (lane w22-tools): a scalar int64 handle word, which the generated function
  # adopts by its handle_family (the dynamic call answers the word; this test frees nothing: R exposes no free by word)
  model <- stub_call("stub.state")$model
  expect_true(is.numeric(model) && length(model) == 1L && model > 0)
  seen <- list()
  value <- withCallingHandlers(stub_call("stub.warn")$value, warning = function(w) {
    seen[[length(seen) + 1L]] <<- list(class = class(w)[[1L]], text = conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  expect_equal(value, 1)
  expect_equal(vapply(seen, `[[`, "", "class"), c("UserWarning", "RuntimeWarning"))
  expect_equal(vapply(seen, `[[`, "", "text"), c("stub warning one", "stub warning two"))
  for (word in c("ValueError", "TypeError", "KeyError", "IndexError", "AttributeError", "NotImplementedError",
                 "RuntimeError", "NotFittedError", "MemoryError", "UnsupportedModel")) {
    e <- tryCatch(stub_call("stub.refuse", values = list(kind = word)), error = function(e) e)
    expect_true(inherits(e, word) && inherits(e, "mojolearn_error"), info = word)
    expect_true(grepl(paste("stub refusal of kind", word), conditionMessage(e), fixed = TRUE), info = word)
  }
  e <- tryCatch(stub_call("stub.refuse", values = list(kind = "", field = TRUE)), error = function(e) e)
  expect_true(inherits(e, "mojolearn_error"))
  expect_equal(e$stub_field, "forty-two")
})

test_that("a refused set_params leaves the state", {
  m <- k_means(n_clusters = 3)
  expect_error(set_params(m, n_clusters = "refuse"), class = "ValueError")
  expect_equal(as.numeric(get_params(m)$n_clusters), 3)
  # (R's set_params returns a NEW model and leaves `m` as it was, R's value semantics, documented in R/model.R; lane
  # w20-forms: the first version dropped the returned model, the test's defect)
  m5 <- set_params(m, n_clusters = 5)
  expect_equal(as.numeric(get_params(m5)$n_clusters), 5)
  expect_equal(as.numeric(get_params(m)$n_clusters), 3)
})

# THE SIZING CALL: mojolearn_function_call_form takes no data, so each array's real rank, shape and ELEMENT dtype must
# reach it in its word (every R array is described: its bare MOJOLEARN_LAYOUT_STRIDED word was read as float32)
test_that("the sizing call carries each array's dtype", {
  for (case in list(list(matrix(c(TRUE, FALSE, FALSE, TRUE, TRUE, TRUE), nrow = 2), "BOOL", "rank=2 shape=2x3"),
                    list(c(1, 2, 3, 4), "F64", "rank=1 shape=4"), list(c(1L, 2L), "I32", "rank=1 shape=2"))) {
    echo(list(a = case[[1L]]))
    l <- record_line(stub_call("stub.form")$call, "array a")
    expect_true(has(l, paste0("dtype=", case[[2L]]), case[[3L]]), info = l)
  }
})

test_that("keywords: absent against empty, 2L against 2, NaN bits, a dictionary of number values", {
  rec <- echo(list(a = numeric(0)))
  expect_true(has(record_line(rec, "array a"), "rank=1 shape=0"))
  expect_false(grepl("array b", rec, fixed = TRUE))
  rec <- echo(values = list(items = numeric(0), nothing = NULL))
  expect_false(grepl("kind=NONE", record_line(rec, "value items"), fixed = TRUE))
  expect_true(has(record_line(rec, "value nothing"), "kind=NONE"))
  rec <- echo(values = list(i = 2L, f = 2))
  expect_true(has(record_line(rec, "value i"), "kind=INT", "integer=2"))
  expect_true(has(record_line(rec, "value f"), "kind=FLOAT", "number=2 "))
  payload <- readBin(as.raw(c(0x01, 0, 0, 0, 0, 0, 0xf8, 0x7f)), "double", size = 8L, endian = "little")
  rec <- echo(values = list(nan = NaN, payload = payload, zero = -0))
  expect_true(has(record_line(rec, "value nan"), "bits=7ff8000000000000"))
  expect_true(has(record_line(rec, "value payload"), "bits=7ff8000000000001"))
  expect_true(has(record_line(rec, "value zero"), "bits=8000000000000000"))
  # (R's only map is a named list, its keys names: a numeric-key dictionary is not an R form; the core reads a
  # name that spells a number by the NAMES word, header MOJOLEARN_TREE_DICT)
  l <- record_line(echo(values = list(numbers = list(a = 1, b = 2))), "value numbers")
  expect_true(has(l, "t:a=n:1;", "t:b=n:2;"), info = l)
  expect_false(grepl("=t:", sub(".*map=", "", l), fixed = TRUE))
})

test_that("a fit's y [n] against [n, 1]", {
  X <- matrix(1, nrow = 3, ncol = 2)
  m <- fit(linear_regression(), X, c(1, 2, 3))
  expect_true(has(record_line(stub_call("stub.last")$call, "array y"), "rank=1 shape=3"))
  m <- fit(linear_regression(), X, matrix(c(1, 2, 3), ncol = 1))
  expect_true(has(record_line(stub_call("stub.last")$call, "array y"), "rank=2 shape=3x1"))
})

test_that("a model from bytes and from a path reaches the core as the same bytes", {
  m <- k_means(n_clusters = 2L)
  bytes <- save_model(m)
  a <- load_model(bytes, "KMeans")
  rec_bytes <- stub_call("stub.last")$call
  path <- tempfile(fileext = ".bin")
  save_model(m, path)
  b <- load_model(path, "KMeans")
  rec_path <- stub_call("stub.last")$call
  unlink(path)
  expect_true(startsWith(rec_bytes, "load ") && grepl("class=KMeans", rec_bytes, fixed = TRUE), info = rec_bytes)
  expect_identical(rec_bytes, rec_path)
})

test_that("handles: a function's new state above 2^53 is its exact word, freed once; a freed or unknown one refused", {
  counts <- function() {
    c <- stub_call("stub.counts")
    c(as.numeric(c$live), as.numeric(c$double_frees))
  }
  before <- counts()
  word <- stub_call("stub.big_state")$model
  expect_true(inherits(word, "mojolearn_int64") && length(word) == 8L, info = class(word))
  model <- mojolearn:::.ml_new_state_model(.Call(mojolearn:::C_ml_adopt_state, 0, word, ""), NULL)
  expect_equal(model$estimator, "KMeans")
  expect_equal(counts(), before + c(1, 0))
  rm(model)
  invisible(gc())
  expect_equal(counts(), before)  # freed by its finalizer, exactly once
  expect_error(mojolearn:::.ml_wrap_state(.Call(mojolearn:::C_ml_adopt_state, 0, 12345, ""), NULL))
})

# (wave 32, as python_capi/tests/test_stub_forms.py and go stub_forms_test.go) THE ONE-CALL CONSTRUCTION
# (`.ml_construct`'s block and x, the glue's ml_new_block, mojolearn_estimator_new_with_block): the named block arrays,
# a construct_input's items, x and the values in one call. R reaches no stub symbol (stub_last_call / stub_live_states
# are read by the C, C++, Python and Julia forms tests), so this checks what R sees: the state is made and holds the
# values, an unnamed block is one call too, and a refused construction raises the core's ValueError (no model).
test_that("a construction with an array block and x is one call", {
  w <- matrix(c(1, 3, 2, 4), nrow = 2)
  m <- mojolearn:::.ml_construct("KMeans", list(n_clusters = 4L),
                                 arrays = list(weights = w, bias = c(5L, 6L, 7L)),
                                 x = matrix(c(1, 2, 3), nrow = 1))
  expect_false(is.null(m$state))
  expect_equal(as.numeric(get_params(m)$n_clusters), 4)
  u <- mojolearn:::.ml_construct("KMeans", list(n_clusters = 2L), input = list(w), input_name = "")
  expect_false(is.null(u$state))
  expect_error(mojolearn:::.ml_construct("KMeans", list(n_clusters = "refuse"), arrays = list(weights = w)),
               class = "ValueError")
})
