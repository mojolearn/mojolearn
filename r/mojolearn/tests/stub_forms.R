# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# THE LIGHT FORMS TEST of the R adapter (lane w18-stub, 2026-12-12): the package installed against the STUB core library
# (src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own and named by
# MOJOLEARN_LIB_DIR, which the package reads when it loads, R/library.R; this file and stub_forms_typed.R are left out
# of the source tarball by .Rbuildignore, so R CMD check never runs them). No estimator math, no fixture: what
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

# A package a forms case needs: absent, the case FAILS naming it (never a silent skip: a skipped case reads as green
# and tests nothing). TRUE when it is there.
need <- function(pkg) {
  if (requireNamespace(pkg, quietly = TRUE)) return(TRUE)
  fail(sprintf("the R forms test needs the package %s, which is not installed", pkg))
  FALSE
}

# The same, for a case that needs the package from its first line: absent, the case stops RED naming it.
needs <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) stop(sprintf("the R forms test needs the package %s, which is not installed", pkg))
  invisible(TRUE)
}

# The exact decimal text of a little-endian 8-byte unsigned word (a state handle), in base R alone: the word built
# digit group by digit group (base 10^4 limbs, each step exact in a double), never through a double of the whole.
u64_text <- function(raw8) {
  limbs <- 0
  for (byte in rev(as.integer(raw8))) {
    carry <- byte
    for (i in seq_along(limbs)) {
      v <- limbs[[i]] * 256 + carry
      limbs[[i]] <- v %% 10000
      carry <- v %/% 10000
    }
    while (carry > 0) {
      limbs <- c(limbs, carry %% 10000)
      carry <- carry %/% 10000
    }
  }
  limbs <- rev(limbs)
  paste0(sprintf("%d", limbs[[1L]]), paste(sprintf("%04d", limbs[-1L]), collapse = ""))
}

# THE EXACT DECIMAL TEXTS of a 64-bit integer answer (core/schema/int_ranges/int_ranges.json: a bit64::integer64 where
# bit64 is installed, else its decimal texts; never a double), in R's column-major order. bit64's own text, not the
# glue's, so the check does not read the answer with the code that made it.
int_text <- function(x) {
  if (inherits(x, "integer64")) return(as.character(x))
  if (is.character(x)) return(as.vector(x))
  stop(sprintf("a 64-bit integer answer came as %s (%s), neither a bit64::integer64 nor its decimal text",
               class(x)[[1L]], typeof(x)))
}

# R's numbers of an integer answer (exact below 2^53), its dim kept: the package's own reading of one.
num <- function(x) mojolearn:::.ml_whole(x, "a forms test value")

# Doubles whose 8 bytes are the int64 words given as little-endian bytes, 8 per word (the glue's carrier's attr
# "ml_int64", or a dst the core wrote as int64), made in base R.
words_of <- function(...) {
  bytes <- as.raw(c(...))
  readBin(bytes, "double", n = length(bytes) %/% 8L, size = 8L, endian = "little")
}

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
  # (a logical goes as R holds it, its 4-byte storage with the NA flag, and the core decides: was copied to one-byte
  # BOOL by the glue, deleted with the value rules; agent task w281)
  expect_true(has(record_line(echo(list(a = c(TRUE, FALSE, TRUE))), "array a"), "dtype=BOOL32 ", "flags=4", "sum=2"))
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
  # lane w712a: a list of models' names described with their byte count, so one may hold the unit separator; a list of
  # tuples one nested value
  steps <- list(list("a\x1fb", "drop"), list("c", "drop"))
  rec <- echo(values = list(steps = steps, pairs = list(list(1L, "w"), list(2L, "b"))))
  expect_true(has(record_line(rec, "value steps"), "kind=ESTIMATOR_LIST", "count=2 bytes=6"))
  expect_true(has(record_line(rec, "value pairs"), "kind=TREE", "count=7"))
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
  expect_identical(int_text(n$b$k), "7")  # (a nested int64 field: answered by its key, exact)
  expect_false(is.null(stub_call("stub.sparse")$m))
  items <- stub_call("stub.bytes")$items
  expect_equal(length(items), 2L)
  expect_equal(as.integer(items[[1L]]), c(97L, 0L, 98L))
  expect_equal(length(items[[2L]]), 0L)
  l <- stub_call("stub.labels")
  expect_equal(l$fixed, c("cat", "dog"))
  expect_equal(l$objects, c("cat", "dog"))
})

test_that("an int64 output has its schema range's type: 2^53 + 1 exact, a 32-bit name an R integer, never a double", {
  # (core/schema/int_ranges/int_ranges.json: a 64-bit integer is a bit64::integer64 where bit64 is installed, else its
  # decimal texts; a name its definition bounds to 32 bits an R integer; the same type whatever the values)
  r <- stub_call("stub.int64")
  for (k in c("big", "rows")) {
    expect_false(is.double(r[[k]]) && !inherits(r[[k]], "integer64"), info = k)
  }
  expect_identical(int_text(r$big), c("9007199254740993", "-9007199254740993"))
  expect_identical(r$n_iter_, 3L)
  # a matrix keeps its dim and R's column-major order of the core's row-major 0, 1, 2, 2^53 + 1
  expect_identical(dim(r$rows), c(2L, 2L))
  expect_identical(int_text(r$rows), c("0", "2", "1", "9007199254740993"))
  if (need("bit64")) expect_true(inherits(r$big, "integer64"), info = class(r$big))
  # R's numbers of it are refused past 2^53, never rounded
  expect_error(num(r$big), "past 2^53", fixed = TRUE)
  # an int64 scalar past 2^53 with no exact word kept is refused in words, never answered as the rounded 2^53
  expect_error(stub_call("stub.int64_rounded"), "no exact int64", fixed = TRUE)
})

test_that("CSR round trip: the column indices are R integers (positions), indptr exact int64, the same values back", {
  # (core/schema/int_ranges/int_ranges.json "r_int32": "indices" is a position in every output that has it, an R
  # integer; indptr counts stored elements, 64-bit exact)
  s <- stub_call("stub.sparse")$m
  expect_identical(s$indices, c(0L, 2L, 1L))
  expect_identical(int_text(s$indptr), c("0", "2", "3"))
  expect_equal(num(s$shape), c(2, 3))
  expect_equal(num(s$indices), c(0, 2, 1))
  rec <- echo(list(a = s$indices))
  expect_true(has(record_line(rec, "array a"), "dtype=I32", "rank=1 shape=3", "sum=3"), info = rec)
  if (need("bit64")) {
    rec <- echo(list(b = s$indptr))
    expect_true(has(record_line(rec, "array b"), "dtype=I64", "rank=1 shape=3", "sum=5"), info = rec)
  }
  # lane w791: the answer goes back in as it is (splu's L and U to splu_solve), and so does a matrix of the package
  if (need("Matrix")) {
    rec <- echo(list(a = s))
    expect_true(has(record_line(rec, "array a"), "layout=sparse", "format=csr", "rows=2", "cols=3", "nnz=3"), info = rec)
    g <- Matrix::sparseMatrix(i = c(1, 1, 2), j = c(1, 3, 2), x = c(1, 2, 3), dims = c(2, 3))
    rec <- echo(list(a = g))
    expect_true(has(record_line(rec, "array a"), "layout=sparse", "format=csc", "rows=2", "cols=3", "nnz=3"), info = rec)
  }
})

test_that("a position is an R integer that indexes R's vectors and matrices; past 2^31 - 1 it is refused in words", {
  # (decided 2026-12-16: R indexes by integers, x[bit64::as.integer64(2)] is numeric(0) with no error, so every
  # position is an R integer whatever its values; an R vector has at most 2^31 - 1 elements)
  X <- matrix(c(10, 20, 30, 40, 50, 60, 70, 80), ncol = 1)
  # a splitter's split: the (train, test) pairs the core answers as "<j>.0" / "<j>.1", named by the method's pairs
  folds <- split_model(k_fold(n_splits = 2), X)
  expect_length(folds, 2L)
  train <- folds[[1L]][[1L]]
  test <- folds[[1L]][[2L]]
  expect_true(is.integer(train), info = class(train))
  expect_true(is.integer(test), info = class(test))
  expect_identical(train, c(4L, 5L, 6L, 7L))  # (the canned kfold_split values, as the core writes them)
  expect_equal(X[train, 1L], c(40, 50, 60, 70))
  expect_identical(test, c(0L, 1L, 2L, 3L))
  expect_equal(X[test[-1L], 1L], c(10, 20, 30))
  # kneighbors' indices (a position name): an R integer matrix whose rows index X
  m <- fit(nearest_neighbors(n_neighbors = 2), matrix(1, nrow = 3, ncol = 1))
  nb <- kneighbors(m, matrix(1, nrow = 2, ncol = 1))
  expect_true(is.integer(nb$indices) && is.matrix(nb$indices), info = class(nb$indices))
  expect_equal(X[nb$indices[2L, ], 1L], c(20, 30))
  # an int64 output the core writes into the caller's dst (ml_result's own words): exact, then an R integer by its name
  e <- fit(extra_trees_classifier(), matrix(c(1, 2, 3, 4), ncol = 2), c(0, 1))
  leaves <- apply_model(e, matrix(c(1, 2, 3, 4), ncol = 2))
  expect_true(is.integer(leaves), info = class(leaves))
  expect_identical(dim(leaves), c(2L, 2L))
  expect_identical(as.vector(leaves), c(1L, 2L, 3L, 4L))  # (the stand-in writes 1, 2, .. into the dst's bytes)
  expect_equal(X[leaves[, 2L], 1L], c(30, 40))
  # past 2^31 - 1 (3e9, bytes 00 5E D0 B2 00 00 00 00): refused in words, never rounded, for a position name, a
  # position by its method's mark, and a splitter's pair side
  big <- words_of(0, 0x5E, 0xD0, 0xB2, 0, 0, 0, 0)
  expect_error(mojolearn:::.ml_int_answer(structure(3e9, ml_int64 = big), "indices"),
               "indices holds 3000000000, outside the 32-bit range of R's integer", fixed = TRUE)
  expect_error(mojolearn:::.ml_int_answer(structure(big, ml_int64 = TRUE), "", position = TRUE),
               "a position output holds 3000000000, outside the 32-bit range", fixed = TRUE)
  pair <- structure(list(`0.0` = structure(3e9, ml_int64 = big), `0.1` = structure(1, ml_int64 = words_of(1, 0, 0, 0,
                                                                                                         0, 0, 0, 0))),
                    ml_form = c(1L, 0L))
  expect_error(mojolearn:::.ml_result_read(pair, pairs = c("train", "test")),
               "train holds 3000000000, outside the 32-bit range", fixed = TRUE)
  # a function's unnamed items (a list output's folds) take their output's name and mark
  folds_fn <- mojolearn:::.ml_int_outs(list(structure(2, ml_int64 = words_of(2, 0, 0, 0, 0, 0, 0, 0))), "train",
                                       position = TRUE)
  expect_identical(folds_fn, list(2L))
  # a 64-bit name keeps its exact type: an unnamed item of a non-position output is not narrowed
  kept <- mojolearn:::.ml_int_outs(list(structure(2, ml_int64 = words_of(2, 0, 0, 0, 0, 0, 0, 0))), "train")
  expect_false(is.integer(kept[[1L]]), info = class(kept[[1L]]))
})

test_that("RandomStream permutation(n) is positions: an R integer, and x[permutation(n)] returns all n elements", {
  # (core/schema/randstream.json: its output "values" is marked positions, so the core writes it in the state's index
  # base, 1 for R, and R answers it as an integer by the method's position_outputs; the stand-in answers as the core
  # does a 1-based state)
  x <- c(10, 20, 30, 40, 50)
  p <- permutation(random_stream(seed = 1), x = length(x))
  expect_true(is.integer(p), info = class(p))
  expect_length(p, length(x))
  shuffled <- x[p]
  expect_length(shuffled, length(x))
  expect_false(anyNA(shuffled))
  expect_equal(sort(shuffled), x)
  expect_identical(sort(p), seq_along(x))
})

test_that("row positions R gives go as R holds them, from 1: OrderedRMSE fit(permutation = p) of permutation(n)", {
  # (2026-12-16: positions a user gives follow the base of the ones they receive; core/schema/gbdt.json marks fit's
  # permutation "positions" and the core takes R's base 1 from it once (core/index_base.mojo index_base_take), so R
  # neither shifts nor checks it: the stand-in's record shows the 1-based values R sent)
  p <- permutation(random_stream(seed = 1), x = 5L)
  X <- matrix(as.double(1:10), nrow = 5)
  m <- fit(ordered_rmse(), X, as.double(1:5), permutation = p)
  rec <- stub_call("stub.last")$call
  expect_true(has(record_line(rec, "value permutation"), "sum=15"), info = rec)  # 3 + 1 + 5 + 2 + 4, not 0 + .. + 4
  expect_false(is.null(m$state))
})

test_that("spatial_autocorr's genes go and come as R counts them, from 1 (first and last column of X)", {
  # (2026-12-16: core/schema/functions/graph.json marks spatial_autocorr's genes "positions" in and out; R sends them as
  # it holds them with "__index_base__" 1, and the core takes the 1 off once and adds it to the answer, so R neither
  # shifts nor checks: the stand-in's record shows the 1-based values R sent. The refusals of 0, p + 1 and a negative,
  # and the omitted genes, are the core's: tests/native/spatial_autocorr_genes_base_check.mojo)
  X <- matrix(as.double(1:12), nrow = 4, dimnames = list(NULL, c("g1", "g2", "g3")))
  conn <- matrix(c(0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0), nrow = 4)
  out <- spatial_autocorr(X, conn, genes = c(1L, ncol(X)))
  rec <- stub_call("stub.last")$call
  expect_true(has(record_line(rec, "array genes"), "dtype=I32", "rank=1 shape=2", "sum=4"), info = rec)  # 1 + 3
  expect_true(has(record_line(rec, "value __index_base__"), "integer=1"), info = rec)
  expect_true(is.integer(out$genes), info = class(out$genes))
})

test_that("spatial_autocorr's genes omitted send none; 0, p + 1 and -1 go as R gave them, for the core to refuse", {
  # (w408a: Andrew's "first, last, invalid and omitted". Omitted: no genes array at all (the core then answers every
  # gene, from 1: tests/native/spatial_autocorr_genes_base_check.mojo case 5). Invalid: R neither checks nor shifts
  # nor drops them (R's own negative index would DROP an item): the values reach the core as given, with
  # "__index_base__" 1, and the core refuses them in words (the same native check, cases 2, 3 and 4))
  X <- matrix(as.double(1:12), nrow = 4, dimnames = list(NULL, c("g1", "g2", "g3")))
  conn <- matrix(c(0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0), nrow = 4)
  spatial_autocorr(X, conn)
  rec <- stub_call("stub.last")$call
  expect_false(any(startsWith(strsplit(rec, "\n", fixed = TRUE)[[1L]], "array genes ")), info = rec)
  expect_true(has(record_line(rec, "value __index_base__"), "integer=1"), info = rec)
  for (g in c(0L, ncol(X) + 1L, -1L)) {
    spatial_autocorr(X, conn, genes = g)
    rec <- stub_call("stub.last")$call
    expect_true(has(record_line(rec, "array genes"), "dtype=I32", "rank=1 shape=1", sprintf("sum=%d", g)), info = rec)
    expect_true(has(record_line(rec, "value __index_base__"), "integer=1"), info = rec)
  }
})

# THE SINGLE-CELL CONTAINER'S GLUE (lane w711; the four tests that stood here called .sce_pack, .sce_write and .sce_csr,
# deleted by lane w657): R's conventions are STATED to the core, never converted in R: what is sent, then what is made
# of an answer in those conventions.
scd_record <- function(send) {
  scd <- single_cell_data()
  send(scd)
  stub_call("stub.last")$call
}

test_that("a factor goes as its own codes, from 1 with NA's word kept, beside code_base 1 and its levels as texts", {
  f <- factor(c("b", NA, "a", "b"), levels = c("a", "b"))
  rec <- scd_record(function(scd) mojolearn:::.scd_column(scd, "obs", "kind", f))
  # (codes 2, NA_integer_ = -2147483648, 1, 2: R's own words, sum -2147483643; no NA flag: the core reads the missing
  # code by the base)
  expect_true(has(record_line(rec, "array data"), "dtype=I32", "rank=1 shape=4", "flags=0", "sum=-2147483643",
                  "first=2"), info = rec)
  expect_true(has(record_line(rec, "array categories"), "dtype=TEXT", "texts=a|b"), info = rec)
  expect_true(has(record_line(rec, "value code_base"), "integer=1"), info = rec)
  # (a factor given as any other array is its labels, as before)
  expect_true(has(record_line(echo(list(a = f[-2L])), "array a"), "dtype=TEXT", "texts=b|a|b"))
})

test_that("a character column goes as texts, NA the missing mark, and a number as a rank-0 array", {
  rec <- scd_record(function(scd) mojolearn:::.scd_column(scd, "obs", "name", c("x", "", "yz")))
  expect_true(has(record_line(rec, "array data"), "dtype=TEXT", "rank=1 shape=3", "texts=x||yz"), info = rec)
  expect_false(grepl("value kind kind=TEXT", rec, fixed = TRUE), info = rec)  # (the core says which kind it is)
  if (need("bit64")) {
    # (as.vector() dropped its class, and the words went as the doubles their bits spell)
    big <- bit64::as.integer64(c(5, 1099511627776))
    rec <- scd_record(function(scd) mojolearn:::.scd_column(scd, "obs", "n", big))
    expect_true(has(record_line(rec, "array data"), "dtype=I64", "rank=1 shape=2", "first=5"), info = rec)
    expect_identical(mojolearn:::.scd_r_column(list(kind = "array", data = big)), big)
  }
  rec <- scd_record(function(scd) mojolearn:::.scd_uns(scd, "neighbors/k", 15))
  expect_true(has(record_line(rec, "array data"), "dtype=F64", "rank=0", "sum=15"), info = rec)
})

test_that("a matrix goes as R holds it, an assay marked the element's transpose", {
  m <- matrix(c(1, 2, 3, 4, 5, 6), nrow = 3L)  # 3 genes x 2 cells
  rec <- scd_record(function(scd) mojolearn:::.scd_matrix(scd, "layers", "counts", m, TRUE))
  # (R's own storage: byte strides 8 and 24, first row 1, 4)
  expect_true(has(record_line(rec, "array data"), "shape=3x2", "strides=8,24", "row0=1,4"), info = rec)
  expect_true(has(record_line(rec, "value transpose"), "integer=1"), info = rec)
  if (!need("Matrix")) return(invisible())
  s <- Matrix::sparseMatrix(i = c(1L, 3L), j = c(1L, 2L), x = c(2, 5), dims = c(3L, 2L))
  rec <- scd_record(function(scd) mojolearn:::.scd_matrix(scd, "layers", "counts", s, TRUE))
  expect_true(has(record_line(rec, "value kind"), "text=csc_matrix"), info = rec)
  expect_true(has(record_line(rec, "array indptr"), "shape=3", "sum=3"), info = rec)  # 0, 1, 2
  # (a triplet matrix is made CSC by the Matrix package; it was made dense)
  rec <- scd_record(function(scd) mojolearn:::.scd_matrix(scd, "layers", "counts", methods::as(s, "TsparseMatrix"), TRUE))
  expect_true(has(record_line(rec, "value kind"), "text=csc_matrix"), info = rec)
})

test_that("an answer in R's conventions is R's object with nothing computed: factor, sparse matrix, nullable column", {
  f <- mojolearn:::.scd_r_column(list(kind = "categorical", data = c(2L, NA, 1L), categories = c("a", "b"), ordered = 1L))
  expect_identical(f, factor(c("b", NA, "a"), levels = c("a", "b"), ordered = TRUE))
  n <- mojolearn:::.scd_r_column(list(kind = "nullable-integer", data = c(7L, 0L, 9L), mask = c(FALSE, TRUE, FALSE)))
  expect_identical(n, c(7L, NA, 9L))
  t <- mojolearn:::.scd_r_column(list(kind = "nullable-string-array", data = c("p", ""), mask = c(FALSE, TRUE)))
  expect_identical(t, c("p", NA))
  if (!need("Matrix")) return(invisible())
  # a 2 x 3 CSR [0 2 0; 7 0 0], and the same three arrays as the CSC matrix of its transpose (an assay)
  parts <- list(kind = "csr_matrix", data = c(2, 7), indices = c(1L, 0L), indptr = c(0L, 1L, 2L), shape = c(2L, 3L))
  g <- mojolearn:::.scd_r_matrix(parts)
  expect_s4_class(g, "dgCMatrix")
  expect_equal(unname(as.matrix(g)), matrix(c(0, 7, 2, 0, 0, 0), nrow = 2L))
  parts$kind <- "csc_matrix"
  parts$shape <- c(3L, 2L)
  a <- mojolearn:::.scd_r_matrix(parts)
  expect_s4_class(a, "dgCMatrix")
  expect_equal(unname(as.matrix(a)), matrix(c(0, 2, 0, 7, 0, 0), nrow = 3L))
})

test_that("a dotted key is decoded by the core once per process, then read from memory", {
  # (AGENTS.md "No refactor adds cost on a hot path": a key read repeated in a user's loop makes no core call for a
  # path already decoded; as Python's `_segment`)
  mojolearn:::.ml_key_forget()
  first <- mojolearn:::.ml_segments("d.a%2Eb")
  expect_identical(first, c("d", "a.b"))
  memo <- mojolearn:::.ml_key_memo
  expect_identical(get("d.a%2Eb", envir = memo$keys), first)
  expect_identical(memo$count, 1L)
  # a second read answers from memory, with no .Call: a planted answer is what comes back
  assign("d.a%2Eb", "planted", envir = memo$keys)
  expect_identical(mojolearn:::.ml_segments("d.a%2Eb"), "planted")
  # a nested read through the one reader takes the same path
  mojolearn:::.ml_key_forget()
  fields <- structure(list("d.a%2Eb" = 1, "d.c" = 2), ml_form = c(1L, 0L))
  for (i in 1:3) expect_identical(mojolearn:::.ml_result_read(fields), list(d = list(a.b = 1, c = 2)))
  expect_identical(mojolearn:::.ml_key_memo$count, 2L)
  mojolearn:::.ml_key_forget()
})

test_that("a state handle, warnings, every error class word", {
  # the core's form of a function's NEW state (lane w22-tools): a scalar int64 handle word, which the generated function
  # adopts by its handle_family (the dynamic call answers the word; this test frees nothing: R exposes no free by word)
  # (an int64 output answered by its name's schema range: "model" is 64-bit, a bit64::integer64 or its decimal text,
  # never a double)
  model <- stub_call("stub.state")$model
  expect_true(length(model) == 1L && num(model) > 0, info = class(model))
  expect_false(is.double(model) && !inherits(model, "integer64"), info = class(model))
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
    expect_equal(e$code, mojolearn:::.ml_code(NULL, word), info = word)
    expect_true(startsWith(e$reason, "stub refusal of kind"), info = word)
  }
  expect_equal(mojolearn:::.ml_code(NULL, "NotFittedError"), "NOT_FITTED")
  expect_equal(mojolearn:::.ml_code(NULL, "SomeError"), "INTERNAL")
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

# THE SIZING CALL: mojolearn_function_call_form is given the block the call takes, its addresses included (lane w691,
# ABI 17), so each array's real rank, shape and ELEMENT dtype reach it: the stand-in reads a described array's element
# dtype from its descriptor as the core does (every R array is described: its bare MOJOLEARN_LAYOUT_STRIDED word was
# read as float32; the glue's copy of the words is deleted)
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
  # (lane w711: a y of rank 3 goes as R holds it, its first axis fastest, never transposed in R)
  y3 <- array(as.double(1:24), c(2L, 3L, 4L))
  m <- fit(linear_regression(), y3, y3)
  expect_true(has(record_line(stub_call("stub.last")$call, "array y"), "dtype=F64", "rank=3 shape=2x3x4",
                  "strides=8,16,48", "sum=300"))
})

test_that("keyed states are a list of models named by the keys the core states", {
  # (lane w712a: the canned group "attribute:fitters_": two new states keyed 2 and 5)
  m <- fit(cause_specific_cox_fitter(), matrix(as.double(1:6), ncol = 2), c(1, 2, 3), event_observed = c(2, 5, 0))
  fitters <- attribute(m, "fitters_")
  expect_equal(names(fitters), c("2", "5"))
  expect_equal(vapply(fitters, function(f) f$estimator, character(1), USE.NAMES = FALSE), c("CoxPHFitter", "CoxPHFitter"))
})

test_that("a method output the core marks absent is left out: kneighbors(return_distance = FALSE) is the indices", {
  # the stub's kneighbors leaves the distances out under return_distance=false and marks them 0 in "@present"
  m <- fit(nearest_neighbors(n_neighbors = 2), matrix(1, nrow = 3, ncol = 1))
  both <- kneighbors(m, matrix(1, nrow = 2, ncol = 1))
  expect_equal(as.vector(t(both$distances)), c(0.5, 1.5, 2.5, 3.5))
  # (the indices are row positions: an R integer, so they index R's matrices (int_ranges.json "r_int32"); never a
  # double; their order kept)
  expect_true(is.integer(both$indices), info = class(both$indices))
  expect_equal(as.vector(t(num(both$indices))), c(0, 1, 2, 3))
  only <- kneighbors(m, matrix(1, nrow = 2, ncol = 1), return_distance = FALSE)
  expect_true(has(stub_call("stub.last")$call, "value return_distance"))
  expect_true(is.matrix(only))
  expect_true(is.integer(only), info = class(only))
  expect_equal(dim(only), c(2L, 2L))
  expect_equal(as.vector(t(num(only))), c(0, 1, 2, 3))
})

test_that("R's NA: integer, logical and integer64 inputs lent as R holds them with INT_NA; the core's words only", {
  # R's code: the glue lends an integer or logical X as R holds it (src/mojolearn_glue.c ml_x: I32 / BOOL32, column-major
  # byte strides, MOJOLEARN_STRIDED_INT_NA = 4, NA as R's INT_MIN), a bit64::integer64 X as I64 with the same flag, an
  # integer y and an integer or logical block array likewise; the core reads the NA and refuses it in its words. R adds
  # no words of its own (R/frames.R `.ml_na_words` is deleted) and copies nothing to doubles. The stub refuses a fit
  # whose X holds a missing value in the core's words after recording it
  int_na <- "flags=4"
  xi <- matrix(c(1L, NA, 3L, 4L, 5L, 6L), nrow = 3)
  err <- tryCatch(fit(linear_regression(), xi, c(1, 2, 3)), error = conditionMessage)
  expect_true(grepl("Input X contains NaN or infinity", err, fixed = TRUE), info = err)
  expect_false(grepl("[R:", err, fixed = TRUE), info = err)
  l <- record_line(stub_call("stub.last")$call, "array X")
  expect_true(has(l, "dtype=I32", "layout=strided", "rank=2 shape=3x2", "strides=4,12", int_na), info = l)
  xl <- matrix(c(TRUE, FALSE, NA, TRUE), nrow = 2)
  err <- tryCatch(fit(linear_regression(), xl, c(1, 2)), error = conditionMessage)
  expect_false(grepl("[R:", err, fixed = TRUE), info = err)
  l <- record_line(stub_call("stub.last")$call, "array X")
  expect_true(has(l, "dtype=BOOL32", "layout=strided", "rank=2 shape=2x2", "strides=4,8", int_na), info = l)
  # without NA: the same lending, no refusal; a NaN (not NA) of a double X is refused with the core's words only
  m <- fit(linear_regression(), matrix(c(1L, 2L, 3L, 4L), nrow = 2), c(1, 2))
  expect_true(has(record_line(stub_call("stub.last")$call, "array X"), "dtype=I32", int_na))
  err <- tryCatch(fit(linear_regression(), matrix(c(1, NaN, 3, 4), nrow = 2), c(1, 2)), error = conditionMessage)
  expect_true(grepl("Input X contains NaN or infinity", err, fixed = TRUE), info = err)
  expect_false(grepl("[R:", err, fixed = TRUE), info = err)
  # an integer y holding NA goes as R's int32 with the flag (was copied to doubles)
  tryCatch(fit(linear_regression(), matrix(c(1, 2, 3, 4, 5, 6), nrow = 3), c(1L, NA, 3L)), error = function(e) NULL)
  expect_true(has(record_line(stub_call("stub.last")$call, "array y"), "dtype=I32", int_na))
  # a bit64::integer64 X is lent as int64 with the flag (was refused by R only)
  if (need("bit64")) {
    x64 <- bit64::as.integer64(matrix(c(1, 2, 3, 4), nrow = 2))
    dim(x64) <- c(2L, 2L)
    tryCatch(fit(linear_regression(), x64, c(1, 2)), error = function(e) NULL)
    expect_true(has(record_line(stub_call("stub.last")$call, "array X"), "dtype=I64", int_na))
  }
})

test_that("an integer or logical block array goes as R holds it, its NA flagged; no copy, no R refusal", {
  # (was: an integer array where the method takes float32 copied to doubles by R/model.R `.ml_rich_array`; a logical
  # "bool" array copied to one byte each by the glue, its NA refused in R's words)
  rec <- echo(list(a = c(1L, NA, 3L), b = c(TRUE, NA)))
  expect_true(has(record_line(rec, "array a"), "dtype=I32", "flags=4"))
  expect_true(has(record_line(rec, "array b"), "dtype=BOOL32", "flags=4"))
})

test_that("an INOUT array goes as R holds it, by pointer; R converts, narrows and writes back nothing", {
  # (the glue's "inout" form: R's doubles as F64, a float32 value's bytes as F32; the core converts a float64 gradient
  # once where the step writes nothing into it and refuses an array it would write in float64. Was: R's doubles rounded
  # to float32, by as_float32 and before that by the glue, and written back after the call)
  g <- c(1, 2, 3)
  v <- mojolearn:::.ml_own_inout(g)
  expect_identical(v, g)   # (no rounding, no conversion)
  h <- mojolearn:::.ml_held_array(v)
  expect_identical(h[[4L]], "inout")
  expect_true(is.double(h[[1L]]))
  expect_false(isTRUE(h[[3L]]))
  rec <- echo(list(grads = h[[1L]]))
  expect_true(has(record_line(rec, "array grads"), "dtype=F64"))
  # a float32 value is copied as its bytes (the core writes the copy in place, never the caller's value)
  f <- as_float32(c(1, 2, 3))
  w <- mojolearn:::.ml_own_inout(f)
  expect_true(inherits(w, "mojolearn_float32") && is.raw(unclass(w)))
  expect_identical(mojolearn:::.ml_held_array(w)[[4L]], "inout")
})

test_that("a classifier as R presents it: predictions a factor of classes_, predict_proba's columns named by classes_", {
  # R's code on what the core answers (R/model.R .ml_output and predict_proba.mojolearn_model): the classes are the
  # core's (classes_, read once after a fit on labels), given here as the fitted model's record, so what is checked is
  # what R builds from them. (The stub answers no classes_ attribute and no class role: the core's classes_ themselves
  # are the C program's and verify's.)
  X <- matrix(c(1, 2, 3, 4, 5, 6), nrow = 3, dimnames = list(c("r1", "r2", "r3"), NULL))
  m <- fit(random_forest_classifier(n_estimators = 3), X, c(0, 1, 0))
  m$classes <- c("no", "yes")
  p <- predict_proba(m, X)
  expect_true(is.matrix(p))
  expect_identical(colnames(p), c("no", "yes"))
  m$classes <- c("B", "a", "b")
  expect_null(colnames(predict_proba(m, X)))   # (the width differs from classes_: left unnamed, never misnamed)
  f <- mojolearn:::.ml_output(m, "predict", mojolearn:::.ml_roles[["class_codes"]], c("b", "B", "a"), X)
  expect_true(is.factor(f))
  expect_identical(levels(f), c("B", "a", "b"))    # classes_' order, not R's sort
  expect_identical(as.character(f), c("b", "B", "a"))
  expect_identical(names(f), c("r1", "r2", "r3"))
  # the text labels of several outputs: a character matrix goes column by column with its two extents, a data frame of
  # text and factor columns as that matrix, and the predicted labels stay a matrix named by the rows of X
  y <- matrix(c("a", "b", "a", "x", "yy", "x"), nrow = 3)
  framed <- data.frame(u = y[, 1], v = factor(y[, 2]), stringsAsFactors = FALSE)
  expect_identical(unname(mojolearn:::.ml_y(framed)), y)
  for (labels in list(y, framed)) {
    fit(random_forest_classifier(n_estimators = 3), X, labels)
    expect_true(has(record_line(stub_call("stub.last")$call, "array y"), "dtype=TEXT", "layout=F", "rank=2 shape=3x2"))
  }
  # a function's array (cross_val_predict's y, train_test_split's stratify) in the same form
  expect_true(has(record_line(echo(list(a = y)), "array a"), "rank=2 shape=3x2", "texts=a|b|a|x|yy|x"))
  p <- mojolearn:::.ml_output(m, "predict", mojolearn:::.ml_roles[["class_codes"]], y, X)
  expect_identical(p, matrix(y, nrow = 3, dimnames = list(c("r1", "r2", "r3"), NULL)))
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
  invisible(gc())  # (a state an earlier case left to the collector is freed before the count, not inside it)
  before <- counts()
  # the handle past 2^53, an int64 scalar output: answered by its name ("model", 64-bit) exactly, a bit64::integer64 or
  # its decimal text, from the RESULT's exact word (the glue's carrier; the raw "mojolearn_int64" form is deleted)
  word <- stub_call("stub.big_state")$model
  expect_false(is.double(word) && !inherits(word, "integer64"), info = class(word))
  text <- int_text(word)
  expect_true(length(text) == 1L && nchar(text) >= 17L, info = text)
  if (inherits(word, "integer64")) {
    # (bit64's text against the word's own 8 bytes in base R, u64_text: the integer64 holds the exact word)
    expect_identical(text, u64_text(writeBin(as.vector(unclass(word)), raw(), size = 8L, endian = "little")))
  }
  model <- mojolearn:::.ml_new_state_model(.Call(mojolearn:::C_ml_adopt_state, 0, text, ""), NULL)
  expect_equal(model$estimator, "KMeans")
  expect_equal(counts(), before + c(1, 0))
  # the handle travels on EXACTLY: the state's word as ml_state_word answers it (the text `.ml_given` compares) is the
  # RESULT's word, digit for digit
  expect_identical(.Call(mojolearn:::C_ml_state_word, model$state), text)
  expect_identical(u64_text(as.raw(c(1, 0, 0, 0, 1, 0, 0, 0))), "4294967297")  # (the helper itself: 2^32 + 1)
  # `.ml_word` hands on the exact word of every form a handle comes in: a given handle's texts (attr "ml_words"), the
  # carrier's words (attr "ml_int64": 2^60 + 1, whose double is 2^60), an answered integer64 or text, a plain double
  v <- structure(c(1, 2^60), ml_words = c("1", "1152921504606846977"))
  expect_identical(mojolearn:::.ml_word(v, 2L), "1152921504606846977")
  carrier <- structure(c(1, 2^60), ml_int64 = words_of(1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0x10))
  expect_identical(mojolearn:::.ml_word(carrier, 2L), "1152921504606846977")
  expect_identical(mojolearn:::.ml_word(c("1", "1152921504606846977"), 2L), "1152921504606846977")
  if (need("bit64")) {
    expect_identical(mojolearn:::.ml_word(bit64::as.integer64(c("1", "1152921504606846977")), 2L),
                     "1152921504606846977")
  }
  expect_identical(mojolearn:::.ml_word(c(0, 4294967297), 2L), "4294967297")
  # a session tensor's id is an R number: the largest one a float64 tensor has, 2^53 - 1 (bytes FF x 6, 1F, 00), and the
  # first one's, 2^52 + 1 (01, 00 x 5, 10, 00), come back and are sent digit for digit; 2^53 is refused, never another tensor
  wide <- structure(9007199254740991, ml_int64 = words_of(0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x1F, 0))
  first <- structure(4503599627370497, ml_int64 = words_of(1, 0, 0, 0, 0, 0, 0x10, 0))
  for (id in list(list(wide, "9007199254740991"), list(first, "4503599627370497"))) {
    tensor <- mojolearn:::.ml_tensor(NULL, mojolearn:::.ml_tensor_id(id[[1L]]))
    expect_identical(sprintf("%.0f", mojolearn:::.ml_tensor_ids(tensor)), id[[2L]])
  }
  expect_error(mojolearn:::.ml_tensor_id(structure(2^53, ml_int64 = words_of(0, 0, 0, 0, 0, 0, 0x20, 0))),
               "past 2^53", fixed = TRUE)
  # a double past 2^53 given as a handle is refused, never rounded to another state's handle
  expect_error(.Call(mojolearn:::C_ml_adopt_state, 0, 2^60, ""), "past 2^53", fixed = TRUE)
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
  # an integer answer has the type its schema range states, whatever its value (core/schema/int_ranges/int_ranges.json):
  # n_clusters is 32-bit by definition, an R integer; a 64-bit one is exact (a bit64::integer64, else its decimal
  # text), never a double; never a type chosen because the values fit
  k <- get_params(m)$n_clusters
  expect_true(is.integer(k), info = class(k))
  # (the glue's two exact forms: the carrier, its doubles with the words in attr "ml_int64"; and a dst the core wrote
  # as int64, attr "ml_int64" TRUE and its own bytes the words. 2^53 + 1 is bytes 01 00 00 00 00 00 20 00)
  big <- words_of(2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0x20, 0)
  x64 <- structure(c(2, 9007199254740992), ml_int64 = big)
  e <- mojolearn:::.ml_int_answer(x64, "random_state")
  expect_identical(int_text(e), c("2", "9007199254740993"))
  own <- structure(big, ml_int64 = TRUE, dim = c(1L, 2L))
  e <- mojolearn:::.ml_int_answer(own, "rows")
  expect_identical(int_text(e), c("2", "9007199254740993"))
  expect_identical(dim(e), c(1L, 2L))
  expect_identical(mojolearn:::.ml_int_answer(structure(words_of(3, 0, 0, 0, 0, 0, 0, 0), ml_int64 = TRUE), "n_iter_"),
                   3L)
  # (3e9 is bytes 00 5E D0 B2 00 00 00 00: past int32, refused for a 32-bit name in its exact text)
  expect_error(mojolearn:::.ml_int_answer(structure(3e9, ml_int64 = words_of(0, 0x5E, 0xD0, 0xB2, 0, 0, 0, 0)),
                                          "n_iter_"), "holds 3000000000, outside the 32-bit range")
  expect_error(mojolearn:::.ml_int_answer(structure(words_of(0, 0x5E, 0xD0, 0xB2, 0, 0, 0, 0), ml_int64 = TRUE),
                                          "n_iter_"), "holds 3000000000, outside the 32-bit range")
  u <- mojolearn:::.ml_construct("KMeans", list(n_clusters = 2L), input = list(w), input_name = "")
  expect_false(is.null(u$state))
  expect_error(mojolearn:::.ml_construct("KMeans", list(n_clusters = "refuse"), arrays = list(weights = w)),
               class = "ValueError")
})

# ---- THE ADAPTER'S OWN R BEHAVIOUR, moved from the hand tests over the real library (tests/testthat): what R decides
# before or around the call (names, layouts, refusals R makes, lifetimes), checked over the stub. What the core
# computes or decides in those files is verify's and the C program's replay of the conformance cases.

forms_x <- function() matrix(c(0, 0.5, 1, 1.5, -2, 1, -1, 2, 10, 14, 10, 14), nrow = 4L)

# (was tests/testthat/test-names.R) attaching the package masks no function of R's attached packages; every generic
# taking ... has .model first, so a method keyword never takes the model formal
test_that("no export of the package masks a function of base, stats, utils, graphics, grDevices, methods or testthat", {
  exports <- getNamespaceExports("mojolearn")
  masking <- character(0)
  pkgs <- c("base", "stats", "utils", "graphics", "grDevices", "methods",
            if (requireNamespace("testthat", quietly = TRUE)) "testthat")
  for (pkg in pkgs) {  # driver-loop: over seven packages
    ns <- asNamespace(pkg)
    theirs <- if (pkg == "base") ls(ns, all.names = TRUE) else getNamespaceExports(pkg)
    hit <- intersect(exports, theirs)
    hit <- hit[vapply(hit, function(n) is.function(get(n, envir = ns)), logical(1))]
    if (length(hit)) masking <- c(masking, paste0(pkg, "::", hit))
  }
  expect_identical(sort(masking), character(0))
})

test_that("base R's eval, names, sum, sub and local work with the package attached", {
  expect_identical(local({ a <- 2; a + 1 }), 3)
  expect_identical(names(list(a = 1, b = 2)), c("a", "b"))
  expect_identical(sum(1:3), 6L)
  expect_identical(eval(quote(1 + 1)), 2)
  expect_identical(sub(".*\\.", "", "metrics.r2_score"), "r2_score")
  expect_true(is.function(describe))
  expect_identical(environmentName(environment(describe)), "testthat")
})

test_that("no method keyword can take the model formal: every generic taking ... has .model first", {
  ns <- asNamespace("mojolearn")
  bad <- character(0)
  for (n in getNamespaceExports("mojolearn")) {  # driver-loop: over the package's exports
    f <- get(n, envir = ns)
    if (!is.function(f) || is.primitive(f) || !("..." %in% names(formals(f)))) next
    if (!any(grepl("UseMethod", deparse(body(f)), fixed = TRUE))) next
    m <- getS3method(n, "mojolearn_model", optional = TRUE)
    for (g in list(f, m)) {  # driver-loop: over the generic and its method
      if (!is.null(g) && !identical(names(formals(g))[1L], ".model")) bad <- c(bad, n)
    }
  }
  expect_identical(unique(bad), character(0))
})

test_that("fit(model, X, mode = ...) hands mode to the core as the fit's keyword, never as the model", {
  fit(standard_scaler(), forms_x(), mode = "zero")
  l <- record_line(stub_call("stub.last")$call, "value mode")
  expect_true(has(l, "kind=TEXT", "text=zero"), info = l)
})

# (was tests/testthat/test-folds.R) explicit folds travel as ONE TREE, R's 1-based rows as given; a cv's named row
# vectors are rows, never a mapping. Layout only.
test_that("a cv given as folds is packed as a TREE, unmarked", {
  v <- mojolearn:::.ml_values("KFold", list(cv = list(list(1:3, 4:5))), readings = NULL)
  expect_equal(v$kinds[[1L]], 16L)
  words <- v$tuples[[1L]][[1L]]
  expect_equal(words[c(1L, 3L, 5L, 13L)], c(20 + 256, 20 + 512, 20 + 768, 20 + 512))
  expect_equal(words[c(8L, 10L, 12L, 16L, 18L)], c(1, 2, 3, 4, 5))
  expect_equal(v$integers[[1L]], 9)
})

# lane w783: a window's name and parameters are the list's items, in one TREE the core reads as the window
test_that("a window given as list(name, parameters) is packed as a TREE", {
  v <- mojolearn:::.ml_values("KFold", list(window = list("general_cosine", c(1, 2, 4))), readings = NULL)
  expect_equal(v$kinds[[1L]] %% 256, 16)
  words <- v$tuples[[1L]][[1L]]
  expect_equal(words[c(1L, 5L)], c(20 + 2 * 256, 20 + 3 * 256))
  expect_equal(words[[3L]] %% 256, 3)
  expect_equal(v$integers[[1L]], 6)
})

test_that("a cv's named row vectors are rows, never a mapping", {
  mask <- c(a = TRUE, b = TRUE, c = TRUE, d = FALSE, e = FALSE)
  named <- list(list(which(mask), which(!mask)))
  expect_false(is.null(names(named[[1L]][[1L]])))
  plain <- mojolearn:::.ml_values("KFold", list(cv = list(list(1:3, 4:5))), readings = NULL)
  by_name <- mojolearn:::.ml_values("KFold", list(cv = named), readings = NULL)
  by_reading <- mojolearn:::.ml_values("GridSearchCV", list(folds = named), readings = c(folds = "cv"))
  expect_identical(by_name$tuples, plain$tuples)
  expect_identical(by_reading$tuples, plain$tuples)
  expect_equal(by_name$kinds[[1L]], 16L)
  weights <- mojolearn:::.ml_values("RandomForestClassifier", list(class_weight = list(c("0" = 1, "1" = 5))),
                                    readings = NULL)
  expect_equal(weights$tuples[[1L]][[1L]][[3L]] %% 256, 22)
})

# (was tests/testthat/test-random_forest.R) a named numeric vector inside a nested value is a marked DICT node
test_that("class_weight as a named numeric vector is the same marked dict node, alone or inside a list", {
  t <- mojolearn:::.ml_tree("class_weight", list(c("0" = 1, "1" = 5), list("0" = 2, "1" = 3)))
  expect_identical(t$words[c(1L, 3L, 4L, 13L, 14L)], c(20 + 2 * 256, 22 + 2 * 256, 1, 22 + 2 * 256, 1))
  expect_identical(t$texts[c(3L, 5L)], c("0", "1"))
})

# (was tests/testthat/test-second-wave.R) a list of tuples and digest's value are ONE TREE each
test_that("a list of tuples is ONE TREE value", {
  v <- mojolearn:::.ml_values("KMeans", list(named = list(list("w", 1), list("b", 2))), readings = NULL)
  expect_identical(bitwAnd(as.integer(v$kinds[[1L]]), 255L), 16L)
})

test_that("digest's value is ONE TREE with the leaf kinds; its arrays are the items list", {
  t <- mojolearn:::.ml_digest_tree(list(NULL, TRUE, 3L, "ab", as.raw(c(0, 1)), 1, list(k = c(1, 2))))
  kinds <- t$words[seq(1L, length(t$words), by = 2L)] %% 256
  expect_equal(kinds, c(20, mojolearn:::.ml_value_kinds[["None"]], mojolearn:::.ml_value_kinds[["bool"]],
                        mojolearn:::.ml_value_kinds[["int"]], mojolearn:::.ml_value_kinds[["str"]], 24,
                        mojolearn:::.ml_value_kinds[["float"]], 22, mojolearn:::.ml_value_kinds[["str"]], 23))
  expect_identical(t$raws[[6L]], as.raw(c(0, 1)))
  expect_identical(t$texts[[6L]], "")
  expect_length(t$items, 1L)
})

# (lane w675, item 2) R's one rule for a length-one vector: "a" is one string; as.array("a") and list("a") are a list
# of one string, Python's ["a"]
test_that("a length-one character is a string without a dim and a list of one with a dim or in a list", {
  text_kind <- mojolearn:::.ml_value_kinds[["str"]]
  one <- mojolearn:::.ml_digest_tree("a")
  expect_equal(one$words[[1L]] %% 256, text_kind)
  for (listed in list(as.array("a"), list("a"))) {
    t <- mojolearn:::.ml_digest_tree(listed)
    expect_equal(t$words[c(1L, 3L)], c(20 + 1 * 256, text_kind))
    expect_identical(t$texts[[2L]], "a")
  }
})

# (was tests/testthat/test-abi10.R) R values sort into their kinds as R holds them; a refusal's parts are the
# condition's class, message and fields
test_that("R values sort into the INTEGERS and TEXTS kinds, described as R holds them", {
  v <- mojolearn:::.ml_values("KMeans", list(a = 1:3, b = c("x", "y"), c = matrix(1:4, 2L)), readings = NULL)
  k <- unname(mojolearn:::.ml_value_kinds[c("tuple", "texts")])
  untyped <- bitwOr(k[[1L]], 64L + 1024L)
  expect_identical(v$kinds, c(untyped, k[[2L]], untyped))
  expect_identical(v$tuples[[3L]], matrix(1:4, 2L))
  expect_identical(v$numbers[[3L]], 2)
  big <- matrix(seq_len(80) / 2, nrow = 8L)
  w <- mojolearn:::.ml_values("KMeans", list(a = big, s = c(1.5, 2.5), b = 1:3), readings = NULL)
  expect_identical(w$kinds, c(untyped, untyped, untyped))
  expect_identical(w$tuples[[1L]], big)
  if (need("bit64")) {
    b64 <- mojolearn:::.ml_values("KMeans", list(a = bit64::as.integer64(c("9007199254740993", "1"))), readings = NULL)
    expect_identical(b64$kinds, untyped)
    expect_true(b64$bits[[1L]])
  }
})

test_that("a refusal's parts are the condition: its class word, message, fields and problems", {
  parts <- structure(list(kind = "ValueError", message = "ValueError: no reader\n  line two",
                          text = "ValueError: no reader\n  line two\n@source: /m/a.onnx", source = "/m/a.onnx"),
                     ml_form = c(1L, 0L))
  f <- tryCatch(mojolearn:::.ml_raise(parts), error = function(e) e)
  expect_identical(conditionMessage(f), "ValueError: no reader\n  line two")
  expect_identical(f$source, "/m/a.onnx")
  expect_s3_class(f, "ValueError")
  expect_s3_class(f, "mojolearn_error")
  parts <- structure(list(kind = "UnsupportedModel", message = "UnsupportedModel: 2 nodes cannot be imported:",
                          text = "", source = "m.onnx", "problems.0.0" = "a", "problems.0.1" = "Foo",
                          "problems.0.2" = "no lowering", "problems.1.0" = "w", "problems.1.1" = NULL,
                          "problems.1.2" = "a dtype"),
                     ml_form = c(1L, 1L), ml_nesting = c("problems.0", "problems.1", "problems"),
                     ml_nesting_forms = c(2, 2, 1), ml_nesting_counts = c(3, 3, 2))  # (the core's order)
  p <- tryCatch(mojolearn:::.ml_raise(parts), error = function(e) e)
  expect_s3_class(p, "UnsupportedModel")
  expect_identical(p$problems, list(list(name = "a", op = "Foo", why = "no lowering"),
                                    list(name = "w", op = NULL, why = "a dtype")))
  expect_identical(p$source, "m.onnx")
})

# (was tests/testthat/test-frames.R) the table X R builds, the column kinds R refuses naming them, the names a fit
# keeps and the names R refuses at predict before any call
test_that("a table X: every column kept as R holds it, marked for the glue", {
  df <- data.frame(n = 1:3, flag = c(TRUE, NA, FALSE), city = c("Oslo", NA, "Kraków"),
                   colour = factor(c("red", NA, "blue")), x = c(0.5, 1.5, 2.5), stringsAsFactors = FALSE)
  t <- mojolearn:::.check_x(df)
  expect_s3_class(t, "mojolearn_table")
  expect_s3_class(t, "data.frame")
  expect_identical(t$n, df$n)
  expect_identical(t$flag, df$flag)
  expect_identical(t$city, df$city)
  expect_identical(t$colour, df$colour)
  expect_identical(t$x, df$x)
  expect_identical(colnames(t), names(df))
  # (lane w711a: a data frame of numbers too, each column in its own type; as.matrix made one matrix of it)
  nums <- data.frame(a = 1:2, b = c(0.5, 1))
  expect_s3_class(mojolearn:::.check_x(nums), "mojolearn_table")
  expect_identical(mojolearn:::.check_x(nums)$a, nums$a)
  expect_identical(dim(mojolearn:::.check_x(nums[, character(0)])), c(2L, 0L))
  expect_null(mojolearn:::.ml_table_rows(t))
  named <- df
  rownames(named) <- c("r1", "r2", "r3")
  expect_identical(mojolearn:::.ml_table_rows(mojolearn:::.check_x(named)), c("r1", "r2", "r3"))
  a <- mojolearn:::.ml_function_array(df)
  expect_identical(a[[4L]], "table")
  expect_identical(a[[2L]], c(3L, 5L))
  expect_s3_class(a[[1L]], "mojolearn_table")
})

test_that("warning classes name every notice category of the core (1 .. 9)", {
  expect_identical(mojolearn:::.ml_warning_classes,
                   c("UserWarning", "RuntimeWarning", "UndefinedMetricWarning", "DataConversionWarning",
                     "DeprecationWarning", "ComplexWarning", "NumericProfileSpeedWarning", "FitFailedWarning",
                     "OptimizeWarning"))
})

test_that("columns of no table kind are refused naming each one", {
  df <- data.frame(a = c(1, 2, 3), b = c(2, 1, 5))
  df$day <- as.Date("2026-01-01") + 0:2
  df$when <- as.POSIXct("2026-01-01", tz = "UTC") + 0:2
  err <- tryCatch(fit(linear_regression(), df, c(1, 2, 3)), error = conditionMessage)
  expect_match(err, "column 'day' is a Date", fixed = TRUE)
  expect_match(err, "column 'when' is a date-time", fixed = TRUE)
  expect_match(err, "every column must be numeric, logical, character or a factor", fixed = TRUE)
  if (need("bit64")) {
    big <- data.frame(a = c(1, 2, 3))
    big$n <- bit64::as.integer64(c(1, 2, 3))
    expect_error(fit(standard_scaler(), big), "column 'n' is bit64::integer64 (convert it with as.double())",
                 fixed = TRUE)
  }
})

# (THE CORE refuses newdata's names that do not match the fit's: core/admission_feature_names.mojo, replayed over the
# real library by the member case core_forms_feature_names_by_name_refusals, src/capi/tests/member_cases_core_forms.json.
# R decides nothing there: it hands X's column names over as the reserved TEXTS keyword feature_names_by_name, R/model.R
# .ml_apply; so this case checks that what R hands over is exactly the frame's names, in the frame's order.)
test_that("a fit keeps a frame's column names, and newdata's names reach the core exactly as the frame holds them", {
  df <- data.frame(a = c(1, 2, 3, 4), b = c(2, 1, 5, 3))
  m <- fit(linear_regression(), df, c(1, 2, 3, 4))
  expect_identical(m$feature_names, c("a", "b"))
  expect_null(fit(linear_regression(), unname(as.matrix(df)), c(1, 2, 3, 4))$feature_names)
  names_sent <- function(newdata) {
    try(predict(m, newdata), silent = TRUE)  # (the stub refuses nothing; the record is what was sent)
    record_line(stub_call("stub.last")$call, "value feature_names_by_name")
  }
  for (case in list(list(data.frame(a = 1, c = 2), "count=2 texts=a|c"),
                    list(data.frame(a = 1, b = 2, z = 3), "count=3 texts=a|b|z"),
                    list(cbind(a = 1, a = 2, b = 3), "count=3 texts=a|a|b"))) {
    l <- names_sent(case[[1L]])
    expect_true(has(l, "kind=TEXT_COLUMN", case[[2L]], "width=8"), info = l)  # lane w663: one offsets + bytes block
  }
})

# (was tests/testthat/test-standard_scaler.R and test-random_forest.R) R's own argument checks
test_that("an NA setting goes to the core as its OBJECT \"NA\" (a nested one as an OTHER node); R refuses nothing", {
  # the core refuses it at the parameter's stage in its words, as any value a parameter does not take; NaN stays a
  # double. (Was: R's own refusal "with_mean is NA" before any call.)
  rec <- echo(values = list(a = NA, b = NA_integer_, c = NA_character_, d = NaN, nested = list(1L, NA)))
  for (k in c("a", "b", "c")) expect_true(has(record_line(rec, paste("value", k)), "kind=OBJECT", "text=NA"), info = k)
  expect_true(has(record_line(rec, "value d"), "kind=FLOAT"))
  expect_true(has(record_line(rec, "value nested"), "nodes=L2,i1,?27"))
  if (need("bit64")) {
    rec <- echo(values = list(seed = bit64::NA_integer64_))
    expect_true(has(record_line(rec, "value seed"), "kind=OBJECT", "text=NA"))
  }
})

test_that("an integer outside int64 is never refused by R: a double goes UNTYPED, the core decides", {
  # (the glue's "is not a whole number an int64 holds" refusal is deleted: R's double is UNTYPED, read by the
  # parameter's type in the core; R has no integer wider than int64)
  rec <- echo(values = list(big = 2^70, frac = 2.5))
  expect_true(has(record_line(rec, "value big"), "kind=FLOAT", "flags=1024"))
  expect_true(has(record_line(rec, "value frac"), "kind=FLOAT", "flags=1024"))
})

# (was tests/testthat/test-lifetime.R) states freed by their finalizers, an explicitly freed state refused, a model
# restored by readRDS refused
# (200 models, not the old test's 1,000: the stub's state table holds 1,024, and R collects when it chooses)
test_that("200 models created and dropped are freed by their finalizers", {
  counts <- function() as.numeric(stub_call("stub.counts")$live)
  invisible(gc())
  before <- counts()
  x <- forms_x()
  for (k in seq_len(200L)) {  # driver-loop: over the models of the lifetime check
    m <- fit(standard_scaler(), x)
  }
  rm(m)
  invisible(gc())
  invisible(gc())
  expect_equal(counts(), before)
  m <- fit(standard_scaler(), x)
  expect_true(is_live(m))
})

test_that("an explicitly freed state is refused, never dereferenced; a second free is a no-op", {
  m <- fit(standard_scaler(), forms_x())
  mojolearn:::.free_state(m)
  expect_false(is_live(m))
  expect_error(transform(m, forms_x()), "has been closed", fixed = TRUE)
  expect_silent(mojolearn:::.free_state(m))
  invisible(gc())
})

test_that("a model restored by saveRDS/readRDS is refused with a clear error", {
  m <- fit(standard_scaler(), forms_x())
  f <- tempfile(fileext = ".rds")
  saveRDS(m, f)
  r <- readRDS(f)
  unlink(f)
  expect_false(is_live(r))
  expect_error(transform(r, forms_x()), "saveRDS")
  expect_output(print(r), "native state is gone")
  expect_true(is_live(m))
})

# (was tests/testthat/test-single-cell.R) the Bioconductor glue's container access
test_that("sce_run called without SingleCellExperiment says how to install it", {
  # (testthat >= 3.1.7, the package's DESCRIPTION's floor, mocks the absence: no skip)
  testthat::local_mocked_bindings(.sce_has = function(pkg) FALSE, .package = "mojolearn")
  expect_error(sce_run(NULL, "pp.pca"), "BiocManager::install(\"SingleCellExperiment\")", fixed = TRUE)
  expect_error(sce_pp$pca(NULL), "BiocManager::install(\"SingleCellExperiment\")", fixed = TRUE)
})

test_that("sce_run refuses a value that is not a SingleCellExperiment, naming the conversion", {
  if (need("SingleCellExperiment") && need("SummarizedExperiment")) {
    se <- SummarizedExperiment::SummarizedExperiment(assays = list(counts = matrix(1, 2, 3)))
    expect_error(sce_run(se, "pp.pca"), "as(x, \"SingleCellExperiment\")", fixed = TRUE)
  }
})

# (was tests/testthat/test-standard_scaler.R) print names the estimator; an unfitted one says so (R's own text)
test_that("print names the estimator and says when it is not fitted", {
  expect_output(print(standard_scaler()), "StandardScaler.*not fitted")
})

# THE VERIFY'S FORMS: the verify entry (the glue's ml_verify, the generated verify()'s one call) sends every lane and the
# tamper flag as given and reads every row of the report and of the coverage (the stub's canned two-lane report)
test_that("the verify call and its rows", {
  for (flags in c(0L, 1L)) {
    cols <- .Call(mojolearn:::C_ml_verify, FALSE, flags, -1L)
    rec <- stub_call("stub.last")$call
    expect_true(startsWith(rec, sprintf("verify_run lane=-1 flags=%d", flags)), info = rec)
    expect_identical(as.character(cols$lane), c("StubEstimator", "stub.function"))
    expect_equal(as.numeric(cols$outcome), c(0, flags))
    expect_length(cols$digest, 2L)
  }
  # the optional verify test (the manifest's verify_test): its name to mojolearn_verify_find as given, its lane to
  # mojolearn_verify_run; an unknown name refused by the core
  rows <- mojolearn_verify(test = "stub.function")
  expect_true(startsWith(stub_call("stub.last")$call, "verify_run lane=1 flags=0"))
  expect_identical(rows$lane, c("StubEstimator", "stub.function"))
  expect_error(mojolearn_verify(test = "no_such_test"), "no verify test named", fixed = TRUE)
  expect_true(startsWith(stub_call("stub.last")$call, "verify_find no_such_test"))
  cov <- .Call(mojolearn:::C_ml_verify, TRUE, 0L, -1L)
  expect_true(startsWith(stub_call("stub.last")$call, "verify_coverage"))
  expect_identical(as.character(cov$name), "StubEstimator")
})

# ---- THE ADAPTER'S PRESENTATION AT PREDICT AND TRANSFORM, moved from tests/testthat/test-frames.R, test-tidymodels.R and
# test-abi10.R (the stub answers predict and transform in canned forms, 1, 2, ... of the core's shape, and records the X
# it was sent): the columns R reorders, the names it keeps, the row names it puts on an answer, the frames it reads,
# parsnip's translation, a sparse X by its descriptor. What the core computes there (the values, classes_, scores) is
# verify's and the C program's.

last_x <- function() record_line(stub_call("stub.last")$call, "array X")
frame_xy <- function() data.frame(a = c(1, 2, 3, 4, 0.5, 2.5), b = c(2, 1, 5, 3, 0.25, 0.75))

# (the CORE matches newdata's columns to the fit's by name and reorders them, core/admission_feature_names.mojo
# feature_names_order: R hands X as it holds it and its names beside it; was "reach the core in the fitted order",
# which claimed a reorder R does not make)
test_that("the same names in another order reach the core as given, their names beside them", {
  df <- frame_xy()
  m <- fit(linear_regression(), df, df$a - df$b)
  sent <- function() record_line(stub_call("stub.last")$call, "value feature_names_by_name")
  invisible(predict(m, df))
  expect_true(has(sent(), "texts=a|b"), info = sent())
  invisible(predict(m, df[, c("b", "a")]))
  expect_true(has(sent(), "texts=b|a"), info = sent())
  invisible(predict(m, as.matrix(df)[, c("b", "a")]))
  expect_true(has(sent(), "texts=b|a"), info = sent())
})

test_that("a fit without names, or a model whose names are gone, takes any table by position", {
  df <- frame_xy()
  m <- fit(linear_regression(), unname(as.matrix(df)), df$a)
  expect_null(m$feature_names)
  invisible(predict(m, df))
  want <- last_x()
  invisible(predict(m, data.frame(p = df$a, q = df$b)))
  expect_identical(last_x(), want)
  # a fit without names hands no names at predict: the core takes the columns by position
  expect_false(grepl("feature_names_by_name", stub_call("stub.last")$call, fixed = TRUE))
  named <- fit(linear_regression(), df, df$a)
  named$feature_names <- NULL
  invisible(predict(named, df[, c("b", "a")]))
  by_position <- last_x()
  invisible(predict(named, data.frame(p = df$b, q = df$a)))
  expect_identical(last_x(), by_position)
})

test_that("a data frame of numbers is lent as its columns: no matrix made in R, the NA refusal the core's, its form kept", {
  df <- frame_xy()
  m <- fit(linear_regression(), df, df$a)
  # one NUMBERS piece a column, six rows each, columns 0 and 1
  expect_true(has(last_x(), "layout=table", "shape=6x2", "pieces=NUMBERS@0:6,NUMBERS@1:6"), info = last_x())
  # without names (a call with no keyword) the second and third predict give the kept form's word, which the stand-in
  # refuses for a table that is no matrix
  m$feature_names <- NULL
  first <- predict(m, df)
  expect_identical(predict(m, df), first)
  expect_identical(predict(m, df), first)
  expect_identical(unname(first), unname(predict(m, as.matrix(df))))
  gap <- data.frame(a = c(1L, NA, 3L), b = c(0.5, 1, 2))
  err <- tryCatch(fit(linear_regression(), gap, c(1, 2, 3)), error = conditionMessage)
  expect_match(err, "Input X contains NaN or infinity", fixed = TRUE)
})

test_that("an answer carries the input's row names, and a transform the fitted column names", {
  df <- frame_xy()
  rownames(df) <- paste0("s", seq_len(nrow(df)))
  m <- fit(linear_regression(), df, df$a)
  expect_identical(names(predict(m, df)), rownames(df))
  expect_null(names(predict(m, frame_xy())))
  t <- data.frame(a = c(1, 2, 3, 4), b = c(2, 0, 2, 8), row.names = c("r1", "r2", "r3", "r4"))
  s <- fit(standard_scaler(), t)
  out <- transform(s, t[, c("b", "a")])
  expect_true(is.matrix(out))
  expect_identical(colnames(out), c("a", "b"))
  expect_identical(rownames(out), c("r1", "r2", "r3", "r4"))
  expect_identical(out, transform(s, t))
})

test_that("a one-column data frame is one feature", {
  df <- data.frame(a = c(1, 2, 3, 4))
  m <- fit(linear_regression(), df, 2 * df$a + 1)
  expect_true(has(record_line(stub_call("stub.last")$call, "array X"), "shape=4x1"))
  expect_length(predict(m, df), 4L)
})

test_that("feature names are saved and restored with the model", {
  df <- frame_xy()
  m <- fit(linear_regression(), df, df$a)
  back <- mojolearn_restore_state(mojolearn_save_state(m))
  expect_identical(back$feature_names, c("a", "b"))
})

test_that("a tibble, a grouped data frame and a data.table are read as their columns, by name", {
  df <- frame_xy()
  m <- fit(linear_regression(), df, df$a)
  invisible(predict(m, df))
  want <- last_x()
  if (need("tibble")) {
    tb <- tibble::as_tibble(df)
    expect_identical(fit(linear_regression(), tb, df$a)$feature_names, c("a", "b"))
    invisible(predict(m, tb[, c("b", "a")]))
    expect_true(has(record_line(stub_call("stub.last")$call, "value feature_names_by_name"), "texts=b|a"))
    expect_null(names(predict(m, tb)))
    tl <- tibble::tibble(a = c(1, 2, 3), b = list(1, 2, 3))
    expect_error(fit(standard_scaler(), tl), "column 'b' is a list column", fixed = TRUE)
  }
  if (need("dplyr")) {
    g <- df
    g$g <- c(1, 1, 1, 2, 2, 2)
    expect_identical(fit(linear_regression(), dplyr::group_by(g, g), df$a)$feature_names, c("a", "b", "g"))
  }
  if (need("data.table")) {
    dt <- data.table::as.data.table(df)
    expect_identical(fit(linear_regression(), dt, df$a)$feature_names, c("a", "b"))
    invisible(predict(m, data.table::setcolorder(data.table::copy(dt), c("b", "a"))))
    expect_true(has(record_line(stub_call("stub.last")$call, "value feature_names_by_name"), "texts=b|a"))
    invisible(try(predict(m, data.table::data.table(a = 1, b = 2, z = 3)), silent = TRUE))
    expect_true(has(record_line(stub_call("stub.last")$call, "value feature_names_by_name"), "texts=a|b|z"))
  }
})

test_that("parsnip: the engine is registered for every model it serves, and its arguments are handed over as given", {
  needs("parsnip")
  for (model in c("rand_forest", "decision_tree", "linear_reg", "logistic_reg", "nearest_neighbor", "svm_rbf",
                  "svm_poly", "svm_linear", "mlp")) {
    expect_true("mojolearn" %in% parsnip::show_engines(model)$engine, info = model)
  }
  modes <- parsnip::show_engines("rand_forest")
  expect_setequal(modes$mode[modes$engine == "mojolearn"], c("classification", "regression"))
  expect_silent(mojolearn:::.ml_parsnip_register())
  expect_identical(parsnip::show_engines("rand_forest"), modes)
  expect_false("mojolearn" %in% parsnip::show_engines("boost_tree")$engine)
  spec <- function(s, mode, ...) parsnip::set_mode(parsnip::set_engine(s, "mojolearn", ...), mode)
  x <- mtcars[, c("wt", "hp", "disp")]
  y <- mtcars$mpg
  # THE TRANSLATION IS THE CORE'S (mojolearn_estimator_new_framework, core/member_parsnip.mojo: the renames, penalty as
  # 1 / C, the elastic net choice, every refusal in words; its native check core_params_check.mojo and the C program's
  # smoke_core_params.h): R hands parsnip's model, mode and arguments by parsnip's names and set_engine()'s by the
  # estimator's, as given. So this case reads what R handed over (stub.made, the stub's record of that call); the
  # class the core chooses and its refusals are not R's and are not asserted here.
  made <- function() stub_call("stub.made")$call
  enet <- parsnip::fit_xy(spec(parsnip::linear_reg(penalty = 0.1, mixture = 0.5), "regression"), x = x, y = y)
  rec <- made()
  expect_true(startsWith(rec, "framework parsnip model=linear_reg mode=regression"), info = rec)
  expect_true(has(record_line(rec, "value penalty"), "0.1"), info = rec)
  expect_true(has(record_line(rec, "value mixture"), "0.5"), info = rec)
  invisible(parsnip::fit_xy(spec(parsnip::linear_reg(mixture = 0.5), "regression", alpha = 0.1), x = x, y = y))
  rec <- made()
  expect_true(has(record_line(rec, "value alpha"), "0.1") && has(record_line(rec, "value mixture"), "0.5"), info = rec)
  invisible(parsnip::fit_xy(spec(parsnip::rand_forest(trees = 7), "regression", random_state = 9), x = x, y = y))
  rec <- made()
  expect_true(startsWith(rec, "framework parsnip model=rand_forest mode=regression"), info = rec)
  expect_true(has(record_line(rec, "value trees"), "7") && has(record_line(rec, "value random_state"), "9"), info = rec)
  # R's part of the other rules: each argument registered with parsnip (R/tidymodels.R .ml_parsnip_models; an
  # unregistered one parsnip drops silently) reaches the core by parsnip's name as given, so the core can map or refuse
  # it (the C program's member case core_forms_parsnip_rules: cost_complexity, dropout, activation, weight_func, margin)
  invisible(parsnip::fit_xy(spec(parsnip::decision_tree(cost_complexity = 0.01, tree_depth = 3), "regression"),
                            x = x, y = y))
  rec <- made()
  expect_true(startsWith(rec, "framework parsnip model=decision_tree mode=regression"), info = rec)
  expect_true(has(record_line(rec, "value cost_complexity"), "number=0.01") &&
              has(record_line(rec, "value tree_depth"), "3"), info = rec)
  invisible(parsnip::fit_xy(spec(parsnip::mlp(dropout = 0.2, activation = "sigmoid", epochs = 50), "regression"),
                            x = x, y = y))
  rec <- made()
  expect_true(startsWith(rec, "framework parsnip model=mlp mode=regression"), info = rec)
  expect_true(has(record_line(rec, "value dropout"), "number=0.2"), info = rec)
  expect_true(has(record_line(rec, "value activation"), "text=sigmoid"), info = rec)
  expect_true(has(record_line(rec, "value epochs"), "50"), info = rec)
  invisible(parsnip::fit_xy(spec(parsnip::nearest_neighbor(neighbors = 3, weight_func = "inv"), "regression"),
                            x = x, y = y))
  rec <- made()
  expect_true(startsWith(rec, "framework parsnip model=nearest_neighbor mode=regression"), info = rec)
  expect_true(has(record_line(rec, "value weight_func"), "text=inv") &&
              has(record_line(rec, "value neighbors"), "3"), info = rec)
  invisible(parsnip::fit_xy(spec(parsnip::svm_rbf(cost = 2, margin = 0.2), "regression"), x = x, y = y))
  rec <- made()
  expect_true(startsWith(rec, "framework parsnip model=svm_rbf mode=regression"), info = rec)
  expect_true(has(record_line(rec, "value margin"), "number=0.2") && has(record_line(rec, "value cost"), "2"),
              info = rec)
  # a model the engine does not serve is handed to the core unchanged: R refuses nothing itself (the core refuses it,
  # src/core/member_parsnip.mojo `_class_of`; the stub makes a canned state)
  invisible(mojolearn_parsnip_fit(x, y, parsnip_model = "boost_tree", parsnip_mode = "classification"))
  rec <- made()
  expect_true(startsWith(rec, "framework parsnip model=boost_tree mode=classification"), info = rec)
  # a formula fit encodes factor predictors as indicator columns (parsnip's traditional encoding)
  d <- mtcars
  d$cyl <- factor(d$cyl)
  pf <- parsnip::fit(spec(parsnip::linear_reg(), "regression"), mpg ~ cyl + wt, data = d)
  expect_identical(pf$fit$feature_names, colnames(model.matrix(mpg ~ cyl + wt, d)[, -1, drop = FALSE]))
  # a fit consumes no R random numbers
  set.seed(11)
  before <- .Random.seed
  invisible(fit(random_forest_regressor(n_estimators = 5L, random_state = 9), x, y))
  expect_identical(.Random.seed, before)
})

test_that("a class name of any length is held whole: the glue caps no name", {
  m <- fit(standard_scaler(), matrix(c(1, 2, 3, 4), 2))
  long <- paste0("Stub", strrep("x", 300))
  .Call(mojolearn:::C_ml_name_state, m$state, long)
  .Call(mojolearn:::C_ml_free, m$state)
  # the freed handle keeps the class name it held (for the core's closed words): the whole 304 bytes
  expect_identical(attr(m$state, "mojolearn_class"), long)
})

test_that("a sparse X from the Matrix package reaches the core by its descriptor, read in place", {
  needs("Matrix")
  g <- Matrix::sparseMatrix(i = c(1, 2, 3), j = c(2, 3, 1), x = c(0.5, 1.5, 2.5), dims = c(3, 3), repr = "R")
  expect_s4_class(g, "dgRMatrix")
  invisible(fit(standard_scaler(), g))
  expect_true(has(last_x(), "layout=sparse", "format=csr", "rows=3", "cols=3", "nnz=3"), info = last_x())
  expect_true(has(last_x(), "counts=4,3,3"), info = last_x())
  # slot lengths that disagree with the shape are handed over as they are, with their counts: the core refuses them
  # (src/core/sparse_counts.mojo), R checks nothing itself
  bad <- g
  methods::slot(bad, "p", check = FALSE) <- c(0L, 1L, 2L, 3L, 3L)
  methods::slot(bad, "x", check = FALSE) <- c(0.5, 1.5, 2.5, 3.5)
  invisible(fit(standard_scaler(), bad))
  expect_true(has(last_x(), "layout=sparse", "rows=3", "nnz=3", "counts=5,3,4"), info = last_x())
})

test_that("transform and fit_transform of a sparse X send no dst and a RESULT and answer a sparse matrix", {
  # (lane w481: fit_transform of a sparse X sized a dense dst, which the core refuses for an output that keeps X's
  # structure; it is one fit call with the fit output, no dst and a RESULT, as transform is; the stand-in answers its
  # canned group "sparse_same")
  needs("Matrix")
  x <- Matrix::sparseMatrix(i = c(1, 1, 2), j = c(1, 3, 2), x = c(1, 2, 3), dims = c(2, 3), repr = "R")
  want <- matrix(c(0.5, 0, 0, 2.5, 1.5, 0), 2)
  m <- log1p_transformer()
  out <- fit_transform(m, x)
  rec <- stub_call("stub.last")$call
  expect_true(startsWith(rec, "member op=3\n"), info = rec)
  expect_identical(record_line(rec, "out"), "out dst=0 result=1")
  # (lane w712a: a dgRMatrix whose slots the core wrote, mojolearn_sparse_write)
  expect_s4_class(out, "dgRMatrix")
  expect_identical(list(out@j, out@p, out@x), list(c(0L, 2L, 1L), c(0L, 2L, 3L), c(0.5, 1.5, 2.5)))
  expect_equal(unname(as.matrix(out)), want)
  # an answer whose rows are not ascending comes out ascending, as that class requires
  slots <- .Call(mojolearn:::C_ml_sparse_slots, c(3, 1, 2), c(2L, 0L, 1L), c(0L, 2L, 3L), c(2L, 3L))
  expect_identical(slots, list(j = c(0L, 2L, 1L), p = c(0L, 2L, 3L), x = c(1, 3, 2)))
  fitted <- attr(out, "model")
  out2 <- transform(fitted, x)
  rec <- stub_call("stub.last")$call
  expect_true(startsWith(rec, "member op=9\n"), info = rec)
  expect_identical(record_line(rec, "out"), "out dst=0 result=1")
  expect_equal(unname(as.matrix(out2)), want)
})

test_that("a plain fitted attribute is read by name in the core's presented form and stored dtype, R adding nothing", {
  # (the stub answers the canned group "attributes" of src/capi/tests/stand_in/canned.json for a fitted state; a
  # position attribute's base 1 is the core's, from the state's index base, so over the stub the canned 0 and 1 come
  # back as given: R itself adds no base)
  m <- fit(dbscan(eps = 0.5, min_samples = 2L), matrix(c(1, 2, 3, 4), nrow = 2))
  idx <- attribute(m, "core_sample_indices_")
  expect_identical(typeof(idx), "integer")
  expect_identical(as.vector(idx), c(0L, 1L))
  expect_identical(as.vector(attribute(m, "n_iter_")), 3L)  # (a bounded count, an int64 field: R's integer)
  err <- tryCatch(attribute(dbscan(eps = 0.5, min_samples = 2L), "core_sample_indices_"), error = conditionMessage)
  expect_true(grepl("NotFittedError", err), info = err)
})

test_that("a DLPack tensor's owner: refused without an address, its form the direct one (lane w687)", {
  # (R makes no C struct: a tensor itself is the producer's external pointer; the owner's lifetime is the glue's C
  # finalizer. What R itself does is traced here: the refusals and the array form the glue packs.)
  expect_error(dlpack_tensor(new("externalptr")), "takes an external pointer to a DLManagedTensor")
  expect_error(dlpack_out(1), "takes a DLPack tensor")
  fake <- structure(list(), class = "mojolearn_dlpack")
  expect_identical(mojolearn:::.ml_function_array(fake)[[4]], "dlpack")
  expect_identical(mojolearn:::.ml_function_array(structure(list(fake), class = "mojolearn_dlpack_out"))[[4]],
                   "dlpack_out")
  expect_identical(mojolearn:::.ml_function_array(fake)[[2]], integer(0))  # rank 0: the core reads the tensor's shape
})

test_that("a lent CPU DLPack tensor goes in as itself, the host array's elements, its deleter once (lane w691)", {
  # dlpack_lend(): the core makes a kDLCPU tensor over R's own doubles (mojolearn_dlpack_lend, no copy); given to a
  # function as itself (the direct form), the stand-in describes it as the core does and records the same elements as
  # the host vector's own record; dlpack_free() calls the deleter once (stub.lends: one lent, one released), a second
  # free does nothing
  x <- c(1, 2, 3, 4)
  host <- record_line(echo(list(a = x)), "array a")
  before <- stub_call("stub.lends")
  t <- dlpack_lend(x)
  dl <- record_line(echo(list(a = t)), "array a")
  expect_true(has(dl, "layout=dlpack", "dtype=F64", "shape=4", "sum=10"), info = dl)
  expect_true(has(host, "dtype=F64", "shape=4", "sum=10"), info = host)
  mid <- stub_call("stub.lends")
  expect_equal(as.numeric(mid$lent), as.numeric(before$lent) + 1)
  expect_equal(as.numeric(mid$released), as.numeric(before$released))
  dlpack_free(t)
  dlpack_free(t)
  after <- stub_call("stub.lends")
  expect_equal(as.numeric(after$lent), as.numeric(before$lent) + 1)
  expect_equal(as.numeric(after$released), as.numeric(before$released) + 1)
  # lane w701a: a lent tensor views an R vector, never changed in place, so it is lent read-only: the core refuses it
  # where a call writes the array (the native check interchange_check and the verify test
  # identity.nn-init.constant.dlpack-read-only-refused); the stand-in's record shows what was lent
  expect_true(has(dl, "read_only=1"), info = dl)
})

test_that("a frozen distribution's method makes its function form's call (lane w705b)", {
  # the same record (stub.last keeps a schema function's call too), so the same answer, bit for bit: a method of an own
  # array, of none, of an optional array and of values, given by name or by position
  norm <- mojolearn:::stats_norm
  last <- function() stub_call("stub.last")$call
  d <- norm$frozen(loc = 1, scale = 2)
  x <- c(0, 1, 2)
  same <- function(name, plain, frozen) {
    force(plain)
    want <- last()
    force(frozen)
    expect_true(startsWith(want, paste0("function stats.norm.", name, "\n")), info = want)
    expect_identical(last(), want)
  }
  same("cdf", norm$cdf(x, loc = 1, scale = 2), d$cdf(x))
  same("mean", norm$mean(loc = 1, scale = 2), d$mean())
  same("interval", norm$interval(0.9, loc = 1, scale = 2), d$interval(0.9))
  same("expect", norm$expect(loc = 1, scale = 2, lb = 0), d$expect(lb = 0))
  same("rvs", norm$rvs(loc = 1, scale = 2, size = 3L, random_state = 7L), d$rvs(size = 3L, random_state = 7L))
  same("rvs", norm$rvs(loc = 1, scale = 2, size = 3L, random_state = 7L), d$rvs(3L, 7L))
  expect_error(norm$frozen(locc = 1))
})

test_that("an interpolator object makes its functions' calls (lane w779)", {
  # interp1d holds the data as they are: its call is interp1d_values' with them; RegularGridInterpolator's method given at
  # the call stands for the held one, and one not given leaves it
  ip <- mojolearn:::interpolate
  last <- function() stub_call("stub.last")$call
  x <- c(0, 1, 3)
  y <- c(0, 10, 30)
  expect_null(ip$interp1d_values)  # (the body of interp1d's one method: called by its path, no function of the package)
  stub_call("interpolate.interp1d_values", list(x = x, y = y, xnew = c(0.5, 2)),
            list(kind = "nearest", assume_sorted = TRUE))
  want <- last()
  s <- ip$interp1d(x, y, "nearest", assume_sorted = TRUE)
  s(c(0.5, 2))
  expect_identical(last(), want)
  expect_identical(s$x, x)
  v <- matrix(c(1, 2, 3, 4), 2, 2)
  g <- ip$RegularGridInterpolator(list(c(0, 1), c(0, 1)), v, method = "nearest")
  ip$interpn(list(c(0, 1), c(0, 1)), v, matrix(0.5, 1, 2), method = "nearest")
  want <- last()
  g(matrix(0.5, 1, 2))
  expect_identical(last(), want)
  ip$interpn(list(c(0, 1), c(0, 1)), v, matrix(0.5, 1, 2), method = "linear")
  want <- last()
  g(matrix(0.5, 1, 2), "linear")
  expect_identical(last(), want)
  expect_error(ip$interp1d(x, y, kinds = "nearest"))
  expect_error(s(c(0.5, 2), 1))
  expect_error(s$derivative)
})

test_that("an interpolator object is changed into another (lane w785)", {
  # set_yi answers the changed object, which then makes the calls of one made with the new values; the first one stays
  ip <- mojolearn:::interpolate
  last <- function() stub_call("stub.last")$call
  x <- c(0, 1, 3)
  y <- c(0, 10, 30)
  z <- c(5, 6, 8)
  first <- ip$BarycentricInterpolator(x, y)
  fresh <- ip$BarycentricInterpolator(x, z)
  first(c(0.5, 2))
  old <- last()
  fresh(c(0.5, 2))
  want <- last()
  expect_false(identical(want, old))
  changed <- first$set_yi(z)
  expect_true(startsWith(last(), "function interpolate.barycentric_weights\n"))
  expect_true(grepl("\narray yi ", last(), fixed = TRUE))
  expect_identical(changed$yi, z)
  expect_identical(first$yi, y)
  changed(c(0.5, 2))
  expect_identical(last(), want)
  first(c(0.5, 2))
  expect_identical(last(), old)
})

test_that("a nonlinear constraint is sent whole (lane w819)", {
  # its program goes as its handle, a side as one number or one a value (infinite ones too), keep_feasible as given
  rule <- nonlinear_constraint(user_objective("g.prog"), 1.5, c(2, Inf), keep_feasible = TRUE)
  rec <- stub_call("stub.last")$call
  expect_true(has(record_line(rec, "value fun"), "kind=ESTIMATOR"))
  expect_true(has(record_line(rec, "value lb"), "number=1.5"))
  expect_true(has(record_line(rec, "value ub"), " count=2"))
  expect_true(has(record_line(rec, "value keep_feasible"), "kind=BOOL"))
})

test_that("an object is its array and has its operators (lane w813)", {
  # a BFGS object is its strategy where a function takes an array; StateSpace's operators are its methods' calls, with
  # another system, a number on either side, and alone
  opt <- mojolearn:::optimize_fns
  last <- function() stub_call("stub.last")$call
  rule <- opt$BFGS()
  opt$rosen(rule$strategy)
  want <- last()
  opt$rosen(rule)
  expect_identical(last(), want)
  expect_true(startsWith(want, "function optimize.rosen\n"))
  # (lane w819: a k-d tree, which holds no fit, is the points it was made of)
  points <- matrix(c(0, 1, 2, 3), 2, 2)
  opt$rosen(points)
  want <- last()
  opt$rosen(mojolearn:::spatial$KDTree(points))
  expect_identical(last(), want)
  one <- matrix(1, 1, 1)
  a <- mojolearn:::signal$StateSpace(one, one, one, one)
  b <- mojolearn:::signal$StateSpace(one, one, one, one)
  joined <- list(series = function() a * b, parallel = function() a + b, difference = function() a - b)
  for (name in names(joined)) {
    joined[[name]]()
    expect_true(startsWith(last(), sprintf("function signal.system_%s\n", name)))
    expect_true(grepl("\narray other_A ", last(), fixed = TRUE))
  }
  pairs <- list(scaled = list(function() a * 2, function() a$scaled(2)),
                scaled_output = list(function() 2 * a, function() a$scaled_output(2)),
                divided = list(function() a / 2, function() a$divided(2)),
                offset_from = list(function() 2 - a, function() a$offset_from(2)),
                negated = list(function() -a, function() a$negated()))
  for (name in names(pairs)) {
    pairs[[name]][[2L]]()
    want <- last()
    pairs[[name]][[1L]]()
    expect_identical(last(), want)
    expect_true(startsWith(want, sprintf("function signal.system_%s\n", name)))
  }
})

test_that("a path object brings its knots and its interpolation (lane w1325)", {
  # a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with them; knots
  # that the call gives itself stand (an interpolation is the path's own: R's default is there in every call)
  cde <- mojolearn:::cde
  last <- function() stub_call("stub.last")$call
  func <- user_objective(program = "g.prog")
  path <- cde$LinearInterpolation(c(0, 1, 3))
  cde$cdeint(path$X, func, c(1, 2), c(0, 2), grid_points = path$grid_points, interpolation = "linear")
  want <- last()
  cde$cdeint(path, func, c(1, 2), c(0, 2))
  rec <- last()
  expect_true(startsWith(rec, "function cde.cdeint\n"))
  expect_true(has(record_line(rec, "value func"), "kind=ESTIMATOR"))
  for (head in c("array X", "array grid_points", "value interpolation")) {
    expect_identical(record_line(rec, head), record_line(want, head))
  }
  expect_true(has(record_line(rec, "value interpolation"), "text=linear"))
  cde$cdeint(path, func, c(1, 2), c(0, 2), grid_points = c(4, 5, 6, 7))
  expect_true(has(record_line(last(), "array grid_points"), "sum=22"))
})

# NAMED OMISSIONS, printed and counted on every run like the other languages': R code that runs on an answer the stub
# does not give (a method other than fit / predict / transform / predict_proba / score, a library function). (A classifier's factor levels, predict_proba's column names, R's NA words and the INT_NA lending are forms
# cases above.)
ml_forms_omitted <- c(
  "ParameterGrid's R protocols (length, [[ ]]): read the core's grid items (mojolearn_estimator_grid, not answered)",
  "get_depth, a method without X: the stub answers only fit, predict, transform, predict_proba and score",
  "PLS's transform of X and y, two outputs: the stub's transform has one",
  "get_feature_names_out's names: a method the stub does not answer",
  "partial_fit's classes keyword: a method the stub does not answer",
  "accuracy_score's TEXT labels: a library function the stub does not answer",
  "a DLPack tensor sent and freed once (lane w687): R makes no DLManagedTensor without C; the C glue's owner is traced"
)
for (o in ml_forms_omitted) cat(sprintf("OMITTED %s\n", o))
cat(sprintf("OMITTED %d named (R forms)\n", length(ml_forms_omitted)))
