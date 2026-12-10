# SPDX-License-Identifier: Apache-2.0
# THE MEMBER CASE INTERPRETER of the R runner (lane mrun-g2, 2026-12-09; the form: docs/plans/CONFORMANCE_MEMBER_CASES.md;
# the records: tools/ops/conformance_cases.py `member_records`; the reference: src/capi/tests/member_cases_run.h, whose
# function each function below names in brackets). Sourced after helper-conformance_cases.R (mlc_file, mlc_root,
# mlc_stated, mlc_array, mlc_elem, mlc_fn); test-member-cases.R replays every M record with it.
#
# Each M record is ONE CASE: make the case's estimator by name through the package's constructor function (embedding(),
# ridge(), ...), then each call in order through the PUBLIC API: the method's R function (fit, predict, transform,
# forward, ...: the generic of the method's public name), attribute(), save_model() / model_format() / load_model(),
# set_params(), fitted_digest(). A call's inputs are literal (the record's values and arrays, row-major) or named
# earlier results ("$k": a state; "$k.field": an output, passed as the adapter answered it). After the call, the
# refusal that applies on this library's column, or else every expectation that applies, with the C runner's meanings.
# There is NO per-case code.
#
# R models are VALUES: a fit returns the fitted model, set_params returns a new one. The interpreter keeps the answer
# under the state's name (`on`) so the next call of the case sees the fitted model, as the C state is fitted in place.
#
# What R cannot run is SKIPPED with the case's name and the reason (testthat's skip), never passed:
# - an estimator or a method R does not offer (no constructor / no function of the method's public name);
# - a value R cannot pass as its kind (mlc_stated's reasons: a tuple or an integer list of one element, an integer
#   beyond int32), an array of dtype BF16 (R has no 16-bit float);
# - `clone`: R offers no clone (an R model is a value; set_params returns a new model, a refit copies the state);
# - a fit's `classes` word other than "none" / "labels" (R's fit sends the class word itself);
# - per WORD, the case still running every other check: `dtype` of a number output beyond its R type family (R holds
#   float32 and float64 alike as double, int64 / uint32 as double: F32 vs F64 and the integer widths cannot be told
#   apart; the family is checked: double, integer, complex, raw, logical, character).
# Shapes: R holds a scalar as a vector of one, so an expected shape [] and [1] both match a vector of length one.
# Refusals: R's condition does not tell the core's refusal from the adapter's stop(); any error's message is compared.
#
# Positions: an R state counts from 1. A value of a keyword the method or the constructor marks a position is sent
# from 1 (mlc_stated's `positions`); an expectation the record marks `"positions": true` is compared from 1 (+1 on each
# value >= 0; -1, the core's none, as it is). The generator owes that mark (lane mrun-g2 RESULT).
#
# OWNERSHIP: R frees a state when its model is collected (the glue's finalizer); the case's slots keep every model and
# input array alive to the case's end, as mc_case_free's order.
#
# Serial by nature: one case at a time in one R process (the cases share one library load), as the C runner.

# ---- the case: its named results, failures, word skips

mc_new_case <- function(r) {
  c <- new.env(parent = emptyenv())
  c$lane <- r$lane
  c$name <- r$name
  c$call <- -1L
  c$op <- "make"
  c$slots <- list()
  c$fails <- character(0)
  c$word_skips <- character(0)
  c
}

# [mc_fail]
mc_fail <- function(c, msg) {
  head <- if (c$call < 0L) sprintf("member case %s.%s (the make)", c$lane, c$name)
          else sprintf("member case %s.%s call %d (%s)", c$lane, c$name, c$call, c$op)
  c$fails <- c(c$fails, paste0(head, ": ", msg))
  invisible(NULL)
}

mc_word_skip <- function(c, msg) {
  c$word_skips <- c(c$word_skips, sprintf("member case %s.%s call %d: %s", c$lane, c$name, c$call, msg))
  invisible(NULL)
}

# a call R cannot make: the case is SKIPPED with `why`
mc_skip <- function(why) stop(structure(list(message = why, call = NULL), class = c("mc_skip", "error", "condition")))
# a record this runner cannot read (MC_BROKEN): a FAIL naming the call, never read as the library's refusal
mc_broken <- function(why) {
  stop(structure(list(message = why, call = NULL), class = c("mc_broken", "error", "condition")))
}

# [mc_column_matches]: TRUE / FALSE, NA for a word this runner does not know (the case fails, never skipped)
mc_column <- function(word) {
  col <- mojolearn_column()
  gpu <- identical(col$device, "gpu")
  fast <- identical(col$numeric_mode, "fast")
  if (is.null(word) || identical(word, "any")) return(TRUE)
  switch(word,
    cpu = !gpu, gpu = gpu, identical = !fast, fast = fast, gpu_identical = gpu && !fast, gpu_fast = gpu && fast,
    gpu_fast_cuda_hip = gpu && fast && col$vendor %in% c("cuda", "hip"),
    NA)
}

# [mc_case_dir, mc_text]: {case_dir} is $MOJOLEARN_CASE_DIR, else build/capi (the cases run at the repository root)
mc_case_dir <- function() {
  d <- Sys.getenv("MOJOLEARN_CASE_DIR", "")
  if (nzchar(d)) d else "build/capi"
}
mc_text <- function(s) if (is.character(s)) gsub("{case_dir}", mc_case_dir(), s, fixed = TRUE) else s

mc_num <- function(x) mlc_elem(x)
mc_base1 <- function(v) if (is.numeric(v)) ifelse(v >= 0, v + 1, v) else v

# ---- reading an output: the adapter's answer as data [mc_field, mc_element]

# a vector, matrix or array read row-major (the last axis varying fastest), as the C runner reads a RESULT field
mc_flat <- function(v) {
  d <- dim(v)
  if (is.null(d)) as.vector(v) else as.vector(aperm(v, rev(seq_along(d))))
}

# one output as data: its R type family, extents, elements as double (a complex element its (re, im) parts), texts,
# and the value itself (an input of a later call)
mc_field <- function(x) {
  # (a factor, R's labels: its labels, as numbers when every label is one, else as texts)
  if (is.factor(x)) {
    labels <- as.character(x)
    numbers <- suppressWarnings(as.numeric(labels))
    x <- if (anyNA(numbers)) labels else numbers
  }
  shape <- if (is.null(dim(x))) length(x) else dim(x)
  if (is.null(x)) return(list(family = "none", shape = integer(0), values = double(0), texts = NULL, raw = x))
  if (is.character(x)) return(list(family = "character", shape = shape, values = double(0),
                                   texts = mc_flat(x), raw = x))
  if (is.complex(x)) {
    flat <- mc_flat(x)
    return(list(family = "complex", shape = shape, values = as.double(rbind(Re(flat), Im(flat))), texts = NULL, raw = x))
  }
  if (is.raw(x)) return(list(family = "raw", shape = shape, values = as.double(as.integer(mc_flat(x))), texts = NULL,
                             raw = x))
  if (is.logical(x) || is.numeric(x)) {
    family <- if (is.logical(x)) "logical" else if (is.integer(x)) "integer" else "double"
    return(list(family = family, shape = shape, values = as.double(mc_flat(x)), texts = NULL, raw = x))
  }
  # (a model, a tensor handle, a nested list: no elements; an expectation of its data fails by its checks)
  list(family = class(x)[[1L]], shape = integer(0), values = double(0), texts = NULL, raw = x)
}

# the R type families a dtype word comes back as, and whether R tells the word itself apart within the family
mc_dtype_families <- list(F32 = "double", F64 = "double", I32 = c("integer", "double"), I64 = c("integer", "double"),
                          U32 = c("integer", "double"), I8 = c("integer", "double"),
                          U8 = c("raw", "logical", "integer", "double"), BF16 = "double", C64 = "complex",
                          C128 = "complex", TEXT = "character", BOOL = "logical")
mc_dtype_exact <- c("C64" = FALSE, "C128" = FALSE, "TEXT" = TRUE, "BOOL" = TRUE)

# an answer of several outputs: a named list (not a data frame, not a model)
mc_is_outputs <- function(v) is.list(v) && !is.null(names(v)) && !is.data.frame(v) && !inherits(v, "mojolearn_model")

# [mc_read] output `name` of slot `s` ("" its one output): a field, or NULL with the reason recorded
mc_read <- function(c, s, name) {
  if (identical(s$kind, "answer")) {
    v <- s$value
    if (mc_is_outputs(v)) {
      if (!nzchar(name)) {
        if (length(v) == 1L) return(mc_field(v[[1L]]))
        return(mc_fail(c, sprintf("the call answers %d outputs (%s): the expectation names one (of)", length(v),
                                  paste(names(v), collapse = ", "))))
      }
      if (name %in% names(v)) return(mc_field(v[[name]]))
      return(mc_fail(c, sprintf("no output %s (the call answers %s)", name, paste(names(v), collapse = ", "))))
    }
    return(mc_field(v))
  }
  if (identical(s$kind, "fields")) {
    i <- if (!nzchar(name)) 1L else match(name, s$names)
    if (!is.na(i) && length(s$values) >= i) return(mc_field(s$values[[i]]))
  }
  mc_fail(c, sprintf("the call holds no output %s", if (nzchar(name)) name else "(its one)"))
}

# [mc_read_ref] "$k" or "$k.field" of an earlier call
mc_read_ref <- function(c, ref) {
  dot <- regexpr(".", ref, fixed = TRUE)
  head <- if (dot < 0L) ref else substr(ref, 1L, dot - 1L)
  s <- c$slots[[head]]
  if (is.null(s)) return(mc_fail(c, sprintf("%s: no earlier result %s (refused, or never made)", ref, head)))
  mc_read(c, s, if (dot < 0L) "" else substring(ref, dot + 1L))
}

# ---- inputs: values, arrays [mc_values, mc_arrays]

# the record's values as a named R list; `positions` the keys the method marks positions (sent from 1)
mc_values <- function(c, list_in, positions = character(0)) {
  out <- list()
  for (v in list_in) {
    if (identical(v$kind, "estimator")) {
      s <- c$slots[[v$ref]]
      if (is.null(s) || !identical(s$kind, "state")) mc_broken(sprintf("value %s: %s is no state of this case", v$key, v$ref))
      out[v$key] <- list(s$model)
      next
    }
    if (!(v$kind %in% c("int", "float", "bool", "str", "None", "numbers", "integers", "texts"))) {
      mc_broken(sprintf("a value of kind %s this runner does not know", v$kind))
    }
    raw <- switch(v$kind, int = v$integer, float = v$number, bool = v$integer, str = mc_text(v$text), None = NULL,
                  numbers = v$tuple, integers = v$integers,
                  texts = if (length(v$texts) == 0L) character(0) else vapply(v$texts, function(t) mc_text(t), ""))
    if (identical(v$kind, "float")) raw <- mc_num(raw)
    s <- mlc_stated(v$kind, raw, positions = v$key %in% positions)
    if (!is.null(s$why)) mc_skip(sprintf("R cannot pass the value %s: %s", v$key, s$why))
    out[v$key] <- list(s$value)
  }
  out
}

# one array of the record: literal (helper-conformance_cases.R's mlc_array: R's type for its dtype, row-major data;
# BOOL as logical), or "$k.field" (the earlier output as the adapter answered it)
mc_array <- function(c, a) {
  if (is.character(a$ref) && nzchar(a$ref)) {
    f <- mc_read_ref(c, a$ref)
    if (is.null(f)) mc_broken(sprintf("array %s: %s cannot be read", a$key, a$ref))
    return(f$raw)
  }
  if (identical(a$dtype, "BOOL")) {
    v <- vapply(a$data, function(x) as.double(x) != 0, logical(1))
    shape <- as.integer(unlist(a$shape))
    if (length(shape) == 2L) return(matrix(v, nrow = shape[[1L]], ncol = shape[[2L]], byrow = TRUE))
    if (length(shape) > 2L) return(aperm(array(v, dim = rev(shape)), rev(seq_along(shape))))
    return(v)
  }
  s <- mlc_array(a)
  if (!is.null(s$why)) mc_skip(s$why)
  s$value
}

# ---- the calls

# the R function of a method: the generic of its public name (offer.public_name: MCMC's fit is R's run), NULL when R
# offers none
mc_function <- function(cls, method) {
  spec <- mojolearn:::.ml_spec(cls)
  if (is.null(spec) || !(method %in% names(spec$methods))) return(NULL)
  pub <- spec$public
  rname <- if (!is.null(pub) && method %in% pub) names(pub)[[match(method, pub)]] else method
  get0(rname, envir = asNamespace("mojolearn"), mode = "function")
}

# [mc_method] a method call through its R function: a rich method takes every input by name; any other takes X
# second and y, sample_weight, the declared arrays and the values by name
mc_method <- function(c, on, method, call) {
  fn <- mc_function(on$cls, method)
  if (is.null(fn)) mc_skip(sprintf("%s.%s: R offers no function of that name for the model (a call by an unknown name cannot be written)",
                                   on$cls, method))
  if (!(call$classes %in% c(0L, -1L))) mc_skip(sprintf("a fit's classes word %s: R's fit sends the class word itself",
                                                      call$classes))
  meth <- mojolearn:::.ml_spec(on$cls)$methods[[method]]
  kw <- mc_values(c, call$values, if (is.null(meth$position_params)) character(0) else meth$position_params)
  X <- NULL
  y <- NULL
  w <- NULL
  for (a in call$arrays) {
    v <- mc_array(c, a)
    switch(a$to, x = { X <- v }, y = { y <- v }, weights = { w <- v }, { kw[a$key] <- list(v) })
  }
  if (!is.null(y)) kw["y"] <- list(y)
  if (!is.null(w)) kw["sample_weight"] <- list(w)
  if (!is.null(meth$rich)) {
    if (!is.null(X)) kw["X"] <- list(X)
    return(do.call(fn, c(list(on$model), kw)))
  }
  do.call(fn, c(list(on$model, X), kw))
}

# [mc_make] a model of `cls` by its constructor function; construct values as the E records' (positions from 1)
mc_make <- function(c, cls, construct) {
  fn <- mlc_fn(cls)
  if (is.null(fn)) mc_skip(sprintf("estimator %s is not offered in R (no constructor function)", cls))
  spec <- mojolearn:::.ml_spec(cls)
  for (k in seq_along(construct)) {
    if (is.character(construct[[k]]$value)) construct[[k]]$value <- mc_text(construct[[k]]$value)
  }
  params <- mlc_named(construct, spec$position_params)
  if (!is.null(params$why)) mc_skip(params$why)
  do.call(get(fn, envir = asNamespace("mojolearn")), params$value)
}

# expr's answer and its error: list(value, error); a skip or a broken record passes through. The adapter's warnings
# (the core's notices) are not checked, as the C runner does not read them.
mc_try <- function(expr) {
  tryCatch(list(value = suppressWarnings(expr), error = NULL),
           mc_skip = function(e) stop(e), mc_broken = function(e) stop(e),
           error = function(e) list(value = NULL, error = e))
}

# [mc_refusal_here] the refusal of this call that applies on this library's column (NULL: none)
mc_refusal_here <- function(list_in) {
  for (r in list_in) if (isTRUE(mc_column(r$column))) return(r)
  NULL
}

# [mc_check_refusal] the error against refusal `r` (match text / prefix / contains / not_contains / any)
mc_check_refusal <- function(c, err, r) {
  want <- r$text
  if (is.null(err)) return(mc_fail(c, sprintf("was not refused (expected %s \"%s\")", r$match, want)))
  got <- conditionMessage(err)
  good <- switch(r$match,
    text = identical(got, want), prefix = startsWith(got, want), contains = grepl(want, got, fixed = TRUE),
    not_contains = nzchar(got) && !grepl(want, got, fixed = TRUE), any = nzchar(got), FALSE)
  if (!good) mc_fail(c, sprintf("refused with\n  got:  %s\n  want (%s): %s", got, r$match, want))
  invisible(NULL)
}

# ---- the expectations [mc_close, mc_expect]

# float64 bits of x (the same bits: tolerance and rtol 0)
mc_bits <- function(x) writeBin(as.double(x), raw(), endian = "little")

mc_close <- function(got, want, tol, rtol, absolute) {
  if (absolute) {
    got <- abs(got)
    want <- abs(want)
  }
  if (is.nan(want)) return(is.nan(got))
  if (is.na(got)) return(FALSE)
  if (tol == 0 && rtol == 0) return(identical(mc_bits(got), mc_bits(want)))
  if (is.infinite(want)) return(got == want)
  abs(got - want) <= tol + rtol * abs(want)
}

mc_expect <- function(c, s, x) {
  here <- mc_column(x$column)
  if (is.na(here)) return(mc_fail(c, sprintf("an expectation's column word this runner does not know: %s", x$column)))
  if (!here) return(invisible(NULL))
  of <- x$of
  tol <- mc_num(x$tolerance)
  rtol <- mc_num(x$rtol)
  absolute <- isTRUE(x$abs)
  shift <- isTRUE(x$positions)
  want_of <- function(v) { w <- mc_num(v); if (shift) mc_base1(w) else w }
  what <- if (nzchar(of)) of else "its output"
  f <- mc_read(c, s, of)
  if (is.null(f)) return(invisible(NULL))
  if (!is.null(x$dtype)) {
    families <- mc_dtype_families[[x$dtype]]
    if (!(f$family %in% families)) {
      mc_fail(c, sprintf("%s: an R %s, expected dtype %s (R's %s)", what, f$family, x$dtype,
                         paste(families, collapse = " / ")))
    } else if (!isTRUE(mc_dtype_exact[x$dtype])) {
      mc_word_skip(c, sprintf("dtype %s of %s: checked as R's %s only (R holds float32 and float64 alike as double, int64 and uint32 as double)",
                              x$dtype, what, f$family))
    }
  }
  if (!is.null(x$shape)) {
    want <- as.integer(unlist(x$shape))
    same <- identical(as.integer(f$shape), want) || (length(want) == 0L && identical(as.integer(f$shape), 1L))
    if (!same) mc_fail(c, sprintf("%s: shape [%s] differs from the expected shape [%s]", what,
                                  paste(f$shape, collapse = ", "), paste(want, collapse = ", ")))
  }
  if (!is.null(x$text) && (is.null(f$texts) || length(f$texts) == 0L || !identical(f$texts[[1L]], x$text))) {
    mc_fail(c, sprintf("%s: text\n  got:  %s\n  want: %s", what,
                       if (is.null(f$texts) || length(f$texts) == 0L) "(no text)" else f$texts[[1L]], x$text))
  }
  for (key in c("contains", "not_contains")) {
    if (is.null(x[[key]])) next
    neg <- key == "not_contains"
    t <- if (is.null(f$texts)) NULL else paste0(paste(f$texts, collapse = "\n"), "\n")
    for (p in x[[key]]) {
      has <- !is.null(t) && grepl(p, t, fixed = TRUE)
      if (has == neg) mc_fail(c, sprintf("%s: the text %s \"%s\": %s", what, if (neg) "holds" else "lacks", p,
                                         if (is.null(t)) "(no text)" else substr(t, 1L, 600L)))
    }
  }
  if (!is.null(x$values)) {
    want <- vapply(x$values, want_of, numeric(1))
    if (length(f$values) != length(want)) {
      mc_fail(c, sprintf("%s: %d elements, expected %d", what, length(f$values), length(want)))
    }
    for (i in seq_len(min(length(f$values), length(want)))) {
      if (!mc_close(f$values[[i]], want[[i]], tol, rtol, absolute)) {
        mc_fail(c, sprintf("%s[%d] = %.17g, expected %.17g (tolerance %g, rtol %g%s)", what, i - 1L, f$values[[i]],
                           want[[i]], tol, rtol, if (absolute) ", sign-free" else ""))
      }
    }
  }
  for (key in c("same_as", "differs_from")) {
    if (is.null(x[[key]])) next
    differ <- key == "differs_from"
    g <- mc_read_ref(c, x[[key]])
    if (is.null(g)) next
    same <- length(g$values) == length(f$values) && is.null(f$texts) == is.null(g$texts)
    if (same && !is.null(f$texts)) same <- identical(f$texts, g$texts)
    if (same && is.null(f$texts)) {
      for (i in seq_along(f$values)) {
        if (!mc_close(f$values[[i]], g$values[[i]], if (differ) 0 else tol, if (differ) 0 else rtol, absolute)) {
          same <- FALSE
          break
        }
      }
    }
    if (same == differ) mc_fail(c, sprintf("%s %s %s", what, if (differ) "is the same as" else "differs from", x[[key]]))
  }
  if (isTRUE(x$finite)) {
    i <- which(!is.finite(f$values))
    if (length(i) > 0L) mc_fail(c, sprintf("%s[%d] = %g is not finite", what, i[[1L]] - 1L, f$values[[i[[1L]]]]))
  }
  if (!is.null(x$range)) {
    lo <- mc_num(x$range[[1L]])
    hi <- mc_num(x$range[[2L]])
    i <- which(!(f$values >= lo & f$values <= hi))
    if (length(i) > 0L) mc_fail(c, sprintf("%s[%d] = %.17g is outside [%g, %g]", what, i[[1L]] - 1L,
                                           f$values[[i[[1L]]]], lo, hi))
  }
  if (!is.null(x$rows_sum)) {
    want <- mc_num(x$rows_sum)
    rows <- if (length(f$shape) == 2L) f$shape[[1L]] else 1L
    cols <- if (rows > 0L && length(f$values) > 0L) length(f$values) %/% rows else 0L
    for (i in seq_len(rows)) {
      total <- sum(f$values[(i - 1L) * cols + seq_len(cols)])
      if (!(abs(total - want) <= tol + rtol * abs(want))) {
        mc_fail(c, sprintf("%s row %d sums to %.17g, expected %g (tolerance %g, rtol %g)", what, i - 1L, total, want,
                           tol, rtol))
      }
    }
  }
  if (!is.null(x$monotone) && length(f$values) > 1L) {
    up <- identical(x$monotone, "up")
    d <- diff(f$values)
    i <- which(if (up) d < 0 else d > 0)
    if (length(i) > 0L) mc_fail(c, sprintf("%s is not monotone %s at %d", what, x$monotone, i[[1L]]))
  }
  if (!is.null(x$in_set)) {
    set <- vapply(x$in_set, want_of, numeric(1))
    for (i in seq_along(f$values)) {
      if (!any(vapply(set, function(w) mc_close(f$values[[i]], w, tol, rtol, absolute), logical(1)))) {
        mc_fail(c, sprintf("%s[%d] = %.17g is in none of the expected values", what, i - 1L, f$values[[i]]))
        break
      }
    }
  }
  invisible(NULL)
}

# ---- one call of the case [mc_call]

mc_state <- function(model, cls) list(kind = "state", model = model, cls = cls)

mc_call <- function(c, call) {
  op <- call$op
  name <- call$name
  as <- call$as
  c$op <- op
  on <- NULL
  if (!(op %in% c("make", "load"))) {
    on <- c$slots[[call$on]]
    if (is.null(on) || !identical(on$kind, "state")) {
      return(mc_fail(c, sprintf("on %s: no such state (refused, or never made)", call$on)))
    }
  }
  got <- switch(op,
    method = mc_try(list(kind = "answer", value = mc_method(c, on, name, call))),
    attribute = mc_try(list(kind = "fields", names = name, values = list(attribute(on$model, name)))),
    digest = mc_try(list(kind = "fields", names = "digest", values = list(fitted_digest(on$model)))),
    save = mc_try({
      bytes <- save_model(on$model)
      list(kind = "fields", names = c("format", "length"), values = list(model_format(bytes), as.double(length(bytes))),
           bytes = bytes, cls = on$cls)
    }),
    load = {
      blob <- c$slots[[call$on]]
      if (is.null(blob) || is.null(blob$bytes)) {
        return(mc_fail(c, sprintf("load %s: no saved bytes (the save refused, or never made)", call$on)))
      }
      mc_try(mc_state(load_model(blob$bytes, blob$cls), blob$cls))
    },
    make = mc_try(mc_state(mc_make(c, name, call$construct), name)),
    clone = mc_skip("clone: R offers no clone of a model (an R model is a value; set_params returns a new model)"),
    set_params = mc_try(mc_state(do.call(set_params, c(list(on$model), mc_values(c, call$values))), on$cls)),
    return(mc_fail(c, sprintf("an op this runner does not know: %s", op))))
  answer <- got$value
  err <- got$error
  # R models are values: a fit's fitted model (or a result object's "model"), set_params' new model, a call's
  # model answer replace the state of `on`; a state made by make / load is the case's under `as`
  if (!is.null(answer)) {
    if (identical(answer$kind, "state")) {
      if (op == "set_params") c$slots[[call$on]] <- answer
      else c$slots[[if (nzchar(as)) as else sprintf("#%d", c$call)]] <- answer
    } else if (identical(answer$kind, "answer")) {
      v <- answer$value
      model <- if (inherits(v, "mojolearn_model")) v else attr(v, "model")
      if (inherits(model, "mojolearn_model")) c$slots[[call$on]] <- mc_state(model, on$cls)
    }
  }
  refusal <- mc_refusal_here(call$refusal)
  if (!is.null(refusal)) {
    mc_check_refusal(c, err, refusal)
  } else if (!is.null(err)) {
    mc_fail(c, sprintf("%s refused: %s", if (nzchar(name)) name else op, conditionMessage(err)))
  } else {
    for (x in call$expect) mc_expect(c, answer, x)
  }
  # any other answer is kept under `as` (an input or a reference of later calls)
  if (!is.null(answer) && !identical(answer$kind, "state") && nzchar(as) && is.null(err) && is.null(refusal)) {
    c$slots[[as]] <- answer
  }
  invisible(NULL)
}

# ---- one case [mc_files, mc_run_case]

mc_files <- function(c, files) {
  for (f in files) {
    path <- file.path(mc_case_dir(), f$name)
    ok <- tryCatch({
      dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
      writeLines(f$text, path, sep = "", useBytes = TRUE)
      TRUE
    }, error = function(e) FALSE)
    if (!ok) {
      mc_fail(c, sprintf("the case's file %s could not be written", path))
      return(FALSE)
    }
  }
  TRUE
}

# one M record: list(case, how): how "replayed", "column" (another column's), or the reason it is SKIPPED
mc_run_case <- function(r) {
  c <- mc_new_case(r)
  here <- mc_column(r$column)
  if (is.na(here)) {
    mc_fail(c, sprintf("a column word this runner does not know: %s", r$column))
    return(list(case = c, how = "replayed"))
  }
  if (!here) return(list(case = c, how = "column"))
  tryCatch({
    if (!mc_files(c, r$files)) return(list(case = c, how = "replayed"))
    est <- r$estimator
    if (!is.null(est)) {
      got <- mc_try(mc_make(c, est, r$construct))
      if (!is.null(got$value)) c$slots[["$self"]] <- mc_state(got$value, est)
      refusal <- mc_refusal_here(r$refusal)
      if (!is.null(refusal)) {
        mc_check_refusal(c, got$error, refusal)
        return(list(case = c, how = "replayed"))
      }
      if (!is.null(got$error)) {
        mc_fail(c, sprintf("%s refused: %s", est, conditionMessage(got$error)))
        return(list(case = c, how = "replayed"))
      }
    }
    for (k in seq_along(r$calls)) {
      c$call <- k - 1L
      tryCatch(mc_call(c, r$calls[[k]]),
               mc_skip = function(e) stop(e),
               error = function(e) mc_fail(c, sprintf("the runner could not make the call: %s", conditionMessage(e))))
    }
    list(case = c, how = "replayed")
  }, mc_skip = function(e) list(case = c, how = conditionMessage(e)))
}
