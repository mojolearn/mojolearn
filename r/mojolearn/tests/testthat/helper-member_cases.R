# SPDX-License-Identifier: Apache-2.0
# THE MEMBER CASE INTERPRETER of the R runner (lane mrun-g2, 2026-12-09; case form version 2: lane mrun2-g2; the form:
# docs/plans/CONFORMANCE_MEMBER_CASES.md sections 1-5 and 8; the records: tools/ops/conformance_cases.py
# `member_records`; the reference: src/capi/tests/member_cases_run.h, whose function each function below names in
# brackets). Sourced after helper-conformance_cases.R (mlc_file, mlc_root, mlc_stated, mlc_array, mlc_elem, mlc_fn);
# test-member-cases.R replays every M record with it.
#
# Each M record is ONE CASE: make the case's estimator by name through the package's constructor function (embedding(),
# ridge(), ...), then each call in order through the PUBLIC API: the method's R function (fit, predict, transform,
# forward, ...: the generic of the method's public name), attribute(), save_model() / model_format() / load_model(),
# set_params(), clone_model(), fitted_digest(), training_digest(); version 2: a public function (the package's one
# function call, `.ml_function_outputs`, what every generated function calls), a handle attribute's models
# (`.ml_attribute_models`, what attribute() reads a state attribute with), get_params()[key] as the core answers it
# (the glue's get_param: kind, number, integer, handle, text), a framework make (parsnip's, the glue's new_framework,
# as mojolearn_parsnip_fit makes it) and a named constructor (the glue's new_named by the entry's name, as
# `.ml_construct_named`). A call's inputs are literal (the record's values and arrays, row-major; version 2: estimator
# lists, dicts, array values, values read from earlier outputs, arrays as IEEE words or from a fill rule or reshaped)
# or named earlier results ("$k": a state; "$k.field": an output, passed as the adapter answered it). After the call,
# the refusal that applies on this library's column (version 2: every phrase of a list; or_served lets the call be
# served), or else every expectation that applies, with the C runner's meanings (section 5 and 8.4: selections at /
# row / col, apply, relations to another output's view). There is NO per-case code.
#
# VERSION 2 WORDS: a record lists the version-2 words its case uses ("words"); this runner FAILS a case naming a word
# it does not know (mc_words_known, never passed by ignoring a key). R runs every word of version 2.
#
# R models are VALUES: a fit returns the fitted model, set_params returns a new one. The interpreter keeps the answer
# under the state's name (`on`) so the next call of the case sees the fitted model, as the C state is fitted in place;
# fit_transform / fit_predict keep the fitted model as the answer's attr "model" (lane thin8-g2), read the same way.
#
# What R cannot run is SKIPPED with the case's name and the reason (testthat's skip), never passed:
# - an estimator, a method or a public function R does not offer (no constructor / no function of that name);
# - a value R cannot pass as its kind (mlc_stated's reasons: an integer beyond int32; a tuple, integer list or array
#   of one element goes as a 1-d array, `mlc_one`), an array of dtype BF16 (R has no 16-bit float), an I64 / U32 word beyond 2^53 given as
#   bits (R's double holds it inexactly);
# - a fit's `classes` word other than "none" / "labels" (R's fit sends the class word itself);
# - a state taken from an output of bare int64 words (R adopts a state only as the glue hands it, an external
#   pointer: the glue adopts every state output itself, so such an output is a model already);
# - per WORD, the case still running every other check: an int64 `bits` word past 2^53 (R's double holds it inexactly).
# A `dtype` of a number output is checked by its R type family (R holds float32 and float64 alike as double, int64 /
# uint32 as double: the family is the check R makes: double, integer, complex, raw, logical, character), counted as a
# note, not a skip (lane w54-r).
# Shapes: R holds a scalar as a vector of one, so an expected shape [] and [1] both match a vector of length one.
# Refusals: R's condition does not tell the core's refusal from the adapter's stop(); any error's message is compared.
# A handle attribute's RESULT (version 2 `result`): the handles field and "family" are the core's words, as the glue's
# attribute_states answers them beside the states (lane thin9-g2).
#
# Positions: an R state counts from 1. A value of a keyword the method, the function or the constructor marks a
# position is sent from 1 (mlc_stated's `positions`); an expectation the record marks `"positions": true` is compared
# from 1 (+1 on each value >= 0; -1, the core's none, as it is): its values, in_set, not_in and partition.
#
# OWNERSHIP: R frees a state when its model is collected (the glue's finalizer); the case's slots keep every model and
# input array alive to the case's end, as mc_case_free's order.
#
# Serial by nature: one case at a time in one R process (the cases share one library load), as the C runner.

# [mc_word_known] the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS: every one)
mc_words_known <- c("ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill",
                    "reshape", "function", "result", "states", "training_digest", "get_param", "framework", "ctor",
                    "make_only", "at", "row", "col", "apply", "nan", "absent", "count", "partition", "distinct",
                    "not_in", "less_than", "at_most", "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col",
                    "ref_apply", "ref_scale", "ref_shift", "ref_plus", "ref_minus", "case_dir_expect", "or_served",
                    "contains_all", "hex",
                    # lane adopt-r-matlab: the words of src/capi/tests/member_cases_core_forms.json (core-forms)
                    "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm",
                    "named_fit")
# audit core-forms (2026-12-10): the core-forms words SKIPPED with the reason until R's adoption lane taught each one;
# lane adopt-r-matlab taught all eight (mc_words_known), none is pending
mc_core_forms_pending <- character(0)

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
  c$made <- list()  # (each state's construct values by its name: mc_check_refusal's whole-float reading)
  c$notes <- character(0)  # (a dtype checked by its R type family: counted, mc_expect)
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
mc_nums <- function(x) if (length(x) == 0L) double(0) else vapply(x, mc_num, numeric(1))
mc_base1 <- function(v) if (is.numeric(v)) ifelse(v >= 0, v + 1, v) else v

# ---- hexadecimal words (version 2 `bits`): an element's stored bytes, most significant digit first

# the bytes of a word (2 x size digits) in little-endian order, as writeBin / readBin take them
mc_word_bytes <- function(word) {
  n <- nchar(word) %/% 2L
  rev(as.raw(strtoi(substring(word, 2L * seq_len(n) - 1L, 2L * seq_len(n)), 16L)))
}
# a little-endian byte vector as its word (most significant digit first)
mc_bytes_word <- function(b) paste(rev(as.character(b)), collapse = "")
# a whole number |x| < 2^53 as the 16-digit word of its int64 (two's complement for a negative)
mc_int64_word <- function(x) {
  u <- if (x < 0) x + 2^64 else x
  pieces <- integer(4)
  for (k in 4:1) {
    pieces[[k]] <- as.integer(u %% 65536)
    u <- u %/% 65536
  }
  paste(sprintf("%04x", pieces), collapse = "")
}
# the element's value of a word of `dtype` (NA when R cannot hold it exactly: an int64 / uint32 past 2^53)
mc_word_value <- function(word, dtype) {
  b <- mc_word_bytes(word)
  switch(dtype,
    F64 = , C128 = readBin(b, "double", size = 8L, endian = "little"),
    F32 = , C64 = readBin(b, "double", size = 4L, endian = "little"),
    I32 = readBin(b, "integer", size = 4L, endian = "little"),
    I8 = readBin(b, "integer", size = 1L, signed = TRUE, endian = "little"),
    U8 = , BOOL = as.integer(b[[1L]]),
    U32 = , I64 = {
      v <- 0
      for (k in rev(seq_along(b))) v <- v * 256 + as.integer(b[[k]])
      if (dtype == "I64" && as.integer(b[[length(b)]]) >= 128L) v <- v - 2^64
      if (abs(v) >= 2^53) NA_real_ else v
    },
    NA_real_)
}
# the double nearest an int64 word's value (its bytes summed in double: past 2^53 R's best, never NA)
mc_int64_near <- function(word) {
  b <- mc_word_bytes(word)
  v <- 0
  for (k in rev(seq_along(b))) v <- v * 256 + as.integer(b[[k]])  # small-loop(a word's 8 bytes)
  if (as.integer(b[[length(b)]]) >= 128L) v <- v - 2^64
  v
}
# the stored word of element x of an R output read with words of `size` bytes: a double as float64 (8) or float32
# (4) or bfloat16 (2, its float32's top half); an integer as int32 (4) or a byte (1); NULL when R cannot tell
mc_stored_words <- function(x, family, size) {
  vapply(x, function(e) {
    if (is.na(e) && !is.nan(e)) return(NA_character_)
    if (family %in% c("integer", "raw", "logical") || (size == 1L)) {
      if (size == 1L) return(sprintf("%02x", as.integer(e) %% 256L))
      if (size == 4L) return(mc_bytes_word(writeBin(as.integer(e), raw(), size = 4L, endian = "little")))
      if (size == 8L) return(mc_int64_word(as.double(e)))
    }
    if (size == 8L) return(mc_bytes_word(writeBin(as.double(e), raw(), size = 8L, endian = "little")))
    if (size == 4L) return(mc_bytes_word(writeBin(as.double(e), raw(), size = 4L, endian = "little")))
    if (size == 2L) return(substr(mc_bytes_word(writeBin(as.double(e), raw(), size = 4L, endian = "little")), 1L, 4L))
    NA_character_
  }, character(1))
}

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
  # (version 2 `from` / `states`: a session tensor is its id, an int64, as the core answers it)
  if (inherits(x, "mojolearn_tensor")) return(list(family = "double", shape = 1L, values = as.double(x$id),
                                                   texts = NULL, raw = x))
  if (is.list(x) && length(x) > 0L && all(vapply(x, inherits, logical(1), "mojolearn_tensor"))) {
    return(list(family = "double", shape = length(x), values = vapply(x, function(t) as.double(t$id), numeric(1)),
                texts = NULL, raw = x))
  }
  # lane w54-r (run ea51e7676f: "fit_loop_ / feature_range_: 0 elements, expected 2", "element 0 is outside its 0", "an R
  # list, expected dtype F64", "shape [] differs from [2]"): a list attribute or tuple R answers as a list of its items
  # (attribute(): "an R list of its items"), each a number, is read as its elements, as the C and Python runners read
  # the tuple (a list of equal-length vectors as rows); the list stays the value (`raw`). Was: a list held no elements
  # lane w56-r (run 2, p3gp_kernels_case_optimizer_runs "0 elements, expected 4", py115 optimizer_runs_ "shape []
  # differs from [1, -1]"): a CONTAINER_ROWS attribute (GaussianProcessRegressor's optimizer_runs_, one (iterations,
  # evaluations, stop, lml) record per run) R answers as one unnamed list per row of its items; a list of such rows of
  # numbers is read as rows x items, as the C runner reads the [r, 4] block
  is_num <- function(e) (is.numeric(e) || is.logical(e)) && !is.object(e) && length(e) > 0L
  is_row <- function(e) is.list(e) && !is.object(e) && length(e) > 0L &&
    all(vapply(e, function(i) is_num(i) && length(i) == 1L, logical(1)))
  if (is.list(x) && length(x) > 0L && !is.object(x) &&
      (all(vapply(x, is_num, logical(1))) || all(vapply(x, is_row, logical(1))))) {
    items <- lapply(x, function(e) if (is.list(e)) unlist(e, use.names = FALSE) else e)
    flat <- unlist(lapply(items, mc_flat), use.names = FALSE)
    lens <- lengths(items)
    family <- if (is.logical(flat)) "logical" else if (is.integer(flat)) "integer" else "double"
    return(list(family = family, shape = if (all(lens == 1L)) length(items) else if (all(lens == lens[[1L]]))
      c(length(items), lens[[1L]]) else length(flat), values = as.double(flat), texts = NULL, raw = x))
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
  # (a model, a nested list: no elements; an expectation of its data fails by its checks)
  list(family = class(x)[[1L]], shape = integer(0), values = double(0), texts = NULL, raw = x)
}

# the R type families a dtype word comes back as, and whether R tells the word itself apart within the family
mc_dtype_families <- list(F32 = "double", F64 = "double", I32 = c("integer", "double"), I64 = c("integer", "double"),
                          U32 = c("integer", "double"), I8 = c("integer", "double"),
                          U8 = c("raw", "logical", "integer", "double"), BF16 = "double", C64 = "complex",
                          C128 = "complex", TEXT = "character", BOOL = "logical")
mc_dtype_exact <- c("C64" = FALSE, "C128" = FALSE, "TEXT" = TRUE, "BOOL" = TRUE)

# an answer of several outputs: a named list (not a data frame, not a model)
# (lane w51-adapters, job 0105 "no output result (the call answers session, id)": a session tensor is a named list
# (session, id) but ONE output, its id, as mc_field reads it; was taken as two outputs session and id)
mc_is_outputs <- function(v) is.list(v) && !is.null(names(v)) && !is.data.frame(v) && !inherits(v, "mojolearn_model") &&
  !inherits(v, "mojolearn_tensor")

mc_is_index <- function(p) nzchar(p) && grepl("^[0-9]+$", p)

# a nested answer's item at `parts` (CONFORMANCE_MEMBER_CASES.md section 5, "Names of nested outputs"): each part keys a
# named list or indexes a list (0-based; never an element of an atomic vector). list(value = item), or NULL.
mc_walk <- function(v, parts) {
  for (p in parts) {  # small-loop(a dotted name's few parts)
    if (!is.list(v) || is.data.frame(v) || inherits(v, "mojolearn_model")) return(NULL)
    if (!is.null(names(v)) && p %in% names(v)) {
      v <- v[[p]]
    } else if (mc_is_index(p) && as.integer(p) < length(v)) {
      v <- v[[as.integer(p) + 1L]]
    } else {
      return(NULL)
    }
  }
  list(value = v)
}

# [mc_read, mc_read_quiet] output `name` of slot `s` ("" its one output): a field, or NULL with the reason recorded
# (`quiet`: nothing recorded, the `absent` check). An output the adapter answers as NULL is absent.
mc_read <- function(c, s, name, quiet = FALSE) {
  fail <- function(msg) if (quiet) NULL else mc_fail(c, msg)
  parts <- if (nzchar(name)) strsplit(name, ".", fixed = TRUE)[[1L]] else character(0)
  if (identical(s$kind, "answer")) {
    v <- s$value
    if (mc_is_outputs(v)) {
      if (!nzchar(name)) {
        if (length(v) == 1L) return(if (is.null(v[[1L]])) fail("the call answers no output") else mc_field(v[[1L]]))
        return(fail(sprintf("the call answers %d outputs (%s): the expectation names one (of)", length(v),
                            paste(names(v), collapse = ", "))))
      }
      if (name %in% names(v) && !is.null(v[[name]])) return(mc_field(v[[name]]))
      # a dotted name ("<output>.<j>"): the output's nested items (CONFORMANCE_MEMBER_CASES.md section 5)
      if (length(parts) > 1L && parts[[1L]] %in% names(v)) {
        w <- mc_walk(v[[parts[[1L]]]], parts[-1L])
        if (!is.null(w)) return(mc_field(w$value))
      }
      if (identical(name, "value")) {
        # lane w64-r-int-arrays (cpc1-0006 conv_b.p3nn2a_train_step_case call 13: "no output value (the call answers
        # loss, grads)"): "value" is the field so named, else the call's SCALAR (member_cases_run.h mc_read_quiet: the
        # C call's *value; python_capi tests/test_conformance.py `read`: the one scalar among the outputs). Sequential's
        # loss_and_grads answers loss and grads, so "value" is its loss, as in C and Python
        scalars <- Filter(function(o) !is.null(o) && is.atomic(o) && length(o) == 1L && is.null(dim(o)) &&
                            !is.character(o), v)
        if (length(scalars) == 1L) return(mc_field(scalars[[1L]]))
      }
      return(fail(sprintf("no output %s (the call answers %s)", name, paste(names(v), collapse = ", "))))
    }
    if (is.null(v)) return(fail(sprintf("the call answers no output %s", if (nzchar(name)) name else "(its one)")))
    if (length(parts) > 1L || mc_is_index(name)) {
      # one output answered as itself: "<output>.<j>" walks from its items; "<j>..." (a RESULT read of one value: an
      # attribute's list, `result`) from its root
      w <- mc_walk(v, if (mc_is_index(parts[[1L]])) parts else parts[-1L])
      if (!is.null(w)) return(mc_field(w$value))
    }
    return(mc_field(v))
  }
  if (identical(s$kind, "fields")) {
    i <- if (!nzchar(name)) 1L else match(name, s$names)
    if (!is.na(i) && length(s$values) >= i && !is.null(s$values[[i]])) return(mc_field(s$values[[i]]))
  }
  fail(sprintf("the call holds no output %s", if (nzchar(name)) name else "(its one)"))
}

# [mc_read_ref] "$k" or "$k.field" of an earlier call
mc_read_ref <- function(c, ref) {
  dot <- regexpr(".", ref, fixed = TRUE)
  head <- if (dot < 0L) ref else substr(ref, 1L, dot - 1L)
  s <- c$slots[[head]]
  if (is.null(s)) return(mc_fail(c, sprintf("%s: no earlier result %s (refused, or never made)", ref, head)))
  mc_read(c, s, if (dot < 0L) "" else substring(ref, dot + 1L))
}

# ---- inputs: values, arrays [mc_values_h, mc_construct, mc_arrays]

mc_state_of <- function(c, ref, what) {
  s <- c$slots[[ref]]
  if (is.null(s) || !identical(s$kind, "state")) mc_broken(sprintf("%s: %s is no state of this case", what, ref))
  s$model
}

# version 2 `refs` [mc_ref_handles, mc_joined]: an estimator list as R holds one (`.ml_values`): its models and the
# words "drop" / "passthrough", each a (name, item) pair when the list is named
mc_refs <- function(c, refs, names, what) {
  items <- lapply(refs, function(r) if (r %in% c("drop", "passthrough")) r else mc_state_of(c, r, what))
  if (length(names) == 0L) return(items)
  lapply(seq_along(items), function(k) list(names[[k]], items[[k]]))
}

# version 2 `dict` [mc_value_dict]: a named list as R holds a dict: its keys (texts; numeric keys as their texts) to
# numbers, a text value where dict_texts holds one
mc_dict <- function(v) {
  texts <- if (length(v$dict_texts) == 0L) character(0) else unlist(v$dict_texts)
  out <- lapply(seq_along(v$dict_keys), function(k) {
    if (nzchar(texts[[k]])) texts[[k]] else mc_num(v$dict_numbers[[k]])
  })
  names(out) <- vapply(v$dict_keys, as.character, "")
  out
}

# version 2 `array_value`: MOJOLEARN_VALUE_ARRAY's row-major elements as an R matrix (cols > 0) or vector (cols 0)
mc_array_value <- function(key, tuple, cols) {
  data <- mc_nums(tuple)
  # (lane w51-adapters: one element as a 1-d array, `mlc_one`; was SKIPPED)
  if (is.null(cols) || cols == 0) return(mlc_one(data))
  matrix(data, ncol = cols, byrow = TRUE)
}

# version 2 `from`: a value read from an earlier output (int / float: its first element; integers: its elements;
# tensors: the session tensors as the adapter answered them, else by their ids)
mc_from <- function(c, v) {
  f <- mc_read_ref(c, v$from)
  if (is.null(f)) mc_broken(sprintf("value %s: %s cannot be read", v$key, v$from))
  if (identical(v$kind, "tensors")) {
    if (inherits(f$raw, "mojolearn_tensor")) return(list(f$raw))
    if (is.list(f$raw) && all(vapply(f$raw, inherits, logical(1), "mojolearn_tensor"))) return(f$raw)
    return(lapply(f$values, function(id) mojolearn:::.ml_tensor(NULL, id)))
  }
  if (identical(v$kind, "integers")) {
    # (lane w51-adapters: one element as a 1-d array, `mlc_one`; was SKIPPED)
    if (any(abs(f$values) > 2147483647)) return(mlc_one(f$values))
    return(mlc_one(as.integer(f$values)))
  }
  if (length(f$values) == 0L) mc_broken(sprintf("value %s: %s holds no element", v$key, v$from))
  if (identical(v$kind, "int")) {
    x <- f$values[[1L]]
    return(if (abs(x) <= 2147483647) as.integer(x) else x)
  }
  f$values[[1L]]
}

# [mc_values_h] the record's values as a named R list; `positions` the keys the method marks positions (sent from 1)
mc_values <- function(c, list_in, positions = character(0)) {
  out <- list()
  for (v in list_in) {
    if (is.character(v$from)) {
      x <- mc_from(c, v)
      out[v$key] <- list(if (v$key %in% positions) mc_base1(x) else x)
      next
    }
    if (identical(v$kind, "estimator")) {
      out[v$key] <- list(mc_state_of(c, v$ref, sprintf("value %s", v$key)))
      next
    }
    if (identical(v$kind, "estimators")) {
      out[v$key] <- list(mc_refs(c, v$refs, v$names, sprintf("value %s", v$key)))
      next
    }
    if (identical(v$kind, "dict")) {
      out[v$key] <- list(mc_dict(v))
      next
    }
    if (identical(v$kind, "array")) {
      x <- mc_array_value(v$key, v$tuple, v$cols)
      out[v$key] <- list(if (v$key %in% positions) mc_base1(x) else x)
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

# [mc_construct] the construct values (the E records' form; version 2: estimator / estimators refs, dict, a 1-D array,
# integers, texts) as a named R list; `positions` the parameters the constructor marks positions (sent from 1)
mc_construct <- function(c, construct, positions = character(0)) {
  out <- list()
  for (e in construct) {
    what <- sprintf("construct %s", e$param)
    x <- switch(e$kind,
      estimator = mc_state_of(c, e$ref, what),
      estimators = mc_refs(c, e$refs, e$names, what),
      dict = mc_dict(e),
      # lane w56-r (run 2, p3xnb_svgp_inducing_empty: got "inducing_points must be 2-D, got 1-D shape (0,)", want the
      # core's "inducing_points is empty, shape (0, 3)"): an ARRAY construct value stating its columns (`cols`, as the
      # call values' array_value) is that matrix, of 0 rows too; mlc_stated read it as a vector (its cols dropped)
      array = if (!is.null(e$cols) && e$cols > 0 && !(length(e$value) > 0L && is.list(e$value[[1L]]))) {
        x <- mc_array_value(e$param, e$value, e$cols)
        if (e$param %in% positions) mc_base1(x) else x
      } else {
        s <- mlc_stated(e$kind, e$value, positions = e$param %in% positions)
        if (!is.null(s$why)) mc_skip(sprintf("R cannot pass the value %s: %s", e$param, s$why))
        s$value
      },
      {
        s <- mlc_stated(e$kind, if (is.character(e$value)) mc_text(e$value) else e$value,
                        positions = e$param %in% positions)
        if (!is.null(s$why)) mc_skip(sprintf("R cannot pass the value %s: %s", e$param, s$why))
        s$value
      })
    out[e$param] <- list(x)
  }
  out
}

# version 2 `fill` [mc_fill_bytes] (docs/plans/CONFORMANCE_MEMBER_CASES.md 8.2): n elements generated by the rule in
# double, each operation its own (R fuses no multiply-add), then (a float32 dtype) rounded to float32 as C stores
# (float)d, (an integer dtype) truncated as C's (int64_t)
mc_fill <- function(fill, dtype, n, key) {
  rule <- fill$rule
  real <- dtype %in% c("F32", "F64")
  start <- mc_num(fill$start)
  step <- mc_num(fill$step)
  stop <- mc_num(fill$stop)
  lo <- mc_num(fill$lo)
  hi <- mc_num(fill$hi)
  vals <- mc_nums(fill$values)
  times <- as.double(fill$times)
  x <- as.double(fill$seed)
  d <- 0
  if (identical(rule, "linspace") && n > 1) {
    span <- stop - start
    d <- span / (n - 1)
  }
  out <- double(n)
  for (i in seq_len(n) - 1) {  # driver-loop: over a generated array's elements (the rule's own definition)
    v <- 0
    if (identical(rule, "arange")) {
      p <- i * step
      v <- start + p
    } else if (identical(rule, "linspace")) {
      p <- i * d
      v <- if (i == n - 1 && n > 1) stop else start + p
    } else if (identical(rule, "lcg")) {
      x <- (48271 * x) %% 2147483647   # exact in a double: below 2^47
      if (real) {
        u <- x / 2147483647
        span <- hi - lo
        p <- span * u
        v <- lo + p
      } else {
        v <- trunc(lo) + x %% (trunc(hi) - trunc(lo) + 1)
      }
    } else if (identical(rule, "tile") && length(vals) > 0L) {
      v <- vals[[i %% length(vals) + 1]]
    } else if (identical(rule, "repeat") && length(vals) > 0L && times > 0) {
      v <- vals[[(i %/% times) %% length(vals) + 1]]
    } else {
      mc_broken(sprintf("array %s: its fill could not be read (rule %s)", key, rule))
    }
    out[[i + 1]] <- v
  }
  if (dtype == "F32") out <- readBin(writeBin(out, raw(), size = 4L, endian = "little"), "double", n = n, size = 4L,
                                    endian = "little")
  if (!real) out <- trunc(out)
  out
}

# [mc_arrays] one array of the record: literal (helper-conformance_cases.R's mlc_array: R's type for its dtype,
# row-major data; BOOL as logical; version 2: its elements from IEEE words `bits` or a `fill` rule, typed and shaped
# the same way), or "$k.field" (the earlier output as the adapter answered it; version 2 `reshape`: its elements under
# another shape)
# `floats` (lane w56-r): an F32 array goes as R's float32 value (`as_float32`, mlc_array's rule for function cases), the
# dtype the C runner passes, for an array the method takes in its declared block (`mc_block_key`)
mc_array <- function(c, a, floats = FALSE) {
  if (is.character(a$ref) && nzchar(a$ref)) {
    f <- mc_read_ref(c, a$ref)
    if (is.null(f)) mc_broken(sprintf("array %s: %s cannot be read", a$key, a$ref))
    shape <- as.integer(unlist(a$shape))
    if (length(shape) == 0L) return(f$raw)
    flat <- mc_flat(f$raw)
    if (prod(shape) != length(flat)) {
      mc_broken(sprintf("array %s: %s holds %d elements, the reshape asks %d", a$key, a$ref, length(flat), prod(shape)))
    }
    if (length(shape) == 1L) return(flat)
    if (length(shape) == 2L) return(matrix(flat, nrow = shape[[1L]], ncol = shape[[2L]], byrow = TRUE))
    return(aperm(array(flat, dim = rev(shape)), rev(seq_along(shape))))
  }
  if (!is.null(a$bits) || !is.null(a$fill)) {
    if (identical(a$dtype, "BF16")) mc_skip(sprintf("array %s is BF16: R has no 16-bit float to pass", a$key))
    shape <- as.integer(unlist(a$shape))
    n <- prod(shape) * (if (a$dtype %in% c("C64", "C128")) 2L else 1L)
    data <- if (!is.null(a$bits)) vapply(a$bits, mc_word_value, numeric(1), dtype = a$dtype) else
      mc_fill(a$fill, a$dtype, n, a$key)
    if (any(is.na(data) & !is.nan(data))) {
      mc_skip(sprintf("array %s: a %s word R's double cannot hold exactly (past 2^53)", a$key, a$dtype))
    }
    a$data <- as.list(data)
  }
  if (identical(a$dtype, "BOOL")) {
    v <- vapply(a$data, function(x) as.double(x) != 0, logical(1))
    shape <- as.integer(unlist(a$shape))
    if (length(shape) == 2L) return(matrix(v, nrow = shape[[1L]], ncol = shape[[2L]], byrow = TRUE))
    if (length(shape) > 2L) return(aperm(array(v, dim = rev(shape)), rev(seq_along(shape))))
    return(v)
  }
  s <- mlc_array(a, floats = floats)
  if (!is.null(s$why)) mc_skip(s$why)
  s$value
}

# lane w56-r (run 2: Mamba / Transformer load_state_dict "norm.weight must be a C-contiguous float32 buffer", Conv2d /
# MaxPool2d / Dropout forward, backward, set_weights "x must be native float32; convert it yourself": about 25 calls and
# the allocate_state / session calls after them): whether array `key` of a rich method goes in its declared block (a
# declared name, under an alias too; an X the method declares, as R/model.R `.ml_call_rich`'s x_in_block; any entry of
# a named block but X, y and the weights). Such an F32 array is sent as R's float32 (`as_float32`), as the C runner
# passes it: a member that takes float32 only, by design ("convert it yourself"), refused R's doubles. The call's X, y
# and weights keep R's doubles (the plain fit and call forms cast them)
mc_block_key <- function(rich, key) {
  if (is.null(rich)) return(FALSE)
  if (key %in% names(rich$aliases)) key <- rich$aliases[[key]]
  declared <- vapply(rich$arrays, function(a) a$name, character(1))
  if (key == "X" && !is.null(rich$ragged)) return(FALSE)
  key %in% declared || (isTRUE(rich$arrays_named) && !(key %in% c("X", "y", "sample_weight")))
}

# ---- the calls

# the R function of a method: the generic of its public name (offer.public_name: MCMC's fit is R's run), NULL when R
# offers none
mc_function <- function(cls, method) {
  spec <- mojolearn:::.ml_spec(cls)
  if (is.null(spec) || !(method %in% names(spec$methods))) return(NULL)
  pub <- spec$public
  rname <- if (!is.null(pub) && method %in% pub) names(pub)[[match(method, pub)]] else method
  # lane fix-julia-r: the R generic of that public name where the generic rule renamed it (R_BASE_NAMES: Session's
  # abs is abs_model, a layer's eval is eval_model; sample_model, search_index). Before, get0 of the public name found
  # BASE R's function of that name (base::sample, base::eval) through the namespace's parents and called it
  renamed <- mojolearn:::.ml_generic_names
  if (rname %in% names(renamed)) rname <- renamed[[rname]]
  # (wave 64, box job cpc1-0006: 7 SHT cases SKIPPED "RealSHT.__call__ / InverseRealSHT.__call__ / RealVectorSHT.__call__:
  # R offers no function of that name", 2 WaveletPacket cases ".__getitem__"): Python's protocol methods have R's
  # spellings, generated for their classes only (r_template.py R_PROTOCOL, `protocol_text`): __call__ is x$call(...)
  # (R/model.R `.ml_dollar`), a TEXT-keyed __getitem__ is x[["key"]]; the case calls them through those spellings.
  # A class without the spelling keeps the skip
  # (lane w65-r-last2, audit w64a-keys-runner doubt (b): the test is of the PUBLIC name `rname`, Python's protocol name,
  # never the C method's: LearningRateTable / BatchFeed / LayerNorm's __call__ is the C method "call" and HFConfig's
  # __getitem__ is "getitem" (the manifest's public map), whose `$` / `[[` route to that C method; testing `method`
  # missed them and get0("__call__") skipped p1c_p1c_rates, p1c_p1c_feed and p3lm3_hfconfig_from_text, cpc1-0009)
  ns <- asNamespace("mojolearn")
  if (identical(rname, "__call__") && !is.null(utils::getS3method("$", spec$r_class, optional = TRUE, envir = ns))) {
    return(function(model, X = NULL, ...) model$call(X, ...))
  }
  if (identical(rname, "__getitem__") && !is.null(utils::getS3method("[[", spec$r_class, optional = TRUE, envir = ns))) {
    return(function(model, X = NULL, ...) {
      key <- list(...)
      if (length(key) == 1L && is.character(key[[1L]]) && length(key[[1L]]) == 1L) return(model[[key[[1L]]]])
      # (any other key: the core's call by name with the case's own keyword, Python's index as given)
      mojolearn:::.ml_apply(model, method, X, keywords = key)  # (the C method: HFConfig's is "getitem")
    })
  }
  get0(rname, envir = ns, mode = "function")
}

# [mc_method] a method call through its R function: a rich method takes every input by name; any other takes X
# second and y, sample_weight, the declared arrays and the values by name
mc_method <- function(c, on, method, call) {
  fn <- mc_function(on$cls, method)
  if (is.null(fn)) mc_skip(sprintf("%s.%s: R offers no function of that name for the model (a call by an unknown name cannot be written)",
                                   on$cls, method))
  meth <- mojolearn:::.ml_spec(on$cls)$methods[[method]]
  kw <- mc_values(c, call$values, if (is.null(meth$position_params)) character(0) else meth$position_params)
  # lane del-g2 (core12): a class COUNT goes as the reserved "__classes__" keyword of the named call (was SKIPPED: R's
  # fit sends the class word itself); 0, -1 (labels) and -2 (given) are the words R's fit sends by itself
  if (call$classes > 0L) kw[["__classes__"]] <- as.integer(call$classes)
  # lane w56-r (run 2: p3prep_multilabel / lack_b2_mlb, the label sets each a block entry keyed y; core10
  # eval_set_two_pairs, four entries keyed eval_set): a key the record repeats is ONE argument, the list of its entries
  # in order (R's form of an array list: R/model.R `.ml_call_rich` sends each item under the key), as the Python runner
  # gathers them. Was: each entry overwrote the one before, so only the last label set or the last eval_set array went
  ins <- list()
  many <- character(0)
  for (a in call$arrays) {
    k <- switch(a$to, x = "X", y = "y", weights = "sample_weight", a$key)
    v <- mc_array(c, a, floats = identical(a$dtype, "F32") && mc_block_key(meth$rich, k))
    if (k %in% names(ins)) {
      if (!(k %in% many)) {
        ins[[k]] <- list(ins[[k]])
        many <- c(many, k)
      }
      ins[[k]] <- c(ins[[k]], list(v))
    } else {
      ins[k] <- list(v)
    }
  }
  X <- ins[["X"]]
  y <- ins[["y"]]
  w <- ins[["sample_weight"]]
  for (k in setdiff(names(ins), c("X", "y", "sample_weight"))) kw[k] <- list(ins[[k]])
  rg <- meth$rich$ragged
  if (!is.null(rg) && !is.null(X) && !is.null(y) && identical(unname(rg[["X"]]), "y")) {
    # lane w51-adapters (job 0105: "BpeTokenizer: the items' lengths are the core's (from the array list): give no y",
    # encode_batch / decode_batch / train): a RAGGED X (the manifest's ragged {X: y}; core/member_call_forms.mojo
    # `member_call_ragged`) is the C's items joined with their lengths as y; R's form is ONE list of items (R/model.R
    # `.ml_call_rich`: raw bytes for U8, id vectors otherwise), as the Python runner cuts it (test_conformance.py
    # `python_inputs`). Was: the joined X and y sent as they were, X read as one item per element beside a y
    flat <- mc_flat(X)
    ends <- cumsum(as.integer(mc_flat(y)))
    starts <- c(0L, ends[-length(ends)])
    u8 <- identical(meth$rich$x_dtype, "U8")
    X <- lapply(seq_along(ends), function(k) {  # driver-loop: over the ragged input's items
      part <- flat[seq_len(ends[[k]] - starts[[k]]) + starts[[k]]]
      if (u8) as.raw(part) else part
    })
    y <- NULL
  }
  # lane w54-r (run ea51e7676f, p3split_rows_leave_p_out_3_of_3: "was not refused (expected ValueError: p=3 must be
  # strictly less than the number of samples=3)"): a method R answers lazily (the manifest's "iterated": split's
  # iterator function, R/model.R `.ml_windows`) asks the core only for its count until iterated, so the call's refusal
  # and its whole answer were never reached; the case calls it BY NAME, which keeps its whole answer (`.ml_apply`), as
  # the C runner's one call
  if (!is.null(meth$iterated)) {
    return(mojolearn:::.ml_apply(on$model, method, X, y, sample_weight = w, keywords = kw))
  }
  if (!is.null(y)) kw["y"] <- list(y)
  if (!is.null(w)) kw["sample_weight"] <- list(w)
  if (!is.null(meth$rich)) {
    if (!is.null(X)) kw["X"] <- list(X)
    return(do.call(fn, c(list(on$model), kw)))
  }
  do.call(fn, c(list(on$model, X), kw))
}

# version 2 `function` [mc_function]: a public function by path through the package's one function call
# (`.ml_function_outputs`, what every generated function calls): every array by its key (an array list's repeated key
# given once per item, as the case replay may), the values by name; its outputs a named list
mc_public_function <- function(c, path, call) {
  if (is.null(mojolearn:::.ml_functions[[path]])) {
    mc_skip(sprintf("function %s is not offered by the R adapter", path))
  }
  info <- mojolearn:::.ml_fn_spec(path)
  values <- mc_values(c, call$values, if (is.null(info$position_params)) character(0) else info$position_params)
  arrays <- list()
  for (a in call$arrays) {
    arrays[[length(arrays) + 1L]] <- mc_array(c, a)
    names(arrays)[[length(arrays)]] <- a$key
  }
  mojolearn:::.ml_function_outputs(path, arrays, values, list())
}

# version 2 `result`: a handle attribute's RESULT (mojolearn_estimator_result) through the glue's attribute_states, the
# read attribute() uses for a state attribute: its states as models (the glue's finalizers free them), answered as the
# RESULT's fields (the attribute's name: the handles; "family": their families) beside the models
mc_result <- function(on, name) {
  # (lane thin9-g2, mrun2-g2's doubt: the glue's attribute_states answers the handles and families beside the states;
  # each state wrapped as `.ml_attribute_models` wraps it. Was: one NaN per state and no family)
  # (lane adopt-r-matlab, core-forms B1: the glue's present, whose answer of states holds the same handles and families;
  # was its attribute_states, deleted)
  r <- mojolearn:::.ml_classed(.Call(mojolearn:::C_ml_present, mojolearn:::.state(on$model), name, 0L))
  # lane w54-r (run ea51e7676f, owed_core.classes_per_output_* and p3vote_multi_case: "classes_ is not a handle-valued
  # attribute: its answer holds no states"): the C runner's `result` reads mojolearn_estimator_result of ANY attribute,
  # a list attribute's items as its fields "0", "1", ... (a multi-output classes_); an answer of no states is read as
  # `present` reads it (mc_present_answer), its items by index. Was: refused here
  if (!is.null(attr(r, "ml_form"))) {
    value <- mojolearn:::.ml_result_value(r)
    # (an unnamed list: its items read by index, mc_read's walk of "0", "1")
    if (is.list(value) && is.null(names(value))) return(list(kind = "answer", value = value))
    return(mc_present_answer(on, name, r))
  }
  models <- lapply(r$states, function(state) {
    cls <- mojolearn:::.ml_state_class(state)
    .Call(mojolearn:::C_ml_name_state, state, cls)
    mojolearn:::.ml_wrap_state(state, cls)
  })
  value <- list(r$handles, as.double(r$families))
  names(value) <- c(name, "family")
  list(kind = "answer", value = value, models = models)
}

# lane adopt-r-matlab (the core-forms words, src/capi/tests/member_cases_core_forms.json; the C runner's
# member_cases_run.h is the model):
# `present`: an attribute's answer whole, the glue's present (mojolearn_estimator_present), read by the one nested
# reader (an answer of states: the models, as `result` reads them); the RESULT's paths are its fields
mc_present <- function(on, name) {
  mc_present_answer(on, name, .Call(mojolearn:::C_ml_present, mojolearn:::.state(on$model), name, 0L))
}
# the glue's present answer `r` as the case's slot (`present`, and `result` of an answer holding no states)
mc_present_answer <- function(on, name, r) {
  if (is.null(attr(r, "ml_form"))) return(list(kind = "answer", value = mojolearn:::.ml_attribute_models(on$model, r)))
  value <- mojolearn:::.ml_result_value(r)
  if (is.list(value) && !is.null(names(value))) return(list(kind = "answer", value = value))
  list(kind = "fields", names = name, values = list(value))
}

# `get_params`: get_params(deep) whole (the glue's get_params, mojolearn_estimator_get_params), a mapping by key;
# name "deep" asks deep = TRUE
mc_get_params <- function(on, deep) {
  state <- mojolearn:::.ml_used_state(on$model)
  r <- .Call(mojolearn:::C_ml_get_params, state, identical(deep, "deep"))
  form <- attr(r, "ml_form")
  if (!is.null(form)) form[[1L]] <- 1L
  attr(r, "ml_form") <- form
  list(kind = "answer", value = mojolearn:::.ml_given(mojolearn:::.ml_result_value(r), state, on$model$params))
}

# `closed`: the class's closed words as the core raises them on a closed model (a clone of the state, freed, then
# read: the glue's ml_live asks mojolearn_estimator_closed_text as a refusal and raises it from its parts): kind (the
# condition's class), message and text
mc_closed <- function(on) {
  shut <- clone_model(on$model)
  if (is.null(shut$state)) shut$state <- mojolearn:::.ml_used_state(on$model)
  mojolearn:::.free_state(shut)
  e <- tryCatch({ attribute(shut, "n_features_in_"); NULL }, error = function(e) e)
  if (is.null(e)) mc_broken("a closed model was not refused")
  list(kind = "fields", names = c("kind", "message", "text"),
       values = list(class(e)[[1L]], conditionMessage(e), conditionMessage(e)))
}

# `state_save` / `state_load`: the state blob (the glue's save, mojolearn_state_save) and the class it holds (the glue's
# state_class, mojolearn_state_class); a state back from it with no class expected (the glue's restore, NULL)
mc_state_save <- function(on) {
  blob <- .Call(mojolearn:::C_ml_save, mojolearn:::.state(on$model))
  list(kind = "fields", names = c("class", "length"),
       values = list(.Call(mojolearn:::C_ml_state_class, blob), as.double(length(blob))), blob = blob)
}

mc_state_load <- function(c, ref) {
  saved <- c$slots[[ref]]
  if (is.null(saved) || is.null(saved$blob)) mc_broken(sprintf("state_load %s: no saved blob", ref))
  state <- .Call(mojolearn:::C_ml_restore, NULL, saved$blob)
  cls <- mojolearn:::.ml_state_class(state)
  mc_state(mojolearn:::.ml_wrap_state(state, cls), cls)
}

# version 2 `get_param`: get_params()[key] as the core answers it (the glue's get_param over the model's state):
# kind, number, integer, handle (numbers) and text
mc_get_param <- function(on, key) {
  p <- .Call(mojolearn:::C_ml_get_param, mojolearn:::.ml_used_state(on$model), key)
  list(kind = "fields", names = c("kind", "number", "integer", "handle", "text"),
       values = list(as.double(p$kind), as.double(p$number), as.double(p$integer), as.double(p$handle),
                     if (is.null(p$text) || is.na(p$text)) "" else p$text))
}

# the formals of a generated constructor with no default that carry the construction's array block (R/model.R
# `.ml_construct`'s arrays, input or x; the generator's rich_constructor / constructor), read from its body
mc_bare_formals <- function(ctor) {
  f <- formals(ctor)
  setdiff(names(f)[vapply(f, function(v) is.symbol(v) && !nzchar(as.character(v)), logical(1))], "...")
}
mc_block_formals <- function(ctor) {
  bare <- mc_bare_formals(ctor)
  text <- paste(deparse(body(ctor)), collapse = " ")
  bare[vapply(bare, function(p) grepl(sprintf("\\b(arrays|input|x|held) = (\\.ml_named_arrays\\()?%s\\b", p), text,
                                      perl = TRUE), logical(1))]
}

# [mc_make] a model of `cls` by its constructor function; construct values as the E records' (positions from 1).
# Version 2 `ctor`: a named constructor ("SCVI.load") by the entry's name (the glue's new_named, as
# `.ml_construct_named`), its class the core's answer. Version 2 `framework`: the glue's new_framework (parsnip's model
# and mode, as mojolearn_parsnip_fit makes its state), its class the core's answer.
mc_make <- function(c, cls, construct, framework = NULL) {
  if (!is.null(framework)) {
    params <- mc_construct(c, construct)
    v <- mojolearn:::.ml_values("", params, readings = NULL)
    state <- mojolearn:::.ml_classed(.Call(mojolearn:::C_ml_new_framework, framework$framework, framework$model,
                                           framework$mode, v$keys, v$kinds, v$numbers, v$integers, v$bits, v$texts,
                                           v$tuples))
    core <- mojolearn:::.ml_state_class(state)
    .Call(mojolearn:::C_ml_name_state, state, core)
    return(mc_state(mojolearn:::.ml_wrap_state(state, core), core))
  }
  if (grepl(".", cls, fixed = TRUE)) {
    params <- mc_construct(c, construct)
    v <- mojolearn:::.ml_construct_values(cls, params)
    state <- mojolearn:::.ml_classed(.Call(mojolearn:::C_ml_new_named, cls, v$keys, v$kinds, v$numbers, v$integers,
                                           v$bits, v$texts, v$tuples, v$handles))
    core <- mojolearn:::.ml_state_class(state)
    model <- mojolearn:::.ml_new_state_model(state, core)
    model$params <- params
    return(mc_state(model, core))
  }
  fn <- mlc_fn(cls)
  if (is.null(fn)) mc_skip(sprintf("estimator %s is not offered in R (no constructor function)", cls))
  spec <- mojolearn:::.ml_spec(cls)
  params <- mc_construct(c, construct, spec$position_params)
  ctor <- get(fn, envir = asNamespace("mojolearn"))
  # lane w51-adapters (job 0105: "Mamba1Block refused: argument "weights" is missing, with no default", BatchFeed's
  # batches, WaveletPacket's data): the C's make by name sends no array block, the arrays come by a later call
  # (load_state_dict, fit). R's constructor takes that block as a formal with no default (the construction's arrays,
  # its input or its data: `.ml_construct(..., arrays = / input = / x = <formal>)`); one the case does not give is
  # NULL, an empty block, as the Python runner's make gives None (test_conformance.py `make`). A VALUE formal the case
  # does not give is never filled (it would be sent as None)
  for (p in mc_block_formals(ctor)) if (!(p %in% names(params))) params[p] <- list(NULL)
  # a required VALUE the case does not give (HostForest by name with no values, p3trees_pending_case_host_forest:
  # refused in the core's words): R's function cannot be called without it, so the model is made by name through the
  # core, as the C's make (R/model.R `.ml_model`: the core's construction and its refusal)
  model <- if (length(setdiff(mc_bare_formals(ctor), names(params))) > 0L) mojolearn:::.ml_model(cls, params) else
    do.call(ctor, params)
  # lane fix-convc-audit (the C runner's rule, src/capi/tests/member_cases_run.h `mc_make`): the state is of the class
  # the core answers, always (a named constructor's state is the class it constructs: LanguageModel(config) is a
  # Sequential, whose methods a later call names); the case's name when the core names none.
  # lane w51-adapters (job 0105: 921 of R's 930 failures): an R constructor makes no state until fit (model$state NULL;
  # only a construction that makes its state, a named constructor or a construct-with-arrays, holds one), and
  # `.state()` refuses an unfitted model ("this X is not fitted: call fit() first"): every make of a lazy model failed.
  # The class is read from a state the model already holds; a model without one is of the case's class
  # lane w54-r (run ea51e7676f, fn264 / fn275 fit_forest: "classes_ refused: this RandomForestClassifier is not fitted"
  # after parallel_ensemble.fit_forest fitted $par): the C runner's make holds a LIVE state from the make on, which a
  # later call changes in place (a function that fits the estimator it is given, Python's in-place fit). A lazy R model
  # sent its values as a fresh state each time (`.ml_nested_state`), fitted and dropped, so $par stayed unfitted. The
  # model now holds the state the make makes (`.ml_state_new`, as a persistent model's construction), so every later
  # call reaches the same state, as in the C runner
  if (inherits(model, "mojolearn_model") && is.null(model$state)) model$state <- mojolearn:::.ml_state_new(model)
  core <- if (inherits(model, "mojolearn_model") && !is.null(model$state)) mojolearn:::.ml_state_class(model$state) else NULL
  mc_state(model, if (is.character(core) && length(core) == 1L && nzchar(core)) core else cls)
}

# expr's answer and its error: list(value, error); a skip or a broken record passes through. The adapter's warnings
# (the core's notices) are not checked, as the C runner does not read them.
# lane w51-adapters (job 0105: R cannot pass ... "refused"): ONE error handler that passes a skip or a broken record
# on. Was three handlers (mc_skip, mc_broken, error): R's tryCatch nests its handlers, the first innermost, and runs a
# handler in the frame of the tryCatch that caught it, so the `stop(e)` of the mc_skip handler was inside the error
# handler's tryCatch and came back as the library's refusal (a SKIPPED value read as a failed make or call)
mc_passes <- function(e) inherits(e, "mc_skip") || inherits(e, "mc_broken")
mc_try <- function(expr) {
  tryCatch(list(value = suppressWarnings(expr), error = NULL),
           error = function(e) if (mc_passes(e)) stop(e) else list(value = NULL, error = e))
}

# [mc_refusal_here] the refusal of this call that applies on this library's column (NULL: none)
mc_refusal_here <- function(list_in) {
  for (r in list_in) if (isTRUE(mc_column(r$column))) return(r)
  NULL
}

# [mc_or_served] version 2: the refusal lets the call be served (then its expectations are checked)
mc_or_served <- function(r) !is.null(r) && isTRUE(r$or_served)

# [mc_check_refusal] the error against refusal `r` (match text / prefix / contains / not_contains / any; version 2
# `contains_all`: every phrase of "also" in the words too)
# `values`: the call's values or construct entries. lane w51-adapters (job 0105 py46_conformal_folds: "was not refused
# (expected prefix "TypeError")" for conformal_folds(6.0, ...)): a refusal stated for a WHOLE float the core SERVED (it
# read R's untyped whole double as the int the parameter takes) is a word R cannot tell apart, SKIPPED with the reason,
# as the E records' replay does (helper-conformance_cases.R `mlc_whole_float_why`); a refusal the core gives is compared
mc_check_refusal <- function(c, err, r, values = NULL) {
  want <- r$text
  if (is.null(err)) {
    for (v in values) {
      why <- mlc_whole_float_why(v$kind, if (is.null(v$number)) v$value else v$number,
                                 if (is.null(v$key)) v$param else v$key)
      if (!is.null(why)) return(mc_word_skip(c, why))
    }
    return(mc_fail(c, sprintf("was not refused (expected %s \"%s\")", r$match, want)))
  }
  got <- conditionMessage(err)
  good <- switch(r$match,
    text = identical(got, want), prefix = startsWith(got, want), contains = grepl(want, got, fixed = TRUE),
    not_contains = nzchar(got) && !grepl(want, got, fixed = TRUE), any = nzchar(got), FALSE)
  for (p in r$also) if (good) good <- grepl(p, got, fixed = TRUE)
  if (!good) {
    why <- mc_untold_word(got, want, r$match, values)
    if (!is.null(why)) return(mc_word_skip(c, why))
    mc_fail(c, sprintf("refused with\n  got:  %s\n  want (%s): %s", got, r$match, want))
  }
  invisible(NULL)
}

# lane w56-r: a refusal R reaches in other words only because of a word R cannot tell apart, given the call's values
# (and its state's construct), or NULL. Each rule is narrow: the refusal names the very value, and only its printing
# differs:
# - run 2 p3split_stored_values_leave_p_out_float ("p=4" for "p=4.0"), p3split_stored_values_leave_p_groups_out
#   ("n_groups (3)" for "(3.0)"): a WHOLE float, which R's untyped double cannot say (the core reads it as the int the
#   parameter takes: helper-conformance_cases.R `mlc_whole_float_why`); the wanted text with "<v>.0" written "<v>"
#   matches what R got;
# - run 2 proof.minmax_range_scalar (feature_range = 0.5: got "feature_range must contain two numeric endpoints", want
#   "feature_range must be a reusable tuple, list or 1D array"): a scalar FLOAT given to a parameter that takes a list,
#   which the core reads as the list of it (R's scalar is a vector of one: core/member_untyped.mojo untyped_resolve,
#   lane core10 J2); both texts begin with the parameter's name and only the wanted one asks for a tuple / list / 1D
#   array (Python's words for a scalar), so it is that value's refusal in the list's words
mc_untold_word <- function(got, want, match, values) {
  for (v in values) {
    key <- if (is.null(v$key)) v$param else v$key
    x <- if (is.null(v$number)) v$value else v$number
    if (!identical(v$kind, "float") || is.null(key) || !is.numeric(x) || length(x) != 1L || !is.finite(x)) next
    if (!is.null(mlc_whole_float_why(v$kind, x, key))) {
      told <- gsub(paste0(format(x, scientific = FALSE), ".0"), format(x, scientific = FALSE), want, fixed = TRUE)
      fits <- switch(match, text = identical(got, told), prefix = startsWith(got, told),
                     contains = grepl(told, got, fixed = TRUE), FALSE)
      if (!identical(told, want) && isTRUE(fits)) {
        return(sprintf("%s = %s: a whole float R's untyped double cannot say; the core read it as an int and refused in those words", key, format(x)))
      }
    }
    if (startsWith(got, paste0(key, " ")) && startsWith(want, paste0(key, " ")) &&
        grepl("tuple|list|1D array", want) && !grepl("tuple|list|1D array", got)) {
      return(sprintf("%s = %s: R's scalar is a vector of one, which the core reads as the list the parameter takes (core10 J2), so the refusal stated for Python's scalar is the list's", key, format(x)))
    }
  }
  NULL
}

# ---- the expectations [mc_close, mc_view_of, mc_other_side, mc_expect]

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

# [mc_view_of] the view of field f under the expectation's `<prefix>at / row / col / apply` (prefix "" or "ref_"):
# list(v, rows, cols, idx (each element's 0-based flat index)); rows x cols a rank-2 output's extents, else rows the
# first axis and cols the rest (rank 0 / 1: cols 1). NULL (recorded) when an index is outside the output.
mc_view_of <- function(c, f, x, prefix, what) {
  n <- length(f$values)
  rows <- if (length(f$shape) >= 1L && f$shape[[1L]] > 0L) f$shape[[1L]] else n
  cols <- if (rows > 0L) max(n %/% rows, 1L) else 1L
  w <- list(v = f$values, rows = rows, cols = cols, idx = seq_len(n) - 1L)
  at <- x[[paste0(prefix, "at")]]
  row <- x[[paste0(prefix, "row")]]
  col <- x[[paste0(prefix, "col")]]
  if (!is.null(at) || !is.null(row) || !is.null(col)) {
    rr <- if (is.null(row)) 0L else as.integer(row)
    cc <- if (is.null(col)) 0L else as.integer(col)
    if (rr < 0L) rr <- rr + w$rows
    if (cc < 0L) cc <- cc + w$cols
    if ((!is.null(row) && (rr < 0L || rr >= w$rows)) || (!is.null(col) && (cc < 0L || cc >= w$cols))) {
      return(mc_fail(c, sprintf("%s: %srow / %scol outside its %d x %d", what, prefix, prefix, w$rows, w$cols)))
    }
    idx <- if (!is.null(at)) {
      k <- as.integer(unlist(at))
      ifelse(k < 0L, k + n, k)
    } else if (!is.null(row) && !is.null(col)) {
      rr * w$cols + cc
    } else if (!is.null(row)) {
      rr * w$cols + seq_len(w$cols) - 1L
    } else {
      (seq_len(w$rows) - 1L) * w$cols + cc
    }
    bad <- which(idx < 0L | idx >= n)
    if (length(bad) > 0L) return(mc_fail(c, sprintf("%s: element %d is outside its %d", what, idx[[bad[[1L]]]], n)))
    w <- list(v = f$values[idx + 1L], rows = length(idx), cols = 1L, idx = idx)
  }
  apply <- x[[paste0(prefix, "apply")]]
  if (is.null(apply) || !nzchar(apply)) return(w)
  if (apply %in% c("exp", "log", "sqrt", "neg", "abs")) {
    w$v <- suppressWarnings(switch(apply, exp = exp(w$v), log = log(w$v), sqrt = sqrt(w$v), neg = -w$v,
                                   abs = abs(w$v)))
    return(w)
  }
  if (identical(apply, "sort_rows")) {
    for (i in seq_len(w$rows)) {
      r <- (i - 1L) * w$cols + seq_len(w$cols)
      w$v[r] <- sort(w$v[r], method = "radix")
    }
    return(w)
  }
  if (identical(apply, "transpose")) {
    w$v <- as.vector(matrix(w$v, nrow = w$rows, ncol = w$cols, byrow = TRUE))
    rows <- w$rows
    w$rows <- w$cols
    w$cols <- rows
    return(w)
  }
  # the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows); sums in order
  per_row <- apply %in% c("sum_rows", "argmax_rows")
  m <- if (per_row) w$rows else 1L
  span <- if (per_row) w$cols else length(w$v)
  out <- vapply(seq_len(m), function(i) {
    p <- w$v[(i - 1L) * span + seq_len(span)]
    if (identical(apply, "argmax_rows")) {
      best <- 1L
      for (j in seq_len(span)) if (p[[j]] > p[[best]]) best <- j
      return(best - 1)
    }
    if (identical(apply, "count")) return(as.double(span))
    acc <- 0
    for (j in seq_len(span)) acc <- acc + (if (identical(apply, "count_nonzero")) (if (p[[j]] != 0) 1 else 0) else p[[j]])
    if (identical(apply, "mean")) return(if (span > 0L) acc / span else NaN)
    acc
  }, numeric(1))
  list(v = out, rows = m, cols = 1L, idx = seq_len(m) - 1L)
}

# [mc_other_side] the other side of a relation: the reference read, its ref_* view, then ref_scale / ref_shift and
# ref_plus / ref_minus element by element (a one-element side broadcast); NULL (recorded) on a problem
mc_other_side <- function(c, x, ref, what) {
  g <- mc_read_ref(c, ref)
  if (is.null(g)) return(NULL)
  w <- mc_view_of(c, g, x, "ref_", what)
  if (is.null(w)) return(NULL)
  if (!is.null(x$ref_scale)) w$v <- mc_num(x$ref_scale) * w$v
  if (!is.null(x$ref_shift)) w$v <- w$v + mc_num(x$ref_shift)
  for (key in c("ref_plus", "ref_minus")) {
    if (is.null(x[[key]])) next
    h <- mc_read_ref(c, x[[key]])
    if (is.null(h)) return(NULL)
    if (length(h$values) != length(w$v) && length(h$values) != 1L) {
      return(mc_fail(c, sprintf("%s: %s holds %d elements, the other side %d", what, x[[key]], length(h$values),
                                length(w$v))))
    }
    w$v <- if (key == "ref_minus") w$v - h$values else w$v + h$values
  }
  w
}

# element i of a side, a one-element side broadcast
mc_at <- function(v, i) v[[if (length(v) == 1L) 1L else i]]

# lane w51-adapters (job 0105: "the text lacks ""exit": 0": (no text)", HFConfig.get's "(no text)" against 32, x against
# "x"): an output of form "json" the R runtime decoded (R/model.R `.ml_text_value`, jsonlite's lists) is checked as the
# Python runner checks its decoded value (test_conformance.py `_expect_text` / the re-encoded text): `contains` searches
# its text re-encoded with Python's separators (", " and ": "), `text` compares the decoded values
mc_is_json <- function(v) is.list(v) && identical(class(v), "list")
mc_json_str <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  paste0("\"", gsub("\t", "\\t", s, fixed = TRUE), "\"")
}
mc_json <- function(v) {
  if (is.null(v)) return("null")
  if (is.list(v)) {
    if (length(v) == 0L) return(if (is.null(names(v))) "[]" else "{}")
    items <- vapply(v, mc_json, "")
    if (!is.null(names(v))) return(paste0("{", paste(paste0(mc_json_str(names(v)), ": ", items), collapse = ", "), "}"))
    return(paste0("[", paste(items, collapse = ", "), "]"))
  }
  if (length(v) != 1L) return(mc_json(as.list(v)))
  if (is.na(v) && !(is.double(v) && is.nan(v))) return("null")
  if (is.logical(v)) return(if (v) "true" else "false")
  if (is.character(v)) return(mc_json_str(v))
  if (is.integer(v)) return(as.character(v))
  if (!is.finite(v)) return(if (is.nan(v)) "NaN" else if (v > 0) "Infinity" else "-Infinity")
  short <- sprintf("%.15g", v)
  if (as.double(short) != v) short <- sprintf("%.17g", v)
  short
}
mc_expect_text <- function(f, want) {
  if (length(f$texts) > 0L && identical(f$texts[[1L]], want)) return(TRUE)
  if (!requireNamespace("jsonlite", quietly = TRUE)) return(FALSE)
  d <- tryCatch(list(value = jsonlite::fromJSON(want, simplifyVector = FALSE)), error = function(e) NULL)
  if (is.null(d)) return(FALSE)
  d <- d$value
  if (is.character(d) && length(d) == 1L) return(length(f$texts) > 0L && identical(f$texts[[1L]], d))
  if (is.numeric(d) && length(d) == 1L) {
    return(length(f$texts) == 0L && f$family %in% c("double", "integer") && length(f$values) == 1L && f$values[[1L]] == d)
  }
  mc_is_json(f$raw) && identical(f$raw, d)
}

# [mc_expect] one expectation `x` of the call's output (slot s)
mc_expect <- function(c, s, x) {
  here <- mc_column(x$column)
  if (is.na(here)) return(mc_fail(c, sprintf("an expectation's column word this runner does not know: %s", x$column)))
  if (!here) return(invisible(NULL))
  of <- x$of
  what <- if (nzchar(of)) of else "its output"
  if (isTRUE(x$absent)) {
    # version 2 `absent`: the call answers no output of that name
    if (!is.null(mc_read(c, s, of, quiet = TRUE))) mc_fail(c, sprintf("%s: answered, expected absent", what))
    return(invisible(NULL))
  }
  tol <- mc_num(x$tolerance)
  rtol <- mc_num(x$rtol)
  absolute <- isTRUE(x$abs)
  shift <- isTRUE(x$positions)
  want_of <- function(v) { w <- mc_num(v); if (shift) mc_base1(w) else w }
  f <- mc_read(c, s, of)
  if (is.null(f)) return(invisible(NULL))
  if (!is.null(x$dtype)) {
    families <- mc_dtype_families[[x$dtype]]
    if (!(f$family %in% families)) {
      mc_fail(c, sprintf("%s: an R %s, expected dtype %s (R's %s)", what, f$family, x$dtype,
                         paste(families, collapse = " / ")))
    } else if (!isTRUE(mc_dtype_exact[x$dtype])) {
      # lane w54-r (decided; run ea51e7676f: 38 cases SKIPPED only for this): the R type family IS the whole dtype
      # check R can make (R holds float32 and float64 alike as double, int64 and uint32 as double: one R type for
      # each family, by design), and it was made above, so it is a NOTE counted by test-member-cases.R, never a skip
      # of a case whose every check ran. A family that differs is still a failure
      c$notes <- c(c$notes, sprintf("dtype %s of %s: checked as R's %s family", x$dtype, what, f$family))
    }
  }
  if (!is.null(x$shape)) {
    want <- as.integer(unlist(x$shape))
    got <- as.integer(f$shape)
    # (version 2 `shape_any`: an expected extent -1 matches any)
    same <- (length(got) == length(want) && all(want < 0L | got == want)) ||
      (length(want) == 0L && identical(got, 1L))
    if (!same) mc_fail(c, sprintf("%s: shape [%s] differs from the expected shape [%s]", what,
                                  paste(f$shape, collapse = ", "), paste(want, collapse = ", ")))
  }
  if (!is.null(f$texts) && (!is.null(x[["at"]]) || !is.null(x[["count"]]))) {
    # lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values are
    # its texts, never a numeric view, which a TEXT field does not have: `count` counts them, `at` selects them (from
    # 0) for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
    if (!is.null(x[["count"]]) && length(f$texts) != as.integer(x[["count"]]))
      mc_fail(c, sprintf("%s: %d elements, expected %d", what, length(f$texts), as.integer(x[["count"]])))
    if (!is.null(x[["at"]])) {
      for (k in as.integer(unlist(x[["at"]]))) {
        if (k < 0L || k >= length(f$texts)) {
          mc_fail(c, sprintf("%s: value %d is outside its text", what, k))
        } else if (!is.null(x[["text"]]) && !identical(f$texts[[k + 1L]], mc_text(x[["text"]]))) {
          mc_fail(c, sprintf("%s[%d]: text\n  got:  %s\n  want: %s", what, k, f$texts[[k + 1L]], mc_text(x[["text"]])))
        }
      }
      return(invisible(NULL))
    }
  }
  if (!is.null(x$text)) {
    want <- mc_text(x$text)  # (version 2 `case_dir_expect`)
    if (!mc_expect_text(f, want)) {
      mc_fail(c, sprintf("%s: text\n  got:  %s\n  want: %s", what,
                         if (is.null(f$texts) || length(f$texts) == 0L) "(no text)" else f$texts[[1L]], want))
    }
  }
  for (key in c("contains", "not_contains")) {
    if (is.null(x[[key]])) next
    neg <- key == "not_contains"
    json <- is.null(f$texts) && mc_is_json(f$raw)
    t <- if (!is.null(f$texts)) paste0(paste(f$texts, collapse = "\n"), "\n") else
         if (json) paste0(mc_json(f$raw), "\n") else NULL
    for (p in x[[key]]) {
      p <- mc_text(p)
      has <- !is.null(t) && grepl(p, t, fixed = TRUE)
      # (a decoded JSON output holds no layout of the core's indented text, '"a",\n    "f32"': the phrase is matched
      # outside the whitespace of either, as the Python runner does)
      if (!has && json) has <- grepl(gsub("[[:space:]]", "", p), gsub("[[:space:]]", "", t), fixed = TRUE)
      if (has == neg) mc_fail(c, sprintf("%s: the text %s \"%s\": %s", what, if (neg) "holds" else "lacks", p,
                                         if (is.null(t)) "(no text)" else substr(t, 1L, 600L)))
    }
  }
  w <- mc_view_of(c, f, x, "", what)
  if (is.null(w)) return(invisible(NULL))
  v <- w$v
  n <- length(v)
  if (!is.null(x$values)) {
    want <- vapply(x$values, want_of, numeric(1))
    if (n != length(want)) mc_fail(c, sprintf("%s: %d elements, expected %d", what, n, length(want)))
    for (i in seq_len(min(n, length(want)))) {
      if (!mc_close(v[[i]], want[[i]], tol, rtol, absolute)) {
        mc_fail(c, sprintf("%s[%d] = %.17g, expected %.17g (tolerance %g, rtol %g%s)", what, i - 1L, v[[i]],
                           want[[i]], tol, rtol, if (absolute) ", sign-free" else ""))
      }
    }
  }
  if (!is.null(x$bits)) {
    # version 2 `bits`: the selected elements' stored words, read back from R's value at the words' size (an R double
    # read as float64 or float32; an int64 output R holds as a double read as its int64 word too)
    words <- tolower(unlist(x$bits))
    if (n != length(words)) mc_fail(c, sprintf("%s: %d elements, expected %d words", what, n, length(words)))
    size <- nchar(words[[1L]]) %/% 2L
    raw <- f$values[w$idx + 1L]
    stored <- mc_stored_words(raw, f$family, size)
    for (i in seq_len(min(n, length(words)))) {
      if (!identical(stored[[i]], words[[i]]) && size == 8L && identical(f$family, "double") && is.finite(raw[[i]]) &&
          abs(raw[[i]]) >= 2^53 && is.na(mc_word_value(words[[i]], "I64")) &&
          abs(raw[[i]] - mc_int64_near(words[[i]])) <= 1e-15 * abs(raw[[i]])) {
        # lane w54-r (run ea51e7676f, cases2_p3split_leave_p_out_exact_count: n_splits "stored word 43d90c23fa46b93a
        # differs from 64308fe91ae4e60c"): an int64 word past 2^53, which R holds as a double inexactly (the header's
        # rule for bits input words, mc_word_value), is a word R cannot tell apart: SKIPPED with the reason
        mc_word_skip(c, sprintf("bits of %s[%d]: the int64 word %s is past 2^53, which R's double holds inexactly",
                                what, i - 1L, words[[i]]))
        next
      }
      good <- identical(stored[[i]], words[[i]]) ||
        (size == 8L && identical(f$family, "double") && is.finite(raw[[i]]) && raw[[i]] == round(raw[[i]]) &&
           abs(raw[[i]]) < 2^53 && identical(mc_int64_word(raw[[i]]), words[[i]]))
      if (!good) mc_fail(c, sprintf("%s[%d]: stored word %s differs from %s", what, i - 1L, stored[[i]], words[[i]]))
    }
  }
  for (key in c("same_as", "differs_from")) {
    if (is.null(x[[key]])) next
    differ <- key == "differs_from"
    # (`[[`: `$` would match "at" partially to "at_most")
    if (!is.null(f$texts) && is.null(x[["ref_apply"]]) && is.null(x[["at"]])) {
      # a TEXT output against another: value for value
      g <- mc_read_ref(c, x[[key]])
      if (is.null(g)) next
      same <- !is.null(g$texts) && identical(f$texts, g$texts)
      if (same == differ) mc_fail(c, sprintf("%s %s %s", what, if (differ) "is the same as" else "differs from", x[[key]]))
      next
    }
    o <- mc_other_side(c, x, x[[key]], what)
    if (is.null(o)) next
    same <- length(o$v) == n || length(o$v) == 1L || n == 1L
    for (i in seq_len(max(n, length(o$v)))) {
      if (!same) break
      same <- mc_close(mc_at(v, i), mc_at(o$v, i), if (differ) 0 else tol, if (differ) 0 else rtol, absolute)
    }
    if (same == differ) mc_fail(c, sprintf("%s %s %s", what, if (differ) "is the same as" else "differs from", x[[key]]))
  }
  for (key in c("less_than", "at_most", "ratio_to")) {
    # version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
    if (is.null(x[[key]])) next
    o <- mc_other_side(c, x, x[[key]], what)
    if (is.null(o)) next
    if (length(o$v) != n && length(o$v) != 1L && n != 1L) {
      mc_fail(c, sprintf("%s: %d elements against %s's %d", what, n, x[[key]], length(o$v)))
      next
    }
    ratio <- if (is.null(x[["ratio"]])) 0 else mc_num(x[["ratio"]])
    for (i in seq_len(max(n, length(o$v)))) {
      a <- mc_at(v, i)
      b <- mc_at(o$v, i)
      good <- switch(key, less_than = a < b, at_most = a <= b + tol,
                     ratio_to = abs(a / b - ratio) <= tol + rtol * abs(ratio))
      if (!isTRUE(good)) {
        mc_fail(c, sprintf("%s[%d] = %.17g is not %s %s (%.17g%s)", what, i - 1L, a, key, x[[key]], b,
                           if (key == "ratio_to") ", ratio" else ""))
        break
      }
    }
  }
  if (isTRUE(x$finite)) {
    i <- which(!is.finite(v))
    if (length(i) > 0L) mc_fail(c, sprintf("%s[%d] = %g is not finite", what, i[[1L]] - 1L, v[[i[[1L]]]]))
  }
  if (isTRUE(x$nan)) {
    i <- which(!is.nan(v))
    if (length(i) > 0L) mc_fail(c, sprintf("%s[%d] = %.17g is not NaN", what, i[[1L]] - 1L, v[[i[[1L]]]]))
  }
  if (is.null(f$texts) && !is.null(x$count) && n != x$count) mc_fail(c, sprintf("%s: %d elements, expected %d", what, n, as.integer(x$count)))
  if (isTRUE(x$distinct)) {
    # (two elements equal as C's ==: a NaN equals nothing)
    eq <- outer(v, v, "==")
    eq[lower.tri(eq, diag = TRUE)] <- FALSE
    d <- which(eq %in% TRUE)
    if (length(d) > 0L) {
      i <- (d[[1L]] - 1L) %% n + 1L
      j <- (d[[1L]] - 1L) %/% n + 1L
      mc_fail(c, sprintf("%s[%d] = %s[%d] = %.17g: not distinct", what, i - 1L, what, j - 1L, v[[i]]))
    }
  }
  if (!is.null(x$partition)) {
    # the same grouping as the labels: equal here iff equal there (labels up to renaming)
    labels <- vapply(x$partition, want_of, numeric(1))
    if (n != length(labels)) {
      mc_fail(c, sprintf("%s: %d elements, the partition %d", what, n, length(labels)))
    } else {
      same_here <- outer(v, v, "==")
      same_there <- outer(labels, labels, "==")
      bad <- which(same_here != same_there, arr.ind = TRUE)
      if (length(bad) > 0L) {
        a <- bad[1L, 1L]
        b <- bad[1L, 2L]
        mc_fail(c, sprintf("%s: elements %d and %d are %s, the partition has them %s", what, min(a, b) - 1L,
                           max(a, b) - 1L, if (same_here[a, b]) "together" else "apart",
                           if (same_there[a, b]) "together" else "apart"))
      }
    }
  }
  if (!is.null(x$range)) {
    # (lane w51-adapters, as Julia's wave 17: a positions output's range is from 1 too, as its values and sets; fn444
    # resample_indices' [0, 4999] and scrublet's [0, 119] failed on the last position, 5000 / 120)
    lo <- want_of(x$range[[1L]])
    hi <- want_of(x$range[[2L]])
    i <- which(!(v >= lo & v <= hi))
    if (length(i) > 0L) mc_fail(c, sprintf("%s[%d] = %.17g is outside [%g, %g]", what, i[[1L]] - 1L, v[[i[[1L]]]],
                                           lo, hi))
  }
  if (!is.null(x$rows_sum)) {
    want <- mc_num(x$rows_sum)
    rows <- if (length(f$shape) == 2L && n == length(f$values)) f$shape[[1L]] else 1L
    cols <- if (rows > 0L && n > 0L) n %/% rows else 0L
    for (i in seq_len(rows)) {
      total <- 0
      for (j in seq_len(cols)) total <- total + v[[(i - 1L) * cols + j]]
      if (!(abs(total - want) <= tol + rtol * abs(want))) {
        mc_fail(c, sprintf("%s row %d sums to %.17g, expected %g (tolerance %g, rtol %g)", what, i - 1L, total, want,
                           tol, rtol))
      }
    }
  }
  if (!is.null(x$monotone) && n > 1L) {
    up <- identical(x$monotone, "up")
    d <- diff(v)
    i <- which(if (up) d < 0 else d > 0)
    if (length(i) > 0L) mc_fail(c, sprintf("%s is not monotone %s at %d", what, x$monotone, i[[1L]]))
  }
  for (key in c("in_set", "not_in")) {
    # in_set: every element is one of these; not_in (version 2): none is
    if (is.null(x[[key]])) next
    negate <- key == "not_in"
    set <- vapply(x[[key]], want_of, numeric(1))
    for (i in seq_len(n)) {
      found <- any(vapply(set, function(t) mc_close(v[[i]], t, tol, rtol, absolute), logical(1)))
      if (found == negate) {
        mc_fail(c, sprintf("%s[%d] = %.17g is %s the expected values", what, i - 1L, v[[i]],
                           if (negate) "one of" else "in none of"))
        break
      }
    }
  }
  invisible(NULL)
}

# ---- one call of the case [mc_call, mc_take_states]

mc_state <- function(model, cls) list(kind = "state", model = model, cls = cls)

# [mc_take_states] version 2 `states`: each {of, at, as} of the call's answer taken as a state of the case: a RESULT's
# model, or a model (or a list of them) the adapter answered (the glue adopts every state output); an output of bare
# int64 words R cannot adopt: SKIPPED
mc_take_states <- function(c, answer, list_in) {
  for (t in list_in) {
    at <- as.integer(t$at)
    if (!is.null(answer$models) && identical(t$of, names(answer$value)[[1L]])) {
      if (at < length(answer$models)) {
        m <- answer$models[[at + 1L]]
        c$slots[[t$as]] <- mc_state(m, m$estimator)
        next
      }
      mc_fail(c, sprintf("states: %s holds no state at %d", t$of, at))
      next
    }
    f <- mc_read(c, answer, t$of)
    if (is.null(f)) next
    raw <- f$raw
    if (inherits(raw, "mojolearn_model") && at == 0L) {
      c$slots[[t$as]] <- mc_state(raw, raw$estimator)
    } else if (is.list(raw) && at < length(raw) && inherits(raw[[at + 1L]], "mojolearn_model")) {
      c$slots[[t$as]] <- mc_state(raw[[at + 1L]], raw[[at + 1L]]$estimator)
    } else if (length(f$values) > 0L) {
      mc_skip(sprintf("states: %s holds int64 words, which R cannot adopt as a state (the glue adopts a state output itself)",
                      t$of))
    } else {
      mc_fail(c, sprintf("states: %s holds no state at %d", t$of, at))
    }
  }
  invisible(NULL)
}

mc_call <- function(c, call) {
  op <- call$op
  name <- call$name
  as <- call$as
  c$op <- op
  on <- NULL
  if (!(op %in% c("make", "load", "function", "state_load"))) {
    on <- c$slots[[call$on]]
    if (is.null(on) || !identical(on$kind, "state")) {
      return(mc_fail(c, sprintf("on %s: no such state (refused, or never made)", call$on)))
    }
  }
  got <- switch(op,
    method = mc_try({
      v <- mc_method(c, on, name, call)
      # lane w54-r (run ea51e7676f, py4_batch_source_open_reports_the_stream: "no output state (the call answers format,
      # epoch, ...)"): a rich method of ONE output answers it as itself (R/model.R `.ml_call_rich`), so a decoded JSON
      # output (state_dict's "state", a named list) read as the call's several outputs; such an answer is that output,
      # under its name, as the C runner reads it
      outs <- Filter(function(o) !(o$kind %in% c("self", "none")), mojolearn:::.ml_spec(on$cls)$methods[[name]]$rich$outputs)
      if (length(outs) == 1L && mc_is_outputs(v)) v <- stats::setNames(list(v), outs[[1L]]$name)
      # (core-forms B2 `named_fit`: the fit's result object answers its Python class as "@result_class", R's attr)
      if (isTRUE(call$named_fit) && is.list(v)) v[["@result_class"]] <- attr(v, "python_class")
      list(kind = "answer", value = v)
    }),
    present = mc_try(mc_present(on, name)),
    get_params = mc_try(mc_get_params(on, name)),
    closed = mc_try(mc_closed(on)),
    items_refuse = mc_try(list(kind = "fields", names = "items",
                               values = list(.Call(mojolearn:::C_ml_attribute_items, mojolearn:::.state(on$model),
                                                   name)))),
    state_save = mc_try(mc_state_save(on)),
    state_load = mc_try(mc_state_load(c, call$on)),
    attribute_cm = mc_try(list(kind = "fields", names = name, values = list(attribute(on$model, name)))),
    attribute = mc_try(list(kind = "fields", names = name, values = list(attribute(on$model, name)))),
    digest = mc_try(list(kind = "fields", names = "digest", values = list(fitted_digest(on$model)))),
    training_digest = mc_try(list(kind = "fields", names = "digest", values = list(training_digest(on$model)))),
    get_param = mc_try(mc_get_param(on, name)),
    "function" = mc_try(list(kind = "answer", value = mc_public_function(c, name, call))),
    result = mc_try(mc_result(on, name)),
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
    make = mc_try(mc_make(c, name, call$construct, call$framework)),
    clone = mc_try(mc_state(clone_model(on$model), on$cls)),
    set_params = mc_try(mc_state(do.call(set_params, c(list(on$model), mc_values(c, call$values))), on$cls)),
    return(mc_fail(c, sprintf("an op this runner does not know: %s", op))))
  answer <- got$value
  err <- got$error
  # R models are values: a fit's fitted model (or a result object's "model", fit_transform / fit_predict's attr
  # "model"), set_params' new model, a call's model answer replace the state of `on`; a state made by make / load /
  # clone is the case's under `as`
  if (!is.null(answer)) {
    if (identical(answer$kind, "state")) {
      if (op == "set_params") c$slots[[call$on]] <- answer
      else c$slots[[if (nzchar(as)) as else sprintf("#%d", c$call)]] <- answer
      if (op == "make" && nzchar(as)) c$made[[as]] <- call$construct
    } else if (identical(answer$kind, "answer") && op == "method") {
      v <- answer$value
      model <- if (inherits(v, "mojolearn_model")) v else attr(v, "model")
      # (lane w51-adapters, job 0105 p3lm1_corpus_batches: "'TokenBatches' object has no attribute 'tokenizer'": a
      # method answering a NEW model of another class (TokenizedCorpus.batches' TokenBatches) is an answer, never the
      # model of `on`; was taken as `on`'s new value, so a later call on the corpus reached the batches)
      if (inherits(model, "mojolearn_model") && identical(model$estimator, on$model$estimator)) {
        c$slots[[call$on]] <- mc_state(model, on$cls)
      }
    }
  }
  refusal <- mc_refusal_here(call$refusal)
  if (is.null(err) && mc_or_served(refusal)) refusal <- NULL  # version 2: served, so checked
  if (!is.null(refusal)) {
    # lane w54-r (run ea51e7676f, p3split_stored_values_leave_p_out_float / cases2_p3split_leave_p_out_float_p: "was not
    # refused (expected text "TypeError: 'float' object cannot be interpreted as an integer")"): the whole float the
    # refusal is stated for may be a value of the state's own construction (LeavePOut(p=3.0), refused at split), so the
    # construct values of the state the call is on are read too
    mc_check_refusal(c, err, refusal, c(call$values, call$construct,
                                        if (nzchar(call$on)) c$made[[call$on]] else NULL))
  } else if (!is.null(err)) {
    mc_fail(c, sprintf("%s refused: %s", if (nzchar(name)) name else op, conditionMessage(err)))
  } else {
    for (x in call$expect) mc_expect(c, answer, x)
    if (!is.null(call$states)) mc_take_states(c, answer, call$states)  # version 2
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
      if (is.character(f$hex)) {
        # version 2 `hex`: the file's bytes
        n <- nchar(f$hex) %/% 2L
        writeBin(as.raw(strtoi(substring(f$hex, 2L * seq_len(n) - 1L, 2L * seq_len(n)), 16L)), path)
      } else {
        writeLines(f$text, path, sep = "", useBytes = TRUE)
      }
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
  # version 2 [mc_word_known]: every word the case uses is one this runner implements (a partly updated runner never
  # passes a case by ignoring a key)
  for (w in r$words) {
    if (w %in% mc_core_forms_pending) {
      # audit core-forms: SKIPPED (counted and printed by test-member-cases.R) until R's adoption lane teaches it
      return(list(case = c, how = sprintf("word %s: a core-forms word this runner learns with R's adoption of the core's answers (core-forms-ADOPT.md)", w)))
    }
    if (!(w %in% mc_words_known)) {
      mc_fail(c, sprintf("a word this runner does not implement: %s", w))
      return(list(case = c, how = "replayed"))
    }
  }
  tryCatch({
    if (!mc_files(c, r$files)) return(list(case = c, how = "replayed"))
    est <- r$estimator
    if (!is.null(est)) {
      got <- mc_try(mc_make(c, est, r$construct))
      if (!is.null(got$value)) c$slots[["$self"]] <- got$value
      c$made[["$self"]] <- r$construct
      refusal <- mc_refusal_here(r$refusal)
      if (is.null(got$error) && mc_or_served(refusal)) refusal <- NULL  # version 2
      if (!is.null(refusal)) {
        mc_check_refusal(c, got$error, refusal, r$construct)
        return(list(case = c, how = "replayed"))
      }
      if (!is.null(got$error)) {
        mc_fail(c, sprintf("%s refused: %s", est, conditionMessage(got$error)))
        return(list(case = c, how = "replayed"))
      }
    }
    for (k in seq_along(r$calls)) {
      c$call <- k - 1L
      # (one handler: see mc_try; a skip of a call skips the case, a broken record fails naming the call)
      tryCatch(mc_call(c, r$calls[[k]]),
               error = function(e) if (inherits(e, "mc_skip")) stop(e) else
                 mc_fail(c, sprintf("the runner could not make the call: %s", conditionMessage(e))))
    }
    list(case = c, how = "replayed")
  }, mc_skip = function(e) list(case = c, how = conditionMessage(e)),
     # (a record the runner cannot read at the make, which mc_try now passes on: a FAIL naming it, as at a call)
     mc_broken = function(e) {
       mc_fail(c, sprintf("the runner could not make the call: %s", conditionMessage(e)))
       list(case = c, how = "replayed")
     })
}
