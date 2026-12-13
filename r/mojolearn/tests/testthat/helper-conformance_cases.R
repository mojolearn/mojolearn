# SPDX-License-Identifier: Apache-2.0
# THE ONE CONFORMANCE CASE FILE (lane adapters-thin, Layer 3; tools/ops/conformance_cases.py writes it): every record
# of src/capi/tests/conformance.cases (or the file MOJOLEARN_CASES names: the sabotage copy) read by the small parser
# below and laid out as the R data test-conformance.R and test-function-conformance.R replay (`conformance_cases`,
# `function_conformance`). The skips are this runner's (the rules r_template.py applied before, cited at each); the
# counts are printed and compared with the file's header (test-conformance.R). (Deleted: helper-conformance_generated.R,
# helper-function_conformance_generated.R and their template emitters.)

# ---- the parser: a record's value is its pre-order tokens (n, t, f, i<int>, d<float>, s<text>, a<n>, o<n> then
# k<key> / value)
mlc_unescape <- function(s) {
  if (!grepl("\\", s, fixed = TRUE)) return(s)
  b <- strsplit(s, "", fixed = TRUE)[[1L]]
  out <- character(0)
  i <- 1L
  while (i <= length(b)) {  # driver-loop: over one token's characters
    if (b[[i]] == "\\" && i < length(b)) {
      c <- b[[i + 1L]]
      if (c == "x") {
        out <- c(out, rawToChar(as.raw(strtoi(paste0(b[[i + 2L]], b[[i + 3L]]), 16L))))
        i <- i + 4L
        next
      }
      out <- c(out, switch(c, t = "\t", n = "\n", r = "\r", c))
      i <- i + 2L
    } else {
      out <- c(out, b[[i]])
      i <- i + 1L
    }
  }
  paste(out, collapse = "")
}

mlc_value <- function(st) {
  t <- st$toks[[st$at]]
  st$at <- st$at + 1L
  c <- substr(t, 1L, 1L)
  rest <- substring(t, 2L)
  switch(c,
    n = NULL,
    t = TRUE,
    f = FALSE,
    i = { v <- as.numeric(rest); if (abs(v) <= .Machine$integer.max) as.integer(v) else v },
    d = switch(rest, nan = NaN, inf = Inf, "-inf" = -Inf, as.numeric(rest)),
    s = mlc_unescape(rest),
    a = { n <- as.integer(rest); out <- vector("list", n); for (k in seq_len(n)) { v <- mlc_value(st); if (!is.null(v)) out[[k]] <- v }; out },
    o = {
      n <- as.integer(rest)
      out <- list()
      for (k in seq_len(n)) {
        key <- mlc_unescape(substring(st$toks[[st$at]], 2L))
        st$at <- st$at + 1L
        out[key] <- list(mlc_value(st))
      }
      out
    },
    stop(sprintf("conformance.cases: the token %s is no value", t)))
}

mlc_read <- function(path) {
  records <- list(F = list(), E = list(), S = list(), V = list(), X = list(), M = list())
  counts <- list()
  hash <- NA_character_
  for (line in readLines(path, encoding = "UTF-8", warn = FALSE)) {  # driver-loop: over the file's records
    if (!nzchar(line)) next
    if (startsWith(line, "#")) {
      w <- strsplit(line, " ", fixed = TRUE)[[1L]]
      if (length(w) >= 4L && w[[2L]] == "count") counts[[w[[3L]]]] <- as.integer(w[[4L]])
      if (length(w) >= 3L && w[[2L]] == "schema_hash") hash <- w[[3L]]
      next
    }
    toks <- strsplit(line, "\t", fixed = TRUE)[[1L]]
    # (a record kind this runner does not know is an error naming it: a future kind is never skipped silently)
    if (!(toks[[1L]] %in% names(records))) {
      stop(sprintf("conformance.cases: a record of kind '%s', which this runner does not know", toks[[1L]]))
    }
    st <- new.env()
    st$toks <- toks
    st$at <- 2L
    records[[toks[[1L]]]][[length(records[[toks[[1L]]]]) + 1L]] <- mlc_value(st)
  }
  list(records = records, counts = counts, schema_hash = hash)
}

mlc_root <- local({
  d <- normalizePath(getwd())
  repeat {
    if (file.exists(file.path(d, "src", "capi", "tests", "conformance.cases"))) break
    up <- dirname(d)
    if (identical(up, d)) { d <- NULL; break }
    d <- up
  }
  d
})
mlc_path <- Sys.getenv("MOJOLEARN_CASES", if (is.null(mlc_root)) "" else
                         file.path(mlc_root, "src", "capi", "tests", "conformance.cases"))
mlc_file <- if (nzchar(mlc_path) && file.exists(mlc_path)) mlc_read(mlc_path) else NULL

# ---- THIS RUNNER'S SKIP RULES (r_template.py's, before Layer 3) -------------------------------------------------
# r_template.WHOLE_SKIPS: the skip kinds whose estimator has no case (c_pending / unrouted the core refuses by name)
mlc_whole_skips <- c("c_pending", "unrouted", "spec", "nested", "own_smoke")
mlc_skipped <- 0L
mlc_num <- function(v) if (is.list(v)) vapply(v, function(x) as.double(x), numeric(1)) else as.double(v)
mlc_int <- function(v) if (is.list(v)) vapply(v, function(x) as.integer(x), integer(1)) else as.integer(v)
# a value of one element as a 1-d array (R/model.R `.ml_values` sends a plain length-1 vector as one number)
mlc_one <- function(v) if (length(v) == 1L && is.null(dim(v))) array(v, dim = 1L) else v

# r_template.stated_r (plan.stated_value then R's form): list(value = <R value>) or list(why = <reason>);
# `positions`: a position parameter's value given from 1 (r_template.r_positions_value)
mlc_stated <- function(kind, value, positions = FALSE) {
  no <- function(why) list(why = why)
  # (lane thin9-g2: -1, the core's "no position" in every base, is not shifted: decided item 4)
  plus <- function(v) if (positions && (is.numeric(v))) ifelse(v >= 0, v + 1, v) else v
  if (kind %in% c("None", "none")) return(list(value = NULL))
  if (kind == "int") {
    v <- if (is.character(value)) suppressWarnings(as.numeric(trimws(value))) else value
    if (!is.numeric(v) || length(v) != 1L || is.na(v) || v != round(v)) return(no(sprintf("the stated value is no int")))
    v <- plus(v)
    return(list(value = if (abs(v) <= 2147483647) as.integer(v) else as.double(v)))
  }
  if (kind == "float") {
    if (is.character(value)) {
      w <- tolower(trimws(value))
      v <- switch(w, inf = Inf, "+inf" = Inf, "-inf" = -Inf, nan = NaN, suppressWarnings(as.numeric(w)))
      if (is.na(v) && !is.nan(v)) return(no("the stated value is no float"))
      return(list(value = plus(v)))
    }
    if (!is.numeric(value) || is.logical(value)) return(no("the stated value is no float"))
    return(list(value = plus(as.double(value))))
  }
  if (kind == "bool") {
    if (is.logical(value)) return(list(value = value))
    if (is.numeric(value) && value %in% c(0, 1)) return(list(value = value == 1))
    if (is.character(value) && tolower(trimws(value)) %in% c("true", "1", "yes", "false", "0", "no")) {
      return(list(value = tolower(trimws(value)) %in% c("true", "1", "yes")))
    }
    return(no("the stated value is no bool"))
  }
  if (kind == "str") return(if (is.character(value)) list(value = value) else no("the stated value of kind str is no text"))
  # lane w51-adapters: a tuple / list / array of ONE element goes as a 1-d array (`mlc_one`), which R/model.R
  # `.ml_values` sends as a vector of one (was SKIPPED: "R cannot pass a tuple of one number")
  if (kind == "numbers") return(list(value = mlc_one(plus(mlc_num(value)))))
  # (wave 27, box job cpc1-0097, pharmacometrics.simulate terms = ["michaelis_menten"]: a list of ONE text went as a
  # plain text, Python's str, whose 16 characters the core counted as 16 terms, "at most 8 terms are supported"; the
  # list is marked as the runtime marks its own lists of texts (R/model.R `.ml_texts`), sent as TEXTS even of one)
  if (kind == "texts") return(list(value = if (length(value) == 0L) character(0)
                                           else mojolearn:::.ml_texts(vapply(value, as.character, ""))))
  if (kind == "integers") {
    v <- plus(mlc_num(value))
    if (any(abs(v) > 2147483647)) return(no("an integer beyond R's int32 (bit64::integer64 is optional, no literal)"))
    return(list(value = if (length(v) == 0L) integer(0) else mlc_one(as.integer(v))))
  }
  if (kind == "array") {
    if (length(value) > 0L && is.list(value[[1L]])) {
      # (a matrix holds its dim even of one element: sent as a matrix)
      rows <- length(value)
      flat <- plus(unlist(lapply(value, mlc_num)))
      return(list(value = matrix(flat, nrow = rows, byrow = TRUE)))
    }
    return(list(value = mlc_one(plus(mlc_num(value)))))
  }
  no(sprintf("a value of kind %s, which this adapter's case form does not have", kind))
}

# a case's construct (or fit keyword) values as an R list, or a reason (r_template.construct_reason / fit_keywords_reason)
mlc_named <- function(list_in, positions = character(0)) {
  out <- list()
  for (c in list_in) {
    s <- mlc_stated(c$kind, c$value, positions = c$param %in% positions)
    if (!is.null(s$why)) return(list(why = sprintf("R cannot pass the value %s: %s", c$param, s$why)))
    out[c$param] <- list(s$value)
  }
  list(value = out)
}

mlc_fixture <- function(fx) {
  out <- list(rows = as.integer(fx$rows), cols = as.integer(fx$cols), x = mlc_num(fx$x), y = mlc_num(fx$y),
              y_codes = mlc_int(fx$y_codes))
  for (k in setdiff(names(fx), names(out))) {
    v <- fx[[k]]
    out[k] <- list(if (is.list(v) && length(v) > 0L && all(vapply(v, function(x) is.numeric(x) || is.character(x),
                                                                    logical(1)))) unlist(v) else v)
  }
  out
}

# an estimator R offers (r_template.r_offered): in the package's table with its constructor function
mlc_fn <- function(name) {
  spec <- mojolearn:::.ml_estimators[[name]]
  if (is.null(spec) || is.null(spec$r_class)) return(NULL)
  fn <- sub("^mojolearn_", "", spec$r_class)
  # lane fix-julia-r: an estimator whose snake name is a function of R's attached packages is constructed by name +
  # "_model" (r_template.py r_name: ARIMA's arima_model, the Sum kernel's sum_model); it was skipped as "not offered"
  ns <- asNamespace("mojolearn")
  for (cand in c(fn, paste0(fn, "_model"))) {
    if (exists(cand, envir = ns, inherits = FALSE)) return(cand)
  }
  # lane w51-adapters (job 0105: "estimator UNet / LanguageModel is not offered in R"): a module-level maker of another
  # class (C56: UNet and LanguageModel make a Sequential) is R's `<class>_<maker>` (r_template.py constructor_name:
  # sequential_UNet), the function whose construction is by that entry's name
  want <- sprintf(".ml_construct_named(\"%s\"", name)
  for (cand in ls(ns, pattern = sprintf("_%s$", name))) {
    f <- get(cand, envir = ns)
    if (is.function(f) && any(grepl(want, deparse(body(f)), fixed = TRUE))) return(cand)
  }
  NULL
}

mlc_build_cases <- function(file) {
  recs <- file$records
  fixtures <- lapply(recs$F[[1L]], mlc_fixture)
  skipped <- character(0)
  cases <- list()
  for (e in recs$E) {  # driver-loop: over the estimator records (once, at load)
    name <- e$name
    if (!is.null(e$skip) && e$skip %in% mlc_whole_skips) { skipped[[name]] <- e$skip; next }
    if (is.null(mlc_fn(name))) { skipped[[name]] <- "not offered"; next }
    spec <- mojolearn:::.ml_estimators[[name]]
    construct <- mlc_named(e$construct, spec$position_params)
    keywords <- mlc_named(e$fit_keywords, spec$methods$fit$position_params)
    if (!is.null(construct$why)) { skipped[[name]] <- construct$why; next }
    if (!is.null(keywords$why)) { skipped[[name]] <- keywords$why; next }
    r <- e$refusal
    value <- NULL
    if (!is.null(r)) {
      s <- mlc_stated(r$kind, r$value, positions = r$param %in% spec$position_params)
      # (a refusal value R cannot pass: the case replays without it, the template's LEFT)
      if (!is.null(s$why)) { r <- NULL; mlc_skipped <<- mlc_skipped + 1L } else value <- s$value
    }
    dev <- e$device
    md <- e$mode
    cases[[length(cases) + 1L]] <- list(
      estimator = name, fixture = if (is.null(e$fixture)) "shared" else e$fixture,
      param = r$param, value = value, stage = r$stage, text = r$text,
      construct = construct$value, fit_keywords = keywords$value,
      before_fit = if (is.null(e$before_fit)) NULL else e$before_fit_method,
      unknown_keyword = if (is.null(e$unknown_keyword)) "" else e$unknown_keyword, labels = isTRUE(e$labels),
      targets = as.integer(if (is.null(e$targets)) 0L else e$targets), digest = isTRUE(e$digest),
      fit_form = if (is.null(e$fit_form)) "xy" else e$fit_form, gpu_only = isTRUE(e$gpu_only),
      device = if (is.null(dev)) NULL else list(param = dev$param, stage = dev$stage, on_cpu = dev$on_cpu$text,
                                                on_gpu = dev$on_gpu$text, on_gpu_served = isTRUE(dev$on_gpu$served)),
      mode = if (is.null(md)) NULL else list(param = md$param, stage = md$stage, on_fast = md$on_fast$text))
  }
  splits <- list()
  for (c in recs$S) {
    nested <- c$nested
    fn <- mlc_fn(c$estimator)
    nfn <- if (is.null(nested)) NULL else mlc_fn(nested$estimator)
    if (is.null(fn) || (!is.null(nested) && is.null(nfn))) { mlc_skipped <<- mlc_skipped + 1L; next }
    splits[[length(splits) + 1L]] <- list(
      estimator = c$estimator, fn = fn, method = c$method, rows = as.integer(c$rows), cols = as.integer(c$cols),
      outputs = as.integer(c$outputs), nested_param = nested$param, nested_fn = nfn,
      whole = !identical(c$whole, FALSE), counts = mlc_int(c$counts), x = mlc_num(c$x), y = mlc_num(c$y))
  }
  mlc_skipped <<- mlc_skipped + length(skipped)
  list(schema_hash = file$schema_hash, fixture = fixtures$shared, fixtures = fixtures, skipped = skipped,
       cases = cases, split_cases = splits)
}

# ---- the function cases (r_template.function_conformance_r's rules) ----------------------------------------------
# (lane arrow-y: DATETIME_NS, int64 nanoseconds since the epoch, passed as R's POSIXct seconds: the glue describes them
# as DATETIME_F64 and the core makes the nanoseconds)
# (lane r8-cpp-rust: BOOL as R's logical, described by the glue as MOJOLEARN_DTYPE_BOOL; BF16 is the one word of the
# case format's dtype table left out: R has no bfloat16 type, the generated wrapper LEFTs it, so the case is a LEFT
# with that reason, never a failure)
# (lane w22-r: a FUNCTION case's F32 and F16 arrays go as R's float32 / float16 value, `as_float32` / `as_float16`
# (R/model.R; the core rounds the case's values once), sent with no cast, as the other runners send float32 and their
# half bits: a float32-only function (cross_vendor.ordered_fold, fold_pair, parallel_training.ordered_sum_gradients,
# lowbit.pack's float32 weights) refused R's doubles, and F16 (models.safetensors.widen_f16) was LEFT (w12-audit: "R
# has no 16-bit float"). `floats` FALSE (the member cases' arrays, given to estimator methods that cast): F32 as R's
# doubles and F16 LEFT, as before.)
mlc_case_dtypes <- c("F32", "F64", "I32", "I64", "TEXT", "C64", "C128", "U8", "I8", "U32", "DATETIME_NS", "BOOL")
mlc_elem <- function(x) if (is.character(x)) switch(x, inf = Inf, "-inf" = -Inf, nan = NaN, NA_real_) else as.double(x)

# a case array (row-major data) as the R value `.ml_function_array` takes (r_template.case_array_r), or a reason
mlc_array <- function(a, floats = FALSE) {
  dtype <- a$dtype
  data <- if (is.null(a$data)) list() else a$data
  if (dtype == "TEXT") return(list(value = if (length(data) == 0L) character(0) else vapply(data, as.character, "")))
  if (!(dtype %in% mlc_case_dtypes) && !(floats && dtype == "F16")) {
    return(list(why = sprintf("R cannot pass the array %s of dtype %s", a$key, dtype)))
  }
  # (wave 17, r.log fft.fft 'out has shape': a complex64 out= the core writes IN PLACE, a dtype R holds no array of
  # (R's complex is C128: the glue's "c64" tag is cast by the core for an input, never for a dst): LEFT with that
  # reason, as BF16 is)
  if (identical(a$key, "out") && dtype == "C64") {
    return(list(why = sprintf("R cannot pass the array out of dtype %s: R holds no such array for the core to write in place", dtype)))
  }
  nums <- vapply(data, mlc_elem, numeric(1))
  if (dtype %in% c("C64", "C128")) {
    if (length(nums) %% 2L) return(list(why = sprintf("R cannot pass the array %s: a complex array gives (re, im) pairs", a$key)))
    v <- complex(real = nums[c(TRUE, FALSE)], imaginary = nums[c(FALSE, TRUE)])
  } else if (dtype == "DATETIME_NS") {
    v <- as.POSIXct(nums / 1e9, origin = "1970-01-01", tz = "UTC")
  } else if (dtype == "U8") {
    v <- as.raw(as.integer(nums))
  } else if (dtype == "BOOL") {
    v <- nums != 0
  } else if (dtype %in% c("I32", "I64", "I8", "U32") && all(is.finite(nums) & nums == round(nums) &
                                                             abs(nums) <= 2147483647)) {
    v <- as.integer(nums)
  } else {
    v <- nums
  }
  shape <- if (is.null(a$shape)) NULL else as.integer(unlist(a$shape))
  if (!is.null(shape) && !(length(shape) %in% c(1L, 2L))) {
    # (wave 2) a RANK-0 array (a stated shape of no extents: one angle as a scalar array) as R's one element tagged
    # mojolearn_rank = 0 (R/model.R `.ml_vector_shape`): the core reads it with no extents, as the C runner sends it
    if (length(shape) > 0L) v <- aperm(array(v, dim = rev(shape)), rev(seq_along(shape)))
    else if (length(v) == 1L) v <- structure(v, mojolearn_rank = 0L)
  } else if (length(shape) == 1L) {
    # (wave 5: a case's own shape of one extent is a vector, whatever its rows / cols say: pretokenize's data, shape
    # [11] with rows 11 and cols 1, was an 11 x 1 matrix the core refused 'data must be 1-dimensional')
  } else if ((!is.null(a$cols) && a$cols != 0) || length(shape) == 2L) {
    rc <- if (length(shape) == 2L) shape else c(a$rows, a$cols)
    v <- matrix(v, nrow = rc[[1L]], ncol = rc[[2L]], byrow = TRUE)
  }
  if (dtype %in% c("C64", "I8", "U32")) v <- structure(v, mojolearn_dtype = dtype)
  if (floats && dtype == "F32") v <- mojolearn::as_float32(v)
  if (floats && dtype == "F16") v <- mojolearn::as_float16(v)
  list(value = v)
}

# a case's named value (r_template.case_value_or_reason)
# `positions`: the function's position param (lane thin9-g2, mrun2-g2's doubt): sent from 1, as an R caller gives it
# and as the member cases' `function` calls send it; the core takes it from 1 by "__index_base__" (core10)
mlc_case_value <- function(v, positions = FALSE) {
  kind <- v$kind
  if (kind == "numbers") {
    t <- if (is.null(v$tuple)) list() else v$tuple
    # (lane w51-adapters: a tuple of one number as a 1-d array, `mlc_one`; was SKIPPED)
    t <- vapply(t, mlc_elem, numeric(1))
    return(list(value = mlc_one(if (positions) ifelse(t >= 0, t + 1, t) else t)))
  }
  field <- switch(kind, int = "integer", float = "number", bool = "integer", str = "text", texts = "texts",
                  integers = "integers", NULL)
  raw <- if (is.null(field)) NULL else v[[field]]
  if (is.null(raw) && kind %in% c("int", "bool")) raw <- if (is.null(v$number)) 0L else v$number
  if (is.null(raw) && kind %in% c("float", "str")) raw <- if (kind == "float") 0 else ""
  s <- mlc_stated(kind, raw, positions = positions)
  if (!is.null(s$why)) return(list(why = sprintf("R cannot pass the value %s: %s", v$key, s$why)))
  s
}

# (wave 2, box job cpc1-0080) a refusal stated for a WHOLE float (cv=5.0, connectivity=1.0, n=10.0) is replayed: R
# sends its double UNTYPED (MOJOLEARN_VALUE_UNTYPED) and the CORE decides by the parameter's value type. Only when the
# core SERVES the call (it read the whole double as the int the parameter takes, the rule for a language with no int
# literal) is the refusal LEFT with this reason; a refusal the core gives is compared as always. Nothing is decided
# here before the call.
mlc_whole_float_why <- function(kind, value, key) {
  v <- if (is.character(value)) suppressWarnings(as.numeric(trimws(value))) else value
  if (identical(kind, "float") && is.numeric(v) && length(v) == 1L && is.finite(v) && v == round(v)) {
    return(sprintf("the core read R's untyped whole double %s = %s as the int the parameter takes and served it (R has no float literal distinct from an int), so the refusal stated for the float is not reached", key, format(v)))
  }
  NULL
}

mlc_function_case <- function(c, positions, position_params = character(0)) {
  values <- list()
  arrays <- list()
  why <- NULL
  whole_float <- NULL
  if (!is.null(c$refusal)) for (v in c$values) {
    whole_float <- mlc_whole_float_why(v$kind, v$number, v$key)
    if (!is.null(whole_float)) break
  }
  for (v in c$values) {
    s <- mlc_case_value(v, positions = v$key %in% position_params)
    if (!is.null(s$why)) { why <- s$why; break }
    values[v$key] <- list(s$value)
  }
  if (is.null(why)) for (a in c$arrays) {
    s <- mlc_array(a, floats = TRUE)
    if (!is.null(s$why)) { why <- s$why; break }
    arrays[[length(arrays) + 1L]] <- s$value
    names(arrays)[[length(arrays)]] <- a$key
  }
  expect <- lapply(c$expect, function(x) {
    vals <- if (length(x$values) == 0L) double(0) else vapply(x$values, mlc_elem, numeric(1))
    # an output of positions is expected 1-based (plan.expected_values: R sends base 1, the core adds it); the core's
    # "no position" is -1 in every base (decided item 4), not shifted
    # (wave 5: a nested item of a position output, train.0 / members.1, is positions too: its output is the part before
    # the first dot; r.log default_folds 6 and butina_clustering 4 expected them 0-based)
    if (sub("\\..*$", "", x$name) %in% positions) vals <- ifelse(vals >= 0, vals + 1, vals)
    out <- list(name = x$name, values = vals, tolerance = mlc_elem(if (is.null(x$tolerance)) 0 else x$tolerance))
    if (!is.null(x$text)) out$text <- x$text
    # lane mrun2-g2 (cases2: function_smoke.c's econtains): a substring the TEXT output holds
    if (!is.null(x[["contains"]])) out$contains <- x[["contains"]]
    if (!is.null(x$dtype)) out$dtype <- x$dtype
    if (!is.null(x$shape)) out$shape <- as.integer(unlist(x$shape))
    out
  })
  if (!is.null(why)) mlc_skipped <<- mlc_skipped + 1L
  list(source = if (is.null(c$source)) "" else c$source, skip = why, values = values, arrays = arrays,
       expect = expect, refusal = c$refusal, whole_float = whole_float, column = c$column)
}

mlc_build_functions <- function(file) {
  rows <- list()
  for (fc in file$records$X) {  # driver-loop: over the function records (once, at load)
    path <- fc[["function"]]
    spec <- mojolearn:::.ml_functions[[path]]
    if (!is.null(fc$skip) || is.null(spec)) {
      rows[[length(rows) + 1L]] <- list(path = path, skip = if (is.null(fc$skip)) "not offered by the R adapter" else fc$skip)
      next
    }
    refusal <- NULL
    refusal_left <- NULL
    if (!is.null(fc$refusal)) {
      s <- mlc_stated(fc$refusal$kind, fc$refusal$value)
      if (is.null(s$why)) {
        refusal <- list(param = fc$refusal$param, value = s$value, text = fc$refusal$text,
                        whole_float = mlc_whole_float_why(fc$refusal$kind, fc$refusal$value, fc$refusal$param))
      } else {
        mlc_skipped <<- mlc_skipped + 1L
        refusal_left <- sprintf("%s: its stated refusal: %s", path, s$why)
      }
    }
    rows[[length(rows) + 1L]] <- list(
      path = path, skip = NULL, unknown_keyword = if (is.null(fc$unknown_keyword)) "" else fc$unknown_keyword,
      refusal = refusal, refusal_left = refusal_left,
      # (the function's arrays: the keyword checks need a succeeding case's arrays when it takes any; r_template
      # counted the non-optional ones, which the runtime's table does not mark)
      required_arrays = length(spec$arrays), owes_case = isTRUE(fc$owes_case), twice = !identical(fc$twice, FALSE),
      # (wave 17: the outputs the case states as JSON texts, its "data_outputs": R presents a "json" text parsed)
      data_outputs = if (is.null(fc$data_outputs)) character(0) else as.character(unlist(fc$data_outputs)),
      cases = lapply(fc$cases, mlc_function_case, positions = spec$positions,
                     position_params = if (is.null(spec$position_params)) character(0) else spec$position_params))
  }
  list(schema_hash = file$schema_hash, functions = rows)
}

if (!is.null(mlc_file)) {
  conformance_cases <- mlc_build_cases(mlc_file)
  function_conformance <- mlc_build_functions(mlc_file)
}

# ---- THE ONE COMPARABLE UNIT (wave50-cross.md T1 / C2; lane w51-adapters): `CONFORMANCE replayed R failed F`, printed
# ONCE for this R process by test-zz-conformance.R (testthat runs the files in order, that one last). R = the shared
# cases this process replayed (an E record by its estimator, an F record by its function, an S record, an M case),
# each counted once however many test_that blocks replay it; F = those with at least one failure. Two sets (hashed
# environments) and the case being replayed (`mlc_conf$current`): a test made with mlc_conf_test marks the current
# case failed on any failed expectation or error (a calling handler: testthat's own handling is unchanged).
mlc_conf <- new.env()
mlc_conf$ids <- new.env(hash = TRUE)
mlc_conf$bad <- new.env(hash = TRUE)
mlc_conf$current <- NULL
mlc_conf_at <- function(id) {
  mlc_conf$current <- id
  assign(id, TRUE, envir = mlc_conf$ids)
}
mlc_conf_fail <- function(e) {
  if (!is.null(mlc_conf$current)) assign(mlc_conf$current, TRUE, envir = mlc_conf$bad)
}
mlc_conf_test <- function(desc, code) {
  code <- substitute(code)
  eval(bquote(testthat::test_that(.(desc), {
    mlc_conf$current <- NULL
    withCallingHandlers(.(code), expectation_failure = mlc_conf_fail, expectation_error = mlc_conf_fail,
                        error = mlc_conf_fail)
    mlc_conf$current <- NULL
  })), parent.frame())
}
