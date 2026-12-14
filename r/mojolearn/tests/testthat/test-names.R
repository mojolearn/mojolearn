# lane fix-julia-r (2026-12-10): attaching the package masks no function of R's attached packages. Round 5 stopped at
# `Error in UseMethod("eval"): no applicable method for 'eval' applied to an object of class "{"`: the generated
# generic `eval` (BatchNorm2d's eval) masked base::eval, and base::local's `eval(quote(expr), envir)` reached it; 41
# other exports (Session's abs / max / names ..., the Sum kernel's `sum`, the function `solve`) masked base, stats,
# utils, graphics and grDevices the same way. tools/ops/adapter_templates/r_template.py R_BASE_NAMES renames them
# (name + "_model", a top-level function or constant + "_", a module environment + "_fns"); since the lane's audit
# that list is DERIVED from these packages' exports (tools/ops/adapter_templates/r_attached_names.txt: the hand list
# had missed base::sub, which Session's `sub` masked, breaking R/model.R's own sub()). This test reads the live R: a
# name the file lacks fails here, naming itself (then refresh the file with the R line in its header and regenerate).

test_that("no export of the package masks a function of base, stats, utils, graphics, grDevices, methods or testthat", {
  exports <- getNamespaceExports("mojolearn")
  masking <- character(0)
  # testthat is attached beside the package by its own tests (describe, it, ...): the same rule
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

# lane w80-r-adapter (FOLLOWUPS w65-r-last2): R matches a named argument to a formal before `...` exactly or by PREFIX,
# in the generic first, so a method keyword `mode` or `m` given to fit(est, X, y, mode = ...) took a first formal
# `model` and the model went into `...` (set_params' cpc1-0009 failure). Every generic of the package that takes `...`,
# and its mojolearn_model method, takes `.model` first. Fail-proof: rename one generic's first formal back to `model`.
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
  expect_error(fit(standard_scaler(), smoke_scaler_x(), mode = "zero"), "unexpected keyword argument 'mode'",
               fixed = TRUE)
})
