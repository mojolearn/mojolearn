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
