# lane fix-julia-r (2026-12-10): attaching the package masks no function of R's attached packages. Round 5 stopped at
# `Error in UseMethod("eval"): no applicable method for 'eval' applied to an object of class "{"`: the generated
# generic `eval` (BatchNorm2d's eval) masked base::eval, and base::local's `eval(quote(expr), envir)` reached it; 41
# other exports (Session's abs / max / names ..., the Sum kernel's `sum`, the function `solve`) masked base, stats,
# utils, graphics and grDevices the same way. tools/ops/adapter_templates/r_template.py R_BASE_NAMES renames them
# (name + "_model", a top-level function + "_"); a new one fails here, naming itself.

test_that("no export of the package masks a function of base, stats, utils, graphics, grDevices or methods", {
  exports <- getNamespaceExports("mojolearn")
  masking <- character(0)
  for (pkg in c("base", "stats", "utils", "graphics", "grDevices", "methods")) {  # driver-loop: over six packages
    ns <- asNamespace(pkg)
    theirs <- if (pkg == "base") ls(ns, all.names = TRUE) else getNamespaceExports(pkg)
    hit <- intersect(exports, theirs)
    hit <- hit[vapply(hit, function(n) is.function(get(n, envir = ns)), logical(1))]
    if (length(hit)) masking <- c(masking, paste0(pkg, "::", hit))
  }
  expect_identical(sort(masking), character(0))
})

test_that("base R's eval, names, sum and local work with the package attached", {
  expect_identical(local({ a <- 2; a + 1 }), 3)
  expect_identical(names(list(a = 1, b = 2)), c("a", "b"))
  expect_identical(sum(1:3), 6L)
  expect_identical(eval(quote(1 + 1)), 2)
})
