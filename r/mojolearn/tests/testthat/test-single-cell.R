# SPDX-License-Identifier: Apache-2.0
# The Bioconductor glue (R/single_cell.R): sce_run() and its namespaces. The plan itself (defaults, inputs, refusals,
# output slots) is the core's and is checked there; what is checked here is the container access only. The tests of
# the four deleted helpers (sce_normalize, sce_variable_genes, sce_reduce, sce_cluster; lane thin6-g2, 2026-12-09) went
# with them.

test_that("sce_run called without SingleCellExperiment says how to install it", {
  # (lane w51-adapters, job 0105: "could not find function local_mocked_bindings": the box's testthat is older than
  # 3.1.7. Where it has no mocking, the case runs as it is when SingleCellExperiment is truly absent, as on the box)
  if (exists("local_mocked_bindings", envir = asNamespace("testthat"), inherits = FALSE)) {
    testthat::local_mocked_bindings(.sce_has = function(pkg) FALSE)
  } else if (requireNamespace("SingleCellExperiment", quietly = TRUE)) {
    skip("SingleCellExperiment is installed and this testthat (< 3.1.7) cannot mock its absence")
  }
  expect_error(sce_run(NULL, "pp.pca"), "BiocManager::install(\"SingleCellExperiment\")", fixed = TRUE)
  expect_error(sce_pp$pca(NULL), "BiocManager::install(\"SingleCellExperiment\")", fixed = TRUE)
})

test_that("sce_run refuses a value that is not a SingleCellExperiment, naming the conversion", {
  skip_if_not_installed("SingleCellExperiment")
  se <- SummarizedExperiment::SummarizedExperiment(assays = list(counts = matrix(1, 2, 3)))
  expect_error(sce_run(se, "pp.pca"), "as(x, \"SingleCellExperiment\")", fixed = TRUE)
})
