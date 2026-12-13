# SPDX-License-Identifier: Apache-2.0
# THE ONE COMPARABLE UNIT (wave50-cross.md T1 / C2; tools/ops/adapter_tests_job.sh sums it into the adapter's summary
# line): `CONFORMANCE replayed R failed F` for this R process, printed once, last (testthat runs the files in order;
# the sets are filled by test-conformance.R, test-function-conformance.R and test-member-cases.R, helper
# `mlc_conf`). Printed on success and on failure alike.

test_that("CONFORMANCE: the shared cases this process replayed, and how many failed", {
  replayed <- length(ls(mlc_conf$ids, all.names = TRUE))
  failed <- length(ls(mlc_conf$bad, all.names = TRUE))
  cat(sprintf("\nCONFORMANCE replayed %d failed %d\n", replayed, failed))
  expect_true(failed <= replayed)
})
