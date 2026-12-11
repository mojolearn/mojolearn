library(testthat)
library(mojolearn)
# every test file runs and reports, however many fail (lane r8-jrlo, round 8: testthat's default of 10 failures ended
# the run after test-conformance.R, so the 17 files after it were never run)
Sys.setenv(TESTTHAT_MAX_FAILS = Inf)
test_check("mojolearn")
