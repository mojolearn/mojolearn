# SPDX-License-Identifier: Apache-2.0
# Replays the member cases (the M records of src/capi/tests/conformance.cases; lane mrun-g2): each case made, called,
# read and compared through the package's public functions by helper-member_cases.R's interpreter (the reference:
# src/capi/tests/member_cases_run.h). A failing case names its lane, its name and the call; a case of another column
# is not replayed (counted); a case or a word R cannot run is SKIPPED with its reason, never passed.

if (!is.null(mlc_file)) {
  mc_counts <- new.env()
  mc_counts$replayed <- 0L
  mc_counts$other <- 0L
  mc_counts$skipped <- 0L
  mc_counts$notes <- 0L  # (dtype expectations checked by R type family, helper-member_cases.R mc_expect)
  for (r in mlc_file$records$M) local({
    r <- r
    test_that(sprintf("member case %s.%s", if (is.list(r)) r$lane else "?", if (is.list(r)) r$name else "?"), {
      expect_true(is.list(r) && !is.null(names(r)), info = "member cases: an M record is not an object")
      if (!(is.list(r) && !is.null(names(r)))) return(invisible(NULL))
      # replayed at the repository root, as the C runner (a case's {case_dir} and repository paths are relative to it)
      if (!is.null(mlc_root)) {
        owd <- setwd(mlc_root)
        on.exit(setwd(owd), add = TRUE)
      }
      out <- mc_run_case(r)
      c <- out$case
      if (identical(out$how, "column")) {
        mc_counts$other <- mc_counts$other + 1L
        skip(sprintf("member case %s.%s: of another column (%s)", c$lane, c$name, r$column))
      }
      if (!identical(out$how, "replayed")) {
        mc_counts$skipped <- mc_counts$skipped + 1L
        skip(sprintf("SKIPPED member case %s.%s: %s", c$lane, c$name, out$how))
      }
      mc_counts$replayed <- mc_counts$replayed + 1L
      mc_counts$notes <- mc_counts$notes + length(c$notes)
      # (the one comparable unit, helper-conformance_cases.R: this case replayed, failed when it holds a failure)
      id <- sprintf("M %s.%s", c$lane, c$name)
      assign(id, TRUE, envir = mlc_conf$ids)
      if (length(c$fails) > 0L) assign(id, TRUE, envir = mlc_conf$bad)
      expect(length(c$fails) == 0L, paste(c$fails, collapse = "\n"))
      # a word R cannot tell apart, the case's other checks run: the case is reported SKIPPED with the words
      if (length(c$word_skips) > 0L) skip(paste(c("SKIPPED words:", c$word_skips), collapse = "\n  "))
    })
  })
  test_that("member cases: the count", {
    cat(sprintf("member cases: %d replayed, %d of another column, %d skipped; %d dtype expectations checked by R type family\n",
                mc_counts$replayed, mc_counts$other, mc_counts$skipped, mc_counts$notes))
    expect_identical(mc_counts$replayed + mc_counts$other + mc_counts$skipped, length(mlc_file$records$M))
  })
}
