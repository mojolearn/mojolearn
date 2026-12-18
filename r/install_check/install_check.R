# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# The R install check (tools/ops/install_checks.sh): run with the package INSTALLED into a fresh library from its
# source tarball (`R CMD build`, checked with `R CMD check --as-cran`, then `R CMD INSTALL --library=...`), with no
# MOJOLEARN_* variable. The package loads without the library; this program installs it as a user does,
# install_mojolearn(from = MOJOLEARN_INSTALL_FROM) (the release's archives; the sha256 checked against the package's
# record) into the fresh user data directory R_USER_DATA_DIR names, and checks it was loaded from there. Then one small
# fit and predict over the real library, the same fit in every language's install check: KMeans with 2 clusters and
# seed 0 over the 6 rows below. It prints what the library says it is (runtime_report: its version, vendor and schema
# hash), the column it runs on and the predicted rows; exit 1 on an error or when the prediction is not one label per
# row.
status <- tryCatch({
  library(mojolearn)
  from <- Sys.getenv("MOJOLEARN_INSTALL_FROM")
  if (nzchar(from)) {
    if (mojolearn_available()) stop("the library was loaded before install_mojolearn(): ", mojolearn_library()$directory)
    install_mojolearn(from = from, ask = FALSE)
    where <- mojolearn_library()
    if (!isTRUE(where$available) || !identical(where$found_by, "install_mojolearn()")) {
      stop("install_mojolearn() did not load the library: ", where$reason)
    }
    cat("INSTALL_CHECK library ", where$directory, " (", where$library, ")\n", sep = "")
  }
  X <- matrix(c(0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10), ncol = 2, byrow = TRUE)  # 6 rows, 2 features
  model <- k_means(n_clusters = 2, random_state = 0)
  model <- fit(model, X)
  labels <- predict(model, X)
  report <- runtime_report()
  # the package answers the JSON text as it is, or parsed when jsonlite is installed (R/model.R .ml_text_value): the
  # report line names the version, vendor and schema hash in JSON form either way (the hash without exponent)
  text <- if (is.character(report)) {
    paste(report, collapse = "")
  } else if (is.list(report)) {
    sprintf('{"version": "%s", "vendor": "%s", "schema_hash": %s}', as.character(report$version),
            as.character(report$vendor), format(report$schema_hash, scientific = FALSE, digits = 22))
  } else {
    stop("runtime_report's value is not its JSON text")
  }
  cat("INSTALL_CHECK report ", text, "\n", sep = "")
  cat("INSTALL_CHECK column ", paste(utils::capture.output(str(mojolearn_column())), collapse = " "), "\n", sep = "")
  cat("INSTALL_CHECK rows ", length(labels), "\n", sep = "")
  if (length(labels) == 6L) 0L else 1L
}, error = function(e) {
  cat("INSTALL_CHECK error: ", conditionMessage(e), "\n", sep = "")
  1L
})
quit(save = "no", status = status)
