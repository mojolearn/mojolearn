# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# What R CMD check runs of this package's tests (the forms tests, stub_forms.R and stub_forms_typed.R, need the
# stand-in library tools/ops/adapter_forms.sh builds and are left out of the source tarball by .Rbuildignore). The
# package loads with or without the Mojolearn library; without it every model function stops with the one sentence
# saying how to install it. With it, one fit and one predict (R CMD check holds the library to two threads).
library(mojolearn)

stopifnot(is.logical(mojolearn_available()), length(mojolearn_available()) == 1L)
info <- mojolearn_library()
stopifnot(identical(info$available, mojolearn_available()))

if (mojolearn_available()) {
  X <- matrix(c(0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10), ncol = 2, byrow = TRUE)
  model <- fit(k_means(n_clusters = 2, random_state = 0), X)
  labels <- predict(model, X)
  stopifnot(length(labels) == 6L, length(unique(labels)) == 2L)
} else {
  # every call refuses with the reason mojolearn_library() gives, never crashes
  refused <- tryCatch({
    k_means()
    FALSE
  }, error = function(e) identical(conditionMessage(e), info$reason))
  stopifnot(refused)
}
