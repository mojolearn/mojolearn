# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Check that a fit repeats to the bit: twice here, and from a saved file.
library(mojolearn)

X <- outer(0:299, c(21, 35, 49, 63), function(i, step) (i * step) %% 101) / 101
y <- X[, 1] + 2 * X[, 2] * X[, 3]

fitted_model <- function() {
  fit(gradient_boosting(iterations = 20, learning_rate = 0.2, depth = 3), X, y)
}
first <- fitted_model()
second <- fitted_model()
expected <- predict(first, X)
path <- tempfile(fileext = ".model")
save_model(first, path)
loaded <- load_model(path, "GradientBoosting")
unlink(path)

cat("ran on", mojolearn_column()$vendor, "fitted digest", fitted_digest(first), "\n")   # compare between machines
stopifnot(identical(fitted_digest(first), fitted_digest(second)),
          identical(expected, predict(second, X)),
          identical(expected, predict(loaded, X)))
