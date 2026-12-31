# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Solve Poisson's equation, laplacian(u) = f, on a periodic square and compare with the exact answer.
library(mojolearn)

side <- 32
at <- 2 * pi * (0:(side - 1)) / side
exact <- outer(at, at, function(x, y) sin(x) * cos(2 * y))
source_term <- -5 * exact                      # the laplacian of the exact answer: -(1 + 4) u

u <- pde$spectral_poisson(source_term, length = 2 * pi)
largest <- max(abs(u - exact))

cat("largest error", largest, "\n")
stopifnot(identical(dim(u), dim(exact)),
          largest < 1e-4)
