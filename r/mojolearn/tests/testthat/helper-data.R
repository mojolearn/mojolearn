# SPDX-License-Identifier: Apache-2.0
# The fixtures of the Mojo smoke test core/tests/core_member_smoke.mojo, built
# the same way (0-based i, j there; R indexes from 1).

smoke_scaler_x <- function() {
  n <- 8L; d <- 3L
  x <- matrix(0, n, d)
  for (i in 0:(n - 1L)) {
    x[i + 1L, 1L] <- i * 0.5
    x[i + 1L, 2L] <- ((i * 3L) %% 5L) - 2
    x[i + 1L, 3L] <- 10 + (i %% 2L) * 4
  }
  x
}

smoke_kmeans_x <- function() {
  group <- 6L; d <- 3L
  x <- matrix(0, 2L * group, d)
  for (g in 0:1) for (i in 0:(group - 1L)) for (j in 0:(d - 1L)) {
    x[g * group + i + 1L, j + 1L] <- g * 10 + (((i + j) %% 3L) - 1) * 0.25
  }
  x
}

# The smoke test's oracle: (x - mean) / population std, in double.
scaler_oracle <- function(x) {
  apply(x, 2L, function(col) {
    m <- mean(col)
    (col - m) / sqrt(mean((col - m)^2))
  })
}
