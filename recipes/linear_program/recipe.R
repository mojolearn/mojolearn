# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Solve a small linear program and read which constraints are tight.
library(mojolearn)

cost <- c(-1, -2)                              # minimize -x1 - 2 x2, that is, maximize x1 + 2 x2
limits <- rbind(c(1, 1), c(1, 3))              # x1 + x2 <= 4 and x1 + 3 x2 <= 6, both x >= 0
bounds_above <- c(4, 6)

result <- optimize_fns$linprog(cost, A_ub = limits, b_ub = bounds_above)

cat("x", result$x, "value", result$fun, "slack", result$slack, "\n")
stopifnot(max(abs(result$x - c(3, 1))) < 1e-6,
          abs(result$fun + 5) < 1e-6,
          max(abs(result$slack)) < 1e-6)       # both constraints are tight
