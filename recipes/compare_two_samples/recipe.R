# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Test whether samples differ: Welch's t test, the Mann-Whitney U test and an analysis of variance.
library(mojolearn)

treated <- c(8, 9, 10, 11, 12)
control <- c(1, 2, 3, 4, 5)

welch <- stats$ttest_ind(treated, control, equal_var = FALSE)   # stats: the package's module of tests
ranks <- stats$mannwhitneyu(treated, control)
groups <- stats$f_oneway(list(c(1, 2, 3), c(4, 5, 6)))

cat("Welch t", welch$statistic, "p", welch$pvalue, "Mann-Whitney U", ranks$statistic, "p", ranks$pvalue,
    "F", groups$statistic, "\n")
# by hand: the means differ by 7 and the error of that is 1; all 25 pairs favour the treated; F is 13.5
stopifnot(abs(welch$statistic - 7) < 1e-4, welch$pvalue < 0.001,
          abs(ranks$statistic - 25) < 1e-9, ranks$pvalue < 0.01,
          abs(groups$statistic - 13.5) < 1e-4)
