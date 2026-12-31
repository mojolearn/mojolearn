# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Test whether samples differ: Welch's t test, the Mann-Whitney U test and an analysis of variance.
using Mojolearn
const Stats = Mojolearn.Stats

treated = [8.0, 9.0, 10.0, 11.0, 12.0]
control = [1.0, 2.0, 3.0, 4.0, 5.0]

welch = Stats.ttest_ind(treated, control; equal_var = false)
ranks = Stats.mannwhitneyu(treated, control)
groups = Stats.f_oneway([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

println("Welch ", welch.statistic, " p ", welch.pvalue, " Mann-Whitney U ", ranks.statistic, " p ", ranks.pvalue,
        " F ", groups.statistic)
# by hand: the means differ by 7 and the error of that is 1; all 25 pairs favour the treated; F is 13.5
@assert abs(first(welch.statistic) - 7) < 1e-4 && first(welch.pvalue) < 0.001
@assert abs(first(ranks.statistic) - 25) < 1e-9 && first(ranks.pvalue) < 0.01
@assert abs(first(groups.statistic) - 13.5) < 1e-4
