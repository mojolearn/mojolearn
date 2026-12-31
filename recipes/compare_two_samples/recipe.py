# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Test whether samples differ: Welch's t test, the Mann-Whitney U test and an analysis of variance."""
import numpy as np
from mojolearn import stats

rng = np.random.default_rng(0)
control = rng.normal(0.0, 1.0, 100)
treated = rng.normal(1.0, 1.0, 100)

welch = stats.ttest_ind(treated, control, equal_var=False)
ranks = stats.mannwhitneyu(treated, control)
groups = stats.f_oneway([1, 2, 3], [4, 5, 6])

print("Welch p", float(welch.pvalue), "Mann-Whitney p", float(ranks.pvalue), "F", float(groups.statistic))
assert welch.statistic > 0 and welch.pvalue < 0.001
assert ranks.pvalue < 0.001
# by hand: the group means 2 and 5 give 13.5 between the groups, over 1 within them
assert abs(groups.statistic - 13.5) < 1e-4
