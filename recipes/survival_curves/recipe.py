# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Estimate a survival curve with censored subjects, and test whether two groups survive differently."""
import numpy as np
import mojolearn as ml

durations = [5, 6, 6, 2, 4, 4]
events = [1, 0, 0, 1, 1, 1]                                  # 0: left the study before the event
curve = ml.KaplanMeierFitter().fit(durations, events)
survival = np.asarray(curve.survival_function_at_times([3, 5]))

test = ml.logrank_test([6, 7, 10, 15, 19, 25], [1, 3, 4, 5, 8, 9])

print("survival at 3 and 5", np.round(survival, 4).tolist(), "log-rank p", round(float(test.p_value), 4))
# by hand: 5/6 after the event at 2; times 3/5 at 4 (two of five), times 2/3 at 5 (one of three)
assert np.abs(survival - [5 / 6, 1 / 3]).max() < 1e-6
assert test.p_value < 0.05
