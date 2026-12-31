# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Solve a small linear program and read which constraints are tight."""
import numpy as np
from mojolearn import optimize

cost = np.array([-1.0, -2.0])                                # minimize -x1 - 2 x2, that is, maximize x1 + 2 x2
limits = np.array([[1.0, 1.0], [1.0, 3.0]])                  # x1 + x2 <= 4 and x1 + 3 x2 <= 6, both x >= 0
bounds_above = np.array([4.0, 6.0])

result = optimize.linprog(cost, A_ub=limits, b_ub=bounds_above)

print("x", np.round(result.x, 6).tolist(), "value", round(float(result.fun), 6), "slack", np.round(result.slack, 6).tolist())
assert result.success
assert np.abs(np.asarray(result.x) - [3.0, 1.0]).max() < 1e-6
assert abs(result.fun + 5.0) < 1e-6
assert np.abs(result.slack).max() < 1e-6                     # both constraints are tight
