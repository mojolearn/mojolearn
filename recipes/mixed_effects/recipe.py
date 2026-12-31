# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fit a linear mixed model: one slope for everyone and an intercept of its own for each group."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
groups = np.repeat(np.arange(30), 8)
own_level = rng.standard_normal(30)[groups]                  # the groups' levels, variance 1
x = rng.standard_normal(240)
y = 1.0 + 2.0 * x + own_level + 0.3 * rng.standard_normal(240)
design = np.column_stack([np.ones(240), x])

result = ml.mixedmodels.MixedLM(y, design, groups).fit(reml=True)
slope, slope_error = float(result.fe_params[1]), float(result.bse_fe[1])
between = float(np.asarray(result.cov_re).ravel()[0])

print("slope", round(slope, 3), "+/-", round(slope_error, 3), "group variance", round(between, 3),
      "residual variance", round(float(result.scale), 3))
assert abs(slope - 2.0) < 0.1
assert 0.3 < between < 2.2                                   # 1, estimated from 30 groups
assert 0.06 < result.scale < 0.13                            # 0.3 squared is 0.09
