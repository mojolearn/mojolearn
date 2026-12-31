# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Solve a small linear program and read which constraints are tight.
using Mojolearn

cost = [-1.0, -2.0]                            # minimize -x1 - 2 x2, that is, maximize x1 + 2 x2
limits = [1.0 1.0; 1.0 3.0]                    # x1 + x2 <= 4 and x1 + 3 x2 <= 6, both x >= 0
bounds_above = [4.0, 6.0]

result = Mojolearn.Optimize.linprog(cost; A_ub = limits, b_ub = bounds_above)

println("x ", result.x, " value ", result.fun, " slack ", result.slack)
@assert maximum(abs.(result.x .- [3, 1])) < 1e-6
@assert abs(first(result.fun) + 5) < 1e-6
@assert maximum(abs.(result.slack)) < 1e-6     # both constraints are tight
