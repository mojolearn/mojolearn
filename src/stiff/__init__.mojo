# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Stiff differential equations M y' = L y + f(t, y) of many unknowns (lane S11, 2027-01-01; docs/families/stiff.md): one state spread over
the column's threads, its linear systems solved by a sparse factorization or without a matrix. integrate.solve_ivp's `linear`,
`mass`, `linear_solver`, `preconditioner`, `M` and `fun_implicit`, and the methods 'ARK324L2SA', 'ExponentialEuler' and 'ETDRK4'."""
