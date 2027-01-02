# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEIGHTS OF FINITE DIFFERENCES AT ANY PLACES, B. Fornberg's recurrence ("Generation of finite difference formulas on arbitrarily
spaced grids", Math. Comp. 51, 1988, 699-706): the one body, a leaf, which the derivative of samples (sindy/cells.mojo `_band`) and the
stencils of a grid (mol/stencils.mojo) call. Table row i holds the weights of place i in the derivatives of order 0 .. m at 0 of the
polynomial through all the places. float64 words in one fixed order. No allocation, no state."""
from core.d64_words import D64_ONE, D64_ZERO, ddiv, dfrom_int, dmul, dneg, dsub

comptime _PW = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def fornberg_weights(x: _PW, c: _PW, size: Int, m: Int):
    """The `size` places x, no two of them equal, give the table c of size (m + 1) words."""
    for k in range(size * (m + 1)):  # the recurrence's table, a row a place
        c[unsafe_offset=k] = D64_ZERO
    c[unsafe_offset=0] = D64_ONE
    var c1 = D64_ONE
    var c4 = x[unsafe_offset=0]
    for i in range(1, size):  # one more place
        var most = min(i, m)
        var c2 = D64_ONE
        var c5 = c4
        c4 = x[unsafe_offset=i]
        for j in range(i):  # the places before
            var c3 = dsub(x[unsafe_offset=i], x[unsafe_offset=j])
            c2 = dmul(c2, c3)
            if j == i - 1:
                for back in range(most):  # the orders, the highest first
                    var k = most - back
                    var part = dsub(dmul(dfrom_int(k), c[unsafe_offset=(i - 1) * (m + 1) + k - 1]), dmul(c5, c[unsafe_offset=(i - 1) * (m + 1) + k]))
                    c[unsafe_offset=i * (m + 1) + k] = ddiv(dmul(c1, part), c2)
                c[unsafe_offset=i * (m + 1)] = dneg(ddiv(dmul(c1, dmul(c5, c[unsafe_offset=(i - 1) * (m + 1)])), c2))
            for back in range(most):  # the orders, the highest first
                var k = most - back
                var at = j * (m + 1) + k
                c[unsafe_offset=at] = ddiv(dsub(dmul(c4, c[unsafe_offset=at]), dmul(dfrom_int(k), c[unsafe_offset=at - 1])), c3)
            c[unsafe_offset=j * (m + 1)] = ddiv(dmul(c4, c[unsafe_offset=j * (m + 1)]), c3)
        c1 = c2
