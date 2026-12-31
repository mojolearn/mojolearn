# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT minimize ASKS OF A START before it solves (lane w1332, 2026-12-31): whether it meets the linear inequalities that a
LinearConstraint's keep_feasible holds (SLSQP refuses one that does not, in SciPy's words), and whether it lies outside the
bounds (Nelder-Mead's and Powell's notice). One body: the host reads its own starts with it, and a start on the device is read
there, a start a unit (optimize/rules_fn_run.mojo `starts_broken`). A leaf: it imports the numerics and the words of a run."""
from checks.numerics import _nd_add, _nd_mul
from optimize.linalg_body import PF, PI

#: the ints of a run: the variables of a start, the first word of the starts, the rows and their first word, the first word of
#: the bounds (lower then upper), or -1 where none is asked
comptime ST_N = 0
comptime ST_X0 = 1
comptime ST_ROWS = 2
comptime ST_ROWS_AT = 3
comptime ST_BOUNDS_AT = 4
comptime ST_LEN = 5
#: the answer, bits: a row is not met; a variable is outside its bounds
comptime START_ROW_BROKEN = 1
comptime START_OUTSIDE = 2


@always_inline
def start_broken(x: PF, n: Int, given: PF, rows: Int, rows_at: Int, bounds_at: Int) -> Int:
    """START_* of the start x (n words): `given` holds the rows [a | b] of a x >= b from `rows_at` on, n + 1 words each, and the
    bounds from `bounds_at` on. A sum that is a NaN meets no row; a NaN lies in no bound's way."""
    var broken = 0
    for i in range(rows):
        var row = given.unsafe_offset(rows_at + i * (n + 1))
        var value = Float32(0)
        for j in range(n):
            value = _nd_add(value, _nd_mul(row[unsafe_offset=j], x[unsafe_offset=j]))
        if not (value >= row[unsafe_offset=n]):
            broken = START_ROW_BROKEN
    if bounds_at >= 0:
        var outside = False
        for j in range(n):
            var v = x[unsafe_offset=j]
            if v < given[unsafe_offset=bounds_at + j] or v > given[unsafe_offset=bounds_at + n + j]:
                outside = True
        if outside:
            broken |= START_OUTSIDE
    return broken


@always_inline
def start_test_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t's START_* bits, one word of `s`."""
    var n = Int(q[unsafe_offset=ST_N])
    var x = a.unsafe_offset(Int(q[unsafe_offset=ST_X0]) + t * n)
    var broken = start_broken(x, n, a, Int(q[unsafe_offset=ST_ROWS]), Int(q[unsafe_offset=ST_ROWS_AT]),
                              Int(q[unsafe_offset=ST_BOUNDS_AT]))
    s[unsafe_offset=t] = Float32(broken)
