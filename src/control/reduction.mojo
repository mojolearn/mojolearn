# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATES A SYSTEM'S INPUTS REACH (lane w1314), for control.minreal: `reached_basis`, orthonormal columns that span
[B, A B, A^2 B, ..], by the STAIRCASE: the directions of B, then, step after step, those of A times the last ones that the columns so far do not
hold. How many directions a step adds is the count of singular values above a part `tol` of the size of the matrix the step comes from (linalg.svd,
whose columns are the directions). A rank is decided on orthonormal columns and never on powers of A, and the system need not be stable, which the
balanced form asks.

WHAT COMES HOME: a step's singular values, a number an input at most: they say how many columns there are. The matrices stay where they lie. SERIAL BY
NATURE in the steps, at most one a state; what a step does is matrix products and one decomposition. No state."""
from control.linear_run import LinearRun
from core.library_call import LibraryCall
from core.member_schema_types import SCHEMA_VALUE_BOOL, SchemaValue

comptime REACHED_ALL = -1   # every state: the system keeps its own coordinates
comptime REACHED_NONE = -2


def reached_basis(mut run: LinearRun, a: Int, b: Int, tol: Float64) raises -> Int:
    """The basis (n, r) of what the inputs b (n, m) of dx/dt = a x + b u reach, or REACHED_ALL, or REACHED_NONE."""
    var n = run.kit.r(a)
    var basis = -1
    var have = 0
    var part = b
    var size = Float64(run.kit.onenorm(b))
    var of_a = -1.0  # (asked where a second step is made)
    var svd = -1  # linalg.svd, found at the first step
    while size > 0.0:  # driver-loop: over the staircase's steps, each from the one before
        if basis >= 0:
            for _ in range(2):  # small-loop(once, and once more for what rounding left)
                part = run.less(part, run.times(basis, run.times(basis, part, ta=True)))
        var call = LibraryCall(String("linalg.svd"))
        run.lend(call, String("a"), part, [n, run.kit.c(part)])
        call.setting(String("full_matrices"), SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
        if svd < 0:
            svd = call.found()
        var handle = run.ran_of(call, svd)
        var count = min(n, run.kit.c(part))
        var directions = run.answer(handle, String("U"), n, count)
        var values = run.kit.ptr(run.answer(handle, String("S"), 1, count))
        var own = 0
        while own < min(count, n - have) and Float64(values[unsafe_offset=own]) > tol * size:  # small-loop(the step's singular values)
            own += 1
        if own == 0:
            break
        var added = run.kit.take_cols(directions, 0, own)
        basis = added if basis < 0 else run.beside(basis, added)
        have += own
        if have == n:
            return REACHED_ALL
        part = run.times(a, added)
        if of_a < 0.0:
            of_a = Float64(run.kit.onenorm(a))
        size = of_a
    return basis if have > 0 else REACHED_NONE
