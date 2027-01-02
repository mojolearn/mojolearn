# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A right side that is not finite is refused in words by the Krylov solvers themselves (spectral/krylov.mojo `bring_in_range`), where
gmres took x = 0 for the answer of an infinite one.

Why here and not in verify: every public call checks its arrays before a solver sees them (sparse.linalg's entry, fem's), and an implicit
step of integrate.solve_ivp takes the refusal for a failed step, so no public call shows these words.

  REFUSED  gmres, minres, cg and bicgstab on 2 I, b with an infinity, with a NaN, and with both.
  ANSWERED the same solvers on b = (1, 0): x = (1/2, 0), to the bit (one step of powers of two).

Fault arm (tools/identity_lanes/native_faults.checks): spectral/sabotage/w1472a_infinite_right_side_taken.patch; REFUSED fails.
Cost: twelve solves of two unknowns that end at their start, four of one step. Serial: a handful of operations each."""
from std.math import inf, nan
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from spectral.host.krylov_host import KrylovHostOps
from spectral.krylov import (
    KB_X, KrylovAsk, KrylovCsr, KrylovMatrices, KrylovWords, PRE_NONE, gmres_sizes, gmres_solve, minres_sizes, minres_solve,
)
from spectral.krylov_short import SHORT_BICGSTAB, SHORT_CG, short_sizes, short_solve

comptime METHODS = 4  # gmres, minres, cg, bicgstab


def _solved(method: Int, mut b: List[Float32]) raises -> List[Float32]:
    """x of 2 I x = b."""
    var offsets: List[Int32] = [0, 1, 2]
    var columns: List[Int32] = [0, 1]
    var values: List[Float32] = [2.0, 2.0]
    var a = KrylovCsr(2, 2, 2, Int(offsets.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()))
    var sizes: List[Int]
    if method == 0:
        sizes = gmres_sizes(2, 2, PRE_NONE)
    elif method == 1:
        sizes = minres_sizes(2, PRE_NONE)
    else:
        sizes = short_sizes(SHORT_CG if method == 2 else SHORT_BICGSTAB, 2, PRE_NONE)
    var ops = KrylovHostOps(KrylovMatrices.of(a), sizes)
    var ask = KrylovAsk(KrylovWords(Int(b.unsafe_ptr())), KrylovWords(0), Float32(1e-5), Float32(0), Float32(0), Float32(0), Float32(0), Float32(0),
                        10, 2, PRE_NONE, False, False, 0, False, False, False, False)
    var info = 0
    if method == 0:
        info = gmres_solve(ops, 2, ask)
    elif method == 1:
        info = minres_solve(ops, 2, ask)
    elif method == 2:
        info = short_solve[SHORT_CG](ops, 2, ask)
    else:
        info = short_solve[SHORT_BICGSTAB](ops, 2, ask)
    require(info == 0, "method " + String(method) + ": info " + String(info))
    var x = List[Float32](length=2, fill=Float32(0))
    ops.fetch(KB_X, 2, Int(x.unsafe_ptr()))
    # read and written through their addresses above: alive to here
    _ = len(x)
    _ = len(b)
    _ = len(offsets)
    _ = len(columns)
    _ = len(values)
    return x^


def test_a_right_side_that_is_not_finite_is_refused() raises:
    var infinite = inf[DType.float32]()
    var none = nan[DType.float32]()
    for method in range(METHODS):
        for which in range(3):
            var b: List[Float32] = [1.0, 1.0]
            if which != 1:
                b[0] = infinite
            if which != 0:
                b[1] = none
            var said = String("")
            try:
                _ = _solved(method, b)
            except problem:
                said = String(problem)
            require("b must not contain infs or NaNs" in said,
                    "method " + String(method) + ", right side " + String(which) + ": '" + said + "'")


def test_a_finite_one_is_answered() raises:
    for method in range(METHODS):
        var b: List[Float32] = [1.0, 0.0]
        var x = _solved(method, b)
        require(x[0] == Float32(0.5) and x[1] == Float32(0), "method " + String(method) + ": " + String(x[0]) + ", " + String(x[1]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
