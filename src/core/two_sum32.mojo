# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Knuth's TwoSum in float32 with every RESULT flushed: the rounding error of one addition, the one body of the families
whose pinned addition is `ftz(a + b)` (nlme/arith.mojo's compensated sums, xtrees/tree_import_units.mojo's float-float
margin). A leaf: checks/numerics.mojo alone, no state (lane w1078, 2026-12-28).

Two bodies elsewhere are other arithmetics and keep their own statements: x_decomp's (x_decomp/ops.mojo `fa` / `fs`)
flush the OPERANDS too, and x_decomp/qfix.mojo flushes nothing."""
from checks.numerics import ftz


@always_inline
def two_sum_err(a: Float32, b: Float32, s: Float32) -> Float32:
    """The rounding error of s = ftz(a + b): (a + b) - s exactly while nothing is subnormal."""
    var bb = ftz(s - a)
    return ftz(ftz(a - ftz(s - bb)) + ftz(b - bb))
