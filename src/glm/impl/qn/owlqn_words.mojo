# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""OWL-QN's two operators, one body for the linear solver's device kernels (glm/impl/qn/qn_util.mojo) and its CPU
column (glm/host/qn_oracle.mojo). WHICH ORTHANT the iterate is in and therefore how many entries of the solution are
exactly zero (the sparsity pattern an l1 fit is asked for) is decided here: every operand is flushed before it is
compared. The linear family's own words: they are not in core/lbfgs_words.mojo, which ARIMA's units read too (audit
w1029a: an edit here moves no other family's key). A leaf: no device import, no state."""
from checks.numerics import ftz


@always_inline
def project_orth(x: Float32, y: Float32) -> Float32:
    """`project_orth(x, y)`, `qn_util.cuh:131-134`: `x * y <= 0 ? 0 : x`.

    Note `<=`, so a product of exactly zero projects to zero, and note that
    a NaN product fails the test and returns `x` unchanged, which is theirs.
    """
    return Float32(0.0) if ftz(x * y) <= Float32(0.0) else x


@always_inline
def get_pseudo_grad(x: Float32, dlossx: Float32, c: Float32) -> Float32:
    """`get_pseudo_grad(x, dlossx, C)`, `qn_util.cuh:236-245`.

        if (x != 0) return dlossx + sgn(x) * C;
        dplus = dlossx + C; dmins = dlossx - C;
        if (dmins > 0) return dmins;
        if (dplus < 0) return dplus;
        return 0;

    `raft::sgn` returns an **int** (`raft/core/math.hpp:706-710`,
    `(T(0) < val) - (val < T(0))`), so `sgn(x) * C` is an exact +C or -C and
    the add is one rounding. It is written that way here rather than as a
    copysign because `sgn` of a NaN is 0 on their side, which makes the
    first branch `dlossx + 0`, and a copysign would not.
    """
    if x != Float32(0.0):
        var sgn = (
            Float32(1.0) if Float32(0.0) < x
            else (Float32(-1.0) if x < Float32(0.0) else Float32(0.0))
        )
        return ftz(dlossx + ftz(sgn * c))
    var dplus = ftz(dlossx + c)
    var dmins = ftz(dlossx - c)
    if dmins > Float32(0.0):
        return dmins
    if dplus < Float32(0.0):
        return dplus
    return Float32(0.0)
