# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the clustering scores compute from a contingency table read back and from one row's two distances: one body for
the device's scores (metrics/impl/stats/detail/) and the CPU column's (metrics/host/; lane w1078, 2026-12-28, row B42).
Integers but for `sil_op`, whose stored words are flushed. A leaf without a device import, no state."""
from checks.numerics import ftz


def row_sums(c: List[Int32], k: Int) -> List[Int64]:
    """`raft::linalg::reduce<true, true>` (:139-140): `a[i] = sum_j C[i][j]`.
    Integers, widened."""
    var a = List[Int64]()
    for i in range(k):
        var s = Int64(0)
        for j in range(k):
            s += Int64(c[i * k + j])
        a.append(s)
    return a^


def col_sums(c: List[Int32], k: Int) -> List[Int64]:
    """`raft::linalg::reduce<true, false>` (:143-144): `b[j] = sum_i C[i][j]`."""
    var b = List[Int64]()
    for j in range(k):
        var s = Int64(0)
        for i in range(k):
            s += Int64(c[i * k + j])
        b.append(s)
    return b^


@always_inline
def n_c_two(v: Int64) -> Int64:
    """`nCTwo` (adjusted_rand_index.cuh :43-49)."""
    if v % 2 != 0:
        return ((v - 1) >> 1) * v
    return (v >> 1) * (v - 1)


@always_inline
def sil_op(a: Float32, b: Float32) -> Float32:
    """`SilOp<DataT>::operator()(a, b)` (:156-169), plus DEVIATION 656's
    NaN -> +0.0 on the finished quotient. The tie branch is taken BEFORE
    any division, so `0 / 0` is never computed (IDENTITY_PATHS row 39)."""
    if (a == Float32(0.0) and b == Float32(0.0)) or a == b:
        return Float32(0.0)
    elif a == Float32(-1.0):
        return Float32(0.0)
    var s: Float32
    if a > b:
        s = ftz(ftz(b - a) / a)
    else:
        s = ftz(ftz(b - a) / b)
    # DEVIATION 656: `-inf / inf` (a = +inf from an overflow-scale
    # coordinate difference) is the one NaN a finite X reaches; sklearn's
    # `nan_to_num` makes it 0.
    if s != s:
        return Float32(0.0)
    return s
