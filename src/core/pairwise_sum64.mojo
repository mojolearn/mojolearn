# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NumPy's pairwise sum, the one body (lane w1078, 2026-12-28; row B15): core/hotpath_impl_rows.mojo's, moved here
unchanged so that metrics/metrics_fn_thresholds.mojo (consensus_score) reads it without that file. A leaf, no import, no
state."""


def np_pairwise_sum_f64(a: List[Float64], lo: Int, n: Int) -> Float64:
    """NumPy's float64 `add.reduce` over n contiguous values `a[lo : lo + n]` (numpy 2.5,
    `_core/src/umath/loops_utils.h.src` `DOUBLE_pairwise_sum`, entered with the identity 0.0 as the
    initial value: the -0.0 xfail of `_core/tests/test_ufunc.py` shows the identity is used): below 8
    values one ascending chain from -0.0; up to 128 eight running sums r[j] over the blocks of 8, combined
    ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), then the tail ascending; above 128 the halves at
    n / 2 rounded down to a multiple of 8, each summed the same way. Every square and quotient that
    scikit-learn sums along a CONTIGUOUS axis (np.std / np.mean over a row) is summed in this order; a
    sum along a strided axis (axis 0 of a C-order table) is the plain ascending chain instead."""
    if n < 8:
        var res = Float64(-0.0)
        for i in range(n):  # small-loop(numpy's chain below 8 values)
            res += a[lo + i]
        return res
    if n <= 128:
        var r0 = a[lo]
        var r1 = a[lo + 1]
        var r2 = a[lo + 2]
        var r3 = a[lo + 3]
        var r4 = a[lo + 4]
        var r5 = a[lo + 5]
        var r6 = a[lo + 6]
        var r7 = a[lo + 7]
        var i = 8
        while i < n - (n % 8):  # driver-loop: over blocks of eight values of one row
            r0 += a[lo + i]
            r1 += a[lo + i + 1]
            r2 += a[lo + i + 2]
            r3 += a[lo + i + 3]
            r4 += a[lo + i + 4]
            r5 += a[lo + i + 5]
            r6 += a[lo + i + 6]
            r7 += a[lo + i + 7]
            i += 8
        var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:  # driver-loop: over the last values (fewer than eight)
            res += a[lo + i]
            i += 1
        return res
    var n2 = n // 2
    n2 -= n2 % 8
    return np_pairwise_sum_f64(a, lo, n2) + np_pairwise_sum_f64(a, lo + n2, n - n2)
