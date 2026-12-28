# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython's math.fsum over a list of finite float64 values, the one body of the metric epilogue's sums
(x_metrics/epilogue.mojo, which imports it back under its name) and of t-SNE's start (x_ann/tsne_init.mojo, twice a fit).
A leaf of the floor, so neither family reads the other's files: no import, no state. Moved here unchanged from
x_metrics/epilogue.mojo (audit w1029a)."""


@no_inline
def fsum(vals: List[Float64]) -> Float64:
    """CPython's math.fsum over finite values (and the module's `_fsum`
    wrapper: a zero sum is +0.0)."""
    var p = List[Float64]()
    for k in range(len(vals)):
        var x = vals[k]
        var i = 0
        for j in range(len(p)):
            var y = p[j]
            if abs(x) < abs(y):
                var t = x
                x = y
                y = t
            var hi = x + y
            var yr = hi - x
            var lo = y - yr
            if lo != 0.0:
                p[i] = lo
                i += 1
            x = hi
        while len(p) > i:
            _ = p.pop()
        if x != 0.0:
            p.append(x)
    var n = len(p)
    var hi: Float64 = 0.0
    var lo: Float64 = 0.0
    if n > 0:
        n -= 1
        hi = p[n]
        while n > 0:
            var x = hi
            n -= 1
            var y = p[n]
            hi = x + y
            var yr = hi - x
            lo = y - yr
            if lo != 0.0:
                break
        if n > 0 and ((lo < 0.0 and p[n - 1] < 0.0) or (lo > 0.0 and p[n - 1] > 0.0)):
            var y = lo * 2.0
            var x = hi + y
            var yr = x - hi
            if y == yr:
                hi = x
    if hi == 0.0:
        return 0.0
    return hi
