# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE FLOAT64 MULTIPLE-TESTING CORRECTION of the tree (lane stats-kit-2, 2026-11-29): rank_genes_groups'
adjusted p-values, `false_discovery_control` and `multipletests` call `padjust_set` (one set of m p-values at a
time; the callers split their independent sets across the host cores).

The p-values are float64 (the tails of core/tails64.mojo, or the caller's own float64 p-values), so the adjusted
values are float64 as statsmodels', SciPy's and Scanpy's are; a float32 correction of a float32 p-value lost every
value below about 1e-45. It runs on the host as the final small step of the test: a sort of the m values and one
pass, O(m log m) per set, after the statistics' program.

statsmodels 0.14 `stats/multitest.py` (`multipletests`, `fdrcorrection`), the forms on the sorted values p_(l),
l = 0 .. m - 1:
    bonferroni   min(1, p m)                                  (positionless)
    sidak        -expm1(m log1p(-p))                           (positionless)
    holm         running maximum of p_(l) (m - l), clipped to 1
    holm-sidak   running maximum of -expm1((m - l) log1p(-p_(l)))
    fdr_bh       running minimum from the top of p_(l) / ((l + 1) / m), clipped to 1
    fdr_by       the same with the factor ((l + 1) / m) / cm, cm = sum_{i <= m} 1 / i
(statsmodels' `ecdffactor` spelling, which Scanpy's fdr_bh call uses; SciPy's `false_discovery_control` writes
p * (m / i), the same value to rounding.) A tied run of p-values shares one corrected value (the value at the run's
last sorted position, which every form gives every member of the run), so the value of an input is found by value
in the sorted copy and no index travels with the sort. One fixed order (ascending words, a total order on the
non-negative float64 words), the same words on every host. No module state.
"""
from std.builtin.sort import sort
from std.memory import bitcast
from core.tails64 import log1p64, expm1_64

comptime ADJ_BONFERRONI = 0
comptime ADJ_SIDAK = 1
comptime ADJ_HOLM = 2
comptime ADJ_HOLM_SIDAK = 3
comptime ADJ_BH = 4
comptime ADJ_BY = 5

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]


def harmonic(m: Int) -> Float64:
    """sum over i = 1 .. m of 1 / i (Benjamini-Yekutieli's factor), smallest terms first, in float64."""
    var s = Float64(0)
    var i = m
    while i >= 1:  # driver-loop: over the test count, a parameter of the correction (sizes only)
        s += 1.0 / Float64(i)
        i -= 1
    return s


@always_inline
def _key(v: Float64) -> Int:
    """The sort key of a non-negative float64 (its bits: ascending keys are ascending values)."""
    return Int(bitcast[DType.int64](v))


@always_inline
def _sidak_term(p: Float64, k: Int) -> Float64:
    """1 - (1 - p)^k as -expm1(k log1p(-p)) (statsmodels' spelling), exact near p = 0."""
    return -expm1_64(Float64(k) * log1p64(-p))


def _step(sorted: List[Float64], method: Int, cm: Float64) -> List[Float64]:
    """The corrected value at each sorted position (the forms above)."""
    var m = len(sorted)
    var q = List[Float64](length=m, fill=0.0)
    var fm = Float64(m)
    if method == ADJ_BH or method == ADJ_BY:
        var running = 1.0
        var l = m - 1
        while l >= 0:  # small-loop(the set's sorted positions, from the top)
            var e = Float64(l + 1) / fm
            if method == ADJ_BY:
                e = e / cm
            var v = sorted[l] / e
            if v < running:
                running = v
            q[l] = running
            l -= 1
        return q^
    if method == ADJ_HOLM or method == ADJ_HOLM_SIDAK:
        var running = 0.0
        for l in range(m):  # small-loop(the set's sorted positions, from the bottom)
            var v: Float64
            if method == ADJ_HOLM:
                v = sorted[l] * Float64(m - l)
            else:
                v = _sidak_term(sorted[l], m - l)
            if v > running:
                running = v
            q[l] = running if running < 1.0 else 1.0
        return q^
    for l in range(m):  # small-loop(the set's positions: the positionless forms)
        if method == ADJ_BONFERRONI:
            var v = sorted[l] * fm
            q[l] = v if v < 1.0 else 1.0
        else:
            q[l] = _sidak_term(sorted[l], m)
    return q^


def padjust_sorted_step(sorted: List[Float64], method: Int, cm: Float64) -> List[Float64]:
    """The corrected value at each position of the ascending p-values `sorted` (`_step`; core/multitest64.mojo's
    entry, lane api-gaps-tab: multipletests' decisions are taken there on the same sorted values)."""
    return _step(sorted, method, cm)


def padjust_set(src: F64P, stride: Int, m: Int, method: Int, cm: Float64, dst: F64P, dstride: Int,
                is_sorted: Bool, returnsorted: Bool, sorted_src: F64P, sstride: Int):
    """Correct the m p-values src[i * stride] (each in [0, 1], admitted by the caller) into dst[i * dstride]: in
    the input's order, or in sorted order when `returnsorted` (then sorted_src[i * sstride], if sstride > 0,
    receives the sorted p-values, the ones multipletests' reject test reads). `is_sorted`: the input is taken as
    already ascending (statsmodels' `is_sorted`: the positions are the input's, no sort). `cm`: BY's factor."""
    var vals = List[Float64](capacity=m)
    for i in range(m):  # small-loop(the set's p-values: the gather, -0.0 read as +0.0)
        vals.append(src[i * stride] + 0.0)
    if method == ADJ_BONFERRONI or method == ADJ_SIDAK:
        # positionless: no sort needed unless the sorted order is asked
        if not returnsorted or is_sorted:
            var q = _step(vals, method, cm)
            for i in range(m):  # small-loop(the set's p-values: the scatter)
                dst[i * dstride] = q[i]
            if returnsorted and sstride > 0:
                for i in range(m):  # small-loop(the set's p-values)
                    sorted_src[i * sstride] = vals[i]
            return
    if is_sorted:
        var q = _step(vals, method, cm)
        for i in range(m):  # small-loop(the set's p-values: the scatter)
            dst[i * dstride] = q[i]
        if returnsorted and sstride > 0:
            for i in range(m):  # small-loop(the set's p-values)
                sorted_src[i * sstride] = vals[i]
        return
    var keys = List[Int](capacity=m)
    for i in range(m):  # small-loop(the set's p-values: the sort keys)
        keys.append(_key(vals[i]))
    sort(keys)
    var srt = List[Float64](capacity=m)
    for i in range(m):  # small-loop(the set's sorted p-values)
        srt.append(bitcast[DType.float64](Int64(keys[i])))
    var q = _step(srt, method, cm)
    if returnsorted:
        for i in range(m):  # small-loop(the set's sorted positions)
            dst[i * dstride] = q[i]
            if sstride > 0:
                sorted_src[i * sstride] = srt[i]
        return
    for i in range(m):  # small-loop(the set's p-values: each value's last sorted position, a binary search)
        var k = _key(vals[i])
        var lo = 0
        var hi = m
        while lo < hi:
            var mid = (lo + hi) // 2
            if keys[mid] <= k:
                lo = mid + 1
            else:
                hi = mid
        dst[i * dstride] = q[lo - 1]
