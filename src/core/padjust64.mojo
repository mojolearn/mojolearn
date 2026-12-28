# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.host_parallel import host_parallelize
from core.host_sort64 import host_sort_ids64
from core.d64_words import dw, dv
# lane gpu-owed (2026-12-02): the forms, the serial step and the chunked running extremum are core/padjust_words.mojo's
# word bodies (one body with the device kernels of x_prep/padjust_device.mojo); the method words live there
from core.padjust_words import (
    ADJ_BONFERRONI as _PW_BONFERRONI, ADJ_SIDAK as _PW_SIDAK, ADJ_HOLM as _PW_HOLM, ADJ_HOLM_SIDAK as _PW_HOLM_SIDAK,
    ADJ_BH as _PW_BH, ADJ_BY as _PW_BY, PJ_CHUNK, PW, pj_form, pj_step, pj_extremum_unit, pj_starts, pj_scan_unit,
    pj_down, pj_positionless,
)

comptime ADJ_BONFERRONI = _PW_BONFERRONI
comptime ADJ_SIDAK = _PW_SIDAK
comptime ADJ_HOLM = _PW_HOLM
comptime ADJ_HOLM_SIDAK = _PW_HOLM_SIDAK
comptime ADJ_BH = _PW_BH
comptime ADJ_BY = _PW_BY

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


def _step(sorted: List[Float64], method: Int, cm: Float64) -> List[Float64]:
    """The corrected value at each sorted position: core/padjust_words.mojo `pj_step` over the float64 words."""
    var m = len(sorted)
    var q = List[Float64](length=m, fill=0.0)
    pj_step(PW(unsafe_from_address=Int(sorted.unsafe_ptr())), m, method, dw(cm), PW(unsafe_from_address=Int(q.unsafe_ptr())))
    return q^


def padjust_set(src: F64P, stride: Int, m: Int, method: Int, cm: Float64, dst: F64P, dstride: Int,
                is_sorted: Bool, returnsorted: Bool, sorted_src: F64P, sstride: Int):
    """Correct the m p-values src[i * stride] (each in [0, 1], admitted by the caller) into dst[i * dstride]: in
    the input's order, or in sorted order when `returnsorted` (then sorted_src[i * sstride], if sstride > 0,
    receives the sorted p-values, the ones multipletests' reject test reads). `is_sorted`: the input is taken as
    already ascending (statsmodels' `is_sorted`: the positions are the input's, no sort). `cm`: BY's factor."""
    var vals = List[Float64](capacity=m)
    for i in range(m):  # small-loop(the set's p-values: the gather, -0.0 read as +0.0)
        vals.append(src[unsafe_offset=i * stride] + 0.0)
    if method == ADJ_BONFERRONI or method == ADJ_SIDAK:
        # positionless: no sort needed unless the sorted order is asked
        if not returnsorted or is_sorted:
            var q = _step(vals, method, cm)
            for i in range(m):  # small-loop(the set's p-values: the scatter)
                dst[unsafe_offset=i * dstride] = q[i]
            if returnsorted and sstride > 0:
                for i in range(m):  # small-loop(the set's p-values)
                    sorted_src[unsafe_offset=i * sstride] = vals[i]
            return
    if is_sorted:
        var q = _step(vals, method, cm)
        for i in range(m):  # small-loop(the set's p-values: the scatter)
            dst[unsafe_offset=i * dstride] = q[i]
        if returnsorted and sstride > 0:
            for i in range(m):  # small-loop(the set's p-values)
                sorted_src[unsafe_offset=i * sstride] = vals[i]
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
            dst[unsafe_offset=i * dstride] = q[i]
            if sstride > 0:
                sorted_src[unsafe_offset=i * sstride] = srt[i]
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
        dst[unsafe_offset=i * dstride] = q[lo - 1]


# ---------------------------------------------------------------- one wide set across the cores (lane devices-gaps-a)
#
# ONE WIDE SET (lane devices-gaps-a, 2026-11-29). `padjust_set` is one serial task per set: right when the caller
# splits many sets across the cores, but false_discovery_control of one vector and multipletests (always one set)
# ran the gather, the sort, the running extremum and the scatter on one core. `padjust_set_wide` gives the same words
# from the cores: the gather, the forms and the scatter in chunks of PADJ_CHUNK positions, the sort through the
# host's parallel stable sort (core/host_sort64.mojo; sorting by value or by the bits is one order on non-negative
# float64 words, so the sorted values are the same), and the running minimum (BH, BY) or maximum (Holm, Holm-Sidak)
# as a blocked scan: each chunk's extremum, one short pass over the chunks for each chunk's start, then each chunk's
# scan. A minimum and a maximum are exact, so every value is the serial pass's. Below PADJ_WIDE_MIN values the
# serial body runs (the same words, no task hand-off).
comptime PADJ_CHUNK = PJ_CHUNK
comptime PADJ_WIDE_MIN = 2 * PADJ_CHUNK


@always_inline
def _chunks(m: Int) -> Int:
    return max(1, (m + PADJ_CHUNK - 1) // PADJ_CHUNK)


def _step_wide(srt: F64P, m: Int, method: Int, cm: Float64, q: F64P):
    """`_step` of the m sorted values into q, across the cores (ONE WIDE SET): core/padjust_words.mojo's units, the
    device kernels' bodies (x_prep/padjust_device.mojo)."""
    var nc = _chunks(m)
    var sw = PW(unsafe_from_address=Int(srt))
    var qw = PW(unsafe_from_address=Int(q))
    var cw = dw(cm)

    def forms(c: Int) {imm sw, imm m, imm method, imm cw, imm qw}:
        for l in range(c * PADJ_CHUNK, min((c + 1) * PADJ_CHUNK, m)):  # the chunk's positions
            qw[unsafe_offset=l] = pj_form(method, sw[unsafe_offset=l], l, m, cw)

    # (work: the host's D64 word is the binary64 unit's: a Sidak form is a log1p, a product and an expm1; the others are
    # at most three divisions)
    var form_work = 80 if method == ADJ_SIDAK or method == ADJ_HOLM_SIDAK else 24
    host_parallelize(forms, nc, form_work * m)
    if pj_positionless(method):
        return
    var ext = List[UInt64](length=nc, fill=0)
    var ep = PW(unsafe_from_address=Int(ext.unsafe_ptr()))
    var down = pj_down(method)

    def extremum(c: Int) {imm m, imm qw, imm ep, imm down}:
        pj_extremum_unit(c, m, qw, ep, down)

    host_parallelize(extremum, nc, 2 * m)
    var starts = List[UInt64](length=nc, fill=0)
    var sp = PW(unsafe_from_address=Int(starts.unsafe_ptr()))
    pj_starts(nc, ep, sp, down)

    def scan(c: Int) {imm m, imm qw, imm sp, imm down}:
        pj_scan_unit(c, m, qw, sp, down)

    host_parallelize(scan, nc, 4 * m)
    _ = len(ext)
    _ = len(starts)


def padjust_set_wide(src: F64P, stride: Int, m: Int, method: Int, cm: Float64, dst: F64P, dstride: Int,
                     is_sorted: Bool, returnsorted: Bool, sorted_src: F64P, sstride: Int):
    """`padjust_set` of one set across the host cores (ONE WIDE SET): the same arguments, the same words."""
    if m < PADJ_WIDE_MIN:
        padjust_set(src, stride, m, method, cm, dst, dstride, is_sorted, returnsorted, sorted_src, sstride)
        return
    var nc = _chunks(m)
    var vals = List[Float64](length=m, fill=0.0)
    var vp = F64P(unsafe_from_address=Int(vals.unsafe_ptr()))

    def gather(c: Int) {imm src, imm stride, imm m, imm vp}:
        for i in range(c * PADJ_CHUNK, min((c + 1) * PADJ_CHUNK, m)):  # the chunk's p-values, -0.0 read as +0.0
            vp[unsafe_offset=i] = src[unsafe_offset=i * stride] + 0.0

    host_parallelize(gather, nc, 4 * m)
    var positionless = method == ADJ_BONFERRONI or method == ADJ_SIDAK
    var in_order = is_sorted or (positionless and not returnsorted)
    var srt = List[Float64](length=m if not in_order else 1, fill=0.0)
    var sp = vp if in_order else F64P(unsafe_from_address=Int(srt.unsafe_ptr()))
    var ids = List[Int]()
    if not in_order:
        ids = host_sort_ids64(vp, m)
        var ip = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(ids.unsafe_ptr()))

        def place(c: Int) {imm m, imm vp, imm sp, imm ip}:
            for l in range(c * PADJ_CHUNK, min((c + 1) * PADJ_CHUNK, m)):  # the chunk's sorted positions
                sp[unsafe_offset=l] = vp[unsafe_offset=ip[unsafe_offset=l]]

        host_parallelize(place, nc, 4 * m)
    var qv = List[Float64](length=m, fill=0.0)
    var qp = F64P(unsafe_from_address=Int(qv.unsafe_ptr()))
    _step_wide(sp, m, method, cm, qp)
    var scatter = not in_order and not returnsorted

    def out(c: Int) {imm m, imm qp, imm sp, imm vp, imm dst, imm dstride, imm sorted_src, imm sstride,
                     imm returnsorted, imm scatter}:
        for i in range(c * PADJ_CHUNK, min((c + 1) * PADJ_CHUNK, m)):  # the chunk's positions
            if scatter:
                # each value's last sorted position (a binary search on the bits, as `padjust_set`)
                var k = _key(vp[unsafe_offset=i])
                var lo = 0
                var hi = m
                while lo < hi:
                    var mid = (lo + hi) // 2
                    if _key(sp[unsafe_offset=mid]) <= k:
                        lo = mid + 1
                    else:
                        hi = mid
                dst[unsafe_offset=i * dstride] = qp[unsafe_offset=lo - 1]
            else:
                dst[unsafe_offset=i * dstride] = qp[unsafe_offset=i]
                if returnsorted and sstride > 0:
                    sorted_src[unsafe_offset=i * sstride] = sp[unsafe_offset=i]

    # the scatter's binary search over 32768 or more sorted words: at least fifteen steps of a load and a branch
    host_parallelize(out, nc, (96 if scatter else 4) * m)
    _ = len(vals)
    _ = len(srt)
    _ = len(ids)
    _ = len(qv)
