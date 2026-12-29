# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The quasi-Monte Carlo steps of the particle filter (ParticleFilter(qmc=True)): the bodies both columns run.

SEQUENTIAL QUASI-MONTE CARLO (M. Gerber and N. Chopin, "Sequential quasi Monte Carlo", J. R. Statist. Soc. B 77,
2015, algorithm 3; the `particles` package's SMC(qmc=True)). Step 0 draws the N initial particles from the first N
points of a randomized Sobol sequence of dx dimensions, each coordinate through the normal quantile. Every later step
resamples and moves with ONE point set of dx + 1 dimensions: the particles are put in the order of a Hilbert curve,
point j's first coordinate picks an ancestor by the inverse of the weights' distribution function over that order,
and its other coordinates are the ancestor's move. The paper sorts the points by their first coordinate only to walk
the distribution function once; here each point searches it, so the pairs (ancestor, move) are the same and nothing
is sorted but the particles.

THE POINTS. One Sobol table per request, scrambled once by the seed (randstreams/qmc.mojo `sobol_table`, its linear
matrix scramble), and a digital shift of its own for every filter, step and dimension (the filter's stream of
seqmc/streams.mojo): each step's points are a scrambled net, independent of the other steps'. A coordinate is the
word's top 23 bits plus one half, times 2^-23: inside (0, 1), exact.

THE ORDER. dx = 1: the state itself, ascending. dx = 2 .. 4: each coordinate is squashed into (0, 1) by the logistic
function of its distance from the last step's weighted mean in the last step's weighted standard deviations, cut into
2^15 cells, and the cell's place on the Hilbert curve (J. Skilling, "Programming the Hilbert curve", AIP Conf. Proc.
707, 2004) is the key: at most 60 bits, two words. A tie keeps the particles' order.

THE SORT is a merge sort by ranks: in pass p every particle of a pair of sorted runs of 2^p finds its place in the
merged run by one binary search in the other run; a pass is one step of B N units, so both columns run it.

Typed Mojo only; no allocation, no launch, no module state.
"""
from std.memory import bitcast
from checks.numerics import identical_ndtri, ftz
from core.segmented_sort import float_to_sortable
from randstreams.qmc import QmcWP, sobol_word_at
from randstreams.stream import rs_stream, rs_u32_at
from seqmc.arith import I32P, ml, ad, sb, dv, ex, lg, sq
from seqmc.pf import (
    PfTab, PT_B, PT_N, PT_T, PT_DX, PT_DY, PT_SEED, PT_X0, PT_X1, PT_LW, PT_A, PT_LETA, PT_MX, PT_E, PT_CDF, PT_ANC,
    PT_SLAB, PT_MEAN, PT_Y, PT_MP, PT_SCR, PT_OUT_VARS, PT_QSORT, PF_SCRATCH, _fp, _ip, _ti, init_body,
    propagate_body, search_body,
)
from seqmc.streams import seq_stream, SEQ_INIT, SEQ_RESAMPLE

#: the steps of `pf_qmc_unit`, each B N units
comptime PQ_OP_INIT = 0
comptime PQ_OP_KEYS = 1
comptime PQ_OP_MERGE = 2       # `t` is the pass
comptime PQ_OP_WEIGHTS = 3     # the resampling weights in the sorted order
comptime PQ_OP_RESAMPLE = 4
comptime PQ_OP_PROPAGATE = 5

#: bits a coordinate's cell has on the Hilbert curve
comptime HILBERT_BITS = 15
#: the words of one sorted entry: the key's high and low words, the particle's index
comptime QSORT_WORDS = 3


@always_inline
def qsort_passes(n: Int) -> Int:
    """The passes that sort n entries: the smallest p with 2^p >= n."""
    var p = 0
    while (1 << p) < n:  # small-loop(log2 n)
        p += 1
    return p


@always_inline
def qmc_coordinate(sobol: QmcWP, d: Int, j: Int, dims: Int, shift: UInt32) -> Float32:
    """Coordinate d of point j, shifted: the middle of its cell of 2^-23, inside (0, 1)."""
    var w = sobol_word_at(sobol, dims, d, UInt64(j)) ^ shift
    return (Float32(Int(w >> 9)) + Float32(0.5)) * Float32(1.1920928955078125e-07)


@always_inline
def hilbert_key(mut x: Array[UInt32, 4], dims: Int) -> SIMD[DType.uint32, 2]:
    """The place of the cell `x` (2^HILBERT_BITS a side) on the Hilbert curve of `dims` (2 .. 4) dimensions, its high
    and low 30 bits (Skilling's transform in place, then the bits of the axes interleaved, the first axis highest)."""
    var q = UInt32(1) << UInt32(HILBERT_BITS - 1)
    while q > UInt32(1):  # small-loop(the cell's bits)
        var p = q - UInt32(1)
        for i in range(dims):  # small-loop(axes)
            if (x[i] & q) != UInt32(0):
                x[0] = x[0] ^ p
            else:
                var t = (x[0] ^ x[i]) & p
                x[0] = x[0] ^ t
                x[i] = x[i] ^ t
        q = q >> UInt32(1)
    for i in range(1, dims):  # small-loop(axes: the Gray code)
        x[i] = x[i] ^ x[i - 1]
    var flip = UInt32(0)
    q = UInt32(1) << UInt32(HILBERT_BITS - 1)
    while q > UInt32(1):  # small-loop(the cell's bits)
        if (x[dims - 1] & q) != UInt32(0):
            flip = flip ^ (q - UInt32(1))
        q = q >> UInt32(1)
    var high = UInt32(0)
    var low = UInt32(0)
    var taken = 0
    var bit = HILBERT_BITS - 1
    while bit >= 0:  # small-loop(the cell's bits, highest first)
        for i in range(dims):  # small-loop(axes)
            var one = ((x[i] ^ flip) >> UInt32(bit)) & UInt32(1)
            if taken < 30:
                high = (high << UInt32(1)) | one
            else:
                low = (low << UInt32(1)) | one
            taken += 1
        bit -= 1
    return SIMD[DType.uint32, 2](high, low)


@always_inline
def _cell(x: Float32, mean: Float32, variance: Float32) -> UInt32:
    """The cell of one coordinate: the logistic function of its standardized distance, times 2^HILBERT_BITS; the
    middle cell where the variance is 0, the first where the distance is no number."""
    if not (variance > Float32(0.0)):
        return UInt32(1) << UInt32(HILBERT_BITS - 1)
    var z = dv(sb(x, mean), sq(variance))
    var c = dv(Float32(1.0), ad(Float32(1.0), ex(sb(Float32(0.0), z))))
    if not (c > Float32(0.0)):
        return UInt32(0)
    var cell = Int(ml(c, Float32(1 << HILBERT_BITS)))
    return UInt32(min(cell, (1 << HILBERT_BITS) - 1))


@always_inline
def _below(s: I32P, at: Int, high: Int32, low: Int32, or_equal: Bool) -> Bool:
    """Whether the entry at word `at` sorts before the key (high, low), or ties with it when `or_equal`."""
    var h = s[unsafe_offset=at]
    if h != high:
        return h < high
    var l = s[unsafe_offset=at + 1]
    return l <= low if or_equal else l < low


@always_inline
def _sorted(tab: PfTab, last: Int, units: Int) -> I32P:
    """The sorted entries: the buffer the last pass wrote, `last` (0 or 1) of the two."""
    return _ip(tab, PT_QSORT).unsafe_offset(last * units * QSORT_WORDS)


@always_inline
def pf_qmc_unit(op: Int, u: Int, t: Int, cur: Int, tab: PfTab, sobol: QmcWP):
    """Unit u (particle j of filter b, u = b N + j) of step `op` at time t; `cur` as in seqmc/pf.mojo `pf_unit`, but in
    PQ_OP_WEIGHTS and PQ_OP_RESAMPLE `_sorted`'s `last`; `sobol` the request's scrambled table of dx + 1 dimensions."""
    var n = _ti(tab, PT_N)
    var units = _ti(tab, PT_B) * n
    if u >= units:
        return
    var dx = _ti(tab, PT_DX)
    var b = u // n
    var j = u % n
    var seed = UInt64(tab[PT_SEED])
    if op == PQ_OP_INIT:
        var scr = _fp(tab, PT_SCR).unsafe_offset(u * PF_SCRATCH)
        var z = scr.unsafe_offset(8)
        var shifts = rs_stream(seed, seq_stream(b, SEQ_INIT))
        for d in range(dx):  # small-loop(state dimensions)
            z[unsafe_offset=d] = ftz(identical_ndtri(qmc_coordinate(sobol, d, j, dx + 1, rs_u32_at(shifts, UInt64(d)))))
        init_body(_fp(tab, PT_X1 if cur == 1 else PT_X0).unsafe_offset(u * dx), _fp(tab, PT_MP), dx, scr)
        _fp(tab, PT_LW)[unsafe_offset=u] = sb(Float32(0.0), lg(Float32(n)))
        return
    if op == PQ_OP_KEYS:
        var x = _fp(tab, PT_X1 if cur == 1 else PT_X0).unsafe_offset(u * dx)
        var high: UInt32
        var low = UInt32(0)
        if dx == 1:
            high = float_to_sortable(bitcast[DType.uint32](x[unsafe_offset=0])) ^ UInt32(0x80000000)
        else:
            var mean = _fp(tab, PT_MEAN).unsafe_offset(b * dx)
            var variance = _fp(tab, PT_OUT_VARS).unsafe_offset((b * _ti(tab, PT_T) + t - 1) * dx)
            var cells = Array[UInt32, 4](fill=UInt32(0))
            for d in range(dx):  # small-loop(state dimensions)
                cells[d] = _cell(x[unsafe_offset=d], mean[unsafe_offset=d], variance[unsafe_offset=d])
            var key = hilbert_key(cells, dx)
            high = key[0]
            low = key[1]
        var s = _ip(tab, PT_QSORT).unsafe_offset(u * QSORT_WORDS)
        s[unsafe_offset=0] = bitcast[DType.int32](high)
        s[unsafe_offset=1] = bitcast[DType.int32](low)
        s[unsafe_offset=2] = Int32(j)
        return
    if op == PQ_OP_MERGE:
        var both = _ip(tab, PT_QSORT)
        var src = both.unsafe_offset(((t & 1) * units + b * n) * QSORT_WORDS)
        var dst = both.unsafe_offset(((1 - (t & 1)) * units + b * n) * QSORT_WORDS)
        var run = 1 << t
        var first = (j // (2 * run)) * (2 * run)
        var middle = min(first + run, n)
        var left = j < middle
        var high = src[unsafe_offset=j * QSORT_WORDS]
        var low = src[unsafe_offset=j * QSORT_WORDS + 1]
        # the other run's entries that go before this one: a left entry goes before its ties, a right one after them
        var lo = middle if left else first
        var hi = min(first + 2 * run, n) if left else middle
        var other = lo
        while lo < hi:  # small-loop(binary search, p steps)
            var mid = (lo + hi) // 2
            if _below(src, mid * QSORT_WORDS, high, low, not left):
                lo = mid + 1
            else:
                hi = mid
        var place = (j if left else first + (j - middle)) + (lo - other)
        dst[unsafe_offset=place * QSORT_WORDS] = high
        dst[unsafe_offset=place * QSORT_WORDS + 1] = low
        dst[unsafe_offset=place * QSORT_WORDS + 2] = src[unsafe_offset=j * QSORT_WORDS + 2]
        return
    if op == PQ_OP_WEIGHTS:
        var who = Int(_sorted(tab, cur, units)[unsafe_offset=u * QSORT_WORDS + 2])
        _fp(tab, PT_E)[unsafe_offset=u] = ex(sb(_fp(tab, PT_A)[unsafe_offset=b * n + who],
                                                _fp(tab, PT_MX)[unsafe_offset=b]))
        return
    var shifts = rs_stream(seed, seq_stream(b, SEQ_RESAMPLE))
    var first_shift = UInt64(t * (dx + 1))
    if op == PQ_OP_RESAMPLE:
        var cdf = _fp(tab, PT_CDF).unsafe_offset(b * n)
        var target = ml(qmc_coordinate(sobol, 0, j, dx + 1, rs_u32_at(shifts, first_shift)), cdf[unsafe_offset=n - 1])
        var rank = search_body(cdf, n, target)
        _ip(tab, PT_ANC)[unsafe_offset=u] = _sorted(tab, cur, units)[unsafe_offset=(b * n + rank) * QSORT_WORDS + 2]
        return
    # PQ_OP_PROPAGATE
    var scr = _fp(tab, PT_SCR).unsafe_offset(u * PF_SCRATCH)
    var z = scr.unsafe_offset(8)
    for d in range(dx):  # small-loop(state dimensions)
        z[unsafe_offset=d] = ftz(identical_ndtri(
            qmc_coordinate(sobol, d + 1, j, dx + 1, rs_u32_at(shifts, first_shift + UInt64(d + 1)))))
    var dy = _ti(tab, PT_DY)
    propagate_body[True](
        u, t, b, j, n, dx, dy, seed, lg(Float32(n)), _fp(tab, PT_MP), _fp(tab, PT_X1 if cur == 1 else PT_X0),
        _fp(tab, PT_X0 if cur == 1 else PT_X1), _fp(tab, PT_A), _fp(tab, PT_LETA), _fp(tab, PT_LW), _fp(tab, PT_SLAB),
        scr, _fp(tab, PT_Y).unsafe_offset((b * _ti(tab, PT_T) + t) * dy), tab,
    )
