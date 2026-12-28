# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TRANSFORMS' ARITHMETIC (lane w753, 2026-12-23; exact words since lane w753a): scipy.ndimage's
distance_transform_edt, _cdt and _bf, written once for the kernels (image/ndi_distance_device.mojo) and the host loops
(image/host/ndi_distance_host.mojo). medimg's surface distances run `ndi_envelope_line` too, with whole-number weights.

SEPARABLE METRICS. The distance of an element to the nearest 0 separates over the axes, so one pass an axis over whole
lines gives it; with g the answer of the axes done so far (0 at a 0, "none" elsewhere at the start),
  euclidean    dst[x] = min over q of (x - q)^2 + g[q], the lower envelope of parabolas. Squared distances are whole
               numbers, held in int32 words (int64 where the array's own diagonal squared passes 2^31), and the element
               from which a parabola is the nearest is a floored quotient of int64 words: every comparison is exact
  sampled      the same with a spacing for each axis, in binary64 words (core/d64_words.mojo): the comparison of
               three sites of Maurer, Qi and Raghavan (2003), multiplied out, so no quotient is rounded
  taxicab      dst[x] = min over q of |x - q| + g[q]: the nearest site from the left and from the right
  chessboard   dst[x] = min over q of max(|x - q|, g[q]): outwards from x until the step alone is no better
A line is serial, the lines are independent: one thread or task a line.

A CHAMFER TRANSFORM (distance_transform_cdt with a structure, and its nearest zeros in the named metrics): the fewest
steps to a 0, each step an element of the structure's first half, then of that half turned about the centre, as scipy's
two raster passes take them (`ndi_chamfer_point`). Both counts are the least solutions of d = min(d, d[neighbour] + 1),
so any order of evaluation that ends gives scipy's.

OF SEVERAL NEAREST ZEROS, TIE ORDER: OURS, one answer on every machine (scipy's documentation names no order and its
compiled code decides; docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md "Tie orders"):
  edt   the first along the last axis, of those the first along the axis before it, and so on (a pass keeps the earlier
        site). The indices printed in scipy's docstring agree at each of their ties
  bf    the last in row-major order
  cdt   the one the two passes carry along: scipy's own Python code starts each element at its own number and makes the
        same two passes; which neighbour is kept among equal ones (the first in the structure's order) is ours"""
from std.memory import bitcast

from core.d64_words import (
    D64, D64_INF, D64_ZERO, dadd, dfrom_int, dle, dlt, dmul, dsqrt, dsub,
)
from image.ndi_body import NDI_MAX_RANK, ndi_window_inside
from image.ndi_fourier import NdiU64Ptr
from image.resample_body import ImgI32Ptr

comptime NDI_EUCLIDEAN = 0
comptime NDI_TAXICAB = 1
comptime NDI_CHESSBOARD = 2
comptime NDI_CHAMFER = 3  # steps of a structure

#: The squared distances fit int32 words while the array's diagonal squared is below this.
comptime NDI_WHOLE_SMALL = 2147483647
comptime _TWO_32 = bitcast[DType.uint64](Float64(4294967296.0))


struct NdiDistance(Movable):
    """One call: the array, the metric, and what is asked."""
    var dims: List[Int]
    var strides: List[Int]
    var n: Int
    var metric: Int
    var wide: Bool  # the Euclidean metric's words are int64
    var steps: List[UInt64]  # the spacing of each axis (binary64 words); empty: 1
    var last: Bool  # of several nearest zeros the last in row-major order: the axes are passed from the last to the first
    var before: List[Int32]  # a chamfer's first steps (image/ndi_body.mojo THE WINDOW'S WORDS)
    var after: List[Int32]  # and its second ones
    var count: Int  # the steps of each
    var distances: Int  # the address of the distances (float64 for the Euclidean metric, else int32), 0: not asked
    var indices: Int  # the address of the positions (rank x the array, int32), 0: not asked
    var lent: Bool  # the array is device memory (lane w912), and the two answers are (`stays`)
    var stays: Bool

    def __init__(out self, dims: List[Int], metric: Int, last: Bool, distances: Int, indices: Int):
        self.dims = dims.copy()
        self.strides = List[Int](length=len(dims), fill=1)
        var n = 1
        var across = 0
        for a in range(len(dims) - 1, -1, -1):  # small-loop(the array's axes)
            self.strides[a] = n
            n *= dims[a]
            across += (dims[a] - 1) * (dims[a] - 1)
        self.n = n
        self.metric = metric
        self.wide = across > NDI_WHOLE_SMALL
        self.steps = List[UInt64]()
        self.last = last
        self.before = List[Int32]()
        self.after = List[Int32]()
        self.count = 0
        self.distances = distances
        self.indices = indices
        self.lent = False
        self.stays = False

    def axis(self, k: Int) -> Int:
        """The axis of pass k."""
        return len(self.dims) - 1 - k if self.last else k

    def sampled(self) -> Bool:
        return len(self.steps) > 0

    def boxed(self) -> Bool:
        """Whether the nearest zeros are looked up in the box of each distance (`ndi_box_last`)."""
        return self.metric == NDI_CHESSBOARD and self.indices != 0

    def tracked(self) -> Bool:
        """Whether the passes carry the number of each word's nearest zero."""
        return self.sampled() or (self.indices != 0 and not self.boxed())


# ---------------------------------------------------------------------------------------------------- one line of one axis
# `src` / `dst` hold an element's distance over the axes done before and after the pass, -1 for none; `near` / `nearest`
# (FROM) the flat index of its nearest zero, -1 for none; `v` and `z` (n words each) are the line's own scratch. LAST: a
# tie goes to the later site of the line.


@always_inline
def ndi_envelope_line[T: DType, FROM: Bool, LAST: Bool](
    src: MutPointer[Scalar[T], MutAnyOrigin], dst: MutPointer[Scalar[T], MutAnyOrigin], near: ImgI32Ptr,
    nearest: ImgI32Ptr, v: ImgI32Ptr, z: ImgI32Ptr, base: Int, stride: Int, n: Int, weight: Int = 1):
    """The squared Euclidean distance: v[k] the sites of the envelope, z[k] the first element each is the nearest of. A
    step along this axis counts `weight` squared (a whole number, at least 1: medimg/plan.mojo `MiSquares`; the caller
    keeps weight times the axis' length squared, and every sum of them, below 2^62)."""
    var k = -1
    for q in range(n):  # native data loop (the sites of one line)
        var here = Int(src[unsafe_offset=base + q * stride])
        if here < 0:
            continue
        var start = 0
        while k >= 0:  # native data loop (the sites it hides: each leaves the envelope once)
            var u = Int(v[unsafe_offset=k])
            # u is no farther than q at x while 2 w x (q - u) <= g(q) - g(u) + w (q^2 - u^2)
            var lead = here - Int(src[unsafe_offset=base + u * stride]) + weight * ((q - u) * (q + u))
            comptime if LAST:
                lead -= 1
            start = lead // (2 * weight * (q - u)) + 1
            if start > Int(z[unsafe_offset=k]):
                break
            k -= 1
        if k < 0:
            start = 0
        if start < n:
            k += 1
            v[unsafe_offset=k] = Int32(q)
            z[unsafe_offset=k] = Int32(start)
    var j = 0
    for x in range(n):  # native data loop (the elements of one line)
        if k < 0:
            dst[unsafe_offset=base + x * stride] = Scalar[T](-1)
            comptime if FROM:
                nearest[unsafe_offset=base + x * stride] = Int32(-1)
            continue
        while j < k and Int(z[unsafe_offset=j + 1]) <= x:  # native data loop (the envelope's sites, each passed once)
            j += 1
        var q = Int(v[unsafe_offset=j])
        dst[unsafe_offset=base + x * stride] = Scalar[T](weight * ((x - q) * (x - q)) + Int(src[unsafe_offset=base + q * stride]))
        comptime if FROM:
            nearest[unsafe_offset=base + x * stride] = near[unsafe_offset=base + q * stride]


@always_inline
def _reach(g: NdiU64Ptr, base: Int, stride: Int, q: Int, x: Int, step: D64) -> D64:
    """The squared distance of element x to site q of the line."""
    var t = dmul(dfrom_int(q - x), step)
    return dadd(g[unsafe_offset=base + q * stride], dmul(t, t))


@always_inline
def ndi_sampled_line[LAST: Bool](src: NdiU64Ptr, dst: NdiU64Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr, v: ImgI32Ptr,
                                 base: Int, stride: Int, n: Int, step: D64):
    """The squared Euclidean distance with a spacing, the lower envelope over the sites. A word
    of `src` is read where `near` has a zero."""
    var k = -1
    for q in range(n):  # native data loop (the sites of one line)
        if near[unsafe_offset=base + q * stride] < 0:
            continue
        while k >= 1:  # native data loop (the sites hidden between two others: each leaves once)
            var i = Int(v[unsafe_offset=k])
            var h = Int(v[unsafe_offset=k - 1])
            var a = dmul(dfrom_int(i - h), step)
            var b = dmul(dfrom_int(q - i), step)
            var c = dadd(a, b)
            var over = dsub(dmul(c, src[unsafe_offset=base + i * stride]), dmul(b, src[unsafe_offset=base + h * stride]))
            over = dsub(over, dmul(a, src[unsafe_offset=base + q * stride]))
            over = dsub(over, dmul(dmul(a, b), c))
            if dle(over, D64_ZERO):
                break
            k -= 1
        k += 1
        v[unsafe_offset=k] = Int32(q)
    var j = 0
    for x in range(n):  # native data loop (the elements of one line)
        if k < 0:
            nearest[unsafe_offset=base + x * stride] = Int32(-1)
            continue
        var best = _reach(src, base, stride, Int(v[unsafe_offset=j]), x, step)
        while j < k:  # native data loop (the envelope's sites, each passed once)
            var next = _reach(src, base, stride, Int(v[unsafe_offset=j + 1]), x, step)
            comptime if LAST:
                if dlt(best, next):
                    break
            else:
                if dle(best, next):
                    break
            best = next
            j += 1
        dst[unsafe_offset=base + x * stride] = best
        nearest[unsafe_offset=base + x * stride] = near[unsafe_offset=base + Int(v[unsafe_offset=j]) * stride]


@always_inline
def ndi_taxicab_line[FROM: Bool](src: ImgI32Ptr, dst: ImgI32Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr, v: ImgI32Ptr,
                                 base: Int, stride: Int, n: Int):
    """The taxicab distance; a tie goes to the later site."""
    var q = -1
    for x in range(n):  # native data loop (the nearest site at or before each element of one line)
        var here = Int(src[unsafe_offset=base + x * stride])
        if here >= 0 and (q < 0 or here <= Int(src[unsafe_offset=base + q * stride]) + x - q):
            q = x
        v[unsafe_offset=x] = Int32(q)
    q = -1
    for x in range(n - 1, -1, -1):  # native data loop (the nearest site at or after it, then the nearer of the two)
        var here = Int(src[unsafe_offset=base + x * stride])
        if here >= 0 and (q < 0 or here < Int(src[unsafe_offset=base + q * stride]) + q - x):
            q = x
        var left = Int(v[unsafe_offset=x])
        var best = -1
        var site = -1
        if left >= 0:
            best = Int(src[unsafe_offset=base + left * stride]) + x - left
            site = left
        if q >= 0 and (best < 0 or Int(src[unsafe_offset=base + q * stride]) + q - x <= best):
            best = Int(src[unsafe_offset=base + q * stride]) + q - x
            site = q
        dst[unsafe_offset=base + x * stride] = Int32(best)
        comptime if FROM:
            nearest[unsafe_offset=base + x * stride] = near[unsafe_offset=base + site * stride] if site >= 0 else Int32(-1)


@always_inline
def ndi_chessboard_line(src: ImgI32Ptr, dst: ImgI32Ptr, base: Int, stride: Int, n: Int):
    """The chessboard distance."""
    var some = False
    for x in range(n):  # native data loop (whether the line holds a site)
        if src[unsafe_offset=base + x * stride] >= 0:
            some = True
            break
    for x in range(n):  # native data loop (the elements of one line)
        var best = Int(src[unsafe_offset=base + x * stride])
        if some and best != 0:
            for r in range(1, n):  # native data loop (outwards from x, at most the distance found)
                if best >= 0 and r >= best:
                    break
                if x - r >= 0:
                    var g = Int(src[unsafe_offset=base + (x - r) * stride])
                    if g >= 0 and (best < 0 or max(g, r) < best):
                        best = max(g, r)
                if x + r < n:
                    var g = Int(src[unsafe_offset=base + (x + r) * stride])
                    if g >= 0 and (best < 0 or max(g, r) < best):
                        best = max(g, r)
        dst[unsafe_offset=base + x * stride] = Int32(best)


# ---------------------------------------------------------------------------------------------------- the last zero of a box


@always_inline
def ndi_last_zero_line(src: ImgI32Ptr, dst: ImgI32Ptr, base: Int, n: Int):
    """Of one line of the last axis: the position of the last 0 at or before each element, -1 for none."""
    var q = -1
    for x in range(n):  # native data loop (the elements of one line)
        if src[unsafe_offset=base + x] == 0:
            q = x
        dst[unsafe_offset=base + x] = Int32(q)


@always_inline
def ndi_box_last(distance: ImgI32Ptr, behind: ImgI32Ptr, g: ImgI32Ptr, rank: Int, t: Int) -> Int32:
    """The last 0 in row-major order at element t's chessboard distance: the last one of the box of that radius, whose
    lines along the last axis are read from the last by `behind` (`ndi_last_zero_line`). `g`: the array's lengths, then
    its steps. -1 where the array holds no 0."""
    var far = Int(distance[unsafe_offset=t])
    if far <= 0:
        return Int32(t) if far == 0 else Int32(-1)
    var low = Array[Int, NDI_MAX_RANK](fill=0)
    var wide = Array[Int, NDI_MAX_RANK](fill=1)
    var lines = 1
    for a in range(rank - 1):  # small-loop(rank <= NDI_MAX_RANK)
        var d = Int(g[unsafe_offset=a])
        var i = (t // Int(g[unsafe_offset=rank + a])) % d
        low[a] = max(i - far, 0)
        wide[a] = min(i + far, d - 1) - low[a] + 1
        lines *= wide[a]
    var d = Int(g[unsafe_offset=rank - 1])
    var i = t % d
    var high = min(i + far, d - 1)
    for k in range(lines - 1, -1, -1):  # native data loop (the box's lines, until one holds a 0)
        var rest = k
        var at = 0
        for a in range(rank - 2, -1, -1):  # small-loop(rank <= NDI_MAX_RANK)
            at += (low[a] + rest % wide[a]) * Int(g[unsafe_offset=rank + a])
            rest = rest // wide[a]
        var p = Int(behind[unsafe_offset=at + high])
        if p >= 0 and p >= i - far:
            return Int32(at + p)
    return Int32(-1)


# ---------------------------------------------------------------------------------------------------- a chamfer transform


@always_inline
def ndi_chamfer_point(own: Int32, d: ImgI32Ptr, g: ImgI32Ptr, rank: Int, m: Int, t: Int, mut via: Int) -> Int32:
    """Element t's steps to a 0, `own` or one more than a neighbour's in `d` (-1: none), and in `via` the first
    neighbour that gives fewer than `own` and than those before it, -1 where `own` stays."""
    via = -1
    if own == 0:
        return own
    var best = Int(own)
    var c = Array[Int, NDI_MAX_RANK](fill=0)
    var inside = ndi_window_inside(g, rank, t, c)
    for k in range(m):  # small-loop(the structure's steps)
        var row = 4 * rank + k * (rank + 1)
        var held = True
        if not inside:
            for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
                var j = c[a] + Int(g[unsafe_offset=row + a])
                if j < 0 or j >= Int(g[unsafe_offset=a]):
                    held = False
        if held:
            var at = t + Int(g[unsafe_offset=row + rank])
            var steps = Int(d[unsafe_offset=at])
            if steps >= 0 and (best < 0 or steps + 1 < best):
                best = steps + 1
                via = at
    return Int32(best)


# ---------------------------------------------------------------------------------------------------- the answers


@always_inline
def ndi_distance_root(d: Int) -> D64:
    """The Euclidean distance of a squared one, rounded once to binary64; +inf for none."""
    if d < 0:
        return D64_INF
    if d < 9007199254740992:  # 2^53: exact as binary64
        return dsqrt(dfrom_int(d))
    return dsqrt(dadd(dmul(dfrom_int(d >> 32), _TWO_32), dfrom_int(d & 4294967295)))


@always_inline
def ndi_sampled_distance(site: Int, g: ImgI32Ptr, steps: NdiU64Ptr, rank: Int, t: Int) -> D64:
    """The Euclidean distance of element t to the element numbered `site` with a spacing for each axis, the squares
    summed in the axes' order as scipy's; +inf for none. `g`: the array's lengths, then its steps."""
    if site < 0:
        return D64_INF
    var total = D64_ZERO
    for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        var d = Int(g[unsafe_offset=a])
        var s = Int(g[unsafe_offset=rank + a])
        var x = dmul(dfrom_int((site // s) % d - (t // s) % d), steps[unsafe_offset=a])
        total = dadd(total, dmul(x, x))
    return dsqrt(total)


@always_inline
def ndi_distance_index(site: Int32, stride: Int, d: Int) -> Int32:
    """The position on one axis of the element numbered `site`, -1 for none."""
    return Int32(-1) if site < 0 else Int32((Int(site) // stride) % d)
