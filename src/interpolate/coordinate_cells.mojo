# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COORDINATES A NEIGHBOUR SEARCH HOLDS (lane w842, 2026-12-24): each float64 coordinate less the points' least one, over
the axis's scale, rounded once to float32; the cells of interpolate/field_entry.mojo `_nearest`, which interpolate/run.mojo
runs on the library's column. The words are interpolate/words.mojo's (float64 bit patterns; core/d64_words.mojo). No state."""
from std.memory import bitcast
from core.d64_words import D64_ONE, ddiv, dgt, dmax, dmin, dsub, dto_f32
from decomposition.structured_cells import StPtr
from interpolate.words import InterpArgs, RANGE_BLOCK
from x_decomp.cells import I32Ptr


@always_inline
def ic_range_part(u: Int, a: InterpArgs, w: StPtr):
    """IC_RANGE_PART. The least and the greatest of a coordinate over RANGE_BLOCK of the i1 points at i0, i2 coordinates each,
    the pair u at i3: coordinate u // i4 of the i4 blocks' u % i4."""
    var e = u // a.i4
    var first = (u - e * a.i4) * RANGE_BLOCK
    var least = w[unsafe_offset=a.i0 + first * a.i2 + e]
    var most = least
    for i in range(first + 1, min(first + RANGE_BLOCK, a.i1)):  # the block's points
        var v = w[unsafe_offset=a.i0 + i * a.i2 + e]
        least = dmin(least, v)
        most = dmax(most, v)
    w[unsafe_offset=a.i3 + 2 * u] = least
    w[unsafe_offset=a.i3 + 2 * u + 1] = most


@always_inline
def ic_range(e: Int, a: InterpArgs, w: StPtr):
    """IC_RANGE. Coordinate e's least value at i0 + e and its scale at i1 + e, from the i4 pairs at i3 + 2 e i4: 1, or (i5) the
    greatest less the least where that is above 0."""
    var at = a.i3 + 2 * e * a.i4
    var least = w[unsafe_offset=at]
    var most = w[unsafe_offset=at + 1]
    for b in range(1, a.i4):  # the blocks
        least = dmin(least, w[unsafe_offset=at + 2 * b])
        most = dmax(most, w[unsafe_offset=at + 2 * b + 1])
    w[unsafe_offset=a.i0 + e] = least
    w[unsafe_offset=a.i1 + e] = dsub(most, least) if a.i5 != 0 and dgt(most, least) else D64_ONE


@always_inline
def _coordinate(t: Int, a: InterpArgs, w: StPtr, mp: I32Ptr) -> UInt32:
    """Coordinate t of the points: t % i2 of point t // i2. i0 the points' words; or (i6 not 0) the coordinates' own arrays,
    mp the i6 - 1 extents they broadcast to, then for each coordinate where its array begins behind i0 and its step along each
    extent. i3 the least values, i4 the scales."""
    var i = t // a.i2
    var k = t - i * a.i2
    var at = t
    if a.i6 != 0:
        var rank = a.i6 - 1
        var own = rank + k * (rank + 1)
        at = Int(mp[unsafe_offset=own])
        var left = i
        for back in range(rank):  # the axes, the last first
            var e = rank - 1 - back
            var extent = Int(mp[unsafe_offset=e])
            at += (left % extent) * Int(mp[unsafe_offset=own + 1 + e])
            left //= extent
    return bitcast[DType.uint32](dto_f32(ddiv(dsub(w[unsafe_offset=a.i0 + at], w[unsafe_offset=a.i3 + k]), w[unsafe_offset=a.i4 + k])))


@always_inline
def ic_narrow(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_NARROW. Coordinates 2 u and 2 u + 1 of the i1 there are, as float32, side by side in the word i5 + u."""
    var low = _coordinate(2 * u, a, w, mp).cast[DType.uint64]()
    var high = UInt64(0)
    if 2 * u + 1 < a.i1:
        high = _coordinate(2 * u + 1, a, w, mp).cast[DType.uint64]()
    w[unsafe_offset=a.i5 + u] = low | (high << 32)
