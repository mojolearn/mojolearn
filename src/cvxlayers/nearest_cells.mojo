# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROJECTIONS WITH A FORMULA: a line of numbers onto the simplex of a radius (sparsemax is that of radius 1), and a number into its
bounds. One cell a line, one a number; the host's loops and the device's kernels call these.

THE SIMPLEX. The nearest point of {x >= 0, sum x = r} to v is max(v - t, 0) with the t that makes the sum r. t is the mean over the kept places
of v less r over their count, and a place whose number is not above it is dropped, until none is (Michelot, J. Optim. Theory Appl. 50, 1986): t only
grows, so a place once dropped stays out, and there are at most as many passes as places. The sums are 64-bit words: on every column the same."""
from checks.numerics import _nd_nan
from core.d64_words import D64, D64_ZERO, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, dsub, dto_f32
from optimize.simplex_body import VF


@always_inline
def simplex_line(src: VF, dst: VF, at: Int, step: Int, count: Int, radius: D64):
    """The `count` numbers of `src` from `at` on, `step` apart. A line with a number that is not finite is NaN."""
    var sum = D64_ZERO
    for i in range(count):  # native data loop (over the line)
        sum = dadd(sum, dfrom_f32(src[at + i * step]))
    var kept = count
    var t = ddiv(dsub(sum, radius), dfrom_int(count))
    var finite = deq(dsub(t, t), D64_ZERO)
    for _ in range(count if finite else 0):  # native data loop (the passes)
        var left = 0
        sum = D64_ZERO
        for i in range(count):  # native data loop (over the line)
            var v = dfrom_f32(src[at + i * step])
            if dgt(v, t):
                sum = dadd(sum, v)
                left += 1
        if left == kept or left == 0:  # (0: the radius is below the rounding of the line's own numbers)
            break
        kept = left
        t = ddiv(dsub(sum, radius), dfrom_int(left))
    for i in range(count):  # native data loop (over the line)
        var v = dfrom_f32(src[at + i * step])
        dst[at + i * step] = (dto_f32(dsub(v, t)) if dgt(v, t) else Float32(0)) if finite else _nd_nan()


@always_inline
def bounded(v: Float32, lower: Float32, upper: Float32) -> Float32:
    """v between its bounds; NaN stays NaN, and so does a bound's."""
    if v != v or lower != lower or upper != upper:
        return _nd_nan()
    if v < lower:
        return lower
    return upper if v > upper else v
