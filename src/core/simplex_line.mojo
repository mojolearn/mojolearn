# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE BODY OF A LINE'S PROJECTION ONTO A SIMPLEX (sparsemax is the simplex of radius 1), and of its gradient. Its callers keep their own loops,
launches and buffers: mojolearn.cvxlayers' project_simplex and sparsemax (cvxlayers/host.mojo, device.mojo) and Sequential's layer sparsemax
(autograd/nn_sparsemax_ops.mojo).

THE SIMPLEX. The nearest point of {x >= 0, sum x = r} to v is max(v - t, 0) with the t that makes the sum r. t is the mean over the kept places
of v less r over their count, and a place whose number is not above it is dropped, until none is (Michelot, J. Optim. Theory Appl. 50, 1986): t only
grows, so a place once dropped stays out, and there are at most as many passes as places. The sums are 64-bit words: on every column the same.

ITS GRADIENT. On the places kept x_i = v_i - (sum of v - r) / count, elsewhere 0, so a gradient g in x is, in v, g_i less the mean of g over the
kept places there and 0 elsewhere. A number exactly at t is not kept (its slope is that of the side the answer is on, 0).

A line is `count` numbers from `at` on, `step` apart. `@always_inline` bodies only: no launch, no allocation, no state."""
from checks.numerics import _nd_nan, ftz
from core.d64_words import D64, D64_ZERO, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, dsub, dto_f32


@always_inline
def simplex_line[so: MutOrigin, to: MutOrigin, //](
    src: MutPointer[Float32, so], dst: MutPointer[Float32, to], at: Int, step: Int, count: Int, radius: D64,
):
    """The line of `src` onto the simplex of `radius`, into `dst`. A line with a number that is not finite is NaN."""
    var sum = D64_ZERO
    for i in range(count):  # native data loop (over the line)
        sum = dadd(sum, dfrom_f32(src.unsafe_load(at + i * step)))
    var kept = count
    var t = ddiv(dsub(sum, radius), dfrom_int(count))
    var finite = deq(dsub(t, t), D64_ZERO)
    for _ in range(count if finite else 0):  # native data loop (the passes)
        var left = 0
        sum = D64_ZERO
        for i in range(count):  # native data loop (over the line)
            var v = dfrom_f32(src.unsafe_load(at + i * step))
            if dgt(v, t):
                sum = dadd(sum, v)
                left += 1
        if left == kept or left == 0:  # (0: the radius is below the rounding of the line's own numbers)
            break
        kept = left
        t = ddiv(dsub(sum, radius), dfrom_int(left))
    for i in range(count):  # native data loop (over the line)
        var v = dfrom_f32(src.unsafe_load(at + i * step))
        dst.unsafe_store(at + i * step, (dto_f32(dsub(v, t)) if dgt(v, t) else Float32(0)) if finite else _nd_nan())


@always_inline
def simplex_line_pull[xo: MutOrigin, go: MutOrigin, to: MutOrigin, //](
    x: MutPointer[Float32, xo], g: MutPointer[Float32, go], dst: MutPointer[Float32, to], at: Int, step: Int, count: Int,
):
    """The gradient in the line that `simplex_line` answered `x` for, from the gradient `g` in x. NaN where no place of x is above 0: an answer
    of NaN has no derivative."""
    var sum = D64_ZERO
    var kept = 0
    for i in range(count):  # native data loop (over the line)
        if ftz(x.unsafe_load(at + i * step)) > Float32(0):
            sum = dadd(sum, dfrom_f32(g.unsafe_load(at + i * step)))
            kept += 1
    var mean = ddiv(sum, dfrom_int(max(kept, 1)))
    for i in range(count):  # native data loop (over the line)
        var v = Float32(0) if kept > 0 else _nd_nan()
        if ftz(x.unsafe_load(at + i * step)) > Float32(0):
            v = ftz(dto_f32(dsub(dfrom_f32(g.unsafe_load(at + i * step)), mean)))
        dst.unsafe_store(at + i * step, v)
