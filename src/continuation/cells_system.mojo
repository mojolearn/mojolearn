# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EQUATIONS OF A PROBLEM AND THEIR MATRIX at its point now (continuation/words.mojo: the unknowns, a row of the system); the singular equation of a
fold or a Hopf point is continuation/cells_border.mojo's. One unit of each step.

f AND ITS SLOPES. Column c of a problem is a unit: f once and one tangent of it along that unknown (usermodel/eval.mojo `um_jacobian_column`).

AN ORBIT. The state z = (u, T, args) at s = 1 and its derivative in z at s = 0 come from integrate.forward_sensitivity. The equations are
u(1) - u = 0 and the phase f(Z) . (u - Z) / |f(Z)| = 0, Z the predicted state: of all the points of one orbit the one beside Z.

No state, no allocation, no launch."""
from std.memory import bitcast
from continuation.words import CH_E, CH_FREE, CH_K, CH_M, CH_N, CH_PY, CH_ROWS, CH_SELF, CH_TIMES, CH_W, CtRow, ct_n, ct_system
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_f32, dmul, dsqrt, dsub, dto_f32
from core.words_up import TailsP
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_load_inputs, um_ref
from usermodel.words import UH_OUT, UH_SLOTS


@always_inline
def ct_half(src: TailsP, i: Int) -> D64:
    """float32 number i of an array of two a word."""
    var word = src[unsafe_offset=i >> 1]
    var bits = UInt32((word >> UInt64(32 * (i & 1))) & UInt64(0xFFFFFFFF))
    return dfrom_f32(bitcast[DType.float32](bits))


@always_inline
def ct_halves(low: D64, high: D64) -> UInt64:
    """Two numbers rounded to float32, one word."""
    return UInt64(bitcast[DType.uint32](dto_f32(low))) | (UInt64(bitcast[DType.uint32](dto_f32(high))) << UInt64(32))


@always_inline
def ct_norm(w: TailsP, at: Int, count: Int) -> D64:
    return dsqrt(ct_dot(w, at, w, at, count))


@always_inline
def ct_dot(a: TailsP, i: Int, b: TailsP, j: Int, count: Int) -> D64:
    var sum = D64_ZERO
    for k in range(count):  # small-loop(one vector)
        sum = dadd(sum, dmul(a[unsafe_offset=i + k], b[unsafe_offset=j + k]))
    return sum


@always_inline
def ct_given(p: TailsP, row: TailsP, l: CtRow, src: Int, w: TailsP, at: Int):
    """What f takes, t, y and args, at the unknowns row[src ..]: the parameters that move in their places."""
    var n = ct_n(p, CH_N)
    var k = ct_n(p, CH_K)
    w[unsafe_offset=at] = D64_ZERO
    for i in range(n):  # small-loop(the states)
        w[unsafe_offset=at + 1 + i] = row[unsafe_offset=src + i]
    for j in range(k):  # small-loop(args)
        w[unsafe_offset=at + 1 + n + j] = row[unsafe_offset=l.q + j]
    var moving = n + ct_n(p, CH_W)
    for j in range(ct_n(p, CH_PY)):  # small-loop(the parameters that move)
        w[unsafe_offset=at + 1 + n + ct_n(p, CH_FREE + j)] = row[unsafe_offset=src + moving + j]


@always_inline
def ct_place(p: TailsP, column: Int) -> Int:
    """The place among the numbers f takes of the unknown `column`; -1 for the frequency, which f does not take."""
    var n = ct_n(p, CH_N)
    if column < n:
        return 1 + column
    if column < n + ct_n(p, CH_W):
        return -1
    return 1 + n + ct_n(p, CH_FREE + column - n - ct_n(p, CH_W))


@always_inline
def ct_column(unit: Int, p: TailsP, a: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """a: the problems' rows; c: the plans; d0: the system; d1: the units' own words, 2 slots + D + n each."""
    var n = ct_n(p, CH_N)
    var wide = ct_n(p, CH_M)
    var l = CtRow(p)
    var problem = unit // wide
    var column = unit - problem * wide
    var slots = um_header[DType.uint64](c, UH_SLOTS)
    var given = 1 + n + ct_n(p, CH_K)
    var w = d1.unsafe_offset(unit * (2 * slots + given + n))
    var to = d0.unsafe_offset(problem * ct_system(p))
    var flat = 2 * slots
    ct_given(p, a.unsafe_offset(problem * l.width), l, l.y, w, flat)
    um_load_inputs[DType.uint64](c, w, w.unsafe_offset(flat))
    um_forward[DType.uint64](c, w)
    var place = ct_place(p, column)
    var slope = flat + given
    if place >= 0:
        um_jacobian_column[DType.uint64](c, w, w.unsafe_offset(slots), place, w.unsafe_offset(slope))
    for e in range(n):  # small-loop(the states)
        to[unsafe_offset=e * wide + column] = w[unsafe_offset=slope + e] if place >= 0 else D64_ZERO
    if column == 0:
        var values = um_ref[DType.uint64](c, w, um_header[DType.uint64](c, UH_OUT))
        var at = ct_n(p, CH_E) * wide
        for e in range(n):  # small-loop(the states)
            to[unsafe_offset=at + e] = values[unsafe_offset=e]


# ---------------------------------------------------------------- the orbits


@always_inline
def _start_word(i: Int, p: TailsP, a: TailsP) -> D64:
    """Number i of the starts of the scaled equation, a row (u, T, args) an orbit; a row past the last problem is the last one's."""
    var n = ct_n(p, CH_N)
    var m = ct_n(p, CH_TIMES)
    var l = CtRow(p)
    var problem = i // m
    var j = i - problem * m
    var row = a.unsafe_offset(min(problem, ct_n(p, CH_ROWS) - 1) * l.width)
    if j <= n:
        return row[unsafe_offset=l.y + j]
    if j - n - 1 == ct_n(p, CH_SELF):
        return row[unsafe_offset=l.y + n + 1]
    return row[unsafe_offset=l.q + j - n - 1]


@always_inline
def ct_orbit_in(unit: Int, p: TailsP, a: TailsP, d0: TailsP):
    d0[unsafe_offset=unit] = ct_halves(_start_word(2 * unit, p, a), _start_word(2 * unit + 1, p, a))


@always_inline
def ct_orbit(unit: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """The return. a: the problems' rows; b: the ends, m numbers an orbit; c: their derivatives in the starts, m x m an orbit."""
    var n = ct_n(p, CH_N)
    var m = ct_n(p, CH_TIMES)
    var wide = ct_n(p, CH_M)
    var l = CtRow(p)
    var row = a.unsafe_offset(unit * l.width)
    var to = d0.unsafe_offset(unit * ct_system(p))
    var moving = n + 1 + ct_n(p, CH_SELF)
    var values = ct_n(p, CH_E) * wide
    for i in range(n):  # small-loop(the states)
        for j in range(n + 1):  # small-loop(the start and the period)
            var slope = ct_half(c, (unit * m + i) * m + j)
            to[unsafe_offset=i * wide + j] = dsub(slope, D64_ONE) if i == j else slope
        to[unsafe_offset=i * wide + n + 1] = ct_half(c, (unit * m + i) * m + moving)
        to[unsafe_offset=values + i] = dsub(ct_half(b, unit * m + i), row[unsafe_offset=l.y + i])


@always_inline
def ct_phase(unit: Int, p: TailsP, a: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """The phase, by f at the predicted state. a: the problems' rows; c: the plans; d1: the units' own words, as CT_COLUMN's."""
    var n = ct_n(p, CH_N)
    var wide = ct_n(p, CH_M)
    var l = CtRow(p)
    var row = a.unsafe_offset(unit * l.width)
    var to = d0.unsafe_offset(unit * ct_system(p))
    var slots = um_header[DType.uint64](c, UH_SLOTS)
    var given = 1 + n + ct_n(p, CH_K)
    var w = d1.unsafe_offset(unit * (2 * slots + given + n))
    ct_given(p, row, l, l.z, w, 2 * slots)
    um_load_inputs[DType.uint64](c, w, w.unsafe_offset(2 * slots))
    um_forward[DType.uint64](c, w)
    var rate = um_ref[DType.uint64](c, w, um_header[DType.uint64](c, UH_OUT))
    var size = ct_norm(rate, 0, n)
    var phase = D64_ZERO
    for j in range(n):  # small-loop(the states)
        var along = ddiv(rate[unsafe_offset=j], size)
        to[unsafe_offset=n * wide + j] = along
        phase = dadd(phase, dmul(along, dsub(row[unsafe_offset=l.y + j], row[unsafe_offset=l.z + j])))
    to[unsafe_offset=n * wide + n] = D64_ZERO
    to[unsafe_offset=n * wide + n + 1] = D64_ZERO
    to[unsafe_offset=ct_n(p, CH_E) * wide + n] = phase
