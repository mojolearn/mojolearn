# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OVER LISTS AND MATRICES of a call over formats/list_arena.mojo: item t of each, in binary64 words (core/d64_words.mojo), the
same operations in the same order on the host and on every GPU. An item writes its own words alone; a sum runs over its terms ascending.
formats/list_words.mojo states each step's numbers. No launch, no allocation, no state."""
from core.d64_words import (
    D64, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_f32, dlog, dlt, dmax, dmul, dpow, dsqrt, dsub,
)
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.list_words import (
    OF_NEGATIVE, OF_NUMBER, OK_BLOCK, OK_CHECK, OK_FILL, OK_FILL_INTS, OK_FOLD, OK_LABELS, OK_LEAST, OK_MAP, OK_MOVE, OK_NORMAL,
    OK_OUTER, OK_PRODUCT, OK_SQUARES, OK_TURN, OK_UNIT, OK_WITH, OM_ABS, OM_EXP, OM_LOG, OM_LOG1P, OM_SQUARE, OM_XLOGX, OT_FOLD,
    OW_ADD, OW_AXPY, OW_DIV, OW_GREATEST, OW_KL, OW_MUL, OW_OFF, OW_ONE, OW_POWER, OW_SUB,
)
from randstreams.stream import rs_normal_at, rs_stream


@always_inline
def log_ratio(x: D64, over: D64) -> D64:
    """x log(x / over) - x + over, which is `over` at x = 0."""
    if deq(x, D64_ZERO):
        return over
    return dadd(dsub(dmul(x, dlog(ddiv(x, over))), x), over)


@always_inline
def mapped[OP: Int](x: D64) -> D64:
    comptime if OP == OM_LOG:
        return D64_NEG_INF if deq(x, D64_ZERO) else dlog(x)
    elif OP == OM_EXP:
        return D64_ZERO if deq(x, D64_NEG_INF) else dexp(x)
    elif OP == OM_XLOGX:
        return D64_ZERO if deq(x, D64_ZERO) else dsub(dmul(x, dlog(x)), x)
    elif OP == OM_SQUARE:
        return dmul(x, x)
    elif OP == OM_ABS:
        return dabs(x)
    else:
        comptime assert OP == OM_LOG1P
        return dlog(dadd(D64_ONE, x))


@always_inline
def joined[OP: Int](x: D64, y: D64, by: D64) -> D64:
    comptime if OP == OW_ADD:
        return dadd(x, y)
    elif OP == OW_SUB:
        return dsub(x, y)
    elif OP == OW_MUL:
        return dmul(x, y)
    elif OP == OW_DIV:
        return D64_ZERO if deq(y, D64_ZERO) else ddiv(x, y)
    elif OP == OW_OFF:
        return dmul(dsub(x, y), dsub(x, y))
    elif OP == OW_KL:
        return log_ratio(x, y)
    elif OP == OW_POWER:
        return D64_ZERO if deq(x, D64_ZERO) else dpow(x, y)
    elif OP == OW_GREATEST:
        return dmax(x, y)
    else:
        comptime assert OP == OW_AXPY
        return dadd(x, dmul(by, y))


@always_inline
def matrix_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step (formats/list_words.mojo)."""
    comptime if KIND == OK_FILL:
        u.store(q.a0 + t, UInt64(q.a1))
    elif KIND == OK_FILL_INTS:
        i.store(q.a0 + t, Int32(q.a1))
    elif KIND == OK_FOLD:
        var runs = (q.a1 + OT_FOLD - 1) // OT_FOLD
        var list = t // runs
        var first = (t - list * runs) * OT_FOLD
        var at = q.a0 + list * q.a1
        var acc = u.load(at + first)
        for k in range(first + 1, min(first + OT_FOLD, q.a1)):  # the run's numbers
            comptime if BITS == 1:
                acc = dmax(acc, u.load(at + k))
            else:
                acc = dadd(acc, u.load(at + k))
        u.store(q.a2 + t, acc)
    elif KIND == OK_MAP:
        u.store(q.a1 + t, mapped[BITS](u.load(q.a0 + t)))
    elif KIND == OK_WITH:
        comptime OP = BITS % OW_ONE
        var y = u.load(q.a1 + (0 if BITS >= OW_ONE else t))
        var by = D64_ZERO
        comptime if OP == OW_AXPY:
            by = u.load(q.a3)
        u.store(q.a2 + t, joined[OP](u.load(q.a0 + t), y, by))
    elif KIND == OK_TURN:
        var row = t // q.a2
        u.store(q.a1 + t, u.load(q.a0 + (t - row * q.a2) * q.a3 + row))
    elif KIND == OK_PRODUCT:
        var row = t // q.a4
        var x = q.a0 + row * q.a5
        var y = q.a1 + (t - row * q.a4) * q.a5
        var acc = D64_ZERO
        for k in range(q.a5):  # the inner axis
            acc = dadd(acc, dmul(u.load(x + k), u.load(y + k)))
        u.store(q.a2 + t, acc)
    elif KIND == OK_SQUARES:
        var row = t // q.a3
        var x = q.a0 + row * q.a4
        var y = q.a1 + (t - row * q.a3) * q.a4
        var acc = D64_ZERO
        for k in range(q.a4):  # the coordinates
            var gap = dsub(u.load(x + k), u.load(y + k))
            acc = dadd(acc, dmul(gap, gap))
        u.store(q.a2 + t, acc)
    elif KIND == OK_CHECK:
        var x = u.load(q.a0 + t)
        if (x & D64_INF) == D64_INF:
            i.raise_to(OF_NUMBER, Int32(1))
        comptime if BITS == 1:
            if dlt(x, D64_ZERO):
                i.raise_to(OF_NEGATIVE, Int32(1))
    elif KIND == OK_OUTER:
        var row = t // q.a3
        var x = u.load(q.a0 + row)
        var y = u.load(q.a1 + t - row * q.a3)
        u.store(q.a2 + t, dadd(x, y) if BITS == 1 else dmul(x, y))
    elif KIND == OK_BLOCK:
        var row = t // q.a3
        var column = t - row * q.a3
        if row < q.a4 and column < q.a5:
            u.store(q.a1 + t, u.load(q.a0 + row * q.a5 + column))
        else:
            u.store(q.a1 + t, u.load(q.a6 + (1 if row >= q.a4 and column >= q.a5 else 0)))
    elif KIND == OK_LABELS:
        var row = t // q.a3
        var other = i.load(q.a2 + t - row * q.a3)
        if other != Int32(-1) and i.load(q.a1 + row) != other:
            u.store(q.a0 + t, dmax(u.load(q.a0 + t), u.load(q.a4)))
    elif KIND == OK_NORMAL:
        u.store(q.a0 + t, dfrom_f32(rs_normal_at(rs_stream(UInt64(q.a1), UInt64(0)), UInt64(t), Float32(0), Float32(1))))
    elif KIND == OK_UNIT:
        u.store(q.a4 + t, ddiv(u.load(q.a0 + t), dsqrt(u.load(q.a1 + t % q.a3))))
    elif KIND == OK_LEAST:
        var at = q.a0 + t * q.a3
        var least = u.load(at)
        var which = 0
        for k in range(1, q.a3):  # the row's numbers
            if dlt(u.load(at + k), least):
                least = u.load(at + k)
                which = k
        i.store(q.a2 + t, Int32(which))
    elif KIND == OK_MOVE:
        var row = t // q.a5
        var k = t - row * q.a5
        var known = Int(i.load(q.a2 + row)) * q.a5 + k
        u.store(q.a4 + t, dadd(u.load(q.a0 + t), dsub(u.load(q.a1 + known), u.load(q.a3 + known))))
    else:
        comptime assert False, "no step of a list or a matrix"
