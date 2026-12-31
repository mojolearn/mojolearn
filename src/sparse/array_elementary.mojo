# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTIONS OF EACH NUMBER A SPARSE MATRIX STORES (audit w1238a, 2026-12-31): the eighteen scipy.sparse's types have as methods,
those of 0 at 0, so that a cell without an entry stays one. Each is a body the core has over binary64 words (core/special_d64.mojo,
core/special_elem_d64.mojo, core/hyperbolic_d64.mojo, core/atan_d64.mojo, core/soft_f64.mojo), or one line over them; a float32 matrix'
numbers widen exactly and the answer is rounded once, so every column has the same words.

Edges are NumPy's: outside its domain a function answers a NaN; arctanh is an infinity at 1 and -1; the sign of a zero stays.
No launch, no allocation, no state."""
from std.memory import bitcast
from core.atan_d64 import datan2_words
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_SIGN, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfloor, dgt, disnan, dlt, dmul, dneg, dsqrt,
    dsub,
)
from core.hyperbolic_d64 import _asinh, _sinh
from core.soft_f64 import sf64_tanh
from core.special_d64 import sd_expm1, sd_log1p
from core.special_elem_d64 import sx_sincos

comptime EL_SIN = 0
comptime EL_TAN = 1
comptime EL_ARCSIN = 2
comptime EL_ARCTAN = 3
comptime EL_SINH = 4
comptime EL_TANH = 5
comptime EL_ARCSINH = 6
comptime EL_ARCTANH = 7
comptime EL_RINT = 8
comptime EL_SIGN = 9
comptime EL_EXPM1 = 10
comptime EL_LOG1P = 11
comptime EL_DEG2RAD = 12
comptime EL_RAD2DEG = 13
comptime EL_FLOOR = 14
comptime EL_CEIL = 15
comptime EL_TRUNC = 16
comptime EL_SQRT = 17
comptime ELEMENTARY_COUNT = 18

#: pi / 180 and 180 / pi, NumPy's factors
comptime _RADIANS = bitcast[DType.uint64](Float64(0.017453292519943295))
comptime _DEGREES = bitcast[DType.uint64](Float64(57.29577951308232))


@always_inline
def _signed(size: D64, x: D64) -> D64:
    """`size`, not below 0, with the sign of x."""
    return size | (x & D64_SIGN)


@always_inline
def elementary[KIND: Int](x: D64) -> D64:
    """Function KIND (EL_*) of x."""
    comptime if KIND == EL_SIN:
        return x if deq(x, D64_ZERO) else sx_sincos(x)[0]
    elif KIND == EL_TAN:
        if deq(x, D64_ZERO):
            return x
        var both = sx_sincos(x)
        return ddiv(both[0], both[1])
    elif KIND == EL_ARCSIN:
        # the angle of (sqrt((1 - x) (1 + x)), x)
        if disnan(x) or dgt(dabs(x), D64_ONE):
            return D64_NAN
        return datan2_words(x, dsqrt(dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))))
    elif KIND == EL_ARCTAN:
        return datan2_words(x, D64_ONE)
    elif KIND == EL_SINH:
        return x if deq(x, D64_ZERO) else _sinh(x)
    elif KIND == EL_TANH:
        return sf64_tanh(x)
    elif KIND == EL_ARCSINH:
        return x if deq(x, D64_ZERO) else _asinh(x)
    elif KIND == EL_ARCTANH:
        # 1/2 log((1 + s) / (1 - s)) = 1/2 log1p(2 s / (1 - s)), s = |x|
        var s = dabs(x)
        if disnan(x) or dgt(s, D64_ONE):
            return D64_NAN
        return _signed(dmul(D64_HALF, sd_log1p(ddiv(dmul(D64_TWO, s), dsub(D64_ONE, s)))), x)
    elif KIND == EL_RINT:
        # to the nearest whole number, a half to the even one
        if disnan(x):
            return D64_NAN
        var s = dabs(x)
        var below = dfloor(s)
        var rest = dsub(s, below)
        var up = dgt(rest, D64_HALF)
        if deq(rest, D64_HALF):
            var half = dmul(below, D64_HALF)
            up = not deq(dfloor(half), half)
        return _signed(dadd(below, D64_ONE) if up else below, x)
    elif KIND == EL_SIGN:
        if disnan(x):
            return D64_NAN
        return D64_ZERO if deq(x, D64_ZERO) else _signed(D64_ONE, x)
    elif KIND == EL_EXPM1:
        return x if deq(x, D64_ZERO) else sd_expm1(x)
    elif KIND == EL_LOG1P:
        return x if deq(x, D64_ZERO) else sd_log1p(x)
    elif KIND == EL_DEG2RAD:
        return dmul(x, _RADIANS)
    elif KIND == EL_RAD2DEG:
        return dmul(x, _DEGREES)
    elif KIND == EL_FLOOR:
        return dfloor(x)
    elif KIND == EL_CEIL:
        return dneg(dfloor(dneg(x)))
    elif KIND == EL_TRUNC:
        return D64_NAN if disnan(x) else _signed(dfloor(dabs(x)), x)
    else:
        comptime assert KIND == EL_SQRT, "sparse/array_elementary.mojo: a function"
        if dlt(x, D64_ZERO):
            return D64_NAN
        return dsqrt(x)
