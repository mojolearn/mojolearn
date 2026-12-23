# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DOUBLE-WORD ARITHMETIC over binary64 words (lane w766, 2026-12-23): a number is the unevaluated sum of two words, the
second below half a unit in the last place of the first (T. J. Dekker 1971, D. E. Knuth's two-sum), some 31 digits. It
serves the series of core's special functions whose terms cancel: a sum that loses 16 digits still answers a float64.
Every operation is add, subtract, multiply, divide or one fused multiply-add of core/d64_words.mojo, so the same words on
every column. Finite operands only (an infinity leaves a NaN in the low word). No state, no launch."""
from core.d64_words import D64, D64_ZERO, dadd, ddiv, dfma, dmul, dneg, dsub

#: a double-word number: (high, low)
comptime DD = SIMD[DType.uint64, 2]


@always_inline
def dd_of(x: D64) -> DD:
    return DD(x, D64_ZERO)


@always_inline
def dd_two_sum(a: D64, b: D64) -> DD:
    """a + b exactly."""
    var s = dadd(a, b)
    var t = dsub(s, a)
    return DD(s, dadd(dsub(a, dsub(s, t)), dsub(b, t)))


@always_inline
def _renorm(a: D64, b: D64) -> DD:
    """a + b exactly, |a| >= |b|."""
    var s = dadd(a, b)
    return DD(s, dsub(b, dsub(s, a)))


@always_inline
def dd_add(a: DD, b: DD) -> DD:
    var s = dd_two_sum(a[0], b[0])
    var t = dd_two_sum(a[1], b[1])
    var r = _renorm(s[0], dadd(s[1], t[0]))
    return _renorm(r[0], dadd(r[1], t[1]))


@always_inline
def dd_neg(a: DD) -> DD:
    return DD(dneg(a[0]), dneg(a[1]))


@always_inline
def dd_mul(a: DD, b: DD) -> DD:
    var p = dmul(a[0], b[0])
    var e = dfma(a[0], b[0], dneg(p))
    e = dadd(e, dadd(dmul(a[0], b[1]), dmul(a[1], b[0])))
    return _renorm(p, e)


@always_inline
def dd_mul_d(a: DD, b: D64) -> DD:
    var p = dmul(a[0], b)
    var e = dadd(dfma(a[0], b, dneg(p)), dmul(a[1], b))
    return _renorm(p, e)


@always_inline
def dd_div(a: DD, b: DD) -> DD:
    var q1 = ddiv(a[0], b[0])
    var r = dd_add(a, dd_neg(dd_mul_d(b, q1)))
    var q2 = ddiv(r[0], b[0])
    r = dd_add(r, dd_neg(dd_mul_d(b, q2)))
    var q3 = ddiv(r[0], b[0])
    var q = _renorm(q1, q2)
    return dd_add(q, dd_of(q3))


@always_inline
def dd_scale(a: DD, power: D64) -> DD:
    """a times a power of two."""
    return DD(dmul(a[0], power), dmul(a[1], power))
