# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HYPERBOLIC SINE AND ITS INVERSE over binary64 words, one body for the host and every kernel (out of core/contin_d64.mojo,
unchanged, by audit w1238a, 2026-12-31: the sparse matrix types read them too, and not the continuous laws). A leaf: no state, no
launch."""
from std.memory import bitcast
from core.d64_words import D64, D64_HALF, D64_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, dlog, dlt, dmul, dneg, dsqrt
from core.special_d64 import sd_expm1, sd_log1p

comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _E8 = bitcast[DType.uint64](Float64(1.0e8))


@always_inline
def _sinh(x: D64) -> D64:
    """sinh through expm1, so a small x keeps its digits; +-inf where e^|x| overflows."""
    var e = sd_expm1(dabs(x))
    var v = e if deq(e, D64_INF) else dmul(D64_HALF, dadd(e, ddiv(e, dadd(e, D64_ONE))))
    return dneg(v) if dlt(x, D64_ZERO) else v


@always_inline
def _asinh(x: D64) -> D64:
    """asinh through log1p, so a small x keeps its digits; log(2 |x|) past 1e8."""
    var ax = dabs(x)
    var v: D64
    if dgt(ax, _E8):
        v = dadd(dlog(ax), _LN2)
    else:
        var x2 = dmul(ax, ax)
        v = sd_log1p(dadd(ax, ddiv(x2, dadd(D64_ONE, dsqrt(dadd(D64_ONE, x2))))))
    return dneg(v) if dlt(x, D64_ZERO) else v
