# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The user-model evaluator's arithmetic words (lane nf-usermodels, 2026-12-01), so the host column and every device
kernel round word for word alike. THE WORD W of an evaluation is a compile-time parameter (lane w763), one of two:

  DType.float32 (the default)   the certified seams of checks/numerics.mojo, nothing else:
    add, sub, mul, div   `_nd_add`, `_nd_sub`, `_nd_mul` (`identical_mul`, never fused), `_nd_div`
    the functions        `identical_exp`, `_log`, `_sqrt`, `_sigmoid`, `_softplus`, `_tanh`, `_sin`, `_cos`,
                         `_erf`, `_pow`, each flushed (`ftz`)
  DType.uint64                  binary64 in 64-bit words, the cells of the special functions (core/d64_words.mojo: the
                                double unit on the host, NVIDIA and AMD, correctly rounded integer arithmetic on Apple,
                                whose kernels hold no float64):
    add, sub, mul, div   `dadd`, `dsub`, `dmul` (never fused), `ddiv`
    the functions        `dexp`, `dlog`, `dsqrt`, `dpow`, `sd_expit`, `sd_softplus`, `sd_erf`, `sx_sincos`, and
                         `tanh64` with its integer twin `sf64_tanh`; nothing is flushed

The word is chosen by `comptime if`: a float32 evaluation holds no trace of the other, no branch and no call.

THE FOLD ORDER OF A SUM (every reduction and every matrix product of a plan): term k of a sum over k < K goes into
partial (k mod 4) in ascending k, and the partials combine as (p0 + p1) + (p2 + p3). It is the Bayesian family's order
(bayes/common.mojo), so a user model and a built-in model sum the same way. An adjoint that several elements of a
broadcast send to one word is added into that word in ascending row-major order of the sending elements (a stated
sequential order: one thread runs a whole evaluation).

Module state: none.
"""
from std.memory import bitcast
from std.sys.info import is_gpu
from checks.numerics import (
    ftz, _nd_add, _nd_sub, _nd_mul, _nd_div, identical_exp, identical_log, identical_sqrt, identical_sigmoid,
    identical_softplus, identical_tanh, identical_sin, identical_cos, identical_erf, identical_pow,
)
from core.d64_words import dabs, dadd, ddiv, dexp, dgt, dle, dlog, dlt, dmul, dneg, dpow, dsqrt, dsub, dv, dw
from core.soft_f64 import sf64_tanh
from core.special_d64 import sd_erf, sd_expit, sd_softplus
from core.special_elem_d64 import sx_sincos
from core.tails64 import tanh64

comptime UF32P = MutPointer[Float32, MutAnyOrigin]

#: 2 / sqrt(pi) (the derivative of erf at 0), the float32 word nearest, and the binary64 one
comptime UM_TWO_OVER_SQRT_PI = Float32(1.1283791670955126)
comptime UM_TWO_OVER_SQRT_PI64 = bitcast[DType.uint64](Float64(1.1283791670955126))


@always_inline
def ufp(addr: Int) -> UF32P:
    """A float32 pointer at a host or device address."""
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def word_int[W: DType = DType.float32](x: Scalar[W]) -> Int:
    """The integer a plan word holds (usermodel/words.mojo: integers are stored as their bit patterns, an int32 in a
    float32 word, an int64 in a 64-bit one)."""
    comptime assert W == DType.float32 or W == DType.uint64, "an evaluation's word is float32 or uint64"
    comptime if W == DType.uint64:
        return Int(bitcast[DType.int64](rebind[UInt64](x)))
    else:
        return Int(bitcast[DType.int32](rebind[Float32](x)))


@always_inline
def int_word(v: Int) -> Float32:
    return bitcast[DType.float32](Int32(v))


@always_inline
def int_word64(v: Int) -> UInt64:
    """`int_word` for a plan of 64-bit words."""
    return bitcast[DType.uint64](Int64(v))


@always_inline
def unum[W: DType, X: Float32]() -> Scalar[W]:
    """The number X, exact in either word, made at compile time."""
    comptime if W == DType.uint64:
        comptime word = bitcast[DType.uint64](Float64(X))
        return rebind[Scalar[W]](word)
    else:
        return rebind[Scalar[W]](X)


@always_inline
def utwo_over_sqrt_pi[W: DType]() -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](UM_TWO_OVER_SQRT_PI64)
    else:
        return rebind[Scalar[W]](UM_TWO_OVER_SQRT_PI)


@always_inline
def uadd[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dadd(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](_nd_add(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def usub[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsub(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](_nd_sub(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def umul[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dmul(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](_nd_mul(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def udiv[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](ddiv(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](_nd_div(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def uneg[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    """-x: the sign bit turned (exact)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dneg(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](-rebind[Float32](x))


@always_inline
def uabs[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    """|x| by clearing the sign bit (exact; -0.0 gives +0.0)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dabs(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](bitcast[DType.float32](bitcast[DType.uint32](rebind[Float32](x)) & UInt32(0x7FFFFFFF)))


@always_inline
def ule[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Bool:
    """a <= b (this and the three below: false when either is a NaN, and the two zeros are equal)."""
    comptime if W == DType.uint64:
        return dle(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return rebind[Float32](a) <= rebind[Float32](b)


@always_inline
def uge[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return dle(rebind[UInt64](b), rebind[UInt64](a))
    else:
        return rebind[Float32](a) >= rebind[Float32](b)


@always_inline
def ugt[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return dgt(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return rebind[Float32](a) > rebind[Float32](b)


@always_inline
def ult[W: DType = DType.float32](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return dlt(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return rebind[Float32](a) < rebind[Float32](b)


@always_inline
def uexp[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dexp(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_exp(rebind[Float32](x))))


@always_inline
def ulog[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dlog(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_log(rebind[Float32](x))))


@always_inline
def usqrt[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsqrt(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_sqrt(rebind[Float32](x))))


@always_inline
def usigm[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sd_expit(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_sigmoid(rebind[Float32](x))))


@always_inline
def usofp[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sd_softplus(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_softplus(rebind[Float32](x))))


@always_inline
def _tanh_word(x: UInt64) -> UInt64:
    """tanh in binary64: `tanh64` on the host, `sf64_tanh`, that function statement for statement over the integer
    operations, in every kernel (as `dpow` and `dsqrt` are)."""
    comptime if is_gpu():
        return sf64_tanh(x)
    else:
        return dw(tanh64(dv(x)))


@always_inline
def utanh[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](_tanh_word(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_tanh(rebind[Float32](x))))


@always_inline
def usin[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sx_sincos(rebind[UInt64](x))[0])
    else:
        return rebind[Scalar[W]](ftz(identical_sin(rebind[Float32](x))))


@always_inline
def ucos[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sx_sincos(rebind[UInt64](x))[1])
    else:
        return rebind[Scalar[W]](ftz(identical_cos(rebind[Float32](x))))


@always_inline
def uerf[W: DType = DType.float32](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sd_erf(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_erf(rebind[Float32](x))))


@always_inline
def upow[W: DType = DType.float32](x: Scalar[W], p: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dpow(rebind[UInt64](x), rebind[UInt64](p)))
    else:
        return rebind[Scalar[W]](ftz(identical_pow(rebind[Float32](x), rebind[Float32](p))))


@always_inline
def ufold4[W: DType = DType.float32](p0: Scalar[W], p1: Scalar[W], p2: Scalar[W], p3: Scalar[W]) -> Scalar[W]:
    """The four partials of a sum combined in the stated order (p0 + p1) + (p2 + p3)."""
    return uadd(uadd(p0, p1), uadd(p2, p3))
