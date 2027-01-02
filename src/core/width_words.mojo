# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ELEMENT WORD OF A BODY WRITTEN ONCE FOR TWO WIDTHS (lane w874, 2026-12-25). The word W of such a body is a
compile-time parameter, one of two:

  DType.float32   a float32: checks/numerics.mojo's operations, each result flushed (`ftz`), no product fused.
  DType.uint64    a binary64 held in a 64-bit word: core/d64_words.mojo's operations (the double unit on the host, NVIDIA
                  and AMD, correctly rounded integer arithmetic on Apple, whose kernels hold no float64). Nothing is
                  flushed; a published NaN is the one canonical word (`ucanon`).

The word is chosen by `comptime if`: an instance holds no trace of the other width, no branch and no call.

core/lse_line.mojo (log-sum-exp and softmax) and core/fold32.mojo (the slots' tree) are written over these words. The
user-model evaluator (usermodel/eval.mojo) reads `unum`, the sign, the comparisons, `uexp` and `ulog` here (they stood in
usermodel/arith.mojo, which a core module may not import; moved unchanged) and takes its add, subtract, multiply and divide
from usermodel/arith.mojo: those flush their operands too, which `uplus`, `uminus`, `utimes` and `uover` here do not, their
callers' operands being flushed already.

`@always_inline` bodies only: no launch, no allocation, no state. A second binary that compiles this file holds nothing.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log, identical_log1p, identical_mul, identical_mul_add, identical_sqrt,
)
from core.d64_words import (
    D64_INF, D64_NAN, D64_NEG_INF, dabs, dadd, dcanon, ddiv, deq, dexp, dfma, dgt, disnan, dle, dlog, dlt, dmul, dneg, dsqrt, dsub,
)
from core.special_d64 import sd_log1p


# ---------------------------------------------------------------- numbers


@always_inline
def unum[W: DType, X: Float32]() -> Scalar[W]:
    """The number X, exact in either word, made at compile time."""
    comptime if W == DType.uint64:
        comptime word = bitcast[DType.uint64](Float64(X))
        return rebind[Scalar[W]](word)
    else:
        return rebind[Scalar[W]](X)


@always_inline
def upos_inf[W: DType]() -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](D64_INF)
    else:
        return rebind[Scalar[W]](bitcast[DType.float32](UInt32(0x7F800000)))


@always_inline
def uneg_inf[W: DType]() -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](D64_NEG_INF)
    else:
        return rebind[Scalar[W]](bitcast[DType.float32](UInt32(0xFF800000)))


@always_inline
def unan[W: DType]() -> Scalar[W]:
    """The quiet NaN, one word on every vendor."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](D64_NAN)
    else:
        return rebind[Scalar[W]](bitcast[DType.float32](UInt32(0x7FC00000)))


# ---------------------------------------------------------------- comparisons (false for a NaN, the two zeros equal)


@always_inline
def ule[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    """a <= b."""
    comptime if W == DType.uint64:
        return dle(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return rebind[Float32](a) <= rebind[Float32](b)


@always_inline
def uge[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return dle(rebind[UInt64](b), rebind[UInt64](a))
    else:
        return rebind[Float32](a) >= rebind[Float32](b)


@always_inline
def ugt[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return dgt(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return rebind[Float32](a) > rebind[Float32](b)


@always_inline
def ult[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return dlt(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return rebind[Float32](a) < rebind[Float32](b)


@always_inline
def ueq[W: DType](a: Scalar[W], b: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return deq(rebind[UInt64](a), rebind[UInt64](b))
    else:
        return rebind[Float32](a) == rebind[Float32](b)


@always_inline
def uisnan[W: DType](x: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return disnan(rebind[UInt64](x))
    else:
        return rebind[Float32](x) != rebind[Float32](x)


# ---------------------------------------------------------------- a word read, and a word published


@always_inline
def uflush[W: DType](x: Scalar[W]) -> Scalar[W]:
    """A word as a body reads it: a float32 flushed, a binary64 as it is."""
    comptime if W == DType.uint64:
        return x
    else:
        return rebind[Scalar[W]](ftz(rebind[Float32](x)))


@always_inline
def ucanon[W: DType](x: Scalar[W]) -> Scalar[W]:
    """A result as a body publishes it: a binary64 NaN as the one canonical word, a float32 as it is."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dcanon(rebind[UInt64](x)))
    else:
        return x


# ---------------------------------------------------------------- arithmetic (the operands flushed already)


@always_inline
def uneg[W: DType](x: Scalar[W]) -> Scalar[W]:
    """-x: the sign bit turned (exact)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dneg(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](-rebind[Float32](x))


@always_inline
def uabs[W: DType](x: Scalar[W]) -> Scalar[W]:
    """|x| by clearing the sign bit (exact; -0.0 gives +0.0)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dabs(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](bitcast[DType.float32](bitcast[DType.uint32](rebind[Float32](x)) & UInt32(0x7FFFFFFF)))


@always_inline
def uplus[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dadd(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](ftz(rebind[Float32](a) + rebind[Float32](b)))


@always_inline
def uminus[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsub(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](ftz(rebind[Float32](a) - rebind[Float32](b)))


@always_inline
def utimes[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dmul(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](ftz(identical_mul(rebind[Float32](a), rebind[Float32](b))))


@always_inline
def uover[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](ddiv(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](ftz(identical_div(rebind[Float32](a), rebind[Float32](b))))


@always_inline
def ufma[W: DType](a: Scalar[W], b: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    """a b + c in one rounding."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dfma(rebind[UInt64](a), rebind[UInt64](b), rebind[UInt64](c)))
    else:
        return rebind[Scalar[W]](ftz(identical_mul_add(rebind[Float32](a), rebind[Float32](b), rebind[Float32](c))))


@always_inline
def uroot[W: DType](x: Scalar[W]) -> Scalar[W]:
    """The square root, correctly rounded."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsqrt(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_sqrt(rebind[Float32](x))))


@always_inline
def uexp[W: DType](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dexp(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_exp(rebind[Float32](x))))


@always_inline
def ulog[W: DType](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dlog(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_log(rebind[Float32](x))))


@always_inline
def ulog1p[W: DType](x: Scalar[W]) -> Scalar[W]:
    """log(1 + x), with x's own digits where x is small."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sd_log1p(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_log1p(rebind[Float32](x))))
