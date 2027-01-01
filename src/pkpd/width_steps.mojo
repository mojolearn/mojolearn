# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SCALAR OPERATIONS OF AN INTEGRATION'S STEP OVER THE WORD W (lane S10, 2027-01-01), so that a step is written once for
float32 and float64 (pkpd/ode_bodies.mojo's explicit pairs, optimize/ivp_body.mojo's loop over the steps):

  DType.float32   core/pinned_scalar.mojo's `pk_*`, the operations the steps have always been made of, and nothing else
  DType.uint64    a binary64 number in 64 bits: core/d64_words.mojo's (the double unit on the host, NVIDIA and AMD, correctly
                  rounded integer arithmetic on Apple, whose kernels hold no float64). Nothing is flushed

W is chosen by `comptime if`: an instance holds no trace of the other width, no branch and no call. The comparisons are
core/width_words.mojo's (`ult`, `ugt`, `ueq`, ..): words of binary64 are never compared as integers.

WHY BESIDE usermodel/arith.mojo, whose `uadd` .. `upow` are over the same two words: a step is made of fused multiply-adds
(`ofma`, one rounding), its maximum and minimum keep the operand that `pk_max` and `pk_min` keep, and the pharmacometric
libraries, which compile the steps, do not compile the program evaluator.

`@always_inline` bodies of values: no launch, no allocation, no state; a second binary that compiles this file holds nothing."""
from std.memory import bitcast
from core.d64_words import D64, dadd, ddiv, dfma, dfrom_int, dmul, dpow, dsqrt, dsub, dto_int, dv, dw
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_pow, pk_q, pk_s, pk_sqrt
from core.rk_tableau import rk_number
from core.width_words import uabs, uge, ugt, ule, ult
from pkpd.scalar_steps import pk_ulp_next

#: the address of words W, as a kernel and a host task are given it
comptime WPtr[W: DType] = MutPointer[Scalar[W], MutAnyOrigin]

#: the exponent's bits: all of them set in an infinity and in a NaN
comptime _EXPONENT64 = UInt64(0x7FF0000000000000)
comptime _EXPONENT32 = UInt32(0x7F800000)


@always_inline
def onum[W: DType, X: Float64]() -> Scalar[W]:
    """The number X as the word nearest it, made at compile time."""
    return rk_number[W, X]()


@always_inline
def oint[W: DType](i: Int) -> Scalar[W]:
    """A count as a word."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dfrom_int(i))
    else:
        return rebind[Scalar[W]](Float32(i))


@always_inline
def ocount[W: DType](x: Scalar[W]) -> Int:
    """The count a word holds (`oint`'s)."""
    comptime if W == DType.uint64:
        return dto_int(rebind[D64](x))
    else:
        return Int(rebind[Float32](x))


@always_inline
def oa[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dadd(rebind[D64](a), rebind[D64](b)))
    else:
        return rebind[Scalar[W]](pk_a(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def os[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsub(rebind[D64](a), rebind[D64](b)))
    else:
        return rebind[Scalar[W]](pk_s(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def om[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dmul(rebind[D64](a), rebind[D64](b)))
    else:
        return rebind[Scalar[W]](pk_m(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def oq[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](ddiv(rebind[D64](a), rebind[D64](b)))
    else:
        return rebind[Scalar[W]](pk_q(rebind[Float32](a), rebind[Float32](b)))


@always_inline
def ofma[W: DType](a: Scalar[W], b: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    """a * b + c, one rounding."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dfma(rebind[D64](a), rebind[D64](b), rebind[D64](c)))
    else:
        return rebind[Scalar[W]](pk_fma(rebind[Float32](a), rebind[Float32](b), rebind[Float32](c)))


@always_inline
def osqrt[W: DType](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsqrt(rebind[D64](x)))
    else:
        return rebind[Scalar[W]](pk_sqrt(rebind[Float32](x)))


@always_inline
def opow[W: DType](x: Scalar[W], p: Scalar[W]) -> Scalar[W]:
    """x ** p for x > 0."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dpow(rebind[D64](x), rebind[D64](p)))
    else:
        return rebind[Scalar[W]](pk_pow(rebind[Float32](x), rebind[Float32](p)))


@always_inline
def omax[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    """`pk_max`: a where a >= b, else b (b beside a NaN)."""
    return a if uge(a, b) else b


@always_inline
def omin[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    """`pk_min`: a where a <= b, else b (b beside a NaN)."""
    return a if ule(a, b) else b


@always_inline
def ofinite[W: DType](x: Scalar[W]) -> Bool:
    comptime if W == DType.uint64:
        return (rebind[D64](x) & _EXPONENT64) != _EXPONENT64
    else:
        return (bitcast[DType.uint32](rebind[Float32](x)) & _EXPONENT32) != _EXPONENT32


@always_inline
def oulp_next[W: DType](t: Scalar[W]) -> Scalar[W]:
    """nextafter(t, +inf) - t (`pk_ulp_next`), for a t >= 0: an integration's own time is never below 0."""
    comptime if W == DType.uint64:
        var w = rebind[D64](t) & ~UInt64(0x8000000000000000)  # (-0 as 0)
        return rebind[Scalar[W]](dsub(w + UInt64(1), w))
    else:
        return rebind[Scalar[W]](pk_ulp_next(rebind[Float32](t)))


# ---------------------------------------------------------------- the host's numbers


@always_inline
def oword[W: DType](x: Float64) -> Scalar[W]:
    """A number of a request as the word nearest it. HOST ONLY (an Apple kernel holds no float64)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(x))
    else:
        return rebind[Scalar[W]](Float32(x))


@always_inline
def onumber[W: DType](w: Scalar[W]) -> Float64:
    """The number a word holds. HOST ONLY."""
    comptime if W == DType.uint64:
        return dv(rebind[D64](w))
    else:
        return Float64(rebind[Float32](w))
