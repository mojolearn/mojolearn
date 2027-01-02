# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_decomp/eigh_tridiag_cells.mojo'S OPERATIONS OVER THE WORD W (lane S10e, 2027-01-02; in core since lane w1479: x_decomp, decomposition and dmd
read them): W is DType.float32, where each function below is that file's own (`tf_*`; `tf_ldexp` and `td_pow2_exponent` are core/width_num.mojo's) or the language's `max` and `min`, or DType.uint64, a binary64 number in 64 bits, where it is core/d64_words.mojo's. The
arguments are words, so a caller of float32 numbers names no W. A body over W writes `-x` as `uneg(x)` and `<` as `ult` (core/width_words.mojo): on two
binary64 words held as integers the language's own compile and are wrong.

`@always_inline` bodies of values: no launch, no allocation, no state. Unsafe memory operations: none."""
from core.width_num import (
    Num, d64_ldexp, d64_pow2_exponent, neps, nfix, nint, nlarger, nsmaller, td_pow2_exponent, tf_ldexp, tn_fma, tn_sqrt,
)
from core.width_words import uge, ugt, uminus, uneg, uover, uplus, utimes

#: a caller's words, a kernel's argument (of float32: x_decomp/cells.mojo F32Ptr)
comptime WordPtr[W: DType] = MutPointer[Scalar[W], MutAnyOrigin]


@always_inline
def tw_int[W: DType](i: Int) -> Scalar[W]:
    """A whole number as a word."""
    return nint[W](i).w


@always_inline
def tw_fix[W: DType, X: Float64]() -> Scalar[W]:
    """The number X, rounded to the word when it is compiled."""
    return nfix[W, X]().w


@always_inline
def tw_eps[W: DType]() -> Scalar[W]:
    """2^-23 or 2^-52."""
    return neps[W]().w


@always_inline
def tw_max[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return nlarger(Num[W](a), Num[W](b)).w


@always_inline
def tw_min[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return nsmaller(Num[W](a), Num[W](b)).w


@always_inline
def tw_add[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return uplus(a, b)


@always_inline
def tw_sub[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return uminus(a, b)


@always_inline
def tw_mul[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return utimes(a, b)


@always_inline
def tw_nmul[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    """-(a b)."""
    return uneg(utimes(a, b))


@always_inline
def tw_from_zero[W: DType](x: Scalar[W]) -> Scalar[W]:
    """0 - x: -x, and +0 of either zero (float32: the language's own, not flushed)."""
    comptime if W == DType.uint64:
        return uminus(tw_int[W](0), x)
    else:
        return rebind[Scalar[W]](Float32(0.0) - rebind[Float32](x))


@always_inline
def tw_div[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    return uover(a, b)


@always_inline
def tw_fma[W: DType](a: Scalar[W], b: Scalar[W], c: Scalar[W]) -> Scalar[W]:
    """a b + c, one rounding."""
    return tn_fma(Num[W](a), Num[W](b), Num[W](c)).w


@always_inline
def tw_sqrt[W: DType](a: Scalar[W]) -> Scalar[W]:
    return tn_sqrt(Num[W](a)).w


@always_inline
def tw_ldexp[W: DType](x: Scalar[W], k: Int) -> Scalar[W]:
    """x 2^k (`tf_ldexp`, `d64_ldexp`)."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](d64_ldexp(rebind[UInt64](x), k))
    else:
        return rebind[Scalar[W]](tf_ldexp(rebind[Float32](x), k))


@always_inline
def tw_pow2_exponent[W: DType](m: Scalar[W]) -> Int:
    """k with m 2^k in [1, 2) (`td_pow2_exponent`, `d64_pow2_exponent`)."""
    comptime if W == DType.uint64:
        return d64_pow2_exponent(rebind[UInt64](m))
    else:
        return td_pow2_exponent(rebind[Float32](m))


@always_inline
def tw_house[W: DType](alpha: Scalar[W], xn2: Scalar[W]) -> SIMD[W, 4]:
    """LAPACK larfg from alpha = x[0] and xn2 = ||x[1:]||^2: (beta, tau, scale = 1 / (alpha - beta), 0); xn2 = 0 is the identity (tau 0). The body of
    x_decomp/eigh_tridiag_cells.mojo `_td_house`."""
    var t = tw_int[W](0)
    var beta = alpha
    var scale = tw_int[W](0)
    if ugt(xn2, tw_int[W](0)):
        var nrm = tw_sqrt(tw_fma(alpha, alpha, xn2))
        beta = uneg(nrm) if uge(alpha, tw_int[W](0)) else nrm
        t = tw_div(tw_sub(beta, alpha), beta)
        scale = tw_div(tw_int[W](1), tw_sub(alpha, beta))
    return SIMD[W, 4](beta, t, scale, tw_int[W](0))
