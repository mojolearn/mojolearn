# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The user-model evaluator's arithmetic words (lane nf-usermodels, 2026-12-01): the certified seams of
checks/numerics.mojo, nothing else, so the host column and every device kernel round word for word alike.

    add, sub, mul, div   `_nd_add`, `_nd_sub`, `_nd_mul` (`identical_mul`, never fused), `_nd_div`
    the functions        `identical_exp`, `_log`, `_sqrt`, `_sigmoid`, `_softplus`, `_tanh`, `_sin`, `_cos`,
                         `_erf`, `_pow`, each flushed (`ftz`)

THE FOLD ORDER OF A SUM (every reduction and every matrix product of a plan): term k of a sum over k < K goes into
partial (k mod 4) in ascending k, and the partials combine as (p0 + p1) + (p2 + p3). It is the Bayesian family's order
(bayes/common.mojo), so a user model and a built-in model sum the same way. An adjoint that several elements of a
broadcast send to one word is added into that word in ascending row-major order of the sending elements (a stated
sequential order: one thread runs a whole evaluation).

Module state: none.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, _nd_add, _nd_sub, _nd_mul, _nd_div, identical_exp, identical_log, identical_sqrt, identical_sigmoid,
    identical_softplus, identical_tanh, identical_sin, identical_cos, identical_erf, identical_pow,
)

comptime UF32P = MutPointer[Float32, MutAnyOrigin]

#: 2 / sqrt(pi) (the derivative of erf at 0), the float32 word nearest
comptime UM_TWO_OVER_SQRT_PI = Float32(1.1283791670955126)


@always_inline
def ufp(addr: Int) -> UF32P:
    """A float32 pointer at a host or device address."""
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def word_int(x: Float32) -> Int:
    """The int32 a plan word holds (usermodel/words.mojo: integers are stored as their bit patterns)."""
    return Int(bitcast[DType.int32](x))


@always_inline
def int_word(v: Int) -> Float32:
    return bitcast[DType.float32](Int32(v))


@always_inline
def uadd(a: Float32, b: Float32) -> Float32:
    return _nd_add(a, b)


@always_inline
def usub(a: Float32, b: Float32) -> Float32:
    return _nd_sub(a, b)


@always_inline
def umul(a: Float32, b: Float32) -> Float32:
    return _nd_mul(a, b)


@always_inline
def udiv(a: Float32, b: Float32) -> Float32:
    return _nd_div(a, b)


@always_inline
def uexp(x: Float32) -> Float32:
    return ftz(identical_exp(x))


@always_inline
def ulog(x: Float32) -> Float32:
    return ftz(identical_log(x))


@always_inline
def usqrt(x: Float32) -> Float32:
    return ftz(identical_sqrt(x))


@always_inline
def usigm(x: Float32) -> Float32:
    return ftz(identical_sigmoid(x))


@always_inline
def usofp(x: Float32) -> Float32:
    return ftz(identical_softplus(x))


@always_inline
def utanh(x: Float32) -> Float32:
    return ftz(identical_tanh(x))


@always_inline
def usin(x: Float32) -> Float32:
    return ftz(identical_sin(x))


@always_inline
def ucos(x: Float32) -> Float32:
    return ftz(identical_cos(x))


@always_inline
def uerf(x: Float32) -> Float32:
    return ftz(identical_erf(x))


@always_inline
def upow(x: Float32, p: Float32) -> Float32:
    return ftz(identical_pow(x, p))


@always_inline
def ufold4(p0: Float32, p1: Float32, p2: Float32, p3: Float32) -> Float32:
    """The four partials of a sum combined in the stated order (p0 + p1) + (p2 + p3)."""
    return uadd(uadd(p0, p1), uadd(p2, p3))
