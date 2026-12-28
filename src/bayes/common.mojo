# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Bayesian sampling family's arithmetic words (lane nf-mcmc, 2026-12-01).

Every float32 operation of the samplers goes through these helpers, on the host column and in every device kernel,
so the two columns round the same way word for word:

    add, sub     IEEE add / subtract, then `ftz` (a subnormal result becomes its signed zero on every column)
    mul          `identical_mul`: the correctly rounded product, never fused into a neighbouring add
    div          `identical_div` (portable division under IDENTICAL)
    ex, lg, l1p  `identical_exp`, `identical_log`, `identical_log1p` (the portable transcendental functions)
    sq           `identical_sqrt`
    sigm, sofp   `identical_sigmoid`, `identical_softplus`

Products feeding sums are always `mul` then `add`: no fused multiply-add on any column.

THE FOLD ORDER OF A SUM (stated once, used everywhere): a sum over i = 0 .. n-1 is folded into four running partial
sums, term i into partial (i mod 4) in ascending i, and the four partials are combined as (p0 + p1) + (p2 + p3).
`dot4` and `sum4` spell it. The order is the same on every column because every column runs this body.

Module state: none.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_mul, identical_div, identical_exp, identical_log, identical_log1p, identical_sqrt,
    identical_sigmoid, identical_softplus,
)

comptime F32P = MutPointer[Float32, MutAnyOrigin]
comptime I64P = MutPointer[Int64, MutAnyOrigin]
comptime F64P = MutPointer[Float64, MutAnyOrigin]
#: float64 values held as their IEEE words (core/d64_words.mojo): the diagnostics' host loop and device kernel
comptime U64P = MutPointer[UInt64, MutAnyOrigin]

#: +infinity and the canonical quiet NaN as float32 words
comptime BAYES_INF_BITS: UInt32 = 0x7F800000
comptime BAYES_NAN_BITS: UInt32 = 0x7FC00000


@always_inline
def fp(addr: Int) -> F32P:
    """A float32 pointer at a host or device address."""
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def i64p(addr: Int) -> I64P:
    """An int64 pointer at a host or device address."""
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def u64p(addr: Int) -> U64P:
    """A float64-word pointer at a host or device address."""
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def pinf() -> Float32:
    return bitcast[DType.float32](BAYES_INF_BITS)


@always_inline
def ninf() -> Float32:
    return bitcast[DType.float32](BAYES_INF_BITS | UInt32(0x80000000))


@always_inline
def qnan() -> Float32:
    return bitcast[DType.float32](BAYES_NAN_BITS)


@always_inline
def finite(x: Float32) -> Bool:
    """Neither a NaN nor an infinity (the exponent field is not all ones)."""
    return (bitcast[DType.uint32](x) & UInt32(0x7F800000)) != UInt32(0x7F800000)


@always_inline
def add(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def sub(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


@always_inline
def mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def ex(x: Float32) -> Float32:
    return ftz(identical_exp(x))


@always_inline
def lg(x: Float32) -> Float32:
    return ftz(identical_log(x))


@always_inline
def l1p(x: Float32) -> Float32:
    return ftz(identical_log1p(x))


@always_inline
def sq(x: Float32) -> Float32:
    return ftz(identical_sqrt(x))


@always_inline
def sigm(x: Float32) -> Float32:
    return ftz(identical_sigmoid(x))


@always_inline
def sofp(x: Float32) -> Float32:
    return ftz(identical_softplus(x))


# TOMBSTONE-NOTE (lane w530-t5, 2026-12-20): `lse(a, b)` (logaddexp) moved to core/lse_line.mojo `lse_pair`, the one
# body the CTC recursion shares, statement for statement (no word moves); bayes/samplers.mojo calls it. Code
# recoverable at 5027208c0e.


@always_inline
def fold4(p0: Float32, p1: Float32, p2: Float32, p3: Float32) -> Float32:
    """The four partials of a sum combined in the stated order (p0 + p1) + (p2 + p3)."""
    return add(add(p0, p1), add(p2, p3))


@always_inline
def dot4(a: F32P, b: F32P, n: Int) -> Float32:
    """sum_i a[i] * b[i] in the stated fold order (module docstring)."""
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    var i = 0
    while i + 4 <= n:
        p0 = add(p0, mul(a[unsafe_offset=i], b[unsafe_offset=i]))
        p1 = add(p1, mul(a[unsafe_offset=i + 1], b[unsafe_offset=i + 1]))
        p2 = add(p2, mul(a[unsafe_offset=i + 2], b[unsafe_offset=i + 2]))
        p3 = add(p3, mul(a[unsafe_offset=i + 3], b[unsafe_offset=i + 3]))
        i += 4
    if i < n:
        p0 = add(p0, mul(a[unsafe_offset=i], b[unsafe_offset=i]))
    if i + 1 < n:
        p1 = add(p1, mul(a[unsafe_offset=i + 1], b[unsafe_offset=i + 1]))
    if i + 2 < n:
        p2 = add(p2, mul(a[unsafe_offset=i + 2], b[unsafe_offset=i + 2]))
    return fold4(p0, p1, p2, p3)


@always_inline
def dot4s(a: F32P, sa: Int, b: F32P, n: Int) -> Float32:
    """sum_i a[i * sa] * b[i] (a strided first operand: a matrix column), the same fold order."""
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    var i = 0
    while i + 4 <= n:
        p0 = add(p0, mul(a[i * sa], b[i]))
        p1 = add(p1, mul(a[(i + 1) * sa], b[i + 1]))
        p2 = add(p2, mul(a[(i + 2) * sa], b[i + 2]))
        p3 = add(p3, mul(a[(i + 3) * sa], b[i + 3]))
        i += 4
    if i < n:
        p0 = add(p0, mul(a[i * sa], b[i]))
    if i + 1 < n:
        p1 = add(p1, mul(a[(i + 1) * sa], b[i + 1]))
    if i + 2 < n:
        p2 = add(p2, mul(a[(i + 2) * sa], b[i + 2]))
    return fold4(p0, p1, p2, p3)


@always_inline
def wdot4(w: F32P, a: F32P, b: F32P, n: Int) -> Float32:
    """sum_i (w[i] * a[i]) * b[i] in the stated fold order (the product w a rounded first)."""
    var p0 = Float32(0.0)
    var p1 = Float32(0.0)
    var p2 = Float32(0.0)
    var p3 = Float32(0.0)
    var i = 0
    while i + 4 <= n:
        p0 = add(p0, mul(mul(w[unsafe_offset=i], a[unsafe_offset=i]), b[unsafe_offset=i]))
        p1 = add(p1, mul(mul(w[unsafe_offset=i + 1], a[unsafe_offset=i + 1]), b[unsafe_offset=i + 1]))
        p2 = add(p2, mul(mul(w[unsafe_offset=i + 2], a[unsafe_offset=i + 2]), b[unsafe_offset=i + 2]))
        p3 = add(p3, mul(mul(w[unsafe_offset=i + 3], a[unsafe_offset=i + 3]), b[unsafe_offset=i + 3]))
        i += 4
    if i < n:
        p0 = add(p0, mul(mul(w[unsafe_offset=i], a[unsafe_offset=i]), b[unsafe_offset=i]))
    if i + 1 < n:
        p1 = add(p1, mul(mul(w[unsafe_offset=i + 1], a[unsafe_offset=i + 1]), b[unsafe_offset=i + 1]))
    if i + 2 < n:
        p2 = add(p2, mul(mul(w[unsafe_offset=i + 2], a[unsafe_offset=i + 2]), b[unsafe_offset=i + 2]))
    return fold4(p0, p1, p2, p3)


@always_inline
def copyv(dst: F32P, src: F32P, n: Int):
    for i in range(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i]


@always_inline
def zerov(dst: F32P, n: Int):
    for i in range(n):
        dst[unsafe_offset=i] = Float32(0.0)
