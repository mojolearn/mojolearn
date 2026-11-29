# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Pharmacometrics numerics (lane pk-ode-1, 2026-11-29): the arithmetic every body of this package shares.

ONE spelling of each operation: the device kernels (pkpd/kernels.mojo, one thread per matrix or per subject) and the
host column (pkpd/pkpd_run.mojo, one task per matrix or subject over the host cores) call the same bodies, so the CPU
and GPU columns agree bit for bit by construction. Every product, quotient and transcendental goes through the
IDENTICAL seams of checks/numerics.mojo and every word through `ftz`; every fold runs its index ascending.

Matrices are COLUMN-MAJOR (`m[i + j * n]`), the layout of `arima/impl/linalg/batched/matrix.mojo` `lu_inverse`, which
this package reuses for every small solve. Every buffer is addressed as (pointer, base offset): no pointer arithmetic,
no struct holding a pointer.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log, identical_mul, identical_mul_add, identical_pow, identical_sqrt,
    identical_cos,
)

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]

#: Largest state count of a subject (compartments plus response states). Cost reasoning: the per-subject workspace
#: grows with n^2 (the BDF Newton matrix, the Pade products) and one thread integrates one subject, so the cap keeps a
#: subject's workspace in the tens of kilobytes; pharmacometric systems (depot, transit chain, central, peripherals,
#: response, target, complex) fit well inside it.
comptime PK_NMAX = 16
#: Largest matrix order the exponential body takes: a state system plus its one input column (the augmented form).
comptime PK_MMAX = PK_NMAX + 1


@always_inline
def pk_m(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def pk_q(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(ftz(a), ftz(b)))


@always_inline
def pk_a(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) + ftz(b))


@always_inline
def pk_s(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def pk_fma(a: Float32, b: Float32, c: Float32) -> Float32:
    """a * b + c, one rounding (the contraction pin of checks/numerics.mojo)."""
    return ftz(identical_mul_add(ftz(a), ftz(b), ftz(c)))


@always_inline
def pk_exp(x: Float32) -> Float32:
    return ftz(identical_exp(ftz(x)))


@always_inline
def pk_log(x: Float32) -> Float32:
    return ftz(identical_log(ftz(x)))


@always_inline
def pk_sqrt(x: Float32) -> Float32:
    return ftz(identical_sqrt(ftz(x)))


@always_inline
def pk_pow(x: Float32, p: Float32) -> Float32:
    """x ** p for x >= 0 (exp(p log x) through the seams; 0 ** p is 0 for p > 0)."""
    return ftz(identical_pow(ftz(x), ftz(p)))


@always_inline
def pk_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def pk_finite(x: Float32) -> Bool:
    return (bitcast[DType.uint32](x) & UInt32(0x7F800000)) != UInt32(0x7F800000)


@always_inline
def pk_abs(x: Float32) -> Float32:
    return x if x >= Float32(0) else -x


@always_inline
def pk_max(a: Float32, b: Float32) -> Float32:
    return a if a >= b else b


@always_inline
def pk_min(a: Float32, b: Float32) -> Float32:
    return a if a <= b else b


comptime PK_LN2 = Float32(0.6931471805599453)


@always_inline
def pk_log2(x: Float32) -> Float32:
    return pk_q(pk_log(x), PK_LN2)


@always_inline
def pk_ceil(x: Float32) -> Int:
    """ceil(x) for |x| < 2^31 (an exact operation: the same integer on every column)."""
    var i = Int(x)
    if Float32(i) < x:
        i += 1
    return i


@always_inline
def pk_ulp_next(t: Float32) -> Float32:
    """nextafter(t, +inf) - t, the spacing SciPy's minimum step is ten times of (float32 words)."""
    var b = bitcast[DType.uint32](t)
    var nb: UInt32
    if t > Float32(0):
        nb = b + UInt32(1)
    elif t < Float32(0):
        nb = b - UInt32(1)
    else:
        nb = UInt32(1)
    return ftz(bitcast[DType.float32](nb) - t)


@always_inline
def pk_one_minus_exp(x: Float32) -> Float32:
    """1 - exp(-x) for x >= 0 without the cancellation of the direct form near 0: below 2^-5 the four-term series
    x - x^2/2 + x^3/6 - x^4/24 (its truncation error x^5/120 is under one float32 ulp of the result there)."""
    if x < Float32(0.03125):
        var t = pk_fma(x, Float32(-1.0 / 24.0), Float32(1.0 / 6.0))
        t = pk_fma(x, t, Float32(-0.5))
        t = pk_fma(x, t, Float32(1.0))
        return pk_m(x, t)
    return pk_s(Float32(1.0), pk_exp(-x))


# ---------------------------------------------------------------- acos (Cephes acosf / asinf, float32)
@always_inline
def _pk_asin_small(x: Float32) -> Float32:
    """asin(x) for |x| <= 0.5: Cephes asinf's polynomial branch."""
    var z = pk_m(x, x)
    var p = pk_fma(Float32(4.2163199048e-2), z, Float32(2.4181311049e-2))
    p = pk_fma(p, z, Float32(4.5470025998e-2))
    p = pk_fma(p, z, Float32(7.4953002686e-2))
    p = pk_fma(p, z, Float32(1.6666752422e-1))
    return pk_fma(pk_m(x, z), p, x)


@always_inline
def pk_acos(x_in: Float32) -> Float32:
    """acos(x), x clamped to [-1, 1] (Cephes acosf's three ranges; the same words on every column)."""
    var x = pk_max(Float32(-1.0), pk_min(Float32(1.0), x_in))
    comptime PI = Float32(3.14159265358979)
    comptime PIO2 = Float32(1.5707963267948966)
    if x < Float32(-0.5):
        return pk_s(PI, pk_m(Float32(2.0), _pk_asin_small(pk_sqrt(pk_m(Float32(0.5), pk_a(Float32(1.0), x))))))
    if x > Float32(0.5):
        return pk_m(Float32(2.0), _pk_asin_small(pk_sqrt(pk_m(Float32(0.5), pk_s(Float32(1.0), x)))))
    return pk_s(PIO2, _pk_asin_small(x))


@always_inline
def pk_cos(x: Float32) -> Float32:
    return ftz(identical_cos(ftz(x)))


# ---------------------------------------------------------------- small dense column-major blocks
@always_inline
def pk_mm(a: FPtr, ab: Int, b: FPtr, bb: Int, c: FPtr, cb: Int, n: Int):
    """c = a @ b, n x n column-major; each word one fused fold over k ascending. c must not alias a or b."""
    for j in range(n):
        for i in range(n):
            var acc = Float32(0)
            for k in range(n):
                acc = pk_fma(a[ab + i + k * n], b[bb + k + j * n], acc)
            c[cb + i + j * n] = acc


@always_inline
def pk_mv(a: FPtr, ab: Int, n: Int, x: FPtr, xb: Int, y: FPtr, yb: Int):
    """y = a @ x (n x n column-major); each word one fused fold over the columns ascending. y must not alias x."""
    for i in range(n):
        var acc = Float32(0)
        for k in range(n):
            acc = pk_fma(a[ab + i + k * n], x[xb + k], acc)
        y[yb + i] = acc


@always_inline
def pk_copy(src: FPtr, sb: Int, dst: FPtr, db: Int, count: Int):
    for i in range(count):
        dst[db + i] = src[sb + i]


@always_inline
def pk_fill(dst: FPtr, db: Int, count: Int, v: Float32):
    for i in range(count):
        dst[db + i] = v


@always_inline
def pk_identity(dst: FPtr, db: Int, n: Int):
    for j in range(n):
        for i in range(n):
            dst[db + i + j * n] = Float32(1.0) if i == j else Float32(0.0)


@always_inline
def pk_onenorm(a: FPtr, ab: Int, n: Int) -> Float32:
    """max over columns of the column's absolute sum (rows ascending)."""
    var best = Float32(0)
    for j in range(n):
        var s = Float32(0)
        for i in range(n):
            s = pk_a(s, pk_abs(a[ab + i + j * n]))
        if s > best:
            best = s
    return best


@always_inline
def pk_rms(v: FPtr, vb: Int, n: Int) -> Float32:
    """sqrt(sum(v^2) / n), SciPy's `norm` (squares folded ascending)."""
    var s = Float32(0)
    for i in range(n):
        s = pk_fma(v[vb + i], v[vb + i], s)
    return pk_sqrt(pk_q(s, Float32(n)))
