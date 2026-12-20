# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic every body of the Monte Carlo pricing and risk family shares (lane nf-montecarlo, 2026-12-01).

ONE spelling of each operation: the device kernels (mcrisk/kernels.mojo, one thread per unit) and the host column
(mcrisk/host_run.mojo, contiguous unit ranges over the host cores) call the same bodies, so the CPU and GPU columns
write the same words by construction. Every product and quotient goes through the IDENTICAL seams of
checks/numerics.mojo (`identical_mul`: never fused into a neighbouring add; `identical_div`), every transcendental
through the portable seams (`identical_exp`, `identical_log`, `identical_sqrt`, `identical_ndtr`, `identical_ndtri`,
`identical_cos`), and every word through `ftz` (the flush model of the other families: pkpd/bodies.mojo spells the
same four helpers). Float32 throughout: no Float64 reaches a kernel (Metal has none).

Every buffer is addressed as (pointer, base offset): no pointer arithmetic, no struct holding a pointer.
"""
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log, identical_mul, identical_sqrt, identical_ndtr,
    identical_ndtri, identical_pow, _cephes_erfcf_ge1,
)
from checks.mode_policy import FAST_BUILD, ROW_VENDOR_MATH

# The `fast` vendor-math route of `mc_expm1` and `mc_log1p` (lane w493, 2026-12-18): the series forms of the
# fast-only mcrisk/arith_fast.mojo. False in every `identical` build (FAST_BUILD; tools/ops/fast_only_lint.py row
# MC_FAST_SERIES), so those builds take the Kahan bodies below and never read the fast-only file.
comptime MC_FAST_SERIES = FAST_BUILD and ROW_VENDOR_MATH

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]
comptime UPtr = MutPointer[UInt32, MutAnyOrigin]
comptime LPtr = MutPointer[Int64, MutAnyOrigin]

#: 1 / sqrt(2 pi), the standard normal density's constant, rounded once to float32 at compile time.
comptime MC_INV_SQRT_2PI = Float32(0.3989422804014327)
#: sqrt(2 pi).
comptime MC_SQRT_2PI = Float32(2.5066282746310002)


@always_inline
def mc_m(a: Float32, b: Float32) -> Float32:
    """`a * b`, correctly rounded, never fused into a neighbouring add (IDENTITY_PATHS row 9), flushed."""
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def mc_q(a: Float32, b: Float32) -> Float32:
    """`a / b` through the flush model of `identical_div`."""
    return ftz(identical_div(ftz(a), ftz(b)))


@always_inline
def mc_a(a: Float32, b: Float32) -> Float32:
    """`a + b`, one IEEE add, flushed."""
    return ftz(ftz(a) + ftz(b))


@always_inline
def mc_s(a: Float32, b: Float32) -> Float32:
    """`a - b`, one IEEE subtract, flushed."""
    return ftz(ftz(a) - ftz(b))


@always_inline
def mc_exp(x: Float32) -> Float32:
    return ftz(identical_exp(ftz(x)))


@always_inline
def mc_expm1(x: Float32) -> Float32:
    """e^x - 1 without the cancellation of `mc_exp(x) - 1` near x = 0 (Kahan's form): u = e^x; x when u == 1, -1
    when u - 1 == -1, else (u - 1) x / log(u). An overflowed exp (+inf) or a NaN x returns u itself."""
    comptime if MC_FAST_SERIES:
        # `fast` vendor math (lane w493, 2026-12-18): the vendor log near 1 can be absolute-accurate only
        # (NVIDIA lg2.approx), which Kahan's correction divides by |x|; the fast-only series form instead
        # (mcrisk/arith_fast.mojo). False in every `identical` build: the body below is the `identical` one.
        from mcrisk.arith_fast import mc_expm1_fast

        return mc_expm1_fast(x)
    var u = mc_exp(x)
    if not (u - u == Float32(0)):
        return u
    if u == Float32(1):
        return ftz(x)
    var um = mc_s(u, Float32(1))
    if um == Float32(-1):
        return Float32(-1)
    return mc_q(mc_m(um, x), mc_log(u))


@always_inline
def mc_log(x: Float32) -> Float32:
    return ftz(identical_log(ftz(x)))


@always_inline
def mc_log1p(x: Float32) -> Float32:
    """log(1 + x) without the cancellation of `mc_log(1 + x)` near x = 0 (Kahan's form, the companion of
    `mc_expm1`): u = 1 + x; x when u == 1, else log(u) (x / (u - 1)). x = -1 gives -inf, below it NaN (as log);
    +inf gives +inf.

    THE ORDER OF THE THREE OPERATIONS (2026-12-19; bits change on every column together, the host's included: one
    source). The correction x / (u - 1) is formed first: it is within a rounding of 1 for every finite x, so no
    intermediate can overflow. The earlier order, (log(u) x) / (u - 1), overflowed the product for a very large x
    (log(1e38) 1e38 is past float32) and answered +inf where the value is 87.5, and answered NaN for x = +inf. The
    `fast` series form has the same order outside its band (mcrisk/arith_fast.mojo)."""
    comptime if MC_FAST_SERIES:
        # `fast` vendor math (lane w493): `mc_expm1`'s reason; the fast-only atanh series (mcrisk/arith_fast.mojo).
        from mcrisk.arith_fast import mc_log1p_fast

        return mc_log1p_fast(x)
    var u = mc_a(Float32(1), x)
    if u == Float32(1):
        return ftz(x)
    var um = mc_s(u, Float32(1))
    # x = -1 (u = 0: -inf), x < -1 (NaN), +inf and NaN: the log as it is
    if um == Float32(-1) or not (um - um == Float32(0)):
        return mc_log(u)
    return mc_m(mc_log(u), mc_q(x, um))


@always_inline
def mc_sqrt(x: Float32) -> Float32:
    return ftz(identical_sqrt(ftz(x)))


@always_inline
def mc_pow(x: Float32, p: Float32) -> Float32:
    return ftz(identical_pow(ftz(x), ftz(p)))


@always_inline
def mc_ncdf(x: Float32) -> Float32:
    """The standard normal CDF (checks/numerics.mojo `identical_ndtr`)."""
    return ftz(identical_ndtr(ftz(x)))


@always_inline
def mc_ncdf_lower(x: Float32) -> Float32:
    """N(x) for x <= 0 with the lower tail's own digits: below x = -sqrt(2) it is 0.5 erfc(-x / sqrt 2) through
    Cephes' erfc body (checks/numerics.mojo `_cephes_erfcf_ge1`, the one `portable_erff` takes for |z| >= 1), as
    Cephes `ndtrf` forms it; `mc_ncdf`'s 0.5 (1 + erf) loses the tail to the cancellation against 1. Elsewhere
    `mc_ncdf`. Used where a small N multiplies a large word (`bs_price_of`'s out-of-the-money twin)."""
    var z = mc_m(-ftz(x), Float32(0.70710677))
    if z >= Float32(1.0):
        return mc_m(Float32(0.5), ftz(_cephes_erfcf_ge1(z)))
    return mc_ncdf(x)


@always_inline
def mc_nppf(p: Float32) -> Float32:
    """The standard normal quantile (checks/numerics.mojo `identical_ndtri`, AS 241 PPND7)."""
    return ftz(identical_ndtri(ftz(p)))


@always_inline
def mc_npdf(x: Float32) -> Float32:
    """The standard normal density exp(-x^2 / 2) / sqrt(2 pi): the square, then the half, then exp, then the
    constant, each rounded on its own."""
    return mc_m(MC_INV_SQRT_2PI, mc_exp(-mc_m(Float32(0.5), mc_m(x, x))))


@always_inline
def mc_pos(x: Float32) -> Float32:
    """max(x, 0). TIE RULE: x == 0 (either sign) gives +0, so a payoff is never -0."""
    return x if x > Float32(0) else Float32(0)


@always_inline
def mc_nan() -> Float32:
    """The one canonical quiet NaN word (never a vendor's 0/0)."""
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def mc_key(x: Float32) -> UInt32:
    """The order-preserving unsigned key of a float32 word: total order on the words (-0 below +0), so a selection
    by key is a selection by value with a pinned tie order."""
    var b = bitcast[DType.uint32](ftz(x))
    if (b & UInt32(0x80000000)) != UInt32(0):
        return ~b
    return b | UInt32(0x80000000)


@always_inline
def mc_unkey(k: UInt32) -> Float32:
    """The inverse of `mc_key`."""
    if (k & UInt32(0x80000000)) != UInt32(0):
        return bitcast[DType.float32](k & UInt32(0x7FFFFFFF))
    return bitcast[DType.float32](~k)
