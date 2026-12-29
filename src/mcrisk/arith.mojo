# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The arithmetic every body of the Monte Carlo pricing and risk family shares (lane nf-montecarlo, 2026-12-01).

ONE spelling of each operation: the device kernels (mcrisk/kernels.mojo, one thread per unit) and the host column
(mcrisk/host_run.mojo, contiguous unit ranges over the host cores) call the same bodies, so the CPU and GPU columns
write the same words by construction. Every product and quotient goes through the IDENTICAL seams of
checks/numerics.mojo (`identical_mul`: never fused into a neighbouring add; `identical_div`), every transcendental
through the portable seams (`identical_exp`, `identical_log`, `identical_sqrt`, `identical_ndtr`, `identical_ndtri`,
`identical_cos`), and every word through `ftz` (the flush model of the other families: core/pinned_scalar.mojo holds
the one spelling of these operations). Float32 throughout: no Float64 reaches a kernel (Metal has none).

Every buffer is addressed as (pointer, base offset): no pointer arithmetic, no struct holding a pointer.
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_log1p, identical_ndtr, identical_ndtri
from checks.mode_policy import FAST_BUILD, ROW_VENDOR_MATH
from core.nan_canon import nan_f32 as mc_nan  # the one canonical quiet NaN word (never a vendor's 0/0)
# the family's names of the one flushed scalar operations
from core.pinned_scalar import (
    pk_m as mc_m, pk_q as mc_q, pk_a as mc_a, pk_s as mc_s, pk_exp as mc_exp, pk_log as mc_log, pk_sqrt as mc_sqrt,
    pk_pow as mc_pow,
)
from core.special_scalar import special_expm1

# The `fast` vendor-math route of `mc_expm1` and `mc_log1p` (lane w493, 2026-12-18): the series forms of the
# fast-only mcrisk/arith_fast.mojo. False in every `identical` build (FAST_BUILD; tools/ops/fast_only_lint.py row
# MC_FAST_SERIES), so those builds take the shared bodies named below and never read the fast-only file.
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
def mc_expm1(x: Float32) -> Float32:
    """e^x - 1 without the cancellation of `mc_exp(x) - 1` near x = 0: core/special_scalar.mojo `special_expm1`, the one
    float32 body (Kahan's form). An overflowed exp (+inf) or a NaN x returns the exponential itself."""
    comptime if MC_FAST_SERIES:
        # `fast` vendor math (lane w493, 2026-12-18): the vendor log near 1 can be absolute-accurate only
        # (NVIDIA lg2.approx), which Kahan's correction divides by |x|; the fast-only series form instead
        # (mcrisk/arith_fast.mojo). False in every `identical` build: the body below is the `identical` one.
        from mcrisk.arith_fast import mc_expm1_fast

        return mc_expm1_fast(x)
    return special_expm1(ftz(x))


@always_inline
def mc_log1p(x: Float32) -> Float32:
    """log(1 + x) without the cancellation of `mc_log(1 + x)` near x = 0: checks/numerics.mojo `identical_log1p`, the one
    float32 body (`special.log1p`'s; lane w886: Kahan's form, two divisions and a full logarithm, stood here; bits change). x = -1
    gives -inf, below it NaN (as log); +inf gives +inf."""
    comptime if MC_FAST_SERIES:
        # `fast` vendor math (lane w493): `mc_expm1`'s reason; the fast-only atanh series (mcrisk/arith_fast.mojo).
        from mcrisk.arith_fast import mc_log1p_fast

        return mc_log1p_fast(x)
    return ftz(identical_log1p(ftz(x)))


@always_inline
def mc_ncdf(x: Float32) -> Float32:
    """The standard normal CDF (checks/numerics.mojo `identical_ndtr`: 0.5 erfc(-x / sqrt 2), the lower tail with its
    own digits). Lane w530-t1: `mc_ncdf_lower`, which formed that tail here through Cephes' erfc body, is deleted: the
    one float32 normal CDF forms it the same way now (the same words below x = -sqrt 2), so `bs_price_of` calls this."""
    return ftz(identical_ndtr(ftz(x)))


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
