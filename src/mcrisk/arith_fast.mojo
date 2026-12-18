# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""e^x - 1 and log(1 + x) for the `fast` vendor-math row (lane w493, 2026-12-18). mcrisk/arith.mojo's `mc_expm1`
and `mc_log1p` take these under `MC_FAST_SERIES` (FAST_BUILD and ROW_VENDOR_MATH), which is False in every `identical`
build, so no `identical` build takes code from this file.

WHY. `mc_expm1` and `mc_log1p` are Kahan's forms: u = e^x (or 1 + x), then (u - 1) x / log u (or log u x / (u - 1)).
The correction is exact only when `log u` is correct to a few ulps RELATIVE to log u itself, which holds for the
`identical` portable log and for libm, OCML and libdevice's logf. On NVIDIA the stdlib's Float32 `log` lowers to
`lg2.approx` (tools/ops/ptx_contract.py:47), whose error bound near 1 is ABSOLUTE. The correction divides that error by
|x|. At the 0.9.1 gate (26f7ee572c, L40S, fast) Frank's C at theta = 1e-4, (0.3, 0.6) came out 0.179939 instead of
0.180003: 3.5e-4 relative, from log1p(-1.8e-5) and expm1(-3e-5). AMD (OCML) passed. Here no log is taken near 1.

THE FORMS. Inside a band around 0, a series with float32's precision, built from products, quotients and adds only.
Outside the band, the vendor's own exp or log, whose relative accuracy holds away from 1:
  expm1  |x| <= 1/2: x (1 + x/2 + x^2/6 + ... + x^7/8!), Horner. The first omitted term is
         |x|^8 / 9! <= 2^-8 / 362880 = 1.1e-8 of |x|, below eps32 / 2 = 6e-8. The inner sum is >= 0.78 for any x
         in the band, so each Horner step loses at most an ulp: a few ulps relative in all.
         |x| > 1/2: e^x - 1. |e^x / (e^x - 1)| <= 2.55 there, so the vendor exp's relative error grows at most 2.55x.
         On NVIDIA (ex2.approx, <= 2 ulp = 4 u, after the product x log2 e, <= 0.5 u more at |x| near 1/2) that is
         <= 2.55 x 4.5 u + 1 u (the subtraction) = 12.5 u just past the edge, against <= 3 u inside: the hand-off
         costs a few ulps, never the 1 / |x| amplification of the Kahan form (audit w493a).
         Overflow, -inf and NaN pass through as exp gives them (inf, -1, NaN).
COST (audit w493a). The old fast route took, per call, one vendor exp or a 1 + x, one vendor log, one quotient, one
product and one difference (expm1 two special-function calls, log1p one). expm1 now takes 8 products and 7 sums in the
band (FMA-shaped when contraction is free; no quotient) and exp and one difference outside it; log1p takes 2 sums, one quotient, 7 products and 5
sums in the band, and the old Kahan form outside it. No special function in either band: not more costly per element
on a GPU (the vendor exp and log are each a special-function-unit issue plus a product), and straight-line code with no
data-dependent trip count, no table and no host call, so the kernels call it as they called the old helpers.
  log1p  -3/8 <= x <= 5/8: 2 atanh(s) with s = x / (2 + x), exactly (u - 1) / (u + 1) for u = 1 + x. Taken from x,
         so the rounding of 1 + x never enters. Spelled with t = 2 s = (x + x) / (2 + x) (x + x is exact) and
         log1p = t (1 + t^2/12 + t^4/80 + t^6/448 + t^8/2304 + t^10/11264), the coefficients 1 / ((2k + 1) 4^k):
         t is never s halved, so a normal x near FLT_MIN keeps its word (x / 2 would flush to 0 where the old
         helper returned x), and no product s * s or s + s is spent. |t| <= 0.476, t^2 <= 0.227; the omitted
         t^12 / 53248 = s^12 / 13 <= 0.0567^6 / 13 = 2.6e-9 of the sum, 0.04 u (u = 2^-24): the s^12 term the lane
         first carried (and its mul and add) sat below eps32 and is dropped (audit w493a). t carries two roundings
         (2 + x and the quotient), the polynomial (>= 1) about one more, the last product one: a few ulps relative.
         Outside the band, |log(1 + x)| >= 0.47. The vendor log there is relatively accurate, and Kahan's
         correction log u (x / (u - 1)) removes the rounding of u = 1 + x. u - 1 is exact (x itself for x <= -1/2,
         where 1 + x is exact; Sterbenz for u in [1/2, 2]; and for u up to 2^24, where 1 is a multiple of u's
         ulp). The quotient x / (u - 1) is about 1 and is taken first, so a huge x (above FLT_MAX / 88, where
         log u x overflowed to inf in the old order) keeps log u (audit w493a). x = -1 gives -inf, x < -1 and -inf
         NaN, +inf and NaN pass through.
The `fast` Frank C = -log1p(a (b / em1)) / theta (mcrisk/copula.mojo) then carries <= 23 u relative (u = 2^-24, counted
in mcrisk/checks/copula_check.mojo `check_frank_small`, which holds the device word to twice that, 48 u |C|).

Bits change for Frank density, log density, distribution function and sampling in `fast` on every column (`fast`
promises no bits). `identical` is untouched: its bodies are in mcrisk/arith.mojo and do not read this file.
"""
from checks.numerics import ftz, identical_div, identical_exp, identical_log, identical_mul


@always_inline
def _m(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def _a(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) + ftz(b))


@always_inline
def _q(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(ftz(a), ftz(b)))


@always_inline
def mc_expm1_fast(x: Float32) -> Float32:
    """e^x - 1 to a few float32 ulps relative at any x, with no log taken near 1 (module docstring)."""
    if x >= Float32(-0.5) and x <= Float32(0.5):
        var p = Float32(2.48015873015873e-05)  # 1/8!
        p = _a(Float32(1.984126984126984e-04), _m(x, p))  # 1/7!
        p = _a(Float32(1.388888888888889e-03), _m(x, p))  # 1/6!
        p = _a(Float32(8.333333333333333e-03), _m(x, p))  # 1/5!
        p = _a(Float32(4.166666666666667e-02), _m(x, p))  # 1/4!
        p = _a(Float32(1.666666666666667e-01), _m(x, p))  # 1/3!
        p = _a(Float32(0.5), _m(x, p))
        p = _a(Float32(1), _m(x, p))
        return _m(x, p)
    # outside the band, and NaN (both comparisons false): the vendor exp minus one
    return _a(ftz(identical_exp(ftz(x))), Float32(-1))


@always_inline
def mc_log1p_fast(x: Float32) -> Float32:
    """log(1 + x) to a few float32 ulps relative for x > -1, with no log taken near 1 (module docstring)."""
    if x >= Float32(-0.375) and x <= Float32(0.625):
        var t = _q(_a(x, x), _a(Float32(2), x))  # 2 s, s = x / (2 + x)
        var t2 = _m(t, t)
        var p = Float32(8.877840909090909e-05)  # 1/11264 = 1/(11 4^5)
        p = _a(Float32(4.340277777777778e-04), _m(t2, p))  # 1/2304 = 1/(9 4^4)
        p = _a(Float32(2.232142857142857e-03), _m(t2, p))  # 1/448 = 1/(7 4^3)
        p = _a(Float32(0.0125), _m(t2, p))  # 1/80 = 1/(5 4^2)
        p = _a(Float32(8.333333333333333e-02), _m(t2, p))  # 1/12 = 1/(3 4)
        p = _a(Float32(1), _m(t2, p))
        return _m(t, p)
    var u = _a(Float32(1), x)
    var lu = ftz(identical_log(ftz(u)))
    var um = _a(u, Float32(-1))
    # x = -1 (u = 0, log -inf), x < -1 (NaN), +inf and NaN: the vendor log as it is
    if um == Float32(-1) or not (um - um == Float32(0)):
        return lu
    return _m(lu, _q(x, um))
