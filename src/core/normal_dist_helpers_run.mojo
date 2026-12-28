# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# RUN part of bindings/normal_dist_helpers.mojo: typed Mojo only (no Python
# imports). The standard normal distribution (erfc, cdf, inverse cdf) and
# IterativeImputer's truncated-normal draw; the module docstring of
# normal_dist_helpers.mojo states the same-bits construction. The door
# truncnorm_draws_binding there unpacks the Python arguments, calls
# truncnorm_draws and packs the new stream state.
# Lane w530-t1 (2026-12-20): erfc, the normal CDF and its inverse moved, statement for statement, to the ONE float64
# bodies of core/special_d64.mojo (`sd_erfc`, `sd_ndtr`, `sd_ndtri`: the public `special.erfc` / `ndtr` / `ndtri`
# and every family's), written over binary64 words so a kernel runs them too; the three names below call them on the
# double's word (a bitcast each way). The host words are the ones these functions made (the same operations in the
# same order); the inverse CDF's edges at 0 and 1 are now SciPy's -inf / +inf (the draw never asks for them).
from std.memory import bitcast

from checks.numerics import pinned_mul_f64
from core.d64_words import dw, dv
from core.special_d64 import sd_erfc, sd_ndtr, sd_ndtri


@always_inline
def _m(a: Float64, b: Float64) -> Float64:
    return pinned_mul_f64(a, b)


def erfc64(x: Float64) -> Float64:
    """fdlibm's erfc in binary64: core/special_d64.mojo `sd_erfc`."""
    return dv(sd_erfc(dw(x)))


def normal_cdf64(x: Float64) -> Float64:
    """0.5 erfc((0 - x) / sqrt 2): core/special_d64.mojo `sd_ndtr`."""
    return dv(sd_ndtr(dw(x)))


def normal_inv_cdf64(p: Float64) -> Float64:
    """The standard normal quantile (AS241) for 0 < p < 1: core/special_d64.mojo `sd_ndtri`."""
    return dv(sd_ndtri(dw(p)))


@always_inline
def _splitmix64(mut s: UInt64) -> UInt64:
    s += UInt64(0x9E3779B97F4A7C15)
    var z = s
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


@always_inline
def _pmax(a: Float64, b: Float64) -> Float64:
    """Python's max(a, b): b only when b > a."""
    return b if b > a else a


@always_inline
def _pmin(a: Float64, b: Float64) -> Float64:
    """Python's min(a, b): b only when b < a."""
    return b if b < a else a


def truncnorm_draws(mus_addr: Int, sig_addr: Int, n: Int, lo: Float64, hi: Float64, var s: UInt64,
                    out_addr: Int) -> UInt64:
    """IterativeImputer's `_truncnorm_host` for n entries at the float64
    addresses `mus_addr`, `sig_addr` (read) and `out_addr` (written): mu
    beyond a bound -> the bound, sigma <= 0 (or NaN) -> mu, else the
    inversion of the truncated normal at a 53-bit splitmix64 uniform (only
    drawing entries advance the stream `s`). Returns the new stream word."""
    var mp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=mus_addr)
    var sp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=sig_addr)
    var op = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=out_addr)
    var neg_inf = bitcast[DType.float64](UInt64(0xFFF0000000000000))
    var pos_inf = bitcast[DType.float64](UInt64(0x7FF0000000000000))
    for i in range(n):  # small-loop(n: missing entries of one feature): the user-estimator route's per-entry draw (CPU-only input step)
        var mu = mp[unsafe_offset=i]
        var sigma = sp[unsafe_offset=i]
        var v: Float64
        if mu < lo:
            v = lo
        elif mu > hi:
            v = hi
        elif not (sigma > 0.0):
            v = mu
        else:
            var pa = 0.0 if lo == neg_inf else normal_cdf64((lo - mu) / sigma)
            var pb = 1.0 if hi == pos_inf else normal_cdf64((hi - mu) / sigma)
            var w = _splitmix64(s)
            var u = _m(Float64(w >> 11) + 0.5, 1.1102230246251565e-16)
            var pu = pa + _m(u, pb - pa)
            if pu <= 0.0:
                v = lo
            elif pu >= 1.0:
                v = hi
            else:
                v = _pmin(_pmax(mu + _m(sigma, normal_inv_cdf64(pu)), lo), hi)
        op[unsafe_offset=i] = v
    return s
