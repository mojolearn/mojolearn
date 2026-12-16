# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Non-uniform samplers on the counter-based streams (lane nf-montecarlo, 2026-12-01): the gamma (and so the
chi-square), the exponential, the positive stable and the logarithmic distribution, for the Student t scenarios and
the copulas. Every sampler reads its own fixed index range of ONE (seed, purpose, unit) stream, so its draws are a
function of that position only.

THE GAMMA (the hazard row: a rejection sampler's accept / reject step). Marsaglia and Tsang (2000) for shape
alpha >= 1: d = alpha - 1/3, c = 1 / sqrt(9 d); attempt j (j = 0 .. GAMMA_TRIES - 1) reads normal x_j (normal index
GAMMA_NORMAL_AT + j) and uniform u_j (uniform index GAMMA_UNIFORM_AT + j); v = (1 + c x)^3; the attempt ACCEPTS when
v > 0 and log(u) < x^2 / 2 + d - d v + d log(v) (TIE RULE: equal rejects); the first accepted attempt answers d v.
When none of the GAMMA_TRIES attempts accepts (probability below 1e-20 at every shape: the acceptance rate is above
0.95), the answer is d (pinned, never another draw). Shape alpha < 1: Gamma(alpha + 1) U^{1/alpha}, U the uniform at
index GAMMA_BOOST_AT. The normal and uniform index ranges never share a Philox block (the normals use blocks
0 .. GAMMA_TRIES / 2 - 1, the uniforms blocks GAMMA_UNIFORM_AT / 4 and on), so no word is read twice.
"""
from mcrisk.arith import mc_m, mc_q, mc_a, mc_s, mc_exp, mc_log, mc_sqrt, mc_pow
from mcrisk.streams import McSeed, mc_normal_at, mc_uniform_open_at

comptime GAMMA_TRIES = 16
comptime GAMMA_NORMAL_AT = 0
comptime GAMMA_UNIFORM_AT = 64
comptime GAMMA_BOOST_AT = 128
#: The first index a caller may use for its own draws on a stream the gamma sampler also reads.
comptime GAMMA_FREE_AT = 256


@always_inline
def _gamma_ge1(seed: McSeed, purpose: UInt32, unit: Int, alpha: Float32) -> Float32:
    var d = mc_s(alpha, mc_q(Float32(1), Float32(3)))
    var c = mc_q(Float32(1), mc_sqrt(mc_m(Float32(9), d)))
    for j in range(GAMMA_TRIES):  # the pinned attempts, in order
        var x = mc_normal_at(seed, purpose, unit, GAMMA_NORMAL_AT + j)
        var t = mc_a(Float32(1), mc_m(c, x))
        if t > Float32(0):
            var v = mc_m(mc_m(t, t), t)
            var u = mc_uniform_open_at(seed, purpose, unit, GAMMA_UNIFORM_AT + j)
            var rhs = mc_a(mc_a(mc_m(Float32(0.5), mc_m(x, x)), mc_s(d, mc_m(d, v))), mc_m(d, mc_log(v)))
            if mc_log(u) < rhs:
                return mc_m(d, v)
    return d


@always_inline
def mc_gamma(seed: McSeed, purpose: UInt32, unit: Int, alpha: Float32) -> Float32:
    """One Gamma(alpha, 1) draw of (seed, purpose, unit), alpha > 0 (module docstring)."""
    if alpha >= Float32(1):
        return _gamma_ge1(seed, purpose, unit, alpha)
    var g = _gamma_ge1(seed, purpose, unit, mc_a(alpha, Float32(1)))
    var u = mc_uniform_open_at(seed, purpose, unit, GAMMA_BOOST_AT)
    return mc_m(g, mc_pow(u, mc_q(Float32(1), alpha)))


@always_inline
def mc_exponential(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """One Exp(1) draw: -log(u), u in (0, 1] (so never +inf)."""
    return -mc_log(mc_uniform_open_at(seed, purpose, unit, index))
