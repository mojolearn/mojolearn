# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Non-uniform samplers on the counter-based streams (lane nf-montecarlo, 2026-12-01): the gamma (and so the
chi-square) and the exponential, for the Student t scenarios and the copulas. Every sampler reads its own fixed index
range of ONE (seed, purpose, unit) stream, so its draws are a function of that position only.

THE GAMMA is randstreams' one gamma sampler (randstreams/stream.mojo `rs_gamma_parts`, through `rs_gamma_at`; audit
w530-t18a, 2026-12-22: the private Marsaglia-Tsang copy that stood here, 16 attempts over normal indices 0 .. 15 and
uniform indices 64 .. 79, the boost uniform at index 128, no squeeze, is folded onto it and recoverable at
lane/w530-t18 c183baf152): gamma draw 0 of the (seed, purpose, unit) stream, attempt a reading its block a (words 0
and 1 the normal, 2 the acceptance uniform, 3 the boost uniform), the squeeze then the logarithmic test, at most 256
attempts (each accepts with probability >= 0.951), then d; shape < 1 by the boost. The decision and its tie rules
are that file's. Bits change for every Student t scenario and copula mixing draw, on every column together. Cost per
draw against the copy: one Philox block per attempt (the copy computed one for its normal and one for its uniform)
and no logarithm on about nine attempts in ten (the squeeze).
"""
from mcrisk.arith import mc_log
from mcrisk.streams import McSeed, mc_block, mc_uniform_open_of
from randstreams.stream import rs_stream_words, rs_gamma_consts, rs_gamma_at

#: The first index a caller may use for its own draws on a stream the gamma sampler also reads. The gamma reads
#: blocks 0 .. 255 (one per attempt); a uniform index of 1024 is block 256 and a normal index of 1024 block 512, so
#: no word the gamma can read is read again (it was 256, past the copy's blocks 0 .. 32).
comptime GAMMA_FREE_AT = 1024


@always_inline
def mc_gamma(seed: McSeed, purpose: UInt32, unit: Int, alpha: Float32) -> Float32:
    """One Gamma(alpha, 1) draw of (seed, purpose, unit), alpha > 0 (module docstring)."""
    var dc = rs_gamma_consts(alpha)
    var s = rs_stream_words(seed.lo, seed.hi, UInt32(unit), purpose)
    return rs_gamma_at(s, UInt64(0), alpha, Float32(1.0), dc[0], dc[1])


@always_inline
def mc_exponential(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """One Exp(1) draw: -log(u), u in (0, 1] (so never +inf)."""
    return mc_exponential_of(mc_block(seed, purpose, unit, index // 4), index)


@always_inline
def mc_exponential_of(words: SIMD[DType.uint32, 4], index: Int) -> Float32:
    """`mc_exponential` number `index` from its block's words (`mc_block` of index // 4): a caller that draws one after another
    makes a block once for its four."""
    return -mc_log(mc_uniform_open_of(words, index))
