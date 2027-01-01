# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ADAPTER between the Monte Carlo family and the counter-based random streams (lane nf-montecarlo,
2026-12-01). Every draw of every mcrisk body comes through the functions of this file and nothing else.

It codes against the public random-stream interface, `randstreams/INTERFACE.md` (`randstreams/stream.mojo`:
`RandStream`, `rs_block`, `rs_word`, `rs_unit`, `rs_unit_open`, `rs_normal_words`), over the tree's one generator
(core/philox.mojo `philox4x32_10`). NO NEW GENERATOR. Each (purpose, unit) is its own randstreams stream, so the
interface's rule "one stream, one distribution" holds per purpose.

THE LAYOUT (a draw is a pure function of its position, never of the thread or launch geometry):

    key     = (seed_lo, seed_hi)                      the caller's `random_state`, 64 bits
    stream  = (purpose << 32) | unit                  so the counter is (block_lo, block_hi, unit, purpose)
                                                      unit: the path / sample / scenario index (< 2^32)
                                                      purpose: MC_PURPOSE_* below, one per kind of draw
    block   = step * blocks_per_step + b              (the caller states blocks_per_step)

    normals  a block gives two: z0 from words (0, 1), z1 from words (2, 3)  (rs_normal_words)
    uniforms a block gives four, (0, 1] (`rs_unit_open`: the log argument never 0) or [0, 1) (`rs_unit`)

So draw j of path p in step k is the same word on every device, every core count and every launch shape, and a
re-run with the same `random_state` gives the same paths.
"""
from randstreams.stream import rs_stream_words, rs_block, rs_word, rs_unit, rs_unit_open, rs_normal_words

#: The purposes (the counter's fourth word): independent families of draws for one (seed, unit).
comptime MC_PURPOSE_PATH = UInt32(1)      # the Brownian increments of a path (SDE, pricing, LSM)
comptime MC_PURPOSE_SCENARIO = UInt32(2)  # the risk-factor normals of a Monte Carlo P&L scenario
comptime MC_PURPOSE_COPULA = UInt32(3)    # the normals / exponentials of a copula sample
comptime MC_PURPOSE_MIX = UInt32(4)       # the mixing variable of a copula sample (chi-square, gamma, stable, log)


@fieldwise_init
struct McSeed(Copyable, Movable):
    """The 64-bit key of a call, as its two words."""
    var lo: UInt32
    var hi: UInt32


@always_inline
def mc_block(seed: McSeed, purpose: UInt32, unit: Int, block: Int) -> SIMD[DType.uint32, 4]:
    """The four words of (seed, purpose, unit, block)."""
    return rs_block(rs_stream_words(seed.lo, seed.hi, UInt32(unit), purpose), UInt64(block))


@always_inline
def mc_normal_pair(seed: McSeed, purpose: UInt32, unit: Int, block: Int) -> Tuple[Float32, Float32]:
    """Two independent standard normals of one block: (words 0, 1) and (words 2, 3)."""
    var w = mc_block(seed, purpose, unit, block)
    return (rs_normal_words(w[0], w[1]), rs_normal_words(w[2], w[3]))


@always_inline
def mc_normal_at(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """Normal number `index` of (seed, purpose, unit): block index // 2, the pair's half index % 2."""
    var w = mc_block(seed, purpose, unit, index // 2)
    if (index & 1) != 0:
        return rs_normal_words(w[2], w[3])
    return rs_normal_words(w[0], w[1])


@always_inline
def mc_uniform_open_at(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """Uniform number `index` in (0, 1] (exact multiples of 2^-24): block index // 4, word index % 4."""
    return mc_uniform_open_of(mc_block(seed, purpose, unit, index // 4), index)


@always_inline
def mc_uniform_open_of(words: SIMD[DType.uint32, 4], index: Int) -> Float32:
    """`mc_uniform_open_at` number `index` from its block's words (`mc_block` of index // 4): a block holds four."""
    return rs_unit_open(rs_word(words, index & 3))


@always_inline
def mc_uniform_at(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """Uniform number `index` in [0, 1) (exact multiples of 2^-24), the same word layout as `mc_uniform_open_at`."""
    var w = mc_block(seed, purpose, unit, index // 4)
    return rs_unit(rs_word(w, index & 3))
