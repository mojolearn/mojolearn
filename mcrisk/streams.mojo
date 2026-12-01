# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ADAPTER between the Monte Carlo family and the counter-based random streams (lane nf-montecarlo,
2026-12-01). Every draw of every mcrisk body comes through the functions of this file and nothing else.

DEPENDS ON nf-randstreams. That lane owns the public random-stream interface (`randstreams/INTERFACE.md` on
lane/nf-randstreams). It was not pushed when this family was written, so this adapter codes against the tree's
existing counter-based generator: core/philox.mojo `philox4x32_10` (Philox4x32-10, the forests' and the neural
stream's block function) and core/philox_neural.mojo's word-to-float maps (`neural_unit`, `neural_unit_open`,
`neural_normal_words`: the exact 24-bit uniforms and the cos-only Box-Muller normal). NO NEW GENERATOR. When the
interface lands, only this file changes (and every mcrisk lane's bits change with it, every column together).

THE LAYOUT (a draw is a pure function of its position, never of the thread or launch geometry):

    key     = (seed_lo, seed_hi)                      the caller's `random_state`, 64 bits
    counter = (block_lo, block_hi, unit, purpose)     unit: the path / sample / scenario index (< 2^32)
                                                      purpose: MC_PURPOSE_* below, one per kind of draw
    block   = step * blocks_per_step + b              (the caller states blocks_per_step)

    normals  a block gives two: z0 from words (0, 1), z1 from words (2, 3)  (neural_normal_words)
    uniforms a block gives four, (0, 1] (`neural_unit_open`: the log argument never 0) or [0, 1) (`neural_unit`)

So draw j of path p in step k is the same word on every device, every core count and every launch shape, and a
re-run with the same `random_state` gives the same paths.
"""
from core.philox import philox4x32_10
from core.philox_neural import neural_unit, neural_unit_open, neural_normal_words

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
    var b = UInt64(block)
    var ctr = SIMD[DType.uint32, 4](
        UInt32(b & UInt64(0xFFFFFFFF)), UInt32((b >> 32) & UInt64(0xFFFFFFFF)), UInt32(unit), purpose
    )
    var key = SIMD[DType.uint32, 2](seed.lo, seed.hi)
    return philox4x32_10(ctr, key)


@always_inline
def mc_normal_pair(seed: McSeed, purpose: UInt32, unit: Int, block: Int) -> Tuple[Float32, Float32]:
    """Two independent standard normals of one block: (words 0, 1) and (words 2, 3)."""
    var w = mc_block(seed, purpose, unit, block)
    return (neural_normal_words(w[0], w[1]), neural_normal_words(w[2], w[3]))


@always_inline
def mc_normal_at(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """Normal number `index` of (seed, purpose, unit): block index // 2, the pair's half index % 2."""
    var w = mc_block(seed, purpose, unit, index // 2)
    if (index & 1) != 0:
        return neural_normal_words(w[2], w[3])
    return neural_normal_words(w[0], w[1])


@always_inline
def mc_uniform_open_at(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """Uniform number `index` in (0, 1] (exact multiples of 2^-24): block index // 4, word index % 4."""
    var w = mc_block(seed, purpose, unit, index // 4)
    var j = index & 3
    var x = w[0]
    if j == 1:
        x = w[1]
    elif j == 2:
        x = w[2]
    elif j == 3:
        x = w[3]
    return neural_unit_open(x)


@always_inline
def mc_uniform_at(seed: McSeed, purpose: UInt32, unit: Int, index: Int) -> Float32:
    """Uniform number `index` in [0, 1) (exact multiples of 2^-24), the same word layout as `mc_uniform_open_at`."""
    var w = mc_block(seed, purpose, unit, index // 4)
    var j = index & 3
    var x = w[0]
    if j == 1:
        x = w[1]
    elif j == 2:
        x = w[2]
    elif j == 3:
        x = w[3]
    return neural_unit(x)
