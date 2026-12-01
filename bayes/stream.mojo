# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE RANDOM-STREAM ADAPTER of the Bayesian sampling family (lane nf-mcmc, 2026-12-01).

Every draw of every sampler is read here and nowhere else. Until lane nf-randstreams publishes its public stream
interface (`randstreams/INTERFACE.md`), this file reads the tree's existing counter-based generator: the
Philox4x32-10 block function of core/philox.mojo and the integer-to-float mapping and Box-Muller body of
core/philox_neural.mojo (`neural_unit`, `neural_normal_words`), so no new generator is written. When nf-randstreams
lands, only this file changes (bayes/REGISTRATION.md, "depends on nf-randstreams").

THE LAYOUT. A draw is a pure function of (seed, chain, iteration, purpose, index), never of the launch geometry or
of which thread runs the chain:

    counter = (iteration, block, chain, purpose)      key = (seed_lo, seed_hi)

    unit(index)     block = index // 4, word index % 4, mapped by `neural_unit`: (x >> 8) * 2^-24 in [0, 1)
    normal(index)   block = index // 2, words 2 (index % 2) and 2 (index % 2) + 1, Box-Muller (`neural_normal_words`)

`purpose` separates the uses of one iteration (momentum, direction, the subtree and top-level selections, the
proposal, the accept coin, the initial point, the step-size search); its values are the BAYES_P_* constants below
and are part of the bits. `iteration` is the global iteration number (warmup first, then sampling); the
initialization uses its attempt number there.

Module state: none.
"""
from core.philox import philox4x32_10
from core.philox_neural import neural_unit, neural_normal_words

#: the purposes (part of the bits; never renumber within a version)
comptime BAYES_P_INIT_POS = 1
comptime BAYES_P_MOMENTUM = 2
comptime BAYES_P_DIRECTION = 3
comptime BAYES_P_SUBTREE = 4
comptime BAYES_P_TOP = 5
comptime BAYES_P_PROPOSAL = 6
comptime BAYES_P_ACCEPT = 7
comptime BAYES_P_STEP_SEARCH = 8


@always_inline
def bayes_block(seed_lo: UInt32, seed_hi: UInt32, chain: Int, iteration: Int, purpose: Int,
                block: Int) -> SIMD[DType.uint32, 4]:
    """The four words of one (seed, chain, iteration, purpose, block) cell."""
    var ctr = SIMD[DType.uint32, 4](
        UInt32(iteration & 0xFFFFFFFF),
        UInt32(block & 0xFFFFFFFF),
        UInt32(chain & 0xFFFFFFFF),
        UInt32(purpose & 0xFFFFFFFF),
    )
    var key = SIMD[DType.uint32, 2](seed_lo, seed_hi)
    return philox4x32_10(ctr, key)


@always_inline
def bayes_unit(seed_lo: UInt32, seed_hi: UInt32, chain: Int, iteration: Int, purpose: Int, index: Int) -> Float32:
    """A uniform draw in [0, 1) (24 bits, exact)."""
    var words = bayes_block(seed_lo, seed_hi, chain, iteration, purpose, index // 4)
    var w = index - (index // 4) * 4
    var x: UInt32
    if w == 1:
        x = words[1]
    elif w == 2:
        x = words[2]
    elif w == 3:
        x = words[3]
    else:
        x = words[0]
    return neural_unit(x)


@always_inline
def bayes_normal(seed_lo: UInt32, seed_hi: UInt32, chain: Int, iteration: Int, purpose: Int, index: Int) -> Float32:
    """A standard normal draw (Box-Muller over two words, the tree's one normal body)."""
    var words = bayes_block(seed_lo, seed_hi, chain, iteration, purpose, index // 2)
    var x0: UInt32
    var x1: UInt32
    if (index - (index // 2) * 2) == 1:
        x0 = words[2]
        x1 = words[3]
    else:
        x0 = words[0]
        x1 = words[1]
    return neural_normal_words(x0, x1)
