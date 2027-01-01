# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE RANDOM-STREAM ADAPTER of the Bayesian sampling family (lane nf-mcmc, 2026-12-01).

Every draw of every sampler is read here and nowhere else, through the public stream interface of randstreams
(`randstreams/INTERFACE.md`): `rs_stream_words`, `rs_block`, `rs_word`, `rs_unit` and `rs_normal_words` over the
tree's one Philox4x32-10 (core/philox.mojo); no generator is written here.

THE LAYOUT. A draw is a pure function of (seed, chain, iteration, purpose, index), never of the launch geometry or
of which thread runs the chain. In randstreams terms:

    stream = chain | purpose << 32          (stream_lo = chain, stream_hi = purpose)
    block  = iteration | b << 32            (block_lo = iteration, block_hi = b)
    key    = (seed_lo, seed_hi)

    unit(index)     b = index // 4, word index % 4, `rs_unit`: (x >> 8) * 2^-24 in [0, 1)
    normal(index)   b = index // 2, words 2 (index % 2) and 2 (index % 2) + 1, Box-Muller (`rs_normal_words`)

so the Philox counter is (iteration, b, chain, purpose). One purpose reads one kind of draw (randstreams' "one
stream, one distribution"), but BAYES_P_TRANSITION below. `purpose` separates the uses of one iteration (momentum,
direction, the subtree and top-level selections, the proposal, the accept coin, the initial point, the step-size search,
a minibatch's rows); its values are the BAYES_P_* constants below and are part of the bits. `iteration` is the global
iteration number (warmup first, then sampling); the initialization uses its attempt number there.

THE TRANSITION'S WORDS (BAYES_P_TRANSITION: the slice samplers, Gibbs, SGLD, SGHMC and parallel tempering, whose draws are
many uniforms behind a few normals). One iteration's draws are one run of 32-bit words, word q of it word q % 4 of block
q // 4: first the transition's n normals, normal i on words 2i and 2i + 1 (`bayes_normal`'s own places), then its uniforms
from word 2n (`bayes_unit`'s own places). No word is read twice. Each sampler states its n beside its body
(bayes/samplers.mojo). NUTS, HMC (MALA with it) and random-walk Metropolis keep a purpose a draw.

Module state: none.
"""
from randstreams.stream import rs_stream_words, rs_block, rs_word, rs_unit, rs_normal_words

#: the purposes (part of the bits; never renumber within a version)
comptime BAYES_P_TRANSITION = 0
comptime BAYES_P_INIT_POS = 1
comptime BAYES_P_MOMENTUM = 2
comptime BAYES_P_DIRECTION = 3
comptime BAYES_P_SUBTREE = 4
comptime BAYES_P_TOP = 5
comptime BAYES_P_PROPOSAL = 6
comptime BAYES_P_ACCEPT = 7
comptime BAYES_P_STEP_SEARCH = 8
comptime BAYES_P_BATCH = 9


@always_inline
def bayes_block(seed_lo: UInt32, seed_hi: UInt32, chain: Int, iteration: Int, purpose: Int,
                block: Int) -> SIMD[DType.uint32, 4]:
    """The four words of one (seed, chain, iteration, purpose, block) cell: block `iteration | block << 32` of
    stream `chain | purpose << 32`."""
    var s = rs_stream_words(seed_lo, seed_hi, UInt32(chain & 0xFFFFFFFF), UInt32(purpose & 0xFFFFFFFF))
    var b = UInt64(iteration & 0xFFFFFFFF) | (UInt64(block & 0xFFFFFFFF) << 32)
    return rs_block(s, b)


@always_inline
def bayes_unit(seed_lo: UInt32, seed_hi: UInt32, chain: Int, iteration: Int, purpose: Int, index: Int) -> Float32:
    """A uniform draw in [0, 1) (24 bits, exact)."""
    var words = bayes_block(seed_lo, seed_hi, chain, iteration, purpose, index // 4)
    return rs_unit(rs_word(words, index - (index // 4) * 4))


@always_inline
def bayes_normal(seed_lo: UInt32, seed_hi: UInt32, chain: Int, iteration: Int, purpose: Int, index: Int) -> Float32:
    """A standard normal draw (Box-Muller over two words, the tree's one normal body)."""
    var words = bayes_block(seed_lo, seed_hi, chain, iteration, purpose, index // 2)
    var q = (index - (index // 2) * 2) * 2
    return rs_normal_words(rs_word(words, q), rs_word(words, q + 1))


@always_inline
def bayes_row(words: SIMD[DType.uint32, 4], q: Int, n: Int) -> Int:
    """Row floor(w n / 2^32) of n, w word `q` (0..3) of a block: each row's probability is 1/n to within 2^-32."""
    return Int((UInt64(rs_word(words, q)) * UInt64(n)) >> 32)
