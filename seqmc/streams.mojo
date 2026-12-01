# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ADAPTER between the sequential-models family and the tree's counter-based random streams (lane
nf-particle-hmm, 2026-12-01).

Lane nf-randstreams owns the public stream interface (`randstreams/INTERFACE.md`); it was not pushed when this lane
was written, so this file codes against the existing internal stream directly: core/philox.mojo `philox4x32_10`,
the Philox-4x32-10 block the random forests' bootstrap draws come from. When nf-randstreams lands, this file is the
only one that changes (seqmc/REGISTRATION.md, "depends on nf-randstreams"); every caller names only the three
functions below.

A DRAW IS A PURE FUNCTION OF (seed, stream, index): the counter is (index low, index high, stream low, stream high)
and the key is the seed's two halves, so the value does not depend on the thread, the task, the launch shape or the
order the draws are made in. Every column and vendor gets the same words (integer arithmetic only up to the float
conversion, which is exact; the normal's log, sqrt and cos are the family's pinned helpers).

  seq_uniform(seed, stream, index)  a float32 in (0, 1): the top 24 bits of word 0, plus half a step
  seq_normal(seed, stream, index)   a standard normal: Box-Muller's cosine branch from words 0 and 1 of one block
  seq_stream(unit, purpose)         the stream number of a purpose (the SEQ_* words below) of one unit (a filter of
                                    a batch, a model): unit * SEQ_PURPOSES + purpose
"""
from core.philox import philox4x32_10
from seqmc.arith import ml, ad, lg, sq, cs, TWO_PI32

#: the purposes of a unit's streams
comptime SEQ_INIT = 0        # the particle filter's draws from the initial distribution
comptime SEQ_MOVE = 1        # the transition noise
comptime SEQ_RESAMPLE = 2    # the resampling uniforms
comptime SEQ_EMISSION = 3    # the hidden Markov model's random emission start
comptime SEQ_PURPOSES = 4

#: 2^-24 and 2^-25 as float32 words (exact)
comptime _TWO_M24: Float32 = 5.9604644775390625e-08
comptime _TWO_M25: Float32 = 2.98023223876953125e-08


@always_inline
def seq_stream(unit: Int, purpose: Int) -> UInt64:
    return UInt64(unit) * UInt64(SEQ_PURPOSES) + UInt64(purpose)


@always_inline
def _block(seed: UInt64, stream: UInt64, index: UInt64) -> SIMD[DType.uint32, 4]:
    var key = SIMD[DType.uint32, 2](UInt32(seed & UInt64(0xFFFFFFFF)), UInt32((seed >> 32) & UInt64(0xFFFFFFFF)))
    var ctr = SIMD[DType.uint32, 4](
        UInt32(index & UInt64(0xFFFFFFFF)),
        UInt32((index >> 32) & UInt64(0xFFFFFFFF)),
        UInt32(stream & UInt64(0xFFFFFFFF)),
        UInt32((stream >> 32) & UInt64(0xFFFFFFFF)),
    )
    return philox4x32_10(ctr, key)


@always_inline
def _unit_open(word: UInt32) -> Float32:
    """(k + 1/2) 2^-24 for the top 24 bits k of `word`: strictly inside (0, 1), exact."""
    var k = Float32(Int(word >> UInt32(8)))
    return ad(ml(k, _TWO_M24), _TWO_M25)


@always_inline
def seq_uniform(seed: UInt64, stream: UInt64, index: UInt64) -> Float32:
    var b = _block(seed, stream, index)
    return _unit_open(b[0])


@always_inline
def seq_normal(seed: UInt64, stream: UInt64, index: UInt64) -> Float32:
    var b = _block(seed, stream, index)
    var u1 = _unit_open(b[0])
    var u2 = _unit_open(b[1])
    var rad = sq(ml(Float32(-2.0), lg(u1)))
    return ml(rad, cs(ml(TWO_PI32, u2)))
