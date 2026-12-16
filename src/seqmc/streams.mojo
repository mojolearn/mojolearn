# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE ADAPTER between the sequential-models family and the tree's counter-based random streams (lane
nf-particle-hmm, 2026-12-01; pointed at the randstreams interface by lane nf-integrate-1, 2026-12-01).

Every draw comes from `randstreams/INTERFACE.md` (`randstreams/stream.mojo`): stream `rs_stream(seed, stream)`,
draw `index` of it, read through randstreams' one body per kind. Every caller names only the three functions below.
Bits change from the first form (which read core/philox.mojo with its own layout): the uniform is now randstreams'
`unit` in [0, 1) (block index // 4, word index % 4) and the normal its Box-Muller draw (block index // 2), on every
column together.

A DRAW IS A PURE FUNCTION OF (seed, stream, index) (randstreams' contract), so the value does not depend on the
thread, the task, the launch shape or the order the draws are made in. Every column and vendor gets the same words.

  seq_uniform(seed, stream, index)  a float32 in [0, 1): randstreams `rs_uniform_at(s, index, 0, 1)`
  seq_normal(seed, stream, index)   a standard normal: randstreams `rs_normal_at(s, index, 0, 1)`
  seq_stream(unit, purpose)         the stream number of a purpose (the SEQ_* words below) of one unit (a filter of
                                    a batch, a model): unit * SEQ_PURPOSES + purpose
"""
from randstreams.stream import rs_stream, rs_uniform_at, rs_normal_at

#: the purposes of a unit's streams
comptime SEQ_INIT = 0        # the particle filter's draws from the initial distribution
comptime SEQ_MOVE = 1        # the transition noise
comptime SEQ_RESAMPLE = 2    # the resampling uniforms
comptime SEQ_EMISSION = 3    # the hidden Markov model's random emission start
comptime SEQ_PURPOSES = 4


@always_inline
def seq_stream(unit: Int, purpose: Int) -> UInt64:
    return UInt64(unit) * UInt64(SEQ_PURPOSES) + UInt64(purpose)


@always_inline
def seq_uniform(seed: UInt64, stream: UInt64, index: UInt64) -> Float32:
    return rs_uniform_at(rs_stream(seed, stream), index, Float32(0.0), Float32(1.0))


@always_inline
def seq_normal(seed: UInt64, stream: UInt64, index: UInt64) -> Float32:
    return rs_normal_at(rs_stream(seed, stream), index, Float32(0.0), Float32(1.0))
