# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT's Philox generator as a value: the counter with its carries, the key, the cached block and the word index, and
its 64-bit and double draws. One body for every column (lane w1078, 2026-12-28: moved here unchanged from
core/philox.mojo, which imports the names back, so the random-forest CPU column (ensemble/host/rf_oracle.mojo) reads it
too and its own ten-scalar copy is gone).

No device import: the rounds are core/philox4x32.mojo, the bounded draw is core/lemire_draw.mojo; the launches that fill
a buffer stay in core/philox.mojo."""

from std.math import fma

from core.lemire_draw import U32Stream
from core.philox4x32 import philox4x32_10


@fieldwise_init
struct PhiloxState(Copyable, Movable, U32Stream):
    """`curandStatePhilox4_32_10_t` and the five functions that drive it, which together are all of RAFT's `PhiloxGenerator` (`rng_device.cuh:426-533`): DI PhiloxGenerator(const DeviceState<PhiloxGenerator>& rng_state, const uint64_t subsequence) { curand_init(rng_state.seed, rng_state.base_subsequence + subsequence, 0, &philox_state); } // `:440-443`..."""

    var ctr: SIMD[DType.uint32, 4]
    var key: SIMD[DType.uint32, 2]
    var output: SIMD[DType.uint32, 4]
    var state: UInt32

    @staticmethod
    @always_inline
    def init(seed: UInt64, subsequence: UInt64, offset: UInt64) -> Self:
        """`curand_init` for Philox (`curand_kernel.h`): state->ctr = make_uint4(0, 0, 0, 0); state->key.x = (unsigned int)seed; state->key.y = (unsigned int)(seed>>32); state->STATE = 0; ..."""
        var s = Self(
            ctr=SIMD[DType.uint32, 4](0, 0, 0, 0),
            key=SIMD[DType.uint32, 2](
                UInt32(seed & 0xFFFFFFFF), UInt32((seed >> 32) & 0xFFFFFFFF)
            ),
            output=SIMD[DType.uint32, 4](0, 0, 0, 0),
            state=0,
        )
        s.skipahead_sequence(subsequence)
        s.skipahead(offset)
        return s^

    @always_inline
    def _incr(mut self):
        """`Philox_State_Incr(s)` (`curand_philox4x32_x.h`), the +1 carry chain across the whole 128-bit counter: if(++s->ctr.x) return; if(++s->ctr.y) return; if(++s->ctr.z) return; ++s->ctr.w;"""
        var c = self.ctr
        c[0] = c[0] + 1
        if c[0] == 0:
            c[1] = c[1] + 1
            if c[1] == 0:
                c[2] = c[2] + 1
                if c[2] == 0:
                    c[3] = c[3] + 1
        self.ctr = c

    @always_inline
    def _incr_n(mut self, n: UInt64):
        """`Philox_State_Incr(s, n)` (`curand_philox4x32_x.h`), +n into the LOW half of the counter: unsigned int nlo = (unsigned int)(n); unsigned int nhi = (unsigned int)(n>>32); s->ctr.x += nlo; if( s->ctr.x < nlo ) nhi++; s->ctr.y += nhi; if(nhi <= s->ctr.y) return; if(++s->ctr.z) return; ++s->ctr.w; THE CARRY TEST IS `nhi <= ctr.y`, NOT `ctr.y < nhi`."""
        var c = self.ctr
        var nlo = UInt32(n & 0xFFFFFFFF)
        var nhi = UInt32((n >> 32) & 0xFFFFFFFF)
        c[0] = c[0] + nlo
        if c[0] < nlo:
            nhi = nhi + 1
        c[1] = c[1] + nhi
        if not (nhi <= c[1]):
            c[2] = c[2] + 1
            if c[2] == 0:
                c[3] = c[3] + 1
        self.ctr = c

    @always_inline
    def _incr_hi(mut self, n: UInt64):
        """`Philox_State_Incr_hi(s, n)` (`curand_philox4x32_x.h`), +n into the HIGH half of the counter: s->ctr.z += nlo; if( s->ctr.z < nlo ) nhi++; s->ctr.w += nhi; THIS IS THE FUNCTION THAT MAKES THREADS INDEPENDENT."""
        var c = self.ctr
        var nlo = UInt32(n & 0xFFFFFFFF)
        var nhi = UInt32((n >> 32) & 0xFFFFFFFF)
        c[2] = c[2] + nlo
        if c[2] < nlo:
            nhi = nhi + 1
        c[3] = c[3] + nhi
        self.ctr = c

    @always_inline
    def _regen(mut self):
        """`state->output = curand_Philox4x32_10(state->ctr, state->key);`"""
        self.output = philox4x32_10(self.ctr, self.key)

    @always_inline
    def skipahead_sequence(mut self, n: UInt64):
        """`skipahead_sequence` (`curand_kernel.h`): `Philox_State_Incr_hi` then regenerate the cached block."""
        self._incr_hi(n)
        self._regen()

    @always_inline
    def skipahead(mut self, n_in: UInt64):
        """`skipahead` (`curand_kernel.h`), n ELEMENTS not n blocks: state->STATE += (n & 3); n /= 4; if( state->STATE > 3 ){ n += 1; state->STATE -= 4; } Philox_State_Incr(state, n); state->output = curand_Philox4x32_10(state->ctr,state->key); `STATE` is a word index inside the 4-word block, so a skip of `n` elements is `n/4` blocks plus `n%4` words,..."""
        var n = n_in
        self.state = self.state + UInt32(n & 3)
        n = n // 4
        if self.state > 3:
            n = n + 1
            self.state = self.state - 4
        self._incr_n(n)
        self._regen()

    @always_inline
    def next_u32(mut self) -> UInt32:
        """`curand(curandStatePhilox4_32_10_t*)` (`curand_kernel.h`): switch(state->STATE++){ default: ret = state->output.x; break; case 1: ret = state->output.y; break; case 2: ret = state->output.z; break; case 3: ret = state->output.w; break; } if(state->STATE == 4){ Philox_State_Incr(state); state->output =..."""
        var s = self.state
        self.state = s + 1
        var ret: UInt32
        if s == 1:
            ret = self.output[1]
        elif s == 2:
            ret = self.output[2]
        elif s == 3:
            ret = self.output[3]
        else:
            ret = self.output[0]
        if self.state == 4:
            self._incr()
            self._regen()
            self.state = 0
        return ret


@always_inline
def philox_next_u64(mut gen: PhiloxState) -> UInt64:
    """`PhiloxGenerator::next_u64`, `rng_device.cuh:455-463`."""
    var a = gen.next_u32().cast[DType.uint64]() & 0xFFFFFFFF
    var b = gen.next_u32().cast[DType.uint64]() & 0xFFFFFFFF
    return a | (b << 32)


@always_inline
def philox_next_double(mut gen: PhiloxState) -> Float64:
    """`PhiloxGenerator::next_double`, `rng_device.cuh:491-497`."""
    var v = philox_next_u64(gen) >> 11
    return Float64(Int(v)) / Float64(Int(UInt64(1) << 53))


@always_inline
def custom_next_uniform_double(
    mut gen: PhiloxState, start: Float64, end: Float64
) -> Float64:
    """`custom_next` for `UniformDistParams<double>`, `rng_device.cuh:163-173`: OutType res; gen.next(res); *val = (res * (params.end - params.start)) + params.start; Note the ORDER: multiply by the span, THEN add the start."""
    var res = philox_next_double(gen)
    return fma(res, end - start, start)  # the default build's fused op (lane/pinned-mul-contract-free)
