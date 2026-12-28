# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NN59 portable residual-dropout layer graph; no GPU imports.

Philox mapping is core.philox_neural's (block low/high, stream, 0), keyed by
seed low/high. The ten rounds are core/philox4x32.mojo's, a leaf without device
imports, read by this layer's host and GPU routes.
"""
from std.memory import bitcast
from std.math import isfinite
from checks.numerics import ftz,identical_mul,identical_div
from core.philox4x32 import philox4x32_10

# TOMBSTONE: MOJOLEARN_NN59_DROPOUT_RESIDUAL (opt-in fused residual-dropout schedule, no A/B recorded), its A/B baseline switch MOJOLEARN_NN59_CONTROL and the MOJOLEARN_IDN_ALL_OFF term deleted 2026-11-15 by lane/expdel2-32-neural; code recoverable at f75eb67b37.
# Restore: git apply experiments/removed/MOJOLEARN_NN59_DROPOUT_RESIDUAL.patch
# (Sweep 2026-11-15: NN59_DROPOUT_RESIDUAL = False and nn_dropout_residual_cell removed with their readers' dead arms.)


@always_inline
def nn59_unit(seed_lo: UInt32,seed_hi: UInt32,stream: UInt32,index: Int) -> Float32:
    var block = UInt64(index//4)
    var c = SIMD[DType.uint32,4](UInt32(block & 0xffffffff),UInt32((block >> 32) & 0xffffffff),stream,UInt32(0))
    c = philox4x32_10(c,SIMD[DType.uint32,2](seed_lo,seed_hi))
    # 24-bit integer times 2^-24 is exact in FP32 on every column.
    return Float32(Int(c[index%4] >> 8))*bitcast[DType.float32](UInt32(0x33800000))


def residual_dropout_admit(n: Int,offset: Int,p: Float32,
                           seed_lo: Int,seed_hi: Int,stream: Int) raises -> Float32:
    # fast-refusals2 (2026-12-07): the refusal outside IDENTICAL is gone. The
    # Philox draw is integer-exact and the keep-and-scale cell compiles in
    # every mode (identical_mul / identical_div are plain ops in `fast`), so a
    # `fast` library runs the same layer.
    if n<0 or n>2147483647 or offset<0 or offset>9223372036854775807-n:
        raise Error("ValueError: residual_dropout element range exceeds native Philox coordinates")
    if seed_lo<0 or seed_lo>4294967295 or seed_hi<0 or seed_hi>4294967295 or stream<0 or stream>4294967295:
        raise Error("ValueError: residual_dropout seed words and stream must be uint32")
    if not isfinite(p) or p<Float32(0) or p>=Float32(1):
        raise Error("ValueError: residual_dropout p must be finite and in [0,1)")
    var scale = ftz(identical_div(Float32(1),ftz(Float32(1)-ftz(p))))
    if not isfinite(scale) or scale<=Float32(0):
        raise Error("ValueError: residual_dropout scale is not finite and positive")
    return scale


@always_inline
def nn_dropout_cell(value: Float32,p: Float32,scale: Float32,
    seed_lo: UInt32,seed_hi: UInt32,stream: UInt32,index: Int) -> Float32:
    # Probability is part of the portable FP32/FTZ contract too. In particular
    # a subnormal positive threshold must not compare differently against a
    # zero Philox draw on host and a device with denormal-flushing comparisons.
    if nn59_unit(seed_lo,seed_hi,stream,index)>=ftz(p):
        return ftz(identical_mul(ftz(value),ftz(scale)))
    return Float32(0)


