# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One Philox word as a float32 in [0, 1): the one body, shared by the neural draws (core/philox_neural.mojo, which
imports it back) and by a kernel that draws from core/philox.mojo directly (x_linear/lars.mojo `lars_jitter_row`), which
compiles none of the neural launches (lane w718: moved unchanged from core/philox_neural.mojo). No state."""
from std.memory import bitcast

comptime NRNG_TWO_POW_M24_BITS: UInt32 = 0x33800000


@always_inline
def neural_unit(x: UInt32) -> Float32:
    """`(x >> 8) * 2^-24` in [0, 1), exact: a 24-bit integer times a power of two."""
    var scale = bitcast[DType.float32](NRNG_TWO_POW_M24_BITS)
    return Float32(Int(x >> 8)) * scale
