# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Explicit bounded order statistics without sorted/permutation materialization.

The rank-count control is the only route (the I19 radix arm is deleted). Unsigned key decisions and stable original-position
secondary keys are exact integers. No estimator/default profile changes.
"""
from std.memory import bitcast
from max.gpu.host import DeviceBuffer,DeviceContext
from checks.numerics import ftz
from x_prep.common import canon
from x_prep.dradix import radix_key

# TOMBSTONE: MOJOLEARN_IDN_RAGGED_RADIX_SELECT (opt-in arm, never run) deleted 2026-11-15 by lane/expdel2-36-neural-series-linear; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_RAGGED_RADIX_SELECT.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella, EXP:2438; every IDENTICAL default kept) deleted 2026-11-15 by lane/expdel2-36-neural-series-linear; code recoverable at 145be10898.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-36-neural-series-linear.patch; record in docs/TOMBSTONES.md.
comptime SELECT_TPB=128

@always_inline
def _select_key(v: Float32,categories: Int32) -> UInt32:
    var value=ftz(v)
    if categories!=0:
        value=canon(value)
    return radix_key(bitcast[DType.uint32](value))


