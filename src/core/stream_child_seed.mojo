# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One seed derived from a stream's seed and a counter: a neural model's child streams (sequence/sequence_member.mojo,
sequence/nn_graph_layer_member.mojo, training/mlp_member.mojo) and the seed of a layer made with none
(core/default_stream.mojo). Integer arithmetic, no family's import. (Moved from sequence/xseq_native_common_run.mojo, lane w718:
core/default_stream.mojo reads it and core imports no family.)"""
from checks.fixture_rng import splitmix64_finalizer


def xseq_stream_child_seed(seed: UInt64, offset: Int) -> UInt64:
    """A derived 63-bit seed: splitmix64 of `seed` and counter `offset`."""
    return splitmix64_finalizer(seed + UInt64(offset + 1) * UInt64(0x9E3779B97F4A7C15)) >> 1
