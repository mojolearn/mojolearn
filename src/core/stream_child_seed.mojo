# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One seed derived from a stream's seed and a counter: a neural model's child streams (sequence/sequence_member.mojo,
sequence/nn_graph_layer_member.mojo, training/mlp_member.mojo) and the seed of a layer made with none
(core/default_stream.mojo). Integer arithmetic, no import. (Moved from sequence/xseq_native_common_run.mojo, lane w718:
core/default_stream.mojo reads it and core imports no family.)"""


def xseq_stream_child_seed(seed: UInt64, offset: Int) -> UInt64:
    """A derived 63-bit seed: splitmix64 of `seed` and counter `offset`."""
    var z = seed + UInt64(offset + 1) * UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return (z ^ (z >> 31)) >> 1
