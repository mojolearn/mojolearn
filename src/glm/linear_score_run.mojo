# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The two binary64 sums of an R^2 program over the metrics program entry (GaussianProcessRegressor's score program,
gaussian_process/gp_native_score.mojo). Every linear regressor's score is the library's one R^2 body
(metricsfn/member_score.mojo, through core/seam_metrics.mojo)."""
from std.memory import bitcast
from glm.linear_score_program import LinearR2Layout
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.xmetrics_descriptor_schema import MP_CAPABILITIES, MP_HAS_RANGES, MP_RUN_OUT, MP_RUN_RANGES
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch


@fieldwise_init
struct MetricR2Sums(ImplicitlyCopyable, Movable):
    var numerator: Float64
    var denominator: Float64


def linear_r2_execute(entry: NativeDescriptorCall, layout: LinearR2Layout, address: Int,
    inputs: List[Int32], ranges: Bool) raises -> MetricR2Sums:
    """Execute the program with admitted native input-range records.

    Input preparation is separate so callers that already own resident inputs
    retain their exact store handles and copy route.
    """
    var numerator = layout.numerator
    var denominator = layout.denominator
    var outputs: List[Int32] = [Int32(numerator), Int32(numerator + 2), -1, 1,
        Int32(denominator), Int32(denominator + 2), -1, 1]
    var stages = len(layout.program.words) // 16
    var words_address = Int(layout.program.words.unsafe_ptr())
    try:
        var capabilities = native_descriptor_call(entry, MP_CAPABILITIES, [], [], [])
        if ranges and capabilities & MP_HAS_RANGES:
            _ = native_descriptor_call(entry, MP_RUN_RANGES,
                [address, words_address, Int(inputs.unsafe_ptr()), Int(outputs.unsafe_ptr())],
                [layout.program.size, stages, len(inputs) // 3, 2], [])
        else:
            _ = native_descriptor_call(entry, MP_RUN_OUT,
                [address, words_address, Int(outputs.unsafe_ptr())], [layout.program.size, stages, 2], [])
        _ = outputs  # read by address inside the calls above: named again so it outlives them (lane lastuse-addr-arg)
        var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)
        var numerator_bits = UInt64(words[unsafe_offset=numerator]) | (UInt64(words[unsafe_offset=numerator + 1]) << UInt64(32))
        var denominator_bits = UInt64(words[unsafe_offset=denominator]) | (UInt64(words[unsafe_offset=denominator + 1]) << UInt64(32))
        var num = bitcast[DType.float64](numerator_bits)
        var den = bitcast[DType.float64](denominator_bits)
        return MetricR2Sums(num, den)
    finally:
        _ = inputs
        _ = outputs
