# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BINARY CLASSIFIER'S TWO LINKS, ONE BODY A LINK (lane w1068): class 1's probability and the class code of a raw
score. The predict's transform (gbdt/binary_prediction.mojo `binary_prediction_kernel`), its host twin
(gbdt/host/gbdt_host_entries_impl.mojo `_binary_prediction_range`) and the score of an iteration
(gbdt/methods/stage_score_device.mojo, gbdt/host/stage_score_host.mojo) call them, so an early-stopping score reads
the words predict_proba and predict answer. GPU-free."""
from std.memory import bitcast
from checks.numerics import ftz, identical_sigmoid


@always_inline
def binary_positive(margin: Float32) -> Float32:
    """Class 1's probability, the float32 sigmoid of the raw score, operand and result flushed."""
    return ftz(identical_sigmoid(ftz(margin)))


@always_inline
def binary_code(margin: Float32) -> Int32:
    """1 for a raw score above 0, by its sign and magnitude bits (a positive subnormal is above 0 on a device that
    flushes comparisons too), else 0."""
    var bits = bitcast[DType.uint32](margin)
    var positive = (bits & UInt32(0x80000000)) == 0 and (bits & UInt32(0x7FFFFFFF)) != 0
    return Int32(1) if positive else Int32(0)
