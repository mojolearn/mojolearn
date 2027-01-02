# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""composed/seam_points.mojo IN A SPLIT BUILD (lane w1474; staged over it by tools/ops/capi_split.py, overlay "composed/seam_points.mojo", for the front
and every unit): the same name, one call of the composed unit (capi/split/unit_composed.mojo answers SEAM_COMPOSED_POINTS with its own function's
address). Once per call of a family's function (the single form's note). Imports no evaluator."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_composed import SEAM_COMPOSED_POINTS
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_COMPOSED


def seam_points() raises -> NativeDescriptorCall:
    var answer = List[Int](length=1, fill=0)
    var at: List[Int] = [Int(answer.unsafe_ptr())]
    var words = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_COMPOSED, SEAM_COMPOSED_POINTS, at, words^)
    var word = answer[0]  # (written through its address during the call)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the composed unit answered no entry")
    # the thin C function at that address (capi/split/front/x_decomp/seam_linalg.mojo `_call_of`'s form)
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
