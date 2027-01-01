# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""decomposition/seam_iteration_factor.mojo IN A SPLIT BUILD (lane S11; staged over it by tools/ops/capi_split.py, overlay
"decomposition/seam_iteration_factor.mojo", for the front and every unit): the same name, one call of the linear algebra function
unit (capi/split/unit_linalgfn.mojo answers SEAM_ITERATION_FACTOR with its own function's address). Once per integration (the single
form's note). Imports no decomposition module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_u3 import SEAM_ITERATION_FACTOR
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_LINALGFN


def seam_iteration_factor() raises -> NativeDescriptorCall:
    var answer = List[Int](length=1, fill=0)
    var at: List[Int] = [Int(answer.unsafe_ptr())]
    var words = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_LINALGFN, SEAM_ITERATION_FACTOR, at, words^)
    var word = answer[0]  # (written through its address during the call)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the linalgfn unit answered no iteration matrix entry")
    # the thin C function at that address (capi/split/front/x_decomp/seam_linalg.mojo `_call_of`'s form)
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
