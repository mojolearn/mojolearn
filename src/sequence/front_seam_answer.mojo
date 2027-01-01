# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NNLAYER UNIT'S ANSWER TO THE HOST DOOR'S Sequential.layers SEAM (lane untangle-front, 2026-12-09; asked by
capi/split/unit_nnlayer.mojo `_answer`): the split form of core/seam_door_family.mojo sends the property read here
(core/seam_ids_front.mojo layout: addresses [plan, the caller's List[ResultArray]], ints [seam, state]), answered with
the direct call the single form makes. Once per read of the property."""
from core.split_unit import split_int
from core.abi.abi_core import MemberPlan
from core.result_array import ResultArray
from core.seam_ids_front import SEAM_SEQUENTIAL_LAYERS
from autograd.sequential_layers_result import sequential_layers_result


def front_seam_nnlayer_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is Sequential.layers (answered); False otherwise."""
    if seam == SEAM_SEQUENTIAL_LAYERS:
        var plan = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var result = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        sequential_layers_result(plan[], split_int(pp, np, 1), result[])
        return True
    return False
