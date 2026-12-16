# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LMCAUSAL UNIT'S ANSWER TO THE C ROOT'S CausalLM.blocks SEAM (lane untangle-front, 2026-12-09; asked by
capi/split/unit_lmcausal.mojo `_seam`): the split form of core/seam_capi_results.mojo sends the attribute read here
(core/seam_ids_front.mojo layout: addresses [the caller's List[ResultArray]], ints [seam, entry address, handle]),
answered with the direct call the single form makes. Once per read of the attribute."""
from core.split_unit import split_int
from core.member_state_entry import MemberStatePtr
from core.result_store import ResultArray
from core.seam_ids_front import SEAM_CAUSAL_BLOCKS
from transformer.causal_blocks_result import causal_blocks_result


def front_seam_lmcausal_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is CausalLM.blocks (answered); False otherwise."""
    if seam == SEAM_CAUSAL_BLOCKS:
        MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            causal_blocks_result(MemberStatePtr(unsafe_from_address=split_int(pp, np, 1)), split_int(pp, np, 2)))
        return True
    return False
