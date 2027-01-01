# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE C ROOT'S CALLS INTO FAMILY RESULT BUILDERS (lane untangle-front, 2026-12-09; the form of core/seam_neural.mojo):
capi/mojolearn_core_capi.mojo answers two RESULT attributes with a family's own body; this module holds the one call of
each, so the C root imports no family module. In the single library each is the direct call, inlined (@always_inline:
no call added, the same module edges the root had). A split build stages capi/split/front/core/seam_capi_results.mojo
over this file: the same names through the family's unit (core/split_unit.mojo SPLIT_OP_SEAM; ids
core/seam_ids_front.mojo; the unit answers with the direct call).

  seam_conformal_held_result   a conformal class's estimator_ / estimators_ (the CONFORMAL family's unit, meta)
  seam_causal_blocks_result    CausalLM.blocks (the LM_CAUSAL family's unit)

Each once per read of the attribute; the C root asks a model-free question first (core/seam_front_words.mojo
`conformal_held_names`, CAUSAL_BLOCKS_NAME and the family word), so no other read reaches a unit."""
from core.abi.abi_core import MemberPlan
from core.member_state_entry import MemberStatePtr
from core.result_store import ResultArray
from conformal.conformal_held_result import conformal_held_result
from transformer.causal_blocks_result import causal_blocks_result


@always_inline
def seam_conformal_held_result(plan: MemberPlan, state: Int, name: String) raises -> List[ResultArray]:
    """conformal/conformal_held_result.mojo `conformal_held_result`."""
    return conformal_held_result(plan, state, name)


@always_inline
def seam_causal_blocks_result(entry: MemberStatePtr, handle: Int) raises -> List[ResultArray]:
    """transformer/causal_blocks_result.mojo `causal_blocks_result`."""
    return causal_blocks_result(entry, handle)
