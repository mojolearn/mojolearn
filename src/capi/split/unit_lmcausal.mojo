# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL-LM UNIT of the split C library (lane split-build round 3, 2026-12-08: the language unit, measured 14.5
GiB, split by rows file; core/split_unit.mojo): LmCausal (lm3) and the front's two language-model verify commands
(core/seam_lm_verify.mojo). core/member_route_resolve.mojo's statements for the family. Exports `mjunit_lmcausal_v1`
only.

CUT ON 2026-12-28 (lane w981; its host compile took 186 s). The HF models' function tables are the unit lmhub
(capi/split/unit_lmhub.mojo): their entries build no causal model.

WHAT STILL COSTS, AND WHY IT IS NOT CUT HERE. The member (transformer/causal_member.mojo) and the two verify captures
(transformer/verify_lm_capture.mojo) run one model core (transformer/causal_lm_core.mojo), so they stay one unit: two
units would each compile the core. What the core instantiates is the block layers' kernel tables it names by import
(mamba/nn_block_member.mojo `_layer15_entry`, `_transformer_entry`, `_mamba_state_entry`: training/neural_host_dispatch.mojo's
families on the CPU column, the device tables on a GPU column; `_prim_entry` here), the tables the nnsession unit's
NnBlock member also names. One unit could own them and hand out their addresses, as the stack units do, but those
getters are read at a layer's call, per layer and per token: asked through a seam there they would add a lookup on a
per-step path, which is refused (AGENTS.md "No refactor adds cost on a hot path"). The cut that is free is to resolve
each table once when a block or a model is built and keep the EntryRef in its state (mamba/nn_block_member.mojo
NNBlockSlot, transformer/causal_lm_core.mojo's plan, which already keeps `plan.prim`); that edits the members' bodies
and is the nnsession unit's cut as much as this one's (docs/build/HOT_GROUPS.md section 16)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_SEAM,
    SEAM_VERIFY_GENERATION, SEAM_VERIFY_CAUSAL_LM, split_int, split_unit_hello, split_put_text, split_put_plan,
    split_put_result, split_unit_fail, split_with_kind, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_LMCAUSAL
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_lmcausal.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_lmcausal import schema_rows_lmcausal
from transformer.member_route_rows_lm3 import lm3_route_serves, lm3_route, lm3_route_refusal
from transformer.verify_lm_capture import verify_generation, verify_causal_lm
from transformer.front_seam_answer import front_seam_lmcausal_answer  # lane untangle-front: core/seam_capi_results.mojo

comptime _SP = MutPointer[String, MutUntrackedOrigin]


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_VERIFY_GENERATION:
        _SP(unsafe_from_address=split_int(aa, na, 3))[] = verify_generation(
            _SP(unsafe_from_address=split_int(aa, na, 0))[], _SP(unsafe_from_address=split_int(aa, na, 1))[],
            _SP(unsafe_from_address=split_int(aa, na, 2))[])
    elif seam == SEAM_VERIFY_CAUSAL_LM:
        _SP(unsafe_from_address=split_int(aa, na, 5))[] = verify_causal_lm(
            _SP(unsafe_from_address=split_int(aa, na, 0))[], _SP(unsafe_from_address=split_int(aa, na, 1))[],
            _SP(unsafe_from_address=split_int(aa, na, 2))[], _SP(unsafe_from_address=split_int(aa, na, 3))[],
            _SP(unsafe_from_address=split_int(aa, na, 4))[])
    elif front_seam_lmcausal_answer(seam, aa, na, pp, np):  # lane untangle-front: CausalLM.blocks (445)
        pass
    else:
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_lmcausal(split_int(pp, np, 1)), aa, na)
            return
        # (lane w981: the functions' schema rows are the lmhub unit's)
        raise split_not_here("lmcausal", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was fourth)
        _seam(aa, na, pp, np)
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LMCAUSAL, aa, na)
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        # (lane w981: no function table is left here: SPLIT_OP_FN_ROUTE is refused below with every other operation)
        if operation != SPLIT_OP_REFUSAL and operation != SPLIT_OP_ROUTE:
            raise split_not_here("lmcausal", "operation " + String(operation))
        var family = split_int(pp, np, 0)
        if not lm3_route_serves(family):
            raise split_not_here("lmcausal", "the " + member_family_name(family) + " member family")
        if operation == SPLIT_OP_REFUSAL:
            split_put_text(split_int(aa, na, 0), lm3_route_refusal(family, split_int(pp, np, 2), split_int(pp, np, 3),
                split_int(pp, np, 4)))
        else:
            split_put_plan(split_int(aa, na, 0), split_with_kind(lm3_route(family, split_int(pp, np, 2),
                split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_lmcausal_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
