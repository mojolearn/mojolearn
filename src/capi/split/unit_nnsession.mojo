# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL SESSION / TRAINING UNIT of the split C library (lane split-build round 3, 2026-12-08: from the neural
unit, split by rows file; core/split_unit.mojo): NnSession (nn1), NnBlock (nn3), NnOptim, NnSchedule, NnGenerator
(nn2b), the nn1 and nn2b function tables and their schema hooks (lane w662: the host door's NN_OPTIM device word and
the schedules' from_config device, core/seam_nn_optim.mojo, are removed), with core/member_route_resolve.mojo's and
core/function_route_rows.mojo's statements for them. Exports `mjunit_nnsession_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM,
    SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan,
    split_put_result, split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_NNSESSION
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_nnsession.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_nnsession import schema_rows_nnsession
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_nnsession.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_nnsession import function_schema_rows_nnsession
from core.split_unit_fn import split_put_function_route
from core.split_hooks_nnsession import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from autograd.member_route_rows_nn1 import nn1_route_serves, nn1_route
from mamba.member_route_rows_nn3 import nn3_route_serves, nn3_route
from training.member_route_rows_nn2b import nn2b_route_serves, nn2b_route, nn2b_route_refusal
from autograd.function_rows_nn1 import fn_nn1_route_serves, fn_nn1_route
from training.function_rows_nn2b import fn_nn2b_route_serves, fn_nn2b_route


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if nn1_route_serves(family):
        return split_with_kind(nn1_route(family, device, mode, vendor), kind)
    if nn3_route_serves(family):
        return split_with_kind(nn3_route(family, device, mode, vendor), kind)
    if nn2b_route_serves(family):
        return split_with_kind(nn2b_route(family, device, mode, vendor), kind)
    raise split_not_here("nnsession", "the " + member_family_name(family) + " member family")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # audit2-seams (2026-12-09): first of the operations (was third)
        var seam = split_int(pp, np, 0)
        if seam == SEAM_SCHEMA_HOOK:
            split_hooks_answer(aa, na, pp, np)
        else:
            if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
                schema_rows_put(schema_rows_nnsession(split_int(pp, np, 1)), aa, na)
                return
            if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
                schema_rows_put(function_schema_rows_nnsession(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
                return
            raise split_not_here("nnsession", "seam " + String(seam))
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNSESSION, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        var family = split_int(pp, np, 0)
        var text = String("")
        if nn2b_route_serves(family):
            text = nn2b_route_refusal(family, split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4))
        split_put_text(split_int(aa, na, 0), text^)
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if fn_nn1_route_serves(table[]):
            split_put_function_route(split_int(aa, na, 1), fn_nn1_route(table[]))
        elif fn_nn2b_route_serves(table[]):
            split_put_function_route(split_int(aa, na, 1), fn_nn2b_route(table[]))
        else:
            raise split_not_here("nnsession", "the function entry table '" + table[] + "'")
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_training(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: the blocks fed token by token
            handled = rule_rows_blocks(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # the optimizers' steps
            handled = rule_rows_optim(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("nnsession", "operation " + String(operation))


# lane w1110b: the derivative rules of training's functions live with them (training/rule_rows_training.mojo) and are answered
# here (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from mamba.rule_rows_blocks import rule_rows_blocks
from training.rule_rows_training import rule_rows_training
from training.rule_rows_optim import rule_rows_optim


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnsession_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
