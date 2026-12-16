# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURAL SESSION / TRAINING UNIT of the split C library (lane split-build round 3, 2026-12-08: from the neural
unit, split by rows file; core/split_unit.mojo): NnSession (nn1), NnBlock (nn3), NnOptim, NnSchedule, NnGenerator
(nn2b), the nn1 and nn2b function tables, their schema hooks and the host door's NN_OPTIM device word
(core/seam_nn_optim.mojo), with core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for
them. Exports `mjunit_nnsession_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM,
    SEAM_SCHEMA_HOOK, SEAM_OPTIM_DEVICE_SET, SEAM_SCHEDULE_CONFIG_DEVICE, split_int, split_unit_hello, split_put_text, split_put_plan,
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
from core.split_unit import SPLIT_OP_VERIFY
from core.verify_table_nnsession import verify_nnsession_answer
from core.split_unit_fn import split_put_function_route
from core.split_hooks_nnsession import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from autograd.member_route_rows_nn1 import nn1_route_serves, nn1_route
from mamba.member_route_rows_nn3 import nn3_route_serves, nn3_route
from training.member_route_rows_nn2b import nn2b_route_serves, nn2b_route, nn2b_route_refusal
from autograd.function_rows_nn1 import fn_nn1_route_serves, fn_nn1_route
from training.function_rows_nn2b import fn_nn2b_route_serves, fn_nn2b_route
from training.optim_member import optim_member_device_set
from training.schedule_schema import schedule_config_device_put
from core.member_schema_types import SchemaValue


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
        elif seam == SEAM_OPTIM_DEVICE_SET:
            var word = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            optim_member_device_set(split_int(pp, np, 1), word[], split_int(pp, np, 2))
        elif seam == SEAM_SCHEDULE_CONFIG_DEVICE:  # lane core10: core/seam_nn_optim.mojo's split form, its four lists
            var given_keys = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            var given_values = MutPointer[List[SchemaValue], MutUntrackedOrigin](
                unsafe_from_address=split_int(aa, na, 1))
            var keys = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
            var values = MutPointer[List[SchemaValue], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
            schedule_config_device_put(given_keys[], given_values[], keys[], values[])
        else:
            if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
                schema_rows_put(schema_rows_nnsession(split_int(pp, np, 1)), aa, na)
                return
            if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
                schema_rows_put(function_schema_rows_nnsession(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
                return
            raise split_not_here("nnsession", "seam " + String(seam))
    elif operation == SPLIT_OP_VERIFY:
        verify_nnsession_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_nnsession.mojo)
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
    else:
        raise split_not_here("nnsession", "operation " + String(operation))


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
