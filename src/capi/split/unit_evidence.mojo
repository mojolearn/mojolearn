# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODEL-VERIFY FUNCTION UNIT of the split C library (lane split-build round 3, 2026-12-08: from the tools unit,
split by rows file; core/split_unit.mojo): the model_verify (custom_evidence) function table, with
core/function_route_rows.mojo's statements for it. Exports `mjunit_evidence_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_EVIDENCE
# wave 55 (lane w55-fn-verify-tables' seam, wired by lane w55-layers): this unit's functions' packed layout and params
# rows (core/function_schema_rows_evidence.mojo, generated), answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_evidence import function_schema_rows_evidence
from core.split_unit_fn import split_put_function_route
from autograd.function_rows_custom_evidence import fn_custom_evidence_route_serves, fn_custom_evidence_route
# the core verify's lanes of this unit, and the multi-GPU evidence test (sub-lane split-verify: seams 350 / 351)
from core.split_unit import SPLIT_OP_VERIFY, SPLIT_OP_SEAM
from core.verify_table_evidence import verify_evidence_answer
from core.split_verify import SEAM_VERIFY_MULTI_GPU, SEAM_VERIFY_MULTI_GPU_ROLE
from core.multi_gpu_evidence import multi_gpu_evidence, multi_gpu_evidence_role


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_VERIFY:
        verify_evidence_answer(aa, na)  # this unit's core-verify lanes (generated: core/verify_table_evidence.mojo)
        return
    if operation == SPLIT_OP_SEAM:
        # the multi-GPU evidence test (core/seam_verify_evidence.mojo): once per evidence run
        var seam = split_int(pp, np, 0)
        var out_path = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        if seam == SEAM_VERIFY_MULTI_GPU:
            MutPointer[Bool, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[] = multi_gpu_evidence(
                out_path[], split_int(pp, np, 1), split_int(pp, np, 2), split_int(pp, np, 3))
        elif seam == SEAM_VERIFY_MULTI_GPU_ROLE:
            MutPointer[Bool, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))[] = multi_gpu_evidence_role(
                out_path[], MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))[])
        else:
            if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
                schema_rows_put(function_schema_rows_evidence(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
                return
            raise split_not_here("evidence", "seam " + String(seam))
        return
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_EVIDENCE, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        var table = split_table_at(split_int(aa, na, 0))
        if not fn_custom_evidence_route_serves(table[]):
            raise split_not_here("evidence", "the function entry table '" + table[] + "'")
        split_put_function_route(split_int(aa, na, 1), fn_custom_evidence_route(table[]))
        split_put_result(result, 1)
    else:
        raise split_not_here("evidence", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_evidence_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
