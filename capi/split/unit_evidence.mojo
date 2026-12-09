# SPDX-License-Identifier: Apache-2.0
"""THE MODEL-VERIFY FUNCTION UNIT of the split C library (lane split-build round 3, 2026-12-08: from the tools unit,
split by rows file; core/split_unit.mojo): the model_verify (custom_evidence) function table, with
core/function_route_rows.mojo's statements for it. Exports `mjunit_evidence_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_EVIDENCE
from core.split_unit_fn import split_put_function_route
from autograd.function_rows_custom_evidence import fn_custom_evidence_route_serves, fn_custom_evidence_route


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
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


@export
def mjunit_evidence_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
