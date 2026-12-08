# SPDX-License-Identifier: Apache-2.0
"""THE CLASSICAL FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form of
capi/split/unit_neural.mojo): Scaler, KMeans, Linear (core/member_route_rows_own.mojo), Logistic, XLinear, Sgd, Cd,
LinearSvm (fam2a), Prep, Select (fam2f, with route words), and the function tables of the metrics rows, f1, f2a, f8 and
misca. The statements are core/member_route_resolve.mojo's and core/function_route_rows.mojo's for these families and
tables, in the same order. Exports `mjunit_classical_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_function_route, split_put_result,
    split_unit_fail, split_with_kind, split_library_refusal, split_table_at, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_CLASSICAL
from core.member_route_rows_own import own_route_serves, own_route_row
from core.member_route_rows_fam2a import fam2a_route_serves, fam2a_route
from core.member_route_rows_fam2f import fam2f_route_serves, fam2f_route, fam2f_route_words
from core.function_rows_metrics import fn_metrics_route_serves, fn_metrics_route
from core.function_rows_f1 import fn_f1_route_serves, fn_f1_route
from core.function_rows_f2a import fn_f2a_route_serves, fn_f2a_route
from core.function_rows_f8 import fn_f8_route_serves, fn_f8_route
from core.function_rows_misca import fn_misca_route_serves, fn_misca_route


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if fam2a_route_serves(family):
        return split_with_kind(fam2a_route(family, device, mode, vendor), kind)
    if fam2f_route_serves(family):
        return split_with_kind(fam2f_route(family, device, mode, vendor), kind)
    if own_route_serves(family):
        # core/member_route_resolve.mojo `_own_route`: the library's rules, then the row
        var refusal = split_library_refusal(device, mode, vendor)
        if refusal.byte_length() > 0:
            raise Error(refusal)
        return split_with_kind(own_route_row(family, device, mode, vendor), kind)
    raise split_not_here("classical", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_metrics_route_serves(table[]):
        split_put_function_route(route_at, fn_metrics_route(table[]))
    elif fn_f1_route_serves(table[]):
        split_put_function_route(route_at, fn_f1_route(table[]))
    elif fn_f2a_route_serves(table[]):
        split_put_function_route(route_at, fn_f2a_route(table[]))
    elif fn_f8_route_serves(table[]):
        split_put_function_route(route_at, fn_f8_route(table[]))
    elif fn_misca_route_serves(table[]):
        split_put_function_route(route_at, fn_misca_route(table[]))
    else:
        raise split_not_here("classical", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_CLASSICAL, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # no family here has a rule of its own
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        var family = split_int(pp, np, 0)
        if fam2f_route_serves(family):
            var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
            fam2f_route_words(family, split_int(pp, np, 1), words[])
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("classical", "operation " + String(operation))


@export
def mjunit_classical_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
