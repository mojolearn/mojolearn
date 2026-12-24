# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TAIL FUNCTIONS' UNIT of the split C library (lane w822, 2026-12-24: out of the metricsfn unit; core/split_unit.mojo):
the table mojolearn.special.tails.v1 (scipy.special's betainc .. gdtrc and every distribution's cdf, sf, ppf, isf, pdf and their
logarithms), and the compiled loops and kernels behind it, handed to the dists unit by address (core/seam_ids_tails.mojo). No
member family. Exports `mjunit_tails_v1` only."""
from core.function_schema_rows_tails import function_schema_rows_tails
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.seam_ids_tails import (
    SEAM_TAILS_ENTRY, TAILS_ENTRY_LAUNCH_DEVICE, TAILS_ENTRY_METHOD_DEVICE, TAILS_ENTRY_METHOD_HOST,
)
# (the entries themselves, never core/seam_tails.mojo's names: a split build stages the split form over it in every unit, so
# those would ask this unit again)
from core.special_tails_device import dist_launch_device_v1, dist_method_device_v1
from core.special_tails_host import dist_method_host_v1
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_code_of, split_int, split_not_here, split_put_result,
    split_table_at, split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_TAILS
from metricsfn.function_rows_special_tails import fn_special_tails_route_serves, fn_special_tails_route


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` of this library's column (each is referenced only on its column, as its callers in the single library)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if which == TAILS_ENTRY_METHOD_HOST:
            return dist_method_host_v1
    else:
        if which == TAILS_ENTRY_METHOD_DEVICE:
            return dist_method_device_v1
        if which == TAILS_ENTRY_LAUNCH_DEVICE:
            return dist_launch_device_v1
    raise split_not_here("tails", "entry " + String(which) + " on this library's column")


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """An entry's address (once per entry per process) or a function's schema row (twice per function per process)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_TAILS_ENTRY:
        split_put_result(result, split_code_of(_entry(split_int(pp, np, 1))))
    elif seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_tails(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
    else:
        raise split_not_here("tails", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_special_tails_route_serves(table[]):
        split_put_function_route(route_at, fn_special_tails_route(table[]))
    else:
        raise split_not_here("tails", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_TAILS, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("tails", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_tails_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
