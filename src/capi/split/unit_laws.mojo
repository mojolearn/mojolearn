# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTION OBJECTS' UNIT of the split C library (lane w822, 2026-12-24: out of the metricsfn unit; core/split_unit.mojo):
the table mojolearn.stats.objects.v1 (Normal, Mixture, truncate, rv_histogram ..). An object's law comes with the call, and its
searches repeat the law's tails, quantiles and densities, so those loops and kernels of every law are compiled here a second time
(core/dist_method_loop.mojo); its summary steps, which stand in no search, run the units dists, distsmore and distslast
(core/seam_dists.mojo). No member family. Exports `mjunit_laws_v1` only."""
from core.dist_law_device import dist_law_device_v1
from core.dist_law_host import dist_law_host_v1
from core.function_schema_rows_laws import function_schema_rows_laws
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_seam import schema_rows_put
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.seam_ids_tails import LAW_ENTRY_OBJECTS_DEVICE, LAW_ENTRY_OBJECTS_HOST, SEAM_LAW_ENTRY
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_code_of, split_int, split_not_here, split_put_result,
    split_table_at, split_unit_fail, split_unit_hello,
)
from core.split_unit_fn import split_put_function_route
from core.split_unit_names import SPLIT_UNIT_LAWS
from metricsfn.function_rows_dist_law import fn_dist_law_route_serves, fn_dist_law_route


def _entry_address(which: Int) raises -> Int:
    """The objects' compute entry of this library's column (sobol_indices' plan, core/seam_law_objects.mojo)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if which == LAW_ENTRY_OBJECTS_HOST:
            return split_code_of(dist_law_host_v1)
    else:
        if which == LAW_ENTRY_OBJECTS_DEVICE:
            return split_code_of(dist_law_device_v1)
    raise split_not_here("laws", "entry " + String(which) + " on this library's column")


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """An entry's address (once per asking function per process) or a function's schema row (twice per function per process)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_LAW_ENTRY:
        split_put_result(result, _entry_address(split_int(pp, np, 1)))
    elif seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_laws(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
    else:
        raise split_not_here("laws", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_dist_law_route_serves(table[]):
        split_put_function_route(route_at, fn_dist_law_route(table[]))
    else:
        raise split_not_here("laws", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LAWS, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("laws", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_laws_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                   context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
