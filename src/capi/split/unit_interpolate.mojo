# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INTERPOLATION UNIT of the split C library (lane w981, 2026-12-28: cut out of the decomposition unit, whose host
compile took 270 s; core/split_unit.mojo): scipy.interpolate's function table (interpolate/fn_entry.mojo), with
core/function_route_rows.mojo's statements for it. No member family; it asks no unit and answers no seam but its
functions' schema rows. Exports `mjunit_interpolate_v1` only.

WHY A UNIT. The entry and the files of interpolate/ are read by no member and no other function row
(capi/split/unit_linalgfn.mojo WHY A UNIT), so an edit of an interpolant rebuilds this library alone, and an edit of a
decomposition does not rebuild it.

WHAT A CALL PAYS. Nothing new: a function's route is asked of this unit once per function per process (its plan), as
it was asked of the decomposition unit."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_INTERPOLATE
# this unit's functions' packed layout and params rows (core/function_schema_rows_interpolate.mojo, generated),
# answered twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_interpolate import function_schema_rows_interpolate
from core.split_unit_fn import split_put_function_route
from interpolate.function_rows_interpolate import fn_interpolate_route_serves, fn_interpolate_route  # lane w764


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_interpolate(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("interpolate", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_interpolate_route_serves(table[]):
        split_put_function_route(route_at, fn_interpolate_route(table[]))
    else:
        raise split_not_here("interpolate", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_INTERPOLATE, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_interpolate(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("interpolate", "operation " + String(operation) + " (it holds no member family)")


# lane w1110b: the derivative rules of interpolate live with it (interpolate/rule_rows_interpolate.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from interpolate.rule_rows_interpolate import rule_rows_interpolate


# the experiment-define refusals of this unit's families (the front root asserts all): the decomposition unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_decomposition import DECOMPOSITION_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_interpolate_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert DECOMPOSITION_GUARDS_OK, "invalid integrated experiment configuration (decomposition guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
