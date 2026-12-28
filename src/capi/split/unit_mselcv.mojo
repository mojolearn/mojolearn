# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VALIDATION TOOLS' UNIT of the split C library (lane w981, 2026-12-28: cut out of the metrics function
unit, whose host compile took 190 s; core/split_unit.mojo): the table of cross_validate, cross_val_score,
cross_val_predict, the curves, the inspection functions and the tools that borrow a fitted estimator
(model_selection/msel_cv_entry.mojo, table mojolearn.msel.cv.v1), with core/function_route_rows.mojo's statements for
it. No member family; it answers no seam but its functions' schema rows. Exports `mjunit_mselcv_v1` only.

WHY A UNIT. That entry reads a search's state through ensemble/ensemble_member.mojo (16,000 lines) and with it 464 of
the 654 files the metrics function unit read, the files of the meta unit; no other function row of the metrics
function unit imports one of them. With the entry here, an edit of a meta-estimator rebuilds this library and the
meta unit, and no longer the metrics functions; an edit of a metric rebuilds this library only when the file is one
the tools read. A fit or a score the tools ask for is made through the resolver and the host door, which in a split
build ask the estimator's own unit, as before.

WHAT A CALL PAYS. Nothing new: a function's route is asked of this unit once per function per process (its plan), as
it was asked of the metrics function unit; every seam the entry crosses (a scorer's value, a nested estimator's unit)
is the one it crossed there."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_FN_ROUTE, SPLIT_OP_SEAM, split_int, split_unit_hello, split_put_result,
    split_unit_fail, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_MSELCV
# this unit's functions' packed layout and params rows (core/function_schema_rows_mselcv.mojo, generated), answered
# twice per function per process (its plan's build)
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.member_schema_seam import schema_rows_put
from core.function_schema_rows_mselcv import function_schema_rows_mselcv
from core.split_unit_fn import split_put_function_route
from model_selection.function_rows_misca import fn_misca_route_serves, fn_misca_route


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_mselcv(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("mselcv", "seam " + String(seam))


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_misca_route_serves(table[]):
        split_put_function_route(route_at, fn_misca_route(table[]))
    else:
        raise split_not_here("mselcv", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_MSELCV, aa, na)
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    else:
        raise split_not_here("mselcv", "operation " + String(operation) + " (it holds no member family)")


# the experiment-define refusals of this unit's families (the front root asserts all): the metrics function unit's
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_linear import LINEAR_GUARDS_OK


@export
def mjunit_mselcv_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert LINEAR_GUARDS_OK, "invalid integrated experiment configuration (linear guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
