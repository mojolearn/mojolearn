# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ONE EVALUATOR OF A STORED PROGRAM, a STACK UNIT of the split C library (lane w1474, 2027-01-02; core/split_unit.mojo;
docs/plans/PROGRAMS_AS_DATA.md section 9, lane 0): the functions whose bodies are programs (composed/run.mojo) and the launches that evaluate a
caller's saved program at many points and do nothing else (composed/points.mojo). It serves no member family and no function table: a function's
entry, in its family's unit, asks it once a call through composed/seam_composed.mojo (the call itself) or composed/seam_points.mojo (the address of
the launches' entry). It asks no unit. Exports
`mjunit_composed_v1` only.

This root imports the runs DIRECTLY (never the seam files, whose split forms call this unit)."""
from composed.points import points_entry_v1
from composed.run import composed_run
from core.composed_ask import ComposedAsk
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_composed import SEAM_COMPOSED_POINTS, SEAM_COMPOSED_RUN
from core.split_unit import SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_code_of, split_int, split_not_here, split_unit_fail, split_unit_hello
from core.split_unit_names import SPLIT_UNIT_COMPOSED


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_COMPOSED_RUN:
        ref ask = MutPointer[ComposedAsk, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[]
        composed_run[not MEMBER_ROUTE_COLUMN_HOST](ask)
        return
    if seam == SEAM_COMPOSED_POINTS:
        # once a call of a family's function; its launches then call this function straight (core/points_ask.mojo)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            points_entry_v1[not MEMBER_ROUTE_COLUMN_HOST])
        return
    raise split_not_here("composed", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_COMPOSED, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "composed")
        raise split_not_here("composed", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_composed_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
