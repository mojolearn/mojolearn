# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPARSE AND MATRIX-FREE STIFF INTEGRATIONS, a STACK UNIT of the split C library (lane S11, 2027-01-01; core/split_unit.mojo): BDF, Radau, an
implicit-explicit pair and two exponential methods over one large state spread over the column's threads, and their adjoint
(stiff/run.mojo). It serves no member family and no function table: integrate.solve_ivp and integrate.solve_ivp_vjp, in the optimize unit,
ask it (optimize/stiff_call.mojo through stiff/seam_stiff.mojo), once a call; it asks the linear algebra function unit for its
factorizations (decomposition/seam_iteration_factor.mojo). Exports `mjunit_stiff_v1` only.

This root imports the run DIRECTLY (never the seam file, whose split form calls this unit)."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_u3 import SEAM_STIFF_SOLVE
from core.split_unit import SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello
from core.split_unit_names import SPLIT_UNIT_STIFF
from core.stiff_ask import StiffAsk
from stiff.run import stiff_solve


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam != SEAM_STIFF_SOLVE:
        raise split_not_here("stiff", "seam " + String(seam))
    ref ask = MutPointer[StiffAsk, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[]
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        stiff_solve[False](ask)
    else:
        stiff_solve[True](ask)


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_STIFF, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "stiff")
        raise split_not_here("stiff", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_stiff_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
