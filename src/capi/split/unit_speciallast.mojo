# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPECIAL FUNCTIONS' FAMILIES, SECOND HALF, a STACK UNIT of the split C library (lane w860, 2026-12-25; core/split_unit.mojo):
the loops, and on a GPU column the kernels, of core/special_elem_eval.mojo's groups from SPECIAL_GROUPS_LATER on (the modified
Mathieu functions and the spheroidal ones of the second kind, the zeros, integrals and sequences of lane w792, the inverses in
a parameter, the noncentral distributions, the ellipsoidal harmonics, and every family of a complex argument), run for the
unit special (core/seam_special_groups.mojo), once per answered call. It serves no member family and no function table.
Exports `mjunit_speciallast_v1` only.

This root imports the run DIRECTLY (never core/seam_special_groups.mojo, whose split form calls this unit)."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_SPECIAL_GROUP, SPECIAL_GROUPS_LATER
from core.special_elem_call import SpecialCall
from core.special_elem_eval import SX_GROUPS
from core.special_group_run import special_group_run
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_SPECIALLAST


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SPECIAL_GROUP:
        var call = MutPointer[SpecialCall, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var rest = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        special_group_run[not MEMBER_ROUTE_COLUMN_HOST, SPECIAL_GROUPS_LATER, SX_GROUPS - 1](
            call[], split_int(pp, np, 1), rest[], split_int(pp, np, 2))
    else:
        raise split_not_here("speciallast", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_SPECIALLAST, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "speciallast")
        raise split_not_here("speciallast", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_speciallast_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
