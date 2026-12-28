# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OWNED PROGRAMS' STACK UNIT of the split C library (audit w981a, 2026-12-28: cut out of the nnrt unit, whose host
compile took 407 s; capi/split/unit_nnrt.mojo CUT AGAIN ON 2026-12-28; core/split_unit.mojo): the part of the NnSession
member that makes, trains, runs, saves and closes a DistributedProgram or a PartitionedProgram
(autograd/session_owned_member.mojo `session_owned_v1`). It serves no member family and no function table
(tools/ops/capi_units.json "nnowned"). Exports `mjunit_nnowned_v1` only.

WHAT A CALL PAYS. The entry is asked once per route (a state's construction) by autograd/member_route_rows_nn1.mojo and
held in the state's plan; a method goes from the member to this library through it (autograd/session_parts.mojo THE CALL
OF A PART), and the drivers' loops run here.

State (Care, a second binary): none of its own; the owned programs' registries, the session store, the state store and
the device contexts are the named shared slots every image reads (core/split_unit.mojo ONE PROCESS-WIDE STATE)."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_unit_hello, split_unit_fail, split_not_here, split_code_of,
)
from core.split_unit_names import SPLIT_UNIT_NNOWNED
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_SESSION_OWNED
from autograd.session_owned_member import session_owned_v1


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of this unit."""
    if which == NNRT_ENTRY_SESSION_OWNED:
        return session_owned_v1
    raise split_not_here("nnowned", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = split_code_of(
            _entry(split_int(pp, np, 1)))
    else:
        raise split_not_here("nnowned", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_NNOWNED, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "nnowned")
        raise split_not_here("nnowned", "operation " + String(operation))


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_neural import NEURAL_GUARDS_OK


@export
def mjunit_nnowned_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
