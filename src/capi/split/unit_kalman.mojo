# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE-SPACE HOST RUN, DIMENSION BUCKETS 4 AND 8, a STACK UNIT of the split C library (lane w860, 2026-12-25;
core/split_unit.mojo): statespace/host_run.mojo's instances for a state or observation of at most eight dimensions, every
operation, run for the unit series (statespace/seam_host_run.mojo) once a request. The bucket 16 is the units kalmanwide and
kalmanfit. It serves no member family and no function table. A GPU column's series unit runs statespace/device.mojo and asks
for no host run, so there this unit holds none. Exports `mjunit_kalman_v1` only.

This root imports the run DIRECTLY (never statespace/seam_host_run.mojo, whose split form calls this unit)."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_STATESPACE_HOST
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_KALMAN
from statespace.host_run import SS_PART_ALL, ss_host_run
from statespace.request import KalmanRequest


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if seam == SEAM_STATESPACE_HOST:
            var r = MutPointer[KalmanRequest, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
            if r[].nb == 4:
                ss_host_run[4, SS_PART_ALL](r[])
            elif r[].nb == 8:
                ss_host_run[8, SS_PART_ALL](r[])
            else:
                raise split_not_here("kalman", "the state-space run of dimension bucket " + String(r[].nb))
            return
    raise split_not_here("kalman", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_KALMAN, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "kalman")
        raise split_not_here("kalman", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_series import SERIES_GUARDS_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_kalman_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert SERIES_GUARDS_OK, "invalid integrated experiment configuration (series guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
