# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' STAGE KERNELS, THE CENSORED FITS UNDER THE MAPS, a STACK UNIT of the split C library (lane w969, 2026-12-27, in
the place of unit launchlogs of lane w961a; capi/split/unit_launchbase.mojo THE TWELVE UNITS): of the op words from
DEVICE_LAUNCH_CUT_CENSORED on those of the law codes DEVICE_LAUNCH_LAW_MAPS .. DEVICE_LAUNCH_LAW_LAST - 1
(core/device_launch_ranges.mojo), the two halves of the 56 maps (core/law_maps_first.mojo, core/law_maps_more.mojo): the censored
likelihood's kernel and the one of both tails' logarithms (goodness_of_fit's samples), a law each (x_prep/launch_censored.mojo). It
serves no member family and no function table. Exports `mjunit_launchcensoredmaps_v1` only."""
from core.device_launch_ranges import DEVICE_LAUNCH_LAW_LAST, DEVICE_LAUNCH_LAW_MAPS
from core.law_maps import MapsOf
from core.law_maps_first import FirstMaps
from core.law_maps_more import MoreMaps
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_DEVICE_LAUNCHES
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_LAUNCHCENSOREDMAPS
from x_prep.launch_censored import censored_launches_put


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    comptime assert (MapsOf[FirstMaps].FIRST == DEVICE_LAUNCH_LAW_MAPS and MapsOf[MoreMaps].FIRST == MapsOf[FirstMaps].END
                     and MapsOf[MoreMaps].END == DEVICE_LAUNCH_LAW_LAST), (
        "unit launchcensoredmaps: its tables are not the laws that core/device_launch_ranges.mojo gives it")
    var seam = split_int(pp, np, 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:  # THE COLUMN GUARD (capi/split/unit_launchbase.mojo)
        if seam == SEAM_DEVICE_LAUNCHES:
            censored_launches_put[MapsOf[FirstMaps]](split_int(aa, na, 0), split_int(pp, np, 1))
            censored_launches_put[MapsOf[MoreMaps]](split_int(aa, na, 0), split_int(pp, np, 1))
            return
    raise split_not_here("launchcensoredmaps", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LAUNCHCENSOREDMAPS, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "launchcensoredmaps")
        raise split_not_here("launchcensoredmaps", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_launchcensoredmaps_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                 context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
