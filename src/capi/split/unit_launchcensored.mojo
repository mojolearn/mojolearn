# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' STAGE KERNELS, THE CENSORED FITS, a STACK UNIT of the split C library (lane w956, 2026-12-27;
capi/split/unit_launchbase.mojo THE TWELVE UNITS): of the op words from DEVICE_LAUNCH_CUT_CENSORED on
(core/device_launch_ranges.mojo) the start's sample and those of the law codes below DEVICE_LAUNCH_LAW_MAPS, norm .. gamma and
core/contin_d64.mojo's 36 laws (core/law_six.mojo, core/law_further.mojo): the censored likelihood's kernel and, since lane w969, the
one of both tails' logarithms (goodness_of_fit's samples), a law each (x_prep/launch_censored.mojo; units launchcensoredmaps and
launchcensoredlast hold the later laws'). It serves no member family and no function table. Exports `mjunit_launchcensored_v1`
only."""
from core.device_launch_ranges import DEVICE_LAUNCH_LAW_MAPS
from core.law_further import FurtherLaws
from core.law_six import SixLaws
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_DEVICE_LAUNCHES
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_LAUNCHCENSORED
from x_prep.launch_censored import censored_launches_put, place_launch_put


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    comptime assert (SixLaws.FIRST == 0 and FurtherLaws.FIRST == SixLaws.END and FurtherLaws.END == DEVICE_LAUNCH_LAW_MAPS), (
        "unit launchcensored: its tables are not the laws that core/device_launch_ranges.mojo gives it")
    var seam = split_int(pp, np, 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:  # THE COLUMN GUARD (capi/split/unit_launchbase.mojo)
        if seam == SEAM_DEVICE_LAUNCHES:
            place_launch_put[SixLaws](split_int(aa, na, 0), split_int(pp, np, 1))
            censored_launches_put[SixLaws](split_int(aa, na, 0), split_int(pp, np, 1))
            censored_launches_put[FurtherLaws](split_int(aa, na, 0), split_int(pp, np, 1))
            return
    raise split_not_here("launchcensored", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LAUNCHCENSORED, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "launchcensored")
        raise split_not_here("launchcensored", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_launchcensored_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                             context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
