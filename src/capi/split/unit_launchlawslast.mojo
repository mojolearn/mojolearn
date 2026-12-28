# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' STAGE KERNELS, SIXTH RANGE, a STACK UNIT of the split C library (lane w956, 2026-12-27;
capi/split/unit_launchbase.mojo THE TWELVE UNITS): the op words from DEVICE_LAUNCH_CUT_LAWS_LAST to DEVICE_LAUNCH_CUT_FITS, the
one-sample rows of the further laws on whole numbers (one kernel each) and of the laws whose tails are an integral (six
kernels each; core/law_last.mojo), and at DEVICE_LAUNCH_KS_TAIL the KS tests' tail (x_prep/launch_ks_tail.mojo), which reads one
of those. It serves no member family and no function table. Exports `mjunit_launchlawslast_v1` only."""
from core.device_launch_ranges import DEVICE_LAUNCH_CUT_FITS, DEVICE_LAUNCH_CUT_LAWS_LAST
from core.law_last import LastLaws
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_DEVICE_LAUNCHES
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_LAUNCHLAWSLAST
from x_prep.launch_ks_tail import ks_tail_launch_put
from x_prep.launch_laws import laws_launches_put


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:  # THE COLUMN GUARD (capi/split/unit_launchbase.mojo)
        if seam == SEAM_DEVICE_LAUNCHES:
            laws_launches_put[LastLaws, DEVICE_LAUNCH_CUT_LAWS_LAST, DEVICE_LAUNCH_CUT_FITS](
                split_int(aa, na, 0), split_int(pp, np, 1))
            ks_tail_launch_put(split_int(aa, na, 0), split_int(pp, np, 1))
            return
    raise split_not_here("launchlawslast", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LAUNCHLAWSLAST, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "launchlawslast")
        raise split_not_here("launchlawslast", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_launchlawslast_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                             context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
