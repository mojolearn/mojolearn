# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' STAGE KERNELS, SECOND RANGE, a STACK UNIT of the split C library (lane w956, 2026-12-27;
capi/split/unit_launchbase.mojo THE TWELVE UNITS): the op words from DEVICE_LAUNCH_CUT_ROWS to DEVICE_LAUNCH_CUT_ROWS_MORE, the
k-sample, goodness-of-fit, normality and exact tests' (x_prep/launch_ktests.mojo) and the one-sample rows (six kernels a continuous
law) of norm .. gamma, the seven first laws on whole numbers (core/law_six.mojo) and core/contin_d64.mojo's first eighteen
(core/law_further.mojo). It serves no member family and no function table. Exports `mjunit_launchrows_v1` only."""
from core.device_launch_ranges import DEVICE_LAUNCH_CUT_ROWS_FURTHER, DEVICE_LAUNCH_CUT_ROWS_LAWS, DEVICE_LAUNCH_CUT_ROWS_MORE
from core.law_further import FurtherLaws
from core.law_six import SixLaws
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_DEVICE_LAUNCHES
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_LAUNCHROWS
from x_prep.launch_ktests import ktests_launches_put
from x_prep.launch_laws import laws_launches_put


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:  # THE COLUMN GUARD (capi/split/unit_launchbase.mojo)
        if seam == SEAM_DEVICE_LAUNCHES:
            ktests_launches_put(split_int(aa, na, 0), split_int(pp, np, 1))
            laws_launches_put[SixLaws, DEVICE_LAUNCH_CUT_ROWS_LAWS, DEVICE_LAUNCH_CUT_ROWS_FURTHER](
                split_int(aa, na, 0), split_int(pp, np, 1))
            laws_launches_put[FurtherLaws, DEVICE_LAUNCH_CUT_ROWS_FURTHER, DEVICE_LAUNCH_CUT_ROWS_MORE](
                split_int(aa, na, 0), split_int(pp, np, 1))
            return
    raise split_not_here("launchrows", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LAUNCHROWS, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "launchrows")
        raise split_not_here("launchrows", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_launchrows_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
