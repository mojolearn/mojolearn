# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' HOST STAGES, FOURTH RANGE, a STACK UNIT of the split C library (lane w860, 2026-12-25;
capi/split/unit_stagebase.mojo THE EIGHT UNITS): the op words from HOST_STAGE_CUT_ROWS to HOST_STAGE_CUT_FITS
(core/host_stage_ranges.mojo), the k-sample, goodness-of-fit, normality and exact tests and the one-sample rows of the laws
(x_prep/host/stages_rows.mojo), and at HOST_STAGE_KS_TAIL the KS tests' tail (x_prep/host/stage_ks_tail.mojo), which reads one of
those laws. It serves no member family and no function table. Exports `mjunit_stagetests_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_HOST_STAGES
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_STAGETESTS
from x_prep.host.stage_ks_tail import ks_tail_stage_put
from x_prep.host.stages_rows import rows_stages_put


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_HOST_STAGES:
        rows_stages_put(split_int(aa, na, 0), split_int(pp, np, 1))
        ks_tail_stage_put(split_int(aa, na, 0), split_int(pp, np, 1))
    else:
        raise split_not_here("stagetests", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_STAGETESTS, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "stagetests")
        raise split_not_here("stagetests", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_stagetests_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
