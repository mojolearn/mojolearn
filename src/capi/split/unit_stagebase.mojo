# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' HOST STAGES, FIRST RANGE, a STACK UNIT of the split C library (lane w860, 2026-12-25; core/split_unit.mojo):
x_prep/host/stages_base.mojo's stages of the op words below HOST_STAGE_CUT_MAP (core/host_stage_ranges.mojo), the first half of
the base family, and from HOST_STAGE_SCORE_TAILS on the scorecard's p-values (x_prep/host/stage_score_tail.mojo). The prep unit's runner calls each by its address, which this unit stores into the runner's table once per
process (x_prep/host/seam_stages.mojo). It serves no member family and no function table. Exports `mjunit_stagebase_v1`
only.

THE EIGHT UNITS stagebase, stagemap, stagecells, stagetests, stagefunctions, stagefits, stagesums and stagelast hold every stage
of the prep programs, which took 56 GiB of compiler memory in the prep unit (round r40); this root is the form of all eight, on
every column (a GPU library runs a prep program on the host too). Each imports the files of its own families alone (lane w962,
x_prep/host/stages.mojo's list), so an edit of a family's file rebuilds the units that run it: until then all seven compiled one
file, which imported every family, and were rebuilt together."""
from core.host_stage_ranges import HOST_STAGE_CUT_MAP
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_HOST_STAGES
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_STAGEBASE
from x_prep.host.stage_score_tail import score_tail_stage_put
from x_prep.host.stages_base import base_stages_put


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_HOST_STAGES:
        base_stages_put[0, HOST_STAGE_CUT_MAP](split_int(aa, na, 0), split_int(pp, np, 1))
        score_tail_stage_put(split_int(aa, na, 0), split_int(pp, np, 1))
    else:
        raise split_not_here("stagebase", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_STAGEBASE, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "stagebase")
        raise split_not_here("stagebase", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_stagebase_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
