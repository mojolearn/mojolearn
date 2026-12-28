# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREP PROGRAMS' STAGE KERNELS, FIRST RANGE, a STACK UNIT of the split C library (lane w956, 2026-12-27; core/split_unit.mojo):
x_prep/launch_base.mojo's launches, the op words below DEVICE_LAUNCH_CUT_ROWS (core/device_launch_ranges.mojo): the base
family, the preprocessing, second-family, marker and count-data kinds, and the statistics' tests and measures; and from
DEVICE_LAUNCH_SCORE_TAILS on the p-values of the scorecard and the `fast` selectors (x_prep/launch_score_tail.mojo). The prep unit's
device runner calls each by its address, which this unit stores into the runner's table once per process
(x_prep/seam_launch.mojo). It serves no member family and no function table. Exports `mjunit_launchbase_v1` only.

THE TWELVE UNITS launchbase, launchrows, launchrowsmore, launchlaws, launchlawsmore, launchlawslast, launchfunctions, launchfits,
launchsums, launchcensored, launchcensoredmaps and launchcensoredlast hold every stage kernel of the generic launch, which unit prep held: on the 16 GiB laptop that
builds the Apple library its compile passed 16 GiB before the first kernel reached Apple's tools (x_prep/launch.mojo WHAT IT
COSTS TO COMPILE). This root is the form of all twelve. Each imports the one file of its families' kernels: launchbase
x_prep/launch_base.mojo, launchfits x_prep/launch_fits.mojo, launchsums x_prep/launch_sums.mojo, launchfunctions
x_prep/launch_functions.mojo, the three of the censored fits x_prep/launch_censored.mojo, and the five of the laws' rows
x_prep/launch_laws.mojo with their range as a parameter (launchrows x_prep/launch_ktests.mojo too, launchlawslast
x_prep/launch_ks_tail.mojo). THE LAWS ARE THE UNIT'S (lane w969): the eight name the tables of their own laws
(core/law_table.mojo), so an edit of a statistic's file rebuilds the units of its own file, and an edit of a group of laws
(core/law_maps_first.mojo, say) the one of the five and the one of the three whose kernels hold it.
ON A CPU COLUMN each holds nothing and is never asked: a prep program's stages run there through the units stagebase .. stagelast (x_prep/host/seam_stages.mojo)."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.seam_ids_series import SEAM_DEVICE_LAUNCHES
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_LAUNCHBASE
from x_prep.launch_base import base_launches_put
from x_prep.launch_score_tail import score_tail_launches_put


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    # THE COLUMN GUARD (capi/split/unit_cluster.mojo's form): the launches enqueue device kernels, so they are named only in a
    # GPU build
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if seam == SEAM_DEVICE_LAUNCHES:
            base_launches_put(split_int(aa, na, 0), split_int(pp, np, 1))
            score_tail_launches_put(split_int(aa, na, 0), split_int(pp, np, 1))
            return
    raise split_not_here("launchbase", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LAUNCHBASE, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "launchbase")
        raise split_not_here("launchbase", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_launchbase_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
