# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""linprog's AND milp's FLOAT64 METHODS, a STACK UNIT of the split C library (lane w1434, 2027-01-01: out of the optimize unit;
core/split_unit.mojo): operations 3, 7, 8 and 9 of the optimize table (optimize/words.mojo) on this library's column, by
optimize/host/host_lp64.mojo or optimize/lp_spread.mojo. It serves no member family and no function table: the optimize unit's table and
its transport problems ask it (optimize/seam_lp64.mojo, optimize/host/seam_lp64.mojo). Exports `mjunit_linprog_v1` only.

This root imports the two runs DIRECTLY (never the two seam files, whose split forms call this unit)."""
from std.memory import bitcast

from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words
from core.seam_ids_series import SEAM_OPTIMIZE_LP64
from core.split_unit import SPLIT_OP_HELLO, SPLIT_OP_SEAM, split_int, split_not_here, split_unit_fail, split_unit_hello
from core.split_unit_names import SPLIT_UNIT_LINPROG
from optimize.host.host_lp64 import optimize_lp64_host
from optimize.lp_spread import optimize_lp64_on_device


def _lp64(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One run: ints [the seam, the operation, the count of its plan words, those, its settings' bits], the operation's own addresses
    (admitted by the asker, optimize/words.mojo `optimize_native_words`)."""
    var addresses = native_descriptor_words(aa, na)
    var words = List[Int]()
    var settings = List[Float64]()
    var first_setting = 3 + split_int(pp, np, 2)
    for i in range(3, np):  # small-loop(the operation's plan words and settings)
        if i < first_setting:
            words.append(split_int(pp, np, i))
        else:
            settings.append(bitcast[DType.float64](Int64(split_int(pp, np, i))))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        optimize_lp64_host(split_int(pp, np, 1), addresses, words, settings)
    else:
        optimize_lp64_on_device(split_int(pp, np, 1), addresses, words, settings)


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_OPTIMIZE_LP64:  # once per call of the optimize table's float64 linear programs
        _lp64(aa, na, pp, np)
    else:
        raise split_not_here("linprog", "seam " + String(seam))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LINPROG, aa, na)
    else:
        # a stack unit serves no family, function table or verify lane (tools/ops/capi_units.json "linprog")
        raise split_not_here("linprog", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_linprog_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
