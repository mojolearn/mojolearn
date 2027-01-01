# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIGNAL FAMILY UNIT of the split C library (lane w860, 2026-12-25: out of the series unit; core/split_unit.mojo): Signal,
Fft (sigspec) and SignalSpatial (new_csp), and the signal, spectral, cross-spectral and FFT function tables.
core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them. (scipy.signal's designs, responses
and systems are the unit filters.) Exports `mjunit_signal_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_SIGNAL
# lane w1110b: the derivative rules of fft and signal live with them (signal/rule_rows_signal.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE), for the functions of the filters unit's tables too (capi/split/front/autograd/
# rule_rows.mojo `_beside`); so are the integrals of samples' (signal/rule_rows_integrals.mojo). An edit of one rebuilds this
# unit alone
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from signal.rule_rows_integrals import rule_rows_integrals
from signal.rule_rows_signal import rule_rows_signal
from signal.rule_rows_transforms import rule_rows_transforms
# this unit's estimators' and functions' packed schema rows (generated), answered once per estimator per asking binary and
# twice per function per process
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_signal import schema_rows_signal
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_signal import function_schema_rows_signal
from core.split_unit_fn import split_put_function_route
from core.split_hooks_signal import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from signal.member_route_rows_sigspec import sigspec_route_serves, sigspec_route, sigspec_route_refusal
from signal.member_route_rows_new_csp import signal_spatial_route_serves, signal_spatial_route
from signal.function_rows_new_signal import fn_new_signal_route_serves, fn_new_signal_route
from signal.function_rows_new_csp import fn_new_csp_route_serves, fn_new_csp_route
from signal.function_rows_f4 import fn_f4_route_serves, fn_f4_route
from x_fft.function_rows_fft import fn_fft_route_serves, fn_fft_route  # lane untangle2-map: the FFT table, from f3b


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit: a param hook, or a schema row (once per estimator per binary, twice per
    function per process)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_signal.mojo)
    elif seam == SEAM_SCHEMA_ROWS:
        schema_rows_put(schema_rows_signal(split_int(pp, np, 1)), aa, na)
    elif seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_signal(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
    else:
        raise split_not_here("signal", "seam " + String(seam))


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if sigspec_route_serves(family):
        return split_with_kind(sigspec_route(family, device, mode, vendor), kind)
    if signal_spatial_route_serves(family):
        return split_with_kind(signal_spatial_route(family, device, mode, vendor), kind)
    raise split_not_here("signal", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_f4_route_serves(table[]):
        split_put_function_route(route_at, fn_f4_route(table[]))
    elif fn_new_signal_route_serves(table[]):
        split_put_function_route(route_at, fn_new_signal_route(table[]))
    elif fn_new_csp_route_serves(table[]):
        split_put_function_route(route_at, fn_new_csp_route(table[]))
    elif fn_fft_route_serves(table[]):
        split_put_function_route(route_at, fn_fft_route(table[]))
    else:
        raise split_not_here("signal", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_SIGNAL, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        var family = split_int(pp, np, 0)
        var text = String("")
        if sigspec_route_serves(family):
            text = sigspec_route_refusal(family, split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4))
        split_put_text(split_int(aa, na, 0), text^)
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_signal(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:
            handled = rule_rows_integrals(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: the spherical transforms' and the spatial filters' classes
            handled = rule_rows_transforms(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("signal", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_signal_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
