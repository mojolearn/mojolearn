# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SURVIVAL FAMILY UNIT of the split C library (lane w860, 2026-12-25: out of the stats unit; core/split_unit.mojo): Survival
and Survx (surv) and Biomed, and the survival, scorecard, time-varying Cox, Cox path and ECG function tables (f2b, biomed).
core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them. (The random survival forest's
tables are the trees unit's, ensemble/seam_rsf.mojo.) Exports `mjunit_survival_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_SURVIVAL
# this unit's estimators' and functions' packed schema rows (generated), answered once per estimator per asking binary and
# twice per function per process
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_survival import schema_rows_survival
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_survival import function_schema_rows_survival
from core.split_unit_fn import split_put_function_route
from core.split_hooks_survival import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from survival.member_route_rows_surv import surv_route_serves, surv_route, surv_route_refusal
from biomed.member_route_rows_biomed import biomed_route_serves, biomed_route, biomed_route_refusal
from survival.function_rows_f2b import fn_f2b_route_serves, fn_f2b_route
from biomed.function_rows_biomed import fn_biomed_route_serves, fn_biomed_route


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit: a param hook, or a schema row (once per estimator per binary, twice per
    function per process)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_survival.mojo)
    elif seam == SEAM_SCHEMA_ROWS:
        schema_rows_put(schema_rows_survival(split_int(pp, np, 1)), aa, na)
    elif seam == SEAM_FUNCTION_SCHEMA_ROWS:
        schema_rows_put(function_schema_rows_survival(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
    else:
        raise split_not_here("survival", "seam " + String(seam))


def _refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    """`member_route_refusal`'s family rules for this unit's families, in the resolver's order."""
    if surv_route_serves(family):
        return surv_route_refusal(family, device, mode, vendor)
    if biomed_route_serves(family):
        return biomed_route_refusal(family, device, mode, vendor)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if surv_route_serves(family):
        return split_with_kind(surv_route(family, device, mode, vendor), kind)
    if biomed_route_serves(family):
        return split_with_kind(biomed_route(family, device, mode, vendor), kind)
    raise split_not_here("survival", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_f2b_route_serves(table[]):
        split_put_function_route(route_at, fn_f2b_route(table[]))
    elif fn_biomed_route_serves(table[]):
        split_put_function_route(route_at, fn_biomed_route(table[]))
    else:
        raise split_not_here("survival", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_SURVIVAL, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)  # no kind-dependent family here
    elif operation == SPLIT_OP_WORDS:
        pass  # no family of this unit has route words
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_survival(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1110e: the fitters' classes and ComBat
            handled = rule_rows_hazards(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("survival", "operation " + String(operation))


# lane w1110d: the derivative rules of survival, the beats and the scorecard live with them (survival/rule_rows_survival.mojo) and
# are answered here (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from survival.rule_rows_hazards import rule_rows_hazards
from survival.rule_rows_survival import rule_rows_survival


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_survival_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
