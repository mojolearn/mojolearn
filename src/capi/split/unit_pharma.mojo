# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PHARMACOMETRICS UNIT of the split C library (lane w860, 2026-12-25: out of the stats unit; core/split_unit.mojo): Nlme
(p3nlme), and the pharmadev, pharmacometrics (f5) and NM-TRAN (p3nlme) function tables. core/member_route_resolve.mojo's and
core/function_route_rows.mojo's statements for them. It answers the front's NM-TRAN values (nlme/state_ops_nlme.mojo) and
hands out the pkpd operations table (pkpd/seam_pkpd_answer.mojo). Exports `mjunit_pharma_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    SPLIT_OP_SEAM, SEAM_SCHEMA_HOOK, split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_PHARMA
# this unit's estimators' and functions' packed schema rows (generated), answered once per estimator per asking binary and
# twice per function per process
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_pharma import schema_rows_pharma
from core.seam_ids_function import SEAM_FUNCTION_SCHEMA_ROWS
from core.function_schema_rows_pharma import function_schema_rows_pharma
from core.split_unit_fn import split_put_function_route
from core.split_hooks_pharma import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from nlme.member_route_rows_p3nlme import p3nlme_route_serves, p3nlme_route
from pkpd.function_rows_f5 import fn_f5_route_serves, fn_f5_route
from nlme.function_rows_p3nlme import fn_p3nlme_route_serves, fn_p3nlme_route
# the calls into this unit, answered by the family modules: from_nmtran's named values (lane split-seams-b), and the pkpd
# table for the linalg rows (lane untangle2-map, 501)
from nlme.state_ops_nlme import state_ops_nlme_answer
from pkpd.seam_pkpd_answer import pkpd_seam_answer


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    """One call of the front or another unit: the seam id, then its words and addresses; each family module answers its own
    seams (`*_answer`: True when the seam is its)."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_pharma.mojo)
        return
    if state_ops_nlme_answer(seam, aa, na, pp, np):
        return
    if pkpd_seam_answer(seam, aa, na, pp, np):  # pkpd/seam_pkpd.mojo (501), once per function plan
        return
    if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
        schema_rows_put(schema_rows_pharma(split_int(pp, np, 1)), aa, na)
        return
    if seam == SEAM_FUNCTION_SCHEMA_ROWS:  # twice per function per process (its plan's build)
        schema_rows_put(function_schema_rows_pharma(split_int(pp, np, 1), split_int(pp, np, 2) != 0), aa, na)
        return
    raise split_not_here("pharma", "seam " + String(seam))


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if p3nlme_route_serves(family):
        return split_with_kind(p3nlme_route(family, device, mode, vendor), kind)
    raise split_not_here("pharma", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_f5_route_serves(table[]):
        split_put_function_route(route_at, fn_f5_route(table[]))
    elif fn_p3nlme_route_serves(table[]):
        split_put_function_route(route_at, fn_p3nlme_route(table[]))
    else:
        raise split_not_here("pharma", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:  # first; HELLO is once per process
        _seam(aa, na, pp, np)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_PHARMA, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # Nlme has no refusal of its own in the resolver's rules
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
        var handled = rule_rows_pharma(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # lane w1120b: the class of this unit (nlme/rule_rows_nlme.mojo), after its functions
            handled = rule_rows_nlme(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    else:
        raise split_not_here("pharma", "operation " + String(operation))


# lane w1110d: the derivative rules of the drug studies live with them (pharmadev/rule_rows_pharma.mojo) and are answered here
# (core/split_unit.mojo SPLIT_OP_RULE)
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from pharmadev.rule_rows_pharma import rule_rows_pharma
from nlme.rule_rows_nlme import rule_rows_nlme


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_pharma_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                     context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
