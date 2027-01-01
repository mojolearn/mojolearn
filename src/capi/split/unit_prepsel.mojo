# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PREPROCESSING / SELECTION FAMILY UNIT of the split C library (lane split-build round 3, 2026-12-08: from the
classical unit, split by rows file; core/split_unit.mojo): Prep, Select (fam2f, with their route words) and Dummy, with
core/member_route_resolve.mojo's statements for them. Exports `mjunit_prepsel_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.abi.abi_core import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_result, split_unit_fail, split_with_kind,
    split_not_here,
)
from core.split_unit_names import SPLIT_UNIT_PREPSEL
# lane w1110e: the derivative rules of the preprocessing and selection classes live with them (x_prep/rule_rows_transformers.mojo) and
# are answered here (core/split_unit.mojo SPLIT_OP_RULE); an edit of one rebuilds this unit alone
from core.split_unit import SPLIT_OP_RULE
from autograd.rule_door import rule_ask_at, rule_made_at
from x_prep.rule_rows_transformers import rule_rows_transformers
from x_prep.rule_rows_genes import rule_rows_genes
# wave 55 (lane w55-schema-tables' seam, wired by lane w55-layers): this unit's estimators' packed schema rows
# (core/member_schema_rows_prepsel.mojo, generated), answered to SEAM_SCHEMA_ROWS once per estimator per asking binary
from core.member_schema_seam import SEAM_SCHEMA_ROWS, schema_rows_put
from core.member_schema_rows_prepsel import schema_rows_prepsel
# lane w55-layers: this unit's schema hooks (tools/ops/capi_units.json hook_modules: x_prep.prep_schema_hooks), which
# the front and every other unit compiled directly; core/split_hooks_prepsel.mojo is generated into the split stage
from core.split_unit import SEAM_SCHEMA_HOOK
from core.split_hooks_prepsel import split_hooks_answer
from core.split_unit import SPLIT_OP_SEAM
from metricsfn.member_admit_prepsel import member_admit_prepsel_answer
from metricsfn.front_seam_answer import front_seam_prepsel_answer  # lane untangle-front: TargetEncoder's cv (441-442)
from metricsfn.member_route_rows_fam2f import fam2f_route_serves, fam2f_route, fam2f_route_words
# lane w743: Dummy (83): the library's request rules in its own row, no kind rule, no route words
from x_prep.member_route_rows_dummy import dummy_route_serves, dummy_route


def _dummy_answer(operation: Int, family: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """Dummy (lane w743), as core/member_route_resolve.mojo answers it: no rule of its own beyond its row's, no
    kind-dependent route, no words. Once per route question or construction."""
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), split_with_kind(dummy_route(family, split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    else:
        raise split_not_here("prepsel", "operation " + String(operation))


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_SEAM:
        # the front's admission calls (split-seams-b: core/seam_admit.mojo)
        var seam = split_int(pp, np, 0)
        if member_admit_prepsel_answer(seam, aa, na, pp, np):
            return
        if front_seam_prepsel_answer(seam, aa, na, pp, np):  # lane untangle-front: core/seam_door_family.mojo
            return
        if seam == SEAM_SCHEMA_HOOK:  # once per hooked param of a construction (the encoders' categories, spline knots)
            split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_prepsel.mojo)
            return
        if seam == SEAM_SCHEMA_ROWS:  # last: once per estimator per binary, after every per-call seam
            schema_rows_put(schema_rows_prepsel(split_int(pp, np, 1)), aa, na)
            return
        raise split_not_here("prepsel", "seam " + String(seam))
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_PREPSEL, aa, na)
        return
    if operation == SPLIT_OP_RULE:
        # (autograd/rule_door.mojo; ints [the question], addresses [the asker's RuleAsk, its RuleMade])
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_transformers(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        if not handled:  # the tables of counts
            handled = rule_rows_genes(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
        return
    var family = split_int(pp, np, 0)
    if not fam2f_route_serves(family):
        if dummy_route_serves(family):  # asked after Prep and Select, whose questions pay no added compare
            _dummy_answer(operation, family, aa, na, pp, np, result)
            return
        raise split_not_here("prepsel", "the " + member_family_name(family) + " member family")
    if operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), String(""))  # fam2f has no rule of its own in the resolver
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), split_with_kind(fam2f_route(family, split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)), split_int(pp, np, 1)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        var words = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        fam2f_route_words(family, split_int(pp, np, 1), words[])
    else:
        raise split_not_here("prepsel", "operation " + String(operation))


# the experiment-define refusals of this unit's families (lane lost-mechanisms, 2026-12-09; the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK
from core.experiment_guards_prep import PREP_GUARDS_OK


@export
def mjunit_prepsel_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    comptime assert PREP_GUARDS_OK, "invalid integrated experiment configuration (prep guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
