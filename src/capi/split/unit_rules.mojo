# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULES' UNIT of the split C library (lane w1110, 2026-12-30; core/split_unit.mojo; AGENTS.md "Where a body lives":
"A derivative rule lives with its operation, in that operation's family, and registers through the rule interface. The
engine imports no family's rules"): the derivative rules that have not yet moved to the unit of the operations they
differentiate (autograd/rule_rows_rules.mojo: the deriver, the kit and the families' rule modules still under
autograd/). It answers ONE operation, SPLIT_OP_RULE, a question of the rule door (autograd/rule_door.mojo), asked by the
units that hold a session or a deriver through capi/split/front/autograd/rule_rows.mojo. No member family, no function
table, no seam, no state: a rule is a program, built and handed back. It asks the front what a caller asks (a function's
signature, a state's attribute: core/verify_c.mojo) and, through the door's address it is handed, another unit's rule.
An edit of a rule rebuilds this library and no unit that holds a session, a kernel or a fit. Exports `mjunit_rules_v1`
only (capi/split/unit_rotations.mojo's form)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_RULE, split_int, split_not_here, split_put_result, split_unit_fail, split_unit_hello,
)
from core.split_unit_names import SPLIT_UNIT_RULES
from autograd.rule_door import rule_ask_at, rule_made_at
from autograd.rule_rows_rules import rule_rows_rules


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_RULE:
        # (ints [the question], addresses [the asker's RuleAsk, its RuleMade]: core/split_unit.mojo SPLIT_OP_RULE)
        var made = rule_made_at(split_int(aa, na, 1))
        var handled = rule_rows_rules(split_int(pp, np, 0), rule_ask_at(split_int(aa, na, 0))[], made[])
        split_put_result(result, 1 if handled else 0)
    elif operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_RULES, aa, na)
    else:
        raise split_not_here("rules", "operation " + String(operation) + " (it holds the derivative rules alone)")


# the experiment-define refusals of this unit's families (the front root asserts all)
from core.six_lane_experiment_guards import SIX_LANE_CONFIGURATION_OK
from core.experiment_guards_base import BASE_GUARDS_OK


@export
def mjunit_rules_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                    context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert SIX_LANE_CONFIGURATION_OK, "invalid integrated experiment configuration (shared guards)"
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
