# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF RobustScaler.fit_transform (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_robust(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes: the formula is
preprocessing.robust_scale's (x_prep/rules_columns.mojo `tables_robust`: the medians and the quantiles are the rows' own).

WHICH UNIT COMPILES IT: `prepfn`, which compiles that formula for the function, so that it is compiled once; the class's other methods
are the unit prepsel's (x_prep/rule_rows_transformers.mojo; capi/split/front/autograd/rule_rows.mojo `_beside`). The single library
calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from x_prep.rules_columns import tables_robust

comptime ROBUST_LINES: StaticString = """
RobustScaler.fit_transform|stated||with_centering,with_scaling,quantile_range,unit_variance|robust
"""


struct RobustRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 17 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return ROBUST_LINES

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        var x = s.arg(String("X"))
        return tables_robust(call, s, x) if x >= 0 else -1


def rule_rows_robust(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of RobustScaler.fit_transform to one question of the rule door (module note)."""
    return member_rows_of[RobustRules](operation, ask, made)
