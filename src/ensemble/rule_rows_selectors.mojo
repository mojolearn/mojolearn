# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SELECTORS OVER AN ESTIMATOR (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_selectors(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link): RFE, RFECV, SelectFromModel, SequentialFeatureSelector. Every form here is
one that every family has: lines alone. (The pipelines, searches and ensembles are differentiated THROUGH their members, by the engine:
autograd/member_compose.mojo.)

WHICH UNIT COMPILES IT: `meta`, which holds the member family ENSEMBLE; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade

comptime SELECTOR_LINES: StaticString = """
RFE.transform,RFECV.transform,SelectFromModel.transform,SequentialFeatureSelector.transform|matrix|||identity
RFE.inverse_transform,RFECV.inverse_transform,SelectFromModel.inverse_transform,SequentialFeatureSelector.inverse_transform|matrix|||identity
RFE.fit_transform,RFECV.fit_transform,SelectFromModel.fit_transform,SequentialFeatureSelector.fit_transform|stated|||chosen
"""


struct SelectorRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 13 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return SELECTOR_LINES


def rule_rows_selectors(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the selectors' classes to one question of the rule door (module note)."""
    return member_rows_of[SelectorRules](operation, ask, made)
