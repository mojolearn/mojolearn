# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE MERGING CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_merges(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form | the
fitted attribute | the parameters | the link): Birch and FeatureAgglomeration. Every form here is one that every family has: lines
alone.

WHICH UNIT COMPILES IT: `density`, which holds the member family HIERARCHY; KernelDensity's rule is asked of the unit kernel
(kernel_methods/rule_rows_kernels.mojo). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade

comptime MERGE_LINES: StaticString = """
Birch.transform|centres|subcluster_centers_||
FeatureAgglomeration.transform|matrix||pooling_func|identity
FeatureAgglomeration.inverse_transform|matrix|||identity
"""


struct MergeRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 5 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return MERGE_LINES


def rule_rows_merges(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the merging classes to one question of the rule door (module note)."""
    return member_rows_of[MergeRules](operation, ask, made)
