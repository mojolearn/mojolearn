# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF PatchExtractor (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_extractors(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes: image/rules_patches.mojo's formula
of extract_patches_2d, image after image.

WHICH UNIT COMPILES IT: `image`, which holds the member family IMAGE_FEATURES; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from image.rules_patches import choices_patches

comptime EXTRACTOR_LINES: StaticString = """
PatchExtractor.transform,PatchExtractor.fit_transform|stated||patch_size,max_patches|patches
"""


struct ExtractorRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 14 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return EXTRACTOR_LINES

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        var x = s.arg(String("X"))
        if x < 0:
            return -1
        return choices_patches(call, s, x) if s.p.rank(x) == 3 or s.p.rank(x) == 4 else -1


def rule_rows_extractors(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of PatchExtractor to one question of the rule door (module note)."""
    return member_rows_of[ExtractorRules](operation, ask, made)
