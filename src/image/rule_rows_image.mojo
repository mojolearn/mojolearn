# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE IMAGES (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_image(operation, ask, made)`, the answers of the derivative rules of image, medimg and ndimage, as
autograd/rule_family.mojo asks a family for them.

  image/rules_windows.mojo   the extremes and ranks of ndimage's windows, by their own formulas (21000)
  image/rules_fields.mojo    images resized and warped, by their own formulas (21780)

WHICH UNIT COMPILES IT: `image`, the one that holds the tables of image/function_rows_image.mojo; the single library calls it
from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from image.rules_fields import FIELDS_FIRST, fields_find, fields_state, fields_words
from image.rules_windows import WINDOWS_FIRST, fn_windows_find, fn_windows_state, fn_windows_words


struct ImageRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return fn_windows_find(name) if name.startswith("ndimage.") else fields_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == WINDOWS_FIRST or rule == FIELDS_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return fn_windows_words(name) + fields_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == WINDOWS_FIRST or rule == FIELDS_FIRST

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: a window has no rule then; a resized or warped image's refusal names the setting)
        return stated_reads_all(call, rule == WINDOWS_FIRST)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return fn_windows_state(call, s) if rule == WINDOWS_FIRST else fields_state(call, s)


def rule_rows_image(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the images' rules to one question of the rule door (module note)."""
    return rule_rows_of[ImageRules](operation, ask, made)
