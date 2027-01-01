# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE ROTATIONS (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_rotations(operation, ask, made)`, the answers of the derivative rules of spatial.transform
(astro/rules_rotations.mojo, lane w1106, each the function's own formula), in the directory that holds the functions' own
rows (astro/function_rows_rotation.mojo, table mojolearn.rotation.functions.v1), as autograd/rule_family.mojo asks a family
for them.

WHICH UNIT COMPILES IT: `rotations`, the one that holds that table (capi/split/unit_rotations.mojo answers SPLIT_OP_RULE
with this function); the single library calls it from autograd/rule_rows.mojo. No unit that holds a session compiles a
line of it, and the `rules` unit no longer does: an edit of a rotation's rule rebuilds this library alone.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from astro.rules_rotations import ROTATIONS_FIRST, fn_rotations_find, fn_rotations_state, fn_rotations_words

#: the last number of the family's hundred
comptime _ROTATIONS_LAST = ROTATIONS_FIRST + 99


struct RotationRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return fn_rotations_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= ROTATIONS_FIRST and rule <= _ROTATIONS_LAST

    @staticmethod
    def words(name: String) raises -> String:
        return fn_rotations_words(name)

    @staticmethod
    def first_alone(name: String) raises -> Bool:
        # lane w1439 (audit w1430, T8): the rule of a rotation read from a MATRIX (astro/rules_rotations.mojo `_of_matrix`)
        # is the angular velocity of dM M', the derivative for a matrix ON THE ROTATIONS, without the 1 / (s_i + s_j) of
        # the polar factor off them; the rigid transforms below read their turn through it. Its own derivative is not the
        # function's second derivative across the rotations
        return (name == "spatial.transform.rotation_from_matrix"
                or name == "spatial.transform.rigid_transform_from_matrix"
                or name == "spatial.transform.rigid_transform_as_exp_coords"
                or name == "spatial.transform.rigid_transform_as_dual_quat"
                or name == "spatial.transform.rigid_transform_as_components"
                or name == "spatial.transform.rigid_transform_power"
                or name == "spatial.transform.rigid_transform_mean")

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return fn_rotations_state(rule, call, s)


def rule_rows_rotations(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the rotations' rules to one question of the rule door (module note)."""
    return rule_rows_of[RotationRules](operation, ask, made)
