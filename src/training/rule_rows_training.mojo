# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF training's FUNCTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE
RULE INTERFACE): `rule_rows_training(operation, ask, made)`, the answers of the derivative rules of the losses and the
backwards of training (training/rules_backwards.mojo, 22000 and 22002), of its layers (training/rules_forwards.mojo, 8960), of an
initializer's gain (training/rules_gain.mojo, 22316) and of clip_grad_norm_'s norm (training/rules_norms.mojo, 22345), as
autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `nnsession`, the one that holds the table mojolearn.training.functions.v1
(training/function_rows_nn2b.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_constants_of
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_VALUES
from autograd.rule_family import RuleFamily, family_stated, rule_rows_of
from training.rules_backwards import (
    BACKWARDS_ANSWERED, BACKWARDS_FORMULA, backwards_find, backwards_others, backwards_rule, backwards_state, backwards_words,
)
from training.rules_forwards import TRAINING_FORWARD, forwards_find, forwards_rule, forwards_words
from training.rules_gain import GAIN_RULE, gain_state, gain_words
from training.rules_norms import NORMS_RULE, norms_find, norms_state, norms_words

#: THE ARGUMENTS AN ANSWER DOES NOT DEPEND ON (lane w1106i): of a backward's answers, "path#k" for its output k
comptime TRAINING_CONSTANTS: StaticString = """
training.linear_backward|input
training.linear_backward#1,training.rms_norm_backward#1|weight
layer_norm_backward|bias
layer_norm_backward#1|weight,bias
layer_norm_backward#2|input,weight,bias
"""


struct TrainingRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "nn.init.calculate_gain":
            return GAIN_RULE
        var rule = backwards_find(name)
        if rule < 0:
            rule = norms_find(name)
        return rule if rule >= 0 else forwards_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (rule == BACKWARDS_FORMULA or rule == BACKWARDS_ANSWERED or rule == TRAINING_FORWARD or rule == GAIN_RULE
                or rule == NORMS_RULE)

    @staticmethod
    def words(name: String) raises -> String:
        return backwards_words(name) + forwards_words(name) + gain_words(name) + norms_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_VALUES if rule == GAIN_RULE else 0  # (a number of the call, given as a tensor)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == GAIN_RULE

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        return rule_constants_of(TRAINING_CONSTANTS, call)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == BACKWARDS_ANSWERED:
            return backwards_rule(call, r)
        if rule == TRAINING_FORWARD:
            return forwards_rule(call, r)
        if not family_stated[TrainingRules](rule, call, r):
            return False
        if rule == BACKWARDS_FORMULA:
            backwards_others(call, r)
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return not call.complex  # (a formula reads the call's settings itself)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == GAIN_RULE:
            return gain_state(call, s)
        return norms_state(call, s) if rule == NORMS_RULE else backwards_state(call, s)


def rule_rows_training(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of training's rules to one question of the rule door (module note)."""
    return rule_rows_of[TrainingRules](operation, ask, made)
