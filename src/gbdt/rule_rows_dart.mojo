# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF DART (lane w1250; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_dart(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form | the
fitted attribute | the parameters | the statement's word). The statement is gbdt/rules_dart.mojo's. DARTClassifier has none: its fit takes
labels and no weights, and its answers are constant between the thresholds.

WHICH UNIT COMPILES IT: `trees`, which holds the member family DART (gbdt/dart_member.mojo). The single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from gbdt.rules_dart import dart_reads, dart_state

comptime DART_LINES: StaticString = """
DARTRegressor.predict|fitted||learning_rate,drop_rate,max_drop,skip_drop,uniform_drop,xgboost_dart_mode,drop_seed,num_leaves,max_depth,reg_lambda,reg_alpha,max_delta_step,subsample,subsample_freq,#_members,#_colid|rounds
"""


struct DartRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 34 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return DART_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if name == "DARTRegressor.predict":
            return String(". Its rule serves y, the targets of the fit, with the splits standing: not with reg_alpha, max_delta_step or rows ") + (
                "drawn for a tree. In X the answer is constant between the thresholds")
        return String("")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return True

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return dart_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return dart_state(call, s)


def rule_rows_dart(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of DART's classes to one question of the rule door (module note)."""
    return member_rows_of[DartRules](operation, ask, made)
