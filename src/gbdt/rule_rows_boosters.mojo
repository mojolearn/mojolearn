# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE GRADIENT BOOSTERS' CLASSES (lane w1249; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_boosters(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the
form | the fitted attribute | the parameters | the statement's word). One statement serves them all, `stages` (gbdt/rules_stages.mojo):
the fit written again with its splits standing.

WHICH UNIT COMPILES IT: `gbdt`, which holds the member family GBDT. The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from gbdt.rules_stages import stages_reads, stages_state

comptime BOOSTER_LINES: StaticString = """
GradientBoostingRegressor.predict|fitted||loss,learning_rate,init,subsample,#whole n_estimators_|stages
GradientBoostingClassifier.decision_function,GradientBoostingClassifier.predict_proba,GradientBoostingClassifier.predict_log_proba|fitted||loss,learning_rate,init,subsample,#whole n_estimators_|stages
GradientBoosting.predict,GradientBoosting.predict_proba|fitted||loss_function,boost_from_average,leaf_estimation_iterations,l2_leaf_reg,depth,#whole n_trees|stages
OrderedRMSE.predict|fitted||iterations,learning_rate,l2_leaf_reg,depth|stages
HistGradientBoostingRegressor.predict|fitted||loss,learning_rate,l2_regularization,early_stopping,#whole n_iter_|stages
HistGradientBoostingClassifier.decision_function,HistGradientBoostingClassifier.predict_proba|fitted||loss,learning_rate,l2_regularization,early_stopping,class_weight,#whole n_iter_|stages
"""


struct BoosterRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 20 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return BOOSTER_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if name.find("staged") >= 0 or name.endswith(".score"):
            return String("")
        if name.startswith("HistGradientBoosting"):
            return String(". Its rule serves the fit's sample_weight and a regressor's y, with the splits standing: squared error, or two ") + (
                "classes by the log loss without class_weight, no early stop, at most 512 iterations. In X the answer is constant between "
            ) + "the thresholds"
        if name.startswith("GradientBoosting") or name.startswith("OrderedRMSE."):
            return String(". Its rule serves the fit's sample_weight and a regressor's y, with the splits standing: squared error, or ") + (
                "two classes by the log loss or the exponential one, every row in every stage, no early stop, at most 512 stages. "
                "In X the answer is constant between the thresholds")
        return String("")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return True

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return stages_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return stages_state(call, s)


def rule_rows_boosters(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the boosters' classes to one question of the rule door (module note)."""
    return member_rows_of[BoosterRules](operation, ask, made)
