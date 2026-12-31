# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE TREES' AND FORESTS' CLASSES (lane w1249; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_trees(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the
form | the fitted attribute | the parameters | the statement's word). One statement serves the trees and forests, `leaves`
(ensemble/rules_tree_fits.mojo): a leaf is a weighted mean of its rows' targets; and `attributed` TreeExplainer's attributions of a loss
in its labels (ensemble/rules_attributions.mojo), whichever unit holds the explainers' family.

WHICH UNIT COMPILES IT: `trees`, which holds the member families FOREST, TREE and XTREES; the boosters' stages are the unit gbdt's
(gbdt/rule_rows_boosters.mojo). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade, RULE_COMPOSED_SHARES, RULE_OP_COMPOSED
from ensemble.rules_attributions import attributed_reads, attributed_state, shares_answered
from ensemble.rules_tree_fits import leaves_reads, leaves_state

comptime TREE_LINES: StaticString = """
DecisionTreeRegressor.predict,ExtraTreeRegressor.predict|fitted||criterion|leaves
DecisionTreeClassifier.predict_proba,DecisionTreeClassifier.predict_log_proba,ExtraTreeClassifier.predict_proba,ExtraTreeClassifier.predict_log_proba|fitted||criterion,class_weight|leaves
RandomForestRegressor.predict,ExtraTreesRegressor.predict|fitted||criterion,n_estimators,bootstrap,max_samples|leaves
RandomForestClassifier.predict_proba,RandomForestClassifier.predict_log_proba,ExtraTreesClassifier.predict_proba,ExtraTreesClassifier.predict_log_proba|fitted||criterion,class_weight,n_estimators,bootstrap,max_samples|leaves
TreeExplainer.shap_values,TreeExplainer.shap_interaction_values|stated||model_output|attributed
"""

#: the explainers of any model, whose values are the model's own answers put together (autograd/member_compose_explained.mojo; the
#: columns are autograd/member_compose.mojo THE LINE's)
comptime EXPLAINED_LINES: StaticString = """
KernelExplainer,PermutationExplainer|model|explained|shap_values|
"""


struct TreeRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 19 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return TREE_LINES

    @staticmethod
    def composed() -> StaticString:
        return EXPLAINED_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if name.startswith("TreeExplainer."):
            return String(". Its rule serves y, the labels of model_output='log_loss', of a model fitted on detached tensors. In X and in ") + (
                "the background an attribution is constant between the trees' thresholds")
        if name.endswith(".predict"):
            return String(". Its rule serves the fit's y and sample_weight, with the splits standing: a leaf is a mean of its rows' ") + (
                "targets (not with criterion='absolute_error', nor a bootstrap beside sample weights). In X the answer is constant "
                "between the thresholds") if name.find("Regressor.") > 0 else String("")
        if name.find(".predict_") > 0:
            return String(". Its rule serves the fit's sample_weight, with the splits standing: a leaf holds its rows' shares of the ") + (
                "classes (not with class_weight, nor a bootstrap). In X the answer is constant between the thresholds")
        return String("")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return True

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return attributed_reads(call, names, dims) if word == "attributed" else leaves_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return attributed_state(call, s) if word == "attributed" else leaves_state(call, s)


def rule_rows_trees(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the trees' classes to one question of the rule door (module note)."""
    if operation == RULE_OP_COMPOSED and ask.table == RULE_COMPOSED_SHARES:  # (the coalitions of an explainer of any model)
        if ask.name != "KernelExplainer" and ask.name != "PermutationExplainer":
            return False
        shares_answered(ask, made)
        return True
    return member_rows_of[TreeRules](operation, ask, made)
