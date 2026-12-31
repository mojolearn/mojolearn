# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SELECTORS OVER AN ESTIMATOR (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_selectors(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link): RFE, RFECV, SelectFromModel, SequentialFeatureSelector, by forms that every
family has, and AdaBoostClassifier's votes and AdaBoostRegressor's median through their fit (ensemble/rules_boosted_votes.mojo). The pipelines, searches and ensembles are differentiated THROUGH their members, by the engine,
which walks the members' nodes (autograd/member_compose.mojo): MADE_OF_MEMBERS says of each what it is made of (THE LINE, there).

WHICH UNIT COMPILES IT: `meta`, which holds the member family ENSEMBLE; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import (
    RuleAsk, RuleMade, RULE_COMPOSED_COLUMNS, RULE_ENTRY_AS_IT_IS, RULE_ENTRY_DROP, RULE_ENTRY_FITTED, RULE_OP_COMPOSED,
)
from core.member_schema_types import SchemaValue, SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.verify_c import verify_c_param_items, verify_c_param_value
from ensemble.column_selection import columns_left, selected_columns
from ensemble.rules_boosted_votes import drawn_reads, drawn_state, votes_reads, votes_state
from ensemble.rules_imputer import imputer_rule, imputer_words  # lane w1268

comptime SELECTOR_LINES: StaticString = """
RFE.transform,RFECV.transform,SelectFromModel.transform,SequentialFeatureSelector.transform|matrix|||identity
RFE.inverse_transform,RFECV.inverse_transform,SelectFromModel.inverse_transform,SequentialFeatureSelector.inverse_transform|matrix|||identity
RFE.fit_transform,RFECV.fit_transform,SelectFromModel.fit_transform,SequentialFeatureSelector.fit_transform|stated|||chosen
AdaBoostClassifier.decision_function,AdaBoostClassifier.predict_proba,AdaBoostClassifier.predict_log_proba|fitted||learning_rate,#estimator_weights_|votes
AdaBoostRegressor.predict|fitted||#estimator_weights_|drawn
IterativeImputer.transform|imputed||missing_values,sample_posterior|
"""

#: class | its members' attribute | how they make the answer | the methods taken apart | what the class adds
comptime MADE_OF_MEMBERS: StaticString = """
Pipeline|named_steps|steps|predict,predict_proba,predict_log_proba,decision_function,score_samples,transform|
GridSearchCV,RandomizedSearchCV,HalvingGridSearchCV,HalvingRandomSearchCV|best_estimator_|inner|predict,predict_proba,predict_log_proba,decision_function,transform|
FixedThresholdClassifier,TunedThresholdClassifierCV,SelfTrainingClassifier|estimator_|inner|predict_proba,predict_log_proba,decision_function|
RFE,RFECV|estimator_|chosen|predict,predict_proba,predict_log_proba,decision_function,transform|
VotingRegressor|estimators_|mean|predict|without weights
VotingClassifier|estimators_|mean|predict_proba|without weights,soft
BaggingRegressor|estimators_|mean|predict|every column
BaggingClassifier|estimators_|mean|predict_proba|every column
MultiOutputRegressor|estimators_|columns|predict|
MultiOutputClassifier|estimators_|columns|predict_proba|
ClassifierChain|estimators_|chain|predict_proba,predict_log_proba,decision_function|labels
ColumnTransformer|named_transformers_|selected|transform|without transformer_weights
CalibratedClassifierCV|calibrated_classifiers_|calibrated|predict_proba|
FrozenEstimator|estimator_|inner|predict,predict_proba,predict_log_proba,decision_function,score_samples,transform,inverse_transform|
OneVsRestClassifier|estimators_|columns|decision_function|one as it is
OneVsOneClassifier|estimators_|voted|decision_function|
SplitConformalClassifier|estimator_|conformity|conformity_scores_,quantiles_|
SplitConformalRegressor|estimator_|interval|predict,predict_interval|
CrossConformalRegressor|estimators_|interval|predict,predict_interval|crossed
ConformalizedQuantileRegressor|estimators_|interval|predict,predict_interval|ends
FeatureUnion|named_transformers|columns|transform|without transformer_weights
StackingRegressor|estimators_|stacked|predict|
StackingClassifier|estimators_|stacked|predict_proba|chances
RegressorChain|estimators_|chain|predict|
TransformedTargetRegressor|regressor_|turned|predict|
"""


struct SelectorRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 13 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return SELECTOR_LINES

    @staticmethod
    def composed() -> StaticString:
        return MADE_OF_MEMBERS

    @staticmethod
    def through() -> String:
        return String("AdaBoostClassifier's decision_function, predict_proba and predict_log_proba, in the sample_weight of ") + (
            "fit(X, y, sample_weight), with the members' votes standing, and AdaBoostRegressor.predict in the fit's y, over trees, with "
            "the splits and the rows each round drew standing: fit any other on detached tensors")

    @staticmethod
    def words(name: String) raises -> String:
        # (the general sentence says X, in which a sum of trees has no gradient: audit w1249a)
        if name == "AdaBoostRegressor.predict":
            return String(". Its rule serves the fit's y, over trees whose leaves are means, with the splits and the rows each round drew ") + (
                "standing. In X the answer is constant between the thresholds, and sample_weight decides which rows are drawn")
        if name == "AdaBoostClassifier.decision_function" or name.startswith("AdaBoostClassifier.predict_"):
            return String(". Its rule serves the fit's sample_weight, with the members' votes standing. In X the answer is constant between ") + (
                "the thresholds, and a class label is a name")
        return imputer_words(name)

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        return columns[1] == "imputed" and call.out_shape.ndim == 2 and imputer_rule(call, r, x, state, n, d, c)  # lane w1268

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return word == "votes" or word == "drawn"

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return drawn_reads(call, names, dims) if word == "drawn" else votes_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return drawn_state(call, s) if word == "drawn" else votes_state(call, s)


def rule_rows_selectors(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the selectors' classes to one question of the rule door (module note)."""
    if operation == RULE_OP_COMPOSED and ask.table == RULE_COMPOSED_COLUMNS:
        if ask.name != "ColumnTransformer":
            return False
        _columns_answered(ask, made)
        return True
    return member_rows_of[SelectorRules](operation, ask, made)


def _columns_answered(ask: RuleAsk, mut made: RuleMade) raises:
    """The columns of X each entry of a ColumnTransformer reads, and its remainder's (autograd/rule_door.mojo RULE_COMPOSED_COLUMNS), from
    the state's own `transformers` and `remainder`. Refused in the selection's words. The loops are over entries and columns."""
    var words = List[Float64]()
    var entries = List[Int64]()
    verify_c_param_items(ask.state, String("transformers"), words, entries)
    var taken = List[Bool](length=ask.extent, fill=False)
    var told = List[Float64]()
    var at = 0
    for e in range(len(entries)):  # small-loop(the entries)
        var size = Int(words[at + 1]) if at + 2 <= len(words) else -1
        if size < 0 or at + 2 + size > len(words):
            raise Error("mojolearn: internal error (please report it): the entries of a ColumnTransformer do not tell their columns")
        var payload = List[Float64](capacity=size)
        for j in range(size):  # small-loop(the entry's words)
            payload.append(words[at + 2 + j])
        var columns = selected_columns(Int(words[at]), payload, ask.extent)
        at += 2 + size
        var kind = RULE_ENTRY_FITTED
        if entries[e] == Int64(SCHEMA_HANDLE_DROP):
            kind = RULE_ENTRY_DROP
        elif entries[e] == Int64(SCHEMA_HANDLE_PASSTHROUGH):
            kind = RULE_ENTRY_AS_IT_IS
        _entry_told(told, kind, columns)
        for j in range(len(columns)):  # small-loop(the entry's columns)
            taken[Int(columns[j])] = True
    var rest = verify_c_param_value(ask.state, String("remainder"))
    var kind = RULE_ENTRY_FITTED
    if rest.kind == SCHEMA_VALUE_NONE or (rest.kind == SCHEMA_VALUE_TEXT and rest.text == "drop"):
        kind = RULE_ENTRY_DROP
    elif rest.kind == SCHEMA_VALUE_TEXT:
        kind = RULE_ENTRY_AS_IT_IS
    _entry_told(told, kind, columns_left(taken))
    made.value = SchemaValue(told^)


def _entry_told(mut told: List[Float64], kind: Int, columns: List[Int32]):
    told.append(Float64(kind))
    told.append(Float64(len(columns)))
    for j in range(len(columns)):  # small-loop(the entry's columns)
        told.append(Float64(Int(columns[j])))
