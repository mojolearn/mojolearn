# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE TIME SERIES ESTIMATORS (lane w1393; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_series(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form | the
fitted attribute | the parameters | the statement's word).

  apart   TimeSeriesKMeans.transform: the distances of X to the fitted centers under the estimator's metric, which are
          tsml.cdist_dtw's or tsml.cdist_soft_dtw's (tsml/rule_steps_tsml.mojo `sets_apart`), of series of the centers' times

The other methods' mathematics is the functions', whose rules (tsml/rules_tsml.mojo) take the fitted arrays as arguments: `words` names
the function of each.

WHICH UNIT COMPILES IT: `tsml`. The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from tsml.rule_steps_tsml import as_sets, sets_apart

comptime SERIES_LINES: StaticString = """
TimeSeriesKMeans.transform|stated||metric,gamma,global_constraint,sakoe_chiba_radius,itakura_max_slope,#cluster_centers_|apart
"""


def _function_of(name: String) -> String:
    """The public function that is a method's mathematics and has its rule; "": none."""
    if name == "Rocket.transform" or name == "Rocket.fit_transform":
        return String("rocket_transform")
    if name == "MultiRocket.transform" or name == "MultiRocket.fit_transform":
        return String("multi_rocket_transform")
    if name == "KNeighborsTimeSeriesClassifier.predict_proba":
        return String("kneighbors_time_series_predict_proba")
    if name == "KNeighborsTimeSeriesClassifier.kneighbors":
        return String("kneighbors_time_series_kneighbors")
    if name == "LearningShapelets.predict_proba":
        return String("learning_shapelets_predict_proba")
    if name == "TimeSeriesKMeans.fit_transform" or name == "TimeSeriesKMeans.transform":
        return String("time_series_kmeans_transform")
    return String("")


struct SeriesRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 35 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return SERIES_LINES

    @staticmethod
    def words(name: String) raises -> String:
        var function = _function_of(name)
        if function.byte_length() == 0:
            return String("")
        var own = String("")
        if name == "TimeSeriesKMeans.transform":
            own = ". Its rule serves X, of as many times as the centers'"
        return own + ". tsml." + function + " is the same mathematics and has a rule: give it the estimator's fitted arrays"

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        var x = call.array("X")
        var k = call.whole("#cluster_centers_", 0)
        if x < 0 or k < 1 or call.in_shapes[x].ndim < 2 or call.in_shapes[x].ndim > 3:
            return False
        names.append(String("cluster_centers_"))
        dims.append([k, call.in_shapes[x].d[1], call.in_shapes[x].d[2] if call.in_shapes[x].ndim == 3 else 1])
        return True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        var x = s.arg(String("X"))
        if x < 0:
            return -1
        var metric = call.text("metric", String("euclidean"))
        return sets_apart(call, s, as_sets(s, x), s.others[0], metric)


def rule_rows_series(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the time series estimators to one question of the rule door (module note)."""
    return member_rows_of[SeriesRules](operation, ask, made)
