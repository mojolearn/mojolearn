# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FITTED TREE ANSWERS, THROUGH ITS FIT, IN THE FIT'S TARGETS AND SAMPLE WEIGHTS (lane w1249, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered by ensemble/rule_rows_trees.mojo. A split is a choice, constant between the
targets at which another one wins; with the splits standing, which rows share a leaf is constant and a leaf's value is a WEIGHTED MEAN of
its rows' targets. For a query row q, trees t = 1 .. M, c_tj how often tree t drew row j (1 without a bootstrap), w_j the weight,

  L_t(q) = the leaf of q in tree t (the class's own `apply`)
  answer(q) = (1 / M) sum_t  sum_j c_tj w_j y_j [L_t(j) = L_t(q)] / sum_j c_tj w_j [L_t(j) = L_t(q)]

  a regressor    y_j the row's targets: linear in y, a ratio of linear forms in w
  a classifier   y_j the row's class as 0 and 1 a class: its predict_proba (predict_log_proba its logarithm), in w alone

In X, the queries' or the fit's, the answer is constant between the thresholds, and a backward that asks for that gradient is refused by
its name. REFUSED in words: a leaf that is no mean of its rows (criterion='absolute_error', monotonic constraints that bind, class
weights), told by the formula not giving the answer again in float32; a bootstrap beside sample weights (the weights choose the rows
drawn: a decision); several outputs' class shares.

CARE: once per node, output and set of shapes; the loops are over a few names. A recorded call through a fit asks the state for two
tables of leaves (`apply` of the queries and of the fit's rows) and, of a bootstrap, the rows each tree drew. State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import _row, row_places, row_sums
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _add_at, _counting, _index, _spread
from autograd.member_family import ANSWERS_OF_FIT, ANSWERS_OF_X, MEMBER_FIT_TARGET, MEMBER_FIT_WEIGHTS
from autograd.rule_door import RULE_FIT_XL, RULE_FIT_XLW, RULE_FIT_XY, RULE_FIT_XYW

comptime _MOST_VALUES = 67108864


def _trees_of(call: RuleCall) -> Int:
    """How many trees the class has: one, or n_estimators."""
    if call.name.startswith("DecisionTree") or call.name.startswith("ExtraTreeC") or call.name.startswith("ExtraTreeR"):
        return 1
    return call.whole("n_estimators", 100)


def _bootstraps(call: RuleCall) -> Bool:
    """Whether each tree is grown on drawn rows (RandomForest by default)."""
    return _trees_of_forest(call) and call.truth("bootstrap", call.name.startswith("RandomForest"))


def _trees_of_forest(call: RuleCall) -> Bool:
    return call.name.startswith("RandomForest") or call.name.startswith("ExtraTreesC") or call.name.startswith("ExtraTreesR")


def leaves_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The leaves of the queries and of the fit's rows, and the rows drawn; False: no rule for these arguments."""
    var given = call.whole("@fit", 0)
    var weighted = given == RULE_FIT_XYW or given == RULE_FIT_XLW
    var x = call.array("X")
    if x < 0 or not (weighted or given == RULE_FIT_XY or given == RULE_FIT_XL):
        return False
    if call.text("criterion", String("")) == "absolute_error" or call.at("class_weight") >= 0:
        return False
    var rows = call.in_shapes[len(call.in_shapes) - (3 if weighted else 2)]
    if rows.ndim != 2 or call.in_shapes[x].ndim != 2:
        return False
    var m = rows.d[0]
    var trees = _trees_of(call)
    if trees < 1 or trees * m > _MOST_VALUES:
        return False
    names.append(String("#") + ANSWERS_OF_X + "apply")
    dims.append([call.in_shapes[x].d[0], trees])
    names.append(String("#") + ANSWERS_OF_FIT + "apply")
    dims.append([m, trees])
    if _bootstraps(call):
        if weighted:
            return False
        var at = call.at("max_samples")
        var drawn = m
        if at >= 0:
            drawn = Int(call.values[at].number)
            if Float64(drawn) != call.values[at].number or drawn < 1 or drawn > m:
                return False  # (a share of the rows: how many it is, is the fit's own rounding)
        names.append(String("#[estimators_samples_"))
        dims.append([trees, drawn])
    return True


def leaves_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The answer as the leaves' means (module note), -1 where these arguments have none."""
    var y = s.arg(String(MEMBER_FIT_TARGET))
    var w = s.arg(String(MEMBER_FIT_WEIGHTS))
    if y < 0:
        return -1
    var here = s.hold(s.p.transpose(s.others[0]))  # (trees, queries)
    var there = s.hold(s.p.transpose(s.others[1]))  # (trees, rows)
    var trees = s.p.dim(here, 0)
    var n = s.p.dim(here, 1)
    var m = s.p.dim(there, 1)
    var bins = 2 * m  # (a tree of m rows has at most 2 m - 1 nodes)
    var labels = call.in_ids[call.array(MEMBER_FIT_TARGET)]
    var shares = call.name.find(".predict_") > 0
    var t: Int
    if shares:
        if call.out_shape.ndim != 2 or s.p.shapes[y].count() != m:
            return -1
        t = call.out_shape.d[1]
        var codes = row_places(s, _row(s, s.p.values(y, labels)))
        y = s.hold(s.p.compare(RULE_EQ, s.p.reshape(codes, [m, 1]), _row(s, _counting(s.p, t))))
    else:
        if labels:
            return -1
        t = s.p.shapes[y].count() // m
        y = s.p.reshape(y, [m, t])
    if trees * bins * t > _MOST_VALUES or call.out_shape.count() != n * t:
        return -1
    var weight: Int  # (trees, rows)
    if len(s.others) > 2:
        var drawn = s.others[2]
        weight = s.hold(row_sums(s, m, drawn, s.p.full(s.p.dims(drawn), Float32(1))))
    elif w >= 0:
        weight = _spread(s.p, s.p.reshape(w, [1, m]), [trees, m])
    else:
        weight = s.p.full([trees, m], Float32(1))
    var below = row_sums(s, bins, there, weight)
    var parts = s.p.mul(s.p.reshape(weight, [trees, m, 1]), s.p.reshape(y, [1, m, t]))
    var numbers = _spread(s.p, s.p.reshape(_counting(s.p, trees), [trees, 1]), [trees, m])
    var above = _add_at(s.p, [trees, bins, t], [numbers, there], [trees, m], parts)
    var asked = _spread(s.p, s.p.reshape(_counting(s.p, trees), [trees, 1]), [trees, n])
    var each = s.p.div(_index(s.p, above, [asked, here], [trees, n]),
                       s.p.reshape(_index(s.p, below, [asked, here], [trees, n]), [trees, n, 1]))
    var made = s.p.reshape(s.mean(each, [0]), [n, t])
    if call.name.endswith(".predict_log_proba"):
        made = s.log(made)
    stated_checked(s, made, s.answer)
    return made
