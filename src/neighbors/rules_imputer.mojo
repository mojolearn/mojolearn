# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KNNImputer.transform AND fit_transform AS THEIR OWN FORMULA (lane w1250), answered by neighbors/rule_rows_searches.mojo. With h the cells that are there,

  D(x, f)^2 = d sum_c h h' (x_c - f_c)^2 / sum_c h h'          the distance of the columns both rows have
  a missing cell (r, c) = sum_j w_j f_jc / sum_j w_j           over the k nearest fitted rows j that have column c

w = 1, the last places shared between the rows as far as the k-th (as the function shares them), or 1 / D with weights='distance'; with no
such row the column's mean; a cell that is there is itself. The gradient passes in X (the cells that are there) and in the fitted
rows; a missing cell takes 0. Which rows are nearest is a choice, constant between two choices.

REFUSED, in words: 1 / D at a distance of 0 where the rows move (the weight jumps); what the formula does not give again in float32.

CARE: once per node, output and set of shapes. The distances are a table of (rows, fitted rows, columns), at most 67,108,864 numbers.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LT
from autograd.function_rule_rows import _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.member_family import MEMBER_FIT_ROWS

comptime _MOST = 67108864
comptime _FAR = 1e30


def imputer_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """Which columns it keeps, and the fitted rows where no tensor holds them; False: no rule for these arguments."""
    var x = call.array("X")
    if call.name.endswith(".fit_transform"):
        # (the rows themselves; a column it dropped, and marks behind the columns, are read of a fitted imputer alone)
        return (x >= 0 and call.in_shapes[x].ndim == 2 and call.out_shape.ndim == 2 and call.out_shape.d[1] == call.in_shapes[x].d[1]
                and not call.truth("add_indicator", False)
                and call.in_shapes[x].d[0] * call.in_shapes[x].count() <= _MOST)
    var m = call.whole("#_fit_X", 0)
    if x < 0 or call.in_shapes[x].ndim != 2 or m < 1:
        return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    names.append(String("#_valid_mask"))
    dims.append([1, d])
    if call.array(MEMBER_FIT_ROWS) < 0:
        names.append(String("_fit_X"))
        dims.append([m, d])
    return n * m * d <= _MOST


def _there(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """1 where a cell is no missing value."""
    var itself = s.hold(s.p.compare(RULE_EQ, x, x))
    var at = call.at("missing_values")
    if at < 0 or call.values[at].number != call.values[at].number:
        return itself
    return s.hold(s.formula(String("where(eq(x,v),0,h)"), [String("x"), String("v"), String("h")],
                            [x, s.constant(call.values[at].number), itself]))


def imputer_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var rows = s.arg(String(MEMBER_FIT_ROWS))
    if rows < 0:
        rows = x if call.name.endswith(".fit_transform") else s.others[1]
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var m = s.p.dim(rows, 0)
    var none = s.p.full([1, 1], Float32(0))
    var here = _there(call, s, x)
    var held = _there(call, s, rows)
    var a = s.p.pick(here, x, none)
    var f = s.p.pick(held, rows, none)
    # the distances, (n, m)
    var both = s.p.mul(s.p.reshape(here, [n, 1, d]), s.p.reshape(held, [1, m, d]))
    var apart = s.p.mul(s.p.sub(s.p.reshape(a, [n, 1, d]), s.p.reshape(f, [1, m, d])), both)
    var shared = s.p.sum(both, [2])
    var squares = s.formula(String("where(gt(c,0),d*q/where(gt(c,0),c,1),0)"), [String("c"), String("d"), String("q")],
                            [shared, s.constant(Float64(d)), s.p.sum(s.p.mul(apart, apart), [2])])
    var root = s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])  # (n, m, 1)
    # the rows a cell may take its value from, nearest first: (n d, m)
    var reached = s.p.mul(s.hold(s.formula(String("gt(c,0)"), [String("c")], [shared])), s.p.reshape(held, [1, m, d]))  # (n, m, d)
    var far = s.p.full([1, 1, 1], Float32(_FAR))
    var table = s.p.reshape(s.p.permute(s.p.pick(reached, s.hold(root), far), [0, 2, 1]), [n * d, m])
    var k = min(call.whole("n_neighbors", 5), m)
    var order = s.hold(s.p.narrow(s.places(table, False), 1, 0, k))
    var near = s.hold(s.picked(table, order))
    var in_reach = s.hold(s.p.compare(RULE_LT, near, s.p.full([1, 1], Float32(_FAR / 2))))
    var sums: Int
    var weights: Int
    if call.text("weights", String("uniform")) == "distance":
        # (the places of a cell's rows, its column and its own row)
        var lines = s.p.line(_spread(s.p, s.p.reshape(_counting(s.p, n), [n, 1, 1]), [n, d, k]))
        var columns = s.p.line(_spread(s.p, s.p.reshape(_counting(s.p, d), [1, d, 1]), [n, d, k]))
        var picked = s.p.line(order)
        var e = n * d * k
        var length = s.p.reshape(_index(s.p, s.p.reshape(root, [n, m]), [lines, picked], [e]), [n * d, k])
        var on_it = s.hold(s.formula(String("i*eq(q,0)"), [String("i"), String("q")], [in_reach, length]))
        var any = s.hold(s.p.largest(on_it, [1]))
        if s.wants(String("X")) or s.wants(String(MEMBER_FIT_ROWS)):
            s.refuse(s.p.mul(any, s.p.sub(s.p.full([1, 1], Float32(1)), s.p.reshape(here, [n * d, 1]))),
                     String("a row lies on a fitted row, where the weight by distance jumps"))
        var each = s.formula(String("i*where(gt(a,0),z,1/where(gt(q,0),q,1))"),
                             [String("i"), String("a"), String("z"), String("q")], [in_reach, any, on_it, length])
        var values = s.p.reshape(_index(s.p, f, [picked, columns], [e]), [n * d, k])
        sums = s.p.sum(s.p.mul(each, values), [1])
        weights = s.p.sum(each, [1])
    else:
        # every row nearer than the k-th counts 1; those as far as it share the places that are left
        var last = s.p.narrow(near, 1, k - 1, 1)
        var nearer = s.hold(s.p.compare(RULE_LT, table, last))
        var level = s.hold(s.formula(String("eq(t,l)*lt(t,m)"), [String("t"), String("l"), String("m")],
                                     [table, last, s.constant(_FAR / 2)]))
        var each = s.hold(s.formula(String("a+b*(k-p)/where(gt(q,0),q,1)"),
                                    [String("a"), String("b"), String("k"), String("p"), String("q")],
                                    [nearer, level, s.constant(Float64(k)), s.p.sum(nearer, [1]), s.p.sum(level, [1])]))
        # (where fewer than k are in reach, `last` is no row's and the rows nearer than it are all there are)
        var usable = s.p.mul(each, s.hold(s.p.compare(RULE_LT, table, s.p.full([1, 1], Float32(_FAR / 2)))))
        var by_row = s.p.reshape(usable, [n, d, m])
        sums = s.p.reshape(s.p.sum(s.p.mul(by_row, s.p.reshape(s.p.transpose(f), [1, d, m])), [2]), [n * d, 1])
        weights = s.p.reshape(s.p.sum(by_row, [2]), [n * d, 1])
    var mean = s.formula(String("t/where(gt(c,0),c,1)"), [String("t"), String("c")], [s.p.sum(f, [0]), s.p.sum(held, [0])])  # (1, d)
    var filled = s.formula(String("where(gt(w,0),t/where(gt(w,0),w,1),u)"), [String("w"), String("t"), String("u")],
                           [s.p.reshape(weights, [n, d]), s.p.reshape(sums, [n, d]), mean])
    var made = s.p.pick(here, a, filled)
    # the columns it keeps, and after them the marks of what was missing, which are constant
    var marks = call.whole("#_missing_features", 0) if call.truth("add_indicator", False) else 0
    var width = call.out_shape.d[1] - marks
    if width < 1 or width > d:
        return -1
    if width < d:
        var valid = s.p.line(s.p.narrow(s.places(_row(s, s.others[0]), True), 1, 0, width))
        valid = s.p.line(s.sorted(_row(s, valid)))
        made = s.p.transpose(_index(s.p, s.p.transpose(made), [valid], [width]))
    if marks > 0:
        made = s.p.join([made, s.hold(s.p.narrow(s.p.reshape(s.answer, [n, width + marks]), 1, width, marks))], 1)
    stated_checked(s, made, s.answer)
    return made
