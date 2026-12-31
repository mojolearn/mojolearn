# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""preprocessing.quantile_transform AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside
the function since lane w1110e, answered by x_prep/rule_rows_utils.mojo), over autograd/function_rule_state.mojo: the place among the
quantiles, linear between two of them.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GE
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_pieces import line_pieces
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _spread
from autograd.member_family import MEMBER_FIT_ROWS

comptime QUANTILES_RULE = EMBEDDINGS_FIRST + 2

comptime _MOST_VALUES = 67108864


def quantiles_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "preprocessing.quantile_transform":
        return String("")
    return String(". Its rule serves the data; the settings are constants")


def _marks(mut s: RuleStatement, ordered: Int, m: Int) raises -> Int:
    """(lines, m): the m quantiles of each ascending line of `ordered`, evenly placed, linear between two values."""
    var lines = s.p.dim(ordered, 0)
    var n = s.p.dim(ordered, 1)
    var place = s.p.reshape(s.p.scale(_counting(s.p, m), Float32(Float64(n - 1) / Float64(m - 1))), [1, m])
    var below = s.formula(String("floor(p+0.0001)"), [String("p")], [place])
    var above = s.formula(String("where(lt(b,n),b+1,b)"), [String("b"), String("n")], [below, s.constant(Float64(n - 1))])
    var low = s.picked(ordered, _spread(s.p, below, [lines, m]))
    var high = s.picked(ordered, _spread(s.p, above, [lines, m]))
    return s.formula(String("a+(b-a)*(p-f)"), [String("a"), String("b"), String("p"), String("f")], [low, high, place, below])


def quantile_map_words(word: String) -> Bool:
    """Whether `word` is one of QuantileTransformer's statements: transform, inverse_transform, fit_transform (lane w1268)."""
    return word == "placed" or word == "unplaced" or word == "ranked"


def quantile_map_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What `quantile_map_state` reads of the state: the quantiles, a row a level."""
    if word == "ranked":
        return True
    var x = call.array("X")
    var m = call.whole("#quantiles_", 0)
    if x < 0 or call.in_shapes[x].ndim != 2 or m < 2:
        return False
    names.append(String("quantiles_"))
    dims.append([m, call.in_shapes[x].d[1]])
    return True


def quantile_map_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """QuantileTransformer's maps: line pieces (autograd/function_rule_pieces.mojo) from a feature's quantiles q_k to their levels
    k / (m - 1), through the normal law's inverse for output_distribution='normal'; back, from the levels to the quantiles. In the call's
    X, and through fit(X) by the order statistics each quantile lies between. fit_transform is the function's formula. -1: none for
    these arguments."""
    if word == "ranked":
        return quantiles_state(call, s)
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var m = s.p.dim(s.others[0], 0)
    if d * n * m > _MOST_VALUES:
        return -1
    var marks = s.p.transpose(s.others[0])  # (d, m)
    var fitted = s.arg(String(MEMBER_FIT_ROWS))
    if fitted >= 0:
        if (s.p.rank(fitted) != 2 or s.p.dim(fitted, 1) != d or s.p.dim(fitted, 0) < m
                or s.p.dim(fitted, 0) > call.whole("subsample", _MOST_VALUES)):
            return -1
        marks = _marks(s, s.sorted(s.p.transpose(fitted)), m)
    var levels = _spread(s.p, s.p.reshape(s.p.scale(_counting(s.p, m), Float32(1.0 / Float64(m - 1))), [1, m]), [d, m])
    var normal = call.text("output_distribution", String("uniform")) == "normal"
    var at = s.p.transpose(x)
    var made: Int
    if word == "placed":
        made = line_pieces(s, marks, levels, at, s.wants(String("X")) or s.wants(String(MEMBER_FIT_ROWS)))
        if normal:
            # (the ends are cut at 1e-7: constants)
            var inside = s.hold(s.formula(String("gt(p,0.0000002)*lt(p,0.9999998)"), [String("p")], [made]))
            var safe = s.p.pick(inside, made, s.p.number(made, Float32(0.5)))
            made = s.p.pick(inside, s.special(String("ndtri"), [safe]), s.p.transpose(s.answer))
    else:
        if normal:
            # (within 1e-7 of an end the answer is the end's quantile: a level outside them all)
            var level = s.special(String("ndtr"), [at])
            at = s.formula(String("where(lt(p,0.0000001),0-1,where(gt(p,0.9999999),2,p))"), [String("p")], [level])
        made = line_pieces(s, levels, marks, at, s.wants(String("X")))
    var back = s.p.transpose(made)
    stated_checked(s, back, s.answer, "0.0001")
    return back


def quantiles_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """With q the m quantiles of a line of n values (q_k at place k (n - 1) / (m - 1) of the sorted ones, linear between two), a value
    between q_i and q_(i+1) is (i + (x - q_i) / (q_(i+1) - q_i)) / (m - 1). -1: none for these arguments."""
    var x = s.arg(String("X"))
    if call.complex or x < 0 or s.p.rank(x) != 2 or call.output != 0:
        return -1
    var across = call.whole("axis", 0) == 1
    var rows = x if across else s.p.transpose(x)  # (lines, n)
    var lines = s.p.dim(rows, 0)
    var n = s.p.dim(rows, 1)
    var m = min(call.whole("n_quantiles", 1000), n)
    if m < 2 or lines * n * m > _MOST_VALUES or n > call.whole("subsample", 100000):
        return -1
    var ordered = s.sorted(rows)
    var marks = _marks(s, ordered, m)
    var under = s.p.compare(RULE_GE, s.p.reshape(s.hold(rows), [lines, n, 1]), s.p.reshape(s.hold(marks), [lines, 1, m]))
    var count = s.p.reshape(s.p.sum(under, [2]), [lines, n])
    var at = s.hold(s.formula(String("where(lt(c,1),0,where(gt(c,m),m-1,c-1))"), [String("c"), String("m")], [count, s.constant(Float64(m - 1))]))
    var start = s.picked(marks, at)
    var end = s.picked(marks, s.p.add(at, s.p.number(at, Float32(1))))
    var names: List[String] = [String("i"), String("x"), String("a"), String("b")]
    var made = s.formula(String("i+where(gt(b,a),(x-a)/where(gt(b,a),b-a,1),0)"), names, [at, rows, start, end])
    made = s.p.scale(made, Float32(1.0 / Float64(m - 1)))
    var known = s.answer if across else s.p.transpose(s.answer)
    if call.text("output_distribution", String("uniform")) == "normal":
        # the ends are cut at 1e-7: constants
        var inside = s.hold(s.formula(String("gt(p,0.0000002)*lt(p,0.9999998)"), [String("p")], [made]))
        var safe = s.p.pick(inside, made, s.p.number(made, Float32(0.5)))
        made = s.p.pick(inside, s.special(String("ndtri"), [safe]), known)
    stated_checked(s, made, known, "0.0001")
    return made if across else s.p.transpose(made)
