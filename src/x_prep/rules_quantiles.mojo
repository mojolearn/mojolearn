# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""preprocessing.quantile_transform AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside
the function since lane w1110e, answered by x_prep/rule_rows_utils.mojo), over autograd/function_rule_state.mojo: the place among the
quantiles, linear between two of them.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GE
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _spread

comptime QUANTILES_RULE = EMBEDDINGS_FIRST + 2

comptime _MOST_VALUES = 67108864


def quantiles_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "preprocessing.quantile_transform":
        return String("")
    return String(". Its rule serves the data; the settings are constants")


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
    var place = s.p.reshape(s.p.scale(_counting(s.p, m), Float32(Float64(n - 1) / Float64(m - 1))), [1, m])
    var below = s.formula(String("floor(p+0.0001)"), [String("p")], [place])
    var above = s.formula(String("where(lt(b,n),b+1,b)"), [String("b"), String("n")], [below, s.constant(Float64(n - 1))])
    var low = s.picked(ordered, _spread(s.p, below, [lines, m]))
    var high = s.picked(ordered, _spread(s.p, above, [lines, m]))
    var marks = s.formula(String("a+(b-a)*(p-f)"), [String("a"), String("b"), String("p"), String("f")], [low, high, place, below])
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
