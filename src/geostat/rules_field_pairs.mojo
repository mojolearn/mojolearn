# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EMPIRICAL VARIOGRAM AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the function
since lane w1110d, answered by bayes/rule_rows_bayes.mojo), over autograd/function_rule_state.mojo: vario_estimate in the field.

THE CHECK: where the formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.
A pair table holds at most 67,108,864 numbers.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GE, RULE_LT
from autograd.function_rule_parts import RECORDS_FIRST
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_checked

comptime FIELD_PAIRS = RECORDS_FIRST + 1

comptime _MOST_VALUES = 67108864


def field_pairs_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "vario_estimate":
        return String("")
    return String(". Its rule serves the field, all directions together; which pairs a bin holds is constant in the positions")


def field_pairs_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Half the mean squared difference of the pairs whose distance a bin holds, or Cressie and Hawkins' fourth power of the mean root."""
    var pos = s.arg(String("pos"))
    var field = s.arg(String("field"))
    if (call.complex or pos < 0 or field < 0 or s.wants(String("pos")) or s.arg(String("direction")) >= 0
            or s.arg(String("angles")) >= 0 or call.output != 1):
        return -1
    var n = s.p.shapes[field].count()
    var bins = call.out_shape.count()
    var d = s.p.shapes[pos].count() // n
    if n * n * max(bins, d) > _MOST_VALUES or call.at("angles") >= 0:
        return -1
    var edges = s.arg(String("bin_edges"))
    var place = s.p.reshape(pos, [d, n])
    if edges < 0:  # (the function's own edges)
        edges = s.p.call(String("standard_bins"), [place], String("\"pos\": {\"@input\": 0}, \"dim\": ") + String(d), [bins + 1])
    if s.p.shapes[edges].count() != bins + 1:
        return -1
    var apart = s.p.sub(s.p.reshape(place, [d, n, 1]), s.p.reshape(place, [d, 1, n]))
    var far = s.p.reshape(s.p.sqrt(s.p.sum(s.p.mul(apart, apart), [0])), [1, n * n])
    var line = _column(s, edges)
    var held = s.p.mul(s.p.compare(RULE_GE, far, s.p.narrow(line, 0, 0, bins)), s.p.compare(RULE_LT, far, s.p.narrow(line, 0, 1, bins)))
    held = s.hold(s.p.mul(held, s.p.reshape(s.p.pattern(n, RULE_LT), [1, n * n])))  # (bins, pairs)
    var gaps = s.p.reshape(s.p.sub(_column(s, field), _row(s, field)), [n * n, 1])
    var count = s.p.sum(held, [1])
    var made: Int
    if call.text("estimator", String("matheron")) == "cressie":
        var roots = s.formula(String("A=abs(g); where(gt(A,0),sqrt(where(gt(A,0),A,1)),0)"), [String("g")], [gaps])
        made = s.formula(String("N=where(gt(n,0),n,1); M=t/N; where(gt(n,0),0.5*M*M*M*M/(0.457+0.494/N+0.045/(N*N)),0)"),
                         [String("t"), String("n")], [s.p.matmul(held, roots), count])
    else:
        made = s.formula(String("0.5*t/where(gt(n,0),n,1)"), [String("t"), String("n")], [s.p.matmul(held, s.p.mul(gaps, gaps)), count])
    stated_checked(s, made, s.answer)
    return made
