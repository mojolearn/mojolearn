# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EMPIRICAL VARIOGRAM AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the function
since lane w1110d, answered by bayes/rule_rows_bayes.mojo), over autograd/function_rule_state.mojo: vario_estimate in the field; and its
bins (lane w1110e): standard_bins, k / n of a third of the box's diagonal.

THE CHECK: where the formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.
A pair table holds at most 67,108,864 numbers.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_LT
from autograd.function_rule_parts import RECORDS_FIRST
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting

comptime FIELD_PAIRS = RECORDS_FIRST + 1

comptime _MOST_VALUES = 67108864


def field_pairs_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return FIELD_PAIRS if name == "vario_estimate" or name == "standard_bins" else -1


def field_pairs_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "standard_bins":
        return String(". Its rule serves the data; the settings are constants")
    if name != "vario_estimate":
        return String("")
    return String(". Its rule serves the field, all directions together; which pairs a bin holds is constant in the positions")


def _bins(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("pos"))
    var given = call.at("max_dist")
    if (call.complex or x < 0 or s.p.rank(x) != 2 or call.output != 0
            or given >= 0 and call.real("max_dist", 0.0) != 0.0):
        return -1
    var many = call.out_shape.count()
    var highest = s.p.largest(x, [1])
    var lowest = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), [1]), Float32(-1))
    var wide = s.p.sub(highest, lowest)
    var most = s.p.sqrt(s.total(s.p.mul(wide, wide)))
    var made = s.p.mul(s.p.scale(_counting(s.p, many), Float32(1.0 / (3.0 * Float64(many - 1)))), most)
    stated_checked(s, made, s.answer, "0.0001")
    return made


def field_pairs_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """standard_bins (`_bins`); or half the mean squared difference of the pairs whose distance a bin holds, or Cressie and Hawkins' fourth power of the mean root."""
    if call.name == "standard_bins":
        return _bins(call, s)
    var pos = s.arg(String("pos"))
    var field = s.arg(String("field"))
    if (call.complex or pos < 0 or field < 0 or s.arg(String("direction")) >= 0
            or s.arg(String("angles")) >= 0 or call.output != 1 or call.truth("latlon", False)
            or call.text("mesh_type", String("unstructured")) == "structured" or call.at("sampling_size") >= 0):
        return -1
    var n = s.p.shapes[field].count()
    var bins = call.out_shape.count()
    var d = s.p.shapes[pos].count() // n
    if n * n * max(bins, d) > _MOST_VALUES or call.at("angles") >= 0:
        return -1
    # the normalizers at their defaults: a constant added, and so a trend under the others, is in no difference
    var normal = call.text("normalizer", String(""))
    if normal == "LogNormal" or normal == "Manly":
        var level = s.constant(call.real("trend", 0.0))
        field = s.formula(String("log(f-t)") if normal == "LogNormal" else String("exp(f-t)"), [String("f"), String("t")], [field, level])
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
    var mask = s.arg(String("mask"))
    if mask >= 0:  # (a pair stands where the mask keeps both its points)
        var kept = s.p.compare(RULE_EQ, mask, s.p.full([1], Float32(0)))
        held = s.p.mul(held, s.p.reshape(s.p.matmul(_column(s, kept), _row(s, kept)), [1, n * n]))
    held = s.hold(s.p.mul(held, s.p.reshape(s.p.pattern(n, RULE_LT), [1, n * n])))  # (bins, pairs)
    var gaps = s.p.reshape(s.p.sub(_column(s, field), _row(s, field)), [n * n, 1])
    var count = s.p.sum(held, [1])
    var made: Int
    if call.text("estimator", String("matheron")) == "cressie":
        var equal = s.p.compare(RULE_EQ, s.hold(gaps), s.p.full([1, 1], Float32(0)))
        s.refuse(s.p.matmul(held, equal), String("two values of the field in one bin are equal, where the root of their difference has no derivative"))
        var roots = s.formula(String("A=abs(g); where(gt(A,0),sqrt(where(gt(A,0),A,1)),0)"), [String("g")], [gaps])
        made = s.formula(String("N=where(gt(n,0),n,1); M=t/N; where(gt(n,0),0.5*M*M*M*M/(0.457+0.494/N+0.045/(N*N)),0)"),
                         [String("t"), String("n")], [s.p.matmul(held, roots), count])
    else:
        made = s.formula(String("0.5*t/where(gt(n,0),n,1)"), [String("t"), String("n")], [s.p.matmul(held, s.p.mul(gaps, gaps)), count])
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)  # (the positions and the edges decide which pairs a bin holds: the gradient 0)
