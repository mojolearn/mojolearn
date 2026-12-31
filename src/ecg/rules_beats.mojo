# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BEATS' INTERVALS AND THEIR RATE AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside
the functions since lane w1110d, answered by survival/rule_rows_survival.mojo), over autograd/function_rule_state.mojo:
ecg.calc_rr the differences, ecg.calc_mean_hr 60 over a mean, ecg.hrv_time_domain in the sampling frequency fs, given as a tensor.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import _running
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting

comptime _MOST_VALUES = 67108864
comptime _FAR = 1e30


def beats_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "ecg.hrv_time_domain":
        return String(". Its rule serves fs, given as a tensor, for every measure but pnn50, which counts; the beats are whole sample "
                      + "numbers, which no gradient passes: ecg.calc_rr of the beats' times has a rule")
    if name == "ecg.calc_rr" or name == "ecg.calc_mean_hr":
        return String(". Its rule serves the arrays whose rows it answers, and the values it is a formula of")
    return String("")


def beats_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula, -1 where these arguments have none here."""
    if call.name == "ecg.hrv_time_domain":
        # every interval is a count of samples over fs: the mean and the deviations go as 1 / fs, the rate as fs. The share of the
        # differences above 50 ms (output 4) is a count, a step function of fs: no rule
        var pace = s.arg(String("fs"))
        if pace < 0 or call.output == 4 or call.output > 5:
            return -1
        var slope = String("-y/f") if call.output < 4 else String("y/f")
        return s.along(s.answer, pace, s.formula(slope, [String("y"), String("f")], [s.answer, s.p.line(pace)]))
    if call.output != 0:
        return -1
    var rate = call.real("fs", 1.0)
    if call.name == "ecg.calc_mean_hr":
        var rr = s.arg(String("rr"))
        if rr < 0 or s.p.rank(rr) != 2:
            return -1
        var low = call.real("min_rr", -1.0) if call.at("min_rr") >= 0 else -_FAR
        var high = call.real("max_rr", 0.0) if call.at("max_rr") >= 0 else _FAR
        # (a line's intervals are followed by values that are no numbers: no comparison holds of one)
        var kept = s.hold(s.formula(String("gt(r,l)*lt(r,h)"), [String("r"), String("l"), String("h")],
                                    [rr, s.constant(low), s.constant(high)]))
        var count = s.p.sum(kept, [1])
        var total = s.p.sum(s.p.pick(kept, rr, s.p.full([1, 1], Float32(0))), [1])
        var scale = 60.0 if call.text("rr_units", String("samples")) == "seconds" else 60.0 * rate
        var pace = s.formula(String("where(gt(n,0),k*n/where(gt(n,0),t,1),0)"), [String("n"), String("t"), String("k")],
                             [count, total, s.constant(scale)])
        stated_checked(s, pace, s.answer)
        return pace
    var beats = s.arg(String("qrs_locs"))
    if beats < 0 or s.p.rank(beats) != 2:
        return -1
    var lines = s.p.dim(beats, 0)
    var cap = s.p.dim(beats, 1)
    if lines * cap * cap > _MOST_VALUES or cap < 2:
        return -1
    var given = call.text("qrs_units", String("samples"))
    var asked = call.text("rr_units", String("samples"))
    var factor = 1.0
    if given != asked:
        factor = 1.0 / rate if asked == "seconds" else rate
    var after = s.p.narrow(beats, 1, 1, cap - 1)
    var gaps = s.p.scale(s.p.sub(after, s.p.narrow(beats, 1, 0, cap - 1)), Float32(factor))
    var low = call.real("min_rr", 0.0) if call.at("min_rr") >= 0 else -_FAR
    var high = call.real("max_rr", 0.0) if call.at("max_rr") >= 0 else _FAR
    var kept = s.hold(s.formula(String("ge(b,0)*gt(r,l)*lt(r,h)"), [String("b"), String("r"), String("l"), String("h")],
                                [after, gaps, s.constant(low), s.constant(high)]))
    var place = s.p.mul(kept, _running(s, kept, 1, False))  # (the count of those kept up to each)
    var slot = s.p.add(s.p.reshape(_counting(s.p, cap), [1, cap, 1]), s.p.full([1, 1, 1], Float32(1)))
    var is_it = s.p.compare(RULE_EQ, s.p.reshape(place, [lines, 1, cap - 1]), slot)  # (lines, cap, cap - 1)
    var made = s.p.reshape(s.p.matmul(is_it, s.p.reshape(gaps, [lines, cap - 1, 1])), [lines, cap])
    s.loose = True  # (past a line's last interval the answer is no number)
    var filled = s.p.reshape(s.p.sum(is_it, [2]), [lines, cap])
    var known = s.p.reshape(s.answer, [lines, cap])
    s.refuse(s.formula(String("where(f,1-le(abs(a-b),0.002*abs(b)+0.00001),0)"), [String("f"), String("a"), String("b")],
                       [filled, s.hold(made), known]), String("the formula does not give the function's answer in float32"))
    return s.p.pick(s.hold(filled), made, known)
