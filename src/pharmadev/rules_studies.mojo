# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DRUG STUDIES AS THEIR OWN FORMULAS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since
lane w1110d, answered by pharmadev/rule_rows_pharma.mojo), over autograd/function_rule_state.mojo.

  pharmadev.nca                            every parameter by its definition, the samples it is made of (the peak, the last measurable
                                           one, the points of the terminal fit) held
  pharmadev.bioequivalence                 the estimate, its error, the limits and the p-values of the three designs

NO RULE, and why in words: npde's errors are ranks of the observation among the simulated ones (constant between two of them); the
engines of doses answer no sensitivities.

CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_parts import STUDIES_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_beside

comptime DRUG_STUDIES_FIRST = STUDIES_FIRST + 1

comptime _MOST_VALUES = 67108864


def studies_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return DRUG_STUDIES_FIRST if name == "pharmadev.nca" or name == "pharmadev.bioequivalence" else -1


def studies_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "pharmacometrics.npde":
        return String(". Its errors are the rank of each observation among its simulations: constant between two of them, with a jump there")
    if name == "pharmacometrics.simulate" or name == "pharmadev.pbpk_simulate":  # audit w1100b
        return String(". The call answers concentrations and no sensitivities of its parameters, which its engine of doses "
                      + "reads as numbers; a model written as a saved program has them through integrate.solve_ivp, one call "
                      + "between two doses")
    if studies_find(name) < 0:
        return String("")
    return String(". Its rule serves the concentrations, the times and the doses, or the two products' metrics")


def studies_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    if call.name != "pharmadev.nca":
        return
    var rows = call.out_shape.count()
    var reads = _nca_reads()
    for k in range(len(reads)):  # small-loop(the times that say which samples a parameter is made of)
        if reads[k] != call.output:
            outputs.append(reads[k])
            dims.append([rows])
    if call.array("subject") >= 0:
        outputs.append(STATED_WHOLE + 25)
        dims.append([rows])


def studies_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    var made: Int
    if call.name == "pharmadev.nca":
        made = _profile(call, s)
        var c = s.arg(String("conc"))
        if made >= 0 and c >= 0:
            # (a missing sample is skipped, so its neighbours make one interval, which the formula reads as two)
            var held = s.hold(c)
            s.refuse(s.p.compare(RULE_NE, held, held), String("a concentration is missing (NaN)"))
    else:
        made = _equivalence(call, s)
    # (a parameter that does not move with the times, or with the dose, has the gradient 0 there)
    return stated_beside(s, made) if made >= 0 else -1


# ================================================================================================ one profile a subject
def _nca_reads() -> List[Int]:
    """The outputs tmax, tlast and lambda_z_time_first."""
    return [1, 2, 10]


def _nca_held(call: RuleCall, s: RuleStatement, which: Int) -> Int:
    if call.output == which:
        return s.answer
    var reads = _nca_reads()
    var at = 0
    for k in range(len(reads)):  # small-loop(three times)
        if reads[k] == call.output:
            continue
        if reads[k] == which:
            return s.others[at]
        at += 1
    return -1


def _of_each(mut s: RuleStatement, member: Int, v: Int) raises -> Int:
    """(subjects, 1): the sum of v (samples) over each subject's samples."""
    return s.p.matmul(member, s.p.reshape(v, [s.p.shapes[v].count(), 1]))


def _at_each(mut s: RuleStatement, member: Int, v: Int) raises -> Int:
    """(samples): each sample's subject's value of v (subjects, 1)."""
    return s.p.line(s.p.matmul(s.p.transpose(member), v))


def _profile(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var c = s.arg(String("conc"))
    var t = s.arg(String("time"))
    if c < 0 or t < 0 or s.p.rank(c) != 1 or s.p.rank(t) != 1 or call.output > 23:
        return -1
    var n = s.p.dim(c, 0)
    var subjects = call.out_shape.count()
    if s.p.dim(t, 0) != n or n < 2 or subjects * n > _MOST_VALUES:
        return -1
    var who = s.arg(String("subject"))
    var member = s.p.full([1, n], Float32(1))
    if who >= 0:
        member = s.p.compare(RULE_EQ, s.p.reshape(s.others[len(s.others) - 1], [subjects, 1]), s.p.reshape(who, [1, n]))
    elif subjects != 1:
        return -1
    member = s.hold(member)
    var peak = _at_each(s, member, s.p.reshape(_nca_held(call, s, 1), [subjects, 1]))
    var last = _at_each(s, member, s.p.reshape(_nca_held(call, s, 2), [subjects, 1]))
    var still = s.hold(t)
    var at_peak = s.p.compare(RULE_EQ, still, peak)
    var at_last = s.p.compare(RULE_EQ, still, last)
    if call.output == 0:
        return _of_each(s, member, s.p.mul(c, at_peak))
    if call.output == 1:
        return _of_each(s, member, s.p.mul(t, at_peak))
    var t_last = _of_each(s, member, s.p.mul(t, at_last))
    var c_last = _of_each(s, member, s.p.mul(c, at_last))
    if call.output == 2:
        return t_last
    if call.output == 3:
        return c_last
    # the areas, an interval of two samples of one subject up to the last measurable one
    var heads = s.p.narrow(member, 1, 0, n - 1)
    var both = s.p.line(s.p.sum(s.p.mul(heads, s.p.narrow(member, 1, 1, n - 1)), [0]))
    var parts: List[Int] = [s.p.narrow(t, 0, 0, n - 1), s.p.narrow(t, 0, 1, n - 1), s.p.narrow(c, 0, 0, n - 1), s.p.narrow(c, 0, 1, n - 1)]
    var inside = s.p.mul(both, s.p.compare(RULE_LE, s.p.narrow(still, 0, 1, n - 1), s.p.narrow(last, 0, 0, n - 1)))
    var first = s.hold(parts[2])
    var second = s.hold(parts[3])
    var none = s.p.number(first, Float32(0))
    var falls: Int
    var method = call.text("auc_method", String("lin up/log down"))
    if method == "linear":
        falls = s.p.full([n - 1], Float32(0))
    elif method == "lin up/log down":
        falls = s.p.mul(s.p.compare(RULE_LT, second, first), s.p.compare(RULE_GT, second, none))
    else:
        falls = s.p.mul(s.p.compare(RULE_GE, s.p.narrow(still, 0, 0, n - 1), s.p.narrow(peak, 0, 0, n - 1)),
                        s.p.mul(s.p.compare(RULE_GT, first, none),
                                s.p.mul(s.p.compare(RULE_GT, second, none), s.p.compare(RULE_NE, first, second))))
    parts.append(s.hold(falls))
    var names: List[String] = [String("a"), String("b"), String("c"), String("d"), String("m")]
    var area = s.formula(String("D=b-a; L=log(where(m,c/where(m,d,1),2)); where(m,D*(c-d)/L,0.5*D*(c+d))"), names, parts)
    var moment = s.formula(String("D=b-a; L=log(where(m,c/where(m,d,1),2)); where(m,D*(a*c-b*d)/L+D*D*(c-d)/(L*L),0.5*D*(a*c+b*d))"),
                           names, parts)
    var auc = _of_each(s, heads, s.p.mul(area, inside))
    var aumc = _of_each(s, heads, s.p.mul(moment, inside))
    if call.output == 4:
        return auc
    if call.output == 5:
        return aumc
    # the terminal fit: log c on t over its points
    var from_time = _at_each(s, member, s.p.reshape(_nca_held(call, s, 10), [subjects, 1]))
    var taken = s.p.mul(s.p.compare(RULE_GT, s.hold(c), s.p.number(c, Float32(0))),
                        s.p.mul(s.p.compare(RULE_GE, still, from_time), s.p.compare(RULE_LE, still, last)))
    taken = s.hold(taken)
    var t_first = _of_each(s, member, s.p.mul(t, s.p.compare(RULE_EQ, still, from_time)))
    if call.output == 10:
        return t_first
    var logs = s.formula(String("where(m,log(where(m,c,1)),0)"), [String("m"), String("c")], [taken, c])
    var points = _of_each(s, member, taken)
    var t_mean = s.p.div(_of_each(s, member, s.p.mul(t, taken)), points)
    var y_mean = s.p.div(_of_each(s, member, logs), points)
    var dt = s.p.mul(taken, s.p.sub(t, _at_each(s, member, t_mean)))
    var dy = s.p.mul(taken, s.p.sub(logs, _at_each(s, member, y_mean)))
    var sxx = _of_each(s, member, s.p.mul(dt, dt))
    var sxy = _of_each(s, member, s.p.mul(dt, dy))
    var syy = _of_each(s, member, s.p.mul(dy, dy))
    var rate = s.p.scale(s.p.div(sxy, sxx), Float32(-1))
    var constant = s.p.add(y_mean, s.p.mul(rate, t_mean))
    if call.output == 6:
        return rate
    if call.output == 7 or call.output == 8:
        var share = s.p.div(s.p.mul(sxy, sxy), s.p.mul(sxx, syy))
        if call.output == 7:
            return share
        return s.formula(String("1-(1-r)*(n-1)/(n-2)"), [String("r"), String("n")], [share, points])
    if call.output == 9:
        return constant
    var half = s.formula(String("0.6931471805599453/z"), [String("z")], [rate])
    if call.output == 12:
        return half
    if call.output == 11:
        return s.p.div(s.p.sub(t_last, t_first), half)
    var told = s.exp(s.p.sub(constant, s.p.mul(rate, t_last)))
    if call.output == 13:
        return told
    var predicted = call.output == 15 or call.output == 17 or call.output == 19
    var end = told if predicted else c_last
    var whole = s.p.add(auc, s.p.div(end, rate))
    if call.output == 14 or call.output == 15:
        return whole
    if call.output == 16 or call.output == 17:
        return s.formula(String("100*(1-a/w)"), [String("a"), String("w")], [auc, whole])
    var moments = s.formula(String("a+e*t/z+e/(z*z)"), [String("a"), String("e"), String("t"), String("z")], [aumc, end, t_last, rate])
    if call.output == 18 or call.output == 19:
        return moments
    var stay = s.p.div(moments, whole)
    var vessel = call.text("route", String("extravascular")) == "intravascular"
    var duration = s.arg(String("duration"))
    if vessel and duration >= 0:
        stay = s.p.sub(stay, s.p.scale(s.p.reshape(duration, [s.p.shapes[duration].count(), 1]), Float32(0.5)))
    if call.output == 20:
        return stay
    var dose = s.arg(String("dose"))
    if dose < 0:
        return -1
    var clearance = s.p.div(s.p.reshape(dose, [s.p.shapes[dose].count(), 1]), whole)
    if call.output == 21:
        return clearance
    if call.output == 22:
        return s.p.div(clearance, rate)
    return s.p.mul(clearance, stay) if vessel else -1


# ================================================================================================ two products
def _spread_about(mut s: RuleStatement, v: Int, weight: Int, mut middle: Int, mut count: Int) raises -> Int:
    """The squares of v (n, metrics) about its mean over the rows `weight` (n, 1) marks, summed: (1, metrics)."""
    count = s.p.sum(weight, [0])
    middle = s.p.div(s.p.sum(s.p.mul(v, weight), [0]), count)
    var apart = s.p.mul(s.p.sub(v, middle), weight)
    return s.p.sum(s.p.mul(apart, apart), [0])


def _equivalence(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var test = s.arg(String("test"))
    var reference = s.arg(String("reference"))
    if test < 0 or reference < 0 or call.output == 8 or call.output > 10:
        return -1
    var n = s.p.dim(test, 0)
    var k = s.p.shapes[test].count() // n
    var other = s.p.dim(reference, 0)
    var a = s.log(s.p.reshape(test, [n, k]))
    var b = s.log(s.p.reshape(reference, [other, k]))
    var design = call.text("design", String("2x2"))
    var middle = -1
    var count = -1
    var estimate: Int
    var square: Int  # the residual variance
    var part: Int  # the estimate's variance over it
    var freedom: Int
    if design == "parallel":
        freedom = n + other - 2
        var first = _spread_about(s, a, s.p.full([n, 1], Float32(1)), middle, count)
        var top = middle
        var second = _spread_about(s, b, s.p.full([other, 1], Float32(1)), middle, count)
        estimate = s.p.sub(top, middle)
        square = s.p.scale(s.p.add(first, second), Float32(1.0 / Float64(freedom)))
        part = s.p.full([1, 1], Float32(1.0 / Float64(n) + 1.0 / Float64(other)))
    else:
        if other != n:
            return -1
        var delta = s.p.sub(a, b)
        if design == "paired":
            freedom = n - 1
            square = s.p.scale(_spread_about(s, delta, s.p.full([n, 1], Float32(1)), middle, count), Float32(1.0 / Float64(freedom)))
            estimate = middle
            part = s.p.full([1, 1], Float32(1.0 / Float64(n)))
        else:
            var sequence = s.arg(String("sequence"))
            if sequence < 0 or s.p.shapes[sequence].count() != n:
                return -1
            freedom = n - 2
            var later = s.p.compare(RULE_EQ, s.p.reshape(sequence, [n, 1]), s.p.full([1, 1], Float32(1)))
            var earlier = s.p.sub(s.p.full([n, 1], Float32(1)), later)
            var first = _spread_about(s, delta, earlier, middle, count)
            var top = middle
            var size = count
            var second = _spread_about(s, delta, later, middle, count)
            estimate = s.p.scale(s.p.add(top, middle), Float32(0.5))
            square = s.p.scale(s.p.add(first, second), Float32(1.0 / Float64(freedom)))
            part = s.p.scale(s.p.add(s.p.reciprocal(size), s.p.reciprocal(count)), Float32(0.25))
    var error = s.p.sqrt(s.p.mul(square, part))
    if call.output == 0:
        return s.exp(estimate)
    if call.output == 6:
        return estimate
    if call.output == 7:
        return error
    if call.output == 9 or call.output == 10:
        var residual = square if design == "parallel" else s.p.scale(square, Float32(0.5))
        return residual if call.output == 9 else s.formula(String("sqrt(exp(v)-1)"), [String("v")], [residual])
    var df = s.p.full([1, 1], Float32(freedom))
    if call.output == 1 or call.output == 2:
        var reach = s.special(String("stdtrit"), [df, s.p.full([1, 1], Float32(1.0 - call.real("alpha", 0.05)))])
        var half = s.p.mul(error, reach)
        return s.exp(s.p.sub(estimate, half) if call.output == 1 else s.p.add(estimate, half))
    var low = s.formula(String("(log(t)-e)/s"), [String("t"), String("e"), String("s")],
                        [s.p.full([1, 1], Float32(call.real("theta1", 0.8))), estimate, error])
    var high = s.formula(String("(e-log(t))/s"), [String("t"), String("e"), String("s")],
                         [s.p.full([1, 1], Float32(call.real("theta2", 1.25))), estimate, error])
    if call.output == 3:
        return s.special(String("stdtr"), [df, low])
    if call.output == 4:
        return s.special(String("stdtr"), [df, high])
    return s.most_of(s.special(String("stdtr"), [df, low]), s.special(String("stdtr"), [df, high]))
