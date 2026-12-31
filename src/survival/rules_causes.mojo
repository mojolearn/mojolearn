# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CauseSpecificCoxFitter.predict_cumulative_incidence IN X (lane w1268), over autograd/function_rule_state.mojo; answered by
survival/rule_rows_hazards.mojo. The formula is survx/reads.mojo's (READ_CSH): with h0_k(u) cause k's baseline hazard at the times
u_1 < u_2 < ..., m the covariates' means and b_k its coefficients,

  h_k(u | x) = h0_k(u) exp((x - m) b_k),   a_j = sum_k h_k(u_j | x),   S_j = exp(-(a_1 + .. + a_j))
  incidence_k(t | x) = sum over u_j <= t of S_(j-1) (1 - exp(-a_j)) h_k(u_j | x) / a_j

SERVED: X, for a state fitted on detached tensors. REFUSED in words: the fit's own tensors, and times given as a tensor (the
incidence is a step function of them).

CARE: once per node and set of shapes. At most 67,108,864 numbers a table. State: none. Unsafe memory operations: none."""
from core.native_json_value import JsonDoc
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE
from autograd.function_rule_rows import _column, _row, _running
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _spread
from optimize.rule_arguments import rule_absent, rule_line, rule_numbers, rule_opened

comptime _MOST_VALUES = 67108864


def causes_words(name: String) -> String:
    """What the refusal of a method of the class adds, "" for another class. Error path only."""
    if not name.startswith("CauseSpecificCoxFitter."):
        return String("")
    return String(". Its rule serves predict_cumulative_incidence in X, for a state fitted on detached tensors; its times are numbers")


def causes_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) -> Bool:
    """What `causes_state` reads of the state: the causes, their coefficients and baselines, the means and the times."""
    var x = call.array("X")
    var c = call.whole("#causes_", 0)
    var u = call.whole("#_baseline_timeline", 0)
    if x < 0 or call.in_shapes[x].ndim != 2 or c < 1 or u < 1 or call.array("times") >= 0:
        return False
    var p = call.in_shapes[x].d[1]
    names = [String("causes_"), String("params_"), String("baseline_hazard_"), String("_norm_mean"), String("_baseline_timeline")]
    dims.append([c])
    dims.append([c, p])
    dims.append([c, u])
    dims.append([p])
    dims.append([u])
    return True


def causes_state(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The incidences as they move with X (module note); -1: none for these arguments."""
    var n = s.p.dim(x, 0)
    var c = s.p.dim(s.others[1], 0)
    var u = s.p.dim(s.others[2], 1)
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root < 0 or c * n * u > _MOST_VALUES:
        return -1
    var times = List[Float64]()
    var times_at = s.others[4]  # (the times asked for, ascending: the baseline's own where the call names none)
    if not rule_absent(doc, root, String("times")):
        if not rule_numbers(doc, root, String("times"), times) or len(times) == 0:
            return -1
        for i in range(1, len(times)):  # small-loop(the times a call wrote, put in their order: once per binding)
            var one = times[i]
            var j = i
            while j > 0 and times[j - 1] > one:  # small-loop(as above)
                times[j] = times[j - 1]
                j -= 1
            times[j] = one
        times_at = rule_line(s.p, times)
    var t = s.p.shapes[times_at].count()
    if n * u * t > _MOST_VALUES:
        return -1
    # (causes, n, 1): each cause's relative hazard; (causes, n, u): its hazards
    var eta = s.p.transpose(s.p.matmul(s.p.sub(x, _row(s, s.others[3])), s.p.transpose(s.others[1])))
    var hazards = s.p.mul(s.exp(s.p.reshape(eta, [c, n, 1])), s.p.reshape(s.others[2], [c, 1, u]))
    var all_ = s.p.sum(hazards, [0])  # (1, n, u)
    var before = s.exp(s.p.scale(_running(s, all_, 2, True), Float32(-1)))
    # (1 - exp(-a)) / a, 1 at 0, by its series below 0.001
    var share = s.formula(String("where(gt(a,0.001),(1-exp(0-a))/where(gt(a,0.001),a,1),1-a/2+a*a/6)"), [String("a")], [all_])
    var parts = s.p.mul(s.p.mul(before, share), hazards)
    var sums = s.p.join([s.p.full([c, n, 1], Float32(0)), _running(s, parts, 2, False)], 2)  # (causes, n, u + 1)
    # how many baseline times are not after each one asked for
    var count = s.p.sum(s.p.compare(RULE_GE, _column(s, times_at), _row(s, s.others[4])), [1])
    var rows = s.p.reshape(sums, [c * n, u + 1])
    var found = s.p.reshape(s.picked(rows, _spread(s.p, _row(s, s.hold(s.p.line(count))), [c * n, t])), [c, n, t])
    var made = s.p.permute(found, [0, 2, 1])  # (causes, t, n)
    if not rule_absent(doc, root, String("event_of_interest")):
        var wanted = List[Float64]()
        if not rule_numbers(doc, root, String("event_of_interest"), wanted) or len(wanted) != 1:
            return -1
        var own = s.p.compare(RULE_EQ, s.p.reshape(s.others[0], [c, 1, 1]), s.p.full([1, 1, 1], Float32(wanted[0])))
        made = s.p.sum(s.p.mul(made, own), [0])
    if s.p.shapes[made].count() != call.out_shape.count():
        return -1
    var line = s.p.line(made)
    stated_checked(s, line, s.answer)
    return line
