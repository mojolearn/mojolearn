# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ADABOOST'S VOTES, THROUGH THE FIT, IN ITS SAMPLE WEIGHTS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered
by ensemble/rule_rows_selectors.mojo. A member's vote for a row is a class: a choice, constant with the members' splits standing. The weight
of its vote is not. With m_ti = 1 where member t names row i another class than its own, K classes, w the fit's weights (SAMME):

  e_t = sum_i w_i m_ti / sum_i w_i          the member's error
  a_t = rate (log((1 - e_t) / e_t) + log(K - 1))
  w_i <- w_i e^(a_t m_ti)                   the next round's weights
  decision_function = sum_t a_t v_t / sum_t a_t, v_t = 1 in the class named and -1 / (K - 1) in the others; two classes: the difference
  predict_proba     = the softmax of it over K - 1 (two classes: of -d / 2 and d / 2)

The votes are read from the state's own staged scores: round t's column times the weights up to t, less the one before, is a_t v_t.
REFUSED in words: a member without an error (its weight is a fixed number), and what the formula does not give again in float32.

CARE: once per node, output and set of shapes; the loop is over the rounds, at most 512. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_rows import _row, _running, row_places
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting
from autograd.member_family import ANSWERS_OF_FIT, ANSWERS_OF_X, MEMBER_FIT_TARGET, MEMBER_FIT_WEIGHTS, member_fit_tensors

comptime MOST_ROUNDS = 512
comptime VOTES_WEIGHTS: StaticString = "#estimator_weights_"
comptime _MOST_VALUES = 67108864


def _classes(call: RuleCall) -> Int:
    """How many classes the answer tells of: two for a line of decisions."""
    return call.out_shape.d[1] if call.out_shape.ndim == 2 else 2


def votes_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The staged scores of the queries and of the fit's rows, and the members' weights; False: no rule for these arguments."""
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    var x = call.array("X")
    var rounds = call.whole(String(VOTES_WEIGHTS), 0)
    if x < 0 or tensors != 3 or rounds < 1 or rounds > MOST_ROUNDS or call.in_shapes[x].ndim != 2:
        return False
    var classes = _classes(call)
    var k = 1 if classes == 2 else classes
    var m = call.in_shapes[len(call.in_shapes) - tensors].d[0]
    if classes < 2 or m * rounds * k > _MOST_VALUES:
        return False
    names.append(String("estimator_weights_"))
    dims.append([1, rounds, 1])
    names.append(String(ANSWERS_OF_X) + "staged_decision_function")
    dims.append([call.in_shapes[x].d[0], rounds, k])
    names.append(String(ANSWERS_OF_FIT) + "staged_decision_function")
    dims.append([m, rounds, k])
    return True


def _named(mut s: RuleStatement, staged: Int, weights: Int) raises -> Int:
    """(n, rounds, k): 1 where round t's member names the class (of two classes, the second)."""
    var rounds = s.p.dim(weights, 1)
    var sums = s.p.mul(staged, _running(s, weights, 1, False))
    var each = sums
    if rounds > 1:
        each = s.p.sub(sums, s.p.pad(s.p.narrow(sums, 1, 0, rounds - 1), 1, 1, 0))
    return s.hold(s.p.compare(RULE_GT, each, s.p.full([1, 1, 1], Float32(0))))


def votes_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The answer as the vote of the rounds (module note), -1 where these arguments have none."""
    var y = s.arg(String(MEMBER_FIT_TARGET))
    var w = s.arg(String(MEMBER_FIT_WEIGHTS))
    if y < 0 or w < 0:
        return -1
    var classes = _classes(call)
    var m = s.p.shapes[y].count()
    var here = _named(s, s.others[1], s.others[0])
    var there = _named(s, s.others[2], s.others[0])
    var n = s.p.dim(here, 0)
    var rounds = s.p.dim(here, 1)
    var k = s.p.dim(here, 2)
    var codes = s.p.reshape(row_places(s, _row(s, s.p.values(y, call.in_ids[call.array(MEMBER_FIT_TARGET)]))), [m, 1])
    var missed: Int  # (m, rounds)
    if classes == 2:
        missed = s.p.compare(RULE_EQ, s.p.reshape(there, [m, rounds]), s.p.sub(s.p.full([1, 1], Float32(1)), codes))
    else:
        var own = s.p.reshape(s.p.compare(RULE_EQ, codes, _row(s, _counting(s.p, classes))), [m, 1, classes])
        missed = s.p.sub(s.p.full([1, 1], Float32(1)), s.p.reshape(s.p.sum(s.p.mul(there, own), [2]), [m, rounds]))
    missed = s.hold(missed)
    var rate = s.constant(call.real("learning_rate", 1.0))
    var weights = s.p.reshape(w, [m])
    var strengths = List[Int]()
    for t in range(rounds):  # driver-loop: over the rounds, each of which is weighed by the ones before it
        var miss = s.p.line(s.p.narrow(missed, 1, t, 1))
        weights = s.p.div(weights, s.total(weights))
        var error = s.total(s.p.mul(weights, miss))
        var strength = s.formula(String("r*(log((1-e)/e)+log(k-1))"), [String("r"), String("e"), String("k")],
                                 [rate, error, s.constant(Float64(classes))])
        strengths.append(strength)
        if t + 1 < rounds:
            weights = s.formula(String("w*exp(a*m)"), [String("w"), String("a"), String("m")], [weights, strength, miss])
    var each = s.p.reshape(s.p.join(strengths, 0), [1, rounds, 1])
    var votes = s.p.reshape(s.p.sum(s.p.mul(here, each), [1]), [n, k])  # the weight of those who name the class
    var whole = s.p.reshape(s.p.sum(each, [1]), [1, 1])
    var made: Int
    if classes == 2:
        # (the two columns are S and -S, S the share for less the share against; their difference is 2 S)
        made = s.formula(String("2*(2*v-t)/t"), [String("v"), String("t")], [votes, whole])
    else:
        made = s.formula(String("(v-(t-v)/(k-1))/t"), [String("v"), String("t"), String("k")],
                         [votes, whole, s.p.full([1, 1], Float32(classes))])
    if call.name.find(".predict_") > 0:
        var scores: Int
        if classes == 2:
            var half = s.p.scale(made, Float32(0.5))
            scores = s.p.join([s.p.scale(half, Float32(-1)), half], 1)
        else:
            scores = s.p.scale(made, Float32(1.0 / Float64(classes - 1)))
        var less = s.p.sub(scores, s.hold(s.p.largest(scores, [1])))
        var powers = s.exp(less)
        var total = s.p.sum(powers, [1])
        made = s.p.sub(less, s.log(total)) if call.name.endswith("_log_proba") else s.p.div(powers, total)
    if s.p.shapes[made].count() != call.out_shape.count():
        return -1
    stated_checked(s, made, s.answer)
    return made
