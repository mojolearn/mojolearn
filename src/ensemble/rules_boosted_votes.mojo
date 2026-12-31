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

ADABOOSTREGRESSOR'S ANSWER, THROUGH THE FIT, IN ITS TARGETS (audit w1249a). The prediction of a row q is the weighted median of the
members' predictions: ONE member's, m(q), and which one is a choice. A member's prediction is its leaf's mean of the targets of the
rows drawn for its round, c_tj how often round t drew row j:

  answer(q) = sum_j c_mj y_j [L_m(j) = L_m(q)] / sum_j c_mj [L_m(j) = L_m(q)],  m = m(q)

The draws and the members' splits stand between the targets at which another row is drawn or another split wins. The weights of the
rows (sample_weight, and what the losses make of them) only decide the draws: a gradient in sample_weight is refused by its name.
The fit keeps no draw: a recorded call through it asks the class for them (drawn_rows: the stream, the weights and the members'
predictions again), and for the leaves of the queries and of the fit's rows (apply).
REFUSED in words: a member that is no single tree of means (criterion='absolute_error'), told by its leaves or by the formula; two
members that answer the same at a row by other shares of the targets, where the median has a corner.

CARE: once per node, output and set of shapes; the loop is over the rounds, at most 512. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rule_rows import _row, _running, row_places, row_sums
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting
from autograd.member_family import ANSWERS_OF_ALL, ANSWERS_OF_FIT, ANSWERS_OF_X, MEMBER_FIT_TARGET, MEMBER_FIT_WEIGHTS, member_fit_tensors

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


def drawn_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The leaves of the queries and of the fit's rows, and the rows each round drew; False: no rule for these arguments."""
    var tensors = member_fit_tensors(call.whole("@fit", 0))
    var x = call.array("X")
    var rounds = call.whole(String(VOTES_WEIGHTS), 0)
    if x < 0 or tensors < 2 or rounds < 1 or rounds > MOST_ROUNDS or call.in_shapes[x].ndim != 2:
        return False
    var n = call.in_shapes[x].d[0]
    var m = call.in_shapes[len(call.in_shapes) - tensors].d[0]
    if n < 1 or m < 1 or rounds * n * m > _MOST_VALUES:
        return False
    names.append(String("#") + ANSWERS_OF_X + "apply")
    dims.append([n, rounds])
    names.append(String("#") + ANSWERS_OF_FIT + "apply")
    dims.append([m, rounds])
    names.append(String("#") + ANSWERS_OF_ALL + "drawn_rows")
    dims.append([m, rounds])
    return True


def drawn_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The answer as the mean the median's member answers (module note), -1 where these arguments have none."""
    var y = s.arg(String(MEMBER_FIT_TARGET))
    if y < 0 or call.in_ids[call.array(MEMBER_FIT_TARGET)]:
        return -1
    var here = s.hold(s.p.transpose(s.others[0]))  # (rounds, queries)
    var there = s.hold(s.p.transpose(s.others[1]))  # (rounds, rows)
    var drawn = s.hold(s.p.transpose(s.others[2]))
    var rounds = s.p.dim(here, 0)
    var n = s.p.dim(here, 1)
    var m = s.p.dim(there, 1)
    if s.p.shapes[y].count() != m or call.out_shape.count() != n:
        return -1
    s.refuse(s.p.compare(RULE_LT, here, s.p.full([1, 1], Float32(0))), String("a member is no single tree, whose leaves could be asked"))
    var often = s.p.reshape(row_sums(s, m, drawn, s.p.full([rounds, m], Float32(1))), [rounds, 1, m])
    var together = s.p.mul(s.p.compare(RULE_EQ, s.p.reshape(here, [rounds, n, 1]), s.p.reshape(there, [rounds, 1, m])), often)
    var shares = s.hold(s.p.div(together, s.p.sum(together, [2])))  # (rounds, queries, rows)
    var line = s.p.reshape(y, [m, 1])
    var each = s.p.reshape(s.p.matmul(shares, s.p.reshape(s.hold(line), [1, m, 1])), [rounds, n])
    var known = s.p.reshape(s.answer, [1, n])
    var told = s.hold(s.formula(String("le(abs(p-a),0.00001*abs(a)+0.000001)"), [String("p"), String("a")], [each, known]))
    # the members that answer what the median does: one, or several of the same shares
    var many = s.p.reshape(s.p.sum(told, [0]), [1, n, 1])
    var one = s.hold(s.p.div(s.p.sum(s.p.mul(shares, s.p.reshape(told, [rounds, n, 1])), [0]), many))  # (1, queries, rows)
    s.refuse(s.formula(String("t*gt(abs(a-b),0.0001)"), [String("t"), String("a"), String("b")],
                       [s.p.reshape(told, [rounds, n, 1]), shares, one]),
             String("two members answer the same there by other rows' targets, where the weighted median has a corner"))
    var made = s.p.line(s.p.matmul(s.p.reshape(one, [n, m]), line))
    stated_checked(s, made, s.answer)
    return made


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
