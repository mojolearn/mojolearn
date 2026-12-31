# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianHMM.score, score_samples AND predict_proba IN THEIR OBSERVATIONS (lane w1268), over autograd/function_rule_state.mojo; answered by
tsa/rule_rows_forecasters.mojo (the unit of the family seqmc). With pi, A, mu and v the fitted start, transitions, means and variances and

  log b_tk = -1/2 sum_d ((x_td - mu_kd)^2 / v_kd + log v_kd)        (and a constant)

the posteriors are gamma_t = alpha_t beta_t over their sum, alpha_t the row of the product M_0 .. M_t and beta_t the row sums of
M_(t+1) .. M_(n-1), M_t = A diag(b_t), and at the first row of a sequence every row of A is pi, which parts the sequences. The products are
made by doubling, log2(n) rounds of n products at once, not one after another. THE LOG-LIKELIHOOD MOVES BY Fisher's identity:
d log p = sum_tk gamma_tk d log b_tk.

SERVED: X, for a state fitted on detached tensors. REFUSED in words: predict and decode, whose answers are paths of states; the fit, whose
iterations end where the gain falls below tol.

CARE: once per node, output and set of shapes; the loop is over the rounds. At most 4,194,304 numbers a table. State: none. Unsafe memory
operations: none."""
from core.native_json_value import JsonDoc
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _spread
from optimize.rule_arguments import rule_absent, rule_line, rule_numbers, rule_opened

comptime _MOST_VALUES = 4194304


def hmm_words(owner: String) -> String:
    """What the refusal of a method of class `owner` adds. Error path only."""
    if owner != "GaussianHMM":
        return String("")
    return String(". Its rule serves score, score_samples and predict_proba in the observations X, for a state fitted on detached tensors; ") + (
        "predict and decode answer states, and the fit's iterations end by a tolerance")


def hmm_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) -> Bool:
    """What `hmm_state` reads of the state."""
    var x = call.array("X")
    var k = call.whole("#startprob_", 0)
    if x < 0 or call.in_shapes[x].ndim != 2 or k < 1:
        return False
    var d = call.in_shapes[x].d[1]
    names = [String("startprob_"), String("transmat_"), String("means_"), String("covars_")]
    dims.append([k])
    dims.append([k, k])
    dims.append([k, d])
    dims.append([k, d, d])
    return True


def hmm_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The log-likelihood or the posteriors as they move with X (module note); -1: none for these arguments."""
    var x = s.arg(String("X"))
    if x < 0:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var k = s.p.dim(s.others[1], 0)
    if n < 1 or n * k * max(k, d) > _MOST_VALUES or call.output > 1:
        return -1
    var counted = _counting(s.p, d)
    var own = s.p.reshape(s.p.compare(RULE_EQ, _column(s, counted), _row(s, counted)), [1, d, d])
    var variance = s.p.reshape(s.p.sum(s.p.mul(s.others[3], own), [2]), [k, d])
    var apart = s.p.sub(s.p.reshape(x, [n, 1, d]), s.p.reshape(s.others[2], [1, k, d]))
    var square = s.p.div(s.p.mul(apart, apart), s.p.reshape(variance, [1, k, d]))
    var spread_ = s.p.reshape(s.p.sum(s.log(variance), [1]), [1, k])
    var logs = s.p.scale(s.p.add(s.p.reshape(s.p.sum(square, [2]), [n, k]), spread_), Float32(-0.5))  # (n, k)
    var likelihood = call.name.endswith(".score") or (call.name.endswith(".score_samples") and call.output == 0)
    var chances = _posteriors(call, s, s.hold(logs) if likelihood else logs, n, k)
    if chances < 0:
        return -1
    if likelihood:
        var moved = s.p.mul(s.hold(chances), s.p.sub(logs, s.hold(logs)))
        return s.p.add(s.hold(s.p.line(s.answer)), s.total(moved))
    stated_checked(s, chances, s.answer, "0.0001")
    return chances


def _posteriors(call: RuleCall, mut s: RuleStatement, logs: Int, n: Int, k: Int) raises -> Int:
    """(n, k): the chance of each state at each row, given every row of its sequence."""
    var place = _column(s, _counting(s.p, n))
    var first = s.p.compare(RULE_EQ, place, s.p.full([1, 1], Float32(0)))  # (n, 1): 1 at a sequence's first row
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root >= 0 and not rule_absent(doc, root, String("lengths")):
        var lengths = List[Float64]()
        if not rule_numbers(doc, root, String("lengths"), lengths):
            return -1
        var starts = List[Float64]()
        var at = 0.0
        for j in range(len(lengths)):  # small-loop(the sequences)
            starts.append(at)
            at += lengths[j]
        if len(starts) == 0 or Int(at) != n:
            return -1
        first = _column(s, s.p.sum(s.p.compare(RULE_EQ, place, _row(s, rule_line(s.p, starts))), [1]))
    var top = s.p.reshape(s.p.largest(s.hold(logs), [1]), [n, 1])
    var chance = s.p.reshape(s.exp(s.p.sub(logs, top)), [n, 1, k])
    var begins = s.p.reshape(first, [n, 1, 1])
    var goes = s.p.sub(s.p.full([1, 1, 1], Float32(1)), begins)
    var moves = s.p.add(s.p.mul(begins, s.p.reshape(s.others[0], [1, 1, k])), s.p.mul(goes, s.p.reshape(s.others[1], [1, k, k])))
    var step = s.p.mul(moves, chance)  # (n, k, k)
    var states = _counting(s.p, k)
    var same = s.p.reshape(s.p.compare(RULE_EQ, _column(s, states), _row(s, states)), [1, k, k])
    var before = step
    var after = same
    if n > 1:
        after = s.p.join([s.p.narrow(step, 0, 1, n - 1), same], 0)
    var reach = 1
    while reach < n:  # driver-loop: over the rounds of the doubling, log2(n) of them
        var still = _spread(s.p, same, [reach, k, k])
        before = _sized(s, s.p.matmul(s.p.join([still, s.p.narrow(before, 0, 0, n - reach)], 0), before), n)
        after = _sized(s, s.p.matmul(after, s.p.join([s.p.narrow(after, 0, reach, n - reach), still], 0)), n)
        reach *= 2
    var forward = s.p.reshape(s.p.narrow(before, 1, 0, 1), [n, k])
    var backward = s.p.reshape(s.p.sum(after, [2]), [n, k])
    var both = s.p.mul(forward, backward)
    return s.p.div(both, s.p.reshape(s.p.sum(both, [1]), [n, 1]))


def _sized(mut s: RuleStatement, tables: Int, n: Int) raises -> Int:
    """`tables` (n, k, k), each over its greatest number: a factor the posteriors do not see."""
    var most = s.hold(s.p.reshape(s.p.largest(tables, [1, 2]), [n, 1, 1]))
    return s.p.div(tables, most)
