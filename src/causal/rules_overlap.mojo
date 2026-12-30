# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""causal.overlap_diagnostics AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the
function since lane w1110e, answered by causal/rule_rows_causal.mojo), over autograd/function_rule_state.mojo: its formulas in the
propensities and the covariates.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked

comptime OVERLAP_RULE = EMBEDDINGS_FIRST + 4

comptime _FAR = 1e30


def overlap_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "causal.compute_propensity_score":
        return String(". Its model picks its penalty by cross-validation; LogisticRegression recorded in the session has a rule")
    if name != "causal.overlap_diagnostics":
        return String("")
    return String(". Its rule serves the data; the settings are constants")


def overlap_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of the output asked for, -1 where these arguments have none here."""
    var t = s.arg(String("treatment"))
    var p = s.arg(String("propensity"))
    if (call.complex or t < 0 or p < 0 or s.p.shapes[t].count() != s.p.shapes[p].count() or call.output == 4
            or call.output > 7):
        return -1
    var n = s.p.shapes[p].count()
    var score = s.p.reshape(p, [1, n])
    var arm = s.p.reshape(s.hold(t), [1, n])
    var member = s.p.join([s.p.compare(RULE_EQ, arm, s.p.number(arm, Float32(0))), s.p.compare(RULE_EQ, arm, s.p.number(arm, Float32(1)))], 0)
    var count = s.p.sum(member, [1])  # (2, 1)
    var made: Int
    if call.output < 2 or call.output == 3:
        var away = s.p.full([1, 1], Float32(-_FAR))
        var lowest = s.p.scale(s.p.largest(s.p.pick(member, s.p.scale(score, Float32(-1)), away), [1]), Float32(-1))
        var highest = s.p.largest(s.p.pick(member, score, away), [1])
        made = lowest if call.output == 0 else highest
        if call.output == 3:
            var low = s.p.worst(lowest)
            var high = s.p.scale(s.p.worst(s.p.scale(highest, Float32(-1))), Float32(-1))
            made = s.p.join([low, high], 0)
    elif call.output == 2:
        made = s.p.div(s.p.sum(s.p.mul(member, score), [1]), count)
    else:
        var weight = s.p.mul(member, s.p.join([s.formula(String("1/(1-p)"), [String("p")], [score]),
                                               s.formula(String("1/p"), [String("p")], [score])], 0))
        var total = s.p.sum(weight, [1])
        if call.output == 5:
            made = s.p.div(s.p.mul(total, total), s.p.sum(s.p.mul(weight, weight), [1]))
        else:
            var x = s.arg(String("X"))
            if x < 0 or s.p.rank(x) != 2 or s.p.dim(x, 0) != n:
                return -1
            var centred = s.p.sub(x, s.hold(s.mean(x, [0])))
            var mean = s.p.div(s.p.matmul(member, centred), count)  # (2, d)
            var square = s.p.div(s.p.matmul(member, s.p.mul(centred, centred)), count)
            var names: List[String] = [String("q"), String("m"), String("n")]
            var spread_ = s.formula(String("(q-m*m)*n/(n-1)"), names, [square, mean, count])
            var pooled = s.p.sqrt(s.p.scale(s.p.sum(spread_, [0]), Float32(0.5)))
            if call.output == 7:
                mean = s.p.div(s.p.matmul(weight, centred), total)
            made = s.p.div(s.p.sub(s.p.narrow(mean, 0, 1, 1), s.p.narrow(mean, 0, 0, 1)), pooled)
    made = s.p.line(made)
    stated_checked(s, made, s.answer, "0.0001")
    return stated_beside(s, made)  # (the propensities' own numbers do not move with the covariates)
