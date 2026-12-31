# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CategoricalNB THROUGH THE WEIGHTS OF ITS FIT (lane w1250), answered by naive_bayes/rule_rows_densities.mojo. With w the sample_weight of
fit(X, y, sample_weight), and for a query q

  N_c = sum of w over class c          N_cj = the same over the rows of c whose category in column j is q_j
  joint_c = log prior_c + sum_j log((N_cj + alpha) / (N_c + alpha K_j)),   K_j the categories of column j
  log prior_c = log(N_c / sum N), or a given one, or -log C without fit_prior

and the probabilities are its softmax. Categories and labels are names: the answer moves with neither X nor y, and is refused by them.

CARE: once per node, output and set of shapes; a table of (queries, rows, columns), at most 67,108,864 numbers. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import _column, _row, row_places
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting
from autograd.member_family import MEMBER_FIT_ROWS, MEMBER_FIT_TARGET, MEMBER_FIT_WEIGHTS

comptime _MOST = 67108864


def categorical_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """How many categories each column has; False: no rule for these arguments (a fit without weights among them)."""
    var x = call.array("X")
    var rows = call.array(MEMBER_FIT_ROWS)
    if x < 0 or rows < 0 or call.array(MEMBER_FIT_WEIGHTS) < 0 or call.in_shapes[x].ndim != 2 or call.in_shapes[rows].ndim != 2:
        return False
    names.append(String("#n_categories_"))
    dims.append([call.in_shapes[x].d[1], 1])
    return call.in_shapes[x].count() * call.in_shapes[rows].d[0] <= _MOST and call.out_shape.ndim == 2


def categorical_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var q = s.arg(String("X"))
    var x = s.arg(String(MEMBER_FIT_ROWS))
    var w = _column(s, s.arg(String(MEMBER_FIT_WEIGHTS)))
    var labels = s.p.values(s.arg(String(MEMBER_FIT_TARGET)), call.in_ids[call.array(MEMBER_FIT_TARGET)])
    var n = s.p.dim(q, 0)
    var m = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var classes = call.out_shape.d[1]
    var codes = row_places(s, _row(s, labels))
    var is_in = s.hold(s.p.compare(RULE_EQ, _column(s, codes), _row(s, _counting(s.p, classes))))  # (m, classes)
    var weighed = s.p.mul(is_in, w)
    var totals = s.p.sum(weighed, [0])  # (1, classes)
    var alike = s.p.compare(RULE_EQ, s.p.reshape(q, [n, d, 1]), s.p.reshape(s.p.transpose(x), [1, d, m]))
    var held = s.p.reshape(s.p.matmul(s.p.reshape(s.hold(alike), [n * d, m]), weighed), [n, d, classes])
    var alpha = call.real("alpha", 1.0)
    if alpha < 1e-10 and not call.truth("force_alpha", True):
        alpha = 1e-10
    var a = s.constant(alpha)
    var each = s.formula(String("log((h+a)/(t+a*k))"), [String("h"), String("a"), String("t"), String("k")],
                         [held, a, s.p.reshape(totals, [1, 1, classes]), s.p.reshape(s.others[0], [1, d, 1])])
    var joint = s.p.reshape(s.p.sum(each, [1]), [n, classes])
    var given = call.at("class_prior")
    if given >= 0:
        if len(call.values[given].numbers) != classes:
            return -1
        var priors = List[Int]()
        for k in range(classes):  # small-loop(the classes)
            priors.append(s.constant(call.values[given].numbers[k]))
        joint = s.p.add(joint, _row(s, s.log(s.p.join(priors, 0))))
    elif call.truth("fit_prior", True):
        joint = s.p.add(joint, s.log(s.p.div(totals, s.p.sum(totals, [1]))))
    else:
        joint = s.p.sub(joint, s.log(s.constant(Float64(classes))))
    var made = joint
    if not call.name.endswith(".predict_joint_log_proba"):
        var less = s.p.sub(joint, s.hold(s.p.largest(joint, [1])))
        var powers = s.exp(less)
        var total = s.p.sum(powers, [1])
        made = s.p.div(powers, total) if call.name.endswith(".predict_proba") else s.p.sub(less, s.log(total))
    stated_checked(s, made, s.answer)
    return made
