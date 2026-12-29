# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT THROUGH A FIT (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)): a method of a state
that was fitted, in the same graph, on tensors that require a gradient. The node has the fit's own X and y as further
inputs (autograd/ops_api.mojo `_member_graph`), and the rule gives each its part: the fitted numbers are the solution of a
closed problem, whose adjoint is written here with the library's own factorizations as nodes (linalg.solve,
linalg.eigh), and no solver's iterations are replayed.

With F, Y the training data (m rows), f its mean, Fc = F - f, and G the gradient of the answer:

  StandardScaler.transform     Z = (X - f) / s, s^2 = mean Fc^2.
                               df = -sum G / s, ds = -sum G Z / s;  dF = df / m + ds Fc / (m s)
  LinearRegression, Ridge      W^T = A^-1 Fc^T Yc, A = Fc^T Fc + alpha I;  answer (X - f) W^T + y
    .predict                   dW^T = (X - f)^T G, L = A^-1 dW^T;  dYc = Fc L,  dFc = (Yc - Fc W^T) L^T - Fc L W;
                               then the means: dF = dFc - mean dFc - sum G W / m, dY = dYc - mean dYc + sum G / m
  PCA.transform                Z = (X - f) V^T, V the leading eigenvectors of S = Fc^T Fc. With U, w all of them and H =
                               dV U over (w_i - w_j), 0 at i = j:  dS = (H U^T)^T V, dFc = Fc (dS + dS^T). The components'
                               signs are constants of the fit.

REFUSED, by name, before a gradient is written: weights, a partial_fit, a positive or a warm fit, a penalty a target, whitened
or randomized components, any other class (an iterative fit without a closed solution, a search, a tree). GUARDS, on the
numbers: a constant column or a missing value of a scaler's data, an A that is singular to float32, two equal eigenvalues
where a component is one of them.

CARE: as autograd/member_rules.mojo. The backward solves one d x d system, or one d x d eigenproblem. The guards of the
least-squares fit without a penalty (the singular values of the training rows) and of the projection (the eigenvalues of
their scatter) are computed at each recorded call through a fit: no attribute of either state holds what they compare (a
regression keeps no singular values, a PCA only those of the components it kept). State: none. Unsafe memory operations:
none."""
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number the guard compares with
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_LT, RULE_NE
from autograd.member_rule_kit import member_keep, member_over, member_refuse
from autograd.rules_implicit_fit import implicit_fit_serves, implicit_fit_rule  # lane w1100

#: what the fit was given (autograd/ops_api.mojo `_member_take`): "@fit" among a rule's values
comptime MEMBER_FIT_OTHER = 0
comptime MEMBER_FIT_X = 1
comptime MEMBER_FIT_XY = 2
#: lane w1100: three more, MEMBER_FIT_XL (3), MEMBER_FIT_XYW (4) and MEMBER_FIT_XLW (5), are
#: autograd/rules_implicit_fit.mojo's, whose rules alone read them (this module imports that one)
#: lane w1097: no fit's data but the settings the state was made with (autograd/member_node.mojo A SETTING THAT IS A TENSOR),
#: each named beside "@fit" by "@set:<name>", whose number is its place among the tensors the state depends on. Audit
#: w1100a: this PLUS one of 2 to 5 is such a state fitted since on X and y: the settings first, the fit's data behind
#: (autograd/rules_implicit_fit.mojo MEMBER_FIT_SET, the same 16, whose rules give the penalty's C or alpha its gradient)
comptime MEMBER_FIT_SETTINGS = 16


def member_fit_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
    """The rule of the call's method through its state's fit; False: none (module note). Inputs: the state, X, then the
    fit's X and, for a regression, its y. `x` < 0 (lane w1100): the node is a fitted attribute (coef_, intercept_), which
    has no X of its own. A fit that solves a stationarity condition by iterations (a logistic regression, a generalized
    linear model, a lasso) has its rule by the implicit function theorem, autograd/rules_implicit_fit.mojo."""
    var given = call.whole("@fit", MEMBER_FIT_OTHER)
    if implicit_fit_serves(call.name, given):
        return implicit_fit_rule(call, r, x, state, given)
    if x < 0:
        return False
    var first = len(call.in_shapes) - (2 if given == MEMBER_FIT_XY else 1)
    if first != 2 or call.in_ids[first] or call.in_shapes[first].ndim != 2:
        return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var m = call.in_shapes[first].d[0]
    if given == MEMBER_FIT_X and call.name == "StandardScaler.transform":
        return _scaler(call, r, x, state, first, d, m)
    if given == MEMBER_FIT_X and call.name == "PCA.transform":
        return _projection(call, r, x, state, first, n, d, m)
    if given == MEMBER_FIT_XY and (call.name == "Ridge.predict" or call.name == "LinearRegression.predict"):
        if call.in_ids[first + 1]:
            return False
        return _regression(call, r, x, state, first, n, d, m)
    return False


def _mean(mut p: RuleProgram, a: Int, m: Int) raises -> Int:
    var total = p.sum(a, [0])
    return p.scale(total, Float32(1) / Float32(m))


def _scaler(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, first: Int, d: Int, m: Int) raises -> Bool:
    """The mean and the deviation are the state's own mean_ and scale_."""
    var centred = call.truth("with_mean", True)
    var divided = call.truth("with_std", True)
    var middle = -1
    var s = -1
    var data = -1
    var z = -1
    if divided:
        middle = member_keep(r, call, state, String("mean_"), [1, d])
        s = member_keep(r, call, state, String("scale_"), [1, d])
        data = r.keep_input(first)
        z = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var over = g
    var off = -1
    if divided:
        off = p.sub(data, middle)
        over = p.div(g, s)
    var back = -1
    if centred:
        var total = p.sum(over, [0])
        var each = p.scale(total, Float32(-1) / Float32(m))
        var ones = p.full([m, 1], Float32(1))
        back = p.mul(ones, each)
    if divided:
        var weighted = p.mul(over, z)
        var along = p.sum(weighted, [0])
        var slope = p.div(along, s)
        var share = p.scale(slope, Float32(-1) / Float32(m))
        var part = p.mul(off, share)
        back = part if back < 0 else p.add(back, part)
    r.give(x, over)
    if back >= 0:
        r.give(first, back)
    var words = String("the fitted data has a missing value, or a constant column, which is not divided by its deviation")
    if divided and not member_over(call):
        # (the class divides a column whose variance is 0 by 1: its scale is no deviation)
        member_refuse(r, words)
        return True
    # (a missing value is left out of its column's mean and deviation, which the counts above do not follow; the state does
    # not say that there was one, so the fit's own data is asked: one compare over it a recorded call)
    var gone = r.guard.compare(RULE_NE, first, first)
    r.refuse_if(gone, words)
    return True


def _regression(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, first: Int, n: Int, d: Int, m: Int) raises -> Bool:
    if call.truth("positive", False):
        return False
    var alpha = 0.0
    if call.name == "Ridge.predict":
        alpha = 1.0
        var at = call.at("alpha")
        if at >= 0:
            if call.values[at].kind != SCHEMA_VALUE_INT and call.values[at].kind != SCHEMA_VALUE_FLOAT:
                return False  # (a penalty a target)
            alpha = call.values[at].number
    if alpha <= 0.0 and m <= d:
        return False  # (more unknowns than the rows determine: the least-norm solution has another adjoint)
    var centred = call.truth("fit_intercept", True)
    var t = call.in_shapes[first + 1].d[1] if call.in_shapes[first + 1].ndim == 2 else 1
    var k = call.out_shape.d[1] if call.out_shape.ndim == 2 else 1
    if k != t:
        return False
    var weights = member_keep(r, call, state, String("coef_"), [t, d])
    var data = r.keep_input(first)
    var goal = r.keep_input(first + 1)
    var asked = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var dz = p.reshape(g, [n, t])
    var own = p.matmul(dz, weights)
    var targets = p.reshape(goal, [m, t])
    var points = data
    var query = asked
    if centred:
        var middle = _mean(p, data, m)
        var level = _mean(p, targets, m)
        points = p.sub(data, middle)
        targets = p.sub(targets, level)
        query = p.sub(asked, middle)
    var points_turned = p.transpose(points)
    var a = p.matmul(points_turned, points)
    if alpha > 0.0:
        var one = p.pattern(d, RULE_EQ)
        var ridge = p.scale(one, Float32(alpha))
        a = p.add(a, ridge)
    var query_turned = p.transpose(query)
    var right = p.matmul(query_turned, dz)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var l = p.call(String("linalg.solve"), [a, right], members, [d, t])
    var d_targets = p.matmul(points, l)
    var weights_turned = p.transpose(weights)
    var fitted = p.matmul(points, weights_turned)
    var left = p.sub(targets, fitted)
    var l_turned = p.transpose(l)
    var one_part = p.matmul(left, l_turned)
    var other_part = p.matmul(d_targets, weights)
    var d_points = p.sub(one_part, other_part)
    if centred:
        var total = p.sum(dz, [0])
        var share = p.scale(total, Float32(1) / Float32(m))
        var t_mean = _mean(p, d_targets, m)
        var t_shift = p.sub(share, t_mean)
        d_targets = p.add(d_targets, t_shift)
        var moved = p.matmul(share, weights)
        var x_mean = _mean(p, d_points, m)
        var x_shift = p.add(moved, x_mean)
        d_points = p.sub(d_points, x_shift)
    r.give(x, own)
    r.give(first, d_points)
    var target_dims = r.forward.shapes[first + 1].dims()
    var shaped = r.backward.reshape(d_targets, target_dims)
    r.give(first + 1, shaped)
    if alpha <= 0.0:
        # the columns' own dependence: a singular value of the centred data that is 0 beside the largest
        ref q = r.guard
        var guarded = first
        if centred:
            var middle = _mean(q, first, m)
            guarded = q.sub(first, middle)
        var values = q.call(String("linalg.svdvals"), [guarded], rule_mark(String("a"), 0), [d])
        var most = q.largest(values, [0])
        # (A holds the squares of these values, so it is singular to float32 at the root of its precision)
        var bound = q.scale(most, Float32(dsqrt64(1.1920928955078125e-07 * Float64(m))))
        var flag = q.compare(RULE_LT, values, bound)
        r.refuse_if(flag, String("the fitted data's columns are linearly dependent, where the least-squares solution is not ")
                    + "unique")
    return True


def _projection(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, first: Int, n: Int, d: Int, m: Int) raises -> Bool:
    if call.truth("whiten", False) or call.out_shape.ndim != 2:
        return False
    var solver = call.text("svd_solver", String("auto"))
    if solver == "randomized" or solver == "arpack":
        return False
    var c = call.out_shape.d[1]
    var v = member_keep(r, call, state, String("components_"), [c, d])
    var data = r.keep_input(first)
    var asked = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var middle = _mean(p, data, m)
    var points = p.sub(data, middle)
    var query = p.sub(asked, middle)
    var own = p.matmul(g, v)
    var g_turned = p.transpose(g)
    var dv = p.matmul(g_turned, query)
    var points_turned = p.transpose(points)
    var s = p.matmul(points_turned, points)
    var values = p.call(String("linalg.eigh"), [s], rule_mark(String("a"), 0), [d])
    var u = p.output(values, 1, [d, d])
    # component i is eigenvector d - 1 - i of the ascending order: the leading ones from the last back
    var order = p.pattern(d, RULE_EQ)
    var backwards = p.flip(order, [0])
    var leading = p.narrow(backwards, 0, 0, c)
    var w_line = p.reshape(values, [d, 1])
    var chosen = p.matmul(leading, w_line)
    var all = p.reshape(values, [1, d])
    var gaps = p.sub(chosen, all)
    var safe = p.add(gaps, leading)  # (1 at the component itself, whose term is 0)
    var turned = p.matmul(dv, u)
    var ones = p.number(leading, Float32(1))
    var others = p.sub(ones, leading)
    var kept = p.mul(turned, others)
    var h = p.div(kept, safe)
    var u_turned = p.transpose(u)
    var t = p.matmul(h, u_turned)
    var t_turned = p.transpose(t)
    var ds = p.matmul(t_turned, v)
    var ds_turned = p.transpose(ds)
    var both = p.add(ds, ds_turned)
    var d_points = p.matmul(points, both)
    var mean = _mean(p, d_points, m)
    var total = p.sum(g, [0])
    var moved = p.matmul(total, v)
    var share = p.scale(moved, Float32(1) / Float32(m))
    var shift = p.add(mean, share)
    var back = p.sub(d_points, shift)
    r.give(x, own)
    r.give(first, back)
    ref q = r.guard
    var q_middle = _mean(q, first, m)
    var q_points = q.sub(first, q_middle)
    var q_turned = q.transpose(q_points)
    var q_s = q.matmul(q_turned, q_points)
    var q_values = q.call(String("linalg.eigh"), [q_s], rule_mark(String("a"), 0), [d])
    var q_order = q.pattern(d, RULE_EQ)
    var q_back = q.flip(q_order, [0])
    var q_leading = q.narrow(q_back, 0, 0, c)
    var q_line = q.reshape(q_values, [d, 1])
    var q_chosen = q.matmul(q_leading, q_line)
    var q_all = q.reshape(q_values, [1, d])
    var q_gaps = q.sub(q_chosen, q_all)
    var apart = q.abs(q_gaps)
    var most = q.largest(q_all, [1])
    var bound = q.scale(most, Float32(1.1920929e-07) * Float32(max(m, d)))
    var near = q.compare(RULE_LT, apart, bound)
    var q_ones = q.number(q_leading, Float32(1))
    var q_others = q.sub(q_ones, q_leading)
    var flag = q.mul(near, q_others)
    r.refuse_if(flag, String("two of the fitted data's variances are equal to float32's precision, where a component is not ")
                + "determined")
    return True
