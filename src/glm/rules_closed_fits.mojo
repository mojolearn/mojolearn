# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT THROUGH A FIT WITH A CLOSED SOLUTION (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the
linear models and the scaler since lane w1110e, answered by x_linear/rule_rows_models.mojo): a method of a state that was fitted, in
the same graph, on tensors that require a gradient. The node has the fit's own X and y as further inputs (autograd/ops_api.mojo
`_member_graph`), and the rule gives each its part: the fitted numbers are the solution of a closed problem, whose adjoint is written
here with the library's own factorization as a node (linalg.solve), and no solver's iterations are replayed. (PCA's is
decomposition/rules_components.mojo's.)

With F, Y the training data (m rows), f its mean, Fc = F - f, and G the gradient of the answer:

  StandardScaler.transform     Z = (X - f) / s, s^2 = mean Fc^2.
                               df = -sum G / s, ds = -sum G Z / s;  dF = df / m + ds Fc / (m s)
  LinearRegression, Ridge      W^T = A^-1 Fc^T Yc, A = Fc^T Fc + alpha I;  answer (X - f) W^T + y
    .predict                   dW^T = (X - f)^T G, L = A^-1 dW^T;  dYc = Fc L,  dFc = (Yc - Fc W^T) L^T - Fc L W;
                               then the means: dF = dFc - mean dFc - sum G W / m, dY = dYc - mean dYc + sum G / m
  their coef_, intercept_      of several targets (one: glm/rules_implicit_fit.mojo): the same with dW^T = G^T and no sum of G; the
                               prediction at a row of zeros
  StandardScaler.mean_, var_,  dF = G / m, 2 Fc G / m, Fc G / (m s)
    .scale_

REFUSED, by name, before a gradient is written: a partial_fit, a positive or a warm fit, a penalty a target (weights and fits by
iterations: glm/rules_implicit_fit.mojo). GUARDS, on the numbers: a constant column or a missing value of a scaler's data, an A that
is singular to float32.

CARE: once per node, output and set of shapes. The backward solves one d x d system. The guard of the least-squares fit without a
penalty (the singular values of the training rows) is computed at each recorded call through a fit: a regression keeps no singular
values. State: none. Unsafe memory operations: none."""
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number the guard compares with
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_LT, RULE_NE
from autograd.member_rule_kit import member_keep, member_over, member_refuse
from autograd.rule_door import RULE_FIT_X, RULE_FIT_XY


comptime _SCALER_WORDS = "the fitted data has a missing value, or a constant column, which is not divided by its deviation"


def closed_fit_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, given: Int) raises -> Bool:
    """The rule of the call's method through its state's fit; False: none (module note). Inputs: the state, X, then the
    fit's X and, for a regression, its y. `given`: what the state was fitted on (autograd/rule_door.mojo RULE_FIT_*)."""
    if x < 0:
        return _attribute(call, r, state, given)
    var first = len(call.in_shapes) - (2 if given == RULE_FIT_XY else 1)
    if first != 2 or call.in_ids[first] or call.in_shapes[first].ndim != 2:
        return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var m = call.in_shapes[first].d[0]
    if given == RULE_FIT_X and call.name == "StandardScaler.transform":
        return _scaler(call, r, x, state, first, d, m)
    if given == RULE_FIT_XY and (call.name == "Ridge.predict" or call.name == "LinearRegression.predict"):
        return not call.in_ids[first + 1] and _regression(call, r, x, state, first, n, d, m)
    return False


def closed_fit_attribute(call: RuleCall, given: Int) -> Bool:
    """Whether the node is the coefficients or the intercept of a least-squares fit of several targets: this module's, and not the
    implicit fits', whose system has one target."""
    if given != RULE_FIT_XY or not (call.name.startswith("Ridge.") or call.name.startswith("LinearRegression.")):
        return False
    if not (call.name.endswith(".coef_") or call.name.endswith(".intercept_")):
        return False
    ref goal = call.in_shapes[len(call.in_shapes) - 1]
    return goal.ndim == 2 and goal.d[1] > 1


def _attribute(call: RuleCall, mut r: RuleBuild, state: Int, given: Int) raises -> Bool:
    """The rule of a fitted attribute, whose inputs are the state and what it was fitted on (lane w1432). It is what the second
    derivative of a method through the fit goes through, the method's rule having kept the attribute."""
    var first = 1
    if state < 0 or len(call.in_shapes) != (3 if given == RULE_FIT_XY else 2) or call.in_ids[first] or call.in_shapes[first].ndim != 2:
        return False
    var m = call.in_shapes[first].d[0]
    var d = call.in_shapes[first].d[1]
    if given == RULE_FIT_X and call.name.startswith("StandardScaler."):
        return _scaler_attribute(call, r, first, d, m)
    if not closed_fit_attribute(call, given) or call.in_ids[first + 1]:
        return False
    return _regression(call, r, -1, state, first, 1, d, m)


def _scaler_attribute(call: RuleCall, mut r: RuleBuild, first: Int, d: Int, m: Int) raises -> Bool:
    """mean_, var_ and scale_ with the gradient g of one of them: dF = g / m, 2 Fc g / m or Fc g / (m s)."""
    if call.out_shape.count() != d:
        return False
    var of_mean = call.name.endswith(".mean_")
    var of_scale = call.name.endswith(".scale_")
    if of_scale and not call.truth("with_std", True):
        return False
    var data = -1
    var answer = -1
    if not of_mean:
        data = r.keep_input(first)
        if of_scale:
            answer = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var line = p.reshape(g, [1, d])
    var back = -1
    if of_mean:
        var each = p.scale(line, Float32(1) / Float32(m))
        var ones = p.full([m, 1], Float32(1))
        back = p.mul(ones, each)
    else:
        if of_scale:
            var s = p.reshape(answer, [1, d])
            line = p.div(line, s)
        var share = p.scale(line, Float32(1 if of_scale else 2) / Float32(m))
        var middle = _mean(p, data, m)
        var off = p.sub(data, middle)
        back = p.mul(off, share)
    r.give(first, back)
    if of_scale and not member_over(call):
        member_refuse(r, String(_SCALER_WORDS))
        return True
    var gone = r.guard.compare(RULE_NE, first, first)
    r.refuse_if(gone, String(_SCALER_WORDS))
    return True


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
    var words = String(_SCALER_WORDS)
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
    """The predictions at X, or (x < 0) the intercept, which is the prediction at the row of zeros (n = 1), or the coefficients, whose
    gradient is dW itself and which move with no mean."""
    if call.truth("positive", False):
        return False
    var of_coef = call.name.endswith(".coef_")
    var alpha = 0.0
    if call.name.startswith("Ridge."):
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
    if x < 0 and call.out_shape.count() != (t * d if of_coef else t) or x < 0 and not of_coef and not centred:
        return False
    if x >= 0 and k != t:
        return False
    var weights = r.keep_answer() if of_coef else member_keep(r, call, state, String("coef_"), [t, d])
    var data = r.keep_input(first)
    var goal = r.keep_input(first + 1)
    var asked = -1
    if x >= 0:
        asked = r.keep_input(x)
    var g = r.gradient()
    var own = -1
    ref p = r.backward
    var dz = -1
    if of_coef:
        weights = p.reshape(weights, [t, d])
    else:
        dz = p.reshape(g, [n, t])
    if x >= 0:
        own = p.matmul(dz, weights)
    var targets = p.reshape(goal, [m, t])
    var points = data
    var query = asked
    if centred:
        var middle = _mean(p, data, m)
        var level = _mean(p, targets, m)
        points = p.sub(data, middle)
        targets = p.sub(targets, level)
        if x >= 0:
            query = p.sub(asked, middle)
        elif not of_coef:
            query = p.scale(middle, Float32(-1))
    var points_turned = p.transpose(points)
    var a = p.matmul(points_turned, points)
    if alpha > 0.0:
        var one = p.pattern(d, RULE_EQ)
        var ridge = p.scale(one, Float32(alpha))
        a = p.add(a, ridge)
    var right = -1  # dW^T, (d, t)
    if of_coef:
        var by_target = p.reshape(g, [t, d])
        right = p.transpose(by_target)
    else:
        var query_turned = p.transpose(query)
        right = p.matmul(query_turned, dz)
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
    if centred and not of_coef:  # (the coefficients': each column of dFc and dYc sums to 0 as it is)
        var total = p.sum(dz, [0])
        var share = p.scale(total, Float32(1) / Float32(m))
        var t_mean = _mean(p, d_targets, m)
        var t_shift = p.sub(share, t_mean)
        d_targets = p.add(d_targets, t_shift)
        var moved = p.matmul(share, weights)
        var x_mean = _mean(p, d_points, m)
        var x_shift = p.add(moved, x_mean)
        d_points = p.sub(d_points, x_shift)
    if x >= 0:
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
