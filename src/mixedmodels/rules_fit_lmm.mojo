# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MixedLM'S ESTIMATING EQUATIONS, STATED (lane w1120b, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c); the
frame is mixedmodels/rules_fit.mojo): the profiled log-likelihood a MixedLM fit maximises, as session operations of its
packed parameters and of the responses y, whose gradient in the parameters (the deriver's) is the system the fit's
answer solves. The parameters are statsmodels' packed ones, the attribute `params`: the fixed effects fe (p), then the
lower triangle of Psi = cov_re / scale row by row; the engine answers the inverse of minus the Hessian of this same
function in these same coordinates as `cov_params_default` (mixedmodels/lmm_words.mojo, the note above `lmm_re_count`:
H_ff = -fac X'V^-1X / rss), so the rule needs no second derivative of its own in the parameters.

THE FUNCTION (mixedmodels/lmm.mojo THE PROFILED OBJECTIVE, with the fixed effects left free, as statsmodels' own
likelihood is written; the scale is profiled out). With r = y - X fe, Psi = L L' (L its Cholesky factor, written cell
by cell from Psi's cells), and for each group M = I + L'Z'Z L = C C', w = C^-1 L'Z'r:

    log|V| = 2 sum log diag C,        r'V^-1 r = r'r - w'w                     (V = I + Z Psi Z', Woodbury)
    rss = sum over the groups of r'V^-1 r
    ML:    l = -1/2 [ sum log|V| + n log rss ]
    REML:  l = -1/2 [ sum log|V| + log|X'V^-1X| + (n - p) log rss ],   X'V^-1X = X'X - sum W'W,  W = C^-1 L'Z'X

up to a constant. dl / d(fe, Psi) = 0 at the fit; which of the two the fit maximised is its own record (spec_codes_).
A Psi that is singular (a variance of 0: the estimate lies on the edge of its domain, where the fitted numbers have no
derivative on both sides) has no Cholesky factor: the root of 0 has no slope, and the guard refuses it in words.

THE ANSWERS: fe_params, params, scale (rss / n, or rss / (n - p) for REML), cov_re (scale Psi), fittedvalues (X fe + Z b,
b = L C^-T w the group's predicted effects), resid, random_effects (b, a row a group in the order of groups_), and
predict (the fixed effects' mean).

THE ENGINE'S STATIONARITY NUMBER (`objective_gradient`, in the fit's own coordinates theta_): refused where the fitted
objective would still change by more than a thousandth of a unit an observation along a step of the size of its
coordinates (|theta| + 1), beside the frame's own measure of the stated function.

CARE: bound once per node and set of shapes; the loops are over the q random effects and the p columns, q^3 + q^2 p +
p^3 small operations. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GT, RULE_NE
from autograd.function_rule_state import RuleStatement, rule_pull
from mixedmodels.rules_fit_kit import (
    MixedMade, MixedRows, mixed_back, mixed_by_group, mixed_factor, mixed_forward, mixed_inverse, mixed_logdet,
    mixed_predicted, mixed_sum,
)

#: what the statement reads of the state after the frame's own (design_, group_codes_), in this order
comptime LMM_DESIGN_RE = 0
comptime LMM_PARAMS = 1
comptime LMM_COV = 2
comptime LMM_SLOPE = 3
comptime LMM_THETA = 4

#: the engine's own gradient may leave the fitted objective this much to change, an observation (module note)
comptime _SLACK = Float32(1.0e-3)


def lmm_reads(n: Int, p: Int, q: Int, mut names: List[String], mut dims: List[List[Int]]):
    """The attributes the statement reads, and their extents."""
    var t = (q * (q + 1)) // 2
    names.append(String("design_re_"))
    dims.append([n, q])
    names.append(String("params"))
    dims.append([1, p + t])
    names.append(String("cov_params_default"))
    dims.append([p + t, p + t])
    names.append(String("objective_gradient"))
    dims.append([1, t])
    names.append(String("theta_"))
    dims.append([1, t])


def lmm_free(mut s: RuleStatement, others: List[Int], base: Int) raises -> Int:
    """The packed parameters (1, p + q (q + 1) / 2): the value the derivatives are taken in."""
    return others[base + LMM_PARAMS]


def lmm_stated(call: RuleCall, mut s: RuleStatement, rows: MixedRows, free: Int, others: List[Int], base: Int,
               which: String) raises -> MixedMade:
    """The statement (module note) at the packed parameters `free`; `which`: the method or attribute asked."""
    var made = MixedMade()
    var n = rows.n
    var p = rows.p
    var q = rows.q
    var t = (q * (q + 1)) // 2
    var k = p + t
    var one = s.p.full([1, 1], Float32(1))
    var fe = s.p.narrow(free, 1, 0, p)
    # Psi's cells from its lower triangle, and its factor L
    var psi = List[Int](length=q * q, fill=-1)
    for a in range(q):  # small-loop(the random effects)
        for b in range(a + 1):  # small-loop(the cells of a row up to its diagonal)
            var cell = s.p.narrow(free, 1, p + (a * (a + 1)) // 2 + b, 1)
            psi[a * q + b] = cell
            psi[b * q + a] = cell
    var lower = mixed_factor(s, psi, q)
    # the columns of Z L: column c is the sum over a >= c of z_a L_ac
    var spread = List[Int]()
    for c in range(q):  # small-loop(the random effects)
        var column = -1
        for a in range(c, q):  # small-loop(the rows of L at or below c)
            var z_a = s.p.narrow(rows.z, 1, a, 1)
            var term = s.p.mul(z_a, lower[a * q + c])
            column = term if column < 0 else s.p.add(column, term)
        spread.append(column)
    var slopes = s.p.transpose(fe)
    var mean = s.p.matmul(rows.x, slopes)
    var resid = s.p.sub(rows.y, mean)                      # r, (n, 1)
    # each row's group: M = I + L'Z'Z L and its factor C; w = C^-1 L'Z'r
    var cells = List[Int](length=q * q, fill=-1)
    for a in range(q):  # small-loop(the random effects)
        for b in range(a + 1):  # small-loop(as above)
            var product = s.p.mul(spread[a], spread[b])
            var summed = s.p.matmul(rows.same, product)
            cells[a * q + b] = s.p.add(summed, one) if a == b else summed
    var factor = mixed_factor(s, cells, q)
    var right = List[Int]()
    for a in range(q):  # small-loop(the random effects)
        var product = s.p.mul(spread[a], resid)
        right.append(s.p.matmul(rows.same, product))
    var w = mixed_forward(s, factor, right, q)
    var own_square = s.p.mul(resid, resid)
    var quad = s.p.matmul(rows.same, own_square)           # r'r of the group, less w'w below
    for a in range(q):  # small-loop(the random effects)
        var square = s.p.mul(w[a], w[a])
        quad = s.p.sub(quad, square)
    var logdet = mixed_logdet(s, factor, q)                # log|V| of the group
    var share = s.p.div(one, rows.sizes)                   # (each group once: its rows carry one number)
    var rss = mixed_sum(s, s.p.mul(quad, share))
    var logs = mixed_sum(s, s.p.mul(logdet, share))
    var freedom = n - p if rows.reml else n
    var value = s.p.add(logs, s.p.scale(s.log(rss), Float32(freedom)))
    if rows.reml:
        # log|X'V^-1X|, X'V^-1X = X'X - sum over the groups of W'W, W = C^-1 L'Z'X, a column of X at a time
        var by_column = List[List[Int]]()
        var columns = List[Int]()
        for c in range(p):  # small-loop(the fixed effects)
            var x_c = s.p.narrow(rows.x, 1, c, 1)
            columns.append(x_c)
            var sides = List[Int]()
            for a in range(q):  # small-loop(the random effects)
                var product = s.p.mul(spread[a], x_c)
                sides.append(s.p.matmul(rows.same, product))
            by_column.append(mixed_forward(s, factor, sides, q))
        var information = List[Int](length=p * p, fill=-1)
        for c in range(p):  # small-loop(the fixed effects)
            for d in range(c + 1):  # small-loop(the cells of a row up to its diagonal)
                var plain = mixed_sum(s, s.p.mul(columns[c], columns[d]))
                var taken = -1
                for a in range(q):  # small-loop(the random effects)
                    var product = s.p.mul(by_column[c][a], by_column[d][a])
                    taken = product if taken < 0 else s.p.add(taken, product)
                var less = mixed_sum(s, s.p.mul(taken, share))
                information[c * p + d] = s.p.sub(plain, less)
        var x_factor = mixed_factor(s, information, p)
        value = s.p.add(value, mixed_logdet(s, x_factor, p))
    var loglike = s.p.scale(value, Float32(-0.5))
    var by_fit: List[Int] = [free]
    var slope = rule_pull(s, loglike, one, by_fit)[0]
    if slope < 0:
        return made^
    made.score = slope
    # the engine's cov_params_default is the inverse of minus the Hessian of this function: the system is minus its inverse
    var covariance = others[base + LMM_COV]
    var inverse = mixed_inverse(s, covariance, k, String("the covariance of the fitted parameters (cov_params_default) "
                                                         + "is singular or not finite"))
    made.system = s.p.scale(inverse, Float32(-1))
    made.unit = one
    if s.side == 1:
        # the engine's own stationarity number, in its own coordinates (module note)
        var told = others[base + LMM_SLOPE]
        var theta = others[base + LMM_THETA]
        var size = s.p.add(s.p.abs(theta), s.p.number(theta, Float32(1)))
        var left = mixed_sum(s, s.p.mul(s.p.abs(told), size))
        var limit = s.p.full([1, 1], _SLACK * Float32(n))
        var far = s.p.compare(RULE_GT, left, limit)
        var itself = s.p.sub(told, told)
        var lost = s.p.compare(RULE_NE, itself, s.p.number(itself, Float32(0)))
        s.refuse(s.p.add(far, s.p.reshape(s.p.worst(lost), [1, 1])),
                 String("the fit's own objective_gradient says it stopped away from a stationary point"))
    if which == "fe_params":
        made.answer = fe
    elif which == "params":
        made.answer = free
    elif which == "predict":
        made.answer = mixed_predicted(call, s, rows, fe, rows.x)
    else:
        var scale = s.p.scale(rss, Float32(1.0 / Float64(freedom)))
        if which == "scale":
            made.answer = scale
        elif which == "cov_re":
            var entries = List[Int]()
            for a in range(q):  # small-loop(the random effects)
                for b in range(q):  # small-loop(as above)
                    entries.append(psi[a * q + b])
            made.answer = s.p.mul(s.p.join(entries, 1), scale)
        elif which == "fittedvalues" or which == "resid" or which == "random_effects":
            # the group's predicted effects b = L u, u = C^-T w (mixedmodels/lmm.mojo AFTER THE FIT)
            var u = mixed_back(s, factor, w, q)
            if which == "random_effects":
                var effects = List[Int]()
                for a in range(q):  # small-loop(the random effects)
                    var b_a = -1
                    for c in range(a + 1):  # small-loop(the cells of L's row)
                        var term = s.p.mul(lower[a * q + c], u[c])
                        b_a = term if b_a < 0 else s.p.add(b_a, term)
                    effects.append(b_a)
                made.answer = mixed_by_group(s, rows, effects, call.out_shape.count() // q)
            else:
                var fitted = mean
                for c in range(q):  # small-loop(the random effects)
                    fitted = s.p.add(fitted, s.p.mul(spread[c], u[c]))
                made.answer = fitted if which == "fittedvalues" else s.p.sub(rows.y, fitted)
    return made^
