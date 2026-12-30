# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MixedGLM'S ESTIMATING EQUATIONS, STATED (lane w1120b, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c); the
frame is mixedmodels/rules_fit.mojo): the Laplace objective a MixedGLM fit minimises, as session operations of its
parameters z = (fe_params, theta_) and of the responses y, whose gradient in z (the deriver's) is the system the fit's
answer solves. The engine answers that system's Jacobian as `objective_hessian` and its value as `objective_gradient`,
in these same coordinates.

THE FUNCTION (mixedmodels/glmm.mojo THE MODEL). With L the lower-triangular factor theta_ holds row by row,
eta = X fe + Z L u (u the group's spherical effects, carried by each of its rows), and for each group

    h(u) = sum over its rows of -log p(y | eta) + u'u / 2        binomial: log(1 + e^eta) - y eta;  Poisson: e^eta - y eta
    g(u) = L'Z'(mu - y) + u,     H(u) = L'Z' W Z L + I           (W = diag v(mu))
    f = sum over the groups of 2 h(u^) + log|H(u^)|,             u^ the mode: g(u^) = 0

(the Poisson family's constant sum log y! moves with no parameter and is left out; y is whole numbers, and the
derivative in y is the one of this formula, which is smooth in y).

THE MODE AS A FUNCTION. u^ depends on z and on y, and the objective's derivatives pass through it. It is stated as TWO
Newton steps from the mode the fit found, u0 = -L'Z'(mu^ - y) with mu^ the fitted conditional means (the attribute
fittedvalues: g = 0 at the mode gives u^ by this formula, with no division), held as a number:

    u1 = u0 - H(u0)^-1 g(u0),      u2 = u1 - H(u1)^-1 g(u1)

At the mode g(u0) = 0, so u2 is u0 in value; a Newton iteration converges quadratically, so after two steps the map
agrees with the implicit function u^(z, y) in its first, second and third derivatives, which is every order the rule
takes (the gradient in z, then that gradient's derivative in y). No iteration of the fit's search is differentiated.

THE ANSWERS: fe_params and params (the fixed effects), theta_, cov_re (L L'), fittedvalues (the conditional means),
resid, random_effects (L u^, a row a group in the order of groups_), and predict (the fixed effects' mean).

NOT STATED, as in the engine's own derivatives: the clamp of the linear predictor inside the mean (+-30 binomial, 700
Poisson); a row there is read as if it were not clamped, and the frame's comparison with objective_gradient refuses a
fit where that matters.

CARE: bound once per node and set of shapes; the loops are over the q random effects (q^3 small operations a Newton
step). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, rule_pull
from mixedmodels.rules_fit_kit import (
    MixedMade, MixedRows, MIXED_BINOMIAL, mixed_back, mixed_by_group, mixed_factor, mixed_forward, mixed_logdet,
    mixed_mean, mixed_predicted, mixed_sum, mixed_variance,
)

#: what the statement reads of the state after the frame's own (design_, group_codes_), in this order
comptime GLMM_DESIGN_RE = 0
comptime GLMM_FE = 1
comptime GLMM_THETA = 2
comptime GLMM_HESSIAN = 3
comptime GLMM_SLOPE = 4
comptime GLMM_FITTED = 5


def glmm_reads(n: Int, p: Int, q: Int, mut names: List[String], mut dims: List[List[Int]]):
    """The attributes the statement reads, and their extents."""
    var t = (q * (q + 1)) // 2
    names.append(String("design_re_"))
    dims.append([n, q])
    names.append(String("fe_params"))
    dims.append([1, p])
    names.append(String("theta_"))
    dims.append([1, t])
    names.append(String("objective_hessian"))
    dims.append([p + t, p + t])
    names.append(String("objective_gradient"))
    dims.append([1, p + t])
    names.append(String("fittedvalues"))
    dims.append([n, 1])


def glmm_free(mut s: RuleStatement, others: List[Int], base: Int) raises -> Int:
    """z = (fe_params, theta_) as ONE value (1, p + q (q + 1) / 2): the value the derivatives are taken in."""
    return s.p.join([others[base + GLMM_FE], others[base + GLMM_THETA]], 1)


def _curvature(mut s: RuleStatement, rows: MixedRows, spread: List[Int], weight: Int) raises -> List[Int]:
    """The cells of H = L'Z' W Z L + I of each row's group (the lower triangle; -1 above), `weight` the rows' v(mu)."""
    var q = rows.q
    var one = s.p.full([1, 1], Float32(1))
    var cells = List[Int](length=q * q, fill=-1)
    for a in range(q):  # small-loop(the random effects)
        for b in range(a + 1):  # small-loop(the cells of a row up to its diagonal)
            var product = s.p.mul(spread[a], spread[b])
            var weighted = s.p.mul(product, weight)
            var summed = s.p.matmul(rows.same, weighted)
            cells[a * q + b] = s.p.add(summed, one) if a == b else summed
    return cells^


def _predictor(mut s: RuleStatement, base: Int, spread: List[Int], u: List[Int]) raises -> Int:
    """eta = X fe + Z L u, (n, 1)."""
    var eta = base
    for a in range(len(u)):  # small-loop(the random effects)
        eta = s.p.add(eta, s.p.mul(spread[a], u[a]))
    return eta


def glmm_stated(call: RuleCall, mut s: RuleStatement, rows: MixedRows, free: Int, others: List[Int], base: Int,
                which: String) raises -> MixedMade:
    """The statement (module note) at the parameters `free`; `which`: the method or attribute asked."""
    var made = MixedMade()
    var p = rows.p
    var q = rows.q
    var t = (q * (q + 1)) // 2
    var one = s.p.full([1, 1], Float32(1))
    var fe = s.p.narrow(free, 1, 0, p)
    var theta = s.p.narrow(free, 1, p, t)
    # L's cells from theta, row by row
    var lower = List[Int](length=q * q, fill=-1)
    for a in range(q):  # small-loop(the random effects)
        for b in range(a + 1):  # small-loop(the cells of a row up to its diagonal)
            lower[a * q + b] = s.p.narrow(free, 1, p + (a * (a + 1)) // 2 + b, 1)
    var spread = List[Int]()  # the columns of Z L
    for c in range(q):  # small-loop(the random effects)
        var column = -1
        for a in range(c, q):  # small-loop(the rows of L at or below c)
            var z_a = s.p.narrow(rows.z, 1, a, 1)
            var term = s.p.mul(z_a, lower[a * q + c])
            column = term if column < 0 else s.p.add(column, term)
        spread.append(column)
    var slopes = s.p.transpose(fe)
    var fixed = s.p.matmul(rows.x, slopes)                 # X fe, (n, 1)
    # the mode the fit found, each row its group's, a number: u0 = -L'Z'(mu^ - y)
    var fitted = s.p.reshape(others[base + GLMM_FITTED], [rows.n, 1])
    var miss = s.p.sub(fitted, rows.y)
    var u = List[Int]()
    for a in range(q):  # small-loop(the random effects)
        var product = s.p.mul(spread[a], miss)
        var summed = s.p.matmul(rows.same, product)
        u.append(s.hold(s.p.scale(summed, Float32(-1))))
    # two Newton steps of the mode's own equation (module note THE MODE AS A FUNCTION)
    for _ in range(2):  # small-loop(the two steps)
        var at = _predictor(s, fixed, spread, u)
        var mean = mixed_mean(s, at, rows.family)
        var curve = mixed_variance(s, mean, rows.family)
        var off = s.p.sub(mean, rows.y)
        var slope = List[Int]()
        for a in range(q):  # small-loop(the random effects)
            var product = s.p.mul(spread[a], off)
            var summed = s.p.matmul(rows.same, product)
            slope.append(s.p.add(summed, u[a]))
        var cells = _curvature(s, rows, spread, curve)
        var root = mixed_factor(s, cells, q)
        var half = mixed_forward(s, root, slope, q)
        var step = mixed_back(s, root, half, q)
        for a in range(q):  # small-loop(the random effects)
            u[a] = s.p.sub(u[a], step[a])
    var eta = _predictor(s, fixed, spread, u)
    var mu = mixed_mean(s, eta, rows.family)
    var weight = mixed_variance(s, mu, rows.family)
    # -log p of each row, without what no parameter moves
    var negll = -1
    var told = s.p.mul(rows.y, eta)
    if rows.family == MIXED_BINOMIAL:
        var grown = s.exp(eta)
        var under = s.p.add(s.p.number(grown, Float32(1)), grown)
        negll = s.p.sub(s.log(under), told)
    else:
        negll = s.p.sub(mu, told)
    var last_cells = _curvature(s, rows, spread, weight)
    var factor = mixed_factor(s, last_cells, q)
    var logdet = mixed_logdet(s, factor, q)                # log|H| of the row's group
    var squares = -1
    for a in range(q):  # small-loop(the random effects)
        var square = s.p.mul(u[a], u[a])
        squares = square if squares < 0 else s.p.add(squares, square)
    var share = s.p.div(one, rows.sizes)                   # (each group once: its rows carry one number)
    var by_group = s.p.mul(s.p.add(squares, logdet), share)
    var value = s.p.add(s.p.scale(mixed_sum(s, negll), Float32(2)), mixed_sum(s, by_group))
    var by_fit: List[Int] = [free]
    var gradient = rule_pull(s, value, one, by_fit)[0]
    if gradient < 0:
        return made^
    made.score = gradient
    made.system = others[base + GLMM_HESSIAN]
    made.told = others[base + GLMM_SLOPE]
    made.unit = s.p.full([1, 1], Float32(2))               # (the objective is minus TWICE a log-likelihood)
    if which == "fe_params" or which == "params":
        made.answer = fe
    elif which == "theta_":
        made.answer = theta
    elif which == "cov_re":
        var entries = List[Int]()
        for a in range(q):  # small-loop(the random effects)
            for b in range(q):  # small-loop(as above)
                var cell = -1
                for c in range(min(a, b) + 1):  # small-loop(the columns both rows of L hold)
                    var term = s.p.mul(lower[a * q + c], lower[b * q + c])
                    cell = term if cell < 0 else s.p.add(cell, term)
                entries.append(cell)
        made.answer = s.p.join(entries, 1)
    elif which == "fittedvalues":
        made.answer = mu
    elif which == "resid":
        made.answer = s.p.sub(rows.y, mu)
    elif which == "random_effects":
        var effects = List[Int]()
        for a in range(q):  # small-loop(the random effects)
            var b_a = -1
            for c in range(a + 1):  # small-loop(the cells of L's row)
                var term = s.p.mul(lower[a * q + c], u[c])
                b_a = term if b_a < 0 else s.p.add(b_a, term)
            effects.append(b_a)
        made.answer = mixed_by_group(s, rows, effects, call.out_shape.count() // q)
    elif which == "predict":
        made.answer = mixed_predicted(call, s, rows, fe, rows.x)
    return made^
