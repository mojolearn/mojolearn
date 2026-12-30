# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GEE'S ESTIMATING EQUATIONS, STATED (lane w1120b, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c); the
frame is mixedmodels/rules_fit.mojo): the system a GEE fit's answer z = (params beta, dep_params alpha) solves, as
session operations of z and of the responses y, so that the deriver gives (dF / dy)' lambda. The equations are the
fit's own, read in mixedmodels/gee.mojo (THE ALGEBRA, THE DEPENDENCE PARAMETER) and mixedmodels/gee_joint_words.mojo
(THE SYSTEM), whose Jacobian dF / dz the engine answers as `score_jacobian`:

    mu = g^-1(X beta),  s = sqrt(v(mu)),  r = (y - mu) / s (the Pearson residuals),  X~ = s X (the scaled rows)
    F_k = U_k = sum_i X~_i' R_i(alpha)^-1 r_i                                      k < p
    F_p = alpha - h(beta; y)                 (alpha - its own fitted number where the engine says it is held)

  R^-1 r    independence: r.  Exchangeable: (r - c Sr) / (1 - alpha), c = alpha / (1 - alpha + m alpha), Sr the sum of r
            over the row's group of m rows.  AR(1), over a group's rows in their order: (d r - alpha (r_before +
            r_after)) / (1 - alpha^2), d = 1 at a group's two ends and 1 + alpha^2 between; a group of one row: r.
  h         exchangeable: (P / phi) / (pairs - ddof), phi = SS / (n - ddof), SS = sum r^2, P = sum over the groups of
            (Sr^2 - ss) / 2, pairs = sum m (m - 1) / 2.  AR(1): L1 / L0 over the groups of two rows or more, L1 = sum of
            (sum of r_before r) / (m - 1), L0 = sum of ss / m.
  held      `dep_params_held` is the engine's exact record: 0, alpha is the estimate inside its bounds, and the last
            equation is alpha - h; any other code (on a clamp, the estimator's own guard, not estimated), alpha does
            not move with the data, and the equation is alpha - alpha.

  THE UNIT  the frame is given the coefficients' equations over minus the scale, -U / phi, with the first p rows of the
            Jacobian over the same number (the engine's scale, a number no gradient passes): the same solutions and the
            same derivative of them (F and J scaled by one matrix D on the left: (D J)^-1 D = J^-1). U is in the square
            of the responses' unit over the coefficients' and alpha - h has none, so only this way is the guard's
            decrement one number whatever the responses are measured in, and with the sign each part of it is a positive
            one (U'B^-1 U / phi and (alpha - h)^2) and none hides another.

THE ANSWERS: params, dep_params, fittedvalues (the means), resid (y - mean), scale (the Pearson estimate SS / (n - ddof)
for the Gaussian family; 1, which no data moves, for the others), and predict.

WHAT THE FRAME REFUSED BEFORE THIS IS REACHED (the fit's own record, the attribute spec_codes_): weights, a constraint,
a Nested correlation, a stated scale, a time, an offset, an exposure. The rows of a group are therefore in the caller's
order, which is the order the fit takes them in (mixedmodels/common.mojo THE ORDER).

CARE: bound once per node and set of shapes; the loops are none (every sum is one matrix product). The (n, n) values
(`same`, and for AR(1) which row follows which) are why the frame caps the rows. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT
from autograd.function_rule_state import RuleStatement
from mixedmodels.rules_fit_kit import (
    MixedMade, MixedRows, MIXED_AR1, MIXED_EXCHANGEABLE, MIXED_GAUSSIAN, mixed_mean, mixed_predicted, mixed_spread,
    mixed_sum,
)

#: what the statement reads of the state after the frame's own (design_, group_codes_), in this order
comptime GEE_PARAMS = 0
comptime GEE_DEP = 1
comptime GEE_JACOBIAN = 2
comptime GEE_RESIDUAL = 3
comptime GEE_HELD = 4
comptime GEE_SCALE = 5


def gee_reads(p: Int, mut names: List[String], mut dims: List[List[Int]]):
    """The attributes the statement reads, and their extents."""
    names.append(String("params"))
    dims.append([1, p])
    names.append(String("dep_params"))
    dims.append([1, 1])
    names.append(String("score_jacobian"))
    dims.append([p + 1, p + 1])
    names.append(String("score_residual"))
    dims.append([1, p + 1])
    names.append(String("dep_params_held"))
    dims.append([1, 1])
    names.append(String("scale"))
    dims.append([1, 1])


def gee_free(mut s: RuleStatement, others: List[Int], base: Int) raises -> Int:
    """z = (params, dep_params) as ONE value (1, p + 1): the value the derivatives are taken in."""
    return s.p.join([others[base + GEE_PARAMS], others[base + GEE_DEP]], 1)


def _positive(mut s: RuleStatement, v: Int) raises -> Int:
    """`v` (1, 1) where it is above 0, else 1: a denominator of the dependence estimator, which the engine's own guard
    leaves unused where it is not positive (the held code says so, and the equation is then alpha - alpha)."""
    var none = s.p.number(v, Float32(0))
    var one = s.p.number(v, Float32(1))
    var above = s.p.compare(RULE_GT, v, none)
    return s.p.pick(above, v, one)


def _follows(mut s: RuleStatement, rows: MixedRows) raises -> Int:
    """(n, n): 1.0 at (i, j) where row j is the next row of row i's group, in the rows' own order. A row's place in its
    group is the count of the group's rows up to it; j follows i where they are of one group and j's place is i's + 1."""
    var n = rows.n
    var upto = s.p.pattern(n, RULE_GE)  # (the rows at or before each row)
    var before = s.p.mul(rows.same, upto)
    var place = s.p.sum(before, [1])                       # (n, 1)
    var one = s.p.number(place, Float32(1))
    var next = s.p.add(place, one)
    var across = s.p.transpose(place)                      # (1, n)
    var after = s.p.compare(RULE_EQ, across, next)         # (n, n)
    return s.p.mul(rows.same, after)


def gee_stated(call: RuleCall, mut s: RuleStatement, rows: MixedRows, free: Int, others: List[Int], base: Int,
               which: String) raises -> MixedMade:
    """The statement (module note) at the fitted numbers `free` (1, p + 1); `which`: the method or attribute asked."""
    var made = MixedMade()
    var n = rows.n
    var p = rows.p
    var beta = s.p.narrow(free, 1, 0, p)
    var alpha = s.p.narrow(free, 1, p, 1)
    var slopes = s.p.transpose(beta)
    var eta = s.p.matmul(rows.x, slopes)                   # (n, 1)
    var mu = mixed_mean(s, eta, rows.family)
    var spread = mixed_spread(s, mu, rows.family)
    var off = s.p.sub(rows.y, mu)
    var resid = off if spread < 0 else s.p.div(off, spread)
    var scaled = rows.x if spread < 0 else s.p.mul(rows.x, spread)
    var one = s.p.full([1, 1], Float32(1))
    var ones = s.p.full([n, 1], Float32(1))
    var weighted = resid
    var estimate = -1
    if rows.cov == MIXED_EXCHANGEABLE:
        var lower = s.p.sub(one, alpha)                    # 1 - alpha
        var sums = s.p.matmul(rows.same, resid)            # Sr of each row's group
        var grown = s.p.mul(rows.sizes, alpha)
        var wide = s.p.add(lower, grown)                   # 1 - alpha + m alpha
        var share = s.p.div(alpha, wide)                   # c
        var taken = s.p.mul(share, sums)
        var left = s.p.sub(resid, taken)
        weighted = s.p.div(left, lower)
        # the estimator h (mixedmodels/gee_words.mojo `gee_resid_body_w`, `gee_alpha_w`)
        var squares = mixed_sum(s, s.p.mul(resid, resid))  # SS
        var cross = mixed_sum(s, s.p.mul(resid, sums))     # sum over the groups of Sr^2
        var apart = s.p.sub(cross, squares)
        var products = s.p.scale(apart, Float32(0.5))      # P
        var less = s.p.sub(rows.sizes, ones)
        var pairs = s.p.scale(mixed_sum(s, less), Float32(0.5))
        var phi = s.p.scale(squares, Float32(1.0 / Float64(n - rows.ddof)))
        var freedom = s.p.full([1, 1], Float32(rows.ddof))
        var denominator = s.p.sub(pairs, freedom)
        var over_phi = s.p.div(products, _positive(s, phi))
        estimate = s.p.div(over_phi, _positive(s, denominator))
    elif rows.cov == MIXED_AR1:
        var square = s.p.mul(alpha, alpha)
        var lower = s.p.sub(one, square)                   # 1 - alpha^2
        var after = _follows(s, rows)
        var turned = s.p.transpose(after)
        var next = s.p.matmul(after, resid)                # the residual of the row after (0 for a group's last)
        var prev = s.p.matmul(turned, resid)
        var has_next = s.p.matmul(after, ones)
        var has_prev = s.p.matmul(turned, ones)
        var inside = s.p.mul(has_next, has_prev)           # 1 at a row with one on each side
        var more = s.p.mul(inside, square)
        var diagonal = s.p.add(one, more)                  # 1 at the ends, 1 + alpha^2 between
        var own = s.p.mul(diagonal, resid)
        var beside = s.p.add(next, prev)
        var taken = s.p.mul(alpha, beside)
        var banded = s.p.sub(own, taken)
        var alone = s.p.compare(RULE_EQ, rows.sizes, ones)  # a group of one row: R^-1 = 1
        var across = s.p.div(banded, lower)
        weighted = s.p.pick(alone, resid, across)
        # the estimator h: the groups' lag-1 means over their lag-0 means, the groups of two rows or more
        var many = s.p.sub(ones, alone)
        var less = s.p.sub(rows.sizes, ones)
        var steps = s.p.pick(alone, ones, less)            # m - 1 (1 where the group is one row: it adds nothing)
        var pair = s.p.mul(resid, next)
        var lagged = s.p.div(s.p.mul(many, pair), steps)
        var own_square = s.p.mul(resid, resid)
        var level = s.p.div(s.p.mul(many, own_square), rows.sizes)
        var lag1 = mixed_sum(s, lagged)
        var lag0 = mixed_sum(s, level)
        estimate = s.p.div(lag1, _positive(s, lag0))
    var row = s.p.transpose(weighted)                      # (1, n)
    var score = s.p.matmul(row, scaled)                    # U, (1, p)
    var last = -1
    var still = s.hold(alpha)
    if estimate >= 0:
        # the engine's exact record of whether alpha is the estimate (0) or does not move (any other code)
        var held = others[base + GEE_HELD]
        var none = s.p.number(held, Float32(0))
        var moving = s.p.compare(RULE_EQ, held, none)
        var value = s.p.pick(moving, estimate, still)
        last = s.p.sub(alpha, value)
    else:
        last = s.p.sub(alpha, still)                       # independence: dep_params is 0, and stays
    # THE UNIT (module note): the coefficients' equations over minus the scale, in F, in J's rows and in the engine's F alike
    var negative = s.p.full([1, p], Float32(-1))
    var over_scale = s.p.div(negative, others[base + GEE_SCALE])
    var measure = s.p.join([over_scale, one], 1)           # (1, p + 1)
    var by_row = s.p.transpose(measure)
    var joined = s.p.join([score, last], 1)
    made.score = s.p.mul(joined, measure)
    made.system = s.p.mul(others[base + GEE_JACOBIAN], by_row)
    made.told = s.p.mul(others[base + GEE_RESIDUAL], measure)
    made.unit = one
    if which == "params":
        made.answer = beta
    elif which == "dep_params":
        made.answer = alpha
    elif which == "fittedvalues":
        made.answer = mu
    elif which == "resid":
        made.answer = off
    elif which == "scale":
        if rows.family == MIXED_GAUSSIAN:
            var total = mixed_sum(s, s.p.mul(off, off))
            made.answer = s.p.scale(total, Float32(1.0 / Float64(n - rows.ddof)))
        else:
            # (1 for the binomial and Poisson families, whatever the data: a true 0, said so)
            var nothing = s.p.scale(mixed_sum(s, rows.y), Float32(0))
            made.answer = s.p.add(one, nothing)
    elif which == "predict":
        made.answer = mixed_predicted(call, s, rows, beta, rows.x)
    return made^
