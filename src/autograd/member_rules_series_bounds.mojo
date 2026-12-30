# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BOUNDS OF THE THETA MODELS' AND ETS'S INTERVALS (lane w1106h, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md
part (f.c)): what predict_interval and forecast_interval answer beside the forecast, stated for the frame of
autograd/member_rules_series.mojo. A bound is the forecast minus or plus a normal quantile times the standard deviation
of the forecast's error, and that deviation is made of the fitted parameters and the series: the frame differentiates
the bound as it does the forecast.

THE THETA MODELS (sequence/forecast_interval.mojo `op_theta_interval`): sigma is the deviation (count - 1) of the
residuals from the fourth observation on, the errors the fit's own objective sums; step j's deviation is sigma sqrt(v_j),
v_j carried by the 3 x 3 covariance of (level, mean, drift) from step to step (the static models read the level alone).
Stated for series of five observations or more (a series of four reads its first three residuals too).

ETS WITH ADDITIVE ERRORS (`ets_interval_series`, the book's class 1): sigma2 is the sum of the squared errors over
n - 2 - the estimated parameters (at least 1), and step i's variance sigma2 (1 + c_1^2 + .. + c_i^2), c_j = alpha +
beta (phi + .. + phi^j) + gamma where the period divides j. Multiplicative errors (classes 2 and 3) and a
multiplicative trend (simulated paths) keep their refusal.

THE LEVELS are percentages (statsforecast's): the quantile of level L is the standard normal's at (1 + L / 100) / 2
(sequence/forecast_levels.mojo `forecast_level_quantiles`), by the library's own float64 routine, the same number on
every column. The answer holds, for each step, its bound at each level in the order asked.

CARE: bound when the rule is; the loops are over the steps and the levels. State: none. Unsafe memory operations: none."""
from autograd.function_rule_state import RuleStatement
from autograd.member_rules_series_kit import series_num
from core.normal_dist_helpers_run import normal_inv_cdf64


def series_bounds(mut s: RuleStatement, points: List[Int], spreads: List[Int], levels: List[Float64],
                  lower: Bool) raises -> Int:
    """(S, steps x levels): for each step its forecast `points[j]` minus (`lower`) or plus the level's quantile times
    its deviation `spreads[j]`, the levels in the order asked; -1 where a level is no percentage in [0, 100)."""
    var cells = List[Int]()
    for j in range(len(points)):  # small-loop(the forecast's steps)
        for k in range(len(levels)):  # small-loop(the levels asked)
            if not (levels[k] >= 0.0 and levels[k] < 100.0):
                return -1
            var quantile = Float32(normal_inv_cdf64(0.5 + levels[k] / 200.0))
            var half = s.p.scale(spreads[j], -quantile if lower else quantile)
            cells.append(s.p.add(points[j], half))
    return s.p.join(cells, 1)


def theta_spreads(mut s: RuleStatement, errors: List[Int], alpha: Int, oma: Int, drift: Int, n: Int, steps: Int,
                  dynamic: Bool) raises -> List[Int]:
    """The deviation of each of `steps` forecasts of a theta model (module note): `errors` the one-step errors from the
    fourth observation on, each (S, 1); `oma` 1 - alpha; `drift` 1 - 1/theta. Empty where there are fewer than two
    errors."""
    var made = List[Int]()
    var count = len(errors)
    if count < 2:
        return made^
    # sigma: the deviation (count - 1) of the errors about their mean
    var total = errors[0]
    for i in range(1, count):  # small-loop(the errors)
        total = s.p.add(total, errors[i])
    var centre = s.p.scale(total, Float32(1.0 / Float64(count)))
    var squares = -1
    for i in range(count):  # small-loop(as above)
        var off = s.p.sub(errors[i], centre)
        var square = s.p.mul(off, off)
        squares = square if squares < 0 else s.p.add(squares, square)
    var variance = s.p.scale(squares, Float32(1.0 / Float64(count - 1)))
    var sigma = s.p.sqrt(variance)
    var one = series_num(s, 1.0)
    var zero = series_num(s, 0.0)
    var pw = s.p.whole_power(oma, n)
    var oma2 = s.p.mul(oma, oma)
    var p_ll = zero
    var p_lm = zero
    var p_lb = zero
    var p_mm = zero
    var p_mb = zero
    var p_bb = zero
    for j in range(steps):  # driver-loop: over the forecast's steps, each covariance on the one before
        var i = n + j
        var pw1 = s.p.mul(pw, oma)
        var v = s.p.add(p_ll, one)
        var q_l = p_ll
        var q_m = p_lm
        var q_b = p_lb
        if dynamic:
            var c_m = s.p.mul(drift, pw)
            var rest = s.p.sub(one, pw1)
            var risen = s.p.div(rest, alpha)
            var lift = s.p.scale(pw, Float32(Float64(i + 1) / 2.0))
            var apart = s.p.sub(risen, lift)
            var c_b = s.p.mul(drift, apart)
            q_l = _three(s, p_ll, c_m, p_lm, c_b, p_lb)
            q_m = _three(s, p_lm, c_m, p_mm, c_b, p_mb)
            q_b = _three(s, p_lb, c_m, p_mb, c_b, p_bb)
            var along = _three(s, q_l, c_m, q_m, c_b, q_b)
            v = s.p.add(along, one)
        var root = s.p.sqrt(v)
        made.append(s.p.mul(sigma, root))
        var hv = s.p.scale(v, Float32(0.5))
        # u = D q + (v / 2) g: the new covariance is D P D' + u g' + g u'
        var gained = s.p.mul(hv, alpha)
        var kept = s.p.mul(oma, q_l)
        var u_l = s.p.add(gained, kept)
        var twice = s.p.mul(u_l, alpha)
        var doubled = s.p.scale(twice, Float32(2))
        var carried = s.p.mul(oma2, p_ll)
        var n_ll = s.p.add(doubled, carried)
        if dynamic:
            var g_m = Float32(1.0 / Float64(i + 1))
            var g_b = Float32(6.0 / (Float64(i + 1) * Float64(i + 2)))
            var r_m = Float32(Float64(i) / Float64(i + 1))
            var r_b = Float32(Float64(i - 1) / Float64(i + 2))
            var u_m = _two(s, hv, g_m, q_m, r_m)
            var u_b_first = _two(s, hv, g_b, q_b, r_b)
            var u_b_less = s.p.scale(q_m, g_b)
            var u_b = s.p.sub(u_b_first, u_b_less)
            var d_lm = _two(s, p_lb, r_b, p_lm, -g_b)
            var d_mm = _two(s, p_mb, r_b, p_mm, -g_b)
            var d_mb = _two(s, p_bb, r_b, p_mb, -g_b)
            # n_lm = oma r_m p_lm + u_l g_m + alpha u_m
            var lm_carried = s.p.mul(oma, p_lm)
            var lm_first = _two(s, lm_carried, r_m, u_l, g_m)
            var lm_last = s.p.mul(alpha, u_m)
            var n_lm = s.p.add(lm_first, lm_last)
            # n_lb = oma d_lm + u_l g_b + alpha u_b
            var lb_carried = s.p.mul(oma, d_lm)
            var lb_gain = s.p.scale(u_l, g_b)
            var lb_first = s.p.add(lb_carried, lb_gain)
            var lb_last = s.p.mul(alpha, u_b)
            var n_lb = s.p.add(lb_first, lb_last)
            var n_mm = _two(s, u_m, Float32(2) * g_m, p_mm, r_m * r_m)
            # n_mb = r_m d_mm + u_m g_b + g_m u_b
            var mb_first = _two(s, d_mm, r_m, u_m, g_b)
            var mb_last = s.p.scale(u_b, g_m)
            var n_mb = s.p.add(mb_first, mb_last)
            # n_bb = 2 u_b g_b + r_b d_mb - g_b d_mm
            var bb_first = _two(s, u_b, Float32(2) * g_b, d_mb, r_b)
            var bb_less = s.p.scale(d_mm, g_b)
            var n_bb = s.p.sub(bb_first, bb_less)
            p_lm = n_lm
            p_lb = n_lb
            p_mm = n_mm
            p_mb = n_mb
            p_bb = n_bb
        p_ll = n_ll
        pw = pw1
    return made^


def _three(mut s: RuleStatement, a: Int, c1: Int, b1: Int, c2: Int, b2: Int) raises -> Int:
    """a + c1 b1 + c2 b2."""
    var first = s.p.mul(c1, b1)
    var second = s.p.mul(c2, b2)
    var both = s.p.add(first, second)
    return s.p.add(a, both)


def _two(mut s: RuleStatement, a: Int, fa: Float32, b: Int, fb: Float32) raises -> Int:
    """fa a + fb b, the factors numbers."""
    var first = s.p.scale(a, fa)
    var second = s.p.scale(b, fb)
    return s.p.add(first, second)


def smoothing_spreads(mut s: RuleStatement, sse: Int, counted: Int, alpha: Int, beta: Int, gamma: Int, phi: Int,
                      trend: Bool, season: Bool, m: Int, n: Int, steps: Int) raises -> List[Int]:
    """The deviation of each of `steps` forecasts of an ETS model with additive errors (module note): `sse` the sum of
    the squared errors (S, 1), `counted` the fit's count of estimated parameters (S, 1), a number of the state."""
    var made = List[Int]()
    var one = series_num(s, 1.0)
    var whole = series_num(s, Float64(n - 2))
    var left = s.p.sub(whole, counted)
    var free = s.most_of(left, one)
    var still = s.hold(free)
    var s2 = s.p.div(sse, still)
    var acc = one
    var pk = phi
    var phistar = phi
    for i in range(steps):  # driver-loop: over the forecast's steps, each sum on the one before
        var variance = s.p.mul(s2, acc)
        made.append(s.p.sqrt(variance))
        var c = alpha
        if trend:
            var grown = s.p.mul(beta, phistar)
            c = s.p.add(alpha, grown)
        if season and (i + 1) % m == 0:
            c = s.p.add(c, gamma)
        var square = s.p.mul(c, c)
        acc = s.p.add(acc, square)
        pk = s.p.mul(pk, phi)
        phistar = s.p.add(phistar, pk)
    return made^
