# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ARIMA AND AutoARIMA THROUGH THEIR FIT (lane w1106h, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)): the
statement the frame of tsa/rules_series.mojo differentiates, for the predictions, the forecasts and the
bounds of their intervals, in the series the model was fitted on.

WHAT THE FIT MAXIMISES (arima/impl/batched_fit.mojo `batched_fit_x`, method 'ml'): the exact Gaussian likelihood of the
Kalman filter (arima/impl/batched_kalman.mojo `batched_kalman_loop_kernel`, arima/impl/kalman_init_body.mojo) of the
series differenced first (simple_differencing=True: arima/impl/batched_arima.mojo PREDICT; tsa/impl/timeSeries/
arima_helpers.mojo `prepare_data`), in every parameter of params_: mu, the autoregressive and moving-average terms and
their seasonal ones, and sigma2. The optimizer works in other coordinates (the Jones transform); a stationary point there
is one here, the transform's slopes being finite and not 0, and the frame's measure of it does not depend on the
coordinates. STATED HERE, as session operations over one row a series:

  z            the differences, z_t = sum_i c_i y_(t - i), c the coefficients of (1 - B^p1)(1 - B^p2)
  T, R         the filter's matrices of the reduced polynomials: T's first column phi_1 .. phi_r and ones above the
               diagonal, R = (1, theta_1, .., theta_(r - 1)), r = max(p + s P, q + s Q + 1); a product term of a
               seasonal model is -ar_i sar_j (autoregressive) or ma_i sma_j
  P_0          T P T' - P + sigma2 R R' = 0, by one solve with I - T (x) T (the library's solve, the deriver's own form)
  a_0          (I - T)^-1 e_1 mu with an intercept: a_0[0] = mu / (1 - sum phi), a_0[i] = a_0[0] (phi_(i + 1) + .. + phi_r)
  each step    v = z_t - a[0], F = P[0, 0], K = T P e_1 / F, a = T a + K v + mu e_1, P = T P T' - F K K' + sigma2 R R'
  the objective  1/2 sum (log F + v^2 / F): minus the log-likelihood, less its constant
  a prediction   inside the series a[0] before the step, past it a[0] of a = T a + mu e_1; each undifferenced with the
                 values before it, observed or forecast
  a bound        the prediction -/+ z sqrt(sigma2 (psi_0^2 + .. + psi_j^2)) at step j past the series, psi the moving-
                 average form of the whole model, its differences included (sequence/forecast_interval.mojo
                 `op_arima_interval`); inside the series -/+ z sqrt(sigma2)

enforce_stationarity=False (lane w1289d): the state starts unknown, so the first r differences find it and add no term, and
without differences a bound takes the filter's own variances, as its answer does (arima/impl/wide_body.mojo FREE).
concentrate_scale and enforce_invertibility change the search, not the optimum's equations: the statement is the same.

AutoARIMA (tsa/auto_arima_search.mojo): its fit fits the order its search chose by this same likelihood (the ARIMA
member's own fit). WHICH order is a discrete choice made once and fixed: the rule is of the chosen model, bound with the
order read from the state (order_, a rule's parameter "#whole order_": autograd/member_rule_marks.mojo), and the
parameters it reads are the chosen model's (models_state_: its series, then its params_). One series a state.

REFUSED IN WORDS (`why`): method 'css' or 'css-ml' (another objective), simple_differencing=False (the differences kept in
the filter's state, with a diffuse start), a trend with a power of time (a regressor), a prediction before the first
d + s D observations (not defined), several series of one AutoARIMA. A fit with exog or start_params is no fit(y) alone
and keeps the class's refusal.

THE GUARD is the frame's: the Newton decrement of the stated objective at params_, with the forward-difference step of
the fit's gradient allowed for (arima/impl/batched_fit.mojo DEVIATION 687: h = 2^-10; `SeriesMade.step`), the Hessian's
singular values, and the stated prediction against the answer.

IDENTITY: session operations and the library's solve, one order, float32. THE COST: paid by a recorded call through a
fit on a tensor that requires a gradient, and by no other; about 20 operations of (r, r) matrices an observation, pulled
k + 2 times. Everything here runs when the rule is bound; the loops are over the observations, the lags and the steps.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.member_rules_series_kit import (
    SeriesMade, SeriesPars, series_column_at, series_num, series_par, series_solve_blocks, series_text_number,
    series_text_whole,
)
from core.normal_dist_helpers_run import normal_inv_cdf64

#: the fit's forward-difference step (arima/impl/batched_fit.mojo ARIMA_FIT_H, DEVIATION 687), restated
comptime _FIT_STEP = Float32(0.0009765625)
#: the rule's parameter that holds AutoARIMA's chosen order (autograd/member_rule_marks.mojo)
comptime ARIMA_ORDER_MARK = "#whole order_"


struct _Spec(Copyable, Movable):
    """The model a call's state holds: (p, d, q)(P, D, Q, s), whether it has an intercept, where its parameters begin in
    the attribute the rule reads, and the first place the call predicts."""
    var p: Int
    var d: Int
    var q: Int
    var sp: Int
    var sd: Int
    var sq: Int
    var s: Int
    var k: Int
    var first: Int
    var start: Int
    var served: Bool
    #: enforce_stationarity=False: the filter's state starts unknown
    var free: Bool

    def __init__(out self):
        self.p = 0
        self.d = 0
        self.q = 0
        self.sp = 0
        self.sd = 0
        self.sq = 0
        self.s = 0
        self.k = 0
        self.first = 0
        self.start = 0
        self.served = False
        self.free = False

    def states(self) -> Int:
        """The filter's states r."""
        return max(self.p + self.s * self.sp, self.q + self.s * self.sq + 1)

    def count(self) -> Int:
        """The parameters of one series: mu, ar, ma, sar, sma, sigma2."""
        return self.k + self.p + self.q + self.sp + self.sq + 1

    def n_diff(self) -> Int:
        return self.d + self.s * self.sd


def arima_words(owner: String) -> String:
    """What the refusal of a backward through ARIMA's or AutoARIMA's method adds ("" for another class). Error path only."""
    if owner != "ARIMA" and owner != "AutoARIMA":
        return String("")
    return String(". The rule of predict, forecast, predict_interval and forecast_interval (the predictions and both "
                  + "bounds) gives the gradient in the series fitted, by the implicit function theorem at the fitted "
                  + "parameters of the exact likelihood (method 'ml') of a model differenced before its fit "
                  + "(simple_differencing=True), without exog, start_params or a power of time in its trend; AutoARIMA's "
                  + "is of the order its search chose, for one series. Fit any other on a detached series")


def _spec(call: RuleCall, n: Int, mut why: String) raises -> _Spec:
    """The model of the call's state; `served` False without a rule, in the words `why` where it has some."""
    var spec = _Spec()
    var auto = call.name.startswith("AutoARIMA.")
    if auto:
        var at = call.at(String(ARIMA_ORDER_MARK))
        if at < 0 or len(call.values[at].numbers) == 0:  # (no order read: a state that was not searched)
            return spec^
        if len(call.values[at].numbers) != 8:
            why = String("an AutoARIMA of several series holds one model a group of series, whose parameters the rule ")
            why += "does not read: make one AutoARIMA a series"
            return spec^
        ref chosen = call.values[at].numbers
        spec.p = Int(chosen[0])
        spec.d = Int(chosen[1])
        spec.q = Int(chosen[2])
        spec.sp = Int(chosen[3])
        spec.sd = Int(chosen[4])
        spec.sq = Int(chosen[5])
        spec.s = Int(chosen[6])
        spec.k = 1 if chosen[7] != 0.0 else 0
        spec.first = n
    else:
        var order = call.whole_list("order")
        if len(order) != 3:
            return spec^
        spec.p = order[0]
        spec.d = order[1]
        spec.q = order[2]
        var seasonal = call.whole_list("seasonal_order")
        if len(seasonal) == 4:
            spec.sp = seasonal[0]
            spec.sd = seasonal[1]
            spec.sq = seasonal[2]
            spec.s = seasonal[3]
        var powers = String("the trend holds a power of time, a regressor of the fit, which the rule does not state: fit ")
        powers += "on a detached series"
        var trend_at = call.at("trend")
        if trend_at < 0:  # (None: an intercept unless the model is differenced, tsa/forecast_schema.mojo)
            spec.k = 1 if spec.d + spec.sd == 0 else 0
        elif call.is_text("trend"):
            var name = call.text("trend", String("n")).lower()
            if name == "c":
                spec.k = 1
            elif name != "n":
                why = powers.copy()
                return spec^
        else:
            ref entries = call.values[trend_at].numbers
            for j in range(len(entries)):  # small-loop(a trend polynomial's entries)
                if entries[j] > 0.0 and j > 0:
                    why = powers.copy()
                    return spec^
            spec.k = 1 if len(entries) > 0 and entries[0] > 0.0 else 0
        if call.at("method") >= 0 and call.text("method", String("ml")).lower() != "ml":
            why = String("method 'css' and 'css-ml' maximise another objective than the exact likelihood the rule states: ")
            why += "fit with method='ml', or on a detached series"
            return spec^
        if spec.d + spec.sd > 0 and call.at("simple_differencing") >= 0 and not call.truth("simple_differencing", True):
            why = String("simple_differencing=False keeps the differences in the filter's state, with a start the rule ")
            why += "does not state: fit with simple_differencing=True, or on a detached series"
            return spec^
        spec.free = call.at("enforce_stationarity") >= 0 and not call.truth("enforce_stationarity", True)
    if spec.sp == 0 and spec.sq == 0 and spec.sd == 0:
        spec.s = 0
    if (spec.p < 0 or spec.q < 0 or spec.sp < 0 or spec.sq < 0 or spec.d < 0 or spec.sd < 0 or spec.d + spec.sd > 2
            or n - spec.n_diff() < 2 or (spec.free and n - spec.n_diff() <= spec.states())):
        return spec^
    # the first place predicted: the series' end for a forecast, `start` for a prediction
    spec.start = n
    if call.name.endswith(".predict") or call.name.endswith(".predict_interval"):
        spec.start = series_text_whole(call, String("start"), 0)
    if spec.start < spec.n_diff():
        why = String("the first d + s D predictions of a differenced model are not defined (NaN): start at ")
        why += String(spec.n_diff()) + " or later"
        return spec^
    if spec.free and call.output > 0 and spec.start < spec.n_diff() + spec.states():
        why = String("with enforce_stationarity=False the bounds of the first ") + String(spec.n_diff() + spec.states())
        why += " predictions are infinite: start there or later"
        return spec^
    spec.served = True
    return spec^


def arima_layout(call: RuleCall, n: Int, mut names: List[String], mut widths: List[Int], mut free_at: List[Int],
                 mut why: String) raises -> Bool:
    """The attribute the statement reads and its free columns: every parameter of params_ (ARIMA), or of the chosen
    model's params_ behind its series in models_state_ (AutoARIMA)."""
    var spec = _spec(call, n, why)
    if not spec.served:
        return False
    names.append(String("models_state_") if spec.first > 0 else String("params_"))
    widths.append(spec.first + spec.count())
    for j in range(spec.count()):  # small-loop(the model's parameters)
        free_at.append(spec.first + j)
    return True


def _reduced(mut s: RuleStatement, low: List[Int], season: List[Int], period: Int, lag: Int, negate: Bool) raises -> Int:
    """The coefficient at `lag` of the reduced polynomial of the terms `low` and the seasonal ones `season` of period
    `period` (arima/impl/kalman_init_body.mojo `reduced_poly_indices`, `param_to_poly`, `reduced_polynomial`): a term
    itself, or the product of one of each, with the other sign for the autoregressive side (`negate`); -1: none."""
    var i1 = lag // period if period != 0 else 0
    var i0 = lag - period * i1
    if i0 > len(low) or i1 > len(season):
        return -1
    if i1 == 0:
        return low[i0 - 1]
    if i0 == 0:
        return season[i1 - 1]
    var both = s.p.mul(low[i0 - 1], season[i1 - 1])
    return s.p.scale(both, Float32(-1)) if negate else both


def _difference(spec: _Spec) -> List[Int]:
    """The coefficients c_0 .. c_(d + s D) of (1 - B^p1)(1 - B^p2), the differences the fit takes (tsa/impl/timeSeries/
    arima_helpers.mojo `prepare_data`: p1 = 1 if d else s, p2 = 1 if d is 2 else s)."""
    var c = List[Int](length=spec.n_diff() + 1, fill=0)
    c[0] = 1
    var taken = spec.d + spec.sd
    var periods = List[Int]()
    if taken >= 1:
        periods.append(1 if spec.d != 0 else spec.s)
    if taken == 2:
        periods.append(1 if spec.d == 2 else spec.s)
    var degree = 0
    for j in range(len(periods)):  # small-loop(one or two differences)
        var lag = periods[j]
        var i = degree + lag
        while i >= lag:  # small-loop(the polynomial's powers, the highest first)
            c[i] -= c[i - lag]
            i -= 1
        degree += lag
    return c^


def arima_series(call: RuleCall, mut s: RuleStatement, rows: Int, pars: SeriesPars, n: Int, h: Int) raises -> SeriesMade:
    """The statement (module note): the objective of the series `rows` (S, n) at the parameters `pars`, and the output
    the call asks for, the predictions (0) or a bound of their interval (1 lower, 2 upper), (S, h)."""
    var made = SeriesMade()
    var why = String("")
    var spec = _spec(call, n, why)
    if not spec.served or call.output < 0 or call.output > 2:
        return made^
    var series = s.p.dim(rows, 0)
    var base = spec.first
    var at = base
    var mu = -1
    if spec.k != 0:
        mu = series_par(s, pars, 0, at)
        at += 1
    var ar = List[Int]()
    for _ in range(spec.p):  # small-loop(the autoregressive terms)
        ar.append(series_par(s, pars, 0, at))
        at += 1
    var ma = List[Int]()
    for _ in range(spec.q):  # small-loop(the moving-average terms)
        ma.append(series_par(s, pars, 0, at))
        at += 1
    var sar = List[Int]()
    for _ in range(spec.sp):  # small-loop(the seasonal autoregressive terms)
        sar.append(series_par(s, pars, 0, at))
        at += 1
    var sma = List[Int]()
    for _ in range(spec.sq):  # small-loop(the seasonal moving-average terms)
        sma.append(series_par(s, pars, 0, at))
        at += 1
    var sigma2 = series_par(s, pars, 0, at)
    var n_phi = spec.p + spec.s * spec.sp
    var n_theta = spec.q + spec.s * spec.sq
    var r = max(n_phi, n_theta + 1)
    var n_diff = spec.n_diff()
    var m = n - n_diff
    var c = _difference(spec)
    # the differences
    var z = rows
    if n_diff > 0:
        z = -1
        for i in range(n_diff + 1):  # small-loop(the differences' coefficients)
            if c[i] == 0:
                continue
            var piece = s.p.narrow(rows, 1, n_diff - i, m)
            var term = s.p.scale(piece, Float32(c[i]))
            z = term if z < 0 else s.p.add(z, term)
    # the reduced polynomials: phi_1 .. phi_r, theta_1 .. theta_(r - 1), -1 for a term the model has not
    var phi = List[Int]()
    for lag in range(1, r + 1):  # small-loop(the filter's lags)
        phi.append(_reduced(s, ar, sar, spec.s, lag, True) if lag <= n_phi else -1)
    var theta = List[Int]()
    for lag in range(1, r):  # small-loop(as above)
        theta.append(_reduced(s, ma, sma, spec.s, lag, False) if lag <= n_theta else -1)
    var none = s.p.full([series, 1], Float32(0))
    var unity = s.p.full([series, 1], Float32(1))
    # T (S, r, r): its first column the phi, ones above the diagonal
    var column = List[Int]()
    for i in range(r):  # small-loop(as above)
        column.append(phi[i] if phi[i] >= 0 else none)
    var joined = s.p.join(column, 1)
    var tall = s.p.reshape(joined, [series, r, 1])
    var t = s.p.pad(tall, 2, 0, r - 1)
    if r > 1:
        var row_at = s.p._places(r, 0)
        var column_at = s.p._places(r, 1)
        var one_more = s.p.number(row_at, Float32(1))
        var row_after = s.p.add(row_at, one_more)
        var above = s.p.compare(RULE_EQ, row_after, column_at)
        var shift = s.p.reshape(above, [1, r, r])
        t = s.p.add(t, shift)
    var t_turned = s.p.transpose(t)
    # sigma2 R R'
    var weights: List[Int] = [unity]
    for i in range(r - 1):  # small-loop(as above)
        weights.append(theta[i] if theta[i] >= 0 else none)
    var r_joined = s.p.join(weights, 1)
    var r_tall = s.p.reshape(r_joined, [series, r, 1])
    var r_flat = s.p.transpose(r_tall)
    var rr = s.p.matmul(r_tall, r_flat)
    var sigma3 = s.p.reshape(sigma2, [series, 1, 1])
    var noise = s.p.mul(rr, sigma3)
    # the stationary covariance: (I - T (x) T) vec(P) = vec(sigma2 R R'), vec by rows; none for a state that starts unknown
    var cov: Int
    if spec.free:
        cov = s.p.full([series, r, r], Float32(0))
    else:
        var r2 = r * r
        var left = s.p.reshape(t, [series, r, 1, r, 1])
        var right = s.p.reshape(t, [series, 1, r, 1, r])
        var products = s.p.mul(left, right)
        var kron = s.p.reshape(products, [series, r2, r2])
        var unit = s.p.pattern(r2, RULE_EQ)
        var unit3 = s.p.reshape(unit, [1, r2, r2])
        var system = s.p.sub(unit3, kron)
        var noise_line = s.p.reshape(noise, [series, r2, 1])
        var solved = series_solve_blocks(s.p, system, noise_line, series, r2)
        cov = s.p.reshape(solved, [series, r, r])
    # the starting state, and the intercept's column
    var state = s.p.full([series, r, 1], Float32(0))
    var drift = -1
    if mu >= 0:
        var tails = List[Int](length=r, fill=-1)  # phi_(i + 1) + .. + phi_r
        var running = -1
        for back in range(r):  # small-loop(the filter's lags, the last first)
            var i = r - 1 - back
            if phi[i] >= 0:
                running = phi[i] if running < 0 else s.p.add(phi[i], running)
            tails[i] = running
        var first = mu
        if tails[0] >= 0:
            var one = series_num(s, 1.0)
            var rest = s.p.sub(one, tails[0])
            first = s.p.div(mu, rest)
        var cells: List[Int] = [first]
        for i in range(1, r):  # small-loop(as above)
            cells.append(s.p.mul(first, tails[i]) if tails[i] >= 0 else none)
        var line = s.p.join(cells, 1)
        if not spec.free:
            state = s.p.reshape(line, [series, r, 1])
        drift = series_column_at(s.p, mu, series, r, 0)
    # the filter over the differences
    var logs = -1
    var squares = -1
    var inside = List[Int]()  # the one-step predictions of the differences, (S, 1) each
    var spreads = List[Int]()  # free: the variance of each one's error, the unknown ones' place held by sigma2's
    var hollow = -1  # free: a 0 at the first state and a 1 at every other
    if spec.free:
        hollow = s.p.full([1, 1, 1], Float32(0))
        if r > 1:
            var others = s.p.full([1, r - 1, 1], Float32(1))
            hollow = s.p.pad(others, 1, 1, 0)
    for i in range(m):  # driver-loop: over the observations, each state on the one before
        var head = s.p.narrow(state, 1, 0, 1)
        var pred = s.p.reshape(head, [series, 1])
        inside.append(pred)
        var top = s.p.narrow(cov, 1, 0, 1)
        var f3 = s.p.narrow(top, 2, 0, 1)
        var f = s.p.reshape(f3, [series, 1])
        var zi = s.p.narrow(z, 1, i, 1)
        if spec.free:
            spreads.append(sigma2 if i < r else f)
        if spec.free and i < r:
            # an observation of an unknown state finds the first one and adds no term (arima/impl/wide_body.mojo FREE:
            # P_inf is the identity of the states not found yet, so its gain is the first unit vector): a[0] = z_t, P's
            # first row and column 0
            var found = s.p.reshape(zi, [series, 1, 1])
            var lead = s.p.pad(found, 1, 0, r - 1)
            var others = s.p.mul(state, hollow)
            var known_state = s.p.add(others, lead)
            state = s.p.matmul(t, known_state)
            state = s.p.add(state, drift) if drift >= 0 else state
            var across = s.p.transpose(hollow)
            var rows_left = s.p.mul(cov, hollow)
            var both_left = s.p.mul(rows_left, across)
            var once = s.p.matmul(t, both_left)
            var twice = s.p.matmul(once, t_turned)
            cov = s.p.add(twice, noise)
            continue
        var v = s.p.sub(zi, pred)
        var logged = s.log(f)
        logs = logged if logs < 0 else s.p.add(logs, logged)
        var vv = s.p.mul(v, v)
        var over = s.p.div(vv, f)
        squares = over if squares < 0 else s.p.add(squares, over)
        var tp = s.p.matmul(t, cov)
        var tp_first = s.p.narrow(tp, 2, 0, 1)
        var gain = s.p.div(tp_first, f3)
        var carried = s.p.matmul(t, state)
        var v3 = s.p.reshape(v, [series, 1, 1])
        var moved = s.p.mul(gain, v3)
        state = s.p.add(carried, moved)
        if drift >= 0:
            state = s.p.add(state, drift)
        var spread = s.p.matmul(tp, t_turned)
        var gain_flat = s.p.transpose(gain)
        var known = s.p.matmul(tp_first, gain_flat)
        var less = s.p.sub(spread, known)
        cov = s.p.add(less, noise)
    var both = s.p.add(logs, squares)
    made.loss = s.p.scale(both, Float32(0.5))
    made.size = s.p.full([1, 1], Float32(m - r if spec.free else m))
    made.step = _FIT_STEP
    # the predictions asked: places start .. start + h - 1 of the series; past its end the filter runs on without an
    # observation, and every one is undifferenced with the values before it
    var last = spec.start + h
    var ahead = List[Int]()  # the forecasts of y from the series' end on, (S, 1) each
    for j in range(n, last):  # driver-loop: over the forecast's steps, each on the one before
        var head = s.p.narrow(state, 1, 0, 1)
        var value = s.p.reshape(head, [series, 1])
        for i in range(1, n_diff + 1):  # small-loop(the differences' coefficients)
            if c[i] == 0:
                continue
            var before = ahead[j - i - n] if j - i >= n else s.p.narrow(rows, 1, j - i, 1)
            var term = s.p.scale(before, Float32(-c[i]))
            value = s.p.add(value, term)
        ahead.append(value)
        state = s.p.matmul(t, state)
        if drift >= 0:
            state = s.p.add(state, drift)
    var steps = List[Int]()
    for j in range(spec.start, last):  # small-loop(the places asked)
        if j >= n:
            steps.append(ahead[j - n])
            continue
        var value = inside[j - n_diff]
        for i in range(1, n_diff + 1):  # small-loop(as above)
            if c[i] == 0:
                continue
            var before = s.p.narrow(rows, 1, j - i, 1)
            var term = s.p.scale(before, Float32(-c[i]))
            value = s.p.add(value, term)
        steps.append(value)
    if call.output == 0:
        made.answer = s.p.join(steps, 1)
        return made^
    # a bound of the interval: -/+ z sqrt(sigma2 (psi_0^2 + .. + psi_j^2)) at step j past the series, -/+ z sqrt(sigma2)
    # inside it (sequence/forecast_interval.mojo `op_arima_interval`)
    var level = series_text_number(call, String("level"), 0.95)
    if not (level > 0.0 and level < 1.0):
        return made^
    var quantile = Float32(normal_inv_cdf64(0.5 + 0.5 * level))
    if call.output == 1:
        quantile = -quantile
    if spec.free and n_diff == 0:
        # the filter's own variances (tsa/forecast_member.mojo `_interval`): each step's inside the series, then the
        # covariance carried on without an observation
        for _ in range(max(last - n, 0)):  # driver-loop: over the forecast's steps, each covariance on the one before
            var top = s.p.narrow(cov, 1, 0, 1)
            var corner = s.p.narrow(top, 2, 0, 1)
            spreads.append(s.p.reshape(corner, [series, 1]))
            var once = s.p.matmul(t, cov)
            var twice = s.p.matmul(once, t_turned)
            cov = s.p.add(twice, noise)
        var sides = List[Int]()
        for j in range(spec.start, last):  # small-loop(the places asked)
            var deviation = s.p.sqrt(spreads[j])
            var half = s.p.scale(deviation, quantile)
            sides.append(s.p.add(steps[j - spec.start], half))
        made.answer = s.p.join(sides, 1)
        return made^
    # a(B) = (1 - sum phi_l B^l) c(B): a_k = c_k - sum over l of phi_l c_(k - l); -1 for a coefficient of 0
    var degree = n_phi + n_diff
    var whole = List[Int]()
    for k in range(degree + 1):  # small-loop(the whole autoregressive polynomial's powers)
        var value = -1
        if k <= n_diff and c[k] != 0:
            value = s.p.full([series, 1], Float32(c[k]))
        for l in range(1, min(k, n_phi) + 1):  # small-loop(the lags)
            if phi[l - 1] < 0 or k - l > n_diff or c[k - l] == 0:
                continue
            var term = s.p.scale(phi[l - 1], Float32(-c[k - l]))
            value = term if value < 0 else s.p.add(value, term)
        whole.append(value)
    var psi = List[Int]()
    var sums = List[Int]()  # psi_0^2 + .. + psi_j^2
    for j in range(max(last - n, 0)):  # driver-loop: over the forecast's steps, each weight on the ones before
        var value = unity
        if j > 0:
            value = theta[j - 1] if j <= n_theta and theta[j - 1] >= 0 else -1
            for k in range(1, min(j, degree) + 1):  # small-loop(the whole polynomial's powers)
                if whole[k] < 0:
                    continue
                var product = s.p.mul(whole[k], psi[j - k])
                var term = s.p.scale(product, Float32(-1))
                value = term if value < 0 else s.p.add(value, term)
            if value < 0:
                value = none
        psi.append(value)
        var square = s.p.mul(value, value)
        sums.append(square if j == 0 else s.p.add(sums[j - 1], square))
    var bounds = List[Int]()
    for j in range(spec.start, last):  # small-loop(the places asked)
        var variance = sigma2 if j < n else s.p.mul(sigma2, sums[j - n])
        var deviation = s.p.sqrt(variance)
        var half = s.p.scale(deviation, quantile)
        bounds.append(s.p.add(steps[j - spec.start], half))
    made.answer = s.p.join(bounds, 1)
    return made^
