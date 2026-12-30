# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UnobservedComponents THROUGH ITS FIT (lane w1106h, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)): the
statement the frame of tsa/rules_series.mojo differentiates, for forecast and predict of a structural model
of a level, a trend and an irregular component, in the series the model was made with (endog).

WHAT THE FIT MAXIMISES (statespace/structural.mojo `uc_fit_one`, `_objective`; statespace/components.mojo `uc_filter`):
the likelihood of the exact diffuse Kalman filter in the variances of the irregular component, the level and the trend
(statespace/uc_spec.mojo: the parameters in that order, those the model has). STATED HERE, as session operations over one
row a series, with n the states (the level, and the trend where the model has one), h = (1, 0), T = [[1, 1], [0, 1]]:

  the diffuse steps   the first n observations: the gain g = P_inf h / (h' P_inf h) is a NUMBER of the model alone
                      (P_inf starts at the identity and moves by the transition and the gains, never by a parameter or an
                      observation), computed here once; a <- a + g v, P <- (I - g h') P (I - g h')' + s2 g g'
  every later step    v = y_t - a[0], F = P[0, 0] + s2, g = P h / F, the same two updates
  between steps       a <- T a, P <- T P T' + Q, Q the level's and the trend's variances on its diagonal
  the objective       1/2 sum over the steps after the diffuse ones of (log F + v^2 / F): minus the log-likelihood,
                      less its constant (statsmodels' loglikelihood_burn: the diffuse steps add nothing)
  a prediction        a[0] before step t's update; past the series the state moved by the transition alone

(s2 the irregular variance, 0 for a model without it. The products are kept, as the filter keeps them.)

WHICH MODEL: the constructor's rules (statespace/statespace_member.mojo `ss_structural_parts`): a specification's name
sets the level, the trend and the irregular component; a trend without a level gets a deterministic one; a model without
a stochastic component gets the irregular one.

THE COORDINATES are the search's own, the logarithms of the variances (`SeriesPars.logged`; statespace/components.mojo
`uc_constrain`: a variance is the series' scale times exp(theta)). A variance whose likelihood is greatest at 0 (a level
that does not move, common in short series) is not at a stationary point as a number, but its logarithm is, to the
search's tolerance: the slope there is the variance times its own slope. The rule then moves that variance by itself times
a finite number, which goes to the derivative 0 of a variance held at 0.

THE GUARD is the frame's.

REFUSED IN WORDS (`why`): a seasonal, a cycle, an autoregression, regressors, use_exact_diffuse (another likelihood),
predict with dynamic, another information set or signal_only. A fit given a method or a start is no fit() alone and
keeps the class's refusal.

IDENTITY: session operations, one order, float32. THE COST: about 25 operations of (n, n) matrices an observation, pulled
k + 2 times, paid by a recorded call through a fit on a tensor that requires a gradient. Everything here runs when the
rule is bound. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_rules_series_kit import (
    SeriesMade, SeriesPars, series_par, series_text_truth, series_text_whole, series_text_word,
)

#: a hundred times the difference of the vertices' values at which the search of the variances ends
comptime _STOP = Float32(1.0e-4)


struct _Parts(Copyable, Movable):
    """The components of a call's model, and the places its prediction asks."""
    var irregular: Bool
    var level: Bool
    var trend: Bool
    var stochastic_level: Bool
    var stochastic_trend: Bool
    var start: Int
    var served: Bool

    def __init__(out self):
        self.irregular = False
        self.level = False
        self.trend = False
        self.stochastic_level = False
        self.stochastic_trend = False
        self.start = 0
        self.served = False

    def states(self) -> Int:
        return 2 if self.trend else 1

    def variances(self) -> Int:
        return (1 if self.irregular else 0) + (1 if self.stochastic_level else 0) + (1 if self.stochastic_trend else 0)


def components_words(owner: String) -> String:
    """What the refusal of a backward through UnobservedComponents' method adds ("" for another class). Error path only."""
    if owner != "UnobservedComponents":
        return String("")
    return String(". The rule of forecast and predict gives the gradient in the series the model was made with (endog), by "
                  + "the implicit function theorem at the fitted variances of the exact diffuse likelihood, for a model "
                  + "of a level, a trend and an irregular component fitted by fit() with its defaults; a seasonal, a "
                  + "cycle, an autoregression, regressors and use_exact_diffuse have none: make the model on a detached "
                  + "series")


def _named(name: String, mut parts: _Parts) -> Bool:
    """The components a specification's name sets (statespace/statespace_member.mojo `ss_structural_parts`, statsmodels'
    names); False for a name that has no level, or another text."""
    var irregular = True
    var stochastic_level = False
    var trend = False
    var stochastic_trend = False
    if name == "local level" or name == "llevel":
        stochastic_level = True
    elif name == "local linear trend" or name == "lltrend":
        stochastic_level = True
        trend = True
        stochastic_trend = True
    elif name == "smooth trend" or name == "strend":
        trend = True
        stochastic_trend = True
    elif name == "deterministic constant" or name == "dconstant":
        trend = False
    elif name == "deterministic trend" or name == "dtrend":
        trend = True
    elif name == "local linear deterministic trend" or name == "lldtrend":
        stochastic_level = True
        trend = True
    elif name == "random walk" or name == "rwalk":
        irregular = False
        stochastic_level = True
    elif name == "random trend" or name == "rtrend":
        irregular = False
        trend = True
        stochastic_trend = True
    elif name == "fixed intercept":
        irregular = False
    elif name == "fixed slope":
        irregular = False
        trend = True
    elif name == "random walk with drift" or name == "rwdrift":
        irregular = False
        stochastic_level = True
        trend = True
    else:
        return False
    parts.irregular = irregular
    parts.level = True
    parts.stochastic_level = stochastic_level
    parts.trend = trend
    parts.stochastic_trend = stochastic_trend
    return True


def _parts(call: RuleCall, n: Int, mut why: String) raises -> _Parts:
    """The model of the call's state; `served` False without a rule, in the words `why` where it has some."""
    var parts = _Parts()
    var others = String("a seasonal, a cycle, an autoregression, regressors and use_exact_diffuse are parts of the model ")
    others += "the rule does not state: make the model on a detached series"
    if (call.at("seasonal") >= 0 or call.at("freq_seasonal") >= 0 or call.truth("cycle", False)
            or call.at("exog") >= 0 or call.truth("use_exact_diffuse", False)):
        why = others.copy()
        return parts^
    if call.at("autoregressive") >= 0 and call.real("autoregressive", 0.0) != 0.0:
        why = others.copy()
        return parts^
    if call.is_text("level"):
        if not _named(call.text("level", String("")).lower(), parts):
            return parts^
    else:
        parts.level = call.truth("level", False)
        parts.trend = call.truth("trend", False)
        parts.irregular = call.truth("irregular", False)
        parts.stochastic_level = call.truth("stochastic_level", False) and parts.level
        parts.stochastic_trend = call.truth("stochastic_trend", False) and parts.trend
        if parts.trend:
            parts.level = True  # (the level added for a trend is deterministic)
    if not parts.level:
        return parts^  # (the irregular component alone: a state that does nothing)
    if not parts.irregular and not parts.stochastic_level and not parts.stochastic_trend:
        parts.irregular = True  # (a model without a stochastic component gets the irregular one)
    if n < parts.states() + 2:
        return parts^
    # the places asked: the series' end on for a forecast; start .. end, both included, for a prediction
    parts.start = n
    if call.name.endswith(".predict"):
        if (series_text_truth(call, String("dynamic"))
                or series_text_word(call, String("information_set"), String("predicted")) != "predicted"
                or series_text_truth(call, String("signal_only"))):
            why = String("predict with dynamic, another information set or signal_only reads the filter another way than ")
            why += "the rule states: the default predict has the rule"
            return parts^
        parts.start = series_text_whole(call, String("start"), 0)
        if parts.start < 0:
            return parts^
    parts.served = True
    return parts^


def components_layout(call: RuleCall, n: Int, mut names: List[String], mut widths: List[Int], mut free_at: List[Int],
                      mut why: String) raises -> Bool:
    """params (statespace/uc_spec.mojo: the variances of the irregular component, the level, the trend, those the model
    has), every one of which the search moved."""
    var parts = _parts(call, n, why)
    if not parts.served:
        return False
    names.append(String("params"))
    widths.append(parts.variances())
    for j in range(parts.variances()):  # small-loop(the model's variances: at most three)
        free_at.append(j)
    return True


def _matrix(mut s: RuleStatement, values: List[Float64], n: Int) raises -> Int:
    """The constant (1, n, n) matrix of `values`, by rows."""
    var rows = List[Int]()
    for i in range(n):  # small-loop(a matrix of one or two rows)
        var cells = List[Int]()
        for j in range(n):  # small-loop(as above)
            cells.append(s.p.full([1, 1, 1], Float32(values[i * n + j])))
        rows.append(s.p.join(cells, 2))
    return s.p.join(rows, 1)


def _product(a: List[Float64], b: List[Float64], n: Int) -> List[Float64]:
    """a b of two (n, n) matrices by rows."""
    var made = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(a matrix of one or two rows)
        for j in range(n):  # small-loop(as above)
            for k in range(n):  # small-loop(as above)
                made[i * n + j] += a[i * n + k] * b[k * n + j]
    return made^


def _turned(a: List[Float64], n: Int) -> List[Float64]:
    """a' of an (n, n) matrix by rows."""
    var made = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop(a matrix of one or two rows)
        for j in range(n):  # small-loop(as above)
            made[j * n + i] = a[i * n + j]
    return made^


def components_series(call: RuleCall, mut s: RuleStatement, rows: Int, pars: SeriesPars, n: Int,
                      h: Int) raises -> SeriesMade:
    """The statement (module note): the objective of the series `rows` (S, n) at the variances `pars`, and the
    predictions the call asks for, (S, h)."""
    var made = SeriesMade()
    var why = String("")
    var parts = _parts(call, n, why)
    if not parts.served or call.output != 0:
        return made^
    var series = s.p.dim(rows, 0)
    var m = parts.states()
    var at = 0
    var noise = -1  # the irregular variance, (S, 1, 1)
    if parts.irregular:
        var value = series_par(s, pars, 0, at)
        noise = s.p.reshape(value, [series, 1, 1])
        at += 1
    # Q (S, m, m): the level's and the trend's variances on its diagonal
    var spread = -1
    if parts.stochastic_level:
        var value = series_par(s, pars, 0, at)
        var cell = s.p.reshape(value, [series, 1, 1])
        var tall = s.p.pad(cell, 1, 0, m - 1)
        spread = s.p.pad(tall, 2, 0, m - 1)
        at += 1
    if parts.stochastic_trend:
        var value = series_par(s, pars, 0, at)
        var cell = s.p.reshape(value, [series, 1, 1])
        var tall = s.p.pad(cell, 1, 1, 0)
        var wide = s.p.pad(tall, 2, 1, 0)
        spread = wide if spread < 0 else s.p.add(spread, wide)
    # the transition and the identity, numbers of the model
    var t_values: List[Float64] = [1.0]
    var unit_values: List[Float64] = [1.0]
    if m == 2:
        t_values = [1.0, 1.0, 0.0, 1.0]
        unit_values = [1.0, 0.0, 0.0, 1.0]
    var transition = _matrix(s, t_values, m)
    var transition_turned = s.p.transpose(transition)
    var unit = _matrix(s, unit_values, m)
    var t_turned_values = _turned(t_values, m)
    # the state's mean and covariance: 0 before the first observation; P_inf, the diffuse part, on the host
    var state = s.p.full([series, m, 1], Float32(0))
    var cov = s.p.full([series, m, m], Float32(0))
    var diffuse = unit_values.copy()
    var logs = -1
    var squares = -1
    var inside = List[Int]()  # the predictions of the observations, (S, 1) each
    for i in range(n):  # driver-loop: over the observations, each state on the one before
        var head = s.p.narrow(state, 1, 0, 1)
        var pred = s.p.reshape(head, [series, 1])
        inside.append(pred)
        var yi = s.p.narrow(rows, 1, i, 1)
        var v = s.p.sub(yi, pred)
        var v3 = s.p.reshape(v, [series, 1, 1])
        var gain = -1
        var kept = -1  # I - g h'
        if i < m:
            # a diffuse step: g = P_inf h / (h' P_inf h), a number of the model (module note)
            var f_inf = diffuse[0]
            var g_values = List[Float64]()
            var l_values = unit_values.copy()
            for j in range(m):  # small-loop(the states)
                g_values.append(diffuse[j * m] / f_inf)
                l_values[j * m] -= g_values[j]
            var cells = List[Int]()
            for j in range(m):  # small-loop(as above)
                cells.append(s.p.full([1, 1, 1], Float32(g_values[j])))
            gain = s.p.join(cells, 1)
            kept = _matrix(s, l_values, m)
            # P_inf <- T (I - g h') P_inf (I - g h')' T'
            var updated = _product(_product(l_values, diffuse, m), _turned(l_values, m), m)
            diffuse = _product(_product(t_values, updated, m), t_turned_values, m)
        else:
            var column = s.p.narrow(cov, 2, 0, 1)
            var top = s.p.narrow(column, 1, 0, 1)
            var f3 = top if noise < 0 else s.p.add(top, noise)
            var f = s.p.reshape(f3, [series, 1])
            var logged = s.log(f)
            logs = logged if logs < 0 else s.p.add(logs, logged)
            var vv = s.p.mul(v, v)
            var over = s.p.div(vv, f)
            squares = over if squares < 0 else s.p.add(squares, over)
            gain = s.p.div(column, f3)
            var across = s.p.pad(gain, 2, 0, m - 1)
            kept = s.p.sub(unit, across)
        var moved = s.p.mul(gain, v3)
        state = s.p.add(state, moved)
        var left = s.p.matmul(kept, cov)
        var kept_turned = s.p.transpose(kept)
        cov = s.p.matmul(left, kept_turned)
        if noise >= 0:
            var gain_flat = s.p.transpose(gain)
            var outer = s.p.matmul(gain, gain_flat)
            var added = s.p.mul(outer, noise)
            cov = s.p.add(cov, added)
        # to the next step
        state = s.p.matmul(transition, state)
        var carried = s.p.matmul(transition, cov)
        cov = s.p.matmul(carried, transition_turned)
        if spread >= 0:
            cov = s.p.add(cov, spread)
    if logs < 0:
        return made^
    var both = s.p.add(logs, squares)
    made.loss = s.p.scale(both, Float32(0.5))
    # the search (statespace/structural.mojo `_uc_nelder_mead`) ends where its vertices' values differ by at most 1e-6 of
    # one more than their size: a hundred of those for the 1, and 1e-4 an observation for the size
    made.size = s.p.full([1, 1], Float32(0.1 * Float64(n - m)))
    made.stop = _STOP
    # the predictions asked: places start .. start + h - 1; past the series the state moves by the transition alone
    var steps = List[Int]()
    for _ in range(n, parts.start):  # small-loop(the steps past the series before the first place asked)
        state = s.p.matmul(transition, state)
    for j in range(parts.start, parts.start + h):  # driver-loop: over the places asked, each forecast on the one before
        if j < n:
            steps.append(inside[j])
            continue
        var head = s.p.narrow(state, 1, 0, 1)
        steps.append(s.p.reshape(head, [series, 1]))
        state = s.p.matmul(transition, state)
    made.answer = s.p.join(steps, 1)
    return made^
