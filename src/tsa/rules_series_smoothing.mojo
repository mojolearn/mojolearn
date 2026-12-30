# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EXPONENTIAL SMOOTHING THROUGH ITS FIT (lane w1120, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)): the
statement `holtwinters` of the frame in tsa/rules_series.mojo for ExponentialSmoothing, whose fit estimates the smoothing
parameters AND the state its recurrence starts from, and which answers that state as `initial_state_` (lane w1116).

THE FIT (holtwinters/impl/internal/hw_estimate.mojo `_est_eval_plain`, `_est_step`; initialization_method='estimated', the
default). With theta = (alpha, beta, gamma, l0, b0, s_0 .. s_(f-1)), f the seasonal periods, the recurrence over every
observation t = 0 .. n - 1, the season ring at phase p = t mod f, is

    lt = l + b;   xhat = lt + s_p  (additive) or lt s_p (multiplicative);   e = y_t - xhat
    l' = alpha (y_t - s_p) + (1 - alpha) lt          | alpha (y_t / s_p) + (1 - alpha) lt
    b' = beta (l' - l) + (1 - beta) b
    s_p' = gamma (y_t - l') + (1 - gamma) s_p        | gamma (y_t / l') + (1 - gamma) s_p

and the objective is the sum of e^2, which a Levenberg-Marquardt search minimises over theta with alpha, beta and gamma
clamped to [0, 1] (holtwinters/impl/internal/hw_utils.mojo `bound_device`: a clamped parameter holds the bound's own
number, which `series_bound_mark` reads bit for bit). The fit works in units of a power of two of the series' largest
value and writes `initial_state_`, `sse_` and the components back in the series' own units, and every step above is
homogeneous in (y, l, b, s), so the statement is the same recurrence in the series' own units and its objective is `sse_`.

THE GAUGE (the output's doc, and audit w1116a: "the search's own gauge, not normalized"). The objective has an exact flat
direction: with an additive season l0 + c, b0, s_j - c leaves every xhat, and so the whole objective and every forecast,
unchanged (a multiplicative season has the matching direction l0 c, b0 c, s_j / c). The Hessian is therefore singular
along it, and the rule FIXES THE GAUGE before it inverts: the LAST season of the initial state is held at the number the
fit left, and the implicit function theorem is taken in the others. The answers this rule serves do not move along that
direction, so their gradient is the same in every gauge.

WHAT IT SERVES: predict (in-sample), forecast, score, and get_trend with an additive season. REFUSED IN WORDS: get_level
and get_season (and get_trend of a multiplicative season), whose own value moves along the flat direction above, so the
data do not determine it; initialization_method='cuml', whose initial state is a decomposition of the first periods and
no fitted parameter; predict past the end of the series (its answer is then part forecast); a batch of more than one
series (the methods answer time first, which the frame reads series first); a seasonal_periods below 2.

IDENTITY: session operations in one order, float32. THE COST: as the frame's (tsa/rules_series.mojo THE COST); the loops
here are over the observations and the forecast's steps, when the rule is bound. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RULE_LE
from autograd.function_rule_state import RuleStatement
from autograd.member_rules_series_kit import SeriesMade, SeriesPars, series_bound_mark, series_marks
from autograd.member_rules_series_kit import series_num as _num, series_par as _par, series_text_whole
from autograd.member_rules_series_kit import SERIES_WIDE as _WIDE

#: holtwinters/impl/internal/hw_utils.mojo STMP_EPS, restated (this module compiles nothing of that implementation): below
#: it a multiplicative season is replaced by the number itself in the fit, which is not differentiated
comptime _SEASON_EPS = Float32(1.0e-6)


def smoothing_words(owner: String) -> String:
    """What the refusal of a backward through one of its methods adds ("" for another class). Error path only."""
    if owner != "ExponentialSmoothing":
        return String("")
    return String(". The rule of predict (in-sample steps), forecast, score and, with an additive season, get_trend "
                  + "gives the gradient in the series the model was made with, by the implicit function theorem at the "
                  + "fitted smoothing parameters and initial state, for initialization_method='estimated', one series, "
                  + "seasonal_periods of 2 or more. get_level and get_season have none: their own value moves along a "
                  + "direction the fit's objective is flat in (the level and the seasons trade a constant), so the data "
                  + "do not determine it; with initialization_method='cuml' the initial state is a decomposition of the "
                  + "first periods and no fitted parameter")


def _additive(call: RuleCall) raises -> Bool:
    """Whether the season is additive, by the setting as a word or as its own code (holtwinters/impl/tsa/
    holtwinters_params.mojo SEASONAL_ADDITIVE 0, MULTIPLICATIVE 1)."""
    if not call.is_text("seasonal"):
        return call.whole("seasonal", 0) == 0
    var word = call.text("seasonal", String("additive"))
    return word != "multiplicative" and word != "mul"


def _estimated(call: RuleCall) raises -> Bool:
    """Whether the initial state is the fit's own (initialization_method='estimated', code 1), by the setting as a word
    or as its code."""
    if not call.is_text("initialization_method"):
        return call.whole("initialization_method", 1) != 0
    return call.text("initialization_method", String("estimated")) == "estimated"


def _member_of(call: RuleCall) raises -> String:
    var dot = call.name.rfind(".")
    return String(call.name[byte=dot + 1:]) if dot > 0 else String("")


def smoothing_layout(call: RuleCall, n: Int, mut names: List[String], mut widths: List[Int], mut free_at: List[Int],
                     mut why: String) raises -> Bool:
    """What the statement reads of the state and which of its numbers the search moved: the three smoothing parameters
    and the initial state but its LAST season, which the rule holds as the gauge (module note THE GAUGE)."""
    if not _estimated(call):
        why = String("the fit was made with initialization_method='cuml', whose initial state is a decomposition of the ")
        why += String("first start_periods seasons and no parameter of the objective: fit with 'estimated' for the rule")
        return False
    var f = call.whole("seasonal_periods", 2)
    if f < 2 or n < f + 2:
        return False
    var member = _member_of(call)
    if member == "get_level" or member == "get_season" or (member == "get_trend" and not _additive(call)):
        why = String("the value of ") + member + " moves along a direction the fit's objective is flat in (the level "
        why += String("and the seasons trade a constant, which leaves every prediction), so the series do not determine ")
        why += String("it: the gradient of predict, forecast and score is served")
        return False
    names.append(String("alpha_"))
    widths.append(1)
    names.append(String("beta_"))
    widths.append(1)
    names.append(String("gamma_"))
    widths.append(1)
    names.append(String("initial_state_"))
    widths.append(f + 2)
    free_at.append(0)
    free_at.append(_WIDE)
    free_at.append(2 * _WIDE)
    free_at.append(3 * _WIDE)      # the initial level
    free_at.append(3 * _WIDE + 1)  # the initial trend
    for j in range(f - 1):  # small-loop(the initial seasons but the last, which is the gauge)
        free_at.append(3 * _WIDE + 2 + j)
    return True


def smoothing_series(call: RuleCall, mut s: RuleStatement, rows: Int, pars: SeriesPars, n: Int,
                     h: Int) raises -> SeriesMade:
    """The fit's objective and the method's answer (module note THE FIT)."""
    var made = SeriesMade()
    var f = call.whole("seasonal_periods", 2)
    var member = _member_of(call)
    # the methods answer TIME FIRST, (steps, series), which the frame reads as one row a series: one series only
    if f < 2 or n < f + 2 or s.p.dim(rows, 0) != 1:
        return made^
    var additive = _additive(call)
    var alpha = _par(s, pars, 0, 0)
    var beta = _par(s, pars, 1, 0)
    var gamma = _par(s, pars, 2, 0)
    # alpha, beta and gamma are clamped to [0, 1] by the search (`bound_device`), so a parameter it left on a bound holds
    # that bound's own number and the frame holds it there
    var marks = List[Int](length=len(pars.free_at), fill=-1)
    series_bound_mark(s, pars, 0, 0, alpha, Float32(0), Float32(1), True, True, marks)
    series_bound_mark(s, pars, 1, 0, beta, Float32(0), Float32(1), True, True, marks)
    series_bound_mark(s, pars, 2, 0, gamma, Float32(0), Float32(1), True, True, marks)
    made.held = series_marks(s, marks, s.p.dim(rows, 0))
    var one = _num(s, 1.0)
    var oma = s.p.sub(one, alpha)
    var omb = s.p.sub(one, beta)
    var omg = s.p.sub(one, gamma)
    var level = _par(s, pars, 3, 0)
    var trend = _par(s, pars, 3, 1)
    var ring = List[Int]()
    for j in range(f):  # small-loop(the initial seasons)
        ring.append(_par(s, pars, 3, 2 + j))
    var sse = -1
    var guarded = -1  # (a multiplicative season at or below the fit's own floor, which it replaces: not differentiated)
    var preds = List[Int]()
    var trends = List[Int]()
    var seasons = List[Int]()
    var phase = 0
    for t in range(n):  # driver-loop: over the observations, each state on the one before
        var y = s.p.narrow(rows, 1, t, 1)
        var season = ring[phase]
        var lt = s.p.add(level, trend)
        var xhat = s.p.add(lt, season) if additive else s.p.mul(lt, season)
        var e = s.p.sub(y, xhat)
        var square = s.p.mul(e, e)
        sse = square if sse < 0 else s.p.add(sse, square)
        var ysp = s.p.sub(y, season) if additive else s.p.div(y, season)
        var moved = s.p.add(s.p.mul(alpha, ysp), s.p.mul(oma, lt))
        var risen = s.p.add(s.p.mul(beta, s.p.sub(moved, level)), s.p.mul(omb, trend))
        var ylv = s.p.sub(y, moved) if additive else s.p.div(y, moved)
        var turned = s.p.add(s.p.mul(gamma, ylv), s.p.mul(omg, season))
        if not additive:
            var size = s.p.abs(season)
            var floor_ = s.p.number(size, _SEASON_EPS)
            var low = s.p.compare(RULE_LE, size, floor_)
            guarded = low if guarded < 0 else s.p.add(guarded, low)
        ring[phase] = turned
        level = moved
        trend = risen
        preds.append(xhat)
        trends.append(risen)
        seasons.append(turned)
        phase += 1
        if phase >= f:
            phase = 0
    if guarded >= 0:
        s.refuse(guarded, String("a multiplicative season is at or below the floor the fit replaces it by (1e-6), where "
                                 + "the recurrence is not the one stated here"))
    made.loss = sse
    # (a tenth of the objective: the search stops where it falls by less than 1e-6 of itself, so a Newton step may still
    # take 1e-4 of it; the frame allows _SHORT of this measure)
    made.size = s.p.scale(sse, Float32(0.1))
    # the objective is in the square of the series' own unit: a small series whose squares about their mean are smaller
    # than the frame's absolute allowance would pass any fit, so the allowance is at most a hundredth of them
    var middle = s.mean(rows, [1])
    var about = s.p.sub(rows, middle)
    made.room = s.p.scale(s.p.sum(s.p.mul(about, about), [1]), Float32(0.01))
    if member == "score":
        made.answer = sse if h == 1 else -1
        return made^
    var steps = List[Int]()
    if member == "forecast":
        for i in range(h):  # small-loop(the forecast's steps)
            # (holtwinters/impl/internal/hw_forecast.mojo: level + (i + 1) trend of the LAST fitted row, and the season of
            # the last f rows at i mod f, in the order they were written)
            var grown = s.p.add(level, s.p.scale(trend, Float32(i + 1)))
            var season = seasons[n - f + (i % f)]
            steps.append(s.p.add(grown, season) if additive else s.p.mul(grown, season))
    elif member == "get_trend":
        if h != n - f:
            return made^
        for t in range(f, n):  # small-loop(the component rows, which begin at the seasonal period)
            steps.append(trends[t])
    else:
        # predict(start, end): the one-step predictions of the steps asked for, in-sample alone
        var start = series_text_whole(call, String("start"), 0)
        if start < 0:
            start += n
        var end = series_text_whole(call, String("end"), n)
        if end <= 0:
            end += n
        if start < 0 or end > n or end - start != h:
            return made^
        for t in range(start, end):  # small-loop(the steps asked for)
            steps.append(preds[t])
    made.answer = s.p.join(steps, 1) if len(steps) > 0 else -1
    return made^
