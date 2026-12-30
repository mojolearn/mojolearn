# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FORECAST THROUGH THE FIT THAT MADE IT (lane w1106d, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)): the
gradient of a forecaster's answer in the series it was fitted on, where the fit ends at a stationary point of an objective
that an optimizer minimised (Nelder-Mead, a quasi-Newton method). By the implicit function theorem at the fitted parameters,
never by the optimizer's iterations, as autograd/rules_implicit_fit.mojo does for the linear models; the objective here is a
recursion over the observations, so its derivatives are not written by hand: the deriver of autograd/function_rule_state.mojo
(`rule_pull`) is applied to the class's stated objective, and then ONCE MORE to what it wrote.

THE RULE. With y the series (S series of n observations; every series is fitted alone), theta the k fitted parameters the
optimizer moved, L(theta, y) the objective and F(theta, y) the answer (the forecast of h steps), and G the gradient of F:

    g(theta, y) = dL/dtheta = 0 at the fit,   H = dg/dtheta,   dtheta/dy = -H^-1 dg/dy
    to y:   (dF/dy)' G  -  (dg/dy)' u,   H u = (dF/dtheta)' G           (H is symmetric)

  g           `rule_pull` of the stated L in theta
  H           row j is `rule_pull` of g_j in theta: the deriver applied to the nodes it wrote itself (every adjoint it writes
              is one of the forms it accepts: sums, products, quotients, pads, slices, comparisons that are constants)
  (dg/dy)' u  `rule_pull` of u . g in y, u held
The series are independent, so every value of a statement is a column (S, 1), one row a series: the objective's sum over
the series has the gradient of each series in its own row, the Hessian is one (k, k) block a series, and the one solve is
of the block-diagonal system of all of them.

WHAT A CLASS STATES (`_layout`, `_series`): which numbers of its fitted state are the free parameters (the others are
constants: a setting the caller fixed), its objective and its forecast, as session operations over the columns of y. Each
is THE FIT'S OWN, read in the fit, with the file that holds it named beside the statement.

THE GUARD refuses in words, before a backward writes a gradient. It is computed from the statement itself, so that a
statement that is not what the fit minimised, or not what the forecast answers, refuses and never gives a wrong gradient:
  - THE FIT DID NOT END AT A STATIONARY POINT of the stated objective: the Newton decrement g' H^-1 g, which is twice what
    one Newton step would still lower the objective by, is above _SHORT of the objective's own size plus the class's
    stopping tolerance (`_Series.stop`: a hundred times the tolerance its optimizer stops at). A fit stopped by its iteration cap,
    a parameter held on its bound (the objective still falls across the bound) and a model the settings do not name all
    fail here. The measure does not depend on how a parameter is scaled.
  - THE HESSIAN IS SINGULAR to float32 (its smallest singular value under max(n, S k) epsilon times its largest), or holds a
    value that left float32's range.
  - THE STATED FORECAST IS NOT THE ANSWER (apart by more than _LOOSE of the answer's size): a model chosen for the series by
    a search, a seasonal decomposition a test decided on.
  - the gradient itself is not a finite number.
The guard's own solve is given the identity where the Hessian cannot be solved, so its refusal is these words and never
the factorization's error.

MORE OF THE FRAME (lane w1106h; the classes' statements in member_rules_series_arima.mojo and beside it):
  - A PARAMETER THE OPTIMIZER HOLDS ON A BOUND (`_Series.held`, read from the fit's own exact record, a value equal bit
    for bit to the bound it clips to) does not move with the series: the rule is the implicit function theorem in the
    other parameters, exactly (strict complementarity: the objective's slope across the bound is not 0, so the
    parameter stays on it for every nearby series). The Newton decrement is measured in the others alone.
  - A FORWARD-DIFFERENCE GRADIENT (`_Series.step`, ARIMA's L-BFGS) is 0 half a step from the stationary point: the
    decrement such a point has, at most the step squared times the sum of the Hessian's sizes, is allowed for.
  - THE BOUNDS OF AN INTERVAL (outputs 1 and 2 of predict_interval and forecast_interval) are answers of the same kind:
    a class that states them (`_states_bounds`) states the bound as the forecast plus a quantile times a deviation made
    of the fitted parameters, and the frame differentiates it as it does the forecast.
  - forecast(y, h) and forecast_interval(y, h, ..), which fit and answer in one call, have the rule in the call's own y.

REFUSED BY NAME (`why`): a model, a trend or a season chosen for each series by a search (which one is kept is a discrete
choice; name the model); a series so long that the rule's program, which holds every step of the recursion and its
second derivatives, would pass _MOST_STEPS.

IDENTITY: session operations and one linalg.solve, in one order, float32: the same bits on the host column and every
vendor. THE COST: paid by a recorded call whose series requires a gradient, and by no other: the guard runs the objective,
its gradient and its Hessian once when the node is recorded (about 45 (k + 2) n small operations), the backward the same
and one more pass. Everything here runs when the rule is bound, once per node and set of shapes; the loops are over the
observations, the forecast's steps and the parameters. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import (
    RuleBuild, RuleCall, rule_mark, RULE_EQ, RULE_GE, RULE_GT, RULE_LT, RULE_NE, RULE_EPS,
)
from autograd.function_rule_state import RuleStatement, rule_pull
from autograd.function_rules_build import rule_prune
from autograd.member_rule_kit import member_kept, member_read, member_refuse
# lane w1106h: the words the classes' statements share, moved to the kit so that a class's module imports them without
# importing this frame (the names of this file are kept)
from autograd.member_rules_series_kit import SeriesPars as _Pars, SeriesMade as _Series
from autograd.member_rules_series_kit import series_par as _par, series_num as _num, series_given as _given
from autograd.member_rules_series_kit import SERIES_WIDE as _WIDE, SERIES_STOP_SIMPLEX as _STOP_SIMPLEX
from autograd.member_rules_series_kit import SERIES_MODEL_MARK, series_bound_mark, series_marks, series_text_numbers
from autograd.member_rules_series_bounds import series_bounds, smoothing_spreads, theta_spreads
from autograd.member_rules_series_arima import arima_layout, arima_series, arima_words
from autograd.member_rules_series_garch import garch_layout, garch_series, garch_words
from autograd.member_rules_series_components import components_layout, components_series, components_words

#: what a forecaster's fit was given, beside autograd/member_rules_fit.mojo MEMBER_FIT_* (0 to 2) and
#: autograd/rules_implicit_fit.mojo's (3 to 5): the series y alone. The tensor is the node's last input
#: (autograd/ops_api.mojo `_member_take`)
comptime MEMBER_FIT_Y = 6

# the session's operation codes the kit has no method for (autograd/ops_api.mojo OPS_*)
comptime _POW = 65
comptime _CUMSUM = 75

#: a Newton step may still lower the objective by this part of its own size (module note THE GUARD)
comptime _SHORT = Float32(1.0e-3)
#: the stated forecast and the answer may differ by this part of the answer's size
comptime _LOOSE = Float32(0.01)
comptime _FLOOR = Float32(1.0e-6)
# (_STOP_SIMPLEX, the simplex's tolerance, and _WIDE, a free parameter's word: autograd/member_rules_series_kit.mojo)
#: the most (observations) x (free parameters + 2) of one series: the program holds about 45 operations for each, so this
#: is about one and a half million operations bound once and run at each recorded call. From the cost alone
comptime _MOST_STEPS = 32768

comptime _WORDS = "the fit did not end at a stationary point of its objective to its own tolerance (it stopped at its iteration cap, or a parameter lies on its bound), or the objective's second derivatives in the fitted parameters are singular there, or the forecast is not the one the model the settings name gives (a model or a seasonal decomposition chosen for the series), or a value left float32's range: the implicit function theorem gives the fitted parameters no derivative"


def series_serves(word: String) -> Bool:
    """Whether statement `word` of autograd/member_rules.mojo MEMBER_RULES is this module's."""
    return word == "theta" or word == "smoothing" or word == "arima" or word == "garch" or word == "components"


def _states_bounds(word: String) -> Bool:
    """Whether statement `word` states the bounds of an interval (outputs 1 and 2) beside the forecast (lane w1106h)."""
    return word == "arima" or word == "theta" or word == "smoothing"


def member_series_words(name: String) -> String:
    """What the refusal of a backward through a forecaster's method adds ("" for another class). Error path only."""
    var dot = name.find(".")
    var owner = String(name[byte=:dot]) if dot > 0 else name.copy()
    var other = arima_words(owner)  # lane w1106h: ARIMA, AutoARIMA
    if other.byte_length() > 0:
        return other^
    var of_garch = garch_words(owner)  # lane w1106h: GARCH
    if of_garch.byte_length() > 0:
        return of_garch^
    var of_components = components_words(owner)  # lane w1106h: UnobservedComponents
    if of_components.byte_length() > 0:
        return of_components^
    if (owner != "Theta" and owner != "OptimizedTheta" and owner != "DynamicTheta" and owner != "DynamicOptimizedTheta"
            and owner != "AutoTheta" and owner != "ETS"):
        return String("")
    return String(". The rule of predict(h) and forecast(y, h), and of the forecasts predict_interval(h, level) and "
                  + "forecast_interval(y, h, level) answer, gives the gradient in the series fitted, by the implicit "
                  + "function theorem at the fitted parameters, for the model the settings name, or the one a search "
                  + "kept where every series of the state kept the same (AutoTheta without a model, an ETS with a 'Z' or "
                  + "damped=None), on a "
                  + "series the fit did not deseasonalise by its own test. The bounds of an interval have the rule too: a "
                  + "theta model's on five observations or more, an ETS model's with additive errors and no "
                  + "multiplicative trend; the fitted values' and the other models' bounds have none")


struct _EtsSpec(Copyable, Movable):
    """An ETS model the settings name: multiplicative errors, the trend (0 none, 1 additive, 2 multiplicative), damped,
    the season (0 none, 1 additive, 2 multiplicative) and its period."""
    var err_m: Bool
    var trend: Int
    var damped: Bool
    var season: Int
    var m: Int

    def __init__(out self):
        self.err_m = False
        self.trend = 0
        self.damped = False
        self.season = 0
        self.m = 1


# ================================================================================================ the frame
def member_series_rule(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
    """The programs of forecaster statement `word` into `r`; False: no rule for this call. `given`: what the state was
    fitted on ("@fit": MEMBER_FIT_Y for the series alone), 0 for a state that depends on no tensor."""
    if state < 0 or call.complex:
        return False
    if call.output != 0 and not _states_bounds(word):  # (lane w1106h: the bounds of an interval, outputs 1 and 2)
        return False
    # the series: the call's own y, or the one the state was fitted on (the node's last input)
    var y_in = call.array("y")
    if y_in < 0:
        if given != MEMBER_FIT_Y:
            return False
        y_in = len(call.in_shapes) - 1
    elif given != 0:
        return False
    var rank = call.in_shapes[y_in].ndim
    if call.in_ids[y_in] or rank < 1 or rank > 2:
        return False
    var series = call.in_shapes[y_in].d[0] if rank == 2 else 1
    var n = call.in_shapes[y_in].d[rank - 1]
    if series < 1 or n < 1 or call.out_shape.count() % series != 0:
        return False
    var h = call.out_shape.count() // series
    if h < 1:
        return False
    var names = List[String]()
    var widths = List[Int]()
    var free_at = List[Int]()
    var why = String("")
    if not _layout(call, word, n, names, widths, free_at, why):
        if why.byte_length() == 0:
            return False
        member_refuse(r, why)
        return True
    var k = len(free_at)
    if n * (k + 2) > _MOST_STEPS:
        member_refuse(r, String("the series has ") + String(n) + " observations and the fit " + String(k)
                      + " free parameters: the rule's program holds every step of the fit's recursion and its second "
                      + "derivatives, and would pass " + String(_MOST_STEPS) + " (observations times parameters + 2)")
        return True
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, r, side, state, y_in, names, widths, series)
        var rows = s.p.reshape(s.given[0], [series, n])
        var pars = _Pars(s.others, free_at)
        if k > 0:
            var columns = List[Int]()
            for j in range(k):  # small-loop(the free parameters)
                var held = s.others[free_at[j] // _WIDE]
                var column = s.p.narrow(held, 1, free_at[j] % _WIDE, 1)
                columns.append(column)
            pars.free = s.p.join(columns, 1)
        var m = _series(call, s, word, rows, pars, n, h)
        if m.answer < 0 or (k > 0 and m.loss < 0):
            return False
        var answer = s.p.reshape(m.answer, [series, h])
        var one = s.p.full([series, 1], Float32(1))
        var flags = List[Int]()
        var slope = -1   # g, (S, k)
        var system = -1  # H of every series, (S k, S k)
        # lane w1106h: THE PARAMETERS THE OPTIMIZER HOLDS ON A BOUND (`_Series.held`, the fit's own exact record) do not
        # move with the series: `on_bound` (S, k) is 1.0 at them, `keep` 0.0 at them and 1.0 at the others, constants; the gradient of the
        # objective, the Hessian's rows and columns and the right side are taken in the others alone, and a held
        # parameter's row of the system is the identity's, so that the one solve answers 0 for it
        var keep = -1
        var on_bound = -1
        if k > 0:
            var by_fit: List[Int] = [pars.free]
            slope = rule_pull(s, m.loss, one, by_fit)[0]
            if slope < 0:
                return False
            if m.held >= 0:
                # (a parameter on a bound stays there only where the objective rises INTO the box: +1 marks a lower
                # bound, -1 an upper one, so slope x mark is not below 0 there. One on a bound from which the objective
                # still falls inward is taken as free: the decrement then holds it, and refuses a fit that stopped short)
                var outward = s.p.mul(slope, m.held)
                var level = s.p.number(outward, Float32(0))
                var stays = s.p.compare(RULE_GE, outward, level)
                var marked = s.p.abs(m.held)
                on_bound = s.p.mul(stays, marked)
                var ones = s.p.full([series, k], Float32(1))
                keep = s.p.sub(ones, on_bound)
                slope = s.p.mul(slope, keep)
            system = _hessian(s, slope, pars.free, series, k, on_bound, keep)
            if side == 1:
                system = _settled(s, system, slope, m, series, k, n, flags)
        var g = s.p.reshape(s.g, [series, h])
        var both: List[Int] = [rows]
        if k > 0:
            both.append(pars.free)
        var first = rule_pull(s, answer, g, both)
        var total = first[0]
        if k > 0 and first[1] >= 0:
            var across = first[1]
            if keep >= 0:
                across = s.p.mul(across, keep)
            var right = s.p.reshape(across, [series * k, 1])
            if side == 1:
                right = _clean(s, right, flags)
            var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
            var u = s.p.call(String("linalg.solve"), [system, right], members, [series * k, 1])
            var shaped = s.p.reshape(u, [series, k])
            var still = s.hold(shaped)
            var weighted = s.p.mul(still, slope)
            var along = s.p.sum(weighted, [1])
            var by_rows: List[Int] = [rows]
            var mixed = rule_pull(s, along, one, by_rows)[0]
            if mixed >= 0:
                var less = s.p.scale(mixed, Float32(-1))
                total = less if total < 0 else s.p.add(total, less)
        if side == 0:
            var back = -1
            if total >= 0:
                back = s.p.reshape(total, call.in_shapes[y_in].dims())
            swap(s.p, r.backward)
            if back >= 0:
                r.give(y_in, back)
            r.pruned = True
            r.failed = String("the solve with the second derivatives of the fit's objective failed")
            continue
        if total >= 0:
            _ = _clean(s, total, flags)
        # the stated forecast is the answer
        var told = s.p.reshape(s.answer, [series, h])
        var apart = s.p.sub(answer, told)
        var gap = s.p.abs(apart)
        var sizes = s.p.abs(told)
        var most = s.p.worst(sizes)
        var wide = s.p.reshape(most, [1, 1])
        var beside = s.p.add(sizes, wide)
        var allowed = s.p.scale(beside, _LOOSE)
        var least_gap = s.p.number(allowed, _FLOOR)
        var bound = s.p.add(allowed, least_gap)
        var off = s.p.compare(RULE_GT, gap, bound)
        flags.append(s.p.worst(off))
        for j in range(len(s.flags)):  # small-loop(the statement's own conditions)
            flags.append(s.flags[j])
        swap(s.p, r.guard)
        var bad_answers = r.bad_answer(False)
        flags.append(r.guard.worst(bad_answers))
        var all = r.guard.join(flags, 0)
        var words = String(_WORDS)
        if s.words.byte_length() > 0:
            words += String(", or ") + s.words
        r.refuse_if(all, words)
        rule_prune(r.guard.p)
    return True


def _opened(call: RuleCall, mut r: RuleBuild, side: Int, state: Int, y_in: Int, names: List[String], widths: List[Int],
            series: Int) raises -> RuleStatement:
    """The statement of the backward (`side` 0: the series, the answer and the state's attributes are kept, the incoming
    gradient follows) or of the guard (1), whose program it takes from `r` until the frame gives it back. Its one array is
    the series; `others` are the state's attributes `names`, each (series, width)."""
    var keys: List[String] = [String("y")]
    var inputs: List[Int] = [y_in]
    var own = RuleCall(call.name, call.keys, call.values, keys, inputs, call.in_shapes, call.in_ids, call.out_shape, 0, False)
    own.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    var s = RuleStatement(own, side)
    s.needs.append(r.wants(y_in))
    if side == 0:
        s.given.append(r.keep_input(y_in))
        s.answer = r.keep_answer()
        for j in range(len(names)):  # small-loop(the attributes: one or two)
            var held = member_read(r.forward, call, state, names[j], [series, widths[j]])
            s.others.append(member_kept(r, held))
        s.g = r.gradient()
        swap(s.p, r.backward)
        return s^
    s.given.append(y_in)
    s.answer = r.n
    for j in range(len(names)):  # small-loop(as above)
        s.others.append(member_read(r.guard, call, state, names[j], [series, widths[j]]))
    swap(s.p, r.guard)
    s.g = s.p.full(call.out_shape.dims(), Float32(1))
    return s^


def _hessian(mut s: RuleStatement, slope: Int, free: Int, series: Int, k: Int, held: Int, keep: Int) raises -> Int:
    """H of every series as one block-diagonal matrix (series k, series k): row j of a series' block is the deriver's
    gradient of g_j in the free parameters (module note THE RULE). k passes of the deriver over the objective's nodes.
    `held`, `keep` (lane w1106h; -1 for a fit without bounds): `slope` is already 0 at a parameter the optimizer holds
    on a bound, so its row is; its column is taken out here and its diagonal is 1."""
    var one = s.p.full([series, 1], Float32(1))
    var by: List[Int] = [free]
    var rows = List[Int]()
    for j in range(k):  # small-loop(the free parameters)
        var part = s.p.narrow(slope, 1, j, 1)
        var row = rule_pull(s, part, one, by)[0]
        if row < 0:
            row = s.p.full([series, k], Float32(0))  # (g_j does not move with theta: a row of zeros, which the guard refuses)
        if keep >= 0:
            var free_columns = s.p.mul(row, keep)
            var on_bound = s.p.narrow(held, 1, j, 1)
            var unit = s.p.full([1, 1], Float32(1))
            var at_j = s.p.pad(unit, 1, j, k - 1 - j)
            var own = s.p.mul(on_bound, at_j)
            row = s.p.add(free_columns, own)
        rows.append(s.p.reshape(row, [series, 1, k]))
    var blocks = s.p.join(rows, 1)
    if series == 1:
        return s.p.reshape(blocks, [k, k])
    var spread = s.p.reshape(blocks, [series, k, 1, k])
    var unit = s.p.pattern(series, RULE_EQ)
    var same = s.p.reshape(unit, [series, 1, series, 1])
    var placed = s.p.mul(spread, same)
    return s.p.reshape(placed, [series * k, series * k])


def _clean(mut s: RuleStatement, v: Int, mut flags: List[Int]) raises -> Int:
    """Value `v` with 0 where it holds an infinity or a NaN, and one more flag for those places: what the guard hands a
    factorization that would raise on such a value (x - x is 0 for a finite x and a NaN for the others)."""
    var none = s.p.number(v, Float32(0))
    var itself = s.p.sub(v, v)
    var lost = s.p.compare(RULE_NE, itself, none)
    flags.append(s.p.worst(lost))
    return s.p.pick(lost, none, v)


def _settled(mut s: RuleStatement, system: Int, slope: Int, m: _Series, series: Int, k: Int, n: Int,
             mut flags: List[Int]) raises -> Int:
    """The guard's conditions on the fit (module note THE GUARD) into `flags`, and the matrix its solves are given: the
    Hessian, or the identity where the Hessian cannot be solved."""
    var size = series * k
    var held = _clean(s, system, flags)
    var values = s.p.call(String("linalg.svdvals"), [held], rule_mark(String("a"), 0), [size])
    var largest = s.p.largest(values, [0])
    var least = s.p.scale(largest, RULE_EPS * Float32(max(n, size)))
    var singular = s.p.compare(RULE_LT, values, least)
    var none = s.p.number(values, Float32(0))
    var empty = s.p.compare(RULE_EQ, values, none)  # (a matrix of zeros: its largest value is 0 too)
    var worst_singular = s.p.worst(singular)
    var worst_empty = s.p.worst(empty)
    var unsolved = s.p.add(worst_singular, worst_empty)
    flags.append(unsolved)
    var unit = s.p.pattern(size, RULE_EQ)
    var flag = s.p.reshape(unsolved, [1, 1])
    var safe = s.p.pick(flag, unit, held)
    # the Newton decrement of each series: g' H^-1 g
    var column = s.p.reshape(slope, [size, 1])
    var right = _clean(s, column, flags)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var step = s.p.call(String("linalg.solve"), [safe, right], members, [size, 1])
    var g_rows = s.p.reshape(right, [series, k])
    var step_rows = s.p.reshape(step, [series, k])
    var product = s.p.mul(g_rows, step_rows)
    var drop = s.p.sum(product, [1])
    var falls = s.p.abs(drop)
    var measure = s.p.abs(m.size)
    var part = s.p.scale(measure, _SHORT)
    var stop = s.p.number(part, m.stop)
    var allowed = s.p.add(part, stop)
    if m.step > Float32(0):
        # lane w1106h: AN OPTIMIZER WHOSE GRADIENT IS A FORWARD DIFFERENCE of step `m.step` stops where that difference is
        # 0, which is half a step from the objective's own stationary point in every parameter, in the coordinates the
        # optimizer works in. A point d from the minimum has the decrement d' H d, at most |d|_max^2 times the sum of
        # |H|; d is taken as a whole step in the stated parameters (twice the half step: the map from the optimizer's
        # coordinates to them has slopes of the order of 1), so the bound is 4 (step / 2)^2 = step^2 times that sum
        var sizes = s.p.abs(held)
        var by_series = s.p.reshape(sizes, [series, k * series * k])
        var summed = s.p.sum(by_series, [1])
        var slack = s.p.scale(summed, m.step * m.step)
        allowed = s.p.add(allowed, slack)
    var short = s.p.compare(RULE_GT, falls, allowed)
    flags.append(s.p.worst(short))
    return safe


# ================================================================================================ the classes
def _layout(call: RuleCall, word: String, n: Int, mut names: List[String], mut widths: List[Int], mut free_at: List[Int],
            mut why: String) raises -> Bool:
    """What statement `word` reads of the state (`names`, each of `widths` columns) and which columns the fit's optimizer
    moved (`free_at`); False: no rule for these settings, in the words `why` where it has some."""
    if word == "theta":
        return _theta_layout(call, names, widths, free_at, why)
    if word == "smoothing":
        return _ets_layout(call, n, names, widths, free_at, why)
    if word == "arima":
        return arima_layout(call, n, names, widths, free_at, why)
    if word == "garch":
        return garch_layout(call, n, names, widths, free_at, why)
    if word == "components":
        return components_layout(call, n, names, widths, free_at, why)
    return False


def _series(call: RuleCall, mut s: RuleStatement, word: String, rows: Int, pars: _Pars, n: Int, h: Int) raises -> _Series:
    """The statement `word`: the objective and the forecast of the series `rows` (S, n) at the parameters `pars`."""
    if word == "theta":
        return _theta(call, s, rows, pars, n, h)
    if word == "smoothing":
        return _ets(call, s, rows, pars, n, h)
    if word == "arima":
        return arima_series(call, s, rows, pars, n, h)
    if word == "garch":
        return garch_series(call, s, rows, pars, n, h)
    if word == "components":
        return components_series(call, s, rows, pars, n, h)
    return _Series()


# ---------------------------------------------------------------- the theta models (sequence/theta.mojo)
def _theta_model(call: RuleCall) -> Int:
    """The theta model the class or the setting names (0 STM, 1 OTM, 2 DSTM, 3 DOTM: sequence/theta.mojo), -1 where each
    series keeps the best of the four."""
    if call.name.startswith("Theta."):
        return 0
    if call.name.startswith("OptimizedTheta."):
        return 1
    if call.name.startswith("DynamicTheta."):
        return 2
    if call.name.startswith("DynamicOptimizedTheta."):
        return 3
    var at = call.at("model")
    if at < 0:
        # lane w1106h: THE MODEL THE SEARCH KEPT (model_, the rule's parameter "#texts model_"): which of the four a
        # series keeps is a discrete choice the fit made once; the rule is of the chosen model. One model for all the
        # series of the state: series that kept different ones have no one statement (-1, refused in words)
        return _theta_named(_kept_by_all(call))
    if not call.is_text("model"):
        var code = Int(call.values[at].number)
        return code if code >= 0 and code <= 3 else -1
    return _theta_named(call.text("model", String("")))


def _theta_named(name: String) -> Int:
    """A theta model's code by its name, -1 for another text."""
    if name == "STM":
        return 0
    if name == "OTM":
        return 1
    if name == "DSTM":
        return 2
    return 3 if name == "DOTM" else -1


def _kept_by_all(call: RuleCall) -> String:
    """The model every series of the state kept (the texts of model_, '|' between them: autograd/member_rule_marks.mojo
    `member_text_values`), "" where they kept different ones or the state told none."""
    var kept = call.text(String(SERIES_MODEL_MARK), String(""))
    var bar = kept.find("|")
    if bar < 0:
        return kept^
    var first = String(kept[byte=:bar])
    var rest = String(kept[byte=bar + 1:])
    while rest.byte_length() > 0:  # small-loop(the series of one state)
        var cut = rest.find("|")
        var one = String(rest[byte=:cut]) if cut >= 0 else rest.copy()
        if one != first:
            return String("")
        var left = String(rest[byte=cut + 1:]) if cut >= 0 else String("")
        rest = left^
    return first^


def _theta_layout(call: RuleCall, mut names: List[String], mut widths: List[Int], mut free_at: List[Int],
                  mut why: String) raises -> Bool:
    """A theta fit's info row (sequence/theta.mojo `op_theta`: level, alpha, theta, mse, model, decomposed,
    multiplicative, iterations) holds the parameters the forecast used, fixed or fitted; the optimizer moved the level
    and alpha where the caller gave none, and theta in the optimised models alone (`op_theta`: `ol`, `oa`, `ot`)."""
    var model = _theta_model(call)
    if model < 0:
        why = String("which of the four theta models a series keeps is a search over them, a discrete choice, and the ")
        why += "series of this fit kept different ones (or the state told none): the rule is of one model, so fit one "
        why += "estimator a series, or name the model (model='STM', 'OTM', 'DSTM' or 'DOTM', or the class of that model)"
        return False
    names.append(String("info_"))
    widths.append(8)
    if not _given(call, String("initial_smoothed")):
        free_at.append(0)
    if not _given(call, String("alpha")):
        free_at.append(1)
    if (model == 1 or model == 3) and not _given(call, String("theta")):
        free_at.append(2)
    return True


def _theta(call: RuleCall, mut s: RuleStatement, rows: Int, pars: _Pars, n: Int, h: Int) raises -> _Series:
    """sequence/theta.mojo `theta_run_reg` and `theta_forecast_reg`, one recursion over the observations and then the
    forecast's steps: mu_i = level + (1 - 1/theta) (A (1 - alpha)^i + B (1 - (1 - alpha)^(i + 1)) / alpha), the level
    smoothed by alpha, A and B the line through the series (the standard models) or through its first i values (the
    dynamic ones). The objective is the sum of the squared one-step errors from the fourth observation on; the fit
    divides it by the mean absolute observation, which no parameter moves."""
    var made = _Series()
    var model = _theta_model(call)
    if model < 0 or n < 4:
        return made
    # lane w1106h: a bound of the interval (outputs 1 and 2: each step's bound at each level asked, the levels in
    # their order; autograd/member_rules_series_bounds.mojo). `h` is then the steps times the levels
    var levels = List[Float64]()
    var ahead = h
    if call.output != 0:
        levels = series_text_numbers(call, String("level"))
        if call.output > 2 or len(levels) == 0 or h % len(levels) != 0 or n < 5:
            return made
        ahead = h // len(levels)
    var errors = List[Int]()
    var dynamic = model >= 2
    var level = _par(s, pars, 0, 0)
    var alpha = _par(s, pars, 0, 1)
    var theta = _par(s, pars, 0, 2)
    var one = _num(s, 1.0)
    var inverse = s.p.reciprocal(theta)
    var k = s.p.sub(one, inverse)
    var oma = s.p.sub(one, alpha)
    var y0 = s.p.narrow(rows, 1, 0, 1)
    var a_n = y0
    var b_n = -1  # (the dynamic models start from a slope of 0)
    var my = y0
    if not dynamic:
        var total = s.p.sum(rows, [1])
        var ym = s.p.scale(total, Float32(1.0 / Float64(n)))
        var ones = s.p.full([1, n], Float32(1))
        var shape = s.p.shapes[ones]
        var places = s.p.node(_CUMSUM, [ones], [1, 0, 0], List[Float32](), shape)  # 1, 2, .., n
        var timed = s.p.mul(rows, places)
        var weighted = s.p.sum(timed, [1])
        var wa = s.p.scale(weighted, Float32(1.0 / Float64(n)))
        var twice = s.p.scale(wa, Float32(2))
        var less = s.p.scale(ym, Float32(n + 1))
        var apart = s.p.sub(twice, less)
        b_n = s.p.scale(apart, Float32(6.0 / Float64(n * n - 1)))
        var half = s.p.scale(b_n, Float32(Float64(n + 1) / 2.0))
        a_n = s.p.sub(ym, half)
    var first = s.p.mul(alpha, y0)
    var kept = s.p.mul(oma, level)
    var lev = s.p.add(first, kept)
    var pw = oma  # (1 - alpha)^i at i = 1
    var sse = -1
    var steps = List[Int]()
    for i in range(1, n + ahead):  # driver-loop: over the observations, then the forecast's steps, each on the one before
        var pw1 = s.p.mul(pw, oma)
        var trend = s.p.mul(a_n, pw)
        if b_n >= 0:
            var rest = s.p.sub(one, pw1)
            var risen = s.p.mul(b_n, rest)
            var grown = s.p.div(risen, alpha)
            trend = s.p.add(trend, grown)
        var turned = s.p.mul(k, trend)
        var mu = s.p.add(lev, turned)
        var yi = mu  # (a forecast's step is updated with its own value)
        if i < n:
            yi = s.p.narrow(rows, 1, i, 1)
            if i >= 3:
                var e = s.p.sub(yi, mu)
                errors.append(e)
                var square = s.p.mul(e, e)
                sse = square if sse < 0 else s.p.add(sse, square)
        else:
            steps.append(mu)
        var taken = s.p.mul(alpha, yi)
        var left = s.p.mul(oma, lev)
        lev = s.p.add(taken, left)
        if dynamic:
            var before = s.p.scale(my, Float32(i))
            var added = s.p.add(before, yi)
            var my2 = s.p.scale(added, Float32(1.0 / Float64(i + 1)))
            var gap = s.p.sub(yi, my)
            var b2 = s.p.scale(gap, Float32(6.0 / Float64(i + 1)))
            if b_n >= 0:
                var carried = s.p.scale(b_n, Float32(i - 1))
                b2 = s.p.add(carried, b2)
            b_n = s.p.scale(b2, Float32(1.0 / Float64(i + 2)))
            var lift = s.p.scale(b_n, Float32(Float64(i + 2) / 2.0))
            a_n = s.p.sub(my2, lift)
            my = my2
        pw = pw1
    # a series the fit deseasonalised by its own test (the info row's word 5) is another series than the one stated here
    var info = pars.others[0]
    var word = s.p.narrow(info, 1, 5, 1)
    var none = s.p.number(word, Float32(0))
    var split = s.p.compare(RULE_NE, word, none)
    s.refuse(split, String("the fit took a season out of the series by its own test (season_length of 4 or more), which "
                           + "the rule does not state"))
    # the fit's own objective: over the mean absolute observation, at least 1e-10 (`theta_run_reg`), which no parameter
    # moves. Held: at the stationary point its slope in y multiplies a gradient that is 0
    var sizes = s.p.abs(rows)
    var summed = s.p.sum(sizes, [1])
    var mean_size = s.p.scale(summed, Float32(1.0 / Float64(n)))
    var least = _num(s, 1.0e-10)
    var floored = s.most_of(mean_size, least)
    var unit = s.hold(floored)
    made.loss = s.p.div(sse, unit)
    made.size = made.loss
    made.answer = s.p.join(steps, 1)
    if call.output != 0:
        var spreads = theta_spreads(s, errors, alpha, oma, k, n, ahead, dynamic)
        made.answer = -1
        if len(spreads) == ahead:
            made.answer = series_bounds(s, steps, spreads, levels, call.output == 1)
    return made


# ---------------------------------------------------------------- exponential smoothing (sequence/ets.mojo)
def _ets_kept(name: String, mut spec: _EtsSpec) -> Bool:
    """The model of the name a fit reports, "ETS(E,T,S)" with E and S one letter (A, M; N for no season) and T one of N,
    A, M, Ad, Md (a damped trend), into `spec`; False for another text."""
    var view = name.as_bytes()
    var size = len(view)
    if size < 10 or not name.startswith("ETS(") or Int(view[size - 1]) != ord(")") or Int(view[5]) != ord(","):
        return False
    var rest = String(name[byte=6:size - 1])  # "T,S"
    var comma = rest.find(",")
    var tail = rest.as_bytes()
    if comma < 1 or comma > 2 or len(tail) != comma + 2:
        return False
    spec.err_m = Int(view[4]) == ord("M")
    spec.trend = 1 if Int(tail[0]) == ord("A") else (2 if Int(tail[0]) == ord("M") else 0)
    spec.damped = spec.trend != 0 and comma == 2 and Int(tail[1]) == ord("d")
    var season = Int(tail[comma + 1])
    spec.season = 1 if season == ord("A") else (2 if season == ord("M") else 0)
    return True


def _ets_spec(call: RuleCall, n: Int, mut why: String) raises -> _EtsSpec:
    """The model the settings name; `why` not empty: a letter 'Z' or damped=None, each series' own choice."""
    var spec = _EtsSpec()
    var letters = call.text("model", String("AAN"))
    var view = letters.as_bytes()
    if len(view) != 3:
        why = String("the model is not three letters")
        return spec
    var chosen = String("the error, the trend or the season is chosen for each series by a search ('Z', or damped=None), a ")
    chosen += "discrete choice, and the series of this fit kept different models (or the state told none): the rule is "
    chosen += "of one model, so fit one estimator a series, or name the model"
    var searched = Int(view[0]) == ord("Z") or Int(view[1]) == ord("Z") or Int(view[2]) == ord("Z")
    if not searched:
        spec.err_m = Int(view[0]) == ord("M")
        spec.trend = 1 if Int(view[1]) == ord("A") else (2 if Int(view[1]) == ord("M") else 0)
        spec.season = 1 if Int(view[2]) == ord("A") else (2 if Int(view[2]) == ord("M") else 0)
        searched = spec.trend != 0 and call.named("damped") and call.at("damped") < 0
        spec.damped = spec.trend != 0 and call.truth("damped", True)
    if searched:
        # lane w1106h: THE MODEL THE SEARCH KEPT (model_, "ETS(M,Ad,N)": the rule's parameter "#texts model_"): the
        # rule is of the chosen model, one for all the series of the state
        if not _ets_kept(_kept_by_all(call), spec):
            why = chosen.copy()
            return spec
    spec.m = max(call.whole("season_length", 1), 1)
    # (the fit drops the season of a series that is not longer than one period: sequence/xseq_forecast_run.mojo
    # `forecast_run_ets_season`)
    if spec.season != 0 and (n <= spec.m or spec.m < 2):
        spec.season = 0
    if spec.season == 0:
        spec.m = 1
    return spec


def _ets_layout(call: RuleCall, n: Int, mut names: List[String], mut widths: List[Int], mut free_at: List[Int],
                mut why: String) raises -> Bool:
    """An ETS fit's info row (sequence/ets.mojo `ets_fit_close`: alpha, beta, phi, l0, b0, lik, iterations, count, gamma,
    0) and its initial seasonal states. The optimizer moved (`ets_fit_open`): each smoothing parameter the caller did not
    fix and the model has, the initial level, the initial trend, and the first m - 1 seasonal states (the last is what
    they leave of 0, or of m)."""
    var spec = _ets_spec(call, n, why)
    if why.byte_length() > 0:
        return False
    names.append(String("info_"))
    widths.append(10)
    if not _given(call, String("alpha")):
        free_at.append(0)
    if spec.trend != 0 and not _given(call, String("beta")):
        free_at.append(1)
    if spec.season != 0 and not _given(call, String("gamma")):
        free_at.append(8)
    if spec.damped and not _given(call, String("phi")):
        free_at.append(2)
    free_at.append(3)
    if spec.trend != 0:
        free_at.append(4)
    if spec.season != 0:
        names.append(String("seasonal_states_"))
        widths.append(spec.m)
        for j in range(spec.m - 1):  # small-loop(the free seasonal states)
            free_at.append(_WIDE + j)
    return True


def _ets(call: RuleCall, mut s: RuleStatement, rows: Int, pars: _Pars, n: Int, h: Int) raises -> _Series:
    """sequence/ets.mojo `ets_calc` (Calc) and `ets_forecast`: the one-step forecast f = (l + phi b) + s, or with products
    where the trend or the season multiplies; the error e = y - f, or (y - f) / f; the level, the trend and the season
    each moved toward what the observation says of it. The objective is n log(sum e^2), plus 2 sum log|f| for
    multiplicative errors."""
    var made = _Series()
    var why = String("")
    var spec = _ets_spec(call, n, why)
    if why.byte_length() > 0:
        return made
    # lane w1106h: a bound of the interval (outputs 1 and 2), stated for additive errors without a multiplicative trend
    # (autograd/member_rules_series_bounds.mojo); `h` is then the steps times the levels
    var levels = List[Float64]()
    var ahead = h
    if call.output != 0:
        levels = series_text_numbers(call, String("level"))
        if (call.output > 2 or len(levels) == 0 or h % len(levels) != 0 or spec.err_m or spec.trend == 2
                or spec.season == 2):
            return made
        ahead = h // len(levels)
    var alpha = _par(s, pars, 0, 0)
    var beta = _par(s, pars, 0, 1)
    var phi = _par(s, pars, 0, 2)
    var gamma = _par(s, pars, 0, 8)
    var l = _par(s, pars, 0, 3)
    var b = _par(s, pars, 0, 4)
    # lane w1106h: a smoothing parameter Nelder-Mead left on a bound of its box (sequence/ets.mojo `ets_fit_open`: alpha
    # in [1e-4, 0.9999], beta and gamma from 1e-4, phi in [0.8, 0.98]) holds the bound's own number, and the frame takes
    # the rule in the others. beta's and gamma's upper bounds are made of the starting alpha by float32 operations no
    # rule replays bit for bit: a fit that ends on one is refused by the frame's guard, as before
    var marks = List[Int](length=len(pars.free_at), fill=-1)
    series_bound_mark(s, pars, 0, 0, alpha, Float32(1.0e-4), Float32(0.9999), True, True, marks)
    series_bound_mark(s, pars, 0, 1, beta, Float32(1.0e-4), Float32(0), True, False, marks)
    series_bound_mark(s, pars, 0, 8, gamma, Float32(1.0e-4), Float32(0), True, False, marks)
    series_bound_mark(s, pars, 0, 2, phi, Float32(0.8), Float32(0.98), True, True, marks)
    made.held = series_marks(s, marks, s.p.dim(rows, 0))
    var ratio = -1
    if spec.trend != 0:
        ratio = s.p.div(beta, alpha)
    # the seasonal states in order, state j at ring[(head + j) % m]
    var ring = List[Int]()
    var head = 0
    var m = spec.m
    if spec.season != 0:
        var held = -1
        for j in range(m - 1):  # small-loop(the free seasonal states)
            var state = _par(s, pars, 1, j)
            ring.append(state)
            held = state if held < 0 else s.p.add(held, state)
        var last = s.p.scale(held, Float32(-1))
        if spec.season == 2:
            var whole = _num(s, Float64(m))
            last = s.p.sub(whole, held)
        ring.append(last)
    var sse = -1
    var slog = -1
    for i in range(n):  # driver-loop: over the observations, each state on the one before
        var ol = l
        var growth = b  # phi b, or b ** phi: what the trend adds to, or multiplies, the level
        if spec.trend != 0 and spec.damped:
            growth = s.p._binary(_POW, b, phi) if spec.trend == 2 else s.p.mul(phi, b)
        var q = ol
        if spec.trend == 1:
            q = s.p.add(ol, growth)
        elif spec.trend == 2:
            q = s.p.mul(ol, growth)
        var f = q
        var sl = -1
        var at = 0
        if spec.season != 0:
            at = (head + m - 1) % m
            sl = ring[at]
            f = s.p.add(q, sl) if spec.season == 1 else s.p.mul(q, sl)
        var yi = s.p.narrow(rows, 1, i, 1)
        var e = s.p.sub(yi, f)
        if spec.err_m:
            e = s.p.div(e, f)
        var p = yi
        if spec.season == 1:
            p = s.p.sub(yi, sl)
        elif spec.season == 2:
            p = s.p.div(yi, sl)
        var news = s.p.sub(p, q)
        var moved = s.p.mul(alpha, news)
        l = s.p.add(q, moved)
        if spec.trend != 0:
            var rise = s.p.div(l, ol) if spec.trend == 2 else s.p.sub(l, ol)
            var over = s.p.sub(rise, growth)
            var share = s.p.mul(ratio, over)
            b = s.p.add(growth, share)
        if spec.season != 0:
            var tt = s.p.sub(yi, q) if spec.season == 1 else s.p.div(yi, q)
            var off = s.p.sub(tt, sl)
            var taken = s.p.mul(gamma, off)
            head = at
            ring[head] = s.p.add(sl, taken)
        var square = s.p.mul(e, e)
        sse = square if sse < 0 else s.p.add(sse, square)
        if spec.err_m:
            var size = s.p.abs(f)
            var logged = s.log(size)
            slog = logged if slog < 0 else s.p.add(slog, logged)
    var log_sse = s.log(sse)
    made.loss = s.p.scale(log_sse, Float32(n))
    if spec.err_m:
        var twice = s.p.scale(slog, Float32(2))
        made.loss = s.p.add(made.loss, twice)
    # (the objective is a logarithm of the errors' sum: a drop of it is measured against the count of observations)
    made.size = s.p.full([1, 1], Float32(n))
    # the forecast from the final level, trend and seasonal states: step i adds phi + phi^2 + .. + phi^(i + 1) of the trend
    var steps = List[Int]()
    var pk = phi
    var phistar = phi
    for i in range(ahead):  # small-loop(the forecast's steps)
        var v = l
        if spec.trend == 1:
            var grown = s.p.mul(phistar, b) if spec.damped else s.p.scale(b, Float32(i + 1))
            v = s.p.add(l, grown)
        elif spec.trend == 2:
            var grown = s.p._binary(_POW, b, phistar) if spec.damped else s.p.power(b, Float32(i + 1))
            v = s.p.mul(l, grown)
        if spec.season != 0:
            var state = ring[(head + m - 1 - (i % m)) % m]
            v = s.p.add(v, state) if spec.season == 1 else s.p.mul(v, state)
        steps.append(v)
        if spec.trend != 0 and spec.damped:
            pk = s.p.mul(pk, phi)
            phistar = s.p.add(phistar, pk)
    made.answer = s.p.join(steps, 1)
    if call.output != 0:
        var counted = s.p.narrow(pars.others[0], 1, 7, 1)  # (the info row's count of estimated parameters)
        var spreads = smoothing_spreads(s, sse, counted, alpha, beta, gamma, phi, spec.trend != 0, spec.season != 0, m,
                                        n, ahead)
        made.answer = series_bounds(s, steps, spreads, levels, call.output == 1)
    return made
