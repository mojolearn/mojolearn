# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PROPHET'S PREDICTION THROUGH ITS FIT (lane w1120, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)):
ProphetForecaster.predict of a model fitted, in the same graph, by fit(t, y) on targets that require a gradient. The
answer moves with y through the MAP fit's parameters alone, which the L-BFGS left where the objective's gradient is 0,
so the rule is the implicit function theorem at that point: the same three steps as the forecasters' frame
(tsa/rules_series.mojo THE RULE) and the Gaussian process' (kernel_methods/rules_process.mojo), from the kit
(autograd/member_rules_series_kit.mojo `series_hessian`, `series_settled`, `series_scaled`). It is a form of the
forecasters' family rather than a statement of that frame, because the frame carries a fit(y) and reads fitted
attributes, while this fit is fit(t, y) and the statement needs the model's own DESIGN at two different time vectors.

THE OBJECTIVE (sequence/prophet.mojo `_fg_data`, `_fg_prior_v`, read line by line). With th = (k, m, delta (S), u,
beta (K)) the fitted params_, sigma = exp(u), tau the changepoint prior scale, sig_q a column's prior scale, the scaled
times tt = (t - start_) / t_scale_, the changepoint times c (the attribute changepoints_t_, already scaled), the design
X = features(t), and y the targets over y_scale_:

    trend_i = k tt_i + m + sum over the changepoints before tt_i of delta_j (tt_i - c_j)
    yhat_i  = trend_i + (X beta)_i         additive
            = trend_i (1 + (X beta)_i)     multiplicative
    f(th; y) = sse / (2 sigma^2) + N u + sigma^2 / 0.5 + k^2 / 50 + m^2 / 50 + sum |delta_j| / tau
               + sum beta_q^2 / (2 sig_q^2),      sse = sum (y_i - yhat_i)^2

and predict's answer is the same yhat at the times asked, times y_scale_. y_scale_ IS A FUNCTION OF THE TARGETS, the
largest of their sizes, and is stated as one (lane w1120b: the fit with its priors is another fit at another scale, so
the answer is homogeneous in y only with the scale moving). The prior's |delta| is differentiated by the
subgradient the fit itself uses (sign(delta) / tau), and its second derivative is 0: the Hessian's changepoint block is
the likelihood's, which is what the implicit function theorem needs.

A CHANGEPOINT AT THE PRIOR'S CORNER IS HELD (audit w1120d). The minimum has delta_j = 0 where the rest of the objective
pulls it by less than the prior pushes back, |d (f - |delta_j| / tau) / d delta_j| < 1 / tau; it is then 0 for every
nearby series too, so its derivative is 0 and the implicit function theorem is taken in the other parameters (the
Hessian's row and column of a held one are the identity's, as for a parameter on a bound). The L-BFGS, which follows the
subgradient, leaves such a delta at a small number and not at 0, so the corner is told by that pull and not by the
delta: at a delta that is truly not 0 the pull IS 1 / tau. (Before, only an exact 0 was told, and refused; a delta the
search left at 1e-6 was taken as free to move, which gave the gradient of a minimum the fit does not have.) Which of the
two holds changes where the pull crosses 1 / tau, and there the fit itself has a kink.

THE GUARD (tsa/rules_series.mojo THE GUARD): the Newton decrement of the stated objective at the fitted params, the
Hessian's singular values by their own scale, the stated prediction against the answer, and finite values. A statement
that is not what this fit minimised refuses and never gives a wrong gradient: a column whose prior scale is not the
model's own (add_seasonality with a prior_scale of its own) fails the decrement and is refused there.

REFUSED BY NAME: a logistic or flat growth (its trend is a reparameterisation of k and m, sequence/prophet.mojo
`prophet_inner` / `prophet_grown`); a call or a fit with holidays (their columns' prior scale is the holidays' own);
a model whose fit was not given tensors that require a gradient (predict's own rule in the times is none: the times are
given, and no gradient is asked of them).

IDENTITY: session operations and the library's own solve in one order, float32. THE COST: paid by a recorded predict
through such a fit and by no other: the objective, its gradient and its Hessian once when the node is recorded and once
in the backward (about P + 2 passes of the deriver over a program of the N points), and two reads of the model's own
features. The loops here are over the changepoints, the parameters and the series, when the rule is bound. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark, RULE_GE, RULE_GT, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement, rule_pull
from autograd.function_rules_build import rule_prune
from autograd.member_rule_kit import member_kept, member_method, member_read
from autograd.member_rules_series_kit import SeriesMade as _Series
from autograd.member_rules_series_kit import series_clean as _clean, series_hessian as _hessian
from autograd.member_rules_series_kit import series_scaled as _scaled, series_settled as _settled

#: the stated prediction and the answer may differ by this part of the answer's size
comptime _LOOSE = Float32(0.01)
comptime _FLOOR = Float32(1.0e-6)
#: the L-BFGS stops on its own tolerance (no setting exposes one) inside max_iter iterations: a decrement of a
#: thousandth of the objective's own size is far past where it stops
comptime _STOP = Float32(1.0e-3)
#: a changepoint's delta is held at the prior's corner where the rest of the objective pulls it by less than this part of
#: the prior's own slope (at a delta that is not 0 the two are equal at the fit, to where the search stops)
comptime _EDGE = Float32(0.95)

comptime PROPHET_FIT_WORDS = "the fit did not end where the gradient of the objective it minimises is 0 (it met max_iter), or that objective's second derivatives are singular there, or the stated prediction is not the one the model answers, or a value left float32's range: the implicit function theorem gives the fitted parameters no derivative"


def prophet_words(owner: String) -> String:
    """What the refusal of a backward through one of its methods adds ("" for another class). Error path only."""
    if owner != "ProphetForecaster":
        return String("")
    return String(". The rule of predict gives the gradient with respect to the targets the model was fitted on, by "
                  + "the implicit function theorem at the parameters its MAP fit left, for a linear growth, at least "
                  + "one changepoint and no holidays (a changepoint that the prior keeps at 0 stays there for every "
                  + "nearby series, and does not move). A logistic or flat growth, holidays and a model without "
                  + "changepoints are refused in words; the times are given and take no gradient, and the "
                  + "seasonalities, the trend and the fitted parameters themselves have no rule")


def prophet_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of ProphetForecaster.predict through its fit into `r`; False: no rule for this call. The node's
    inputs: the state, the times asked, then the fit's own times and targets."""
    var x = call.array("X")
    var state = call.array("@state")
    var first_in = len(call.in_shapes) - 2
    if x < 0 or state < 0 or call.output != 0 or call.complex or not call.named("@fit"):
        return False
    if first_in < 2 or first_in == x or call.in_ids[x] or call.in_ids[first_in] or call.in_ids[first_in + 1]:
        return False
    if call.text("growth", String("linear")) != "linear" or call.whole("growth", 0) != 0:
        return False  # (a logistic or flat trend: its own reparameterisation of k and m)
    if call.named("holidays") and call.at("holidays") >= 0:
        return False
    var times = call.in_shapes[x].count()
    var n = call.in_shapes[first_in].count()
    var p = call.whole("#params_", 0)
    var changes = call.whole("#changepoints_t_", 0)
    var k_cols = p - 3 - changes
    # (a model with no changepoint at all is refused: its state keeps no changepoints_t_ for the rule to read)
    if times < 1 or n < 1 or p < 3 or changes < 1 or k_cols < 0:
        return False
    var series = call.in_shapes[first_in + 1].count() // n
    if series < 1 or series * n != call.in_shapes[first_in + 1].count() or call.out_shape.count() != series * times:
        return False
    var mult = call.text("seasonality_mode", String("additive")) == "multiplicative"
    var tau = Float32(call.real("changepoint_prior_scale", 0.05))
    var prior = Float32(call.real("seasonality_prior_scale", 10.0))
    if not (tau > Float32(0)) or not (prior > Float32(0)):
        return False
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, r, side, state, x, first_in, n, times, series, p, changes, k_cols)
        var flags = List[Int]()
        var asked = s.given[0]
        var when = s.given[1]
        var goal = s.p.reshape(s.given[2], [series, n])
        var params = s.others[0]          # (series, p)
        var cuts = s.others[1]            # (1, changes)
        # lane w1120b: THE y SCALE MOVES WITH THE TARGETS. It is the largest size of a series' targets (sequence/
        # prophet.mojo `op_prophet_fit`), and the fit, with its priors, is not the same fit at another scale: read as a
        # number of the state it left the gradient of the target of largest size wrong. Stated here, so the deriver
        # carries it; the guard checks it is the fit's own, bit for bit (a series of zeros has the scale 1 there, no
        # largest size, and no derivative)
        var scale = s.p.largest(s.p.abs(goal), [1])   # (series, 1)
        if side == 1:
            flags.append(s.p.worst(s.p.compare(RULE_NE, scale, s.others[2])))
        var start = s.others[3]           # (1, 1)
        var span = s.others[4]            # (1, 1)
        var design = s.others[5] if k_cols > 0 else -1   # (n, K) at the fit's times
        var ahead = s.others[6] if k_cols > 0 else -1    # (times, K) at the times asked
        var free = params
        # the parameters, each (series, 1) but the changepoints and the columns
        var slope_k = s.p.narrow(free, 1, 0, 1)
        var offset = s.p.narrow(free, 1, 1, 1)
        var deltas = s.p.narrow(free, 1, 2, changes)
        var logged = s.p.narrow(free, 1, 2 + changes, 1)
        var betas = s.p.narrow(free, 1, 3 + changes, k_cols) if k_cols > 0 else -1
        var sigma = s.exp(logged)
        var variance = s.p.mul(sigma, sigma)
        # the scaled times of the fit and of the call
        var when_rows = s.p.reshape(when, [1, n])
        var fit_t = s.p.div(s.p.sub(when_rows, start), span)
        var ask_rows = s.p.reshape(asked, [1, times])
        var ask_t = s.p.div(s.p.sub(ask_rows, start), span)
        var fitted = _trend(s, fit_t, cuts, slope_k, offset, deltas, series, n, changes)
        var answered = _trend(s, ask_t, cuts, slope_k, offset, deltas, series, times, changes)
        var fit_mean = _mean(s, fitted, betas, design, series, n, k_cols, mult)
        var mean = _mean(s, answered, betas, ahead, series, times, k_cols, mult)
        var targets = s.p.div(goal, scale)
        var rest = s.p.sub(targets, fit_mean)
        var sse = s.p.sum(s.p.mul(rest, rest), [1])
        var value = s.p.div(sse, s.p.scale(variance, Float32(2)))
        value = s.p.add(value, s.p.scale(logged, Float32(n)))
        value = s.p.add(value, s.p.scale(variance, Float32(2)))        # sigma^2 / 0.5
        value = s.p.add(value, s.p.scale(s.p.mul(slope_k, slope_k), Float32(0.02)))
        value = s.p.add(value, s.p.scale(s.p.mul(offset, offset), Float32(0.02)))
        var bent = s.p.abs(deltas)
        value = s.p.add(value, s.p.scale(s.p.sum(bent, [1]), Float32(1) / tau))
        if k_cols > 0:
            var squares = s.p.mul(betas, betas)
            var share = Float32(1) / (Float32(2) * prior * prior)
            value = s.p.add(value, s.p.scale(s.p.sum(squares, [1]), share))
        var one = s.p.full([series, 1], Float32(1))
        var by_fit: List[Int] = [free]
        var slope = rule_pull(s, value, one, by_fit)[0]
        if slope < 0:
            return False
        # THE CHANGEPOINTS AT THE PRIOR'S CORNER (module note), held: the slope of the rest of the objective in a delta, the
        # whole slope less the prior's own, is under the prior's 1 / tau there
        var priors = s.p.scale(s.p.sign(deltas), Float32(1) / tau)
        var by_rest = s.p.sub(s.p.narrow(slope, 1, 2, changes), priors)
        var pull_size = s.p.abs(by_rest)
        var edge = s.p.number(pull_size, _EDGE / tau)
        var cornered = s.p.compare(RULE_LT, pull_size, edge)       # (series, changes): 1.0 at a held one
        var on_corner = s.p.pad(cornered, 1, 2, p - 2 - changes)   # (series, p)
        var ones = s.p.full([series, p], Float32(1))
        var keep = s.p.sub(ones, on_corner)
        slope = s.p.mul(slope, keep)
        var root = -1
        var system = _hessian(s, slope, free, series, p, on_corner, keep)
        if side == 1:
            var measure = _Series()
            measure.size = s.p.scale(s.p.abs(value), Float32(0.1))
            measure.stop = _STOP
            system = _settled(s, system, slope, measure, series, p, n, root, flags)
        else:
            system = _scaled(s, system, series * p, root)
        var answer = s.p.reshape(s.p.mul(mean, scale), [series, times])
        var g = s.p.reshape(s.g, [series, times])
        var both: List[Int] = [s.given[2], free]
        var gave = rule_pull(s, answer, g, both)
        var total = gave[0]
        if gave[1] >= 0:
            var across = s.p.reshape(s.p.mul(gave[1], keep), [series * p, 1])
            if side == 1:
                across = _clean(s, across, flags)
            var measured = s.p.div(across, root)
            var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
            var solved = s.p.call(String("linalg.solve"), [system, measured], members, [series * p, 1])
            var u = s.p.div(solved, root)
            var still = s.hold(s.p.reshape(u, [series, p]))
            var along = s.p.sum(s.p.mul(still, slope), [1])
            var by_data: List[Int] = [s.given[2]]
            var mixed = rule_pull(s, along, one, by_data)[0]
            if mixed >= 0:
                var less = s.p.scale(mixed, Float32(-1))
                total = less if total < 0 else s.p.add(total, less)
        if side == 0:
            var back = s.p.reshape(total, call.in_shapes[first_in + 1].dims()) if total >= 0 else -1
            swap(s.p, r.backward)
            if back >= 0:
                r.give(first_in + 1, back)
            r.pruned = True
            r.failed = String("the solve with the second derivatives of the fit's objective failed")
            continue
        if total >= 0:
            _ = _clean(s, total, flags)
        # the stated prediction is the answer
        var told = s.p.reshape(s.answer, [series, times])
        var gap = s.p.abs(s.p.sub(answer, told))
        var sizes = s.p.abs(told)
        var wide = s.p.reshape(s.p.worst(sizes), [1, 1])
        var allowed = s.p.scale(s.p.add(sizes, wide), _LOOSE)
        var bound = s.p.add(allowed, s.p.number(allowed, _FLOOR))
        flags.append(s.p.worst(s.p.compare(RULE_GT, gap, bound)))
        swap(s.p, r.guard)
        flags.append(r.guard.worst(r.bad_answer(False)))
        r.refuse_if(r.guard.join(flags, 0), String(PROPHET_FIT_WORDS))
        rule_prune(r.guard.p)
    return True


def _trend(mut s: RuleStatement, scaled: Int, cuts: Int, slope_k: Int, offset: Int, deltas: Int, series: Int,
           count: Int, changes: Int) raises -> Int:
    """The trend at the scaled times `scaled` (1, count): k t + m, and each changepoint before a time adding
    delta_j (t - c_j). (series, count)."""
    var line = s.p.add(s.p.mul(slope_k, scaled), offset)
    if changes < 1:
        return line
    var column = s.p.reshape(scaled, [count, 1])
    var places = s.p.reshape(cuts, [1, changes])
    var after = s.p.compare(RULE_GE, column, places)       # (count, changes)
    var apart = s.p.mul(after, s.p.sub(column, places))
    var bends = s.p.matmul(deltas, s.p.transpose(apart))   # (series, count)
    return s.p.add(line, bends)


def _mean(mut s: RuleStatement, trend: Int, betas: Int, design: Int, series: Int, count: Int, k_cols: Int,
          mult: Bool) raises -> Int:
    """The model's value: the trend plus the design's own part, or times one plus it. (series, count)."""
    if k_cols < 1:
        return trend
    var part = s.p.matmul(betas, s.p.transpose(design))  # (series, count)
    if not mult:
        return s.p.add(trend, part)
    var one = s.p.number(part, Float32(1))
    return s.p.mul(trend, s.p.add(one, part))


def _opened(call: RuleCall, mut r: RuleBuild, side: Int, state: Int, x: Int, first_in: Int, n: Int, times: Int,
            series: Int, p: Int, changes: Int, k_cols: Int) raises -> RuleStatement:
    """The statement of the backward (`side` 0) or of the guard (1): its arrays are the times asked, the fit's times
    and the fit's targets; `others` are params_, changepoints_t_, y_scale_, start_, t_scale_ and the model's own
    features at the fit's times and at the times asked."""
    var keys: List[String] = [String("X"), String("@fit_X"), String("@fit_y")]
    var inputs: List[Int] = [x, first_in, first_in + 1]
    var own = RuleCall(call.name, call.keys, call.values, keys, inputs, call.in_shapes, call.in_ids, call.out_shape, 0,
                       False)
    own.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    var s = RuleStatement(own, side)
    for j in range(3):  # small-loop(the statement's arrays)
        s.needs.append(r.wants(inputs[j]))
    var columns = max(k_cols, 1)
    if side == 0:
        for j in range(3):  # small-loop(as above)
            s.given.append(r.keep_input(inputs[j]))
        s.answer = r.keep_answer()
        s.others.append(member_kept(r, member_read(r.forward, call, state, String("params_"), [series, p])))
        s.others.append(member_kept(r, member_read(r.forward, call, state, String("changepoints_t_"),
                                                   [1, max(changes, 1)])))
        s.others.append(member_kept(r, member_read(r.forward, call, state, String("y_scale_"), [series, 1])))
        s.others.append(member_kept(r, member_read(r.forward, call, state, String("start_"), [1, 1])))
        s.others.append(member_kept(r, member_read(r.forward, call, state, String("t_scale_"), [1, 1])))
        if k_cols > 0:  # (lane w1120b: a model without a seasonality has no design, and its features none to lay out)
            s.others.append(member_kept(r, member_method(r.forward, call, state, first_in, String("features"),
                                                        [n, columns])))
            s.others.append(member_kept(r, member_method(r.forward, call, state, x, String("features"),
                                                        [times, columns])))
        s.g = r.gradient()
        swap(s.p, r.backward)
        return s^
    for j in range(3):  # small-loop(as above)
        s.given.append(inputs[j])
    s.answer = r.n
    s.others.append(member_read(r.guard, call, state, String("params_"), [series, p]))
    s.others.append(member_read(r.guard, call, state, String("changepoints_t_"), [1, max(changes, 1)]))
    s.others.append(member_read(r.guard, call, state, String("y_scale_"), [series, 1]))
    s.others.append(member_read(r.guard, call, state, String("start_"), [1, 1]))
    s.others.append(member_read(r.guard, call, state, String("t_scale_"), [1, 1]))
    if k_cols > 0:
        s.others.append(member_method(r.guard, call, state, first_in, String("features"), [n, columns]))
        s.others.append(member_method(r.guard, call, state, x, String("features"), [times, columns]))
    swap(s.p, r.guard)
    s.g = s.p.full(call.out_shape.dims(), Float32(1))
    return s^
