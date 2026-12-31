# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SURVIVAL'S SCORES, RESIDUALS AND CURVES AS THEIR OWN FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4;
beside the functions since lane w1110d, answered by survival/rule_rows_survival.mojo), over autograd/function_rule_state.mojo.

  brier_score, integrated_brier_score     in the estimate, the censoring weights of the training subjects held
  survival.to_long_format, schoenfeld_residuals, proportional_hazard_test, survival_along_path

THE CHECK: where a formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.
A pair table holds at most 67,108,864 numbers.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_rows import MOST_ROWS, _column, _row, _running, _same
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting, _index

comptime _MOST_VALUES = 67108864


def survival_has(name: String) -> Bool:
    """Whether function `name` has its rule here."""
    return (name == "brier_score" or name == "integrated_brier_score" or name == "survival.to_long_format"
            or name == "survival.schoenfeld_residuals" or name == "survival.proportional_hazard_test"
            or name == "survival.survival_along_path")


def survival_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "survival.add_covariate_to_timeline":
        return String(". Its rule serves long_form, cv_time and cv_values: the split table's cells are cells of them, the covariates are "
                      + "cells of cv_values and of long_form's columns of their names; the ids and, for the covariates, the times decide which")
    if name.startswith("concordance_index"):
        return String(". A concordance counts pairs: it is constant between two orders of the scores")
    if not survival_has(name):
        return String("")
    if name.endswith("brier_score"):
        return String(". Its rule serves the estimate; the score is constant in the times between two subjects'")
    if name == "survival.to_long_format":
        return String(". Its rule serves durations: the columns it answers are made of them")
    return String(". Its rule serves the covariates, the coefficients and the baseline; the times decide who is at risk")


def survival_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    if call.name == "survival.schoenfeld_residuals" and call.output < 2 and call.out_shape.ndim == 2:
        outputs = [2]  # (each residual's row of X)
        dims = [[call.out_shape.d[0]]]


def survival_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here; what only decides who is at risk,
    or before a time, has the gradient 0."""
    var made = _formula_of(call, s)
    return stated_beside(s, made) if made >= 0 else -1


def _formula_of(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.name.endswith("brier_score"):
        return _brier(call, s)
    if call.name == "survival.to_long_format":
        var stop = s.arg(String("durations"))
        if stop < 0 or call.output > 1:
            return -1
        return s.p.scale(stop, Float32(call.output))  # (the starts are 0 for every subject)
    if call.name == "survival.survival_along_path":
        return _along_path(call, s)
    return _residuals(call, s)


def _curve_at(mut s: RuleStatement, t: Int, logs: Int, at: Int) raises -> Int:
    """(points, 1): exp of the sum of the training subjects' shares `logs` (1, n) whose time t (1, n) is at or before each point."""
    var before = s.p.compare(RULE_LE, _row(s, t), _column(s, at))
    return s.exp(s.p.sum(s.p.mul(before, _row(s, logs)), [1]))


def _censoring(mut s: RuleStatement, train: Int) raises -> Int:
    """(1, m): each censored training subject's share of the logarithm of the censoring distribution's factor at its time, the events of
    that time out of its risk set."""
    var event = s.formula(String("where(eq(e,0),0,1)"), [String("e")], [s.p.narrow(train, 0, 0, 1)])
    var t = s.p.narrow(train, 0, 1, 1)
    var later = s.p.compare(RULE_GE, t, _column(s, t))  # (m, m): 1 where j is at risk at i's time
    var ties = s.p.compare(RULE_EQ, t, _column(s, t))
    var one = s.p.full([1, 1], Float32(1))
    var risk = s.p.sum(later, [1])
    var events = s.p.sum(s.p.mul(ties, event), [1])
    var lost = s.p.sum(s.p.mul(ties, s.p.sub(one, event)), [1])
    var names: List[String] = [String("e"), String("n"), String("d"), String("c")]
    var given: List[Int] = [_column(s, event), risk, events, lost]
    # (a factor of 0: the curve is 0 from there on)
    return _row(s, s.formula(String("F=1-c/where(gt(n-d,0),n-d,1); where(eq(e,0),where(gt(F,0),log(where(gt(F,0),F,1)),-1e9)/where(gt(c,0),c,1),0)"),
                             names, given))


def _brier(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var train = s.arg(String("survival_train"))
    var test = s.arg(String("survival_test"))
    var estimate = s.arg(String("estimate"))
    var times = s.arg(String("times"))
    var integrated = call.name == "integrated_brier_score"
    if train < 0 or test < 0 or estimate < 0 or times < 0 or call.output != (0 if integrated else 1):
        return -1
    if s.p.rank(train) != 2 or s.p.dim(train, 0) != 2 or s.p.rank(test) != 2 or s.p.dim(test, 0) != 2:
        return -1
    var m = s.p.dim(train, 1)
    var n = s.p.dim(test, 1)
    var points = s.p.shapes[times].count()
    if m > MOST_ROWS or n * max(m, points) > _MOST_VALUES or s.p.shapes[estimate].count() != n * points:
        return -1
    var shares = _censoring(s, train)
    var known = s.p.narrow(train, 0, 1, 1)
    var event = s.p.transpose(s.p.narrow(test, 0, 0, 1))
    var t = s.p.transpose(s.p.narrow(test, 0, 1, 1))
    var by_own = _curve_at(s, known, shares, t)  # (n, 1)
    var by_time = s.p.transpose(_curve_at(s, known, shares, times))  # (1, points)
    var names: List[String] = [String("s"), String("t"), String("e"), String("a"), String("b"), String("k")]
    var given: List[Int] = [s.p.reshape(estimate, [n, points]), t, event, by_own, by_time, _row(s, times)]
    var each = s.formula(String("where(le(t,k),where(eq(e,0),0,where(gt(a,0),s*s/where(gt(a,0),a,1),0)),"
                                + "where(gt(b,0),(1-s)*(1-s)/where(gt(b,0),b,1),0))"), names, given)
    var scores = s.p.line(s.mean(each, [0]))
    var made = scores
    if integrated:
        if points < 2:
            return -1
        var line = s.p.line(times)
        var steps = s.p.sub(s.p.narrow(line, 0, 1, points - 1), s.p.narrow(line, 0, 0, points - 1))
        var both = s.p.add(s.p.narrow(scores, 0, 1, points - 1), s.p.narrow(scores, 0, 0, points - 1))
        made = s.p.div(s.p.scale(s.total(s.p.mul(steps, both)), Float32(0.5)), s.total(steps))
    stated_checked(s, made, s.answer)
    return made


def _strata(mut s: RuleStatement) raises -> Int:
    """(n, n): 1 where two rows are of one stratum."""
    var strata = s.arg(String("strata"))
    if strata < 0:
        return s.p.full([1, 1], Float32(1))
    return _same(s, strata, strata)


def _residuals(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The Schoenfeld residuals of a Cox model and the test made of them (survival/cox_tv_diag.mojo): x_i less the mean of the risk set's
    covariates by exp(x' b); Efron's ties: the mean over a tie's events of the sets less a part of the tie's own."""
    var x = s.arg(String("X"))
    var stop = s.arg(String("stop"))
    var event = s.arg(String("event"))
    var beta = s.arg(String("params"))
    var spread = s.arg(String("variance_matrix"))
    if x < 0 or stop < 0 or event < 0 or beta < 0 or spread < 0 or s.p.rank(x) != 2 or call.output > 1:
        return -1
    var n = s.p.dim(x, 0)
    var p = s.p.dim(x, 1)
    if n > MOST_ROWS or n * n * p > _MOST_VALUES or s.p.shapes[beta].count() != p or s.p.shapes[spread].count() != p * p:
        return -1
    var strata = _strata(s)
    var happened = s.formula(String("where(eq(e,0),0,1)"), [String("e")], [_column(s, event)])
    var risk = s.p.mul(s.p.compare(RULE_GE, _row(s, stop), _column(s, stop)), strata)  # (n, n): j at risk at i's time
    var start = s.arg(String("start"))
    if start >= 0:
        risk = s.p.mul(risk, s.p.compare(RULE_LT, _row(s, start), _column(s, stop)))
    risk = s.p.mul(risk, happened)
    var ties = s.p.mul(s.p.mul(_same(s, stop, stop), strata), s.p.mul(happened, s.p.transpose(happened)))
    var many = s.p.sum(ties, [1])
    var column = s.p.reshape(beta, [p, 1])
    var middle = s.arg(String("norm_mean"))
    var centred = x
    if middle >= 0:
        centred = s.p.sub(x, s.hold(_row(s, middle)))  # (a shift of every score alike changes no mean)
    var score = s.exp(s.p.matmul(centred, column))
    var weights = s.arg(String("weights"))
    if weights >= 0:
        score = s.p.mul(score, _column(s, weights))
    var weighed = s.p.mul(score, x)
    var r0 = s.p.matmul(risk, score)
    var r1 = s.p.matmul(risk, weighed)
    var safe = s.p.sub(s.p.full([1, 1], Float32(1)), happened)  # (1 under the rows without an event)
    var expected: Int
    if call.text("ties", String("efron")) == "breslow":
        expected = s.p.div(r1, s.p.add(r0, safe))
    else:
        var before = s.p.sum(s.p.mul(ties, s.p.pattern(n, RULE_GT)), [1])
        var part = s.p.div(before, s.p.add(many, safe))
        var top = s.p.sub(r1, s.p.mul(part, s.p.matmul(ties, weighed)))
        var under = s.p.sub(r0, s.p.mul(part, s.p.matmul(ties, score)))
        var each = s.p.div(top, s.p.add(under, safe))
        expected = s.p.div(s.p.matmul(ties, each), s.p.add(many, safe))
    var rest = s.p.mul(s.p.sub(x, expected), happened)  # (n, p), 0 where there was no event
    var count = s.total(happened)
    var events = s.p.reshape(count, [1, 1])
    var turned = s.p.matmul(rest, s.p.transpose(s.p.reshape(spread, [p, p])))
    var scaled = s.p.mul(s.p.add(s.p.mul(turned, events), s.p.transpose(column)), happened)
    if call.name == "survival.schoenfeld_residuals":
        if len(s.others) != 1:
            return -1
        var table = rest if call.output == 0 else scaled
        var made = _index(s.p, table, [s.p.line(s.others[0])], [call.out_shape.d[0]])
        stated_checked(s, made, s.answer)
        return made
    var errors = s.arg(String("standard_errors"))
    if errors < 0 or s.p.shapes[errors].count() != p:
        return -1
    var word = call.text("time_transform", String("rank"))
    var time = _column(s, stop)
    var g: Int
    if word == "identity":
        g = time
    elif word == "log":
        g = s.formula(String("log(where(e,t,1))"), [String("t"), String("e")], [time, happened])
    elif word == "rank":
        var held = s.p.transpose(happened)
        var below = s.p.sum(s.p.mul(s.p.compare(RULE_LT, _row(s, stop), time), held), [1])
        var level = s.p.sum(s.p.mul(_same(s, stop, stop), held), [1])
        g = s.formula(String("b+0.5*(l+1)"), [String("b"), String("l")], [below, level])
    else:
        # 1 less the Kaplan-Meier estimate at each event's time, over the same risk sets (all strata together)
        var all = s.p.compare(RULE_GE, _row(s, stop), time)
        if start >= 0:
            all = s.p.mul(all, s.p.compare(RULE_LT, _row(s, start), time))
        var w = _column(s, weights) if weights >= 0 else s.p.full([n, 1], Float32(1))
        var level = s.p.mul(_same(s, stop, stop), s.p.transpose(happened))
        var died = s.p.matmul(level, w)
        var alive = s.p.matmul(all, w)
        var share = s.formula(String("F=1-d/y; where(e,where(gt(F,0),log(where(gt(F,0),F,1)),-1e9)/where(gt(c,0),c,1),0)"),
                              [String("d"), String("y"), String("e"), String("c")], [died, alive, happened, s.p.sum(level, [1])])
        g = s.p.sub(s.p.full([1, 1], Float32(1)), _curve_at(s, stop, share, stop))
    # (the times themselves move under 'identity' and 'log', and the Kaplan-Meier curve with the weights: held, a gradient in
    # the weights left their share of the curve out and said nothing. Ranks are constant between two orders)
    g = s.p.mul(g, happened)
    var mean = s.p.div(s.p.sum(g, [0]), events)
    var apart = s.p.mul(s.p.sub(g, mean), happened)
    var top = s.p.sum(s.p.mul(apart, scaled), [0])  # (1, p)
    var under = s.p.sum(s.p.mul(apart, apart), [0])
    var made = s.formula(String("a*a/(n*s*s*b)"), [String("a"), String("n"), String("s"), String("b")],
                         [top, events, _row(s, errors), under])
    if call.output == 1:
        made = s.special(String("chdtrc"), [s.p.full([1, 1], Float32(1)), made])
    stated_checked(s, made, s.answer)
    return made


def _along_path(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """H(t) = sum over the subject's rows of exp((x - mean)' b) times the baseline's growth inside the row's interval, up to t."""
    var who = s.arg(String("path_id"))
    var start = s.arg(String("start"))
    var stop = s.arg(String("stop"))
    var x = s.arg(String("X"))
    var middle = s.arg(String("norm_mean"))
    var beta = s.arg(String("params"))
    var line = s.arg(String("baseline_timeline"))
    var base = s.arg(String("baseline_cumulative_hazard"))
    var times = s.arg(String("times"))
    if (who < 0 or start < 0 or stop < 0 or x < 0 or middle < 0 or beta < 0 or line < 0 or base < 0 or times < 0 or call.output > 1
            or s.p.rank(x) != 2 or call.out_shape.ndim != 2):
        return -1
    var n = s.p.dim(x, 0)
    var p = s.p.dim(x, 1)
    var knots = s.p.shapes[line].count()
    var points = s.p.shapes[times].count()
    var subjects = call.out_shape.d[0]
    if max(n * knots, max(knots * points, subjects * n)) > _MOST_VALUES or s.p.shapes[beta].count() != p or call.out_shape.d[1] != points:
        return -1
    var score = s.exp(s.p.matmul(s.p.sub(x, _row(s, middle)), s.p.reshape(beta, [p, 1])))  # (n, 1)
    var columns = s.p.shapes[base].count() // knots
    var table = s.p.reshape(base, [knots, columns])
    var growth = table
    if knots > 1:
        growth = s.p.sub(table, s.p.pad(s.p.narrow(table, 0, 0, knots - 1), 0, 1, 0))
    var strata = s.arg(String("strata"))
    var of_row = s.p.transpose(growth)  # (columns, knots)
    if strata >= 0:
        of_row = _index(s.p, of_row, [s.p.line(strata)], [n])
    elif columns != 1:
        return -1
    var knot = _row(s, line)
    var inside = s.p.mul(s.p.compare(RULE_GT, knot, _column(s, start)), s.p.compare(RULE_LE, knot, _column(s, stop)))
    var up_to = s.p.compare(RULE_LE, s.p.transpose(knot), _row(s, times))  # (knots, points)
    var each = s.p.mul(s.p.matmul(s.p.mul(inside, of_row), up_to), score)  # (n, points)
    # the subject's number of each row: how often the name changed before it
    var number = s.p.full([n], Float32(0))
    if n > 1:
        var names = s.p.line(who)
        var changed = s.p.compare(RULE_NE, s.p.narrow(names, 0, 1, n - 1), s.p.narrow(names, 0, 0, n - 1))
        number = _running(s, s.p.pad(changed, 0, 1, 0), 0, False)
    var member = s.hold(s.p.compare(RULE_EQ, s.p.reshape(_counting(s.p, subjects), [subjects, 1]), _row(s, number)))
    var hazard = s.p.matmul(member, each)
    var made = hazard if call.output == 0 else s.exp(s.p.scale(hazard, Float32(-1)))
    stated_checked(s, made, s.answer)
    return made
