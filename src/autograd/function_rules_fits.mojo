# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FITS AND PENALIZED PATHS BY THEIR OPTIMALITY CONDITIONS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4),
over autograd/function_rule_state.mojo: at the answer the conditions F(x, data) = 0 hold, so x moves by -A^-1 dF, A the conditions'
own derivative in x: one linear system of the problem's size, the solver's iterations unread.

  covariance.graphical_lasso         on the entries P_ij that are not 0: (P^-1)_ij = S_ij + alpha sign(P_ij)
  linear_model.lasso_path, enet_path on the coefficients that are not 0: X'(y - X w) = n a r sign(w) + n a (1 - r) w, a the path's own
  linear_model.lars_path, _gram      at a step of the path the correlations of the columns in it, and of the one that enters or leaves
                                     there, are equal: that gives the coefficients and the correlation together
  survival.cox_elastic_net_path      the same with the gradient and the Hessian of the partial likelihood
  portfolio.min_cvar, cvar_*         a linear program: solved once more by linprog, whose vertex names its binding scenarios exactly,
                                     then the equations that hold there
  pharmadev.drm                      a dose-response curve's J'(y - f) = 0, differentiated twice by the deriver
  pharmacometrics.vpc                quantiles of the values a bin holds
  preprocessing.power_transform      each column at its best lambda, which moves with it, then centred and scaled
  svm.l1_min_c, kpss_test            their formulas

WHICH COEFFICIENTS ARE IN: the solvers write exact zeros. WHICH SCENARIOS BIND: linprog's exact record (lower_residual 0, a price that
is not 0), as optimize.linprog's own rule (autograd/function_rules_optima.mojo).
REFUSED in words: two columns that enter a path at one step; a portfolio whose program has more solutions than one, or whose vertex is
not the weights answered to 0.01; an unbounded weight; a fit that did not converge; censored values of a predictive check; more than 45
variables of a graphical lasso.

CARE: once per node, output and set of shapes; the loops are over a call's columns, parameters and penalties. State: none. Unsafe memory
operations: none."""
from std.math import sqrt
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LT, RULE_NE
from autograd.function_rule_parts import FITS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, rule_pull
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _formula, _index, _spread
from metricsfn.rules_power_transform import power_best_lambda as _best_lambda, power_transformed as _transformed

comptime FIT_NAMES: StaticString = """
covariance.graphical_lasso,linear_model.lasso_path,linear_model.enet_path,linear_model.lars_path,linear_model.lars_path_gram
survival.cox_elastic_net_path
portfolio.min_cvar,portfolio.cvar_efficient_return,portfolio.cvar_efficient_risk,portfolio.cvar_efficient_frontier
pharmadev.drm,pharmacometrics.vpc
preprocessing.power_transform,svm.l1_min_c,kpss_test
"""

comptime _MOST_VALUES = 67108864
comptime _MOST_GRAPH = 45
comptime _MOST_PROGRAM = 1024
comptime _MOST_COLUMNS = 64
comptime _FAR = 1e30


def fits_find(name: String) raises -> Int:
    var row = String("")
    return FITS_FIRST if rule_row(FIT_NAMES, name, row) >= 0 else -1


def fits_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fits_find(name) < 0:
        return String("")
    if name.startswith("portfolio."):
        return String(". Its rule serves the scenarios, the expected returns and the targets, for finite lower bounds and at most 1024 "
                      + "scenarios and assets together")
    if name.startswith("linear_model."):
        return String(". Its rule serves the alphas and the coefficients of one dense target, the whole path")
    if name == "survival.cox_elastic_net_path":
        return String(". Its rule serves the coefficients (and the grid's alphas) in X, with normalize=False and without weights of the "
                      + "subjects or of the penalty")
    if name == "pharmadev.drm":
        return String(". Its rule serves the coefficients, their errors, rss and sigma in the doses, the responses and the weights")
    if name == "pharmacometrics.vpc":
        return String(". Its rule serves the quantiles, of one stratum and without limits of quantification")
    return String(". Its rule serves the data; the settings are constants")


def fits_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    ref name = call.name
    if name == "covariance.graphical_lasso" and call.output < 2 and call.out_shape.ndim == 2:
        outputs = [1 - call.output]
        dims = [call.out_shape.dims()]
    elif name.startswith("linear_model.") and call.output < 2:
        var x = call.array("X")
        if x < 0:
            x = call.array("Gram")
        if x < 0 or call.in_shapes[x].ndim != 2:
            return
        var d = call.in_shapes[x].d[1]
        if call.output == 0 and call.out_shape.ndim == 1:
            outputs = [1]
            dims = [[d, call.out_shape.d[0]]]
        elif call.output == 1 and call.out_shape.ndim == 2:
            outputs = [0]
            dims = [[call.out_shape.d[1]]]
    elif name == "survival.cox_elastic_net_path" and call.output == 1 and call.out_shape.ndim == 2:
        outputs = [0]
        dims = [[call.out_shape.d[0]]]
    elif name.startswith("portfolio.") and call.output > 0 and call.output < 4:
        var r = call.array("returns")
        if r < 0 or call.in_shapes[r].ndim != 2:
            return
        outputs = [0]
        if name.endswith("_frontier"):
            dims = [[call.out_shape.count(), call.in_shapes[r].d[1]]]
        else:
            dims = [[call.in_shapes[r].d[1]]]
    elif name == "pharmadev.drm" and call.output < 4:
        var curves = call.out_shape.d[0]
        if call.output > 0:
            outputs.append(0)
            dims.append([curves, _parameters(call)])
        outputs.append(STATED_WHOLE + 4)  # (status)
        dims.append([curves])
        if call.array("curveid") >= 0:
            outputs.append(STATED_WHOLE + 8)
            dims.append([curves])
    elif name == "pharmacometrics.vpc" and (call.output >= 3 and call.output <= 5):
        outputs = [0]  # (the bins' edges)
        dims = [[call.out_shape.d[1 if call.output != 4 else 2] + 1]]


def fits_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name == "covariance.graphical_lasso":
        return _graph(call, s)
    if name == "linear_model.lasso_path" or name == "linear_model.enet_path":
        return _shrunk(call, s)
    if name.startswith("linear_model."):
        return _angles(call, s)
    if name == "survival.cox_elastic_net_path":
        return _hazards(call, s)
    if name.startswith("portfolio."):
        return _tails(call, s)
    if name == "pharmadev.drm":
        return _doses(call, s)
    if name == "pharmacometrics.vpc":
        return _checks(call, s)
    if name == "preprocessing.power_transform":
        return _powers(call, s)
    return _least_c(call, s) if name == "svm.l1_min_c" else _stationary(call, s)


# ================================================================================================ steps
def _checked(mut s: RuleStatement, made: Int, known: Int) raises:
    """Refuses where `made` is not the function's own answer `known`."""
    var a = s.hold(s.p.line(made))
    var b = s.p.line(known)
    var off = s.formula(String("gt(abs(a-b),0.002*abs(b)+0.0001)"), [String("a"), String("b")], [a, b])
    s.refuse(off, String("the formula does not give the function's answer in float32"))


def _solve(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    return s.call(String("linalg.solve"), [String("a"), String("b")], [a, b], s.p.dims(b))


def _moving(mut s: RuleStatement, v: Int) raises -> Int:
    """v less itself held: 0, with v's derivative."""
    return s.p.sub(v, s.hold(v))


def _in(mut s: RuleStatement, v: Int) raises -> Int:
    """1 where v is not 0, held."""
    return s.hold(s.p.compare(RULE_NE, v, s.p.number(v, Float32(0))))


# ================================================================================================ the graphical lasso
def _graph(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("emp_cov"))
    if given < 0 or len(s.others) != 1 or s.p.rank(given) != 2 or call.output > 1:
        return -1
    var p = s.p.dim(given, 0)
    if p > _MOST_GRAPH:
        return -1
    var w = s.answer if call.output == 0 else s.others[0]
    var precision = s.others[0] if call.output == 0 else s.answer
    var inside = s.p.reshape(_in(s, precision), [p * p, 1])
    # (W D W)_ij = sum over k, l of W_ik W_lj D_kl
    var left = s.p.reshape(w, [p, 1, p, 1])
    var right = s.p.reshape(s.p.transpose(w), [1, p, 1, p])
    var table = s.p.reshape(s.p.mul(left, right), [p * p, p * p])
    var unit = s.p.pattern(p * p, RULE_EQ)
    var both = s.p.mul(inside, s.p.transpose(inside))
    var rest = s.p.sub(s.p.number(inside, Float32(1)), inside)
    var system = s.hold(s.p.add(s.p.mul(table, both), s.p.mul(unit, rest)))
    var step = s.p.mul(inside, s.p.reshape(_moving(s, given), [p * p, 1]))
    var turned = s.p.reshape(_solve(s, system, step), [p, p])  # minus how far the precision moves
    if call.output == 1:
        return s.p.sub(precision, turned)
    return s.p.add(w, s.p.matmul(s.p.matmul(w, turned), w))


# ================================================================================================ penalized least squares
def _shrunk(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or len(s.others) != 1 or s.p.rank(x) != 2 or s.p.shapes[y].count() != s.p.dim(x, 0) or call.output > 1:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var known = s.p.line(s.answer if call.output == 0 else s.others[0])  # the alphas
    var count = s.p.dim(known, 0)
    if count * d * d > _MOST_VALUES:
        return -1
    var share = call.real("l1_ratio", 0.5) if call.name.endswith("enet_path") else 1.0
    var column = s.p.reshape(y, [n, 1])
    var turned = s.p.transpose(x)
    var products = s.p.matmul(turned, column)  # (d, 1)
    var alphas = known
    var at = call.at("alphas")
    var own = s.arg(String("alphas"))
    if own >= 0:
        if s.p.shapes[own].count() != count:
            return -1
        alphas = s.p.add(known, _moving(s, s.p.line(own)))
    elif at < 0 or (len(call.values[at].numbers) == 0):
        # the grid falls from the least alpha that leaves no coefficient, the greatest |X'y| / (n r), by fixed ratios
        if share <= 0.0 or s.arg(String("Xy")) >= 0:
            return -1
        var most = s.p.worst(s.p.abs(products))
        alphas = s.p.mul(known, s.p.div(most, s.hold(most)))
    if call.output == 0:
        return s.p.scale(alphas, Float32(1))
    var code = s.p.transpose(s.p.reshape(s.answer, [d, count]))  # (count, d)
    var inside = _in(s, code)
    var level = s.p.reshape(alphas, [count, 1])
    # what is 0 on the coefficients that are in: X'y - X'X w - n a (r sign(w) + (1 - r) w)
    var gram = s.p.matmul(turned, x)
    var pull = s.p.add(s.p.scale(s.p.sign(code), Float32(Float64(n) * share)), s.p.scale(code, Float32(Float64(n) * (1.0 - share))))
    var short = s.p.sub(s.p.sub(s.p.transpose(products), s.p.matmul(code, gram)), s.p.mul(level, pull))
    var step = s.p.mul(inside, _moving(s, short))
    var both = s.p.mul(s.p.reshape(inside, [count, d, 1]), s.p.reshape(inside, [count, 1, d]))
    var held_out = s.p.sub(s.p.number(inside, Float32(1)), inside)
    var ridge = s.p.add(s.p.mul(s.p.scale(level, Float32(Float64(n) * (1.0 - share))), inside), held_out)
    var unit = s.p.reshape(s.p.pattern(d, RULE_EQ), [1, d, d])
    var system = s.hold(s.p.add(s.p.mul(s.p.reshape(gram, [1, d, d]), both), s.p.mul(unit, s.p.reshape(ridge, [count, d, 1]))))
    var moved = _solve(s, system, s.p.reshape(step, [count, d, 1]))
    return s.p.transpose(s.p.add(code, s.p.reshape(moved, [count, d])))


def _angles(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """At step k of a least-angle path the columns in it, and the one that enters or leaves there, have one correlation C with the
    residual: G_i w + s_i C = b_i for each of them, w_i = 0 for the others. At the last step C is what the path was stopped at."""
    var by_gram = call.name.endswith("_gram")
    var gram: Int
    var products: Int
    var n: Int
    if by_gram:
        gram = s.arg(String("Gram"))
        products = s.arg(String("Xy"))
        n = call.whole("n_samples", 0)
        if gram < 0 or products < 0 or s.p.rank(gram) != 2 or n < 1:
            return -1
    else:
        var x = s.arg(String("X"))
        var y = s.arg(String("y"))
        if x < 0 or y < 0 or s.p.rank(x) != 2 or s.arg(String("Gram")) >= 0 or s.arg(String("Xy")) >= 0:
            return -1
        n = s.p.dim(x, 0)
        if s.p.shapes[y].count() != n:
            return -1
        gram = s.p.matmul(s.p.transpose(x), x)
        products = s.p.matmul(s.p.transpose(x), s.p.reshape(y, [n, 1]))
    if len(s.others) != 1 or call.output > 1:
        return -1
    var d = s.p.dim(gram, 0)
    var alphas = s.p.line(s.answer if call.output == 0 else s.others[0])
    var steps = s.p.dim(alphas, 0)
    if s.p.shapes[products].count() != d or steps < 2 or steps * (d + 1) * (d + 1) > _MOST_VALUES:
        return -1
    var coefs = s.p.transpose(s.p.reshape(s.others[0] if call.output == 0 else s.answer, [d, steps]))  # (steps, d)
    var inside = _in(s, coefs)
    var signs = s.p.sign(coefs)
    var next_signs = s.p.pad(s.p.narrow(signs, 0, 1, steps - 1), 0, 0, 1)
    var last_signs = s.p.pad(s.p.narrow(signs, 0, 0, steps - 1), 0, 1, 0)
    # the column at the edge: out at this step and in at the one after, or in at the one before
    var out_of = s.p.sub(s.p.number(inside, Float32(1)), inside)
    var other = s.formula(String("where(eq(a,0),b,a)"), [String("a"), String("b")], [next_signs, last_signs])
    var edge = s.hold(s.p.mul(out_of, other))  # (steps, d): its sign
    var ends = s.p.pad(s.p.full([1, 1], Float32(1)), 0, steps - 1, 0)  # 1 at the last step
    var found = s.p.sum(s.p.abs(edge), [1])
    s.refuse(s.formula(String("where(l,0,where(eq(f,1),0,1))"), [String("l"), String("f")], [ends, found]),
             String("two columns enter or leave the path at one step, and which comes first is a choice"))
    edge = s.p.mul(edge, s.p.sub(s.p.number(ends, Float32(1)), ends))
    # the system of each step, of d + 1 unknowns
    var unit = s.p.reshape(s.p.pattern(d, RULE_EQ), [1, d, d])
    var held_gram = s.p.reshape(s.hold(gram), [1, d, d])
    var above = s.p.add(s.p.mul(held_gram, s.p.reshape(inside, [steps, d, 1])), s.p.mul(unit, s.p.reshape(out_of, [steps, d, 1])))
    var side = s.p.reshape(signs, [steps, d, 1])
    var at_edge = s.p.reshape(s.p.matmul(s.p.abs(edge), s.hold(gram)), [steps, 1, d])
    var corner = s.p.reshape(s.p.add(s.p.sum(edge, [1]), ends), [steps, 1, 1])
    var system = s.hold(s.p.join([s.p.join([above, side], 2), s.p.join([at_edge, corner], 2)], 1))
    # b - G w - s C, w and C held: how the data moves each equation
    var level = s.p.scale(s.p.reshape(alphas, [steps, 1]), Float32(n))
    var short = s.p.sub(s.p.reshape(products, [1, d]), s.p.matmul(coefs, gram))  # (steps, d)
    var moves = _moving(s, short)
    var first = s.p.reshape(s.p.mul(moves, inside), [steps, d, 1])
    var second = s.p.reshape(s.p.sum(s.p.mul(moves, s.p.abs(edge)), [1]), [steps, 1, 1])
    var moved = s.p.reshape(_solve(s, system, s.p.join([first, second], 1)), [steps, d + 1])
    if call.output == 0:
        return s.p.line(s.p.scale(s.p.add(level, s.p.narrow(moved, 1, d, 1)), Float32(1.0 / Float64(n))))
    return s.p.transpose(s.p.add(coefs, s.p.narrow(moved, 1, 0, d)))


# ================================================================================================ the penalized Cox path
def _hazards(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """On the coefficients that are in: (gradient of the partial log likelihood) / n = a (r sign(b) + (1 - r) b). For each event the
    weights q_j of the subjects at risk (Efron: less a part of the tie's own) give the mean and the covariance of the covariates."""
    var x = s.arg(String("X"))
    var time = s.arg(String("durations"))
    if x < 0 or time < 0 or s.p.rank(x) != 2 or call.output > 1 or call.truth("normalize", False):
        return -1
    if s.arg(String("weights")) >= 0 or s.arg(String("penalty_factor")) >= 0 or s.arg(String("alphas")) >= 0 and s.wants(String("alphas")):
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if n * n > _MOST_VALUES or n * d > _MOST_VALUES:
        return -1
    var share = call.real("l1_ratio", 0.5)
    var row = s.p.reshape(time, [1, n])
    var column = s.p.reshape(time, [n, 1])
    var event = s.p.full([n, 1], Float32(1))
    if s.arg(String("event_observed")) >= 0:
        event = s.formula(String("where(eq(e,0),0,1)"), [String("e")], [s.p.reshape(s.arg(String("event_observed")), [n, 1])])
    var risk = s.p.compare(RULE_GE, row, column)
    var ties = s.p.mul(s.p.compare(RULE_EQ, row, column), s.p.mul(event, s.p.transpose(event)))
    if s.arg(String("entry")) >= 0:
        risk = s.p.mul(risk, s.p.compare(RULE_LT, s.p.reshape(s.arg(String("entry")), [1, n]), column))
    if s.arg(String("strata")) >= 0:
        var of = s.arg(String("strata"))
        var same = s.p.compare(RULE_EQ, s.p.reshape(of, [1, n]), s.p.reshape(of, [n, 1]))
        risk = s.p.mul(risk, same)
        ties = s.p.mul(ties, same)
    if call.text("ties", String("breslow")) == "efron":
        var before = s.p.sum(s.p.mul(ties, s.p.pattern(n, RULE_GT)), [1])
        var many = s.p.sum(ties, [1])
        var part = s.formula(String("where(gt(m,0),b/where(gt(m,0),m,1),0)"), [String("b"), String("m")], [before, many])
        risk = s.p.sub(risk, s.p.mul(part, ties))
    var centred = s.p.sub(x, s.hold(s.mean(x, [0])))
    if call.output == 0:
        # the grid's first alpha, the greatest |gradient at 0| / (n r); the others are fixed parts of it
        if s.arg(String("alphas")) >= 0 or share <= 0.0:
            return -1
        var known = s.p.line(s.answer)
        var none = s.p.full([d, 1], Float32(0))
        var most = s.p.worst(s.p.abs(_score(s, centred, none, risk, event)))
        return s.p.mul(known, s.p.div(most, s.hold(most)))
    if len(s.others) != 1:
        return -1
    var count = call.out_shape.d[0]
    if count > 256:
        return -1
    var levels = s.p.line(s.others[0])
    if s.arg(String("alphas")) < 0:
        if share <= 0.0:
            return -1
        var none = s.p.full([d, 1], Float32(0))
        var most = s.p.worst(s.p.abs(_score(s, centred, none, risk, event)))
        levels = s.p.mul(levels, s.p.div(most, s.hold(most)))
    var unit = s.p.pattern(d, RULE_EQ)
    var rows = List[Int]()
    for k in range(count):  # driver-loop: over the path's penalties, each of which has a system of its own
        var b = s.p.transpose(s.p.narrow(s.p.reshape(s.answer, [count, d]), 0, k, 1))  # (d, 1)
        var inside = _in(s, b)
        var level = s.p.reshape(s.p.narrow(levels, 0, k, 1), [1, 1])
        var slope = s.p.scale(_score(s, centred, b, risk, event), Float32(1.0 / Float64(n)))
        var penalty = s.p.add(s.p.scale(s.p.sign(b), Float32(share)), s.p.scale(b, Float32(1.0 - share)))
        var short = s.p.mul(inside, _moving(s, s.p.sub(slope, s.p.mul(level, penalty))))
        # the curvature: over the events, the covariance of the covariates under q
        var held = s.hold(centred)
        var q = _parts(s, held, b, risk, event)
        var mean = s.p.matmul(q, held)
        var second = s.p.matmul(s.p.transpose(s.p.mul(held, s.p.transpose(s.p.sum(q, [0])))), held)
        var bend = s.p.scale(s.p.sub(second, s.p.matmul(s.p.transpose(mean), mean)), Float32(1.0 / Float64(n)))
        var both = s.p.mul(inside, s.p.transpose(inside))
        var rest = s.p.sub(s.p.number(inside, Float32(1)), inside)
        var ridge = s.p.add(s.p.scale(s.p.mul(level, inside), Float32(1.0 - share)), rest)
        var system = s.hold(s.p.add(s.p.mul(bend, both), s.p.mul(unit, ridge)))
        rows.append(s.p.transpose(s.p.add(b, _solve(s, system, short))))
    return s.p.join(rows, 0)


def _parts(mut s: RuleStatement, x: Int, b: Int, risk: Int, event: Int) raises -> Int:
    """(n, n): the share of subject j in the risk set of event i, 0 in the rows without an event."""
    var score = s.exp(s.p.matmul(x, b))
    var each = s.p.mul(s.p.mul(risk, event), s.p.transpose(score))
    var total = s.p.sum(each, [1])
    var safe = s.p.sub(s.p.number(event, Float32(1)), event)
    return s.p.div(each, s.p.add(total, safe))


def _score(mut s: RuleStatement, x: Int, b: Int, risk: Int, event: Int) raises -> Int:
    """(d, 1): the gradient of the partial log likelihood: over the events, x_i less the mean of its risk set."""
    var rest = s.p.sub(s.p.mul(x, event), s.p.matmul(_parts(s, x, b, risk, event), x))
    return s.p.transpose(s.p.sum(rest, [0]))


# ================================================================================================ portfolios of the least tail loss
def _tails(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var r = s.arg(String("returns"))
    if r < 0 or s.p.rank(r) != 2 or call.output > 3:
        return -1
    var t = s.p.dim(r, 0)
    var n = s.p.dim(r, 1)
    if t + n + 2 > _MOST_PROGRAM:
        return -1
    var mu = s.arg(String("mu"))
    if mu >= 0:
        if s.p.shapes[mu].count() != n:
            return -1
        mu = s.p.reshape(mu, [1, n])
    elif call.output == 1:
        return -1
    var many = 1
    var targets = -1
    var by_risk = call.name.endswith("_risk")
    if call.name.endswith("_frontier"):
        targets = s.arg(String("target_returns"))
        if targets < 0:
            var at = call.at("target_returns")
            if at < 0 or len(call.values[at].numbers) == 0:
                return -1
            var numbers = List[Int]()
            for k in range(len(call.values[at].numbers)):  # small-loop(the frontier's targets)
                numbers.append(s.constant(call.values[at].numbers[k]))
            targets = s.p.join(numbers, 0)
        targets = s.p.line(targets)
        many = s.p.dim(targets, 0)
        if many > 32:
            return -1
    elif not call.name.endswith(".min_cvar"):
        targets = s.p.reshape(s.number_or(call, String("target_cvar") if by_risk else String("target_return"), 0.0), [1])
    if targets >= 0 and mu < 0:
        return -1
    if call.output > 0 and len(s.others) != 1:
        return -1
    var known = s.p.reshape(s.answer if call.output == 0 else s.others[0], [many, n])
    var made = List[Int]()
    for k in range(many):  # driver-loop: over a frontier's portfolios, a program each
        var target = s.p.reshape(s.p.narrow(targets, 0, k, 1), [1, 1]) if targets >= 0 else -1
        var one = _vertex(call, s, r, mu, target, by_risk, s.p.narrow(known, 0, k, 1))
        if one < 0:
            return -1
        made.append(one)
    return s.p.reshape(s.p.join(made, 0), call.out_shape.dims())


def _vertex(call: RuleCall, mut s: RuleStatement, r: Int, mu: Int, target: Int, by_risk: Bool, known: Int) raises -> Int:
    """The output asked for of one portfolio: z = (w - the lower bounds, a+, a-, u), all at least 0, a the value at risk and u_t the
    loss of scenario t beyond it; -r_t w - a - u_t <= 0, sum w = the budget."""
    var t = s.p.dim(r, 0)
    var n = s.p.dim(r, 1)
    var size = n + 2 + t
    var beta = call.real("beta", 0.95)
    var share = Float32(1.0 / ((1.0 - beta) * Float64(t)))
    var lower = List[Float64](length=n, fill=0.0)
    var upper = List[Float64](length=n, fill=1.0)
    var at = call.at("weight_bounds")
    if at >= 0:
        ref given = call.values[at].numbers
        if len(given) != 2 and len(given) != 2 * n:
            return -1
        for j in range(n):  # small-loop(the assets' bounds)
            lower[j] = given[0] if len(given) == 2 else given[2 * j]
            upper[j] = given[1] if len(given) == 2 else given[2 * j + 1]
    var low = List[Int]()
    var room = List[Int]()
    var tops = List[Int]()
    var unit = s.p.pattern(n, RULE_EQ)
    var held_low = 0.0
    for j in range(n):  # small-loop(as above)
        if not (abs(lower[j]) < _FAR):
            return -1
        held_low += lower[j]
        low.append(s.p.full([1, 1], Float32(lower[j])))
        if upper[j] < _FAR:
            tops.append(s.p.narrow(unit, 0, j, 1))
            room.append(s.p.full([1, 1], Float32(upper[j] - lower[j])))
    var floor = s.p.join(low, 0)  # (n, 1)
    # the rows of A_ub z <= b_ub, and the one equation
    var ones = s.p.full([t, 1], Float32(1))
    var less = s.p.scale(ones, Float32(-1))
    var beyond = s.p.scale(s.p.pattern(t, RULE_EQ), Float32(-1))
    var rows: List[Int] = [s.p.join([s.p.scale(r, Float32(-1)), less, ones, beyond], 1)]
    var sides: List[Int] = [s.p.matmul(r, floor)]
    if len(tops) > 0:
        rows.append(s.p.pad(s.p.join(tops, 0), 1, 0, t + 2))
        sides.append(s.p.join(room, 0))
    var extra = s.arg(String("A_ub"))
    if extra >= 0:
        var limit = s.arg(String("b_ub"))
        if limit < 0 or s.p.rank(extra) != 2 or s.p.dim(extra, 1) != n:
            return -1
        rows.append(s.p.pad(extra, 1, 0, t + 2))
        sides.append(s.p.sub(s.p.reshape(limit, [s.p.dim(extra, 0), 1]), s.p.matmul(extra, floor)))
    var tail = s.p.join([s.p.full([1, n], Float32(0)), s.p.full([1, 1], Float32(1)), s.p.full([1, 1], Float32(-1)), s.p.full([1, t], share)], 1)
    var cost = tail
    if target >= 0:
        if by_risk:
            cost = s.p.pad(s.p.scale(mu, Float32(-1)), 1, 0, t + 2)
            rows.append(tail)
            sides.append(target)
        else:
            rows.append(s.p.pad(s.p.scale(mu, Float32(-1)), 1, 0, t + 2))
            sides.append(s.p.sub(s.p.matmul(mu, floor), target))
    var budget = 0.0 if call.truth("market_neutral", False) else call.real("budget", 1.0)
    var equal = s.p.pad(s.p.full([1, n], Float32(1)), 1, 0, t + 2)
    var table = s.p.join(rows, 0)
    var limits = s.p.join(sides, 0)
    var count = s.p.dim(table, 0)
    var full = s.p.full([1], Float32(budget - held_low))
    if (size + count) * size > _MOST_VALUES:
        return -1
    var words = String("\"c\": {\"@input\": 0}, \"A_ub\": {\"@input\": 1}, \"b_ub\": {\"@input\": 2}, \"A_eq\": {\"@input\": 3}, ")
    words += "\"b_eq\": {\"@input\": 4}"
    var asked = s.p.call(String("optimize.linprog"), [s.hold(s.p.line(cost)), s.hold(table), s.hold(s.p.line(limits)), equal, full], words, [size])
    # linprog's record of its vertex (autograd/function_rules_optima.mojo): a variable at 0 exactly, a row with a price
    var at_zero = s.p.line(s.p.output(asked, 10, [size]))
    var price = s.p.line(s.p.output(asked, 8, [count]))
    var on = s.p.join([s.p.compare(RULE_EQ, at_zero, s.p.number(at_zero, Float32(0))),
                       s.p.compare(RULE_NE, price, s.p.number(price, Float32(0))), s.p.full([1], Float32(1))], 0)
    var met = s.total(on)
    s.refuse(s.p.compare(RULE_NE, met, s.p.number(met, Float32(size))),
             String("the least tail loss is met by more portfolios than one, or by one that more scenarios than needed bind"))
    var places = s.hold(s.p.narrow(s.places(s.p.reshape(on, [1, size + count + 1]), True), 1, 0, size))
    var every = s.p.join([s.p.pattern(size, RULE_EQ), table, equal], 0)
    var right = s.p.join([s.p.full([size, 1], Float32(0)), limits, s.p.reshape(full, [1, 1])], 0)
    var line = s.p.line(places)
    var z = _solve(s, _index(s.p, every, [line], [size]), _index(s.p, right, [line], [size]))
    var w = s.p.add(s.p.narrow(z, 0, 0, n), floor)
    s.refuse(s.formula(String("gt(abs(a-b),0.01)"), [String("a"), String("b")], [s.hold(s.p.line(w)), s.p.line(known)]),
             String("the program's vertex is not the weights answered: more portfolios than one have the least tail loss"))
    if call.output == 0:
        return s.p.transpose(w)
    if call.output == 1:
        return s.p.matmul(mu, w)
    if call.output == 2:
        return s.p.matmul(tail, z)
    var losses = s.p.scale(s.p.transpose(s.p.matmul(r, w)), Float32(-1))  # (1, t)
    var rank = Int(beta * Float64(t))
    if Float64(rank) < beta * Float64(t):
        rank += 1
    if rank < 1 or rank > t:
        return -1
    return s.p.narrow(s.sorted(losses), 1, rank - 1, 1)


# ================================================================================================ dose-response curves
def _parameters(call: RuleCall) -> Int:
    var model = call.text("fct", String("LL.4"))
    if model == "LL.5":
        return 5
    return 3 if model == "emax" else 4


def _doses(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The parameters t of each curve where R_k = sum of w (y - f) df/dt_k is 0, its derivative in t by the deriver from the curve's own
    expression; then the errors, the residual sum and sigma at the parameters, which move."""
    var x = s.arg(String("dose"))
    var y = s.arg(String("response"))
    if x < 0 or y < 0 or call.output > 3:
        return -1
    var n = s.p.shapes[x].count()
    var p = _parameters(call)
    var curves = call.out_shape.d[0]
    var next = 0
    var known = s.answer
    if call.output > 0:
        known = s.others[0]
        next = 1
    if s.p.shapes[y].count() != n or curves * n > _MOST_VALUES or len(s.others) <= next or s.p.shapes[known].count() != curves * p:
        return -1
    var status = s.p.line(s.others[next])
    s.refuse(s.p.compare(RULE_GT, status, s.p.number(status, Float32(1))), String("a curve's fit did not converge"))
    var member = s.p.full([1, n], Float32(1))
    if s.arg(String("curveid")) >= 0:
        member = s.p.compare(RULE_EQ, s.p.reshape(s.others[next + 1], [curves, 1]), s.p.reshape(s.arg(String("curveid")), [1, n]))
    elif curves != 1:
        return -1
    var weight = member
    if s.arg(String("weights")) >= 0:
        weight = s.p.mul(member, s.p.reshape(s.arg(String("weights")), [1, n]))
    var model = call.text("fct", String("LL.4"))
    var names: List[String] = [String("x"), String("b"), String("c"), String("d"), String("e")]
    var text = String("X=where(gt(x,0),x,1); P=where(gt(x,0),exp(b*(log(X)-log(e))),where(gt(b,0),0,where(lt(b,0),1e30,1))); ")
    if model == "LL.4":
        text += "c+(d-c)/(1+P)"
    elif model == "LL.5":
        names.append(String("f"))
        text += "c+(d-c)*exp(-f*log(1+P))"
    elif model == "emax":
        names = [String("x"), String("a"), String("m"), String("q")]
        text = String("a+m*x/(q+x)")
    elif model == "sigEmax":
        names = [String("x"), String("a"), String("m"), String("q"), String("h")]
        text = String("X=where(gt(x,0),x,1); Z=where(gt(x,0),exp(h*(log(X)-log(q))),where(gt(h,0),0,1e30)); a+m*Z/(1+Z)")
    else:
        return -1
    var by = List[String]()
    for k in range(p):  # small-loop(the curve's parameters: at most five)
        by.append(names[k + 1].copy())
    var table = s.p.reshape(known, [curves, p])
    var at = List[Int]()
    for k in range(p):  # small-loop(as above)
        at.append(s.hold(s.p.narrow(table, 1, k, 1)))
    var short = _slopes_of(s, text, names, by, s.p.reshape(x, [1, n]), s.p.reshape(y, [1, n]), at, weight)
    var bends = List[Int]()
    var steps = List[Int]()
    for k in range(p):  # small-loop(as above)
        var one = s.p.full([curves, 1], Float32(1))
        var row = rule_pull(s, short[k], one, at)
        for j in range(p):  # small-loop(as above)
            bends.append(row[j] if row[j] >= 0 else s.p.full([curves, 1], Float32(0)))
        steps.append(_moving(s, short[k]))
    var system = s.hold(s.p.reshape(s.p.join(bends, 1), [curves, p, p]))
    var moved = _solve(s, system, s.p.reshape(s.p.join(steps, 1), [curves, p, 1]))
    var fitted = s.p.sub(table, s.p.reshape(moved, [curves, p]))
    if call.output == 0:
        return fitted
    var now = List[Int]()
    for k in range(p):  # small-loop(as above)
        now.append(s.p.narrow(fitted, 1, k, 1))
    var values: List[Int] = [s.p.reshape(x, [1, n])]
    for k in range(p):  # small-loop(as above)
        values.append(now[k])
    var curve = _formula(s.p, text, names, values, List[String]())[0]
    var rest = s.p.sub(s.p.reshape(y, [1, n]), curve)
    var rss = s.p.sum(s.p.mul(weight, s.p.mul(rest, rest)), [1])
    if call.output == 2:
        _checked(s, rss, s.answer)
        return rss
    var free = s.p.sub(s.p.sum(member, [1]), s.p.full([1, 1], Float32(p)))
    var square = s.p.div(rss, free)
    if call.output == 3:
        var sigma = s.p.sqrt(square)
        _checked(s, sigma, s.answer)
        return sigma
    var slopes = _formula(s.p, text, names, values, by)
    var columns = List[Int]()
    for k in range(p):  # small-loop(as above)
        columns.append(s.p.reshape(_spread(s.p, slopes[k], [curves, n]), [curves, n, 1]))
    var j = s.p.join(columns, 2)
    var weighed = s.p.mul(j, s.p.reshape(weight, [s.p.dim(weight, 0), n, 1]))
    var inverse = s.call(String("linalg.inv"), [String("a")], [s.p.matmul(s.p.transpose(j), weighed)], [curves, p, p])
    var diagonal = s.p.reshape(s.p.sum(s.p.mul(inverse, s.p.reshape(s.p.pattern(p, RULE_EQ), [1, p, p])), [2]), [curves, p])
    var errors = s.p.sqrt(s.p.mul(diagonal, square))
    _checked(s, errors, s.answer)
    return errors


def _slopes_of(mut s: RuleStatement, text: String, names: List[String], by: List[String], x: Int, y: Int, at: List[Int],
               weight: Int) raises -> List[Int]:
    """(curves, 1) by parameter k: the sum over the curve's rows of w (y - f) df/dt_k."""
    var values: List[Int] = [x]
    for k in range(len(at)):  # small-loop(as above)
        values.append(at[k])
    var curve = _formula(s.p, text, names, values, List[String]())[0]
    var slopes = _formula(s.p, text, names, values, by)
    var rest = s.p.mul(weight, s.p.sub(y, curve))
    var made = List[Int]()
    for k in range(len(by)):  # small-loop(the curve's parameters: at most five)
        made.append(s.p.sum(s.p.mul(rest, slopes[k]), [1]))
    return made^


# ================================================================================================ predictive checks
def _levels(call: RuleCall, name: String) -> List[Float64]:
    var at = call.at(name)
    if at >= 0 and len(call.values[at].numbers) > 0:
        return call.values[at].numbers.copy()
    return [0.05, 0.5, 0.95]


def _in_bins(mut s: RuleStatement, rows: Int, member: Int, levels: List[Float64]) raises -> Int:
    """(rows, bins, levels): the quantiles, linear between two values, of the values of each row (rows, n) that each bin holds,
    `member` (bins, n)."""
    var k = s.p.dim(rows, 0)
    var n = s.p.dim(rows, 1)
    var bins = s.p.dim(member, 0)
    var wide = s.p.pick(s.p.reshape(member, [1, bins, n]), s.p.reshape(rows, [k, 1, n]), s.p.full([1, 1, 1], Float32(_FAR)))
    var ordered = s.sorted(s.p.reshape(wide, [k * bins, n]))
    var count = s.p.transpose(s.p.sum(member, [1]))  # (1, bins)
    var parts = List[Int]()
    for l in range(len(levels)):  # small-loop(the levels asked for)
        var place = s.formula(String("where(gt(c,0),(c-1)*q,0)"), [String("c"), String("q")], [count, s.constant(levels[l])])
        var below = s.formula(String("floor(p+0.000001)"), [String("p")], [place])
        var above = s.formula(String("where(lt(b+1,c),b+1,b)"), [String("b"), String("c")], [below, count])
        var rest = s.p.sub(place, below)
        var ends = List[Int]()
        for side in range(2):  # small-loop(the value at or below the place, then the one above)
            var where_ = _spread(s.p, below if side == 0 else above, [k, bins])
            ends.append(s.p.reshape(s.picked(ordered, s.p.reshape(where_, [k * bins, 1])), [k, bins]))
        var one = s.p.add(ends[0], s.p.mul(s.p.sub(ends[1], ends[0]), rest))
        parts.append(s.p.reshape(one, [k, bins, 1]))
    return s.p.join(parts, 2)


def _checks(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var time = s.arg(String("time"))
    var observed = s.arg(String("observed"))
    var simulated = s.arg(String("simulated"))
    if (time < 0 or observed < 0 or simulated < 0 or s.arg(String("stratify")) >= 0 or call.at("lloq") >= 0 or call.at("uloq") >= 0
            or len(s.others) != 1 or call.output < 3 or call.output > 5 or s.p.rank(simulated) != 2):
        return -1
    var n = s.p.shapes[time].count()
    var k = s.p.dim(simulated, 0)
    var bins = s.p.shapes[s.others[0]].count() - 1
    if k * bins * n > _MOST_VALUES or bins < 1:
        return -1
    var edges = s.p.reshape(s.others[0], [bins + 1, 1])
    var line = s.p.reshape(s.hold(time), [1, n])
    var last = s.p.pad(s.p.full([1, 1], Float32(1)), 0, bins - 1, 0)
    var names: List[String] = [String("t"), String("a"), String("b"), String("l")]
    var member = s.hold(s.formula(String("ge(t,a)*where(l,le(t,b),lt(t,b))"), names,
                                  [line, s.p.narrow(edges, 0, 0, bins), s.p.narrow(edges, 0, 1, bins), last]))
    var own = s.p.reshape(observed, [1, n])
    var others = simulated
    if call.truth("pred_corr", False):
        var pred = s.arg(String("pred"))
        if pred < 0:
            return -1
        var row = s.p.reshape(pred, [1, n])
        var middle = s.p.reshape(_in_bins(s, row, member, [0.5]), [1, bins])
        var each = s.p.matmul(s.p.pick(s.p.transpose(s.p.sum(member, [1])), middle, s.p.full([1, 1], Float32(0))), member)
        var bound = s.constant(call.real("pred_corr_lower_bnd", 0.0))
        var words: List[String] = [String("y"), String("m"), String("p"), String("l")]
        own = s.formula(String("l+(y-l)*(m-l)/(p-l)"), words, [own, each, row, bound])
        others = s.formula(String("l+(y-l)*(m-l)/(p-l)"), words, [simulated, each, row, bound])
    var levels = _levels(call, String("pi"))
    var made: Int
    var some = s.p.compare(RULE_GT, s.p.sum(member, [1]), s.p.full([1, 1], Float32(0)))  # (bins, 1)
    if call.output == 3:
        made = s.p.pick(s.p.reshape(some, [1, bins, 1]), _in_bins(s, own, member, levels), s.p.reshape(s.answer, [1, bins, len(levels)]))
    else:
        made = _in_bins(s, others, member, levels)  # (replicates, bins, levels)
        if call.output == 4:
            made = s.p.pick(s.p.reshape(some, [1, bins, 1]), made, s.p.reshape(s.answer, [k, bins, len(levels)]))
        else:
            var asked = _levels(call, String("ci"))
            var flat = s.p.transpose(s.p.reshape(made, [k, bins * len(levels)]))  # (bins levels, replicates)
            var all = s.p.full([1, k], Float32(1))
            var over = s.p.reshape(_in_bins(s, flat, all, asked), [1, bins, len(levels) * len(asked)])
            made = s.p.pick(s.p.reshape(some, [1, bins, 1]), over, s.p.reshape(s.answer, [1, bins, len(levels) * len(asked)]))
    s.loose = True  # (a bin that holds no value has quantiles that are no numbers)
    var known = s.p.line(s.answer)
    var off = s.formula(String("where(lt(abs(b),1e30),gt(abs(a-b),0.002*abs(b)+0.0001),0)"), [String("a"), String("b")],
                        [s.hold(s.p.line(made)), known])
    s.refuse(off, String("the quantiles written again are not the function's own"))
    return made


# ================================================================================================ transforms and bounds
def _powers(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2 or call.output != 0:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if d > _MOST_COLUMNS or n < 2:
        return -1
    var johnson = call.text("method", String("yeo-johnson")) != "box-cox"
    var made = List[Int]()
    for j in range(d):  # driver-loop: over the columns, a lambda each
        var column = s.p.reshape(s.p.narrow(x, 1, j, 1), [n])
        var finder = String("stats.yeojohnson_normmax") if johnson else String("stats.boxcox_normmax")
        var words = String("\"x\": {\"@input\": 0}")
        if not johnson:
            words += ", \"method\": \"mle\""
        var found = s.p.reshape(s.p.call(finder, [s.hold(column)], words, List[Int]()), [1])
        var best = _best_lambda(s, column, found, johnson)
        var turned = _transformed(s, column, best, johnson)
        if call.truth("standardize", True):
            var apart = s.p.sub(turned, s.mean(turned, [0]))
            turned = s.p.div(apart, s.p.sqrt(s.mean(s.p.mul(apart, apart), [0])))
        made.append(s.p.reshape(turned, [n, 1]))
    var all = s.p.join(made, 1)
    _checked(s, all, s.answer)
    return all


def _least_c(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """1/2 (squared hinge) or 2 (log) over the greatest |sum of the rows of a class less those of the others|, by column."""
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(x) != 2 or s.p.shapes[y].count() != s.p.dim(x, 0) or call.output != 0 or s.wants(String("y")):
        return -1
    var n = s.p.dim(x, 0)
    if n > 8192:
        return -1
    var same = s.p.compare(RULE_EQ, s.p.reshape(y, [n, 1]), s.p.reshape(y, [1, n]))
    var signs = s.hold(s.p.sub(s.p.scale(same, Float32(2)), s.p.number(same, Float32(1))))
    var most = s.p.worst(s.p.abs(s.p.matmul(signs, x)))
    if call.truth("fit_intercept", True):
        var level = s.p.worst(s.p.abs(s.p.scale(s.p.sum(signs, [1]), Float32(call.real("intercept_scaling", 1.0)))))
        most = s.most_of(most, s.hold(level))
    var above = 2.0 if call.text("loss", String("squared_hinge")) == "log" else 0.5
    var made = s.p.div(s.constant(above), most)
    _checked(s, made, s.answer)
    return made


def _stationary(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The KPSS statistic of each column after its differences: the squares of the running sums over n^2, over the long-run variance by
    Bartlett's weights on ceil(12 (n / 100)^(1/4)) lags."""
    var y = s.arg(String("y"))
    if y < 0 or call.output != 1:
        return -1
    var n = s.p.dim(y, 0)
    var k = s.p.shapes[y].count() // n
    var x = s.p.reshape(y, [n, k])
    for turn in range(2):  # small-loop(the seasonal differences, then the simple ones)
        var gap = call.whole("s", 0) if turn == 0 else 1
        for _ in range(call.whole("D", 0) if turn == 0 else call.whole("d", 0)):  # small-loop(at most two differences)
            var m = s.p.dim(x, 0)
            if gap < 1 or m <= gap:
                return -1
            x = s.p.sub(s.p.narrow(x, 0, gap, m - gap), s.p.narrow(x, 0, 0, m - gap))
    n = s.p.dim(x, 0)
    var ratio = Float64(n) / 100.0
    var root = 12.0 * sqrt(sqrt(ratio))
    var lags = Int(root)
    if Float64(lags) < root:
        lags += 1
    var c = s.p.sub(x, s.mean(x, [0]))
    var shape = s.p.shapes[c]
    var sums = s.p.node(75, [c], [0, 0, 0], List[Float32](), shape)  # (75: the session's cumsum)
    var above = s.p.scale(s.p.sum(s.p.mul(sums, sums), [0]), Float32(1.0 / (Float64(n) * Float64(n))))
    var under = s.p.scale(s.p.sum(s.p.mul(c, c), [0]), Float32(1.0 / Float64(n)))
    for l in range(1, min(lags, n - 1) + 1):  # small-loop(the lags: at most a few tens)
        var products = s.p.sum(s.p.mul(s.p.narrow(c, 0, 0, n - l), s.p.narrow(c, 0, l, n - l)), [0])
        var share = 2.0 / Float64(n) * (1.0 - Float64(l) / Float64(lags + 1))
        under = s.p.add(under, s.p.scale(products, Float32(share)))
    var made = s.p.line(s.p.div(above, under))
    _checked(s, made, s.answer)
    return made
