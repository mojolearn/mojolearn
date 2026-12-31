# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LIKELIHOOD, THE MOMENTS AND THE FIT OF A CONTINUOUS DISTRIBUTION (lane w1106, 2026-12-29; docs/plans/
SCIENTIFIC_COMPOSITION.md part (d) T4): one statement each (autograd/function_rule_state.mojo) for nnlf, moment, expect and fit
of every law of metricsfn/rules_laws_table.mojo LAW_RULES.

  nnlf(theta, x)    minus the sum of logpdf(x, shapes, loc, scale), theta's entries in that order: the law's own rule
  moment(n)         E (loc + scale Z)^n = the sum over k of C(n, k) loc^(n-k) scale^k R_k, R_k the standard law's k-th raw moment:
                    R_1 its mean, R_2 its variance and mean, each with its own rule; R_k from the third on by RAW_MOMENTS. A law
                    without a line there has no gradient in a shape from the third order on; loc and scale always have one
  expect(func)      over the whole support the first or the second moment (func None or 'identity', 'square'), or E log X at loc 0,
                    whose derivative in the scale is 1 / scale. Over [lb, ub], with f the density, P the probability of the
                    interval and h the function of x, by the substitution x = loc + scale z:
                      d/dlb = -h(lb) f(lb)      d/dub = h(ub) f(ub)
                      d/dloc = int h' f - [h f]                         h = x: P;       h = x^2: 2 E x
                      d/dscale = int h' (x - loc) / scale f - [h f (x - loc) / scale]
                      (h = x: (E x - loc P) / scale;  x^2: 2 (E x^2 - loc E x) / scale;  log x at loc 0: P / scale)
                    conditional=True divides by P. No gradient in a shape there: the derivative is an integral of its own
  fit(data)         THE IMPLICIT FUNCTION THEOREM. With l the log density of one value, an estimate by maximum likelihood solves
                    F = sum_i dl(x_i) / dtheta = 0 in its free parameters, so dtheta = -H^-1 sum_i d2l / dtheta dx_i dx_i,
                    H = sum_i d2l / dtheta dtheta. Both second derivatives are LAW_RULES' own row differentiated again. A held
                    parameter (f0 .., floc, fscale) stands still. The estimate has to BE a stationary point: the Newton step
                    H^-1 F has to be below 1e-3 of the parameter and the scale, or the backward is refused in words (a loc that
                    the likelihood pushes against the smallest value, a search that ended elsewhere). Four laws whose loc is an
                    order statistic have their closed forms instead when it is free:
                      expon    loc = min x, scale = mean x - loc        uniform   loc = min x, scale = max x - min x
                      halfnorm loc = min x, scale = sqrt(mean (x - loc)^2)    laplace   loc = median x, scale = mean |x - loc|
                    Refused: method='MM' (the moments' equations), censored data, a free shape the density has no derivative in

RAW_MOMENTS, law | E Z^n as an expression of n and the shapes, from the Gamma and Beta integrals: x^n under the density of a power
or a ratio of Gamma variables shifts the Gamma function's argument (gamma: Gamma(a + n) / Gamma(a)); burr, burr12, fisk, mielke
and kappa3 are x^c of a Beta prime variable; rice and foldnorm Kummer's function (E |N + c|^n); a symmetric law's odd moments are 0
(E below); triang and loguniform integrals of powers.

CARE: once per node, output and set of shapes; the loops are over shapes and an order. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LE
from autograd.function_rule_state import RuleStatement, stated_number
from autograd.function_rules_expr import RuleGraph, rule_array_names, rule_build, rule_cut, rule_diff, rule_row
from autograd.function_rule_steps import rule_lowered
from metricsfn.rules_laws import law_named
from metricsfn.rules_laws_table import LAW_RULES

comptime LIKELIHOOD_FIRST = 20000
comptime _NNLF = 20000
comptime _MOMENT = 20001
comptime _EXPECT = 20002
comptime _FIT = 20003

comptime RAW_MOMENTS: StaticString = """
beta|exp(lgamma(a+n)+lgamma(a+b)-lgamma(a)-lgamma(a+b+n))
betaprime|exp(lgamma(a+n)-lgamma(a)+lgamma(b-n)-lgamma(b))
burr|exp(lgamma(d+n/c)+lgamma(1-n/c)-lgamma(d))
burr12|exp(lgamma(d-n/c)+lgamma(1+n/c)-lgamma(d))
chi|exp(0.34657359027997264*n+lgamma(0.5*(df+n))-lgamma(0.5*df))
chi2|exp(0.6931471805599453*n+lgamma(0.5*df+n)-lgamma(0.5*df))
dgamma|E*exp(lgamma(a+n)-lgamma(a))
dweibull|E*exp(lgamma(1+n/c))
erlang,gamma|exp(lgamma(a+n)-lgamma(a))
f|exp(n*log(dfd/dfn)+lgamma(0.5*dfn+n)-lgamma(0.5*dfn)+lgamma(0.5*dfd-n)-lgamma(0.5*dfd))
fisk|exp(lgamma(1+n/c)+lgamma(1-n/c))
foldnorm|exp(0.34657359027997264*n+lgamma(0.5*(n+1))-0.5723649429247001)*hyp1f1(-0.5*n,0.5,-0.5*c*c)
gengamma|exp(lgamma(a+n/c)-lgamma(a))
gennorm|E*exp(lgamma((n+1)/beta)-lgamma(1/beta))
halfgennorm|exp(lgamma((n+1)/beta)-lgamma(1/beta))
invgamma|exp(lgamma(a-n)-lgamma(a))
invweibull|exp(lgamma(1-n/c))
kappa3|exp(n/a*log(a)+lgamma((1+n)/a)+lgamma(1-n/a)-lgamma(1/a))
loglaplace|c*c/((c-n)*(c+n))
lognorm|exp(0.5*n*n*s*s)
loguniform|(pow(b,n)-pow(a,n))/(n*log(b/a))
lomax|exp(lgamma(1+n)+lgamma(c-n)-lgamma(c))
mielke|exp(lgamma((k+n)/s)+lgamma(1-n/s)-lgamma(k/s))
nakagami|exp(lgamma(nu+0.5*n)-lgamma(nu)-0.5*n*log(nu))
pareto|b/(b-n)
powerlaw|a/(a+n)
rdist|E*exp(lgamma(0.5*(n+1))-0.5723649429247001+lgamma(0.5*c+0.5)-lgamma(0.5*(c+n+1)))
rice|exp(0.34657359027997264*n+lgamma(1+0.5*n))*hyp1f1(-0.5*n,1,-0.5*b*b)
t|E*exp(0.5*n*log(df)+lgamma(0.5*(n+1))-0.5723649429247001+lgamma(0.5*(df-n))-lgamma(0.5*df))
triang|2*(1-pow(c,n+1))/((n+1)*(n+2)*(1-c))
weibull_min|exp(lgamma(1+n/c))
weibull_max|(2*E-1)*exp(lgamma(1+n/c))
"""


def fn_likelihood_find(name: String) raises -> Int:
    """The rule of 'stats.<law>.nnlf', .moment, .expect or .fit, -1 for any other function."""
    if not name.startswith("stats."):
        return -1
    var parts = rule_cut(name, ord("."))
    if len(parts) != 3:
        return -1
    var rule = -1
    if parts[2] == "nnlf":
        rule = _NNLF
    elif parts[2] == "moment":
        rule = _MOMENT
    elif parts[2] == "expect":
        rule = _EXPECT
    elif parts[2] == "fit":
        rule = _FIT
    var row = String("")
    if rule < 0 or rule_row(LAW_RULES, parts[1], row) < 0:
        return -1
    return rule


def fn_likelihood_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var rule = fn_likelihood_find(name)
    if rule == _NNLF or rule == _FIT:
        var row = String("")
        _ = rule_row(LAW_RULES, rule_cut(name, ord("."))[1], row)
        # (a density that is a sum or an integral has the first derivative, metricsfn/rules_series.mojo, and not the second that a
        # fit reads; ksone's and kstwo's whole n is an entry of theta, which a rule cannot read)
        if rule_cut(row, ord("|"))[2] == "none" and (rule == _FIT or name.startswith("stats.ks")):
            return (String(". The derivatives of this distribution's density that it is made of have no rule here: ")
                    + "its rule serves no argument")
    if rule == _NNLF:
        return String(". Its rule serves x, and theta where the log density has a derivative in every shape parameter")
    if rule == _MOMENT:
        return (String(". Its rule serves loc and scale at any one whole order from 0 to 32, and the shape parameters at the orders 1 ")
                + "and 2 (where the mean and the variance have a rule) and above where the raw moments are Gamma functions of them")
    if rule == _EXPECT:
        return (String(". Its rule serves loc, scale, lb and ub (of 'log' at loc 0: scale, lb and ub), and the shape parameters over ")
                + "the whole support of x and x squared")
    if rule == _FIT:
        return (String(". Its rule serves uncensored data fitted by maximum likelihood, where the log density has second derivatives ")
                + "in the free parameters, with respect to data")
    return String("")


def fn_likelihood_outputs(rule: Int, call: RuleCall) raises -> List[Int]:
    """The other outputs a statement here reads: every parameter of a fit."""
    var outputs = List[Int]()
    if rule != _FIT:
        return outputs^
    var row = String("")
    _ = rule_row(LAW_RULES, rule_cut(call.name, ord("."))[1], row)
    for k in range(len(rule_array_names(rule_cut(row, ord("|"))[1])) + 2):  # small-loop(the law's parameters: at most six)
        outputs.append(k)
    return outputs^


def fn_likelihood_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var law = rule_cut(call.name, ord("."))[1].copy()
    var row = String("")
    if rule_row(LAW_RULES, law, row) < 0:
        return -1
    var columns = rule_cut(law_named(row), ord("|"))
    var shapes = rule_array_names(columns[1])
    if rule == _FIT:
        return _fit(call, s, law, columns, shapes)
    if call.output != 0:
        return -1
    if rule == _NNLF:
        return _nnlf(s, law, columns, shapes)
    if rule == _MOMENT:
        var order = 0.0
        if not stated_number(call, String("order"), order) or order < 0.0 or order > 32.0 or order != Float64(Int(order)):
            return -1
        return _moment(call, s, law, shapes, Int(order))
    return _expect(call, s, law, shapes)


def _law_args(call: RuleCall, mut s: RuleStatement, shapes: List[String]) raises -> List[Int]:
    """The law's shapes as arrays, by their order; empty where one is not given."""
    var found = List[Int]()
    for j in range(len(shapes)):  # small-loop(the law's shapes: at most four)
        if s.arg(shapes[j]) < 0 and call.at(shapes[j]) < 0:
            return List[Int]()
        found.append(s.number_or(call, shapes[j], 0.0))
    return found^


def _nnlf(mut s: RuleStatement, law: String, columns: List[String], shapes: List[String]) raises -> Int:
    var theta = s.arg(String("theta"))
    var x = s.arg(String("x"))
    var count = len(shapes) + 2
    if theta < 0 or x < 0 or law == "ksone" or law == "kstwo" or s.p.shapes[theta].count() != count:
        return -1
    if s.wants(String("theta")):
        var marks = rule_cut(columns[1], ord(","))
        for j in range(len(shapes)):  # small-loop(the law's shapes)
            if marks[j].endswith("--"):
                return -1
    var entries = s.p.line(theta)
    var keys: List[String] = [String("x")]
    var args: List[Int] = [s.p.line(x)]
    for j in range(count):  # small-loop(the law's parameters)
        if j < len(shapes):
            keys.append(shapes[j].copy())
        else:
            keys.append(String("loc") if j == len(shapes) else String("scale"))
        args.append(s.p.narrow(entries, 0, j, 1))
    var dims = s.p.dims(args[0])
    var each = s.call(String("stats.") + law + ".logpdf", keys, args, dims)
    var total = s.total(each)
    return s.p.scale(total, Float32(-1))


def _raw(call: RuleCall, mut s: RuleStatement, law: String, shapes: List[String], given: List[Int], k: Int,
         wanted: Bool) raises -> Int:
    """The standard law's k-th raw moment, k >= 1; -1 where a gradient in a shape is asked and none is known."""
    var keys = shapes.copy()
    keys.append(String("scale"))
    var args = given.copy()
    args.append(s.constant(1.0))
    var dims = s.p.dims(args[0])
    for j in range(1, len(args)):  # small-loop(the law's shapes)
        var both = s.p.add(s.p.full(dims, Float32(0)), args[j])
        dims = s.p.dims(both)
    var path = String("stats.") + law
    if k <= 2:
        var mean = s.call(path + ".mean", keys, args, dims)
        if k == 1:
            return mean
        var variance = s.call(path + ".var", keys, args, dims)
        var square = s.p.mul(mean, mean)
        return s.p.add(variance, square)
    var line = String("")
    if wanted:
        if rule_row(RAW_MOMENTS, law, line) < 0:
            return -1
        var names = shapes.copy()
        names.append(String("n"))
        names.append(String("E"))
        var values = given.copy()
        values.append(s.constant(Float64(k)))
        values.append(s.constant(1.0 if k % 2 == 0 else 0.0))
        return s.formula(rule_cut(line, ord("|"))[1], names, values)
    # (the law's own moment, a number here: its order is one of its arrays, a number of the call)
    var members = String("")
    for j in range(len(keys)):  # small-loop(the law's shapes)
        members += (String(", \"") if j > 0 else String("\"")) + keys[j] + "\": {\"@input\": " + String(j) + "}"
    return s.p.call(path + ".moment", args, members + ", \"order\": {\"@array\": " + String(k) + "}", dims)


def _wants_a_shape(s: RuleStatement, shapes: List[String]) -> Bool:
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        if s.wants(shapes[j]):
            return True
    return False


def _moment(call: RuleCall, mut s: RuleStatement, law: String, shapes: List[String], order: Int) raises -> Int:
    var given = _law_args(call, s, shapes)
    if len(given) != len(shapes):
        return -1
    var loc = s.number_or(call, String("loc"), 0.0)
    var scale = s.number_or(call, String("scale"), 1.0)
    var has_loc = s.arg(String("loc")) >= 0 or call.real("loc", 0.0) != 0.0
    var wanted = _wants_a_shape(s, shapes)
    # the constant term loc^n (order 0: the number 1, whose gradient is 0 in every parameter)
    var y = s.p.whole_power(loc, order) if order > 0 else -1
    if order == 0:
        y = s.p.scale(loc, Float32(0))
        y = s.p.add(y, s.p.scale(scale, Float32(0)))
        for j in range(len(given)):  # small-loop(the law's shapes)
            y = s.p.add(y, s.p.scale(given[j], Float32(0)))
        return _broad(call, s, y)
    var ways = 1.0
    for k in range(1, order + 1):  # small-loop(the order's terms)
        ways = ways * Float64(order - k + 1) / Float64(k)
        if not has_loc and k < order:
            continue
        var part = _raw(call, s, law, shapes, given, k, wanted)
        if part < 0:
            return -1
        var spread = s.p.whole_power(scale, k)
        var term = s.p.mul(part, spread)
        if k < order:
            var rest = s.p.whole_power(loc, order - k)
            term = s.p.mul(term, rest)
        term = s.p.scale(term, Float32(ways))
        y = term if y < 0 else s.p.add(y, term)
    return _broad(call, s, y)


def _broad(call: RuleCall, mut s: RuleStatement, y: Int) raises -> Int:
    """y repeated to the answer's extents (an argument the formula does not hold may be the one that is repeated)."""
    if s.p.shapes[y].count() == call.out_shape.count():
        return y
    var none = s.p.full(call.out_shape.dims(), Float32(0))
    return s.p.add(y, none)


def _expect(call: RuleCall, mut s: RuleStatement, law: String, shapes: List[String]) raises -> Int:
    var func = call.text("func", String("identity"))
    var given = _law_args(call, s, shapes)
    if len(given) != len(shapes):
        return -1
    # (an end given as an infinite number is no end)
    var low = s.arg(String("lb")) >= 0 or (call.at("lb") >= 0 and call.real("lb", 0.0) - call.real("lb", 0.0) == 0.0)
    var high = s.arg(String("ub")) >= 0 or (call.at("ub") >= 0 and call.real("ub", 0.0) - call.real("ub", 0.0) == 0.0)
    var has_loc = s.arg(String("loc")) >= 0 or call.real("loc", 0.0) != 0.0
    if not low and not high:
        if func == "identity":
            return _moment(call, s, law, shapes, 1)
        if func == "square":
            return _moment(call, s, law, shapes, 2)
    if _wants_a_shape(s, shapes) or (func == "log" and has_loc):
        return -1
    var scale = s.number_or(call, String("scale"), 1.0)
    if not low and not high:
        var one = s.p.number(scale, Float32(1))
        var slope = s.p.div(one, scale)
        var made = s.along(_broad(call, s, s.constant(0.0)), scale, slope)
        return made
    var loc = s.number_or(call, String("loc"), 0.0)
    var keys = shapes.copy()
    keys.append(String("loc"))
    keys.append(String("scale"))
    var args = given.copy()
    args.append(loc)
    args.append(scale)
    var dims = call.out_shape.dims()
    var path = String("stats.") + law
    # the probability of the interval, by the law's own distribution function and its rule
    var inside = -1
    var ends = List[Int]()
    var names: List[String] = [String("lb"), String("ub")]
    var given_ends: List[Bool] = [low, high]
    for e in range(2):  # small-loop(the two ends)
        ends.append(-1)
        if not given_ends[e]:
            continue
        ends[e] = s.number_or(call, names[e], 0.0)
        var at_keys: List[String] = [String("x")]
        var at_args: List[Int] = [ends[e]]
        for j in range(len(keys)):  # small-loop(the law's parameters)
            at_keys.append(keys[j].copy())
            at_args.append(args[j])
        var below = s.call(path + ".cdf", at_keys, at_args, dims)
        if e == 0:
            inside = s.p.sub(s.p.full(dims, Float32(1)), below)
        elif inside < 0:
            inside = below
        else:
            inside = s.p.sub(inside, s.p.sub(s.p.full(dims, Float32(1)), below))
    var conditional = call.truth("conditional", False)
    var whole = s.answer
    if conditional:
        whole = s.p.mul(s.answer, s.hold(inside))
    # int h' f and int h' (x - loc) / scale f
    var by_loc = inside
    var by_scale: Int
    if func == "log":
        by_scale = s.p.div(inside, scale)
    else:
        var first = whole
        var twice = Float32(1)
        if func == "square":
            # the same interval's integral of x
            var members = String("")
            var all_keys = keys.copy()
            var all_args = args.copy()
            for e in range(2):  # small-loop(the two ends)
                if ends[e] >= 0:
                    all_keys.append(names[e].copy())
                    all_args.append(ends[e])
            for j in range(len(all_keys)):  # small-loop(the call's arrays)
                members += (String(", \"") if j > 0 else String("\"")) + all_keys[j] + "\": {\"@input\": " + String(j) + "}"
            var linear = s.p.call(path + ".expect", all_args, members, dims)
            by_loc = linear
            twice = Float32(2)
        var moved = s.p.mul(loc, by_loc)
        var centred = s.p.sub(first, moved)
        by_scale = s.p.scale(s.p.div(centred, scale), twice)
        by_loc = s.p.scale(by_loc, twice)
    var y = s.p.add(whole, s.p.full(dims, Float32(0)))
    for e in range(2):  # small-loop(the two ends)
        if ends[e] < 0:
            continue
        var at_keys: List[String] = [String("x")]
        var at_args: List[Int] = [ends[e]]
        for j in range(len(keys)):  # small-loop(the law's parameters)
            at_keys.append(keys[j].copy())
            at_args.append(args[j])
        var density = s.call(path + ".pdf", at_keys, at_args, dims)
        var value = ends[e]
        if func == "square":
            value = s.p.mul(ends[e], ends[e])
        elif func == "log":
            value = s.log(ends[e])
        var edge = s.p.mul(value, density)
        if e == 0:
            edge = s.p.scale(edge, Float32(-1))
        var apart = s.p.sub(ends[e], loc)
        var standard = s.p.div(apart, scale)
        var turned = s.p.mul(edge, standard)
        by_loc = s.p.sub(by_loc, edge)
        by_scale = s.p.sub(by_scale, turned)
        y = s.along(y, ends[e], edge)
    if has_loc:
        y = s.along(y, loc, by_loc)
    y = s.along(y, scale, by_scale)
    if conditional:
        y = s.p.div(y, inside)
    return y


def _held_flag(call: RuleCall, name: String) -> Bool:
    return call.at(name) >= 0


def _fit(call: RuleCall, mut s: RuleStatement, law: String, columns: List[String], shapes: List[String]) raises -> Int:
    var data = s.arg(String("data"))
    var count = len(shapes) + 2
    var method = call.text("method", String("MLE"))
    if (data < 0 or columns[2] == "none" or call.output >= count or (method != "MLE" and method != "mle")
            or call.truth("censored", False)):
        return -1
    var marks = rule_cut(columns[1], ord(","))
    var free = List[Int]()
    var place = -1
    for j in range(count):  # small-loop(the law's parameters: at most six)
        var name = String("f") + String(j)
        if j >= len(shapes):
            name = String("floc") if j == len(shapes) else String("fscale")
        if _held_flag(call, name):
            continue
        if j < len(shapes) and marks[j].endswith("--"):
            return -1
        if j == call.output:
            place = len(free)
        free.append(j)
    var x = s.p.line(data)
    var n = s.p.dim(x, 0)
    if place < 0:
        # a parameter that is held: the data do not move it
        var none = s.p.scale(x, Float32(0))
        return s.p.add(s.p.line(s.answer), s.total(none))
    var loc_at = len(shapes)
    var loc_free = False
    for j in range(len(free)):  # small-loop(as above)
        loc_free = loc_free or free[j] == loc_at
    if loc_free and (law == "expon" or law == "uniform" or law == "halfnorm" or law == "laplace"):
        return _ordered_fit(call, s, law, x, n)
    var theta = List[Int]()
    for j in range(count):  # small-loop(the law's parameters)
        theta.append(s.p.line(s.others[j]))
    var moved = fitted_parameters(s, columns, shapes, x, theta, free, -1)
    if len(moved) == 0:
        return -1
    return s.p.add(s.p.line(s.answer), s.p.sub(moved[place], theta[place]))


def fitted_parameters(mut s: RuleStatement, columns: List[String], shapes: List[String], x: Int, theta: List[Int], free: List[Int],
                      stands: Int) raises -> List[Int]:
    """The parameters `theta` (the shapes, loc, scale: numbers no gradient passes) of the largest likelihood of the sample x (n), each of
    `free` as it moves with x by the implicit function theorem (module note), in `free`'s order; empty where the law's row has no
    second derivatives. `columns`: the law's row (`law_named`). `stands` (-1: none does): by free parameter, 1 where it stands still
    for a reason the shapes do not show (a search's bound). (Three functions' fits read it: stats.<law>.fit here, stats.fit and
    stats.goodness_of_fit in metricsfn/rules_samples_last.mojo; lane w1247 took it out of `_fit`.)"""
    var nothing_found = List[Int]()
    var count = len(shapes) + 2
    var marks = rule_cut(columns[1], ord(","))
    if columns[2] == "none":
        return nothing_found^
    for k in range(len(free)):  # small-loop(the free parameters)
        if free[k] < len(shapes) and marks[free[k]].endswith("--"):
            return nothing_found^
    var n = s.p.dim(x, 0)
    # the log density of one value as a graph of x and the parameters, differentiated twice
    var values: List[Int] = [x]
    for j in range(count):  # small-loop(the law's parameters)
        values.append(theta[j])
    var g = RuleGraph()
    var ids = List[Int]()
    for k in range(len(values)):  # small-loop(as above)
        ids.append(g.input(k))
    var made = List[Int]()
    try:
        made = _second_derivatives(g, columns, shapes, ids, free)
    except:
        return nothing_found^  # (a function of the density with no derivative of its own in the library)
    var lowered = rule_lowered(s.p, g, made, values)
    # (first, by free parameter; then the matrix, row by row; then the mixed ones with x)
    var m = len(free)
    var ones = s.p.full([n], Float32(1))
    var sums = List[Int]()
    for k in range(m + m * m):  # small-loop(at most 42 sums)
        var each = s.p.mul(ones, lowered[k])
        sums.append(s.p.sum(each, [0]))
    var slope = s.p.reshape(s.p.join(_some(sums, 0, m), 0), [m, 1])
    var curve = s.p.reshape(s.p.join(_some(sums, m, m * m), 0), [m, m])
    var mixed = List[Int]()
    for k in range(m):  # small-loop(the free parameters)
        mixed.append(s.p.reshape(s.p.mul(ones, lowered[m + m * m + k]), [1, n]))
    var by_x = s.p.join(mixed, 0)
    var unit = s.p.pattern(m, RULE_EQ)
    if stands >= 0:
        # a parameter that stands still: its row and column those of the identity, its equation 0 = 0
        var goes = s.p.reshape(s.p.sub(s.p.number(stands, Float32(1)), stands), [m, 1])
        slope = s.p.mul(slope, goes)
        by_x = s.p.mul(by_x, goes)
        curve = s.p.add(s.p.mul(curve, s.p.mul(goes, s.p.transpose(goes))),
                        s.p.mul(unit, s.p.sub(s.p.number(goes, Float32(1)), goes)))
    # (the pseudo-inverse, which a singular matrix does not stop: the guard reads what it is worth in words)
    var itself = s.p.sub(curve, curve)
    var nothing = s.p.number(curve, Float32(0))
    var finite = s.p.compare(RULE_EQ, itself, nothing)
    var clean = s.p.pick(finite, curve, nothing)
    var inverse = s.p.call(String("linalg.pinv"), [clean], String("\"a\": {\"@input\": 0}"), [m, m])
    by_x = s.p.matmul(inverse, by_x)
    by_x = s.p.scale(by_x, Float32(-1))
    if s.side == 1:
        # the Newton step from the estimate: 0 at a stationary point
        var step = s.p.matmul(inverse, slope)
        var again = s.p.matmul(curve, inverse)
        var off = s.p.abs(s.p.sub(again, unit))
        var solved = s.p.compare(RULE_LE, off, s.p.number(off, Float32(0.01)))
        var unsolved = s.p.sub(s.p.number(solved, Float32(1)), solved)
        s.refuse(unsolved, String("the likelihood is flat in a direction of its free parameters there"))
        var size = s.p.abs(step)
        var scale_size = s.p.abs(values[count])
        var limits = List[Int]()
        for k in range(m):  # small-loop(the free parameters)
            var own = s.p.abs(values[1 + free[k]])
            limits.append(s.p.scale(s.p.add(own, scale_size), Float32(0.001)))
        var limit = s.p.reshape(s.p.join(limits, 0), [m, 1])
        var near = s.p.compare(RULE_LE, size, limit)
        var away = s.p.sub(s.p.number(near, Float32(1)), near)  # (1 for a step that is no number too)
        s.refuse(away, String("the estimate is not a stationary point of the likelihood in its free parameters (a location at the ")
                 + "edge of the data, or a search that ended elsewhere), so the data do not move it by the implicit function theorem")
    var steps = s.p.matmul(s.hold(by_x), s.p.reshape(s.p.sub(x, s.hold(x)), [n, 1]))
    var moved = List[Int]()
    for k in range(m):  # small-loop(the free parameters)
        moved.append(s.p.add(theta[free[k]], s.p.reshape(s.p.narrow(steps, 0, k, 1), [1])))
    return moved^


def _some(values: List[Int], start: Int, count: Int) -> List[Int]:
    var found = List[Int]()
    for k in range(count):  # small-loop(at most 36 sums)
        found.append(values[start + k])
    return found^


def _second_derivatives(mut g: RuleGraph, columns: List[String], shapes: List[String], ids: List[Int],
                        free: List[Int]) raises -> List[Int]:
    """Of l = log f((x - loc) / scale, shapes) - log(scale), over the free parameters a, b: dl/da; d2l/da db, row by row; d2l/da dx.
    `ids`: x, the shapes, loc, scale. LAW_RULES' third column gives log f or, after a colon, its first derivatives in X and in
    each shape it serves."""
    var count = len(shapes)
    var loc = ids[1 + count]
    var scale = ids[2 + count]
    var moved = g.sub(ids[0], loc)
    var standard = g.div(moved, scale)
    var names: List[String] = [String("X")]
    var values: List[Int] = [standard]
    for j in range(count):  # small-loop(the law's shapes)
        names.append(shapes[j].copy())
        values.append(ids[1 + j])
    var explicit = columns[2].startswith(":")
    var made = rule_build(g, String(columns[2][byte=1:]) if explicit else columns[2].copy(), names, values)
    var slope = made[0] if explicit else rule_diff(g, made[0], standard)
    var marks = rule_cut(columns[1], ord(","))
    var firsts = List[Int]()
    for k in range(len(free)):  # small-loop(the free parameters)
        var d: Int
        if free[k] < count:
            var here = 1
            for j in range(free[k]):  # small-loop(the shapes the row serves before it)
                if not marks[j].endswith("--"):
                    here += 1
            d = made[here] if explicit else rule_diff(g, made[0], ids[1 + free[k]])
        elif free[k] == count:
            var over = g.div(slope, scale)
            var minus = g.number(-1.0)
            d = g.mul(minus, over)
        else:
            var one = g.number(1.0)
            var turned = g.mul(standard, slope)
            var both = g.add(one, turned)
            var over = g.div(both, scale)
            var minus = g.number(-1.0)
            d = g.mul(minus, over)
        firsts.append(d)
    var answers = firsts.copy()
    for a in range(len(free)):  # small-loop(the free parameters)
        for b in range(len(free)):  # small-loop(as above)
            answers.append(rule_diff(g, firsts[a], ids[1 + free[b]]))
    for a in range(len(free)):  # small-loop(as above)
        answers.append(rule_diff(g, firsts[a], ids[0]))
    return answers^


def _ordered_fit(call: RuleCall, mut s: RuleStatement, law: String, x: Int, n: Int) raises -> Int:
    """The laws whose location is an order statistic of the data (module note); fscale held moves the location alone."""
    var turned = s.p.scale(x, Float32(-1))
    var least = s.p.scale(s.p.largest(turned, [0]), Float32(-1))
    var loc = least
    if law == "laplace":
        var row = s.p.reshape(x, [1, n])
        var ordered = s.p.reshape(s.sorted(row), [n])
        var above = s.p.narrow(ordered, 0, n // 2, 1)
        var below = s.p.narrow(ordered, 0, (n - 1) // 2, 1)
        loc = s.p.scale(s.p.add(above, below), Float32(0.5))
    if call.output == 0:
        return loc
    if law == "uniform":
        return s.p.sub(s.p.largest(x, [0]), least)
    var away = s.p.sub(x, loc)
    if law == "expon":
        return s.mean(away, [0])
    if law == "laplace":
        return s.mean(s.p.abs(away), [0])
    return s.p.sqrt(s.mean(s.p.mul(away, away), [0]))
