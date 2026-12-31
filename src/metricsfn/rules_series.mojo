# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSITIES THAT ARE THEMSELVES A SUM OR AN INTEGRAL, by the derivative of that sum or integral (lane w1247, 2026-12-31): pdf and
logpdf of landau, levy_stable, ksone, kstwo and studentized_range, pmf and logpmf of nchypergeom_wallenius. The statement
(autograd/function_rule_state.mojo) writes the standard law's log density L again; the backward is L's derivative, and the pdf's that
times the answer. THE GUARD holds L to the function's own answer, to 0.0002 of the density (kstwo: and 4e-7 n of it, what the squarings
make of a float32's rounding), once, when the node is recorded; a backward does not pay it. Every sum below is a trapezoidal rule of a
smooth integrand, whose error falls by a factor of thousands for every halving of its step, and the slope's integrand is the density's
times factors of its own size: where the points resolve one they resolve the other. What the rule gives is then float32's own: 1e-5 of the
slope, and some 1e-3 of it at the guard's edge. Where the points do not resolve an integral the backward is refused in words.

  every density     log f(x) = L(X, shapes) - log scale, X = (x - loc) / scale
  levy_stable       Nolan's integral (1997), t in (0, 1), theta = -theta0 + W t, W = pi / 2 + theta0, for X > 0 (X < 0 is the law of -beta):
                    f = alpha / (pi |alpha - 1| X) int g e^-g dtheta,  g = X^p V(theta), p = alpha / (alpha - 1). At alpha = 1 (a number of
                    the call) with beta not 0: f = 1 / (2 |beta|) int g e^-g dtheta, g = e^(-pi X / (2 beta)) V. alpha = 1 with beta = 0 is
                    Cauchy's law. Next to X = 0, |X| < 0.01, the characteristic function's integral, whose X has no pole. S0 moves X by
                    beta tan(pi alpha / 2); a scale moves S1's X at alpha = 1 by 2 beta log(scale) / pi
                    the points: w = log(t / (1 - t)), the integrand's peak w0 found on four grids each finer, w = w0 + r sinh(u), r the
                    length over which g turns, 97 points u
  landau            levy_stable at alpha = beta = 1
  studentized_range f(q) = E_s [ s k (k - 1) int phi(z) phi(z - q s) (Phi(z) - Phi(z - q s))^(k - 2) dz ], s the root of a chi-square variable
                    over its v degrees; z = q s / 2 + y, even in y: 26 points y, 96 of log s
  ksone             Smirnov's sum over j of C(n, j) x (x + j / n)^(j - 1) (1 - x - j / n)^(n - j), a term of it x / p times the binomial
                    mass at p = x + j / n; f its slope, differentiated once more. n + 1 values an element, 16 million in all: no other limit on n
  kstwo             twice ksone's density where the two sides exclude each other (x >= 1/2) or meet with a probability below 1e-8 (n x^2 >=
                    3); below, F = c (H^n)_00 with H the matrix of Durbin and of Marsaglia, Tsang and Wang in h = 1 + floor(n x) - n x, c =
                    n! e^n / n^n, and the tangent matrix carried beside H through the squarings: f = -n c d/dh (H^n)_00. n at most 1000:
                    a squaring doubles the relative error it is given, so the answer's is n times a float32's, 1e-4 there
  wallenius         log P(x) = log int_0^1 (1 - t^(w / D))^x (1 - t^(1 / D))^y dt + a constant, D = w (n - x) + (M - n - y), y = N - x. Its slope
                    in the odds w is the mean, under the integrand, of (M - n - y) / (w D) x h(w s / D) - (n - x) / D y h(s / D), h(z) = z /
                    (e^z - 1), t = e^-s. 64 points of log s across the peak

The points stand still: no gradient passes them, and an integral does not depend on where its points are. MEMORY: a fixed number of values
an element (97, 2496, 64), n + 1 for ksone, and for kstwo a matrix of about 12 n values an element, refused above 16 million in all.

A WHOLE NUMBER n (ksone, kstwo) has no derivative and is given as a number of the call. Outside the support every derivative is 0, as in
metricsfn/rules_laws_table.mojo.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: the extent of kstwo's matrix is a function of n alone
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, stated_number
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_text import rule_array_names, rule_cut, rule_row
from metricsfn.rules_chi_places import chi_places, series_log_sum, still_value as _still
from metricsfn.rules_laws_table import LAW_RULES

#: inside the discrete laws' range (metricsfn/rule_rows_laws.mojo `holds`), past the numbers metricsfn/rules_discrete.mojo uses
comptime SERIES_RULE = 20110

#: function | the arguments it is served in | what else has to hold
comptime SERIES_NAMES: StaticString = """
stats.landau.pdf,stats.landau.logpdf|x, loc, scale|
stats.levy_stable.pdf,stats.levy_stable.logpdf|x, loc, scale, alpha, beta|, alpha not 1 where it is given as a tensor
stats.ksone.pdf,stats.ksone.logpdf|x, loc, scale|, with n given as a number
stats.kstwo.pdf,stats.kstwo.logpdf|x, loc, scale|, with n given as a number of at most 1000
stats.studentized_range.pdf,stats.studentized_range.logpdf|x, loc, scale, k, df|
stats.nchypergeom_wallenius.pmf,stats.nchypergeom_wallenius.logpmf|odds|: the others are whole numbers
"""

comptime _MOST_PAIRS = 16777216
comptime _RANGE_HALF = 26  # y
comptime _REACH = 48  # the points u of a stable law on either side of its peak
comptime _GRID = 32  # the places of a search on either side of its middle
comptime _WAVES = 192  # the points of the characteristic function's integral
comptime _PEAK = 64  # the points of Wallenius' integral


def fn_series_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return SERIES_RULE if rule_row(SERIES_NAMES, name, row) >= 0 else -1


def fn_series_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if rule_row(SERIES_NAMES, name, row) < 0:
        return String("")
    var columns = rule_cut(row, ord("|"))
    var more = columns[2].copy() if columns[2].byte_length() > 0 else String(" only")
    return String(". Its rule gives gradients with respect to ") + columns[1] + more


def fn_series_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var parts = rule_cut(call.name, ord("."))
    if call.output != 0:
        return -1
    if parts[1] == "nchypergeom_wallenius":
        return _wallenius(call, s, parts[2] == "logpmf")
    return _density(call, s, parts[1], parts[2] == "logpdf")


# ------------------------------------------------------------------------------------------------ steps
def _argument(call: RuleCall, mut s: RuleStatement, name: String, default: Float64, needed: Bool) raises -> Int:
    """Argument `name`: its tensor, or the number it was given as, or `default`; -1 for a `needed` one that was not given."""
    var v = s.arg(name)
    if v >= 0:
        return v
    var number = default
    if not stated_number(call, name, number):
        if needed:
            return -1
        number = default
    return s.constant(number)


def _wide(mut s: RuleStatement, v: Int, more: Int) raises -> Int:
    """v with `more` axes of length 1 at its end, along which points are summed."""
    var dims = s.p.dims(v)
    for _ in range(more):  # small-loop(one axis or two)
        dims.append(1)
    return s.p.reshape(v, dims)


# ------------------------------------------------------------------------------------------------ the frame of a density
def _density(call: RuleCall, mut s: RuleStatement, law: String, logs: Bool) raises -> Int:
    var row = String("")
    if rule_row(LAW_RULES, law, row) < 0:
        return -1
    var names = rule_array_names(rule_cut(row, ord("|"))[1])
    var x = _argument(call, s, String("x"), 0.0, True)
    var loc = _argument(call, s, String("loc"), 0.0, False)
    var scale = _argument(call, s, String("scale"), 1.0, False)
    if x < 0:
        return -1
    var shapes = List[Int]()
    var numbers = List[Float64]()
    var known = List[Bool]()
    for j in range(len(names)):  # small-loop(the law's shapes: at most two)
        var v = _argument(call, s, names[j], 0.0, True)
        if v < 0:
            return -1
        shapes.append(v)
        var number = 0.0
        known.append(stated_number(call, names[j], number))
        numbers.append(number)
    var whole = 0
    if law == "ksone" or law == "kstwo":
        if not known[0] or numbers[0] != Float64(Int(numbers[0])) or s.wants(String("n")):
            return -1
        if numbers[0] < 1.0 or numbers[0] > (Float64(_MOST_PAIRS) if law == "ksone" else 1000.0):
            return -1
        whole = Int(numbers[0])
    var stable = law == "levy_stable"
    var unit = law == "landau" or (stable and known[0] and numbers[0] == 1.0)
    if stable and unit and s.wants(String("alpha")):
        return -1
    var zero_form = stable and call.text("parameterization", String("S1")) == "S0"

    # the standard variable, and a place inside the support where the density is 0, whose gradient is 0
    var z = s.formula(String("(x-l)/c"), [String("x"), String("l"), String("c")], [x, loc, scale])
    var inside = _still(s, String("gt(r,-3.4028234e38)") if logs else String("gt(r,0)"), [String("r")], [s.answer])
    s.refuse(_formula(s.p, String("1-eq(r,r)"), [String("r")], [s.answer], List[String]())[0], String("the density is not a number"))
    s.loose = True  # (the logarithm of a density of 0 is not finite, and moves with nothing)
    var made: Int
    if law == "landau":
        z = s.p.pick(inside, z, s.constant(0.0))
        made = _unit_stable(s, z, s.constant(1.0))
    elif stable:
        z = stable_variable(s, z, shapes, scale, unit, zero_form)
        var side = _still(s, String("where(ge(b,0),1,-1)"), [String("b")], [shapes[1]])
        z = s.p.pick(inside, z, side)
        if unit and known[1] and numbers[1] == 0.0:
            if s.wants(String("beta")):
                return -1
            made = s.formula(String("-1.1447298858494002-log1p(z*z)"), [String("z")], [z])
        elif unit:
            made = _unit_stable(s, z, shapes[1])
        else:
            made = _stable(s, z, shapes[0], shapes[1])
    elif law == "studentized_range":
        z = s.p.pick(inside, z, s.constant(1.0))
        made = _range(s, z, shapes[0], shapes[1])
    elif law == "ksone":
        z = s.p.pick(inside, z, s.constant(0.5 / Float64(whole)))
        made = _smirnov(s, z, whole)
    else:
        z = s.p.pick(inside, z, s.constant(1.0 / Float64(whole)))
        made = _kolmogorov(s, z, whole)
    if made < 0:
        return -1

    # held to the answer, and joined to it: an element outside gives nothing
    made = s.formula(String("m-log(c)"), [String("m"), String("c")], [made, scale])
    var own = _still(s, String("where(i,r,0)") if logs else String("log(where(i,r,1))"), [String("i"), String("r")], [inside, s.answer])
    var share = 0.0002 + (0.0000004 * Float64(whole) if law == "kstwo" else 0.0)  # (module note, THE GUARD)
    var off = _formula(s.p, String("i*(1-le(abs(m-k),t+0.000002*abs(k)))"), [String("i"), String("m"), String("k"), String("t")],
                       [inside, s.hold(made), own, s.constant(share)], List[String]())[0]
    s.refuse(off, String("the points of the rule's integral do not give the density in float32"))
    var weight = inside if logs else _still(s, String("where(i,r,0)"), [String("i"), String("r")], [inside, s.answer])
    var moved = s.p.mul(s.p.sub(made, s.hold(made)), weight)
    return s.p.add(s.answer, moved)


# ------------------------------------------------------------------------------------------------ studentized_range
#: b, and A = Phi(y + c) - Phi(y - c), c = b / 2, for a small c by its series; y >= 0, so both are upper tails
comptime RANGE_INNER: StaticString = (
    "b=q*exp(x);c=0.5*b;A=where(lt(b,0.02),0.3989422804014327*b*exp(-0.5*y*y)*(1+b*b*(y*y-1)*0.041666666666666664),"
    "ndtr(c-y)-ndtr(-c-y));"
)


def range_points(mut s: RuleStatement, q: Int, k: Int, v: Int, mut counted: Int) raises -> List[Int]:
    """The integral's variables q, k, v, x, d, y, each with two axes more (metricsfn/rules_series_fit.mojo reads them too): x the places
    of log s and d the logarithms of their weights, y half the integrand's points, which `counted` weighs."""
    var df = _wide(s, v, 2)
    var steps = -1
    var logs = chi_places(s, df, steps)
    var half = _still(s, String("0.2*y"), [String("y")], [_counting(s.p, _RANGE_HALF)])
    counted = _still(s, String("where(eq(y,0),0.2,0.4)"), [String("y")], [half])
    return [_wide(s, q, 2), _wide(s, k, 2), df, logs, steps, half]


def range_terms(mut s: RuleStatement, at: List[Int]) raises -> List[Int]:
    """The logarithms of the density's terms and of the chi-square variable's, over `range_points`."""
    var names: List[String] = [String("q"), String("k"), String("v"), String("x"), String("d"), String("y")]
    var each = s.formula(String(RANGE_INNER) + "v*(x-0.5*expm1(2*x))+x+d-0.25*b*b-y*y+(k-2)*log(A+1e-37)", names, at)
    var over = s.formula(String("v*(x-0.5*expm1(2*x))+d"), [String("v"), String("x"), String("d")], [at[2], at[3], at[4]])
    return [each, over]


def _range(mut s: RuleStatement, q: Int, k: Int, v: Int) raises -> Int:
    """The log density of the studentized range at q > 0 (module note)."""
    var counted = -1
    var both = range_terms(s, range_points(s, q, k, v, counted))
    var over = both[1]
    var top = series_log_sum(s, both[0], counted, 2)
    var under = series_log_sum(s, over, -1, 2)
    return s.formula(String("log(0.15915494309189535*k*(k-1))+t-u"), [String("k"), String("t"), String("u")], [k, top, under])


# ------------------------------------------------------------------------------------------------ the stable laws
#: e = log g at w = log(t / (1 - t)): q = t, r = 1 - t. Every sine is taken of the distance to the nearer end, where it is 0
comptime _ENDS: StaticString = "q=sigmoid(w);r=sigmoid(-w);M=lt(q,r);"
comptime _ANGLE: StaticString = (
    "S=W*q;R=W*r;u=where(M,sin(c+S),sin(R));v=where(M,sin(a*S),sin(d+a*R));t=where(M,sin(c+(1-a)*S),sin(d+(a-1)*R));"
    "e=a/(a-1)*(Z+log(u)-log(v))+log(t)-log(u)-0.5*log(1+y*y)/(a-1);"
)
comptime _UNIT_ANGLE: StaticString = (
    "S=3.141592653589793*q;R=3.141592653589793*r;u=where(M,sin(S),sin(R));C=where(M,cos(S),-cos(R));"
    "H=1.5707963267948966*(1-b)+b*S;e=-1.5707963267948966*x/b+log(0.6366197723675814*H/u)-H*C/(b*u);"
)
#: log(g e^-g), far down where g is past e^20
comptime _WEIGHED: StaticString = "where(lt(e,20),e-exp(e),-1000000000)"


def _peaked(mut s: RuleStatement, angle: String, names: List[String], values: List[Int], mut weights: Int) raises -> Int:
    """The points w of an integral of g e^-g (module note), and the logarithms of their weights dw. `values`, each with one more axis:
    what log g is written with."""
    var known = names.copy()
    known.append(String("w"))
    var held = List[Int]()
    for j in range(len(values)):  # small-loop(the expression's values: at most seven)
        held.append(s.hold(values[j]))
    var line = _still(s, String("k-32"), [String("k")], [_counting(s.p, 2 * _GRID + 1)])
    var middle = s.constant(0.0)
    var step = 1.0
    var tried = String(_ENDS) + angle + _WEIGHED + "+log(q)+log(r)"
    for _ in range(4):  # small-loop(four grids, each sixteen times as fine)
        var places = s.p.add(middle, s.p.scale(line, Float32(step)))
        var at = held.copy()
        at.append(places)
        var height = _formula(s.p, tried, known, at, List[String]())[0]
        var last: List[Int] = [s.p.rank(height) - 1]
        var best = s.p.compare(RULE_EQ, height, s.p.largest(height, last))
        var found = s.p.div(s.p.sum(s.p.mul(best, places), last), s.p.sum(best, last))
        middle = s.hold(found)
        step *= 0.0625
    # the length over which g turns there
    var ends = List[Int]()
    for j in range(2):  # small-loop(two places about the peak)
        var at = held.copy()
        at.append(s.p.add(middle, s.p.number(middle, Float32(0.015625 if j == 1 else -0.015625))))
        ends.append(_formula(s.p, String(_ENDS) + angle + "e", known, at, List[String]())[0])
    var length = _still(s, String("1/(1+32*abs(a-b))"), [String("a"), String("b")], ends)
    var points = _counting(s.p, 2 * _REACH + 1)
    var spread = String("K=40/l;h=log(K+sqrt(1+K*K))*0.020833333333333332;E=exp((k-48)*h);")
    var by: List[String] = [String("m"), String("l"), String("k")]
    var at: List[Int] = [middle, length, points]
    weights = _still(s, spread + "log(0.5*l*h*(E+1/E))", by, at)
    return _still(s, spread + "m+0.5*l*(E-1/E)", by, at)


def stable_variable(mut s: RuleStatement, z: Int, shapes: List[Int], scale: Int, unit: Bool, zero_form: Bool) raises -> Int:
    """The variable the integral is written in, of z = (x - loc) / scale in the parameterization S1 or (`zero_form`) S0; `unit`: alpha is
    1 (module note)."""
    var names: List[String] = [String("z"), String("a"), String("b"), String("c")]
    var given: List[Int] = [z, shapes[0], shapes[1], scale]
    if unit and not zero_form:
        return s.formula(String("z-0.6366197723675814*b*log(c)"), names, given)
    if not unit and zero_form:
        return s.formula(String("z+b*sin(1.5707963267948966*a)/cos(1.5707963267948966*a)"), names, given)
    return z


def _unit_stable(mut s: RuleStatement, x: Int, beta: Int) raises -> Int:
    """The log density at alpha = 1, beta not 0 (module note); the law of -beta is that of -x."""
    var side = _still(s, String("where(ge(b,0),1,-1)"), [String("b")], [beta])
    var turned = s.p.mul(x, side)
    var size = s.p.mul(beta, side)
    var names: List[String] = [String("x"), String("b")]
    var values: List[Int] = [_wide(s, turned, 1), _wide(s, size, 1)]
    var weights = -1
    var places = _peaked(s, String(_UNIT_ANGLE), names, values, weights)
    names.append(String("w"))
    names.append(String("o"))
    values.append(places)
    values.append(weights)
    var each = s.formula(String(_ENDS) + _UNIT_ANGLE + _WEIGHED + "+log(q)+log(r)+o", names, values)
    var total = series_log_sum(s, each, -1, 1)
    return s.formula(String("0.4515827052894549+t-log(b)"), [String("t"), String("b")], [total, size])  # (log(pi / 2))


def _stable(mut s: RuleStatement, z: Int, alpha: Int, beta: Int) raises -> Int:
    """The log density at alpha not 1 (module note), z S1's variable."""
    var pair: List[String] = [String("a"), String("b")]
    var bend = s.formula(String("b*sin(1.5707963267948966*a)/cos(1.5707963267948966*a)"), pair, [alpha, beta])
    var near = _still(s, String("lt(abs(z),0.01)"), [String("z")], [z])
    var side = _still(s, String("where(lt(z,0),-1,1)"), [String("z")], [z])
    var size = s.formula(String("log(where(n,1,s*z))"), [String("n"), String("s"), String("z")], [near, side, z])
    var y = s.p.mul(bend, side)
    # A = arctan(y) = alpha theta0, by the Cauchy law's distribution function
    var angle = _still(s, String("3.141592653589793*(cauchy.cdf[x](y)-0.5)"), [String("y")], [y])
    # (y less itself held, times the middle of its slope there and that slope held: the arctangent's first derivative and its second)
    var turn = s.formula(String("1/(1+y*y)"), [String("y")], [y])
    var between = s.p.scale(s.p.add(turn, s.hold(turn)), Float32(0.5))
    angle = s.p.add(angle, s.p.mul(s.p.sub(y, s.hold(y)), between))
    var two: List[String] = [String("A"), String("a")]
    var given: List[Int] = [angle, alpha]
    var width = s.formula(String("1.5707963267948966+A/a"), two, given)
    # the distances of theta0 from pi / 2 and of alpha W from pi: 0 at the ends of beta, which rounding must not pass
    var low = s.formula(String("1.5707963267948966-A/a"), two, given)
    var high = s.formula(String("3.141592653589793-1.5707963267948966*a-A"), two, given)
    low = s.p.add(low, _still(s, String("where(gt(c,0),0,-c)"), [String("c")], [low]))
    high = s.p.add(high, _still(s, String("where(gt(c,0),0,-c)"), [String("c")], [high]))
    var names: List[String] = [String("Z"), String("W"), String("c"), String("d"), String("a"), String("y")]
    var values: List[Int] = [_wide(s, size, 1), _wide(s, width, 1), _wide(s, low, 1), _wide(s, high, 1), _wide(s, alpha, 1),
                             _wide(s, y, 1)]
    var weights = -1
    var places = _peaked(s, String(_ANGLE), names, values, weights)
    names.append(String("w"))
    names.append(String("o"))
    values.append(places)
    values.append(weights)
    var each = s.formula(String(_ENDS) + _ANGLE + _WEIGHED + "+log(q)+log(r)+o", names, values)
    var total = series_log_sum(s, each, -1, 1)
    var far = s.formula(String("log(0.3183098861837907*a*W/abs(a-1))-Z+t"), [String("a"), String("W"), String("Z"), String("t")],
                        [alpha, width, size, total])
    # next to z = 0: (1 / (pi alpha)) int e^(u / alpha - e^u) cos(z e^(u / alpha) - bend e^u) du
    var held = s.hold(_wide(s, alpha, 1))
    var points = _counting(s.p, _WAVES)
    var u = _still(s, String("(3.3+17*a)*k/191-17*a"), [String("a"), String("k")], [held, points])
    var step = _still(s, String("0.3183098861837907*(3.3+17*a)/191"), [String("a")], [held])
    var close = s.p.pick(near, z, s.constant(0.0))
    var waves = s.formula(String("S=exp(u);h*exp(u/a-S)*cos(z*exp(u/a)-y*S)/a"),
                          [String("u"), String("h"), String("a"), String("z"), String("y")],
                          [u, step, _wide(s, alpha, 1), _wide(s, close, 1), _wide(s, bend, 1)])
    var last = s.p.rank(waves) - 1
    var sum = s.p.sum(waves, [last])
    var middle = s.p.reshape(sum, s.p.lead(sum, 1))
    middle = s.formula(String("log(where(n,f,1))"), [String("n"), String("f")], [near, middle])
    return s.p.pick(near, middle, far)


# ------------------------------------------------------------------------------------------------ the Kolmogorov-Smirnov statistics
def _smirnov(mut s: RuleStatement, x: Int, n: Int) raises -> Int:
    """The log density of D+ of n observations at 0 < x < 1 (module note)."""
    if s.p.shapes[x].count() * (n + 1) > _MOST_PAIRS:
        return -1
    var size = s.constant(Float64(n))
    var counted = _counting(s.p, n + 1)
    var wide = _wide(s, x, 1)
    var three: List[String] = [String("x"), String("j"), String("n")]
    var given: List[Int] = [wide, counted, size]
    var held = _still(s, String("lt(x+j/n,1)"), three, given)
    var p = s.formula(String("P=x+j/n;where(lt(P,1),P,0.5)"), three, given)
    var logs = s.call(String("stats.binom.logpmf"), [String("k"), String("n"), String("p")], [counted, size, p], s.p.dims(p))
    var kept = s.p.pick(held, logs, s.p.number(logs, Float32(-1.0e9)))
    var last: List[Int] = [s.p.rank(kept) - 1]
    var top = s.hold(s.p.largest(kept, last))
    var each = s.formula(String("m*exp(g-t)/p*(x*(n-j)/(1-p)-x*j/p-j/(n*p))"),
                         [String("m"), String("g"), String("t"), String("p"), String("x"), String("n"), String("j")],
                         [held, kept, top, p, wide, size, counted])
    var sum = s.p.sum(each, last)
    var made = s.p.add(s.log(sum), top)
    return s.p.reshape(made, s.p.lead(made, 1))


def _kolmogorov(mut s: RuleStatement, x: Int, n: Int) raises -> Int:
    """The log density of D of n observations at 1 / (2 n) < x < 1 (module note)."""
    var many = Float64(n)
    if s.p.shapes[x].count() * (n + 1) > _MOST_PAIRS:
        return -1
    if n == 1:
        return s.p.add(_smirnov(s, x, n), s.constant(0.6931471805599453))
    var size = s.constant(many)
    var two: List[String] = [String("x"), String("n")]
    var low = _still(s, String("lt(x,0.5)*lt(n*x*x,3)"), two, [x, size])
    var apart = s.p.pick(low, s.constant(min(0.6, dsqrt64(3.0 / many))), x)
    var above = s.p.add(_smirnov(s, apart, n), s.constant(0.6931471805599453))
    # the band of counts d = -K .. K about the line, K = floor(n x), in a matrix that holds the widest
    var close = s.p.pick(low, x, s.constant(1.0 / many))
    var half = min(n // 2, Int(dsqrt64(3.0 * many))) + 1
    var m = 2 * half + 1
    if s.p.shapes[close].count() * m * m > _MOST_PAIRS:
        return -1
    var band = _still(s, String("floor(n*x)"), two, [close, size])
    var h = s.formula(String("k+1-n*x"), [String("k"), String("x"), String("n")], [band, close, size])
    var line = _still(s, String("i-h"), [String("i"), String("h")], [_counting(s.p, m), s.constant(Float64(half))])
    var names: List[String] = [String("K"), String("h"), String("d"), String("e")]
    var values: List[Int] = [_wide(s, band, 2), _wide(s, h, 2), s.p.reshape(line, [m, 1]), s.p.reshape(line, [1, m])]
    # H from d to e, J = e + 1 - d jumps in one unit of time at the rate 1: A the paths that may leave below, B those that may enter above
    var head = String("j=e+1-d;J=where(ge(j,0),j,0);I=where(gt(J,0),J-1,0);A=eq(d,-K);B=eq(e,K);V=where(gt(h,0.5),2*h-1,0);")
    head += "O=le(abs(d),K)*le(abs(e),K)*ge(j,0)*exp(-1-lgamma(J+1));"
    var power = s.formula(head + "O*(1-(A+B)*pow(h,J)+A*B*pow(V,J))", names, values)
    var slope = s.formula(head + "O*(2*A*B*J*pow(V,I)*gt(h,0.5)-(A+B)*J*pow(h,I))", names, values)
    var row = _still(s, String("eq(d,0)"), [String("d")], [s.p.reshape(line, [1, m])])
    var turned = -1
    var left = n
    while left > 0:  # small-loop(the bits of n: at most ten)
        if left % 2 == 1:
            var second = s.p.matmul(row, slope)
            if turned >= 0:
                second = s.p.add(second, s.p.matmul(turned, power))
            turned = second
            row = s.p.matmul(row, power)
        left //= 2
        if left > 0:
            slope = s.p.add(s.p.matmul(power, slope), s.p.matmul(slope, power))
            power = s.p.matmul(power, power)
    var own = s.p.narrow(turned, -1, half, 1)
    own = s.p.reshape(own, s.p.lead(own, 2))
    # c = n! e^n / n^n by Stirling's series; an element of the other side takes 1
    var below = s.formula(String("0.9189385332046727+1.5*log(n)+1/(12*n)-1/(360*n*n*n)+log(where(i,-f,1))"),
                          [String("n"), String("i"), String("f")], [size, low, own])
    return s.p.pick(low, below, above)


# ------------------------------------------------------------------------------------------------ Wallenius' noncentral hypergeometric law
def _wallenius(call: RuleCall, mut s: RuleStatement, logs: Bool) raises -> Int:
    if s.wants(String("k")) or s.wants(String("loc")) or s.wants(String("M")) or s.wants(String("n")) or s.wants(String("N")):
        return -1
    var given: List[String] = [String("k"), String("M"), String("n"), String("N"), String("odds")]
    var letters: List[String] = [String("k"), String("M"), String("n"), String("N"), String("w")]
    var values = List[Int]()
    for j in range(len(given)):  # small-loop(the law's arguments)
        var v = _argument(call, s, given[j], 0.0, True)
        if v < 0:
            return -1
        values.append(v)
    var odds = values[4]
    letters.append(String("l"))
    values.append(_argument(call, s, String("loc"), 0.0, False))
    var inside = _still(s, String("gt(r,-3.4028234e38)") if logs else String("gt(r,0)"), [String("r")], [s.answer])
    s.refuse(_formula(s.p, String("1-eq(r,r)"), [String("r")], [s.answer], List[String]())[0], String("the mass is not a number"))
    s.loose = logs
    letters.append(String("O"))
    values.append(inside)
    # x white balls and y others drawn, u and v of each left, D; outside the support one ball of each
    var head = String("X=where(O,k-l,0);Y=where(O,N-k+l,0);U=where(O,n-k+l,1);V=where(O,M-n-N+k-l,1);D=w*U+V;")
    var words: List[String] = [String("X&"), String("Y&"), String("w/where(gt(D,0),D,1)&"), String("1/where(gt(D,0),D,1)&"),
                               String("where(gt(D,0),V/(w*D),0)&"), String("where(gt(D,0),U/D,0)")]
    var made = _formula(s.p, head + words[0] + words[1] + words[2] + words[3] + words[4] + words[5], letters, values, List[String]())
    var names: List[String] = [String("x"), String("y"), String("a"), String("b")]
    var held = List[Int]()
    for j in range(4):  # small-loop(the integrand's numbers)
        held.append(_wide(s, made[j], 1))
    # the integrand's peak in u = log s: its slope 1 - s + x h(a s) + y h(b s) falls from 1 + x + y
    names.append(String("l"))
    names.append(String("h"))
    var low = _still(s, String("0*x-1"), [String("x")], [held[0]])
    var high = _still(s, String("log(x+y+2)+1"), [String("x"), String("y")], [held[0], held[1]])
    for _ in range(12):  # small-loop(the halvings of one bracket)
        var at = held.copy()
        at.append(low)
        at.append(high)
        var halved = _formula(s.p, String("u=0.5*(l+h);S=exp(u);G=gt(1-S+x/exprel(a*S)+y/exprel(b*S),0);where(G,u,l)&where(G,h,u)"),
                              names, at, List[String]())
        low = halved[0]
        high = halved[1]
    held.append(low)
    held.append(high)
    names.append(String("i"))
    held.append(_counting(s.p, _PEAK))
    # its points, across the bend there and the tail e^((1 + x + y) u) below it
    var text = String("u=0.5*(l+h);S=exp(u);A=1/exprel(a*S);B=1/exprel(b*S);T=1/sqrt(S+x*A*(A+a*S-1)+y*B*(B+b*S-1));")
    text += "E=7*T+17/(1+x+y);z=u-E+(E+7*T)*i/" + String(_PEAK - 1) + ";S=exp(z);z-S+where(gt(x,0),x*log(-expm1(-a*S)),0)"
    text += "+where(gt(y,0),y*log(-expm1(-b*S)),0)&x/exprel(a*S)&y/exprel(b*S)"
    var parts = _formula(s.p, text, names, held, List[String]())
    var last: List[Int] = [s.p.rank(parts[0]) - 1]
    var weight = s.exp(s.p.sub(parts[0], s.p.largest(parts[0], last)))
    var total = s.p.sum(weight, last)
    var means = List[Int]()
    for j in range(1, 3):  # small-loop(the two kinds of balls)
        var mean = s.p.div(s.p.sum(s.p.mul(weight, parts[j]), last), total)
        means.append(s.p.reshape(mean, s.p.lead(mean, 1)))
    var by: List[String] = [String("A"), String("B"), String("P"), String("Q"), String("O"), String("r")]
    var at: List[Int] = [made[4], made[5], means[0], means[1], inside, s.answer]
    var slope = _formula(s.p, String("where(O,A*P-B*Q,0)") if logs else String("where(O,r*(A*P-B*Q),0)"), by, at, List[String]())[0]
    return s.along(s.answer, odds, slope)
