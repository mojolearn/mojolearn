# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTION OBJECTS IN THEIR ARGUMENTS AND IN THE NUMBERS THEY WERE MADE OF (lane w1247, 2026-12-31): the methods of
stats.Normal, Uniform, Logistic, Binomial, Mixture, rv_histogram, rv_discrete, rv_continuous and UnivariateDistribution, which are the
functions stats.distribution_*, and the functions that make the one array an object holds, its LAW (core/dist_law_words.mojo THE LAW).
One statement each (autograd/function_rule_state.mojo).

IN x, p, logp, loc AND scale, whatever the law: with f = distribution_pdf of the same law, X = loc + scale Z,
  dF = f (dx - dloc - (x - loc) / scale dscale); a quantile q: dq = dp / f(q) + dloc + (q - loc) / scale dscale; the logarithms over
  the probability; the mean, the variance, the deviation, the median and the entropy in loc and scale.

IN THE LAW'S OWN NUMBERS, where the law is one of three forms, which its number of words says and its codes confirm (THE GUARD: any other
array is refused in words):
  PLAIN      m components, each of 18 words: a base without a shape, normal, uniform or logistic, shifted and scaled (Normal, Uniform and a
             Mixture of them), or each of 10: logistic, or binomial by itself. F = sum w_k G((t - a_k) / b_k), and the density, the quantile
             (dq = -dF / f at q) and the moments of that sum
  HISTOGRAM  5 n + 14 words: the density h_i between the edges e_i and e_(i + 1)
  POINTS     4 n + 12 words, read by pmf and logpmf alone (for another function the number of words may be another form's): the mass at x
A word a method does not need (a corner, a table's tails) has the gradient 0: the numbers it is made of have theirs. What makes a law gives
every word of it its derivative: a corner is loc + scale times the base's, a table's tails the sums of its masses.

REFUSED in words: a Mixture of a law of 18 words with one of 10 (Normal with Logistic: the number of words alone is known when a rule is
bound, and it does not say which component is which); a law truncated, ordered, transformed or with a shape of its own (make_distribution, whose loc and scale are the methods'
arguments too), in its words; the density in x of such a law; whole numbers (the points of a law on whole numbers, n of a binomial law).

CARE: once per node, output and set of shapes; the loops are over a law's components. State: none. Unsafe memory operations: none."""
from core.contin_d64 import CONT_LOGISTIC, CONT_UNIFORM
from core.dist_law_words import DL_HIST, DL_MAGIC, DL_POINTS, DLO_AFFINE
from core.law_codes import ST_BINOM, ST_MORE, ST_NORM
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LT
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_text import rule_cut, rule_row

#: inside the discrete laws' range (metricsfn/rule_rows_laws.mojo `holds`)
comptime OBJECTS_RULE = 20120

#: function | the arguments it is served in | what the refusal adds
comptime OBJECT_NAMES: StaticString = """
stats.distribution_pdf,stats.distribution_logpdf|x, loc, scale, law|, of a law made of normal, uniform and logistic ones or of a histogram
stats.distribution_pmf,stats.distribution_logpmf|law|, of a binomial law or one of points
stats.distribution_cdf,stats.distribution_logcdf,stats.distribution_ccdf,stats.distribution_logccdf|x, y, loc, scale, law|, where the law itself is plain or a histogram
stats.distribution_icdf,stats.distribution_iccdf|p, loc, scale, law|, where the law itself is plain
stats.distribution_ilogcdf,stats.distribution_ilogccdf|logp, law|, where the law itself is plain
stats.distribution_median,stats.distribution_mean,stats.distribution_variance,stats.distribution_standard_deviation|loc, scale, law|, where the law itself is plain
stats.distribution_skewness,stats.distribution_kurtosis|law|, where it is plain
stats.distribution_entropy|loc, scale, law|, where the law itself is plain and no mixture
stats.normal_distribution|mu, sigma|
stats.uniform_distribution|a, b|
stats.binomial_distribution|p|: n is a whole number
stats.mixture_distribution|components, weights|
stats.histogram_distribution|counts, bins|
stats.discrete_distribution|pk|, and xk where its values differ
"""

comptime _MOST_PAIRS = 16777216
comptime _UNIFORM = ST_MORE + CONT_UNIFORM
comptime _LOGISTIC = ST_MORE + CONT_LOGISTIC


def fn_objects_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return OBJECTS_RULE if rule_row(OBJECT_NAMES, name, row) >= 0 else -1


def fn_objects_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if rule_row(OBJECT_NAMES, name, row) < 0:
        return String("")
    var columns = rule_cut(row, ord("|"))
    return String(". Its rule gives gradients with respect to ") + columns[1] + columns[2]


def fn_objects_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    if call.output != 0:
        return -1
    var name = String(call.name[byte=6:])
    if not name.startswith("distribution_"):
        return _made(call, s, name)
    var what = String(name[byte=13:])
    var law = s.arg(String("law"))
    if law < 0 or s.p.rank(law) < 1:
        return -1
    var form = _Form(s, law)
    var inner = s.wants(String("law"))
    if what == "pmf" or what == "logpmf":
        return _mass(call, s, law, form, what)
    if what == "pdf" or what == "logpdf" or inner:
        return _by_form(call, s, law, form, what)
    return _by_density(call, s, law, what)


# ------------------------------------------------------------------------------------------------ the law's form
struct _Form(Copyable, Movable):
    """Which of the forms the law's number of words is (module note): `size` words a component of a plain law (18 or 10, 0: not plain),
    `count` of them; `bins` of a histogram; `points`."""
    var size: Int
    var count: Int
    var bins: Int
    var points: Int

    def __init__(out self, s: RuleStatement, law: Int):
        var words = s.p.dim(law, 0)
        self.size = 0
        self.count = 0
        self.bins = 0
        self.points = (words - 12) // 4 if words >= 16 and (words - 12) % 4 == 0 else 0
        if words > 2 and (words - 2) % 18 == 0:
            self.size = 18
        elif words == 12:
            self.size = 10
        elif words >= 19 and (words - 14) % 5 == 0 and s.p.rank(law) == 1:
            self.bins = (words - 14) // 5
        elif words > 2 and (words - 2) % 10 == 0:
            self.size = 10
        if self.size > 0:
            self.count = (words - 2) // self.size


def _word(mut s: RuleStatement, law: Int, k: Int) raises -> Int:
    """Word `k` of the law, of the shape of its parameters (an array of extent 1 where they are numbers)."""
    var one = s.p.narrow(law, 0, k, 1)
    if s.p.rank(law) == 1:
        return one
    var dims = List[Int]()
    for j in range(1, s.p.rank(law)):  # small-loop(the parameters' axes)
        dims.append(s.p.dim(law, j))
    return s.p.reshape(one, dims)


def _codes(mut s: RuleStatement, law: Int, at: Int, value: Int, words: String) raises:
    """Refuses a law whose word `at` is not `value`."""
    var off = _formula(s.p, String("1-eq(c,v)"), [String("c"), String("v")], [_word(s, law, at), s.constant(Float64(value))],
                       List[String]())[0]
    s.refuse(off, words)


def _plain(mut s: RuleStatement, law: Int, form: _Form, whole: Bool) raises -> List[Int]:
    """Of each component of a plain law five values: its weight, its base's code, the shift and the scale (0 and 1 in the form of 10 words,
    whose first two shapes stand in their place where `whole`: a binomial law's n and p)."""
    var words = String("the law is not made of normal, uniform, logistic or binomial ones, shifted and scaled")
    _codes(s, law, 0, DL_MAGIC, words)
    _codes(s, law, 1, form.count, words)
    var made = List[Int]()
    for k in range(form.count):  # small-loop(the law's components)
        var at = 2 + form.size * k
        _codes(s, law, at + 3, 2, words)
        _codes(s, law, at + 2, 1 if form.size == 18 else 0, words)
        _codes(s, law, at + 4, 0, words)
        var base = s.hold(_word(s, law, at + 1))
        var text = String("1-eq(b,n)-eq(b,u)-eq(b,l)")
        if form.size == 10:
            text += "-eq(b,o)"
        else:
            _codes(s, law, at + 10, DLO_AFFINE, words)
        s.refuse(_formula(s.p, text, [String("b"), String("n"), String("u"), String("l"), String("o")],
                          [base, s.constant(Float64(ST_NORM)), s.constant(Float64(_UNIFORM)), s.constant(Float64(_LOGISTIC)),
                           s.constant(Float64(ST_BINOM))], List[String]())[0], words)
        # (the weight of a law that is no mixture is 1 and is read by nothing)
        made.append(_word(s, law, at) if form.count > 1 else s.constant(1.0))
        made.append(base)
        if form.size == 18:
            made.append(_word(s, law, at + 11))
            made.append(_word(s, law, at + 12))
        elif whole:
            made.append(_word(s, law, at + 5))
            made.append(_word(s, law, at + 6))
        else:
            made.append(s.constant(0.0))
            made.append(s.constant(1.0))
    return made^


def _base_formula(mut s: RuleStatement, text: String, t: Int, one: List[Int], k: Int) raises -> Int:
    """`text` over z, the point t in component k's own unit, its scale b, its shift a, its weight w, and N, U, which say that its base is the
    normal law, the uniform one (neither: the logistic one)."""
    var flags = String("N=eq(c,") + String(ST_NORM) + ");U=eq(c," + String(_UNIFORM) + ");z=(t-a)/b;"
    return s.formula(flags + text, [String("w"), String("c"), String("a"), String("b"), String("t")],
                     [one[4 * k], one[4 * k + 1], one[4 * k + 2], one[4 * k + 3], t])


def _summed(mut s: RuleStatement, text: String, t: Int, parts: List[Int]) raises -> Int:
    var total = -1
    for k in range(len(parts) // 4):  # small-loop(the law's components)
        var own = _base_formula(s, text, t, parts, k)
        total = own if total < 0 else s.p.add(total, own)
    return total


comptime _LOWER: StaticString = "w*where(N,ndtr(z),where(U,where(lt(z,0),0,where(gt(z,1),1,z)),sigmoid(z)))"
comptime _UPPER: StaticString = "w*where(N,ndtr(-z),where(U,where(lt(z,0),1,where(gt(z,1),0,1-z)),sigmoid(-z)))"
comptime _DENSITY: StaticString = (
    "w/b*where(N,0.3989422804014327*exp(-0.5*z*z),where(U,ge(z,0)*le(z,1),sigmoid(z)*sigmoid(-z)))"
)


# ------------------------------------------------------------------------------------------------ in the arguments, any law
def _density_of(mut s: RuleStatement, call: RuleCall, law: Int, x: Int) raises -> Int:
    """The law's own density at x, with the call's loc and scale: a number."""
    var args: List[Int] = [s.hold(law), s.hold(x)]
    var members = String("\"law\": {\"@input\": 0}, \"x\": {\"@input\": 1}")
    var names: List[String] = [String("loc"), String("scale")]
    for k in range(2):  # small-loop(loc and scale)
        var v = s.arg(names[k])
        if v >= 0:
            members += String(", \"") + names[k] + "\": {\"@input\": " + String(len(args)) + "}"
            args.append(s.hold(v))
        elif call.at(names[k]) >= 0:
            members += String(", \"") + names[k] + "\": " + String(call.real(names[k], 0.0))
    return s.p.call(String("stats.distribution_pdf"), args, members, call.out_shape.dims())


def _moved_point(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """What x does in the law's own unit, times the scale: x - loc - Z scale, Z = (x - loc) / scale a number."""
    var loc = s.number_or(call, String("loc"), 0.0)
    var scale = s.number_or(call, String("scale"), 1.0)
    var z = _formula(s.p, String("(x-l)/c"), [String("x"), String("l"), String("c")], [x, loc, scale], List[String]())[0]
    return s.p.sub(s.p.sub(x, loc), s.p.mul(s.hold(z), scale))


def _along(mut s: RuleStatement, y: Int, moves: Int, slope: Int) raises -> Int:
    return s.along(y, moves, slope)


def _by_density(call: RuleCall, mut s: RuleStatement, law: Int, what: String) raises -> Int:
    """The gradients in the arguments, the law a number (module note)."""
    var answer = s.answer
    if what.endswith("cdf") and not what.startswith("i"):
        var x = s.arg(String("x"))
        if x < 0:
            return -1
        var upper = what.endswith("ccdf")
        var y = s.arg(String("y"))
        var sign = Float32(-1.0 if upper != (y >= 0) else 1.0)  # (between x and y: F(y) - F(x))
        var over = -1
        if what.startswith("log"):
            over = s.exp(s.p.scale(answer, Float32(-1)))
        var made = answer
        for k in range(2 if y >= 0 else 1):  # small-loop(one point or two)
            var point = x if k == 0 else y
            var slope = s.p.scale(_density_of(s, call, law, point), sign if k == 0 else -sign)
            if over >= 0:
                slope = s.p.mul(slope, over)
            made = _along(s, made, _moved_point(call, s, point), slope)
        return made
    if what == "median" or what.startswith("i"):
        var held = s.hold(answer if s.p.rank(answer) > 0 else s.p.line(answer))
        var loc = s.number_or(call, String("loc"), 0.0)
        var scale = s.number_or(call, String("scale"), 1.0)
        var z = _formula(s.p, String("(x-l)/c"), [String("x"), String("l"), String("c")], [held, loc, scale], List[String]())[0]
        var made = _along(s, _along(s, held, loc, s.p.number(held, Float32(1))), scale, z)
        if what == "median":
            return made
        var p = s.arg(String("logp") if what.startswith("ilog") else String("p"))
        if p < 0:
            return -1
        var density = _density_of(s, call, law, answer)
        var text = String("exp(p)/f") if what.startswith("ilog") else String("1/f")
        if what.endswith("ccdf"):
            text = String("-") + text
        # (a uniform or a histogram's law: an end of the support answers from inside)
        var slope = _formula(s.p, text, [String("p"), String("f")], [p, density], List[String]())[0]
        return _along(s, made, p, slope)
    # the summaries in loc and scale
    var loc = s.number_or(call, String("loc"), 0.0)
    var scale = s.number_or(call, String("scale"), 1.0)
    var known = answer if s.p.rank(answer) > 0 else s.p.line(answer)
    var text = String("0*c")
    if what == "mean":
        text = String("(r-l)/c")
    elif what == "variance":
        text = String("2*r/c")
    elif what == "standard_deviation":
        text = String("r/c")
    elif what == "entropy":
        text = String("1/c")
    else:
        return -1
    var slope = _formula(s.p, text, [String("r"), String("l"), String("c")], [known, loc, scale], List[String]())[0]
    var made = _along(s, known, scale, slope)
    if s.arg(String("loc")) < 0:
        return made
    return _along(s, made, loc, s.p.number(known, Float32(1 if what == "mean" else 0)))


# ------------------------------------------------------------------------------------------------ in the law's own numbers
def _place(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """Point `name` in the law's own unit: (x - loc) / scale."""
    var x = s.arg(name)
    if x < 0:
        return -1
    if s.arg(String("loc")) < 0 and s.arg(String("scale")) < 0 and call.at("loc") < 0 and call.at("scale") < 0:
        return x
    return s.formula(String("(x-l)/c"), [String("x"), String("l"), String("c")],
                     [x, s.number_or(call, String("loc"), 0.0), s.number_or(call, String("scale"), 1.0)])


def _by_form(call: RuleCall, mut s: RuleStatement, law: Int, form: _Form, what: String) raises -> Int:
    if form.size == 0:
        if form.bins == 0:
            return -1
        return _histogram(call, s, law, form.bins, what)
    if form.size == 10 and s.wants(String("law")) and what.endswith("cdf") and not what.startswith("i"):
        return _with_successes(call, s, law, form, what)
    var parts = _plain(s, law, form, False)
    if form.size == 10:
        # (a binomial law by itself: its words are read by its masses and its distribution function)
        s.refuse(_formula(s.p, String("eq(c,") + String(ST_BINOM) + ")", [String("c")], [parts[1]], List[String]())[0],
                 String("the law is binomial, whose rule serves its masses and its distribution functions"))
    var scale = s.number_or(call, String("scale"), 1.0)
    var loc = s.number_or(call, String("loc"), 0.0)
    var made: Int
    if what == "pdf" or what == "logpdf":
        var t = _place(call, s, String("x"))
        if t < 0:
            return -1
        made = s.p.div(_summed(s, String(_DENSITY), t, parts), scale)
        if what == "logpdf":
            s.loose = True  # (minus infinity where the density is 0, and no gradient)
            made = _logarithm(s, made)
            return _where_finite(s, made)
    elif what.endswith("cdf") and not what.startswith("i"):
        var t = _place(call, s, String("x"))
        if t < 0:
            return -1
        var upper = what.endswith("ccdf")
        var u = _place(call, s, String("y"))
        made = _summed(s, String(_UPPER) if upper else String(_LOWER), t, parts)
        if u >= 0:
            var other = _summed(s, String(_LOWER), u, parts)
            if upper:  # (1 - F(y) + F(x))
                made = s.formula(String("1-a+b"), [String("a"), String("b")], [other, _summed(s, String(_LOWER), t, parts)])
            else:
                made = s.p.sub(other, made)
        if what.startswith("log"):
            s.loose = True
            return _where_finite(s, _logarithm(s, made))
    elif what == "median" or what.startswith("i"):
        # F(q) = p with q the answer less loc over the scale: dq = (dp - dF at q) / f(q)
        var known = s.p.line(s.answer) if s.p.rank(s.answer) == 0 else s.answer
        var q = s.hold(_formula(s.p, String("(r-l)/c"), [String("r"), String("l"), String("c")], [known, loc, scale],
                                List[String]())[0])
        var upper = what.endswith("ccdf")
        var density = s.hold(_summed(s, String(_DENSITY), q, parts))
        var level = s.constant(0.5)
        if what != "median":
            level = s.arg(String("logp") if what.startswith("ilog") else String("p"))
            if level < 0:
                return -1
            if what.startswith("ilog"):
                level = s.exp(level)
        var missed = s.p.sub(level, _summed(s, String(_UPPER) if upper else String(_LOWER), q, parts))
        var near = _formula(s.p, String("1-le(abs(m),0.00002+0.002*p)"), [String("m"), String("p")], [missed, level], List[String]())[0]
        s.refuse(near, String("the law's distribution function at the answer is not the probability"))
        var step = s.p.div(s.p.sub(missed, s.hold(missed)), density)
        var own = s.p.add(q, s.p.scale(step, Float32(-1)) if upper else step)
        return s.p.add(s.p.mul(own, scale), loc)
    else:
        made = _moments(call, s, parts, what)
        if made < 0:
            return -1
        if what == "mean":
            made = s.p.add(s.p.mul(made, scale), loc)
        elif what == "variance":
            made = s.p.mul(made, s.p.mul(scale, scale))
        elif what == "standard_deviation":
            made = s.p.mul(made, scale)
        elif what == "entropy":
            made = s.p.add(made, s.log(scale))
        if s.arg(String("loc")) >= 0:
            made = s.p.add(made, s.p.scale(loc, Float32(0)))
    stated_checked(s, _wide(call, s, made), s.answer)
    return _wide(call, s, made)


def _wide(call: RuleCall, mut s: RuleStatement, v: Int) raises -> Int:
    """v in the answer's extents."""
    if s.p.shapes[v].count() == call.out_shape.count():
        return v
    return s.p.add(v, s.p.full(call.out_shape.dims(), Float32(0)))


def _logarithm(mut s: RuleStatement, v: Int) raises -> Int:
    """log v, 0 where v is not above 0."""
    return s.formula(String("log(where(gt(v,0),v,1))"), [String("v")], [v])


def _where_finite(mut s: RuleStatement, made: Int) raises -> Int:
    """The logarithm `made` where the answer is finite, the answer itself elsewhere."""
    var finite = s.hold(_formula(s.p, String("gt(r,-3.4e38)"), [String("r")], [s.answer], List[String]())[0])
    var none = s.p.number(finite, Float32(0))
    stated_checked(s, s.p.pick(finite, made, none), s.p.pick(finite, s.answer, none), "0.002")
    return s.p.pick(finite, made, s.answer)


def _moments(call: RuleCall, mut s: RuleStatement, parts: List[Int], what: String) raises -> Int:
    """The mean, the variance, .. of the sum of components: E Y = sum w (a + b m), and the central moments of each component about that."""
    var none = s.constant(0.0)
    # (the base's mean, variance and fourth central moment: normal 0, 1, 3; uniform 1/2, 1/12, 1/80; logistic 0, pi^2 / 3, 7 pi^4 / 15)
    var mean = _summed(s, String("w*(a+b*0.5*U)"), none, parts)
    if what == "mean":
        return mean
    if what == "entropy":
        if len(parts) != 4:
            return -1
        return _base_formula(s, String("log(b)+where(N,1.4189385332046727,where(U,0,2))"), none, parts, 0)
    var spread = String("D=a+b*0.5*U-t;V=b*b*where(N,1,where(U,0.08333333333333333,3.289868133696453));")
    var variance = _summed(s, spread + "w*(D*D+V)", mean, parts)
    if what == "variance":
        return variance
    if what == "standard_deviation":
        return s.p.sqrt(variance)
    if what == "skewness":
        var third = _summed(s, spread + "w*D*(D*D+3*V)", mean, parts)
        return s.formula(String("m/(v*sqrt(v))"), [String("m"), String("v")], [third, variance])
    if what != "kurtosis":
        return -1
    var fourth = _summed(s, spread + "w*(D*D*D*D+6*D*D*V+b*b*b*b*where(N,3,where(U,0.0125,45.457575763598)))", mean, parts)
    var less = String("-3") if call.text("convention", String("non-excess")).lower() == "excess" else String("")
    return s.formula(String("m/(v*v)") + less, [String("m"), String("v")], [fourth, variance])


def _with_successes(call: RuleCall, mut s: RuleStatement, law: Int, form: _Form, what: String) raises -> Int:
    """The distribution functions of a law of ten words: the logistic law, which has no number of its own, or the binomial one, in p."""
    if form.count != 1 or s.arg(String("y")) >= 0:
        return -1
    var parts = _plain(s, law, form, True)
    var t = _place(call, s, String("x"))
    if t < 0:
        return -1
    var binomial = s.hold(_formula(s.p, String("eq(c,") + String(ST_BINOM) + ")", [String("c")], [parts[1]], List[String]())[0])
    var names: List[String] = [String("B"), String("n"), String("p"), String("t")]
    var values: List[Int] = [binomial, parts[2], parts[3], t]
    var upper = what.endswith("ccdf")
    # (in the points of a binomial law nothing moves: they are whole numbers)
    var text = String("k=where(B,floor(t),0);m=where(B,n,1);q=where(B,p,0.5);where(B,")
    text += String("bdtrc(k,m,q),sigmoid(-t))") if upper else String("bdtr(k,m,q),sigmoid(t))")
    var made = s.formula(text, names, values)
    if what.startswith("log"):
        s.loose = True
        return _where_finite(s, _logarithm(s, _wide(call, s, made)))
    made = _wide(call, s, made)
    stated_checked(s, made, s.answer)
    return made


def _mass(call: RuleCall, mut s: RuleStatement, law: Int, form: _Form, what: String) raises -> Int:
    if s.wants(String("x")) or s.wants(String("loc")):
        return -1
    var t = _place(call, s, String("x"))
    if t < 0:
        return -1
    var made: Int
    if form.size == 10:
        var parts = _plain(s, law, form, True)
        s.refuse(_formula(s.p, String("1-eq(c,") + String(ST_BINOM) + ")", [String("c")], [parts[1]], List[String]())[0],
                 String("the law has no masses"))
        made = s.call(String("stats.binom.pmf"), [String("k"), String("n"), String("p")], [t, s.hold(parts[2]), parts[3]],
                      call.out_shape.dims())
    else:
        var n = form.points
        if n < 1 or s.p.rank(law) != 1 or s.p.shapes[t].count() * n > _MOST_PAIRS:
            return -1
        _codes(s, law, 3, DL_POINTS, String("the law is not one of points"))
        _codes(s, law, 5, 2, String("the law is not one of points"))
        _codes(s, law, 4, 0, String("the law is not one of points"))
        var own = s.p.compare(RULE_EQ, s.p.reshape(t, [s.p.shapes[t].count(), 1]), s.p.reshape(s.p.narrow(law, 0, 12, n), [1, n]))
        made = s.p.matmul(own, s.p.reshape(s.p.narrow(law, 0, 12 + n, n), [n, 1]))
        made = s.p.reshape(made, call.out_shape.dims())
    if what == "logpmf":
        s.loose = True
        return _where_finite(s, _logarithm(s, made))
    stated_checked(s, made, s.answer)
    return made


def _histogram(call: RuleCall, mut s: RuleStatement, law: Int, n: Int, what: String) raises -> Int:
    """A density h_i between the edges e_i and e_(i + 1)."""
    var words = String("the law is not a histogram's")
    _codes(s, law, 3, DL_HIST, words)
    _codes(s, law, 4, 0, words)
    _codes(s, law, 5, n + 1, words)
    var edges = s.p.narrow(law, 0, 11 + n, n + 1)
    var low = s.p.narrow(edges, 0, 0, n)
    var high = s.p.narrow(edges, 0, 1, n)
    var heights = s.p.narrow(law, 0, 12 + 2 * n, n)
    var scale = s.number_or(call, String("scale"), 1.0)
    var names: List[String] = [String("h"), String("a"), String("b"), String("t")]
    var made: Int
    if what == "mean" or what == "variance" or what == "standard_deviation":
        var mean = s.total(s.formula(String("0.5*h*(b-a)*(a+b)"), names, [heights, low, high, heights]))
        if what == "mean":
            made = s.p.add(s.p.mul(mean, scale), s.number_or(call, String("loc"), 0.0))
        else:
            made = s.total(s.formula(String("u=a-t;v=b-t;h*(v-u)*(u*u+u*v+v*v)/3"), names, [heights, low, high, mean]))
            made = s.p.mul(made, s.p.mul(scale, scale))
            if what == "standard_deviation":
                made = s.p.sqrt(made)
        if s.arg(String("loc")) >= 0:
            made = s.p.add(made, s.p.scale(s.arg(String("loc")), Float32(0)))
        made = _wide(call, s, made)
        stated_checked(s, made, s.answer)
        return made
    var t = _place(call, s, String("x"))
    if t < 0 or s.p.shapes[t].count() * n > _MOST_PAIRS or s.arg(String("y")) >= 0:
        return -1
    var wide = s.p.dims(t)
    wide.append(1)
    var values: List[Int] = [heights, low, high, s.p.reshape(t, wide)]
    var text: String
    if what == "pdf" or what == "logpdf":
        # (a bin holds its lower edge, the last one both)
        var last = _formula(s.p, String("eq(i,n-1)"), [String("i"), String("n")], [_counting(s.p, n), s.constant(Float64(n))],
                            List[String]())[0]
        names.append(String("l"))
        values.append(s.hold(last))
        text = String("h*where(l,ge(t,a)*le(t,b),ge(t,a)*lt(t,b))")
    elif what == "cdf" or what == "logcdf":
        text = String("h*where(lt(t,a),0,where(gt(t,b),b-a,t-a))")
    elif what == "ccdf" or what == "logccdf":
        text = String("h*where(lt(t,a),b-a,where(gt(t,b),0,b-t))")
    else:
        return -1
    var each = s.formula(text, names, values)
    var total = s.p.sum(each, [s.p.rank(each) - 1])
    made = s.p.reshape(total, s.p.lead(total, 1))
    if what == "pdf" or what == "logpdf":
        made = s.p.div(made, scale)
    made = _wide(call, s, made)
    if what.startswith("log"):
        s.loose = True
        return _where_finite(s, _logarithm(s, made))
    stated_checked(s, made, s.answer)
    return made


# ------------------------------------------------------------------------------------------------ what makes a law
def _made(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """The law's words as they move with what it is made of: every word that does not is the answer's own."""
    s.loose = True  # (an end of an unbounded support is a word of the law)
    var known = s.hold(s.answer)
    if s.p.rank(known) < 1:
        return -1
    var words = s.p.dim(known, 0)
    var over = s.p.dims(known)
    over[0] = 1
    if name == "normal_distribution" or name == "uniform_distribution":
        if words != 20:
            return -1
        var normal = name == "normal_distribution"
        var a = s.number_or(call, String("mu") if normal else String("a"), 0.0)
        var b = s.number_or(call, String("sigma") if normal else String("b"), 1.0)
        # the two ends (words 10 and 11: a normal law's are infinite), the shift (13) and the scale (14)
        var first = _row(s, words, 13, over)
        var second = _row(s, words, 14, over)
        var loc = s.p.mul(first, _across(s, a, over))
        var scale = s.p.mul(second, _across(s, b, over))
        var steps = s.p.add(loc, scale)
        if not normal:
            var low = s.p.mul(s.p.sub(s.p.add(first, _row(s, words, 10, over)), second), _across(s, a, over))
            var high = s.p.mul(s.p.add(second, _row(s, words, 11, over)), _across(s, b, over))
            steps = s.p.add(low, high)
        return s.p.add(known, s.p.sub(steps, s.hold(steps)))
    if name == "binomial_distribution":
        if words != 12 or s.wants(String("n")):
            return -1
        # the two shapes n and p are words 7 and 8; the ends of its support, 0 and n, stand still between p = 0 and 1
        var p = s.number_or(call, String("p"), 0.5)
        var steps = s.p.mul(_row(s, words, 8, over), _across(s, p, over))
        return stated_beside(s, s.p.add(known, s.p.sub(steps, s.hold(steps))))
    if name == "mixture_distribution":
        return _joined(s, words)
    if s.p.rank(known) != 1:
        return -1
    if name == "histogram_distribution":
        return _histogram_words(call, s, known, words)
    return _points_words(s, known, words)


def _row(mut s: RuleStatement, words: Int, k: Int, over: List[Int]) raises -> Int:
    """1 at word k of a law of `words` words and 0 elsewhere, against the axes of its parameters."""
    var dims = List[Int](length=len(over), fill=1)
    dims[0] = words
    var line = _formula(s.p, String("eq(i,k)"), [String("i"), String("k")], [_counting(s.p, words), s.constant(Float64(k))],
                        List[String]())[0]
    return s.p.reshape(line, dims)


def _across(mut s: RuleStatement, v: Int, over: List[Int]) raises -> Int:
    """A parameter over the law's axes of parameters, behind one axis of length 1 (`over`)."""
    var dims = List[Int](length=len(over), fill=1)
    var rank = s.p.rank(v)
    if s.p.shapes[v].count() == 1:
        return s.p.reshape(v, dims)
    for j in range(rank):  # small-loop(the parameter's axes)
        dims[len(over) - rank + j] = s.p.dim(v, j)
    return s.p.reshape(v, dims)


def _joined(mut s: RuleStatement, words: Int) raises -> Int:
    var components = s.items(String("components"))
    var m = len(components)
    var weights = s.arg(String("weights"))
    if m < 1:
        return -1
    var parts: List[Int] = [s.constant(Float64(DL_MAGIC)), s.constant(Float64(m))]
    for j in range(m):  # small-loop(the components)
        var own = s.p.line(components[j])
        var n = s.p.dim(own, 0)
        parts.append(s.p.narrow(s.p.line(weights), 0, j, 1) if weights >= 0 else s.constant(1.0 / Float64(m)))
        parts.append(s.p.narrow(own, 0, 3, n - 3))
    var made = s.p.join(parts, 0)
    if s.p.dim(made, 0) != words:
        return -1
    return stated_beside(s, made)


def _held_words(mut s: RuleStatement, known: Int, made: Int) raises -> Int:
    """`made`, the words written again, held to the law's own."""
    stated_checked(s, made, known)
    return stated_beside(s, made)


def _histogram_words(call: RuleCall, mut s: RuleStatement, known: Int, words: Int) raises -> Int:
    var counts = s.arg(String("counts"))
    var edges = s.arg(String("bins"))
    var n = (words - 14) // 5
    if counts < 0 or edges < 0 or 5 * n + 14 != words or s.p.shapes[counts].count() != n or s.p.shapes[edges].count() != n + 1:
        return -1
    counts = s.p.line(counts)
    edges = s.p.line(edges)
    var widths = s.p.sub(s.p.narrow(edges, 0, 1, n), s.p.narrow(edges, 0, 0, n))
    # counts, or densities (density=True); where the call does not say, densities where the widths differ (core/dist_law_entry.mojo
    # `_histogram`)
    var share = s.p.div(counts, s.total(counts))
    var masses = share
    var each = s.p.mul(counts, widths)
    var dense = s.p.div(each, s.total(each))
    if call.at("density") >= 0:
        if call.truth("density", True):
            masses = dense
    elif n > 1:
        var apart = _formula(s.p, String("gt(abs(w-f),0.00000001+0.00001*f)"), [String("w"), String("f")],
                             [widths, s.p.narrow(widths, 0, 0, 1)], List[String]())[0]
        masses = s.p.pick(s.hold(s.p.worst(apart)), dense, share)
    var ladder = s.p.pattern(n, RULE_GT)
    var column = s.p.reshape(masses, [n, 1])
    var one = s.constant(1.0)
    var below = s.p.line(s.p.matmul(ladder, column))  # (the masses before each edge but the last)
    var above = s.p.line(s.p.matmul(s.p.pattern(n, RULE_LT), column))  # (those after each edge but the first)
    var parts: List[Int] = [s.p.narrow(known, 0, 0, 10), s.p.narrow(edges, 0, 0, 1), s.p.narrow(edges, 0, n, 1)]
    if n > 1:
        parts.append(s.p.narrow(edges, 0, 1, n - 1))
    parts.append(edges)
    parts.append(s.p.div(masses, widths))
    parts.append(below)
    parts.append(one)
    parts.append(one)
    parts.append(above)
    return _held_words(s, known, s.p.join(parts, 0))


def _points_words(mut s: RuleStatement, known: Int, words: Int) raises -> Int:
    var points = s.arg(String("xk"))
    var masses = s.arg(String("pk"))
    var n = (words - 12) // 4
    if points < 0 or masses < 0 or 4 * n + 12 != words or s.p.shapes[masses].count() != n:
        return -1
    var row = s.p.reshape(points, [1, n])
    var order = s.places(row, False)
    var rising = s.picked(row, order)
    var own = s.picked(s.p.reshape(masses, [1, n]), order)
    var column = s.p.reshape(own, [n, 1])
    # the masses up to each point (the last tail is 1), and those past it
    var parts: List[Int] = [s.p.narrow(known, 0, 0, 10), s.p.reshape(s.p.narrow(rising, 1, 0, 1), [1]),
                            s.p.reshape(s.p.narrow(rising, 1, n - 1, 1), [1]), s.p.line(rising), s.p.line(own)]
    if n > 1:
        var up_to = s.p.line(s.p.matmul(s.p.pattern(n, RULE_GE), column))
        parts.append(s.p.narrow(up_to, 0, 0, n - 1))
    parts.append(s.constant(1.0))
    parts.append(s.p.line(s.p.matmul(s.p.pattern(n, RULE_LT), column)))
    return _held_words(s, known, s.p.join(parts, 0))
