# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTION FUNCTIONS AND SUMMARIES OF THE DISCRETE LAWS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d) T4): cdf, sf, mean, var, std and stats (its mean and variance) in the parameters that are no whole numbers, one
statement (autograd/function_rule_state.mojo) and a line a law. With K = floor(k - loc) and F the distribution function:

  law | parameters | F | mean | variance

  parameters   `n-`: a whole number, or a parameter in which the answer has no derivative in the library's functions
  F            "F:" F itself as an expression, differentiated by autograd/function_rules_expr.mojo;
               "D:" its derivative in each parameter ("-" none), R the value of F;
               "S"  the sum of the masses up to K, each with the mass' own rule (a finite support whose size is given as numbers)
  mean, variance   expressions, or "S": the first and second moment of the masses
sf has the derivatives of 1 - F, std those of the variance's square root. k and loc are whole numbers: F is a step in them. loc
moves the mean by itself.

HOW THE ROWS ARE DERIVED
  binom         dF/dp = -n b(K; n - 1, p): the masses' derivatives n (b(j - 1; n - 1) - b(j; n - 1)) add up to one term
  poisson       dF/dmu = -f(K), by the same sum; skellam, the difference of two: -f(K) in mu1, f(K + 1) in mu2
  nbinom        F = I_p(n, K + 1), so dF/dp is the beta density; in n it is the derivative of an incomplete beta function's shape
  logser        F = -S / L, S = sum p^j / j, L = log(1 - p): dF/dp = (F - 1 + p^K) / ((1 - p) L)
  yulesimon     1 - F = K B(K, alpha + 1)
  zipf, zipfian the sums 1 + 2^-s + .. + m^-s = H(m, s) and their limit zeta(s), written by Euler's and Maclaurin's formula from
                the seventh term on (`_harmonic`, `_zeta`): six powers, the integral, and the terms s/12, s(s+1)(s+2)/720 and
                s .. (s+4)/30240; what is left out is below 1e-9 of the sum for s up to 5. The integral is written with exprel, so
                a = 1 is no pole
  dlaplace      F = e^(a K) / (1 + e^-a) below 0 and 1 - e^(-a K) / (1 + e^a) from 0 on
  boltzmann, planck   z / (1 - z) = 1 / expm1(lambda) and z / (1 - z)^2 = 1 / (expm1(lambda) (1 - e^-lambda)), z = e^-lambda
  poisson_binom its mean is sum p and its variance sum p (1 - p) over p's last axis; F is linear in each p, by the rule of its mass
                (metricsfn/rules_poisson_binom.mojo)
  nchypergeom_wallenius   the sums of its masses, whose slope in the odds is metricsfn/rules_series.mojo's
No line: hypergeom, nhypergeom, randint (whole numbers alone).

CARE: once per node, output and set of shapes. State: none; no code but the table and one statement."""
from autograd.function_rule_kit import RuleCall, RULE_LE
from autograd.function_rule_state import RuleStatement, stated_number
from autograd.function_rule_steps import _counting
from autograd.rule_text import rule_array_names, rule_cut, rule_row
from metricsfn.rules_laws import law_named

comptime DISCRETE_FIRST = 20100
comptime _CDF = 20100
comptime _SF = 20101
comptime _MEAN = 20102
comptime _VAR = 20103
comptime _STD = 20104
comptime _STATS = 20105

#: the longest support whose masses a rule adds up
comptime _MOST_MASSES = 4096

comptime DISCRETE_RULES: StaticString = """
bernoulli|p|D:-(ge(K,0)*lt(K,1))|p|p*(1-p)
betabinom|n-,a,b|S|n*a/(a+b)|n*a*b*(a+b+n)/((a+b)*(a+b)*(a+b+1))
betanbinom|n-,a,b|S|where(gt(a,1),n*b/(a-1),1/0)|where(gt(a,2),n*b*(n+a-1)*(a+b-1)/((a-1)*(a-1)*(a-2)),1/0)
binom|n-,p|D:-&where(eq(n,0),0,-n*binom.pmf(K,n-1,p))|n*p|n*p*(1-p)
boltzmann|lambda_,N-|F:where(lt(K,0),0,where(ge(K,N-1),1,expm1(-lambda_*(K+1))/expm1(-lambda_*N)))|1/expm1(lambda_)-N/expm1(lambda_*N)|1/(expm1(lambda_)*(-expm1(-lambda_)))-N*N/(expm1(lambda_*N)*(-expm1(-lambda_*N)))
dlaplace|a|F:where(lt(K,0),exp(a*K)*sigmoid(a),1-exp(-a*K)*sigmoid(-a))|0*a|2/(expm1(a)*(-expm1(-a)))
geom|p|F:where(lt(K,1),0,-expm1(K*log1p(-p)))|1/p|(1-p)/(p*p)
logser|p|D:where(lt(K,1),0,(R-1+pow(p,K))/((1-p)*log1p(-p)))|p/((p-1)*log1p(-p))|-p*(p+log1p(-p))/((1-p)*(1-p)*log1p(-p)*log1p(-p))
nbinom|n,p|D:-&where(lt(K,0),0,beta.pdf(p,n,K+1))|n*(1-p)/p|n*(1-p)/(p*p)
nchypergeom_fisher,nchypergeom_wallenius|M-,n-,N-,odds|S|S|S
planck|lambda_|F:where(lt(K,0),0,-expm1(-lambda_*(K+1)))|1/expm1(lambda_)|1/(expm1(lambda_)*(-expm1(-lambda_)))
poisson|mu|D:where(lt(K,0),0,-poisson.pmf(K,mu))|mu|mu
skellam|mu1,mu2|D:-skellam.pmf(K,mu1,mu2)&skellam.pmf(K+1,mu1,mu2)|mu1-mu2|mu1+mu2
yulesimon|alpha|F:where(lt(K,1),0,1-exp(lgamma(K+1)+lgamma(alpha+1)-lgamma(K+alpha+1)))|where(gt(alpha,1),alpha/(alpha-1),1/0)|where(gt(alpha,2),alpha*alpha/((alpha-1)*(alpha-1)*(alpha-2)),1/0)
zipf|a|H|H|H
zipfian|a,n-|H|H|H
"""


def fn_discrete_find(name: String) raises -> Int:
    """The rule of a discrete law's distribution function or summary ('stats.binom.cdf'), -1 for any other function."""
    if not name.startswith("stats."):
        return -1
    var parts = rule_cut(name, ord("."))
    if len(parts) != 3:
        return -1
    var row = String("")
    var own = parts[1] == "poisson_binom" and parts[2] != "cdf" and parts[2] != "sf"
    if not own and rule_row(DISCRETE_RULES, parts[1], row) < 0:
        return -1
    if parts[2] == "cdf":
        return _CDF
    if parts[2] == "sf":
        return _SF
    if parts[2] == "mean":
        return _MEAN
    if parts[2] == "var":
        return _VAR
    if parts[2] == "std":
        return _STD
    return _STATS if parts[2] == "stats" else -1


def fn_discrete_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var rule = fn_discrete_find(name)
    if rule < 0:
        return String("")
    var text = String(". Its rule serves the parameters that are no whole numbers")
    if rule == _STATS:
        text += ", of the mean and the variance"
    if name.startswith("stats.nbinom.") and (rule == _CDF or rule == _SF):
        text += " but n, the shape of an incomplete beta function"
    if name.startswith("stats.nchypergeom_") or name.startswith("stats.beta"):
        text += ", with the size of the support (or k) given as a number"
    # (which they are, by the law's own row: the names the catalog reads, tools/ops/rule_readers.py)
    var parts = rule_cut(name, ord("."))
    var listed = String("p") if parts[1] == "poisson_binom" else String("")
    var row = String("")
    if rule_row(DISCRETE_RULES, parts[1], row) >= 0:
        var columns = rule_cut(row, ord("|"))
        var names = rule_array_names(columns[1])
        var marks = rule_cut(columns[1], ord(","))
        for j in range(len(names)):  # small-loop(the law's parameters: at most four)
            var left = marks[j].endswith("-") or (parts[1] == "nbinom" and names[j] == "n" and (rule == _CDF or rule == _SF))
            if not left:
                listed += (String(", ") if listed.byte_length() > 0 else String("")) + names[j]
    if rule == _MEAN or rule == _STATS:
        listed += ", loc"  # (the mean moves with it)
    return text + "; gradients are with respect to " + listed


def _power(base: String, s: String) -> String:
    return String("pow(") + base + ",-(" + s + "))"


def _tail(q: String, s: String) -> String:
    """The terms of Euler's and Maclaurin's formula past the integral at Q: Q^-s / 2 + s Q^(-s-1) / 12 - .. + .."""
    var up = String("((") + s + ")*(" + s + "+1)*(" + s + "+2))"
    return (_power(q, s) + "*(0.5+(" + s + ")/(12*" + q + ")-" + up + "/(720*" + q + "*" + q + "*" + q + ")+" + up + "*(" + s
            + "+3)*(" + s + "+4)/(30240*" + q + "*" + q + "*" + q + "*" + q + "*" + q + "))")


def _zeta(s: String, q: String) -> String:
    """zeta(s, q), q + (q + 1) + .. to the power -s, s > 1."""
    var text = String("(")
    for j in range(6):  # small-loop(the terms written out)
        text += _power(String("(") + q + "+" + String(j) + ")", s) + "+"
    var from_here = String("(") + q + "+6)"
    return text + from_here + "*" + _power(from_here, s) + "/((" + s + ")-1)+" + _tail(from_here, s) + ")"


def _harmonic(s: String, m: String) -> String:
    """H(m, s) = 1 + 2^-s + .. + m^-s, any s: the first six terms less the six past m, the integral from 7 to m + 7 and the
    difference of the two ends' terms."""
    var text = String("(")
    for j in range(1, 7):  # small-loop(the terms written out)
        text += _power(String(j), s) + "-" + _power(String("(") + m + "+" + String(j) + ")", s) + "+"
    var end = String("(") + m + "+7)"
    return (text + "7*" + _power(String("7"), s) + "*log(" + end + "/7)*exprel((1-(" + s + "))*log(" + end + "/7))+"
            + _tail(String("7"), s) + "-" + _tail(end, s) + ")")


def _zipf_text(finite: Bool, what: Int) -> String:
    """F (0), the mean (1) or the variance (2) of zipf and zipfian."""
    var sums = List[String]()
    for k in range(3):  # small-loop(the sums at a, a - 1 and a - 2)
        var s = String("a") if k == 0 else String("a-") + String(k)
        sums.append(_harmonic(s, String("n")) if finite else _zeta(s, String("1")))
    if what == 0:
        if finite:
            return String("where(lt(K,1),0,where(ge(K,n),1,") + _harmonic(String("a"), String("K")) + "/" + sums[0] + "))"
        return String("where(lt(K,1),0,1-") + _zeta(String("a"), String("(K+1)")) + "/" + sums[0] + ")"
    var mean = String("T=") + sums[0] + ";M=" + sums[1] + "/T;"
    if what == 1:
        return mean + ("M" if finite else "where(gt(a,2),M,1/0)")
    return mean + "W=" + sums[2] + "/T-M*M;" + ("W" if finite else "where(gt(a,3),W,1/0)")


def fn_discrete_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var law = rule_cut(call.name, ord("."))[1].copy()
    var what = rule
    if rule == _STATS:
        what = _MEAN if call.output == 0 else _VAR
        if call.output > 1:
            return -1
    elif call.output != 0:
        return -1
    var step = what == _CDF or what == _SF
    if s.wants(String("k")) or (step and s.wants(String("loc"))):
        return -1
    var y: Int
    if law == "poisson_binom":
        var p = s.arg(String("p"))
        if p < 0 or s.p.rank(p) < 1:
            return -1
        var each = p
        if what != _MEAN:
            var square = s.p.mul(p, p)
            each = s.p.sub(p, square)
        var last = s.p.rank(p) - 1
        y = s.p.sum(each, [last])
        y = s.p.reshape(y, s.p.lead(p, 1))
        return _placed(call, s, what, y)
    var row = String("")
    if rule_row(DISCRETE_RULES, law, row) < 0:
        return -1
    var columns = rule_cut(law_named(row), ord("|"))
    var names = rule_array_names(columns[1])
    var marks = rule_cut(columns[1], ord(","))
    var values = List[Int]()
    for j in range(len(names)):  # small-loop(the law's parameters: at most four)
        if s.arg(names[j]) < 0 and call.at(names[j]) < 0:
            return -1
        if marks[j].endswith("-") and s.wants(names[j]):
            return -1
        values.append(s.number_or(call, names[j], 0.0))
    var form = columns[2 if step else (3 if what == _MEAN else 4)].copy()
    if form == "S":
        return _placed(call, s, what, _by_masses(call, s, law, names, values, what))
    if not step:
        if form == "H":
            form = _zipf_text(law == "zipfian", 1 if what == _MEAN else 2)
        y = s.formula(form, names, values)
        return _placed(call, s, what, y)
    var k = s.number_or(call, String("k"), 0.0)
    var loc = s.number_or(call, String("loc"), 0.0)
    var moved = s.p.sub(k, loc)
    names.append(String("K"))
    values.append(s.formula(String("floor(x)"), [String("x")], [moved]))
    if form == "H":
        form = String("F:") + _zipf_text(law == "zipfian", 0)
    if form.startswith("F:"):
        y = s.formula(String(form[byte=2:]), names, values)
        return _placed(call, s, what, y)
    # the derivatives themselves, at the answer
    var known = s.answer
    if what == _SF:
        known = s.p.sub(s.p.full(call.out_shape.dims(), Float32(1)), s.answer)
    names.append(String("R"))
    values.append(known)
    var slopes = rule_cut(String(form[byte=2:]), ord("&"))
    y = known
    for j in range(len(slopes)):  # small-loop(the law's parameters)
        if s.wants(names[j]):
            if slopes[j] == "-":
                return -1
            var slope = s.formula(slopes[j], names, values)
            y = s.along(y, values[j], slope)
    return _placed(call, s, what, y)


def _placed(call: RuleCall, mut s: RuleStatement, what: Int, y: Int) raises -> Int:
    """The answer from F, the mean or the variance `y`: 1 - F, the mean moved by loc, the variance's root; in the answer's
    extents."""
    if y < 0:
        return -1
    var made = y
    if what == _SF:
        made = s.p.scale(y, Float32(-1))  # (the constant 1 moves nothing)
    elif what == _STD:
        made = s.p.sqrt(y)
    elif what == _MEAN:
        var loc = s.number_or(call, String("loc"), 0.0)
        made = s.p.add(y, loc)
    elif what == _VAR and s.arg(String("loc")) >= 0:
        # (a variance does not move with loc: the gradient there is 0, and said to be)
        made = s.p.add(y, s.p.scale(s.arg(String("loc")), Float32(0)))
    if s.p.shapes[made].count() != call.out_shape.count():
        made = s.p.add(made, s.p.full(call.out_shape.dims(), Float32(0)))
    return made


def _by_masses(call: RuleCall, mut s: RuleStatement, law: String, names: List[String], values: List[Int],
               what: Int) raises -> Int:
    """F up to K, the mean or the variance as sums over the masses 0 .. top of a finite support (betanbinom: of the masses up
    to a k given as a number)."""
    var top = 0.0
    var other = 0.0
    var sized = stated_number(call, String("n"), top) and law != "betanbinom"
    if law.startswith("nchypergeom_"):
        sized = sized and stated_number(call, String("N"), other)
        top = min(top, other)
    if not sized:
        var given = 0.0
        if (what != _CDF and what != _SF) or not stated_number(call, String("k"), given):
            return -1
        var loc = 0.0
        if (s.arg(String("loc")) >= 0 or call.at("loc") >= 0) and not stated_number(call, String("loc"), loc):
            return -1
        top = max(given - loc, 0.0)
    if top > Float64(_MOST_MASSES):
        return -1
    var count = Int(top) + 1
    var places = _counting(s.p, count)
    # each parameter with one more axis at its end, along which the masses run
    var keys: List[String] = [String("k")]
    var args: List[Int] = [places]
    for j in range(len(names)):  # small-loop(the law's parameters)
        var wide = s.p.dims(values[j])
        wide.append(1)
        keys.append(names[j].copy())
        args.append(s.p.reshape(values[j], wide))
    var whole = s.p.shapes[places]
    for j in range(1, len(args)):  # small-loop(the call's arrays)
        var both = s.p.add(s.p.full(whole.dims(), Float32(0)), args[j])
        whole = s.p.shapes[both]
    var masses = s.call(String("stats.") + law + ".pmf", keys, args, whole.dims())
    if what == _CDF or what == _SF:
        var k = s.number_or(call, String("k"), 0.0)
        var loc = s.number_or(call, String("loc"), 0.0)
        var moved = s.p.sub(k, loc)
        var wide = s.p.dims(moved)
        wide.append(1)
        var last = s.p.reshape(moved, wide)
        var counted = s.p.compare(RULE_LE, places, last)
        masses = s.p.mul(masses, counted)
        return _summed(s, masses)
    var first = _summed(s, s.p.mul(masses, places))
    if what == _MEAN:
        return first
    var squares = s.p.mul(places, places)
    var second = _summed(s, s.p.mul(masses, squares))
    return s.p.sub(second, s.p.mul(first, first))


def _summed(mut s: RuleStatement, v: Int) raises -> Int:
    """v summed over its last axis, without it."""
    var last = s.p.rank(v) - 1
    var total = s.p.sum(v, [last])
    return s.p.reshape(total, s.p.lead(v, 1))
