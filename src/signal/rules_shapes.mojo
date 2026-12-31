# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTRIBUTION FUNCTIONS OF SCIPY.SPECIAL IN THEIR SHAPE PARAMETERS, AND THEIR INVERSES IN ONE (lane w1247, 2026-12-31): one
rule for every function that relates a probability p, an argument and the shapes of the beta, gamma, noncentral chi-square,
noncentral F and noncentral t distributions: betainc and its inverses, gammainc and its, bdtrik, bdtrin, btdtria, btdtrib, chdtriv,
chndtridf, fdtridfd, gdtrib, nbdtrik, nbdtrin, ncfdtridfd, ncfdtridfn, nctdtridf, pdtrik, stdtridf, and the functions beside them.

THE IMPLICIT FUNCTION RULE. A distribution function F(v_1, .., v_m) = p; each function here gives one of (v_1, .., v_m, p) from the
others. Where it gives p, dp = sum F_j dv_j. Where it gives v_u, dv_u = (dp - sum_(j != u) F_j dv_j) / F_u. SHAPE_FUNCTIONS says which
is which, a line a function; SHAPE_KINDS holds the F_j, a line a distribution function.

THE DERIVATIVE IN A SHAPE. With f the density, F_a(x) = int_(t <= x) (d log f / da)(t) f(t) dt, the integral the function itself is
with its integrand differentiated. By t = Q(P s), Q the quantile function and P = F(x), it is
    F_a(x) = P int_0^1 S(Q(P s)) ds = -(1 - P) int_0^1 S(Q'((1 - P) s)) ds,   S = d log f / da,  Q' the quantile of the upper tail
(S has the mean 0 over the whole line). The side whose probability is the smaller is taken, so a far tail keeps its digits, and the
points stand where the distribution has its mass, at any shape. The integral over (0, 1) is the trapezoidal rule after s = 1 / (1 +
exp(-pi sinh u)), 27 points a quarter apart: its error is exp(-2 pi d / h) with d above 1, below 1e-11, whatever the logarithm of S
does at s = 0.

THE SCORES S (a the shape, t the variable, psi the digamma function)
  beta(a, b)       log t - psi(a) + psi(a + b); F_b(x; a, b) = -F_a(1 - x; b, a)
  gamma(a)         log t - psi(a)
  noncentral       a mixture of gamma(a + J) or beta(a + J, b), J a Poisson number of mean l = nc / 2: S is the mean of the scores
                   above over J given t, whose weights are l^j t^j / (j! Gamma(a + j)), and with Gamma(a + b + j) for the beta. They
                   are summed at 41 values of j around their largest, a step of two thirds of their deviation apart (the sum of
                   a bell at such a step is its integral to 1e-19), a step of 1 where that is less
  t(v, c)          T = (Z + c) / R, v R^2 chi-square of v degrees: S = (1 + log(v / 2) - psi(v / 2) + log R^2 - R^2) / 2, its mean over
                   R given T = t, whose density is R^v exp(-(v + t^2) R^2 / 2 + t c R): the trapezoidal rule in log R about its peak,
                   61 points half a deviation apart. The upper tail is the lower one of -T, with -c
Where Q(P s) is below 1e-30, log t is its limit: the density there is a power of t.

THE EDGES. bdtrik, nbdtrik and pdtrik answer 0 for every p at or below F(0): the derivative there is 0. A p of 0 or 1, a shape that
the search did not find and an argument at an end of the support give no finite number, and the backward is refused in words
(autograd/function_rule_state.mojo THE GUARD).

PRECISION. float32 between functions computed in float64: about 1e-6 of the derivative at shapes to some hundreds. Where a large
number of degrees falls out (stdtridf, fdtridfd: F_v is of the size v^-2, its terms v^-1) what is lost is 1e-7 v.

CARE: once per node and set of shapes, for a call whose gradient in a shape is asked; every other argument of a function with a line
of autograd/function_rules_special.mojo keeps that line. A backward evaluates one quantile at 27 points an element; the terms of a
mixture's or a t's mean under them, 41 or 61, are held for as many points at a time as a table of 4 million numbers takes (`_slabs`):
at least one, so a long array holds a fixed number of terms an element and never the points times the terms. State: none; no
code but the tables and these statements. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_number
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_text import rule_cut, rule_row

comptime SHAPES_RULE = 20650

#: function | its distribution function | what each of that function's variables is called here, "=" for the answer | the
#: probability's name, "=" for the answer, with a "-" before it where it is the upper tail's
comptime SHAPE_FUNCTIONS: StaticString = """
btdtria|beta|=,b,x|p
btdtrib|beta|a,=,x|p
bdtrik|binom|=,n,p|y
bdtrin|binom|k,=,p|y
nbdtrik|nbinom|=,n,p|y
nbdtrin|nbinom|k,=,p|y
fdtridfd|f|dfn,=,x|p
gdtrib|rate|a,=,x|p
pdtrik|poisson|=,m|p
chdtriv|chi2|=,x|p
stdtridf|t|=,t|p
chndtridf|ncx2|x,=,nc|p
nctdtridf|nct|=,nc,t|p
ncfdtridfn|ncf|=,dfd,nc,f|p
ncfdtridfd|ncf|dfn,=,nc,f|p
betainc|beta|a,b,x|=
betaincc|beta|a,b,x|-=
betaincinv|beta|a,b,=|y
betainccinv|beta|a,b,=|-y
gammainc|gamma|a,x|=
gammaincc|gamma|a,x|-=
gammaincinv|gamma|a,=|y
gammainccinv|gamma|a,=|-y
stdtr|t|df,t|=
stdtrit|t|df,=|p
chdtr|chi2|v,x|=
chdtrc|chi2|v,x|-=
chdtri|chi2|v,=|-p
fdtr|f|dfn,dfd,x|=
fdtrc|f|dfn,dfd,x|-=
fdtri|f|dfn,dfd,=|p
gdtr|rate|a,b,x|=
gdtrc|rate|a,b,x|-=
gdtria|rate|=,b,x|p
gdtrix|rate|a,b,=|p
chndtr|ncx2|x,df,nc|=
chndtrix|ncx2|=,df,nc|p
chndtrinc|ncx2|x,df,=|p
nctdtr|nct|df,nc,t|=
nctdtrit|nct|df,nc,=|p
nctdtrinc|nct|df,=,t|p
ncfdtr|ncf|dfn,dfd,nc,f|=
ncfdtri|ncf|dfn,dfd,nc,=|p
ncfdtrinc|ncf|dfn,dfd,=,f|p
"""

#: distribution function | its variables | the family whose scores it needs | that family's parameters | what each variable moves of
#: the family's two shapes (a pair a variable) | the rest of F's derivative in each variable; "~" before an expression: the
#: derivative of the expression in that variable | "upper": F is the family's upper tail
comptime SHAPE_KINDS: StaticString = """
beta|a,b,x|beta|a&b|1,0&0,1&0,0|0&0&beta.pdf(x,a,b)|
binom|k,n,p|beta|n-k&k+1|-1,1&1,0&0,0|0&0&-beta.pdf(p,k+1,n-k)|
nbinom|k,n,p|beta|n&k+1|0,1&1,0&0,0|0&0&beta.pdf(p,n,k+1)|
f|n,d,x|beta|0.5*n&0.5*d|0.5,0&0,0.5&0,0|x/n*f.pdf(x,n,d)&-x/d*f.pdf(x,n,d)&f.pdf(x,n,d)|
gamma|a,x|gamma|a|1,0&0,0|0&gamma.pdf(x,a)|
rate|a,b,x|gamma|b|0,0&1,0&0,0|x*gamma.pdf(a*x,b)&0&a*gamma.pdf(a*x,b)|
chi2|v,x|gamma|0.5*v|0.5,0&0,0|0&chi2.pdf(x,v)|
poisson|k,m|gamma|k+1|-1,0&0,0|0&-gamma.pdf(m,k+1)|upper
ncx2|x,v,c|ncx2|v&c|0,0&0.5,0&0,0|ncx2.pdf(x,v,c)&0&-ncx2.pdf(x,v+2,c)|
ncf|n,d,c,x|ncf|n&d&c|0.5,0&0,0.5&0,0&0,0|x/n*ncf.pdf(x,n,d,c)&-x/d*ncf.pdf(x,n,d,c)&~ncfdtr(n,d,c,x)&ncf.pdf(x,n,d,c)|
t|v,t|nct|v&0*v|1,0&0,0|0&t.pdf(t,v)|
nct|v,c,t|nct|v&c|1,0&0,0&0,0|0&~nctdtr(v,c,t)&nct.pdf(t,v,c)|
"""

#: the points k of the integral over (0, 1): Q the point, W its weight (s = sigmoid(pi sinh u), ds = pi cosh(u) s (1 - s) du, u = (k -
#: 13) / 4)
comptime SHAPE_POINTS = 27
comptime SHAPE_POINT: StaticString = (
    "E=exp((k-13)*0.25);N=1.5707963267948966*(E-1/E);Q=sigmoid(N);W=0.39269908169872414*(E+1/E)*Q*sigmoid(-N);"
)
#: psi(U) - psi(V), D = U - V given: by the series of both where they are 8 or more
comptime _PSI_APART: StaticString = (
    "where(ge(U,8)*ge(V,8)*lt(abs(D),0.5*V),log1p(D/V)+D/(U*V)*(0.5+(1/U+1/V)*(0.08333333333333333-0.008333333333333333*(1/(U*U)"
    "+1/(V*V)))),digamma(U)-digamma(V))"
)
comptime _MIXED = 41  # the values of J
comptime _RADII = 61  # the points of log R
comptime _MOST_TABLE = 4194304  # the numbers of one table of points, terms and elements


def fn_shapes_find(name: String) raises -> Int:
    """The rule of the function 'special.<name>', -1 for a function without one here."""
    if not name.startswith("special."):
        return -1
    var row = String("")
    return SHAPES_RULE if rule_row(SHAPE_FUNCTIONS, String(name[byte=8:]), row) >= 0 else -1


def fn_shapes_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_shapes_find(name) < 0:
        return String("")
    var row = String("")
    _ = rule_row(SHAPE_FUNCTIONS, String(name[byte=8:]), row)
    var columns = rule_cut(row, ord("|"))
    var names = rule_cut(columns[2], ord(","))
    names.append(columns[3].copy())
    var listed = String("")
    for j in range(len(names)):  # small-loop(the function's arguments: at most four)
        if names[j] != "=" and names[j] != "-=":
            listed += (String(", ") if listed.byte_length() > 0 else String("")) + names[j].replace("-", "")
    return String(". Its rule serves real values, and gradients with respect to ") + listed


def shape_argument(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """Argument `name`: its tensor, or the one number it was given as; -1 for one that was not given."""
    var v = s.arg(name)
    if v >= 0:
        return v
    var number = 0.0
    if not stated_number(call, name, number):
        return -1
    return s.constant(number)


def shape_wide(mut s: RuleStatement, v: Int, more: Int) raises -> Int:
    """v with `more` axes of length 1 at its end, along which points are summed."""
    var dims = s.p.dims(v)
    for _ in range(more):  # small-loop(one axis or two)
        dims.append(1)
    return s.p.reshape(v, dims)


def shape_summed(mut s: RuleStatement, v: Int, more: Int) raises -> Int:
    """v summed over its last `more` axes, without them."""
    var total = v
    var rank = s.p.rank(v)
    for k in range(more):  # small-loop(as above)
        total = s.p.sum(total, [rank - 1 - k])
    return s.p.reshape(total, s.p.lead(v, more))


def _one(mut s: RuleStatement, text: String, names: List[String], values: List[Int]) raises -> Int:
    """The value of one expression, which no gradient passes: a slope, never a step of the statement."""
    return _formula(s.p, text, names, values, List[String]())[0]


def _beta_shape(mut s: RuleStatement, a: Int, b: Int, low: Int, high: Int) raises -> Int:
    """The derivative of I_x(a, b) = low in a; `high` is 1 - low."""
    var names: List[String] = [String("a"), String("b"), String("P"), String("C"), String("k")]
    var values: List[Int] = [shape_wide(s, a, 1), shape_wide(s, b, 1), shape_wide(s, low, 1), shape_wide(s, high, 1),
                             _counting(s.p, SHAPE_POINTS)]
    var text = String(SHAPE_POINT) + "M=le(P,C);H=where(M,P*Q,1-C*Q);t=where(M,betaincinv(a,b,P*Q),betainccinv(a,b,C*Q));"
    text += "L=where(gt(t,1e-30),log(t),(log(H)+log(a)+betaln(a,b))/a);U=a;V=a+b;D=-b;"
    text += String("W*where(M,P,-C)*(L-") + String(_PSI_APART) + ")"
    return shape_summed(s, _one(s, text, names, values), 1)


def _gamma_shape(mut s: RuleStatement, a: Int, low: Int, high: Int) raises -> Int:
    """The derivative of P(a, x) = low in a."""
    var names: List[String] = [String("a"), String("P"), String("C"), String("k")]
    var values: List[Int] = [shape_wide(s, a, 1), shape_wide(s, low, 1), shape_wide(s, high, 1), _counting(s.p, SHAPE_POINTS)]
    var text = String(SHAPE_POINT) + "M=le(P,C);H=where(M,P*Q,1-C*Q);t=where(M,gammaincinv(a,P*Q),gammainccinv(a,C*Q));"
    text += "L=where(gt(t,1e-30),log(t),(log(H)+lgamma(a+1))/a);W*where(M,P,-C)*(L-digamma(a))"
    return shape_summed(s, _one(s, text, names, values), 1)


def _slabs(s: RuleStatement, values: List[Int], inner: Int) -> List[Int]:
    """The points 0 .. 26 of the integral parted so that a table of them, of the `inner` values under each and of every element holds at
    most _MOST_TABLE numbers (one point alone where that is not enough): where each part begins, and 27. One part for up to some
    thousands of elements; a long array is walked part by part, so what is held an element does not grow with the points."""
    var elements = 1
    for j in range(len(values)):  # small-loop(the law's parameters)
        elements = max(elements, s.p.shapes[values[j]].count())
    var each = max(1, min(SHAPE_POINTS, _MOST_TABLE // (elements * inner)))
    var starts = List[Int]()
    var at = 0
    while at < SHAPE_POINTS:  # small-loop(the parts: at most 27)
        starts.append(at)
        at += each
    starts.append(SHAPE_POINTS)
    return starts^


def _points(mut s: RuleStatement, start: Int, end: Int) raises -> Int:
    """The points start .. end - 1 as a column beside the mixture's or the radii's axis."""
    return s.p.reshape(s.p.narrow(_counting(s.p, SHAPE_POINTS), 0, start, end - start), [end - start, 1])


def _mixture_shape(mut s: RuleStatement, law: String, given: List[Int], low: Int, high: Int, second: Bool) raises -> Int:
    """The derivative of the noncentral chi-square (`law` ncx2, of v and c) or F (ncf, of n, d and c) distribution function in the
    first shape a of its gamma or beta variable, or (`second`) in the beta's b."""
    var f_law = law == "ncf"
    var names: List[String] = [String("v"), String("c")]
    if f_law:
        names = [String("n"), String("d"), String("c")]
    var values = List[Int]()
    for j in range(len(given)):  # small-loop(the law's parameters: two or three)
        values.append(shape_wide(s, given[j], 2))
    names.append(String("P"))
    names.append(String("C"))
    names.append(String("k"))
    names.append(String("j"))
    values.append(shape_wide(s, low, 2))
    values.append(shape_wide(s, high, 2))
    var starts = _slabs(s, values, _MIXED)
    var at_points = len(values)
    values.append(-1)  # (the points, a part at a time)
    values.append(_counting(s.p, _MIXED))
    # the points of the law, and the logarithm of its gamma or beta variable there (g; R of 1 - g)
    var text = String(SHAPE_POINT) + "M=le(P,C);H=where(M,P*Q,1-C*Q);l=0.5*c;"
    var weigh: String
    if f_law:
        text += "a=0.5*n;b=0.5*d;x=where(M,ncf.ppf[q,dfn,dfd,nc](P*Q,n,d,c),ncf.isf[q,dfn,dfd,nc](C*Q,n,d,c));"
        text += "g=n*x/(n*x+d);R=d/(n*x+d);L=where(gt(g,1e-30),log(g),(log(H)+log(a)+betaln(a,b)+l)/a);"
        text += "z=l*g;B=a+1-z;q=B*B-4*(a-z*(a+b));J=0.5*(sqrt(where(gt(q,0),q,0))-B);J=where(gt(J,0),J,0);"
        text += "Y=1/sqrt(1/(J+1)+1/(a+J)-1/(a+b+J));"
        weigh = String("+lgamma(a+b+i)-lgamma(a+b+J)")
    else:
        text += "a=0.5*v;g=0.5*where(M,ncx2.ppf[q,df,nc](P*Q,v,c),ncx2.isf[q,df,nc](C*Q,v,c));"
        text += "L=where(gt(g,1e-30),log(g),(log(H)+lgamma(a+1)+l)/a);"
        text += "z=l*g;J=0.5*(sqrt((a-1)*(a-1)+4*z)-a-1);J=where(gt(J,0),J,0);Y=1/sqrt(1/(J+1)+1/(a+J));"
        weigh = String("")
    text += "J=floor(J);S=floor(Y/1.5);i=J+(j-20)*where(gt(S,1),S,1);G=where(ge(i,0),exp(where(eq(i,J),0,(i-J)*log(z))"
    text += String("-lgamma(where(ge(i,0),i,0)+1)+lgamma(J+1)-lgamma(where(ge(i,0),a+i,a))+lgamma(a+J)")
    text += weigh.replace("lgamma(a+b+i)", "lgamma(where(ge(i,0),a+b+i,a+b))") + "),0);I=where(ge(i,0),i,0);"
    var psi = String("digamma(a+I)")
    var known = String("L")
    if f_law:
        psi = String("(digamma(a+I)-digamma(a+b+I))")
        if second:
            psi = String("(digamma(b)-digamma(a+b+I))")
            known = String("log(R)")
    # three sums over j and k: the weights of a point first, then the mean of the scores under them
    var total = -1
    for k in range(len(starts) - 1):  # small-loop(the parts of the points: one, but for a long array)
        values[at_points] = _points(s, starts[k], starts[k + 1])
        var parts = _formula(s.p, text + "G&G*" + psi + "&W*where(M,P,-C)&" + known, names, values, List[String]())
        var last = s.p.rank(parts[0]) - 1
        var whole = s.p.sum(parts[0], [last])
        var weighed = s.p.sum(parts[1], [last])
        var each: List[String] = [String("g"), String("h"), String("w"), String("l")]
        var made = shape_summed(s, _one(s, String("w*(l-h/g)"), each, [whole, weighed, parts[2], parts[3]]), 2)
        total = made if total < 0 else s.p.add(total, made)
    return total


def _student_shape(mut s: RuleStatement, v: Int, c: Int, low: Int, high: Int) raises -> Int:
    """The derivative of the noncentral t distribution function (v degrees, noncentrality c) in v."""
    var names: List[String] = [String("v"), String("c"), String("P"), String("C"), String("k"), String("j")]
    var values: List[Int] = [shape_wide(s, v, 2), shape_wide(s, c, 2), shape_wide(s, low, 2), shape_wide(s, high, 2)]
    var starts = _slabs(s, values, _RADII)
    values.append(-1)  # (the points, a part at a time)
    values.append(_counting(s.p, _RADII))
    var text = String(SHAPE_POINT) + "M=le(P,C);Y=where(M,P,C);m=where(M,c,-c);t=nctdtrit(v,m,Y*Q);T=abs(t);F=gt(T,1e15);"
    # r = R sqrt(v + t^2): the density is r^(v + 1) exp(-r^2 / 2 + B r) in log r
    text += "O=where(F,1,T);B=m*where(F,sign(t),t/sqrt(v+where(F,1,t*t)));A=where(F,2*log(T),log(v+where(F,1,t*t)));"
    text += "z=sqrt(B*B+4*(v+1));r=where(lt(B,0),2*(v+1)/(z-B),0.5*(B+z));K=1/sqrt(2*r*r-B*r);x=(j-40)*0.5*K;"
    text += "G=exp((v+1)*x-0.5*r*r*expm1(2*x)+B*r*expm1(x));q=2*log(r)+2*x-A;"
    text += "X=where(lt(abs(q),0.3),-q*q*(0.5+q*(0.16666666666666666+q*(0.041666666666666664+q*(0.008333333333333333+q*0.001388888888888889)))),q-expm1(q));"
    text += "a=0.5*v;N=where(ge(a,8),(0.5+(0.08333333333333333-(0.008333333333333333-0.003968253968253968/(a*a))/(a*a))/a)/a,log(a)-digamma(a));"
    var total = -1
    for k in range(len(starts) - 1):  # small-loop(as above)
        values[4] = _points(s, starts[k], starts[k + 1])
        var parts = _formula(s.p, text + "G&G*0.5*(N+X)&W*where(M,Y,-Y)", names, values, List[String]())
        var last = s.p.rank(parts[0]) - 1
        var whole = s.p.sum(parts[0], [last])
        var weighed = s.p.sum(parts[1], [last])
        var each: List[String] = [String("g"), String("h"), String("w")]
        var made = shape_summed(s, _one(s, String("w*h/g"), each, [whole, weighed, parts[2]]), 2)
        total = made if total < 0 else s.p.add(total, made)
    return total


def shape_slope(mut s: RuleStatement, family: String, given: List[Int], low: Int, high: Int, which: Int) raises -> Int:
    """The derivative of a family's distribution function, whose value is `low` and whose upper tail is `high`, in its first
    (`which` 0) or second shape, with its parameters `given`."""
    if family == "beta":
        if which == 0:
            return _beta_shape(s, given[0], given[1], low, high)
        return s.p.scale(_beta_shape(s, given[1], given[0], high, low), Float32(-1))
    if family == "gamma":
        return _gamma_shape(s, given[0], low, high)
    if family == "nct":
        return _student_shape(s, given[0], given[1], low, high)
    return _mixture_shape(s, family, given, low, high, which == 1)


def fn_shapes_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's answer as it moves with what it was given (module note); -1: no rule for these arguments."""
    var row = String("")
    if (rule_row(SHAPE_FUNCTIONS, String(call.name[byte=8:]), row) < 0 or call.output != 0 or s.arg(String("out")) >= 0
            or s.arg(String("where")) >= 0):
        return -1
    var columns = rule_cut(row, ord("|"))
    var kind = String("")
    _ = rule_row(SHAPE_KINDS, columns[1], kind)
    var form = rule_cut(kind, ord("|"))
    var names = rule_cut(form[1], ord(","))
    var given = rule_cut(columns[2], ord(","))
    var values = List[Int]()
    var unknown = -1
    for j in range(len(given)):  # small-loop(the variables: at most four)
        if given[j] == "=":
            unknown = j
            values.append(s.answer)
            continue
        var v = shape_argument(call, s, given[j])
        if v < 0:
            return -1
        values.append(v)
    # the probability, and which tail it is
    var word = columns[3].copy()
    var upper = word.startswith("-")
    if upper:
        word = String(columns[3][byte=1:])
    var probability = s.answer if word == "=" else shape_argument(call, s, word)
    if probability < 0:
        return -1
    var rest = _one(s, String("1-p"), [String("p")], [probability])
    var low = rest if upper else probability
    var high = probability if upper else rest
    if form[6] == "upper":
        swap(low, high)
    # F's derivative in each variable that is asked, and in the unknown one
    var coefficients = rule_cut(form[4], ord("&"))
    var others = rule_cut(form[5], ord("&"))
    var texts = rule_cut(form[3], ord("&"))
    var parameters = List[Int]()
    for j in range(len(texts)):  # small-loop(the family's parameters)
        parameters.append(_one(s, texts[j], names, values))
    var shapes: List[Int] = [-1, -1]
    var slopes = List[Int](length=len(names), fill=-1)
    for j in range(len(names)):  # small-loop(the variables)
        if j != unknown and not s.wants(given[j]):
            continue
        var made = -1
        var pair = rule_cut(coefficients[j], ord(","))
        for which in range(2):  # small-loop(the family's two shapes)
            if pair[which] == "0":
                continue
            if shapes[which] < 0:
                shapes[which] = shape_slope(s, form[2], parameters, low, high, which)
            var part = _one(s, pair[which] + "*h", [String("h")], [shapes[which]])
            made = part if made < 0 else s.p.add(made, part)
        if others[j] != "0":
            var part: Int
            if others[j].startswith("~"):
                part = _formula(s.p, String(others[j][byte=1:]), names, values, [names[j].copy()])[0]
            else:
                part = _one(s, others[j], names, values)
            made = part if made < 0 else s.p.add(made, part)
        slopes[j] = made
    var y = s.answer
    if unknown < 0:
        for j in range(len(names)):  # small-loop(the variables)
            if slopes[j] >= 0:
                y = s.along(y, values[j], s.p.scale(slopes[j], Float32(-1)) if upper else slopes[j])
        return y
    # (a number of successes that is 0 for every probability at or below F(0) stands still there)
    var turn = String("where(eq(k,0),0,1/u)") if names[unknown] == "k" else String("1/u")
    var inverse = _one(s, turn, [String("k"), String("u")], [s.answer, slopes[unknown]])
    for j in range(len(names)):  # small-loop(the variables)
        if j != unknown and slopes[j] >= 0:
            y = s.along(y, values[j], s.p.scale(s.p.mul(slopes[j], inverse), Float32(-1)))
    if s.wants(word):
        y = s.along(y, probability, s.p.scale(inverse, Float32(-1)) if upper else inverse)
    return y
