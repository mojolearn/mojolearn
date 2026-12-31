# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SPECIAL FUNCTIONS THAT ARE THE SOLUTION OF AN EQUATION, IN THE EQUATION'S PARAMETERS (lane w1247, 2026-12-31): characteristic
values, the coefficients of a characteristic function, the roots of a polynomial, and the elliptic integral of the third kind,
whose derivatives are integrals of its own form.

CHARACTERISTIC VALUES. Where L(c) y = lambda y with L self-adjoint, dlambda / dc = <y, L'(c) y> / <y, y> (the eigenvector's own
change drops out). The functions y are the library's; the integrals are sums whose error is exponentially small:
  mathieu_a, mathieu_b    y'' + (a - 2 q cos 2 x) y = 0: da / dq = mean(2 cos(2 x) y^2) / mean(y^2) over a period, 128 points evenly
                          apart: exact while y has no harmonic above 126 (q to some 2,000)
  pro_cv, pro_cv_seq      ((1 - x^2) y')' + (lambda - c^2 x^2 - m^2 / (1 - x^2)) y = 0: dlambda / dc = 2 c <x^2>
  obl_cv, obl_cv_seq      c^2 for -c^2: -2 c <x^2>. <x^2> over [-1, 1] by Fejer's rule of 128 points x = cos(t), its weights 1 -
                          2 sum_j cos(2 j t) / (4 j^2 - 1): exact for polynomials to degree 127; y^2 is even, so half are asked

MATHIEU'S COEFFICIENTS. A(q) solves (a - D - q N) A = 0, D the squares of the harmonics' numbers and N the coupling of neighbours
(2 from cos 0 to cos 2 x; +-1 within the first odd harmonic: DLMF 28.4), under A' W A = 1, W = diag(2, 1, 1, ..) for the even
functions of even order and the identity for the others. Differentiated: (a - D - q N) A' + a' A = N A and A' W A' = 0, one linear
system for (A', a'), each row divided by 1 + D.

THE NODES AND WEIGHTS OF A GAUSS RULE. A node solves P(x, theta) = 0: dx = -P_theta / P_x, by eval_jacobi's and eval_genlaguerre's
own derivatives in their parameters. The weights are w = C / ((1 - x^2) P_x^2) (Jacobi) and C / (x P_x^2) (Laguerre), so
  d log w = d log C + 2 x dx / (1 - x^2) - 2 (P_x theta + P_xx dx) / P_x      with P_xx / P_x at a root from the differential equation:
  Jacobi     P_xx / P_x = (alpha - beta + (alpha + beta + 2) x) / (1 - x^2),  C = 2^(alpha + beta + 1) Gamma(n + alpha + 1) Gamma(n + beta + 1)
             / (n! Gamma(n + alpha + beta + 1)),  P_x = (n + alpha + beta + 1) / 2 P_(n-1)^(alpha+1, beta+1)
  Laguerre   P_xx / P_x = (x - alpha - 1) / x,  C = Gamma(n + alpha + 1) / n!,  P_x = -L_(n-1)^(alpha+1)
roots_gegenbauer(alpha) is Jacobi's rule at alpha - 1/2 twice; roots_sh_jacobi(p, q) the one at (p - q, q - 1) on [0, 1], its weights
over 2^p. The sum of the weights is C's Beta or Gamma function.

ELLIPRJ. R_J = 3/2 int_0^inf dt / ((t + p) sqrt((t + x)(t + y)(t + z))). For p > 0 its derivatives are the same integral with one more
factor: -3/4 int 1 / (t + x) for x, -3/2 int 1 / (t + p) for p, by the trapezoidal rule in log t with a step of 3/4 (100 points from
e^-60 to e^14 times the largest argument; its error exp(-2 pi^2 / 0.75) is 4e-12). For p < 0, where the integral is a principal value,
partial fractions: dx = (R_J - R_D(y, z, x)) / (2 (p - x)), whose divisor is no difference of near numbers there, and dp from the
degree of homogeneity: p dp = -(3/2) R_J - x dx - y dy - z dz. In an argument that is 0 the derivative is infinite.

REFUSED in words: the orders, the degrees and the numbers of points, which are whole.

CARE: once per node, output and set of shapes; the loops are over names and a rule's points. State: none; no code but these
statements. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_text import rule_cut, rule_row
from signal.rules_shapes import shape_argument, shape_summed, shape_wide

comptime CHARACTERISTIC_RULE = 20651

#: function | what it is served in
comptime CHARACTERISTIC_NAMES: StaticString = """
mathieu_a,mathieu_b,mathieu_even_coef,mathieu_odd_coef|q
pro_cv,obl_cv,pro_cv_seq,obl_cv_seq|c
elliprj|x, y, z, p
roots_jacobi|alpha, beta
roots_gegenbauer,roots_genlaguerre|alpha
roots_sh_jacobi|p1, q1
"""

comptime _PERIOD = 128  # the points of a period, and of Fejer's rule
comptime _LINE = 100  # the points of elliprj's integrals


def fn_characteristic_find(name: String) raises -> Int:
    """The rule of the function 'special.<name>', -1 for a function without one here."""
    if not name.startswith("special."):
        return -1
    var row = String("")
    return CHARACTERISTIC_RULE if rule_row(CHARACTERISTIC_NAMES, String(name[byte=8:]), row) >= 0 else -1


def fn_characteristic_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_characteristic_find(name) < 0:
        return String("")
    var row = String("")
    _ = rule_row(CHARACTERISTIC_NAMES, String(name[byte=8:]), row)
    return String(". Its rule serves real values, and gradients with respect to ") + rule_cut(row, ord("|"))[1]


def fn_characteristic_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """A rule's weights move with its nodes, its first output."""
    if call.name.startswith("special.roots_") and call.output == 1:
        outputs.append(0)
        dims.append(call.out_shape.dims())


def fn_characteristic_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's answer as it moves with its parameters (module note); -1: no rule for these arguments."""
    if s.arg(String("out")) >= 0 or s.arg(String("where")) >= 0:
        return -1
    var name = String(call.name[byte=8:])
    if name.startswith("roots_"):
        return _gauss_rule(call, s, name)
    if call.output != 0:
        return -1
    if name == "elliprj":
        return _third_kind(call, s)
    var row = String("")
    _ = rule_row(CHARACTERISTIC_NAMES, name, row)
    var word = rule_cut(row, ord("|"))[1].copy()
    for k in range(len(s.given)):  # small-loop(the node's array arguments)
        if s.needs[k] and call.array_keys[k] != word:
            return -1
    var at = shape_argument(call, s, word)
    var m = shape_argument(call, s, String("m"))
    if at < 0 or m < 0:
        return -1
    if name.endswith("_coef"):
        return _coefficients(call, s, name == "mathieu_even_coef", m, at)
    if name.startswith("mathieu"):
        return s.along(s.answer, at, _mathieu_slope(s, name == "mathieu_b", m, at))
    var n = shape_argument(call, s, String("n"))
    if n < 0:
        return -1
    if name.endswith("_seq"):  # (the degrees m .. n)
        n = s.p.add(m, _counting(s.p, call.out_shape.count()))
    return s.along(s.answer, at, _spheroidal_slope(s, name.startswith("obl"), m, n, at))


# ================================================================================================ characteristic values
def _mathieu_slope(mut s: RuleStatement, odd: Bool, m: Int, q: Int) raises -> Int:
    """da / dq, or db / dq (`odd`)."""
    var names: List[String] = [String("m"), String("q"), String("k")]
    var values: List[Int] = [shape_wide(s, m, 1), shape_wide(s, q, 1), _counting(s.p, _PERIOD)]
    var wave = String("mathieu_sem") if odd else String("mathieu_cem")
    var text = String("x=1.40625*(k+0.5);y=") + wave + "(m,q,x);y*y&2*cosdg(2*x)*y*y"
    var parts = _formula(s.p, text, names, values, List[String]())
    var whole = shape_summed(s, parts[0], 1)
    return s.p.div(shape_summed(s, parts[1], 1), whole)


def _spheroidal_slope(mut s: RuleStatement, oblate: Bool, m: Int, n: Int, c: Int) raises -> Int:
    """dlambda / dc."""
    var half = _PERIOD // 2
    # Fejer's weights (half, 1), from the (half, half) table of their sum
    var column = s.p.reshape(_counting(s.p, half), [half, 1])
    var terms = _formula(s.p, String("cos(0.02454369260617026*(j+1)*(2*k+1))/(4*(j+1)*(j+1)-1)"), [String("k"), String("j")],
                         [column, _counting(s.p, half)], List[String]())[0]
    var sums = s.p.reshape(s.p.sum(terms, [1]), [half])
    var names: List[String] = [String("m"), String("n"), String("c"), String("k"), String("s")]
    var values: List[Int] = [shape_wide(s, m, 1), shape_wide(s, n, 1), shape_wide(s, c, 1), _counting(s.p, half), sums]
    var wave = String("obl_ang1") if oblate else String("pro_ang1")
    var text = String("x=cos(0.02454369260617026*(k+0.5));y=") + wave + "(m,n,c,x);"
    var parts = _formula(s.p, text + "(1-2*s)*y*y&(1-2*s)*x*x*y*y", names, values, List[String]())
    var whole = shape_summed(s, parts[0], 1)
    var part = shape_summed(s, parts[1], 1)
    var side = String("-2") if oblate else String("2")
    return _formula(s.p, side + "*c*h/g", [String("c"), String("h"), String("g")], [c, part, whole], List[String]())[0]


def _coefficients(call: RuleCall, mut s: RuleStatement, even: Bool, m: Int, q: Int) raises -> Int:
    """Mathieu's coefficients as they move with q: one linear system of an unknown more than there are coefficients."""
    var count = call.out_shape.count()
    if count < 2 or s.p.shapes[q].count() != 1 or s.p.shapes[m].count() != 1:
        return -1
    var order = s.p.reshape(m, [1, 1])
    var parameter = s.p.reshape(q, [1, 1])
    var value = s.p.reshape(s.special(String("mathieu_a") if even else String("mathieu_b"), [m, q]), [1, 1])
    var line = s.p.reshape(s.answer, [1, count])
    var names: List[String] = [String("m"), String("q"), String("a"), String("i"), String("j")]
    var values: List[Int] = [order, parameter, value, s.p.reshape(_counting(s.p, count), [count, 1]), _counting(s.p, count)]
    # u: the order is odd; o: the harmonic of a row; the coupling N
    var text: String
    if even:
        text = String("u=m-2*floor(0.5*m);o=2*i+u;z=1+o*o;")
        text += "N=where(eq(abs(i-j),1),1+(1-u)*eq(i,1)*eq(j,0),0)+u*eq(i,0)*eq(j,0);"
    else:
        text = String("u=m-2*floor(0.5*m);o=2*i+2-u;z=1+o*o;")
        text += "N=where(eq(abs(i-j),1),1,0)-u*eq(i,0)*eq(j,0);"
    var parts = _formula(s.p, text + "(where(eq(i,j),a-o*o,0)-q*N)/z&N/z&1/z", names, values, List[String]())
    var turned = s.p.transpose(line)
    var last = s.p.mul(turned, parts[2])
    var above = s.p.join([_wide_to(s, parts[0], count, count), _wide_to(s, last, count, 1)], 1)
    var weights = line
    if even:
        weights = _formula(s.p, String("A*(1+eq(j,0)*(1-m+2*floor(0.5*m)))"), [String("A"), String("j"), String("m")],
                           [line, _counting(s.p, count), order], List[String]())[0]
    var below = s.p.join([weights, s.p.full([1, 1], Float32(0))], 1)
    var system = s.p.join([above, below], 0)
    var right = s.p.join([s.p.matmul(_wide_to(s, parts[1], count, count), turned), s.p.full([1, 1], Float32(0))], 0)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var solved = s.p.call(String("linalg.solve"), [system, right], members, [count + 1, 1])
    var slope = s.p.reshape(s.p.narrow(solved, 0, 0, count), [count])
    return s.along(s.p.line(s.answer), s.p.reshape(q, [1]), slope)


def _wide_to(mut s: RuleStatement, v: Int, rows: Int, columns: Int) raises -> Int:
    """v repeated to (rows, columns)."""
    return s.p.add(v, s.p.full([rows, columns], Float32(0)))


# ================================================================================================ the nodes of Gauss' rules
#: the two parameters of Jacobi's rule, and what x', the logarithm of the weight and that of the weights' sum are in each. P: the
#: slope of the polynomial over its own (n + a + b + 1) / 2, V the denominator 1 - x^2, F = P_xx / P_x, K = n + a + b + 1
comptime _JACOBI: StaticString = (
    "K=n+a+b+1;V=(1-x)*(1+x);P=eval_jacobi(n-1,a+1,b+1,x);F=(a-b+(a+b+2)*x)/V;"
    "A=-2*eval_jacobi!alpha(n,a,b,x)/(K*P);B=-2*eval_jacobi!beta(n,a,b,x)/(K*P);"
)
comptime _JACOBI_WEIGHTS: StaticString = (
    "0.6931471805599453+digamma(n+a+1)-digamma(K)+2*x*A/V-2*(1/K+eval_jacobi!alpha(n-1,a+1,b+1,x)/P+F*A)"
    "&0.6931471805599453+digamma(n+b+1)-digamma(K)+2*x*B/V-2*(1/K+eval_jacobi!beta(n-1,a+1,b+1,x)/P+F*B)"
)
comptime _JACOBI_SUM: StaticString = (
    "0.6931471805599453+digamma(a+1)-digamma(a+b+2)&0.6931471805599453+digamma(b+1)-digamma(a+b+2)"
)
comptime _LAGUERRE: StaticString = "P=eval_genlaguerre(n-1,a+1,x);A=eval_genlaguerre!alpha(n,a,x)/P;"
comptime _LAGUERRE_WEIGHTS: StaticString = (
    "digamma(n+a+1)-A/x-2*(eval_genlaguerre!alpha(n-1,a+1,x)/P+(x-a-1)/x*A)"
)


def _gauss_rule(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """The nodes (output 0), the weights (1) or their sum (2) of a Gauss rule as they move with its parameters."""
    if call.output > 2 or s.wants(String("n")):
        return -1
    var n = shape_argument(call, s, String("n"))
    var shifted = name == "roots_sh_jacobi"
    var first = shape_argument(call, s, String("p1") if shifted else String("alpha"))
    if n < 0 or first < 0 or s.p.shapes[n].count() != 1 or s.p.shapes[first].count() != 1:
        return -1
    n = s.p.reshape(n, [1])
    var given: List[Int] = [s.p.reshape(first, [1])]
    if shifted or name == "roots_jacobi":
        var second = shape_argument(call, s, String("q1") if shifted else String("beta"))
        if second < 0 or s.p.shapes[second].count() != 1:
            return -1
        given.append(s.p.reshape(second, [1]))
    var line = s.p.line(s.answer)
    var none = List[String]()
    # the parameters of the classical rule, and its nodes on its own interval
    var a = given[0]
    var b = given[0]
    if shifted:
        a = s.p.sub(given[0], given[1])
        b = s.p.sub(given[1], s.p.number(given[1], Float32(1)))
    elif name == "roots_gegenbauer":
        a = s.p.sub(given[0], s.p.number(given[0], Float32(0.5)))
        b = a
    elif name == "roots_jacobi":
        b = given[1]
    var x = line if call.output == 0 else (s.p.line(s.others[0]) if call.output == 1 else n)
    if shifted and call.output < 2:
        x = _formula(s.p, String("2*x-1"), [String("x")], [x], none)[0]
    var names: List[String] = [String("n"), String("a"), String("b"), String("x")]
    var values: List[Int] = [n, a, b, x]
    var slopes: List[Int]  # of the answer, or of its logarithm, in a and in b
    if name == "roots_genlaguerre":
        if call.output == 0:
            slopes = _formula(s.p, String(_LAGUERRE) + "A", names, values, none)
        elif call.output == 1:
            slopes = _formula(s.p, String(_LAGUERRE) + String(_LAGUERRE_WEIGHTS), names, values, none)
        else:
            slopes = _formula(s.p, String("digamma(a+1)"), names, values, none)
    elif call.output == 0:
        slopes = _formula(s.p, String(_JACOBI) + "A&B", names, values, none)
    elif call.output == 1:
        slopes = _formula(s.p, String(_JACOBI) + String(_JACOBI_WEIGHTS), names, values, none)
    else:
        slopes = _formula(s.p, String(_JACOBI_SUM), names, values, none)
    # in the function's own parameters
    if name == "roots_gegenbauer":
        slopes = [s.p.add(slopes[0], slopes[1])]
    elif shifted:
        var both = s.p.sub(slopes[1], slopes[0])
        if call.output == 0:
            slopes = [s.p.scale(slopes[0], Float32(0.5)), s.p.scale(both, Float32(0.5))]
        else:  # (the weights over 2^p1)
            slopes = [s.p.sub(slopes[0], s.p.number(slopes[0], Float32(0.6931471805599453))), both]
    var y = line
    for j in range(len(given)):  # small-loop(the rule's parameters: one or two)
        var slope = slopes[j] if call.output == 0 else s.p.mul(slopes[j], line)
        y = s.along(y, given[j], slope)
    return y


# ================================================================================================ the integral of the third kind
def _third_kind(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given: List[String] = [String("x"), String("y"), String("z"), String("p")]
    var values = List[Int]()
    var wide = List[Int]()
    for j in range(4):  # small-loop(the four arguments)
        var v = shape_argument(call, s, given[j])
        if v < 0:
            return -1
        values.append(v)
        wide.append(shape_wide(s, v, 1))
    var none = List[String]()
    # the points t over the largest argument M, with the arguments over it too
    var scale = String("M=where(gt(x,y),x,y);M=where(gt(z,M),z,M);M=where(gt(abs(p),M),abs(p),M);")
    var names = given.copy()
    names.append(String("k"))
    wide.append(_counting(s.p, _LINE))
    var parts = _formula(s.p, scale + "X=x/M;Y=y/M;Z=z/M;P=p/M;t=exp(0.75*(k-80));S=t/(sqrt(t+X)*sqrt(t+Y)*sqrt(t+Z)*(t+P));"
                         + "S/(t+X)&S/(t+Y)&S/(t+Z)&S/(t+P)", names, wide, none)
    names = given.copy()
    names.append(String("R"))
    var known = values.copy()
    known.append(s.answer)
    names.append(String("h"))
    var y = s.answer
    var pairs: List[String] = [String("(y,z,x)"), String("(x,z,y)"), String("(x,y,z)")]
    for j in range(4):  # small-loop(the four arguments)
        if not s.wants(given[j]):
            continue
        var with_sum = known.copy()
        with_sum.append(shape_summed(s, parts[j], 1))
        var text: String
        if j < 3:
            var closed = String("0.5*(R-elliprd") + pairs[j] + ")/(p-" + given[j] + ")"
            text = String("where(eq(") + given[j] + ",0),-1/" + given[j] + ",where(gt(p,0),-0.5625*h/(M*M*sqrt(M))," + closed + "))"
        else:
            var rest = String("1.5*R")
            for i in range(3):  # small-loop(the three other arguments)
                rest += String("+where(eq(") + given[i] + ",0),0,0.5*" + given[i] + "*(R-elliprd" + pairs[i] + ")/(p-" + given[i] + "))"
            text = String("where(gt(p,0),-1.125*h/(M*M*sqrt(M)),-(") + rest + ")/p)"
        y = s.along(y, values[j], _formula(s.p, scale + text, names, with_sum, none)[0])
    return y
