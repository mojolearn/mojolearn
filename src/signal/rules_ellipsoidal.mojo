# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ELLIPSOIDAL HARMONICS IN THEIR COORDINATE AND THEIR TWO AXES (lane w1247, 2026-12-31): special.ellip_harm, ellip_harm_2 and
ellip_normal as their own formulas (autograd/function_rule_state.mojo), in h2, k2 and s, for one degree n and number p given as
numbers. core/special_ellipsoidal_d64.mojo states the functions and their classes; here, over k = 1 with q = h2 / k2 and d = 1 - q:

  E(s) = s^a |s^2 - q|^(b / 2) |s^2 - 1|^(c / 2) P(y), y = s^2 - q, P = sum p_j y^j of degree N, p_N = 1, its coefficients an
  eigenvector of the three-term rows L_j p_(j-1) + D_j p_j + U_j p_(j+1) = value p_j. U_j L_(j+1) > 0, so with p_j = v_j times the
  product of sqrt(U_i / L_(i+1)) over i from j to N - 1 the matrix is symmetric, v is linalg.eigh's vector of that place, and the
  derivative in h2 and k2 is that function's own rule: the eigenvector's perturbation.
  WHAT THAT RULE ASSUMES, AND WHY IT HOLDS: linalg.eigh's rule of the vectors is refused in words where two eigenvalues are equal. A
  symmetric matrix of three diagonals whose neighbours' entries are none of them 0 has eigenvalues that all differ (each vector is
  fixed by its first entry), and the entries here are sqrt(4 q d (l + 1) (2 l + 2 b + 1) ..), 0 only at q = 0 or d = 0: h2 = 0 or h2 = k2,
  where the ellipsoid is one of revolution, outside the functions' domain 0 < h2 < k2, and where the backward is refused. A vector's
  sign is free, and P reads the entries over the last one alone. (Close to those two ends the eigenvalues come close, and the slope is as
  large as the function's own; what float32 does not hold is refused by the comparison with the answer.)
  ellip_harm     k^n E(s / k)
  ellip_harm_2   k^-(n + 1) (2 n + 1) E(s) int_s^inf dt / (E(t)^2 sqrt((t^2 - 1)(t^2 - q))). With t = s / x and E(t) = t^n G(1 / t^2):
                 (2 n + 1) s^-(n + 1) G int_0^1 x^(2 n) dx / (G(x^2 / s^2)^2 sqrt((1 - x^2 / s^2)(1 - q x^2 / s^2))), by the
                 trapezoidal rule after x = 1 / (1 + exp(-pi sinh u)) (signal/rules_shapes.mojo THE DERIVATIVE IN A SHAPE)
  ellip_normal   8 k^(4 n) int dx int dy (y^2 - x^2) (E(y) E(x))^2 / sqrt((1 - y^2)(y^2 - q)(q - x^2)(1 - x^2)), 0 < x^2 < q < y^2 < 1. With
                 x^2 = q sin(A)^2 and y^2 = q + d sin(B)^2 the roots at the ends go: four single integrals over a quarter turn of
                 functions that are even and periodic, by 64 points each

The signs signm and signn turn the answer as a whole, and are read from the answer. The formula is compared with the answer when
the node is recorded: where float32 does not hold P's sum (a high degree) the backward is refused in words, as it is at s^2 = h2 and
k2 for a harmonic with a root there.

CARE: once per node and set of shapes; the loops are over a polynomial's coefficients (at most 17). A backward takes one stack of
small symmetric matrices apart. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_checked, stated_number
from autograd.function_rule_steps import _counting, _formula, _spread
from core.d64_words import dsqrt64  # the owned float64 sqrt: the coefficients' constant factors
from signal.rules_shapes import SHAPE_POINT, SHAPE_POINTS, shape_argument

comptime ELLIPSOIDAL_RULE = 20652

#: the greatest degree
comptime _MOST_DEGREE = 32
comptime _QUARTER_POINTS = 64


def fn_ellipsoidal_find(name: String) raises -> Int:
    """The rule of an ellipsoidal harmonic, -1 for any other function."""
    if name == "special.ellip_harm" or name == "special.ellip_harm_2" or name == "special.ellip_normal":
        return ELLIPSOIDAL_RULE
    return -1


def fn_ellipsoidal_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_ellipsoidal_find(name) < 0:
        return String("")
    var served = String("h2, k2") if name == "special.ellip_normal" else String("h2, k2, s")
    return String(". Its rule serves one degree n up to 32 and one number p, each given as a number: gradients with respect to ") + served


struct _Harmonic(Copyable, Movable):
    """One harmonic's exponents, its polynomial's degree and its place in its class (core/special_ellipsoidal_d64.mojo `_lame`)."""
    var a: Int
    var b: Int
    var c: Int
    var top: Int
    var place: Int

    def __init__(out self, n: Int, p: Int):
        self.place = p - 1
        self.a = n % 2
        self.b = 0
        self.c = 0
        var r = n // 2
        if self.place > r:  # past the r + 1 of class K
            self.place -= r + 1
            self.a = 1 - n % 2
            if self.place < n - r:
                self.b = 1
            elif self.place < 2 * (n - r):
                self.place -= n - r
                self.c = 1
            else:
                self.place -= 2 * (n - r)
                self.a = n % 2
                self.b = 1
                self.c = 1
        self.top = (n - self.a - self.b - self.c) // 2


def _polynomial(mut s: RuleStatement, w: _Harmonic, q: Int, d: Int) raises -> List[Int]:
    """The coefficients p_0 .. p_(N - 1) of P, each (m, 1); p_N is 1. `q` and `d` are (m, 1)."""
    var made = List[Int]()
    if w.top == 0:
        return made^
    var m = s.p.dim(q, 0)
    var size = w.top + 1
    var sum = w.a + w.b + w.c
    # the symmetric matrix of the rows: i and j the places, l the smaller of two neighbours
    var text = String("l=0.5*(i+j-1);where(eq(i,j),q*(") + String(2 * w.top * (2 * w.top + 2 * sum + 1)) + "-4*i*(i+"
    text += String(w.b + w.c) + "))+4*d*i*(i+" + String(w.a + w.b) + "),where(eq(abs(i-j),1),sqrt(4*q*d*(l+1)*(2*l+"
    text += String(2 * w.b + 1) + ")*(" + String(w.top) + "-l)*(2*l+" + String(2 * w.top + 2 * sum + 1) + ")),0))"
    var wide_q = s.p.reshape(q, [m, 1, 1])
    var wide_d = s.p.reshape(d, [m, 1, 1])
    var column = s.p.reshape(_counting(s.p, size), [size, 1])
    var table = s.formula(text, [String("q"), String("d"), String("i"), String("j")],
                          [wide_q, wide_d, column, _counting(s.p, size)])
    var values = s.call(String("linalg.eigh"), [String("a")], [table], [m, size])
    var vectors = s.part(values, 1, [m, size, size])
    var own = s.p.narrow(vectors, 2, w.place, 1)
    var last = s.p.reshape(s.p.narrow(own, 1, w.top, 1), [m, 1])
    var factor = 1.0
    var factors = List[Float64](length=w.top, fill=1.0)
    for back in range(w.top):  # small-loop(the polynomial's coefficients: at most 16)
        var i = w.top - 1 - back
        factor *= dsqrt64(Float64((i + 1) * (2 * i + 2 * w.b + 1)) / Float64((w.top - i) * (2 * w.top + 2 * i + 2 * sum + 1)))
        factors[i] = factor
    var product = s.p.mul(q, d)
    for j in range(w.top):  # small-loop(as above)
        var entry = s.p.reshape(s.p.narrow(own, 1, j, 1), [m, 1])
        var share = s.p.div(entry, last)
        var power = s.formula(String("pow(x,") + String(0.5 * Float64(w.top - j)) + ")", [String("x")], [product])
        made.append(s.p.scale(s.p.mul(share, power), Float32(factors[j])))
    return made^


def _polynomial_at(mut s: RuleStatement, parts: List[Int], y: Int, z: Int) raises -> Int:
    """sum p_j y^j z^(N - j), p_N = 1, at the points `y` (m, points); `z` -1: a factor of 1."""
    var made = s.p.number(y, Float32(1))
    var power = z
    for back in range(len(parts)):  # small-loop(the polynomial's coefficients: at most 16)
        var term = parts[len(parts) - 1 - back]
        if z >= 0:
            term = s.p.mul(term, power)
            if back + 1 < len(parts):
                power = s.p.mul(power, z)
        made = s.p.add(s.p.mul(made, y), term)
    return made


def fn_ellipsoidal_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The harmonic, or its constant, from its polynomial (module note); -1: no rule for these arguments."""
    var degree = 0.0
    var number = 0.0
    if call.output != 0 or not stated_number(call, String("n"), degree) or not stated_number(call, String("p"), number):
        return -1
    var n = Int(degree)
    if n < 0 or n > _MOST_DEGREE or number < 1.0 or number > Float64(2 * n + 1):
        return -1
    var w = _Harmonic(n, Int(number))
    var h2 = shape_argument(call, s, String("h2"))
    var k2 = shape_argument(call, s, String("k2"))
    if h2 < 0 or k2 < 0:
        return -1
    var dims = call.out_shape.dims()
    var m = call.out_shape.count()
    var column: List[Int] = [m, 1]
    h2 = s.p.reshape(_spread(s.p, h2, dims), column)
    k2 = s.p.reshape(_spread(s.p, k2, dims), column)
    var q = s.p.div(h2, k2)
    var d = s.p.div(s.p.sub(k2, h2), k2)
    var parts = _polynomial(s, w, q, d)
    var y: Int
    if call.name == "special.ellip_normal":
        y = _constant(s, w, n, k2, q, d, parts)
    else:
        var at = shape_argument(call, s, String("s"))
        if at < 0:
            return -1
        at = s.p.reshape(_spread(s.p, at, dims), column)
        if call.name == "special.ellip_harm":
            var x = s.p.div(at, s.p.sqrt(k2))
            var square = s.p.mul(x, x)
            var from_q = s.p.sub(square, q)
            var value = _polynomial_at(s, parts, from_q, -1)
            var text = String("pow(k,") + String(0.5 * Float64(n)) + ")*P"
            if w.a > 0:
                text += "*x"
            if w.b > 0:
                text += "*sqrt(abs(y))"
            if w.c > 0:
                text += "*sqrt(abs(x*x-1))"
            y = s.formula(text, [String("k"), String("P"), String("x"), String("y")], [k2, value, x, from_q])
        else:
            y = _second_kind(s, w, n, k2, q, at, parts)
    # the roots' signs, which turn the whole answer
    var known = s.p.reshape(s.answer, column)
    var turn = _formula(s.p, String("where(lt(r*y,0),-1,1)"), [String("r"), String("y")], [known, y], List[String]())[0]
    y = s.p.mul(y, s.hold(turn))
    stated_checked(s, y, known)
    return s.p.reshape(y, dims)


def _second_kind(mut s: RuleStatement, w: _Harmonic, n: Int, k2: Int, q: Int, at: Int, parts: List[Int]) raises -> Int:
    """k^(n + 1) times the harmonic of the second kind at |s| >= k (module note)."""
    # z0 = k2 / s^2; u = 1 - z0
    var names: List[String] = [String("k"), String("s"), String("q")]
    var values: List[Int] = [k2, at, q]
    var first = s.formula(String("k/(s*s)"), names, values)
    var rest = s.formula(String("(s*s-k)/(s*s)"), names, values)
    var points = _formula(s.p, String(SHAPE_POINT) + "Q&sigmoid(-N)*(1+Q)&W*pow(Q," + String(2 * n) + ")", [String("k")],
                          [_counting(s.p, SHAPE_POINTS)], List[String]())
    var z = s.p.mul(first, s.p.mul(points[0], points[0]))
    var below = s.formula(String("u+z*c"), [String("u"), String("z"), String("c")], [rest, first, points[1]])  # 1 - z, no digit lost
    var beside = s.formula(String("1-q*z"), [String("q"), String("z")], [q, z])
    var there = _polynomial_at(s, parts, beside, z)
    var text = String("w/(P*P*sqrt(v)*sqrt(y)")
    if w.b > 0:
        text += "*y"
    if w.c > 0:
        text += "*v"
    var each = s.formula(text + ")", [String("w"), String("P"), String("v"), String("y")], [points[2], there, below, beside])
    var total = s.p.sum(each, [1])
    var beside_here = s.formula(String("1-q*z"), [String("q"), String("z")], [q, first])
    var here = _polynomial_at(s, parts, beside_here, first)
    # (k / |s|)^(n + 1) k^-(n + 1) = |s|^-(n + 1), with G at s
    text = String(2 * n + 1) + "*P*I*pow(abs(s),-" + String(n + 1) + ")"
    if w.b > 0:
        text += "*sqrt(y)"
    if w.c > 0:
        text += "*sqrt(v)"
    return s.formula(text, [String("P"), String("I"), String("s"), String("y"), String("v")], [here, total, at, beside_here, rest])


def _constant(mut s: RuleStatement, w: _Harmonic, n: Int, k2: Int, q: Int, d: Int, parts: List[Int]) raises -> Int:
    """The normalization constant (module note)."""
    var turns = _formula(s.p, String("A=0.02454369260617026*0.5*(2*i+1);sin(A)*sin(A)&cos(A)*cos(A)"), [String("i")],
                         [s.p.reshape(_counting(s.p, _QUARTER_POINTS), [1, _QUARTER_POINTS])], List[String]())
    var sums = List[Int]()
    for outer in range(2):  # small-loop(the inner coordinate x, then y)
        # e: the square of the coordinate; f its distance from q; g: 1 less it
        var names: List[String] = [String("q"), String("d"), String("s"), String("c")]
        var values: List[Int] = [q, d, turns[0], turns[1]]
        var square = s.formula(String("q*s") if outer == 0 else String("q+d*s"), names, values)
        var apart = s.formula(String("q*c") if outer == 0 else String("d*s"), names, values)
        var left = s.formula(String("1-q*s") if outer == 0 else String("d*c"), names, values)
        var signed = s.p.scale(apart, Float32(-1)) if outer == 0 else apart
        var value = _polynomial_at(s, parts, signed, -1)
        var text = String("P*P/sqrt(") + (String("g") if outer == 0 else String("e")) + ")"
        if w.a > 0:
            text += "*e"
        if w.b > 0:
            text += "*f"
        if w.c > 0:
            text += "*g"
        var each = s.formula(text, [String("P"), String("e"), String("f"), String("g")], [value, square, apart, left])
        sums.append(s.mean(each, [1]))
        sums.append(s.mean(s.p.mul(each, apart), [1]))
    # y^2 - x^2 = (y^2 - q) + (q - x^2); 8 (pi / 2)^2
    return s.formula(String("19.739208802178716*pow(k,") + String(2 * n) + ")*(a*d+b*c)",
                     [String("k"), String("a"), String("b"), String("c"), String("d")], [k2, sums[0], sums[1], sums[2], sums[3]])
