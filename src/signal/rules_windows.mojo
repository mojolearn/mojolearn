# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WINDOWS AND FINITE FILTERS AS FORMULAS OF THEIR PARAMETERS (lane w1246, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4): scipy.signal's windows that take a number, and the designs of a finite filter from frequencies, gains and weights.

  windows.gaussian, .. the point formulas in std, tau, alpha, p, sig, beta, center; general_cosine is linear in a; the Taylor window's
                       terms in A = acosh(10^(sll / 20)) / pi; chebwin the cosine sum of T_(m - 1)(b cos(pi k / m)) over its greatest
                       point; the derived window the root of a running sum
  windows.dpss         a taper v of (T - lam) v = 0, T = diag(h^2) cos(2 pi NW / m) + the rest: dv solves ((T - lam, v), (v', 0)) (dv, .) =
                       (-dT v, 0), then the norm's own formula; the ratio v' S v, S the sine kernel
  get_window           a window given by a number: Kaiser's beta
  firwin, firwin_2d    the bands' sincs times the window over the gain at the middle of the first band
  firwin2              the gain on the line between two given frequencies at each mesh point, a cosine sum of it, the window
  firls                the taps solve Q a = b: moved from the answer by Q^-1 (db - dQ a)
  remez                at the points where the weighted error W (D - A) is as large as it gets, D - A = +-d / W: a linear system in the
                       taps and d. A point inside a band stands still to first order (the error is level there); an edge moves with it
  savgol_coeffs        c goes as delta^-deriv, and in pos by the next derivative's own coefficients, delta c_(deriv + 1)
  minimum_phase        exp of the power series whose coefficients are the cepstrum of log |H| (twice the ones past 0): the first column of
                       the exponential of their triangular matrix; |H| by cosine and sine sums on the function's own grid

firwin2's gain bends at a given frequency: where that is a mesh point itself, the gradient in freq is the one-sided one, by the line above it.
A WINDOW GIVEN BY A NAME does not move. REFUSED in words: a mesh point on a jump of firwin2's gain, in freq; and what float32 hardly
determines, each by its own test in the guard: firls, where the matrix Q times its inverse is not the unit matrix to 0.001; remez, where
fewer level points than taps and one are found, or where the inverse of their system is not one to 0.001.
CARE: signal/rules_roots.mojo's: the loops are over bands, terms and edges; taps and frequencies are axes of the values. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _index
from autograd.rule_text import rule_cut, rule_row
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT
from core.native_json_value import JsonDoc, JSON_ARRAY, json_count, json_item, json_kind, json_parse, json_write
from signal.rules_roots import given_setting, held_inverse, served_beside, setting
from signal.rules_signal2 import _value_text

#: the rule's number in the family's table (signal/rule_rows_signal.mojo)
comptime FN_RULE_WINDOWS = 20414

#: the functions, and what a refusal says each serves (tools/ops/rule_readers.py reads the arguments from it)
comptime WINDOWS_SERVES: StaticString = """
signal.get_window|window, given by a number (Kaiser's beta)
signal.windows.chebwin|at
signal.windows.dpss|NW
signal.windows.exponential|center and tau
signal.windows.gaussian|std
signal.windows.general_cosine|a
signal.windows.general_gaussian|p and sig
signal.windows.general_hamming|alpha
signal.windows.kaiser|beta
signal.windows.kaiser_bessel_derived|beta
signal.windows.taylor|sll
signal.windows.tukey|alpha
signal.firwin|cutoff, width, window and fs, where window is a number
signal.firwin2|freq, gain, window and fs, where window is a number
signal.firwin_2d|fc and fs
signal.firls|bands, desired, weight and fs
signal.remez|bands, desired, weight and fs
signal.savgol_coeffs|delta and pos
signal.minimum_phase|h
"""

# the session's operation the kit has no method for (autograd/function_rule_state.mojo _CUMSUM)
comptime _CUMSUM = 75
#: the most numbers of a matrix a rule writes out (256 MB)
comptime _MOST_NUMBERS = 67108864


def fn_windows_find(name: String) raises -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(WINDOWS_SERVES, name, row) < 0:
        return -1
    return FN_RULE_WINDOWS


def fn_windows_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(WINDOWS_SERVES, name, row) < 0:
        return String("")
    return String(". Its rule serves ") + rule_cut(row, ord("|"))[1]


def fn_windows_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    var made = -1
    if call.complex:
        return -1
    if name.startswith("windows."):
        made = _window(call, s, String(name[byte=8:]))
    elif name == "get_window":
        var n = call.out_shape.count()
        if s.arg(String("window")) < 0:
            return -1
        made = _kaiser(s, n, n - 1 if not call.truth("fftbins", True) else n, setting(s, call, String("window"), 0.0))
    elif name == "firwin":
        made = _firwin(call, s)
    elif name == "firwin2":
        made = _sampled_gain(call, s)
    elif name == "firwin_2d":
        made = _plane(call, s)
    elif name == "firls":
        made = _least_squares(call, s)
    elif name == "remez":
        made = _equiripple(call, s)
    elif name == "savgol_coeffs":
        made = _smoother(call, s)
    else:
        made = _least_delay(call, s)
    return -1 if made < 0 else served_beside(s, made, WINDOWS_SERVES, call.name)


# ================================================================================================ the windows
def _kaiser(mut s: RuleStatement, n: Int, last: Int, beta: Int) raises -> Int:
    """The first n points of the Kaiser window whose last point is number `last`."""
    if last < 1:
        return s.p.add(s.p.full([n], Float32(1)), s.p.scale(beta, Float32(0)))
    var names: List[String] = [String("i"), String("d"), String("b")]
    return s.formula(String("R=2*i/d-1;S=sqrt(where(lt(R*R,1),1-R*R,0));i0e(b*S)/i0e(b)*exp(b*(S-1))"), names,
                     [_counting(s.p, n), s.constant(Float64(last)), beta])


def _window(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var sym = call.truth("sym", True)
    if name == "dpss":
        return _slepian(call, s, sym)
    var n = call.out_shape.count()
    if call.output != 0 or n < 1:
        return -1
    var m = n if sym else n + 1
    if n == 1 and name != "kaiser_bessel_derived":
        return s.p.scale(s.hold(s.p.line(s.answer)), Float32(1))  # (1 at every parameter)
    var i = _counting(s.p, n)
    var d = s.constant(Float64(m - 1))
    if name == "kaiser":
        return _kaiser(s, n, m - 1, setting(s, call, String("beta"), 0.0))
    if name == "gaussian":
        return s.formula(String("Z=(i-0.5*d)/s;exp(-0.5*Z*Z)"), [String("i"), String("d"), String("s")],
                         [i, d, setting(s, call, String("std"), 1.0)])
    if name == "general_gaussian":
        return s.formula(String("R=abs((i-0.5*d)/s);Z=eq(R,0);where(Z,1,exp(-0.5*exp(2*p*log(where(Z,1,R)))))"),
                         [String("i"), String("d"), String("s"), String("p")],
                         [i, d, setting(s, call, String("sig"), 1.0), setting(s, call, String("p"), 1.0)])
    if name == "exponential":
        return s.formula(String("exp(-abs(i-c)/t)"), [String("i"), String("c"), String("t")],
                         [i, setting(s, call, String("center"), 0.5 * Float64(m - 1)), setting(s, call, String("tau"), 1.0)])
    if name == "tukey":
        return s.formula(String("W=floor(0.5*a*d);U=3.141592653589793*(2*i/a/d-1);V=3.141592653589793*(1-2/a+2*i/a/d);")
                         + "where(le(a,0),1,where(ge(a,1),0.5-0.5*cos(6.283185307179586*i/d),"
                         + "where(le(i,W),0.5+0.5*cos(U),where(ge(i,d-W),0.5+0.5*cos(V),1))))",
                         [String("i"), String("d"), String("a")], [i, d, setting(s, call, String("alpha"), 0.5)])
    if name == "general_hamming":
        return s.formula(String("a-(1-a)*cos(6.283185307179586*i/d)"), [String("i"), String("d"), String("a")],
                         [i, d, setting(s, call, String("alpha"), 0.54)])
    if name == "general_cosine":
        var a = setting(s, call, String("a"), 1.0)
        var count = s.p.dim(a, 0)
        var places = s.p.reshape(_counting(s.p, count), [1, count])
        var turns = s.formula(String("cos(k*(6.283185307179586*i/d-3.141592653589793))"), [String("k"), String("i"), String("d")],
                              [places, s.p.reshape(i, [n, 1]), d])
        return s.p.line(s.p.matmul(turns, s.p.reshape(a, [count, 1])))
    if name == "taylor":
        return _taylor(call, s, n, m, i)
    if name == "chebwin":
        if m > _MOST_NUMBERS // m:
            return -1
        var by: List[String] = [String("k"), String("m"), String("a")]
        var size = s.constant(Float64(m))
        var k = _counting(s.p, m)
        # b = cosh(acosh(10^(|at| / 20)) / (m - 1))
        var b = s.formula(String("L=0.11512925464970229*abs(a);V=(L+log(1+sqrt(1-exp(-2*L))))/(m-1);0.5*(exp(V)+exp(-V))"),
                          [String("m"), String("a")], [size, setting(s, call, String("at"), 100.0)])
        var x = s.formula(String("a*cos(3.141592653589793*k/m)"), by, [k, size, b])
        var terms = s.special(String("eval_chebyt"), [s.constant(Float64(m - 1)), x])
        # (the angle in whole steps of pi / m, its whole turns taken away)
        var turns = s.formula(String("A=k*(2*i-m+1);cos(3.141592653589793/m*(A-2*m*floor(A/(2*m))))"),
                              [String("k"), String("m"), String("i")],
                              [s.p.reshape(k, [1, m]), size, s.p.reshape(_counting(s.p, m), [m, 1])])
        var made = s.p.line(s.p.matmul(turns, s.p.reshape(terms, [m, 1])))
        return s.p.narrow(s.p.div(made, s.p.largest(made, [0])), 0, 0, n)
    # the derived window: the running sums of a Kaiser window of n / 2 + 1 points over their total
    var half = n // 2
    if name != "kaiser_bessel_derived" or half < 1:
        return -1
    var kaiser = _kaiser(s, half + 1, half, setting(s, call, String("beta"), 0.0))
    var shape = s.p.shapes[kaiser]
    var sums = s.p.node(_CUMSUM, [kaiser], [0, 0, 0], List[Float32](), shape)
    var share = s.p.div(s.p.narrow(sums, 0, 0, half), s.p.narrow(sums, 0, half, 1))
    var rising = s.p.sqrt(share)
    return s.p.join([rising, s.p.flip(rising, [0])], 0)


def _taylor(call: RuleCall, mut s: RuleStatement, n: Int, m: Int, i: Int) raises -> Int:
    var nbar = call.whole("nbar", 4)
    if nbar < 1 or nbar > 32 or s.arg(String("nbar")) >= 0:
        return -1
    var a2 = s.formula(String("L=0.11512925464970229*s;A=(L+log(1+sqrt(1-exp(-2*L))))*0.3183098861837907;A*A"), [String("s")],
                       [setting(s, call, String("sll"), 30.0)])
    var parts: List[Int] = [s.constant(1.0)]
    for k in range(1, nbar):  # small-loop(the terms: nbar is a handful)
        var text = String("Q=(a+") + String((Float64(nbar) - 0.5) * (Float64(nbar) - 0.5)) + ")*" + String(
            Float64(k * k) / Float64(nbar * nbar)) + ";"
        var low = 1.0 if k % 2 == 1 else -1.0
        var product = String("")
        for j in range(1, nbar):  # small-loop(as above)
            var half = Float64(j) - 0.5
            product += String("*(1-Q/(a+") + String(half * half) + "))"
            if j != k:
                low *= 1.0 - Float64(k * k) / Float64(j * j)
        # (2 F_k, F_k = the product over twice the one of 1 - k^2 / j^2)
        parts.append(s.formula(text + String(1.0 / low) + product, [String("a")], [a2]))
    var terms = s.p.join(parts, 0)
    var turns = s.formula(String("cos(6.283185307179586*k*(i-0.5*(m-1))/m)"), [String("k"), String("i"), String("m")],
                          [s.p.reshape(_counting(s.p, nbar), [1, nbar]), s.p.reshape(i, [n, 1]), s.constant(Float64(m))])
    var made = s.p.line(s.p.matmul(turns, s.p.reshape(terms, [nbar, 1])))
    return s.p.div(made, s.total(terms)) if call.truth("norm", True) else made


def _slepian(call: RuleCall, mut s: RuleStatement, sym: Bool) raises -> Int:
    """The tapers, their eigenvectors moved from the function's own of unit energy (module note)."""
    var length = call.whole("M", 0)
    var m = length if sym else length + 1
    var single = call.at("Kmax") < 0
    var count = 1 if single else call.whole("Kmax", 1)
    if m < 2 or count < 1 or call.output > 2 or count > _MOST_NUMBERS // ((m + 1) * (m + 1)):
        return -1
    var nw = setting(s, call, String("NW"), 1.0)
    var still = s.hold(nw)
    var held = s.p.call(String("signal.windows.dpss"), [s.p.reshape(still, List[Int]())],
                        String("\"M\": ") + String(m) + ", \"NW\": {\"@value\": 0}, \"Kmax\": " + String(count) + ", \"norm\": 2", [count, m])
    var tapers = s.hold(s.p.output(held, 1, [count, m]))
    var i = s.p.reshape(_counting(s.p, m), [m, 1])
    var j = s.p.reshape(_counting(s.p, m), [1, m])
    var size = s.constant(Float64(m))
    var names: List[String] = [String("i"), String("j"), String("m"), String("w")]
    # T: the diagonal's squares times cos(2 pi NW / m), and t (m - t) / 2 beside it, t = (i + j + 1) / 2
    var squares = s.formula(String("H=0.5*(m-1-2*i);H*H"), names, [i, j, size, still])
    var cosine = s.formula(String("cos(6.283185307179586*w/m)"), [String("w"), String("m")], [nw, size])
    var off = s.formula(String("where(eq(abs(i-j),1),0.125*(i+j+1)*(2*m-i-j-1),0)"), names, [i, j, size, still])
    var unit = s.p.pattern(m, RULE_EQ)
    var matrix = s.hold(s.p.add(s.p.mul(unit, s.p.mul(squares, s.hold(cosine))), off))
    # the eigenvalues, the tapers being of unit energy
    var turned = s.p.matmul(tapers, matrix)
    var values = s.p.reshape(s.p.sum(s.p.mul(turned, tapers), [1]), [count, 1, 1])
    var stack = s.p.sub(matrix, s.p.mul(unit, values))
    var column = s.p.scale(s.p.reshape(tapers, [count, m, 1]), Float32(m))
    var above = s.p.join([stack, column], 2)
    var below = s.p.pad(s.p.transpose(column), 2, 0, 1)
    var bordered = s.hold(s.p.join([above, below], 1))
    # -dT v, whose part along v the last row takes away
    var pull = s.p.mul(s.p.mul(s.p.reshape(tapers, [count, m, 1]), squares), s.p.sub(s.hold(cosine), cosine))
    var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [bordered, s.p.pad(pull, 1, 0, 1)], [count, m + 1, 1])
    var moved = s.p.add(tapers, s.p.reshape(s.p.narrow(solved, 1, 0, m), [count, m]))
    if call.output == 2:
        var kernel = s.formula(String("X=i-j;2*w/m*sinc(2*w/m*X)"), names, [i, j, size, nw])
        return s.p.line(s.p.sum(s.p.mul(s.p.matmul(moved, kernel), moved), [1]))
    var norm = String("approximate") if single else String("2")
    if call.at("norm") >= 0:
        norm = call.text("norm", String("2"))
    var made = moved
    if norm != "2":
        var top = s.p.largest(s.p.reshape(moved, [count * m]), [0])
        made = s.p.div(moved, top)
        if m % 2 == 0:
            if norm == "approximate":
                made = s.p.mul(made, s.formula(String("m*m/(m*m+w)"), [String("m"), String("w")], [size, nw]))
            else:
                # the first taper's transform with its shift: sum_t w_t cos(pi k (m - 1 - 2 t) / m), the ones past k = 0 twice
                var terms = m // 2 + 1
                var turns = s.formula(String("A=k*(m-1-2*i);where(eq(k,0),1,2)*cos(3.141592653589793/m*(A-2*m*floor(A/(2*m))))"),
                                      [String("k"), String("m"), String("i")],
                                      [s.p.reshape(_counting(s.p, terms), [1, terms]), size, i])
                var lead = s.p.line(s.p.narrow(made, 0, 0, 1))
                var total = s.total(s.p.mul(lead, s.p.line(s.p.sum(turns, [1]))))
                made = s.p.mul(made, s.p.div(size, total))
    return s.p.narrow(made, 1, 0, length)


# ================================================================================================ a design's window
def _is_number(call: RuleCall, name: String) -> Bool:
    var at = call.at(name)
    if at < 0:
        return False
    var kind = call.values[at].kind
    return kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL


def _named_window(mut s: RuleStatement, n: Int, text: String) raises -> Int:
    """The n points of the symmetric window whose name or (name, parameters) is the JSON `text`."""
    return s.p.call(String("signal.get_window"), List[Int](),
                    String("\"window\": ") + text + ", \"Nx\": " + String(n) + ", \"fftbins\": false", [n])


def _taper(call: RuleCall, mut s: RuleStatement, n: Int) raises -> Int:
    """The window of a design of n taps: Kaiser's by its number, or a named one, which does not move."""
    if s.arg(String("window")) >= 0 or _is_number(call, String("window")):
        return _kaiser(s, n, n - 1, setting(s, call, String("window"), 0.0))
    return _named_window(s, n, _value_text(call, String("window"), String("\"hamming\"")))


# ================================================================================================ the window method
def _band_taps(mut s: RuleStatement, cut: Int, n: Int, pass_zero: Bool, window: Int, scale: Bool) raises -> Int:
    """firwin's n taps for the cutoffs `cut`, shares of the Nyquist frequency."""
    var cuts = s.p.dim(cut, 0)
    var top = (cuts % 2 == 1) != pass_zero
    var edges = List[Int]()
    if pass_zero:
        edges.append(s.constant(0.0))
    for k in range(cuts):  # small-loop(the cutoffs)
        edges.append(s.p.narrow(cut, 0, k, 1))
    if top:
        edges.append(s.constant(1.0))
    if len(edges) < 2 or len(edges) % 2 != 0:
        return -1
    var i = s.p.add(_counting(s.p, n), s.constant(-0.5 * Float64(n - 1)))
    var names: List[String] = [String("i"), String("a"), String("b")]
    var made = -1
    for k in range(len(edges) // 2):  # small-loop(the bands)
        var one = s.formula(String("b*sinc(b*i)-a*sinc(a*i)"), names, [i, edges[2 * k], edges[2 * k + 1]])
        made = one if made < 0 else s.p.add(made, one)
    made = s.p.mul(made, window)
    if not scale:
        return made
    var middle = edges[0]
    if not pass_zero:
        middle = edges[1] if top and len(edges) == 2 else s.p.scale(s.p.add(edges[0], edges[1]), Float32(0.5))
    var gain = s.total(s.p.mul(made, s.formula(String("cos(3.141592653589793*i*f)"), [String("i"), String("f")], [i, middle])))
    return s.p.div(made, gain)


def _over_nyquist(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """Frequencies as shares of half the sampling rate (2 where none is given)."""
    var rate = setting(s, call, String("fs"), 2.0)
    return s.p.scale(s.p.div(setting(s, call, name, 0.5), rate), Float32(2))


def _firwin(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var n = call.out_shape.count()
    var pass_zero = call.truth("pass_zero", True)
    if call.is_text("pass_zero"):
        var word = call.text("pass_zero", String(""))
        pass_zero = word == "lowpass" or word == "bandstop"
    var window: Int
    if given_setting(s, call, String("width")):
        var width = _over_nyquist(call, s, String("width"))
        var beta = s.formula(String("A=7.178539213452677*n*w+7.95;where(gt(A,50),0.1102*(A-8.7),where(gt(A,21),")
                             + "0.5842*pow(where(gt(A,21),A-21,1),0.4)+0.07886*(A-21),0))", [String("n"), String("w")],
                             [s.constant(Float64(n - 1)), width])
        window = _kaiser(s, n, n - 1, beta)
    else:
        window = _taper(call, s, n)
    return _band_taps(s, _over_nyquist(call, s, String("cutoff")), n, pass_zero, window, call.truth("scale", True))


def _plane(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var size = call.whole_list("hsize")
    if len(size) != 2 or size[0] < 1 or size[1] < 1 or not given_setting(s, call, String("fc")):
        return -1
    var cut = _over_nyquist(call, s, String("fc"))
    var pass_zero = call.truth("pass_zero", True)
    var scale = call.truth("scale", True)
    var text = _value_text(call, String("window"), String(""))
    if call.truth("circular", False):
        # one design, eight times as long, read at each place's distance from the middle on the line between two taps
        var n = max(size[0], size[1]) * 8
        var taps = _band_taps(s, cut, n, pass_zero, _named_window(s, n, text), scale)
        if taps < 0:
            return -1
        var names: List[String] = [String("i"), String("n")]
        var from_middle = String("where(gt(n,1),2*i/where(gt(n,1),n-1,1)-1,-1)")
        var x = s.formula(from_middle, names, [s.p.reshape(_counting(s.p, size[0]), [1, size[0]]), s.constant(Float64(size[0]))])
        var y = s.formula(from_middle, names, [s.p.reshape(_counting(s.p, size[1]), [size[1], 1]), s.constant(Float64(size[1]))])
        var by: List[String] = [String("x"), String("y"), String("n")]
        var last = s.constant(Float64(n - 1))
        var place = s.hold(s.formula(String("R=sqrt(x*x+y*y);where(ge(R,1),n,R*n)"), by, [x, y, last]))
        var first = s.hold(s.formula(String("F=floor(p);where(ge(F,n),n-1,F)"), [String("p"), String("n")], [place, last]))
        var share = s.p.sub(place, first)
        var shape: List[Int] = [size[1], size[0]]
        var low = _index(s.p, taps, [first], shape)
        var high = _index(s.p, taps, [s.p.add(first, s.p.full([1, 1], Float32(1)))], shape)
        return s.p.add(low, s.p.mul(share, s.p.sub(high, low)))
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(text.byte_length(), 1))
    raw.extend(text.as_bytes())
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_ARRAY or json_count(doc, root) != 2:
        return -1
    var sides = List[Int]()
    for k in range(2):  # small-loop(the two dimensions)
        var bytes = List[UInt8]()
        json_write(doc, json_item(doc, root, k), bytes)
        var one = _band_taps(s, cut, size[k], pass_zero, _named_window(s, size[k], String(from_utf8=Span(bytes))), scale)
        if one < 0:
            return -1
        sides.append(one)
    return s.p.mul(s.p.reshape(sides[0], [size[0], 1]), s.p.reshape(sides[1], [1, size[1]]))


# ================================================================================================ frequency sampling
def _sampled_gain(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var n = call.out_shape.count()
    var freq = _over_nyquist(call, s, String("freq"))
    var gain = setting(s, call, String("gain"), 0.0)
    var given = s.p.dim(freq, 0)
    var points = call.whole("nfreqs", 0) - 1
    if points < 1:
        points = 1
        while points < n:  # small-loop(the doublings)
            points *= 2
    if s.p.dim(gain, 0) != given or given < 2 or n > _MOST_NUMBERS // (points + 1):
        return -1
    var mesh = s.p.reshape(s.p.scale(_counting(s.p, points + 1), Float32(1.0 / Float64(points))), [points + 1, 1])
    var left = s.p.reshape(s.p.narrow(freq, 0, 0, given - 1), [1, given - 1])
    var right = s.p.reshape(s.p.narrow(freq, 0, 1, given - 1), [1, given - 1])
    var low = s.p.reshape(s.p.narrow(gain, 0, 0, given - 1), [1, given - 1])
    var high = s.p.reshape(s.p.narrow(gain, 0, 1, given - 1), [1, given - 1])
    var names: List[String] = [String("x"), String("a"), String("b"), String("g"), String("h"), String("j")]
    var args: List[Int] = [mesh, left, right, low, high]
    # a frequency given twice is a jump, and a mesh point on it takes the middle of the two gains
    var jump = s.hold(s.formula(String("eq(a,b)*eq(x,a)"), [String("x"), String("a"), String("b")], [mesh, left, right]))
    var on = s.p.largest(jump, [1])
    if s.side == 1 and (s.wants(String("freq")) or s.wants(String("fs"))):
        s.refuse(on, String("a mesh frequency lies on a jump of the gain, where the taps have no derivative in freq"))
    args.append(on)
    var parts = s.formula(String("D=where(eq(a,b),1,b-a);where(ge(x,a)*lt(x,b)*(1-j),g+(x-a)/D*(h-g),0)"), names, args)
    args[5] = jump
    parts = s.p.add(parts, s.formula(String("0.5*j*(g+h)"), names, args))
    var response = s.p.reshape(s.p.sum(parts, [1]), [points + 1, 1])
    # (the last mesh point is the last frequency given)
    var last = s.p.reshape(s.p.narrow(gain, 0, given - 1, 1), [1, 1])
    response = s.p.join([s.p.narrow(response, 0, 0, points), last], 0)
    # tap t: (g_0 + 2 sum g_k cos(pi k (t - (n - 1) / 2) / points) + the last) / (2 points), or the sines with the other sign
    var form = String("cos(U)")
    if call.truth("antisymmetric", False):
        form = String("-sin(U)")
    var text = String("A=k*(2*t-n+1);U=1.5707963267948966/p*(A-4*p*floor(A/(4*p)));where(eq(k,0)+eq(k,p),0.5,1)/p*") + form
    var turns = s.formula(text, [String("k"), String("t"), String("n"), String("p")],
                          [s.p.reshape(_counting(s.p, points + 1), [1, points + 1]), s.p.reshape(_counting(s.p, n), [n, 1]),
                           s.constant(Float64(n)), s.constant(Float64(points))])
    var made = s.p.line(s.p.matmul(turns, response))
    if call.named("window") and call.at("window") < 0 and s.arg(String("window")) < 0:
        return made  # (None: no window)
    return s.p.mul(made, _taper(call, s, n))


# ================================================================================================ least squares
def _least_squares(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var taps = call.out_shape.count()
    var bands = _over_nyquist(call, s, String("bands"))
    var desired = setting(s, call, String("desired"), 0.0)
    var pairs = s.p.dim(bands, 0) // 2
    var m = taps // 2
    if taps % 2 == 0 or m > 255 or pairs < 1 or s.p.dim(desired, 0) != 2 * pairs:
        return -1
    var weight = setting(s, call, String("weight"), 1.0)
    if s.p.dim(weight, 0) != pairs:
        if s.p.dim(weight, 0) != 1 or given_setting(s, call, String("weight")):
            return -1
        weight = s.p.full([pairs], Float32(1))
    weight = s.p.reshape(weight, [1, pairs])
    var edges = s.p.reshape(bands, [pairs, 2])
    var wanted = s.p.reshape(desired, [pairs, 2])
    var lo = s.p.narrow(edges, 1, 0, 1)
    var hi = s.p.narrow(edges, 1, 1, 1)
    var first = s.p.narrow(wanted, 1, 0, 1)
    var slope = s.p.div(s.p.sub(s.p.narrow(wanted, 1, 1, 1), first), s.p.sub(hi, lo))
    var start = s.p.sub(first, s.p.mul(lo, slope))
    var all = s.p.reshape(_counting(s.p, taps), [1, taps])
    var some = s.p.reshape(_counting(s.p, m + 1), [1, m + 1])
    # q_n: the integral of W cos(pi n f); b_n: of W D cos(pi n f)
    var spread = s.formula(String("b*sinc(b*n)-a*sinc(a*n)"), [String("a"), String("b"), String("n")], [lo, hi, all])
    var q = s.p.line(s.p.matmul(weight, spread))
    var names: List[String] = [String("x"), String("m"), String("c"), String("n")]
    var text = (String("N=3.141592653589793*where(eq(n,0),1,n);x*(m*x+c)*sinc(n*x)")
                + "+where(eq(n,0),-0.5*m*x*x,m*cos(N*x)/(N*N))")
    var upper = s.formula(text, names, [hi, slope, start, some])
    var lower = s.formula(text, names, [lo, slope, start, some])
    var right = s.p.reshape(s.p.matmul(weight, s.p.sub(upper, lower)), [m + 1, 1])
    var column = s.p.reshape(some, [m + 1, 1])
    var shape: List[Int] = [m + 1, m + 1]
    var apart = _index(s.p, q, [s.p.abs(s.p.sub(column, some))], shape)
    var system = s.p.add(apart, _index(s.p, q, [s.p.add(column, some)], shape))
    var known = s.hold(s.p.narrow(s.p.line(s.answer), 0, m, m + 1))
    known = s.p.ends(known, 0, Float32(0.5), Float32(1), Float32(1)) if m > 0 else s.p.scale(known, Float32(0.5))
    var still = s.p.reshape(known, [m + 1, 1])
    var inverse = held_inverse(s, s.hold(system), m + 1,
                           String("the bands leave the taps hardly determined in float32: ask for fewer taps, or for bands that leave less out"))
    var step = s.p.line(s.p.matmul(inverse, s.p.sub(right, s.p.matmul(system, still))))
    var made = s.p.add(known, step)
    if m == 0:
        return s.p.scale(made, Float32(2))
    made = s.p.ends(made, 0, Float32(2), Float32(1), Float32(1))
    return s.p.join([s.p.flip(s.p.narrow(made, 0, 1, m), [0]), made], 0)


# ================================================================================================ equal ripples
def _equiripple(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var n = call.out_shape.count()
    var kind = call.text("type", String("bandpass"))
    var negative = kind != "bandpass"
    var odd = n % 2 == 1
    var half = n // 2 + (1 if odd and not negative else 0)  # (the taps that are free)
    var rate = setting(s, call, String("fs"), 1.0)
    var edges = s.p.div(setting(s, call, String("bands"), 0.0), rate)
    var desired = setting(s, call, String("desired"), 0.0)
    var count = s.p.dim(desired, 0)
    if half < 1 or half > 64 or count < 1 or s.p.dim(edges, 0) != 2 * count:
        return -1
    var weight = setting(s, call, String("weight"), 1.0)
    if s.p.dim(weight, 0) != count:
        if s.p.dim(weight, 0) != 1 or given_setting(s, call, String("weight")):
            return -1
        weight = s.p.full([count], Float32(1))
    var step = 0.5 / Float64(max(call.whole("grid_density", 16), 1) * half)
    var ends = s.p.reshape(edges, [count, 2])
    if negative:  # (the function's own grid begins a step after 0)
        ends = s.p.join([s.p.reshape(s.most_of(s.p.narrow(edges, 0, 0, 1), s.constant(step)), [1, 1]),
                         s.p.reshape(s.p.narrow(edges, 0, 1, 2 * count - 1), [2 * count - 1, 1])], 0)
        ends = s.p.reshape(ends, [count, 2])
    # each band's points, from edge to edge; the two edges move, the points between stand
    var points = 32 * half + 1
    var place = s.p.reshape(_counting(s.p, points), [1, points])
    var last = s.constant(Float64(points - 1))
    var names: List[String] = [String("a"), String("b"), String("t"), String("c"), String("d"), String("n")]
    var lo = s.p.narrow(ends, 1, 0, 1)
    var hi = s.p.narrow(ends, 1, 1, 1)
    var f = s.formula(String("where(eq(t,0),a,where(eq(t,n),b,c+t/n*(d-c)))"), names, [lo, hi, place, s.hold(lo), s.hold(hi), last])
    var want = s.p.reshape(desired, [count, 1])
    var by = s.p.reshape(weight, [count, 1])
    if kind == "differentiator":
        by = s.formula(String("where(ge(d,0.0001),w/f,w)"), [String("d"), String("w"), String("f")], [want, by, f])
        want = s.p.mul(want, f)
    var rows = count * points
    f = s.p.reshape(f, [rows, 1])
    want = s.p.reshape(s.p.add(want, s.p.full([count, points], Float32(0))), [rows, 1])
    by = s.p.reshape(s.p.add(by, s.p.full([count, points], Float32(0))), [rows, 1])
    # A(f): the sum of the free taps h_t times 2 cos or 2 sin of 2 pi f ((n - 1) / 2 - t), the middle one's once
    var far = s.p.add(s.p.scale(s.p.reshape(_counting(s.p, half), [1, half]), Float32(-1)),
                      s.p.full([1, 1], Float32(0.5 * Float64(n - 1))))
    var turns = s.formula((String("2*sin(6.283185307179586*f*q)") if negative else String("where(eq(q,0),1,2)*cos(6.283185307179586*f*q)")),
                          [String("f"), String("q")], [f, far])
    var taps = s.p.reshape(s.hold(s.p.narrow(s.p.line(s.answer), 0, 0, half)), [half, 1])
    var shown = s.p.matmul(turns, taps)
    var sign = s.constant(1.0)
    if negative:  # (which of the two halves is the positive one)
        sign = s.hold(s.p.sign(s.total(s.p.mul(s.p.mul(shown, want), by))))
        shown = s.p.mul(shown, sign)
    var error = s.hold(s.p.mul(by, s.p.sub(want, shown)))
    if odd == negative:  # (the response is 0 at half the rate, a point the function leaves out)
        error = s.formula(String("where(lt(f,") + String(0.5 - 0.5 * step) + "),e,0)", [String("f"), String("e")], [s.hold(f), error])
    # the points where the error is level and as large as it gets
    var size = s.p.reshape(s.p.abs(error), [count, points])
    var before = s.p.pad(size, 1, 1, -1)
    var after = s.p.pad(size, 1, -1, 1)
    var most = s.p.worst(size)
    var chosen = s.formula(String("ge(e,l)*gt(e,r)*ge(e,0.99*m)"), [String("e"), String("l"), String("r"), String("m")],
                           [size, before, after, most])
    chosen = s.hold(s.p.reshape(chosen, [rows, 1]))
    if s.side == 1:
        s.refuse(s.p.compare(RULE_GE, s.constant(Float64(half) + 0.5), s.total(chosen)),
                 String("the ripples of these taps are too small beside their gain for float32 to show the points where the error is level: ")
                 + "ask for fewer taps, or for narrower transition bands")
    var side = s.p.sign(error)
    var level = s.p.div(s.p.mul(side, most), by)
    var system = s.p.mul(chosen, s.p.join([s.p.mul(turns, sign), s.p.div(side, by)], 1))
    var left = s.p.mul(chosen, s.p.sub(s.p.sub(want, shown), level))
    var inverse = s.p.call(String("linalg.pinv"), [s.hold(system)], String("\"a\": {\"@input\": 0}"), [half + 1, rows])
    if s.side == 1:
        var off = s.formula(String("1-le(abs(a-b),0.001)"), [String("a"), String("b")],
                            [s.p.matmul(inverse, s.hold(system)), s.p.pattern(half + 1, RULE_EQ)])
        s.refuse(off, String("the points of level error leave the taps undetermined in float32: ask for fewer taps"))
    var moved = s.p.matmul(inverse, s.p.sub(left, s.hold(left)))
    var made = s.p.add(s.p.line(taps), s.p.narrow(s.p.line(moved), 0, 0, half))
    var other = n - half
    if other == 0:
        return made
    var turned = s.p.flip(s.p.narrow(made, 0, 0, n // 2), [0])
    if negative:
        turned = s.p.scale(turned, Float32(-1))
        if odd:
            return s.p.join([made, s.constant(0.0), turned], 0)
    return s.p.join([made, turned], 0)


# ================================================================================================ the smoother, the least delay
def _smoother(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var n = call.out_shape.count()
    var deriv = call.whole("deriv", 0)
    var order = call.whole("polyorder", 0)
    var delta = setting(s, call, String("delta"), 1.0)
    var made = s.hold(s.p.line(s.answer))
    if deriv > 0:
        var slope = s.formula(String("-") + String(deriv) + "*c/d", [String("c"), String("d")], [made, s.hold(delta)])
        made = s.along(made, delta, slope)
    if s.arg(String("pos")) < 0:
        return made
    var pos = setting(s, call, String("pos"), 0.0)
    var args: List[Int] = [s.p.reshape(s.hold(delta), List[Int]()), s.p.reshape(s.hold(pos), List[Int]())]
    var members = (String("\"window_length\": ") + String(n) + ", \"polyorder\": " + String(order) + ", \"deriv\": " + String(deriv + 1)
                   + ", \"delta\": {\"@value\": 0}, \"pos\": {\"@value\": 1}, \"use\": \"" + call.text("use", String("conv")) + "\"")
    var next = s.p.call(String("signal.savgol_coeffs"), args, members, [n])
    return s.along(made, pos, s.p.mul(next, s.hold(delta)))


def _least_delay(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var h = s.arg(String("h"))
    var kept = call.out_shape.count()
    if h < 0 or s.p.rank(h) != 1 or s.arg(String("n_fft")) >= 0:
        return -1
    var n = s.p.dim(h, 0)
    var length = call.whole("n_fft", 0)
    if length == 0:
        length = 1
        while length < 200 * (n - 1):  # small-loop(the doublings)
            length *= 2
    var bins = length // 2 + 1
    if kept > 1024 or n > _MOST_NUMBERS // bins or kept > _MOST_NUMBERS // bins:
        return -1
    var hilbert = call.text("method", String("homomorphic")) == "hilbert"
    var k = s.p.reshape(_counting(s.p, bins), [bins, 1])
    var size = s.constant(Float64(length))
    # (the angle in whole steps of 2 pi / length, its whole turns taken away)
    var turn = String("A=k*t;U=6.283185307179586/n*(A-n*floor(A/n));")
    var names: List[String] = [String("k"), String("t"), String("n")]
    var place = s.p.reshape(_counting(s.p, n), [1, n])
    var level: Int
    if hilbert:
        # H about the filter's middle, a real number: lifted off its least value, scaled by its ripples
        place = s.p.sub(place, s.p.full([1, 1], Float32(n // 2)))
        var wave = s.formula(turn + "cos(U)", names, [k, place, size])
        var response = s.p.line(s.p.matmul(wave, s.p.reshape(h, [n, 1])))
        var top = s.p.largest(response, [0])
        var low = s.p.scale(s.p.largest(s.p.scale(response, Float32(-1)), [0]), Float32(-1))
        var by: List[String] = [String("r"), String("a"), String("b")]
        # (at the least value itself the lift is 0 whatever moves, and its root's slope is not read)
        level = s.formula(String("S=sqrt(a-b)+sqrt(2-a-b);U=(r-b)*4/(S*S);Z=gt(r,b);log(where(Z,sqrt(where(Z,U,1)),0)+1e-10)"),
                          by, [response, top, low])
    else:
        var column = s.p.reshape(h, [n, 1])
        var re = s.p.line(s.p.matmul(s.formula(turn + "cos(U)", names, [k, place, size]), column))
        var im = s.p.line(s.p.matmul(s.formula(turn + "sin(U)", names, [k, place, size]), column))
        var by: List[String] = [String("x"), String("y"), String("m")]
        var shown = s.formula(String("P=x*x+y*y;Z=gt(P,0);where(Z,sqrt(where(Z,P,1)),0)"), [String("x"), String("y")], [re, im])
        var least = s.p.scale(s.p.largest(s.formula(String("where(gt(x,0),-x,-3e38)"), [String("x")], [shown]), [0]), Float32(-1))
        level = s.formula(String("m*log(x+1e-7*y)"), by, [shown, least, s.constant(0.5 if call.truth("half", True) else 1.0)])
    # the cepstrum's first coefficients, those past 0 twice: of an even spectrum, the bins between the ends twice
    var first = s.p.reshape(_counting(s.p, kept), [kept, 1])
    var share = s.formula(turn + "where(eq(t,0),1,2)*where(eq(k,0)+eq(k,0.5*n),1,2)/n*cos(U)", names,
                          [s.p.reshape(k, [1, bins]), first, size])
    var series = s.p.line(s.p.matmul(share, s.p.reshape(level, [bins, 1])))
    var column = s.p.reshape(_counting(s.p, kept), [1, kept])
    var apart = s.p.sub(first, column)
    var shape: List[Int] = [kept, kept]
    var places = s.formula(String("where(lt(d,0),0,d)"), [String("d")], [apart])
    var lower = s.p.mul(_index(s.p, series, [places], shape), s.p.pattern(kept, RULE_GE))
    var grown = s.call(String("linalg.expm"), [String("A")], [lower], shape)
    return s.p.line(s.p.narrow(grown, 1, 0, 1))
