# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRIDS OF THE TRANSFORMS IN THEIR SETTINGS (lane w1268), over autograd/function_rule_state.mojo; answered by
signal/rule_rows_signal.mojo. The settings are given as tensors.

  fft.fftfreq, fft.rfftfreq   f_k = k / (n d), so df / dd = -f / d; the length n is a whole number
  fft.fhtoffset               o = initial + (A - round(A)) h with h = dln, y = pi / (2 |h|), P, M = (mu + 1 +- bias) / 2 and
                              A = (log 2 - initial) / h + sign(h) T, T = (Im log Gamma(P + i y) + Im log Gamma(M + i y)) / pi. So
                              o = log 2 + |h| T - round(A) h, and with psi the digamma function, between two jumps of round(A)
                                do/dmu   = |h| / (2 pi) (Im psi(P + i y) + Im psi(M + i y))
                                do/dbias = |h| / (2 pi) (Im psi(P + i y) - Im psi(M + i y))
                                do/dh    = (o - log 2) / h - (Re psi(P + i y) + Re psi(M + i y)) / (2 h)
                              initial only chooses which of the offsets, h apart, is nearest: a choice, refused by its name

psi of a complex number z = x + i y, y > 0: by psi(1 - z) - pi cot(pi z) where x < 1/2, then six steps of psi(z) = psi(z + 1) - 1 / z, then
log z - 1 / (2 z) - 1 / (12 z^2) + 1 / (120 z^4) - 1 / (252 z^6), whose next term is below 2e-9 at |z| >= 6.5.

REFUSED in words: an offset half a step from initial, where the nearest one changes.
CARE: once per node and set of shapes; the loop is over six steps. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _formula

#: beside the numbers of signal/rule_rows_signal.mojo's designs (20410 .. 20417)
comptime FN_RULE_GRIDS = 20418


def fn_grids_find(name: String) -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    return FN_RULE_GRIDS if name == "fft.fftfreq" or name == "fft.rfftfreq" or name == "fft.fhtoffset" or name == "fftpack.fftfreq" or name == "fftpack.rfftfreq" else -1


def fn_grids_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "fft.fhtoffset":
        return String(". Its rule serves dln, mu and bias: which offset is the nearest to initial is a choice")
    if fn_grids_find(name) < 0:
        return String("")
    return String(". Its rule serves d: the length n is a whole number")


def fn_grids_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    if call.output != 0 or call.complex:
        return -1
    var known = s.hold(s.p.line(s.answer))
    if call.name == "fft.fhtoffset":
        return _offset(call, s, known)
    var d = s.arg(String("d"))
    if d < 0 or s.p.shapes[d].count() != 1 or s.wants(String("n")):
        return -1
    d = s.p.line(d)
    return s.formula(String("f*h/d"), [String("f"), String("h"), String("d")], [known, s.hold(d), d])


def _digamma(mut s: RuleStatement, x: Int, y: Int) raises -> List[Int]:
    """The real and the imaginary part of psi(x + i y), y > 0 (module note)."""
    var text = String("L=lt(x,0.5);X=where(L,1-x,x);S=y*y;")
    var real = String("0")
    var turned = String("0")
    for k in range(6):  # small-loop(the steps up)
        var at = String("(X+") + String(k) + ")"
        real += String("+") + at + "/(" + at + "*" + at + "+S)"
        turned += String("+1/(") + at + "*" + at + "+S)"
    text += String("R=") + real + ";T=" + turned + ";"
    # 1 / z = p + i q past the steps, its square a + i b, its fourth power c + i e
    text += "u=X+6;D=u*u+S;p=u/D;q=-y/D;a=p*p-q*q;b=2*p*q;c=a*a-b*b;e=2*a*b;"
    text += "V=0.5*log(D)-0.5*p-a*0.08333333333333333+c*0.008333333333333333-(a*c-b*e)*0.003968253968253968-R;"
    text += "W=3.141592653589793*(cauchy.cdf[x](y/u)-0.5)-0.5*q-b*0.08333333333333333+e*0.008333333333333333"
    text += "-(a*e+b*c)*0.003968253968253968+y*T;"
    # cot(pi z): F = 1 / cosh(2 pi y), H = tanh(2 pi y)
    text += "E=exp(-6.283185307179586*y);F=2*E/(1+E*E);H=(1-E*E)/(1+E*E);t=6.283185307179586*(x-floor(x));N=1-cos(t)*F;"
    text += "where(L,V-3.141592653589793*sin(t)*F/N,V)&where(L,3.141592653589793*H/N-W,W)"
    return _formula(s.p, text, [String("x"), String("y")], [x, y], List[String]())


def _offset(call: RuleCall, mut s: RuleStatement, known: Int) raises -> Int:
    if s.arg(String("dln")) < 0 and call.at("dln") < 0 or s.arg(String("mu")) < 0 and call.at("mu") < 0:
        return -1
    var names: List[String] = [String("dln"), String("mu"), String("bias"), String("initial")]
    var given = List[Int]()
    for k in range(4):  # small-loop(the settings)
        var one = s.number_or(call, names[k], 0.0)
        if s.p.shapes[one].count() != 1:
            return -1
        given.append(s.p.line(one))
    var none = List[String]()
    var by: List[String] = [String("h"), String("m"), String("b"), String("i"), String("o")]
    var held: List[Int] = [s.hold(given[0]), s.hold(given[1]), s.hold(given[2]), s.hold(given[3]), known]
    s.refuse(_formula(s.p, String("1-lt(abs(o-i),0.49999*abs(h))"), by, held, none)[0],
             String("the offset is half a step from initial, where the nearest one changes"))
    var parts = _formula(s.p, String("0.5*(m+1+b)&0.5*(m+1-b)&1.5707963267948966/abs(h)"), by, held, none)
    var up = _digamma(s, parts[0], parts[2])
    var down = _digamma(s, parts[1], parts[2])
    var letters: List[String] = [String("h"), String("o"), String("r"), String("R"), String("j"), String("J")]
    var values: List[Int] = [held[0], known, up[0], down[0], up[1], down[1]]
    var slopes = _formula(s.p, String("(o-0.6931471805599453)/h-0.5*(r+R)/h&0.15915494309189535*abs(h)*(j+J)")
                          + "&0.15915494309189535*abs(h)*(j-J)", letters, values, none)
    var made = known
    for k in range(3):  # small-loop(dln, mu, bias)
        if s.arg(names[k]) >= 0:
            made = s.along(made, given[k], slopes[k])
    return made
