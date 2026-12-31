# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECURSIVE FILTER DESIGNS AS FORMULAS OF THEIR FREQUENCIES AND LOSSES (lane w1246, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d), T4): each design of scipy.signal as the steps it is made of, whose derivatives are known
(autograd/function_rule_state.mojo), in the settings the call gives as tensors (autograd/rule_door.mojo RULE_T_VALUES).

  butter, cheby1, cheby2, ellip,   prototype -> change of band -> bilinear transform -> the form asked for (`_moved_band`, `_digital`,
  bessel, iirfilter                `_formed`), in Wn, rp, rs and fs
  iirdesign                        the same at the order and the natural frequencies its edges and losses choose; in wp, ws, gpass,
                                   gstop and fs. The order is a whole number, constant about the call's numbers: the design's own, asked
                                   of the function iirdesign takes it from (`_own_order`). What no shape says
                                   (which of two orders, lowpass or highpass, bandpass or bandstop) is read from the numbers, and the
                                   answer is the one of the two or four written out that they choose
  cheb1ap, cheb2ap, ellipap        the prototype, in rp, rs
  lp2lp_zpk, lp2hp_zpk, lp2bp_zpk, the change of band and the bilinear transform of roots given as real numbers or as pairs, in z, p,
  lp2bs_zpk, bilinear_zpk          k, wo, bw, fs
  zpk2sos                          the sections from the roots each holds (signal/rules_roots.mojo `moved_sections`), in z, p, k
  band_stop_obj                    the fractional order, in wp, passb, stopb, gpass, gstop
  iirnotch, iirpeak, iircomb       in w0, Q, fs (iircomb in Q: w0 and fs are tied, fs a whole multiple of w0)
  gammatone                        in freq
  buttord, cheb1ord, cheb2ord,     the natural frequencies wn at the order chosen, in the edges, the losses and fs
  ellipord
  kaiser_beta, kaiser_atten,       in a, in width, and kaiserord's beta in ripple
  kaiserord

THE PROTOTYPES, order N, over the angles th_i = pi (2 i - N + 1) / (2 N), i < N; E = 10^(rp/10) - 1, S = 10^(rs/10) - 1:
  butter   p = -cos th - i sin th
  cheby1   mu = asinh(1 / sqrt E) / N:  p = -sinh mu cos th - i cosh mu sin th
  cheby2   mu = asinh(sqrt S) / N:  p = 1 / (-sinh mu cos th - i cosh mu sin th), 1 / Im z = sin th
  ellip    by theta series. m1 = E / S, its nome q1 by the series in l = (1 - k1'^(1/2)) / (2 (1 + k1'^(1/2))); the degree equation is
           q = q1^(1/N). With Th1(v), Th4(v) the theta functions of the nome q and v = th + i y,
           p = conj(i sn), sn = (th3 / th2) Th1(v) / Th4(v), 1 / Im z = (th2 / th3) Th1(th) / Th4(th),
           y = y1 / N and sn(i y1) = i / sqrt E in the nome q1 (Newton's method on a sum of hyperbolic sines: `_ELLIPTIC_STEP`).
           No m, K or 1 - m is formed, so nothing is lost where m is next to 0 or to 1.
THE GAIN of a design is its prototype's response H(s0) at the point s0 that the transforms send to infinity: digital, s0 = 4 / wo,
wo / 4, (16 + wo^2) / (4 bw), 4 bw / (16 + wo^2) by band; analog, H(0) for a highpass and a bandstop filter and
lim H(s) s^d wo^d (bw^d) for the others. H(s0) by the logarithms of |p|^2, |s0 - p|^2 and 1 + s0^2 / |z|^2: no product of N factors, and
the same line for an order that the numbers choose (the sum over i < N of ROOTS_MOST terms).

THE STOP EDGES of iirdesign's bandstop: the pass edge of least order in the interval SciPy searches is, in closed form, where both
stop edges ask the same order, p0 p1 = s0 s1: p0* = max(p0, s0 s1 / p1), p1* = min(p1, s0 s1 / p0). (With p0 raised, the order falls while
p0 p1 < s0 s1, where the upper stop edge asks more, and rises past it.)

REFUSED IN WORDS: roots nearer than float32 tells apart, in the sections; order above ROOTS_MOST; ws and gstop where they only choose the
order (`_refuse_order_alone`); by its name, what DESIGN_SERVES does not list (kaiserord's width: the number of taps alone).
A BAND'S DOUBLE ROOT. A real pole p with |p| bw / 2 = wo gives two equal roots (butter of order 1 between 1/4 and 3/4). Each has no
derivative; b, a and the sections, which hold the two evenly, have one, and `_split` takes it from two roots a few thousandth parts beside it.
CARE: signal/rules_roots.mojo's. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GE, RULE_GT
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rule_steps import _counting
from autograd.rule_text import rule_cut, rule_row
from signal.rules_roots import (
    Pair, ROOTS_MOST, moved_polynomial, moved_sections, one_of, pair_add, pair_answer, pair_choice, pair_div,
    pair_given, pair_held, pair_join, pair_mul, pair_number, pair_of_rows, pair_part, pair_repeated, pair_scale, pair_size2,
    pair_sqrt, pair_sub, pair_times, sections_with_gain, served_beside, setting,
)
from signal.rules_signal2 import _value_text

# the types and the bands (the numbers of this module alone)
comptime _BUTTER = 0
comptime _CHEBY1 = 1
comptime _CHEBY2 = 2
comptime _ELLIP = 3
comptime _BESSEL = 4
comptime _LOW = 0
comptime _HIGH = 1
comptime _PASS = 2
comptime _STOP = 3

#: 10^(x / 10) is exp of this times x
comptime _TENTH = "0.23025850929940457"
#: terms of the theta series: q^(n^2)
comptime _TERMS = 9

comptime DESIGN_NAMES: StaticString = """
signal.butter,signal.cheby1,signal.cheby2,signal.ellip,signal.bessel,signal.iirfilter,signal.iirdesign
signal.cheb1ap,signal.cheb2ap,signal.ellipap
signal.bilinear_zpk,signal.lp2lp_zpk,signal.lp2hp_zpk,signal.lp2bp_zpk,signal.lp2bs_zpk,signal.zpk2sos
signal.band_stop_obj,signal.iirnotch,signal.iirpeak,signal.iircomb,signal.gammatone,signal.kaiser_beta,signal.kaiser_atten
signal.buttord,signal.cheb1ord,signal.cheb2ord,signal.ellipord,signal.kaiserord
"""

#: what a refusal says each serves (tools/ops/rule_readers.py reads the arguments from it)
comptime DESIGN_SERVES: StaticString = """
signal.butter|Wn and fs
signal.cheby1|rp, Wn and fs
signal.cheby2|rs, Wn and fs
signal.ellip|rp, rs, Wn and fs
signal.bessel|Wn and fs
signal.iirfilter|Wn, rp, rs and fs
signal.iirdesign|wp, ws, gpass, gstop and fs
signal.cheb1ap|rp
signal.cheb2ap|rs
signal.ellipap|rp and rs
signal.bilinear_zpk|z, p, k and fs
signal.lp2lp_zpk|z, p, k and wo
signal.lp2hp_zpk|z, p, k and wo
signal.lp2bp_zpk|z, p, k, wo and bw
signal.lp2bs_zpk|z, p, k, wo and bw
signal.zpk2sos|z, p and k
signal.band_stop_obj|wp, passb, stopb, gpass and gstop
signal.iirnotch|w0, Q and fs
signal.iirpeak|w0, Q and fs
signal.iircomb|Q
signal.gammatone|freq
signal.kaiser_beta|a
signal.kaiser_atten|width
signal.buttord|wp, ws, gpass and fs, for wn
signal.cheb1ord|wp, ws and fs, for wn
signal.cheb2ord|wp, ws, gpass, gstop and fs, for wn
signal.ellipord|wp, ws and fs, for wn
signal.kaiserord|ripple, for beta
"""


#: the rule's number in the family's table (signal/rule_rows_signal.mojo)
comptime FN_RULE_DESIGNS = 20410


def fn_designs_find(name: String) raises -> Int:
    """The rule of the design `name`, -1 for a function without one here. Once per function node per session."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(DESIGN_NAMES, name, row) < 0:
        return -1
    return FN_RULE_DESIGNS


def fn_designs_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(DESIGN_SERVES, name, row) < 0:
        return String("")
    return String(". Its rule serves ") + rule_cut(row, ord("|"))[1]


def fn_designs_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The order beside the natural frequencies: a whole number."""
    if call.name.endswith("ord") and call.name != "signal.kaiserord" and call.output == 1:
        outputs.append(STATED_WHOLE)
        dims.append(List[Int]())


comptime _EDGE_WORDS = "ws only chooses the order of a filter that is no bandstop one, a whole number: give ws without a gradient"
comptime _LOSS_WORDS = "gstop only chooses the order of this type of filter, a whole number: give gstop without a gradient"
comptime _NEAR_WORDS = "two roots of the filter are nearer than float32 tells apart, so which section holds which is not known"


struct _Points(Copyable, Movable):
    """A prototype's N poles, and 1 / Im of its N zeros (0: that one is not there), -1 for a type without zeros."""
    var n: Int
    var re: Int
    var im: Int
    var over: Int

    def __init__(out self, n: Int, re: Int, im: Int, over: Int):
        self.n = n
        self.re = re
        self.im = im
        self.over = over


struct _Design(Copyable, Movable):
    var z: Pair
    var p: Pair
    var k: Int

    def __init__(out self, var z: Pair, var p: Pair, k: Int):
        self.z = z^
        self.p = p^
        self.k = k


# ================================================================================================ the words of a call
def _band_of(call: RuleCall, default: String) -> Int:
    var word = call.text("btype", default).lower()
    if one_of(word, String(" band bandpass pass bp ")):
        return _PASS
    if one_of(word, String(" bs bandstop bands stop ")):
        return _STOP
    return _HIGH if one_of(word, String(" high highpass h hp ")) else _LOW


def _type_of(word_in: String) -> Int:
    var word = word_in.lower()
    if one_of(word, String(" butter butterworth ")):
        return _BUTTER
    if one_of(word, String(" cheby1 chebyshev1 chebyshevi ")):
        return _CHEBY1
    if one_of(word, String(" cheby2 chebyshev2 chebyshevii ")):
        return _CHEBY2
    return _ELLIP if one_of(word, String(" ellip elliptic cauer ")) else _BESSEL


def _norm_of(call: RuleCall) -> String:
    if call.name == "signal.iirfilter":
        var word = call.text("ftype", String("bessel")).lower()
        if word == "bessel_delay":
            return String("delay")
        return String("mag") if word == "bessel_mag" else String("phase")
    return call.text("norm", String("phase"))


# ================================================================================================ the prototypes
def _loss(mut s: RuleStatement, decibels: Int) raises -> Int:
    """10^(x / 10) - 1."""
    return s.formula(String("expm1(") + _TENTH + "*x)", [String("x")], [decibels])


def _angles(mut s: RuleStatement, index: Int, order: Int) raises -> Int:
    """th of each index (module note); `order` one value."""
    return s.formula(String("1.5707963267948966*(2*i-n+1)/n"), [String("i"), String("n")], [index, order])


def _elliptic_nome(mut s: RuleStatement, e: Int, t: Int) raises -> Int:
    """log q1 of m1 = E / S."""
    return s.formula(String("M=e/t;K=sqrt(1-M);R=1+sqrt(K);L=0.5*M/((1+K)*R*R);P=L*L*L*L;log(L)+log1p(P*(2+P*(15+150*P)))"),
                     [String("e"), String("t")], [e, t])


#: one step of Newton's method on sn(i y) = i r in the nome q (module note): with X = exp(y), the odd hyperbolic sines of Th1, their
#: derivative D, the even cosines B of Th4 and theirs C
comptime _ELLIPTIC_STEP = ("X=exp(y);V=1/X;Y=X*X;U=V*V;F=q*q;G=F*F*F;"
    + "A=0.5*(X-V)-0.5*F*(X*Y-V*U)+0.5*G*(X*Y*Y-V*U*U);D=0.5*(X+V)-1.5*F*(X*Y+V*U)+2.5*G*(X*Y*Y+V*U*U);"
    + "B=1-q*(Y+U)+F*F*(Y*Y+U*U);C=4*F*F*(Y*Y-U*U)-2*q*(Y-U);"
    + "T=(1+2*q+2*F*F)/(1+F+G);S=T*A/B;y-(S-r)/(S*(D/A-C/B))")


def _elliptic(mut s: RuleStatement, angles: Int, m: Int, order: Int, e: Int, t: Int) raises -> _Points:
    """The elliptic prototype at the angles (m,)."""
    var log_q1 = _elliptic_nome(s, e, t)
    var q1 = s.exp(log_q1)
    var ratio = s.formula(String("1/sqrt(e)"), [String("e")], [e])
    var names: List[String] = [String("y"), String("q"), String("r")]
    var y = s.hold(s.formula(String("asinh(r)"), [String("r")], [ratio]))
    for _ in range(4):  # small-loop(Newton's steps: from above, on a convex function)
        y = s.hold(s.formula(String(_ELLIPTIC_STEP), names, [y, s.hold(q1), s.hold(ratio)]))
    # (the last step from the root itself: what it moves with is what the root does)
    y = s.formula(String(_ELLIPTIC_STEP), names, [y, q1, ratio])
    y = s.p.div(y, order)
    var log_q = s.p.div(log_q1, order)
    var terms = _counting(s.p, _TERMS)
    var row = s.p.reshape(terms, [1, _TERMS])
    var column = s.p.reshape(angles, [m, 1])
    var odd = s.formula(String("(2*n+1)*v"), [String("n"), String("v")], [row, column])
    var even = s.formula(String("2*n*v"), [String("n"), String("v")], [row, column])
    var sin_odd = s.sin(odd)
    var cos_odd = s.cos(odd)
    var sin_even = s.sin(even)
    var cos_even = s.cos(even)
    var by: List[String] = [String("n"), String("l"), String("y")]
    var numbers: List[Int] = [terms, log_q, y]
    var sign = String("G=1-2*(n-2*floor(0.5*n));")
    var on_odd = String("A=l*n*(n+1);C=(2*n+1)*y;")
    var on_even = String("A=l*n*n;C=2*n*y;W=where(eq(n,0),0.5,1);")
    var shape: List[Int] = [_TERMS, 1]
    var odd_cosh = s.p.reshape(s.formula(sign + on_odd + "0.5*G*(exp(A+C)+exp(A-C))", by, numbers), shape)
    var odd_sinh = s.p.reshape(s.formula(sign + on_odd + "0.5*G*(exp(A+C)-exp(A-C))", by, numbers), shape)
    var even_cosh = s.p.reshape(s.formula(sign + on_even + "W*G*(exp(A+C)+exp(A-C))", by, numbers), shape)
    var even_sinh = s.p.reshape(s.formula(sign + on_even + "W*G*(exp(A-C)-exp(A+C))", by, numbers), shape)
    var odd_still = s.p.reshape(s.formula(sign + "G*exp(l*n*(n+1))", by, numbers), shape)
    var even_still = s.p.reshape(s.formula(sign + "where(eq(n,0),1,2)*G*exp(l*n*n)", by, numbers), shape)
    # Th1(v) and Th4(v), Th1(v) without 2 q^(1/4), which th2 holds too
    var above = Pair(m, s.p.line(s.p.matmul(sin_odd, odd_cosh)), s.p.line(s.p.matmul(cos_odd, odd_sinh)))
    var below = Pair(m, s.p.line(s.p.matmul(cos_even, even_cosh)), s.p.line(s.p.matmul(sin_even, even_sinh)))
    var th2 = s.total(s.formula(String("exp(l*n*(n+1))"), by, numbers))
    var th3 = s.total(s.formula(String("where(eq(n,0),1,2)*exp(l*n*n)"), by, numbers))
    var sn = pair_times(s, pair_div(s, above, below), s.p.div(th3, th2))
    var re = s.p.scale(sn.im, Float32(-1))
    var im = s.p.scale(sn.re, Float32(-1))
    var first = s.p.line(s.p.matmul(sin_odd, odd_still))
    var fourth = s.p.line(s.p.matmul(cos_even, even_still))
    var over_names: List[String] = [String("a"), String("b"), String("c"), String("d"), String("l")]
    var over = s.formula(String("4*exp(0.5*l)*c*a/(d*b)"), over_names, [first, fourth, th2, th3, log_q])
    return _Points(m, re, im, over)


def _points(mut s: RuleStatement, kind: Int, index: Int, m: Int, order: Int, e: Int, t: Int) raises -> _Points:
    """The prototype of a type at the indices `index` (m,); order one value, E and S (-1 where the type has none)."""
    var angles = s.hold(_angles(s, index, order))
    if kind == _ELLIP:
        return _elliptic(s, angles, m, order, e, t)
    var c = s.p.scale(s.cos(angles), Float32(-1))
    var d = s.p.scale(s.sin(angles), Float32(-1))
    if kind == _BUTTER:
        return _Points(m, c, d, -1)
    var mu = s.formula(String("asinh(1/sqrt(e))/n"), [String("e"), String("n")], [e, order]) if kind == _CHEBY1 else s.formula(
        String("asinh(sqrt(e))/n"), [String("e"), String("n")], [t, order])
    var re = s.p.mul(c, s.formula(String("0.5*(expm1(u)-expm1(-u))"), [String("u")], [mu]))
    var im = s.p.mul(d, s.formula(String("0.5*(exp(u)+exp(-u))"), [String("u")], [mu]))
    if kind == _CHEBY1:
        return _Points(m, re, im, -1)
    var turned = pair_div(s, pair_number(s, 1.0, 0.0), Pair(m, re, im))
    return _Points(m, turned.re, turned.im, s.p.scale(d, Float32(-1)))


def _indices(mut s: RuleStatement, kind: Int, n: Int) raises -> Int:
    """0 .. n - 1 in the order the design lists its roots: rising; the elliptic one's rising angles from 0 up, then their negatives."""
    var all = _counting(s.p, n)
    if kind != _ELLIP or n == 1:
        return all
    var start = n // 2  # (the least angle that is not below 0)
    var first = s.p.narrow(all, 0, start, n - start)
    return s.p.join([first, s.p.flip(s.p.narrow(all, 0, 0, start), [0])], 0)


def _zeros_of(mut s: RuleStatement, kind: Int, points: _Points) raises -> Pair:
    """A prototype's zeros on the imaginary axis, in the design's order: every point's but the one at the angle 0."""
    var n = points.n
    if points.over < 0 or n < 2:
        return Pair(0, -1, -1)
    var over = points.over
    if n % 2 == 1:
        var at = 0 if kind == _ELLIP else n // 2
        if at == 0:
            over = s.p.narrow(over, 0, 1, n - 1)
        else:
            over = s.p.join([s.p.narrow(over, 0, 0, at), s.p.narrow(over, 0, at + 1, n - 1 - at)], 0)
    var m = n - n % 2
    var im = s.p.reciprocal(over)
    return Pair(m, s.p.full([m], Float32(0)), im)


# ================================================================================================ the gain
def _log_at_zero(mut s: RuleStatement, kind: Int, order: Int, e: Int) raises -> Int:
    """log of a prototype's gain at 0: 1, but for an even order with a ripple in the passband."""
    if kind != _CHEBY1 and kind != _ELLIP:
        return s.constant(0.0)
    return s.formula(String("where(gt(n-2*floor(0.5*n),0.5),0,-0.5*log1p(e))"), [String("n"), String("e")], [order, e])


def _log_gain(mut s: RuleStatement, kind: Int, points: _Points, index: Int, order: Int, e: Int, at: Int) raises -> Int:
    """log H at the real point `at` (one value; -1: the limit of H(s) s^d there past every root), over the indices below `order`."""
    var over = points.over
    if over < 0:
        over = s.p.full([points.n], Float32(0))
    var names: List[String] = [String("i"), String("n"), String("x"), String("y"), String("o")]
    var args: List[Int] = [s.hold(index), order, points.re, points.im, over]
    var part: Int
    if at < 0:
        part = s.formula(String("Z=eq(o,0);where(lt(i,n),0.5*(log(x*x+y*y)+where(Z,0,log(o*o))),0)"), names, args)
    else:
        names.append(String("s"))
        args.append(at)
        part = s.formula(String("where(lt(i,n),0.5*(log((x*x+y*y)/((s-x)*(s-x)+y*y))+log1p(s*s*o*o)),0)"), names, args)
    return s.p.add(_log_at_zero(s, kind, order, e), s.total(part))


def _gain_of(mut s: RuleStatement, kind: Int, points: _Points, index: Int, order: Int, e: Int, band: Int, wo: Int, bw: Int,
             analog: Bool) raises -> Int:
    """The gain of the design (module note THE GAIN)."""
    if not analog:
        var at: Int
        if band == _LOW:
            at = s.formula(String("4/w"), [String("w")], [wo])
        elif band == _HIGH:
            at = s.formula(String("w/4"), [String("w")], [wo])
        elif band == _PASS:
            at = s.formula(String("(16+w*w)/(4*b)"), [String("w"), String("b")], [wo, bw])
        else:
            at = s.formula(String("4*b/(16+w*w)"), [String("w"), String("b")], [wo, bw])
        return s.exp(_log_gain(s, kind, points, index, order, e, at))
    if band == _HIGH or band == _STOP:
        return s.exp(_log_at_zero(s, kind, order, e))
    var degree = order
    if kind == _CHEBY2 or kind == _ELLIP:
        degree = s.formula(String("n-2*floor(0.5*n)"), [String("n")], [order])
    var most = _log_gain(s, kind, points, index, order, e, -1)
    return s.formula(String("exp(g+d*log(w))"), [String("g"), String("d"), String("w")], [most, degree, wo if band == _LOW else bw])


# ================================================================================================ the change of band
def _split(mut s: RuleStatement, r: Pair, wo: Int, known: Pair) raises -> Pair:
    """r + sqrt(r^2 - wo^2) of each r, then r - sqrt(..), as the function lists them. `known` (held; n 0: none): the 2 n answers, whose
    first n say on which side of r each root was taken (a real r with |r| < wo has two of the same real part); n 0 also says that the
    answer holds each pair evenly (module note A BAND'S DOUBLE ROOT). The smaller of two far apart is wo^2 over the other."""
    var square = s.p.mul(wo, wo)
    var inside = Pair(r.n, s.p.sub(s.p.sub(s.p.mul(r.re, r.re), s.p.mul(r.im, r.im)), square),
                      s.p.scale(s.p.mul(r.re, r.im), Float32(2)))
    if known.n == 0:
        # (the answer holds each pair evenly, so what it moves by is that of any two roots near them: r +- d for the double root r is
        # off by d^2 / r^2 = 1e-5, where 1 / d of a d that is only rounding, or 0, is no slope)
        var names: List[String] = [String("a"), String("b"), String("q")]
        var held = pair_held(s, inside)
        var args: List[Int] = [held.re, held.im, s.hold(square)]
        var lift = s.hold(s.formula(String("where(le(sqrt(a*a+b*b),1e-5*q),1e-5*q-a,0)"), names, args))
        var level = s.hold(s.formula(String("where(le(sqrt(a*a+b*b),1e-5*q),-b,0)"), names, args))
        inside = Pair(r.n, s.p.add(inside.re, lift), s.p.add(inside.im, level))
    var root = pair_sqrt(s, inside)
    var up = pair_add(s, r, root)
    var down = pair_sub(s, r, root)
    if known.n > 0:
        var first = pair_part(s, known, 0, r.n)
        var near = s.hold(pair_size2(s, pair_sub(s, first, pair_held(s, up))))
        var far = s.hold(pair_size2(s, pair_sub(s, first, pair_held(s, down))))
        var other = s.p.compare(RULE_GT, near, far)
        var turned = pair_choice(s, other, down, up)
        down = pair_choice(s, other, up, down)
        up = turned^
    var up_size = s.hold(pair_size2(s, up))
    var down_size = s.hold(pair_size2(s, down))
    var whole = Pair(1, square, s.constant(0.0))
    var less = s.p.compare(RULE_GT, up_size, s.p.scale(down_size, Float32(4)))
    var more = s.p.compare(RULE_GT, down_size, s.p.scale(up_size, Float32(4)))
    var low = pair_choice(s, less, pair_div(s, whole, up), down)
    var high = pair_choice(s, more, pair_div(s, whole, down), up)
    return pair_join(s, high, low)


def _constant_roots(mut s: RuleStatement, n: Int, re: Float64) raises -> Pair:
    return pair_repeated(s, pair_number(s, re, 0.0), n)


def _on_axis(mut s: RuleStatement, n: Int, wo: Int, sign: Float64) raises -> Pair:
    """n roots at i wo, or at -i wo."""
    if n == 0:
        return Pair(0, -1, -1)
    var one = Pair(1, s.constant(0.0), s.p.scale(wo, Float32(sign)))
    return pair_repeated(s, one, n)


def _moved_band(mut s: RuleStatement, z: Pair, p: Pair, band: Int, wo: Int, bw: Int, known_z: Pair, known_p: Pair,
                mut new_z: Pair, mut new_p: Pair) raises:
    """The roots of a prototype after its change of band (scipy's lp2lp_zpk, lp2hp_zpk, lp2bp_zpk, lp2bs_zpk)."""
    var degree = p.n - z.n
    var turn = Pair(1, wo, s.constant(0.0))
    var half = turn.copy()
    if band >= _PASS:
        half = Pair(1, s.p.scale(bw, Float32(0.5)), s.constant(0.0))
    if band == _LOW:
        new_p = pair_times(s, p, wo)
        new_z = pair_times(s, z, wo) if z.n > 0 else z.copy()
    elif band == _HIGH:
        new_p = pair_div(s, turn, p)
        var made = pair_div(s, turn, z) if z.n > 0 else z.copy()
        new_z = pair_join(s, made, _constant_roots(s, degree, 0.0))
    elif band == _PASS:
        new_p = _split(s, pair_times(s, p, half.re), wo, known_p)
        var made = _split(s, pair_times(s, z, half.re), wo, known_z) if z.n > 0 else z.copy()
        new_z = pair_join(s, made, _constant_roots(s, degree, 0.0))
    else:
        new_p = _split(s, pair_div(s, half, p), wo, known_p)
        var made = _split(s, pair_div(s, half, z), wo, known_z) if z.n > 0 else z.copy()
        made = pair_join(s, made, _on_axis(s, degree, wo, 1.0))
        new_z = pair_join(s, made, _on_axis(s, degree, wo, -1.0))


def _digital(mut s: RuleStatement, a: Pair, twice: Int, more: Int) raises -> Pair:
    """(2 fs + a) / (2 fs - a), then `more` roots at -1."""
    if a.n == 0:
        return _constant_roots(s, more, -1.0)
    var whole = Pair(1, twice, s.constant(0.0))
    var made = pair_div(s, pair_add(s, whole, a), pair_sub(s, whole, a))
    return pair_join(s, made, _constant_roots(s, more, -1.0))


def _undigital(mut s: RuleStatement, d: Pair) raises -> Pair:
    """The analog roots at 2 fs = 4 whose bilinear transforms are d."""
    var one = pair_number(s, 1.0, 0.0)
    return pair_scale(s, pair_div(s, pair_sub(s, d, one), pair_add(s, d, one)), 4.0)


def _iir(mut s: RuleStatement, call: RuleCall, kind: Int, n: Int, e: Int, t: Int, band: Int, wo: Int, bw: Int, analog: Bool,
         word: String) raises -> _Design:
    """The design of order n >= 1 whose band is at wo (bw wide) rad/s, the frequencies of a digital one prewarped to 4 tan."""
    var index = _indices(s, kind, n)
    var order = s.constant(Float64(n))
    var points: _Points
    if kind == _BESSEL:
        # (its poles are numbers of n alone: those of the highpass filter at 1 are their reciprocals)
        var members = (String("\"N\": ") + String(n) + ", \"Wn\": 1.0, \"btype\": \"high\", \"analog\": true, \"output\": \"zpk\", "
                       + "\"norm\": \"" + _norm_of(call) + "\"")
        var called = s.p.call(String("signal.bessel"), List[Int](), members, [n, 2])
        var turned = pair_of_rows(s, s.p.output(called, 3, [n, 2]), n)
        var poles = pair_held(s, pair_div(s, pair_number(s, 1.0, 0.0), turned))
        points = _Points(n, poles.re, poles.im, -1)
    else:
        points = _points(s, kind, index, n, order, e, t)
    var z = _zeros_of(s, kind, points)
    var p = Pair(n, points.re, points.im)
    var k = _gain_of(s, kind, points, index, order, e, band, wo, bw, analog)
    # the answer's own roots, analog ones, for the side each square root was taken on
    var none = Pair(0, -1, -1)
    var known_z = none.copy()
    var known_p = none.copy()
    if band >= _PASS and call.complex and ((word == "p") or (word == "z" and z.n > 0)):
        var count = call.out_shape.count() // 2
        var used = 2 * (n if word == "p" else z.n)
        if used <= count:
            var given = pair_part(s, pair_of_rows(s, s.hold(s.answer), count), 0, used)
            if not analog:
                given = _undigital(s, given)
            given = pair_held(s, given)
            if word == "p":
                known_p = given^
            else:
                known_z = given^
    var new_z = none.copy()
    var new_p = none.copy()
    _moved_band(s, z, p, band, wo, bw, known_z, known_p, new_z, new_p)
    if not analog:
        var four = s.constant(4.0)
        var more = new_p.n - new_z.n
        new_z = _digital(s, new_z, four, more)
        new_p = _digital(s, new_p, four, 0)
    return _Design(new_z^, new_p^, k)


# ================================================================================================ the forms
def _formed(call: RuleCall, mut s: RuleStatement, d: _Design, word: String, analog: Bool) raises -> Int:
    """The part `word` (b, a, z, p, k, sos) of the answer that the design d has; -1 where the answer's shape is not its."""
    if word == "k":
        return d.k
    if word == "z" or word == "p":
        return pair_answer(s, call, d.z.copy() if word == "z" else d.p.copy())
    if word == "b" or word == "a":
        var roots = d.z.copy() if word == "b" else d.p.copy()
        if call.out_shape.count() != roots.n + 1:
            return -1
        return moved_polynomial(s, s.answer, roots, d.k if word == "b" else -1)
    var pairing = String("minimal") if analog else String("nearest")
    return _sections(call, s, d.z, d.p, d.k, pairing)


def _sections(call: RuleCall, mut s: RuleStatement, z: Pair, p: Pair, k: Int, pairing: String) raises -> Int:
    """The sections of zpk2sos from the roots, the gain in the first one's numerator."""
    if s.p.rank(s.answer) != 2 or s.p.dim(s.answer, 1) != 6:
        return -1
    var sections = s.p.dim(s.answer, 0)
    var room = 0  # ('minimal' adds no root; the others lay the shorter list out with zeros at 0, 'nearest' to an even count)
    if pairing == "nearest":
        room = 2 * sections
    elif pairing == "keep_odd":
        room = max(z.n, p.n)
    var tops = s.p.narrow(s.answer, 1, 0, 3)
    var unders = s.p.narrow(s.answer, 1, 3, 3)
    var above = moved_sections(s, tops, sections, z, max(room - z.n, 0), String(_NEAR_WORDS))
    above = sections_with_gain(s, above, tops, sections, k)
    var below = moved_sections(s, unders, sections, p, max(room - p.n, 0), String(_NEAR_WORDS))
    return s.p.join([above, below], 1)


# ================================================================================================ the statements
def fn_designs_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    if name.startswith("lp2") or name == "bilinear_zpk":
        return _changed(call, s, name)
    if name == "zpk2sos":
        var z = pair_given(s, call, String("z"))
        var p = pair_given(s, call, String("p"))
        var k = setting(s, call, String("k"), 1.0)
        if z.n < 0 or p.n < 0 or max(z.n, p.n) > ROOTS_MOST or s.p.dim(k, 0) != 1:
            return -1
        var pairing = call.text("pairing", String("minimal") if call.truth("analog", False) else String("nearest"))
        var made = _sections(call, s, z, p, k, pairing)
        return -1 if made < 0 else served_beside(s, made, DESIGN_SERVES, call.name)
    var made = -1
    if name == "iirnotch" or name == "iirpeak":
        made = _notch(call, s, name == "iirpeak")
    elif name == "iircomb":
        made = _comb(call, s)
    elif name == "gammatone":
        made = _gammatone(call, s)
    elif name == "band_stop_obj":
        made = _stop_order(call, s)
    elif name.endswith("ord") and name != "kaiserord":
        made = _chosen_frequencies(call, s, name)
    elif name == "kaiser_beta" or name == "kaiserord":
        # (kaiserord's beta is that of its ripple's size; its number of taps is whole)
        var decibels = setting(s, call, String("a") if name == "kaiser_beta" else String("ripple"), 0.0)
        if name == "kaiserord":
            if call.output != 1:
                return -1
            decibels = s.p.abs(decibels)
        made = s.formula(String("where(gt(a,50),0.1102*(a-8.7),where(gt(a,21),0.5842*pow(where(gt(a,21),a-21,1),0.4)+0.07886*(a-21),0))"),
                         [String("a")], [decibels])
    elif name == "kaiser_atten":
        var by = 2.285 * 3.141592653589793 * Float64(call.whole("numtaps", 1) - 1)
        var width = setting(s, call, String("width"), 0.0)
        made = s.p.add(s.p.scale(width, Float32(by)), s.constant(7.95))
    elif name == "iirdesign":
        made = _by_losses(call, s)
    else:
        made = _by_order(call, s, name)
    return -1 if made < 0 else served_beside(s, made, DESIGN_SERVES, call.name)


def _output_word(call: RuleCall, names: String) -> String:
    """The word at the answer's number in `names`, a list with commas; "" past it."""
    var parts = names.split(",")
    return String(parts[call.output]) if call.output < len(parts) else String("")


def _warped(mut s: RuleStatement, call: RuleCall, w: Int, analog: Bool, by: Float64) raises -> Int:
    """The frequencies w in rad/s of the prototype: themselves, or by tan(pi w / fs) (fs 2 where none is given)."""
    if analog:
        return w
    var rate = setting(s, call, String("fs"), 2.0)
    return s.formula(String("A=3.141592653589793*w/f;b*sin(A)/cos(A)"), [String("w"), String("f"), String("b")],
                     [w, rate, s.constant(by)])


def _band_numbers(mut s: RuleStatement, w: Int, mut wo: Int, mut bw: Int) raises:
    """The center and the width of the band between the two values of w."""
    var names: List[String] = [String("a"), String("b")]
    var edges: List[Int] = [s.p.narrow(w, 0, 0, 1), s.p.narrow(w, 0, 1, 1)]
    wo = s.formula(String("sqrt(a*b)"), names, edges)
    bw = s.formula(String("b-a"), names, edges)


def _by_order(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """The designs of a given order, and the prototypes."""
    var n = call.whole("N", 0)
    if n < 0 or n > ROOTS_MOST:
        return -1
    var alone = name.endswith("ap")
    var kind: Int
    if name == "iirfilter":
        kind = _type_of(call.text("ftype", String("butter")))
    elif alone:
        kind = _CHEBY1 if name == "cheb1ap" else (_CHEBY2 if name == "cheb2ap" else _ELLIP)
    else:
        kind = _type_of(name)
    var word = _output_word(call, String("z,p,k") if alone else String("b,a,z,p,k,sos"))
    var e = -1
    var t = -1
    if kind == _CHEBY1 or kind == _ELLIP:
        e = _loss(s, setting(s, call, String("rp"), 0.0))
    if kind == _CHEBY2 or kind == _ELLIP:
        t = _loss(s, setting(s, call, String("rs"), 0.0))
    var analog = alone or call.truth("analog", False)
    if n == 0:  # (no root: the gain at 0 of an even order)
        var gain = s.exp(_log_at_zero(s, kind, s.constant(0.0), e))
        var none = Pair(0, -1, -1)
        return _formed(call, s, _Design(none.copy(), none.copy(), gain), word, analog)
    var wo = s.constant(1.0)
    var bw = -1
    var band = _LOW
    if not alone:
        band = _band_of(call, String("band") if name == "iirfilter" else String("low"))
        var w = setting(s, call, String("Wn"), 1.0)
        if s.p.dim(w, 0) != (2 if band >= _PASS else 1):
            return -1
        var edges = _warped(s, call, w, analog, 4.0)
        if band >= _PASS:
            _band_numbers(s, edges, wo, bw)
        else:
            wo = edges
    return _formed(call, s, _iir(s, call, kind, n, e, t, band, wo, bw, analog, word), word, analog)


# ================================================================================================ iirdesign
def _real_order(mut s: RuleStatement, kind: Int, nat: Int, e: Int, t: Int) raises -> Int:
    """The order, before it is rounded up, whose stopband begins at the prototype's frequency nat."""
    var names: List[String] = [String("v"), String("e"), String("t")]
    var args: List[Int] = [nat, e, t]
    if kind == _BUTTER:
        return s.formula(String("0.5*log(t/e)/log(v)"), names, args)
    if kind == _ELLIP:
        return s.formula(String("M=1/(v*v);L=e/t;ellipk(M)*ellipkm1(L)/(ellipkm1(M)*ellipk(L))"), names, args)
    return s.formula(String("P=sqrt(t/e)-1;Q=v-1;log1p(P+sqrt(P*(P+2)))/log1p(Q+sqrt(Q*(Q+2)))"), names, args)


#: the lesser of what the two stop edges s, t ask with the pass edges p, q
comptime _STOP_NAT = "A=abs(s*(p-q)/(s*s-p*q));B=abs(t*(p-q)/(t*t-p*q));where(lt(B,A),B,A)"


def _stop_order(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var wp = setting(s, call, String("wp"), 0.0)
    var passb = setting(s, call, String("passb"), 0.0)
    var stopb = setting(s, call, String("stopb"), 0.0)
    if s.p.dim(passb, 0) != 2 or s.p.dim(stopb, 0) != 2:
        return -1
    var lower = call.whole("ind", 0) == 0
    var word = call.text("type", String("butter"))
    var kind = _BUTTER if word == "butter" else (_ELLIP if word == "ellip" else _CHEBY1)
    var args: List[Int] = [wp if lower else s.p.narrow(passb, 0, 0, 1), s.p.narrow(passb, 0, 1, 1) if lower else wp,
                           s.p.narrow(stopb, 0, 0, 1), s.p.narrow(stopb, 0, 1, 1)]
    var nat = s.formula(String(_STOP_NAT), [String("p"), String("q"), String("s"), String("t")], args)
    var e = _loss(s, setting(s, call, String("gpass"), 0.0))
    var t = _loss(s, setting(s, call, String("gstop"), 0.0))
    return _real_order(s, kind, nat, e, t)


def _by_losses(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """iirdesign (module note)."""
    var kind = _type_of(call.text("ftype", String("ellip")))
    var wp = setting(s, call, String("wp"), 0.5)
    var ws = setting(s, call, String("ws"), 0.5)
    var two = s.p.dim(wp, 0) == 2
    if s.p.dim(wp, 0) != s.p.dim(ws, 0) or s.p.dim(wp, 0) > 2 or kind == _BESSEL:
        return -1
    var analog = call.truth("analog", False)
    var word = _output_word(call, String("b,a,z,p,k,sos"))
    var e = _loss(s, setting(s, call, String("gpass"), 0.0))
    var t = _loss(s, setting(s, call, String("gstop"), 0.0))
    var p = _warped(s, call, wp, analog, 1.0)
    var q = _warped(s, call, ws, analog, 1.0)
    # the band the edges say: known where neither is a tensor, else both are written out and the numbers choose
    var above = s.hold(s.p.compare(RULE_GE, s.p.narrow(wp, 0, 0, 1), s.p.narrow(ws, 0, 0, 1)))
    _refuse_order_alone(s, kind, two, above)
    var order = _own_order(call, s, kind, wp, ws)
    var made = -1
    for side in range(2):  # small-loop(lowpass or bandstop, then highpass or bandpass)
        var band = (_PASS if side == 1 else _STOP) if two else (_HIGH if side == 1 else _LOW)
        var one = _of_band(call, s, kind, band, p, q, e, t, analog, word, above, side == 1, order)
        if one < 0:
            return -1
        made = one if made < 0 else s.p.pick(s.p.reshape(above, List[Int](length=s.p.rank(one), fill=1)), one, made)
    return made


def _refuse_order_alone(mut s: RuleStatement, kind: Int, two: Bool, above: Int) raises:
    """No gradient in what only chooses the order, a whole number: the stop edges of every filter but a bandstop one (whose pass edges
    they move), and the stopband's loss of a Butterworth filter or of a Chebyshev one of type I. A 0 there would say that they do
    nothing. `above`: the pass edge is not below the stop edge (of two: a bandpass filter)."""
    if s.side == 0:
        return
    if s.wants(String("ws")):
        s.refuse(above if two else s.constant(1.0), String(_EDGE_WORDS))
    if s.wants(String("gstop")) and (kind == _BUTTER or kind == _CHEBY1):
        s.refuse(s.constant(1.0), String(_LOSS_WORDS))


def _own_order(call: RuleCall, mut s: RuleStatement, kind: Int, wp: Int, ws: Int) raises -> Int:
    """The order of the design, one held value: buttord's, cheb1ord's, cheb2ord's or ellipord's own at the call's numbers, the function
    iirdesign takes it from, in float64 as there. (The order written again in float32 differs from it where the losses are met with no
    room.)"""
    var name = String("buttord") if kind == _BUTTER else (String("cheb1ord") if kind == _CHEBY1 else (
        String("cheb2ord") if kind == _CHEBY2 else String("ellipord")))
    var words: List[String] = [String("wp"), String("ws"), String("gpass"), String("gstop"), String("fs")]
    var args = List[Int]()
    var members = String("\"analog\": ") + (String("true") if call.truth("analog", False) else String("false"))
    for k in range(len(words)):  # small-loop(the five settings)
        if s.arg(words[k]) < 0:  # (a number of the call, in its own float64)
            if call.at(words[k]) >= 0:
                members += String(", \"") + words[k] + "\": " + _value_text(call, words[k], String("null"))
            continue
        var one = s.hold(wp if k == 0 else (ws if k == 1 else setting(s, call, words[k], 0.0)))
        # (a number, or a band's two)
        args.append(s.p.reshape(one, List[Int]()) if s.p.dim(one, 0) == 1 else one)
        members += String(", \"") + words[k] + "\": {\"@value\": " + String(len(args) - 1) + "}"
    var called = s.p.call(String("signal.") + name, args, members, List[Int]())
    return s.hold(s.p.reshape(s.p.values(s.p.output(called, 0, List[Int]()), True), [1]))


def _of_band(call: RuleCall, mut s: RuleStatement, kind: Int, band: Int, p_in: Int, q: Int, e: Int, t: Int, analog: Bool,
             word: String, above: Int, high: Bool, order: Int) raises -> Int:
    """The answer's part `word` of the design with this band, at the order `order` and the natural frequencies its edges choose."""
    var p = _stop_edges(s, p_in, q) if band == _STOP else p_in
    # the orders that an answer of this shape can have: one, or two that follow each other; none: the sums over the order
    var count = call.out_shape.count()
    var double = band >= _PASS
    var zeros_even = kind == _CHEBY2 or kind == _ELLIP  # (such a prototype has one zero less at an odd order)
    var low = -1
    var many = 1
    if word == "a" or word == "p":
        var poles = count - 1 if word == "a" else count // 2
        if double and poles % 2 == 1:
            return -1
        low = poles // 2 if double else poles
    elif word == "sos":
        low = s.p.dim(s.answer, 0)
        if not double:
            low = 2 * low - 1
            many = 2
    elif word == "b" or word == "z":
        var zeros = count - 1 if word == "b" else count // 2
        if not analog or band == _STOP:
            low = zeros // 2 if double else zeros
            if double and zeros % 2 == 1:
                low = -1
        elif band == _HIGH:
            low = zeros
        elif not zeros_even:
            low = zeros if band == _PASS else -1
        elif band == _PASS:  # (N + the even part of N)
            low = (zeros + 1) // 2
        else:
            low = zeros
            many = 2
    if low == 0:  # (an analog lowpass of order 1: its numerator is the gain)
        low = -1
    if low > ROOTS_MOST - 1:
        return -1
    if low < 0 and not (word == "k" or (word == "b" and count == 1)):
        # (this band has no design of the answer's shape: the numbers that chose the other never read it)
        return s.hold(s.answer)
    if s.side == 1:
        # the order the numbers ask for is one of those written out
        var bad = s.formula(String("where(eq(a,h),1-ge(n,l)*le(n,m),0)"), [String("a"), String("h"), String("n"), String("l"), String("m")],
                            [above, s.constant(1.0 if high else 0.0), order, s.constant(Float64(low if low > 0 else 1)),
                             s.constant(Float64(low + many - 1 if low > 0 else ROOTS_MOST))])
        s.refuse(bad, String("the edges and losses ask for an order above ") + String(ROOTS_MOST) + ", or for none")
    var wo = -1
    var bw = -1
    if low < 0:
        var index = _counting(s.p, ROOTS_MOST)
        _natural(s, kind, band, p, e, t, order, analog, wo, bw)
        var points = _points(s, kind, index, ROOTS_MOST, order, e, t)
        var gain = _gain_of(s, kind, points, index, order, e, band, wo, bw, analog)
        return gain if word == "k" else s.p.line(gain)
    var made = -1
    for k in range(many):  # small-loop(the orders written out: one or two)
        var n = low + k
        _natural(s, kind, band, p, e, t, s.constant(Float64(n)), analog, wo, bw)
        var one = _formed(call, s, _iir(s, call, kind, n, e, t, band, wo, bw, analog, word), word, analog)
        if one < 0:
            return -1
        if made < 0:
            made = one
        else:
            var later = s.p.compare(RULE_GE, order, s.constant(Float64(n)))
            made = s.p.pick(s.p.reshape(later, List[Int](length=s.p.rank(one), fill=1)), one, made)
    return made


def _stop_edges(mut s: RuleStatement, p: Int, q: Int) raises -> Int:
    """The pass edges of least order of a bandstop filter with the pass edges p and the stop edges q (module note)."""
    var names: List[String] = [String("p"), String("q"), String("s"), String("t")]
    var edges: List[Int] = [s.p.narrow(p, 0, 0, 1), s.p.narrow(p, 0, 1, 1), s.p.narrow(q, 0, 0, 1), s.p.narrow(q, 0, 1, 1)]
    var first = s.formula(String("W=s*t/q;where(gt(W,p),W,p)"), names, edges)
    var second = s.formula(String("W=s*t/p;where(lt(W,q),W,q)"), names, edges)
    return s.p.join([first, second], 0)


def _chosen_frequencies(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """buttord, cheb1ord, cheb2ord, ellipord: the natural frequencies wn at the order the function chose (its other output), in the
    call's own units: wn = fs atan(x) / pi of the prewarped ones x."""
    if call.output != 1:
        return -1  # (the order is a whole number)
    var kind = _BUTTER if name == "buttord" else (_CHEBY1 if name == "cheb1ord" else (_CHEBY2 if name == "cheb2ord" else _ELLIP))
    var analog = call.truth("analog", False)
    var wp = setting(s, call, String("wp"), 0.5)
    var ws = setting(s, call, String("ws"), 0.5)
    var count = s.p.dim(wp, 0)
    if count != s.p.dim(ws, 0) or count > 2 or call.out_shape.count() != count:
        return -1
    var e = _loss(s, setting(s, call, String("gpass"), 0.0))
    var t = _loss(s, setting(s, call, String("gstop"), 0.0))
    var p = _warped(s, call, wp, analog, 1.0)
    var q = _warped(s, call, ws, analog, 1.0)
    var order = s.p.line(s.others[0])
    if s.side == 1:
        s.refuse(s.p.compare(RULE_GT, s.constant(0.5), order), String("the losses are met by a filter of order 0"))
    var above = s.hold(s.p.compare(RULE_GE, s.p.narrow(wp, 0, 0, 1), s.p.narrow(ws, 0, 0, 1)))
    _refuse_order_alone(s, kind, count == 2, above)
    var made = -1
    for side in range(2):  # small-loop(lowpass or bandstop, then highpass or bandpass)
        var band = (_PASS if side == 1 else _STOP) if count == 2 else (_HIGH if side == 1 else _LOW)
        var wo = -1
        var bw = -1
        _natural(s, kind, band, _stop_edges(s, p, q) if band == _STOP else p, e, t, order, True, wo, bw)
        var x = wo
        if count == 2:
            var upper = s.formula(String("0.5*b+sqrt(0.25*b*b+w*w)"), [String("w"), String("b")], [wo, bw])
            var lower = s.formula(String("w*w/u"), [String("w"), String("u")], [wo, upper])
            x = s.p.join([lower, upper], 0)
        made = x if made < 0 else s.p.pick(above, x, made)
    if analog:
        return made
    # (atan has no name in a formula: the answer itself, and what it moves with)
    var known = s.hold(s.p.line(s.answer))
    var rate = setting(s, call, String("fs"), 2.0)
    var still = s.hold(rate)
    var slope = s.formula(String("0.3183098861837907*f/(1+x*x)"), [String("f"), String("x")], [still, made])
    var moved = s.along(known, made, slope)
    return s.along(moved, rate, s.p.div(known, still))


def _natural(mut s: RuleStatement, kind: Int, band: Int, p: Int, e: Int, t: Int, order: Int, analog: Bool, mut wo: Int,
             mut bw: Int) raises:
    """The natural frequencies of the design as wo (and bw), from the pass edges p; a digital one's times 4."""
    var by = Float32(1) if analog else Float32(4)
    if band <= _HIGH:
        var one = p
        if kind == _BUTTER:
            var turn = s.formula(String("exp(-0.5*log(e)/n)"), [String("e"), String("n")], [e, order])
            one = s.p.mul(p, turn) if band == _LOW else s.p.div(p, turn)
        elif kind == _CHEBY2:
            var grow = _chebyshev_edge(s, e, t, order)
            one = s.p.mul(p, grow) if band == _LOW else s.p.div(p, grow)
        wo = s.p.scale(one, by)
        return
    var names: List[String] = [String("p"), String("q")]
    var edges: List[Int] = [s.p.narrow(p, 0, 0, 1), s.p.narrow(p, 0, 1, 1)]
    # (the two natural frequencies have the pass edges' product, whatever the type, and the width below)
    wo = s.p.scale(s.formula(String("sqrt(p*q)"), names, edges), by)
    var width = s.formula(String("q-p"), names, edges)
    if kind == _BUTTER:
        var turn = s.formula(String("exp(-0.5*log(e)/n)"), [String("e"), String("n")], [e, order])
        width = s.p.div(width, turn) if band == _STOP else s.p.mul(width, turn)
    elif kind == _CHEBY2:
        var grow = _chebyshev_edge(s, e, t, order)
        width = s.p.div(width, grow) if band == _STOP else s.p.mul(width, grow)
    bw = s.p.scale(width, by)


def _chebyshev_edge(mut s: RuleStatement, e: Int, t: Int, order: Int) raises -> Int:
    """cosh(acosh(sqrt(S / E)) / N): where the stopband of an inverse Chebyshev prototype of the pass edge 1 begins."""
    return s.formula(String("P=sqrt(t/e)-1;V=log1p(P+sqrt(P*(P+2)))/n;0.5*(exp(V)+exp(-V))"),
                     [String("e"), String("t"), String("n")], [e, t, order])


# ================================================================================================ roots given
def _changed(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """The changes of band and the bilinear transform of zeros, poles and gain (module note)."""
    var z = pair_given(s, call, String("z"))
    var p = pair_given(s, call, String("p"))
    if z.n < 0 or p.n < z.n or p.n > ROOTS_MOST:
        return -1
    var k = setting(s, call, String("k"), 1.0)
    var degree = p.n - z.n
    var made_z = z.copy()
    var made_p = p.copy()
    if name == "bilinear_zpk":
        var twice = s.p.scale(setting(s, call, String("fs"), 1.0), Float32(2))
        if call.output == 2:
            var whole = Pair(1, twice, s.constant(0.0))
            var above = pair_sub(s, whole, z) if z.n > 0 else z.copy()
            var below = pair_sub(s, whole, p) if p.n > 0 else p.copy()
            return served_beside(s, _product_over(s, k, above, below), DESIGN_SERVES, call.name)
        made_z = _digital(s, z, twice, degree)
        made_p = _digital(s, p, twice, 0)
    else:
        var word = String(name[byte=:5])
        var band = _LOW if word == "lp2lp" else (_HIGH if word == "lp2hp" else (_PASS if word == "lp2bp" else _STOP))
        var wo = setting(s, call, String("wo"), 1.0)
        var bw = setting(s, call, String("bw"), 1.0)
        if call.output == 2:
            if band == _HIGH or band == _STOP:
                var above = pair_scale(s, z, -1.0) if z.n > 0 else z.copy()
                var below = pair_scale(s, p, -1.0) if p.n > 0 else p.copy()
                return served_beside(s, _product_over(s, k, above, below), DESIGN_SERVES, call.name)
            if degree > 0:
                k = s.p.mul(k, s.p.whole_power(wo if band == _LOW else bw, degree))
            return served_beside(s, k, DESIGN_SERVES, call.name)
        var none = Pair(0, -1, -1)
        var known = none.copy()
        var used = 2 * (z.n if call.output == 0 else p.n)
        if band >= _PASS and used > 0:
            var count = call.out_shape.count() // (2 if call.complex else 1)
            if not call.complex or used > count:
                return -1
            known = pair_held(s, pair_part(s, pair_of_rows(s, s.hold(s.answer), count), 0, used))
        if p.n == 0:
            return -1
        var from_z = known.copy() if call.output == 0 else none.copy()
        var from_p = known.copy() if call.output == 1 else none.copy()
        _moved_band(s, z, p, band, wo, bw, from_z, from_p, made_z, made_p)
    if call.output > 1:
        return -1
    var made = pair_answer(s, call, made_z.copy() if call.output == 0 else made_p.copy())
    return -1 if made < 0 else served_beside(s, made, DESIGN_SERVES, call.name)


def _product_over(mut s: RuleStatement, k: Int, above: Pair, below: Pair) raises -> Int:
    """Re(k prod(above) / prod(below)), a factor of each in turn."""
    var made = Pair(1, k, s.constant(0.0))
    for i in range(max(above.n, below.n)):  # small-loop(the roots)
        if i < below.n:
            made = pair_div(s, made, pair_part(s, below, i, 1))
        if i < above.n:
            made = pair_mul(s, made, pair_part(s, above, i, 1))
    return made.re


# ================================================================================================ the small designs
def _notch(call: RuleCall, mut s: RuleStatement, peak: Bool) raises -> Int:
    """iirnotch, iirpeak: with w = 2 pi w0 / fs, t = tan(w / (2 Q)) and G = 1 / (1 + t): a = (1, -2 G cos w, 2 G - 1), b = (G, -2 G cos w, G),
    or (1 - G, 0, G - 1)."""
    var names: List[String] = [String("w"), String("q"), String("f")]
    var args: List[Int] = [setting(s, call, String("w0"), 0.5), setting(s, call, String("Q"), 1.0), setting(s, call, String("fs"), 2.0)]
    var t = s.formula(String("A=3.141592653589793*w/(f*q);sin(A)/cos(A)"), names, args)
    var c = s.formula(String("cos(6.283185307179586*w/f)"), names, args)
    var by: List[String] = [String("t"), String("c")]
    var of: List[Int] = [t, c]
    var middle = s.formula(String("-2*c/(1+t)"), by, of)
    if call.output == 1:
        var last = s.formula(String("(1-t)/(1+t)"), by, of)
        return s.p.join([s.constant(1.0), middle, last], 0)
    if call.output != 0:
        return -1
    if peak:
        var top = s.formula(String("t/(1+t)"), by, of)
        return s.p.join([top, s.constant(0.0), s.p.scale(top, Float32(-1))], 0)
    var gain = s.formula(String("1/(1+t)"), by, of)
    return s.p.join([gain, middle, gain], 0)


def _comb(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """iircomb of n = fs / w0 teeth: t = tan(pi / (2 Q)), b = (1, .., 1) / (1 + t) or (t, .., -t) / (1 + t), a = (1, .., (1 - t) / (1 + t)), the last
    ones with the comb's sign. w0 and fs give n and nothing else."""
    if s.arg(String("w0")) >= 0 or s.arg(String("fs")) >= 0 or call.output > 1:
        return -1
    var n = call.out_shape.count() - 1
    var peak = call.text("ftype", String("notch")).lower() == "peak"
    var sign = Float32(-1) if peak == call.truth("pass_zero", False) else Float32(1)
    var t = s.formula(String("A=1.5707963267948966/q;sin(A)/cos(A)"), [String("q")], [setting(s, call, String("Q"), 1.0)])
    var first = s.constant(1.0)
    var last = s.formula(String("(1-t)/(1+t)"), [String("t")], [t])
    if call.output == 0:
        first = s.formula(String("t/(1+t)") if peak else String("1/(1+t)"), [String("t")], [t])
        last = s.p.scale(first, Float32(-1)) if peak else first
    var top = s.p.pad(first, 0, 0, n)
    return s.p.add(top, s.p.pad(s.p.scale(last, sign), 0, n, 0))


def _gammatone(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """gammatone, in freq. 'fir': 2 / fs / (order - 1)! (2 pi B)^order t^(order - 1) exp(-2 pi B t) cos(2 pi f t), B = 1.019 (f / 9.26449 + 24.7).
    'iir' (Slaney's): over the period, c_k = cos(2 pi k f T), d = exp(-2 pi B T): a the fourth power of 1 - 2 d c_1 / z + d^2 / z^2, b that of
    the real part, over the size of the gain at f."""
    if s.arg(String("fs")) >= 0 or call.output > 1:
        return -1
    var fs = call.real("fs", 2.0)
    var f = setting(s, call, String("freq"), 1.0)
    var by: List[String] = [String("f")]
    if call.text("ftype", String("fir")).lower() == "fir":
        if call.output == 1:
            return s.p.scale(s.hold(s.answer), Float32(1))
        var order = call.whole("order", 4)
        if order < 1 or order > 24:
            return -1
        var taps = call.out_shape.count()
        var each = 1.0
        for k in range(1, order):  # small-loop(at most 23 factors)
            each /= Float64(k)
        var line = s.p.scale(_counting(s.p, taps), Float32(1.0 / fs))
        var width = s.formula(String("6.283185307179586*1.019*(f/9.26449+24.7)"), by, [f])
        # (v = width t: v^(order - 1) exp(-v) width 2 / fs / (order - 1)!, so no power leaves float32's range)
        var names: List[String] = [String("t"), String("w"), String("f")]
        var v = s.p.mul(line, width)
        var rise = s.p.whole_power(v, order - 1) if order > 1 else s.p.full([taps], Float32(1))
        var wave = s.formula(String("W=f*t;w*exp(-w*t)*cos(6.283185307179586*(W-floor(W)))"), names, [line, width, f])
        return s.p.scale(s.p.mul(rise, wave), Float32(2.0 / fs * each))
    var turn = Float64(6.283185307179586) / fs
    var names: List[String] = [String("f"), String("h")]
    var args: List[Int] = [f, s.constant(turn)]
    var bend = String("D=exp(-1.019*(f/9.26449+24.7)*h);C=cos(f*h);")
    var parts = List[Int]()
    if call.output == 1:
        # (1 - 2 d c z + d^2 z^2)^4 by its square's square
        var root = s.p.join([s.constant(1.0), s.formula(bend + "-2*D*C", names, args), s.formula(bend + "D*D", names, args)], 0)
        return _times_line(s, _times_line(s, root, root), _times_line(s, root, root))
    var d = s.formula(String("exp(-1.019*(f/9.26449+24.7)*h)"), names, args)
    var angle = s.p.scale(f, Float32(turn))
    var one = Pair(1, s.cos(angle), s.sin(angle))
    var two = pair_mul(s, one, one)
    # T^4 times the gain's numerator over its denominator: the factors 2 T (-e^(2 i a) + d e^(i a) (c + g s)), g = +-sqrt(3 +- sqrt 8)
    var g1 = pair_scale(s, two, -2.0)
    var g2 = pair_scale(s, pair_times(s, one, d), 2.0)
    var whole = pair_number(s, 1.0, 0.0)
    var slopes: List[Float64] = [-0.41421356237309503, 0.41421356237309503, -2.414213562373095, 2.414213562373095]
    var below = Pair(1, s.formula(String("2*(1+c)*d-2*d*d-2*c"), [String("c"), String("d")], [two.re, d]),
                     s.formula(String("2*q*d-2*q"), [String("q"), String("d")], [two.im, d]))
    for k in range(4):  # small-loop(four factors)
        var term = s.p.add(one.re, s.p.scale(one.im, Float32(slopes[k])))
        whole = pair_mul(s, whole, pair_div(s, pair_add(s, g1, pair_times(s, g2, term)), below))
    var gain = s.p.reciprocal(s.p.sqrt(pair_size2(s, whole)))
    var each: List[Float64] = [1.0, -4.0, 6.0, -4.0, 1.0]
    for k in range(5):  # small-loop(five coefficients)
        var part = s.formula(String("exp(-k*1.019*(f/9.26449+24.7)*h)*cos(k*f*h)"), [String("f"), String("h"), String("k")],
                             [f, s.constant(turn), s.constant(Float64(k))])
        parts.append(s.p.scale(part, Float32(each[k])))
    return s.p.mul(s.p.join(parts, 0), gain)


def _times_line(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """The product of two polynomials of a few coefficients."""
    var m = s.p.dim(b, 0)
    var made = -1
    for k in range(m):  # small-loop(b's coefficients)
        var part = s.p.pad(s.p.mul(a, s.p.narrow(b, 0, k, 1)), 0, k, m - 1 - k)
        made = part if made < 0 else s.p.add(made, part)
    return made
