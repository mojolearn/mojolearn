# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SPECTRAL ESTIMATES AS FORMULAS OF THE SIGNAL (lane w1246, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): each a few
linear steps, sums of cosines and sines over a signal's samples, then squares and quotients.

  lombscargle, _model      at a frequency, (a, b) solves the 2 x 2 normal equations of the weighted cosine and sine (SciPy's rotation by tau
                           leaves a c + b s as it is): power 2 (a YC + b YS), the amplitude a + i b, the model a c + b s + its offset
  lombscargle_false_alarm  the formulas of the single, naive, Davies and Baluev bounds, in the power, the times' span and weighted
  _probability             variance, dy and fmax. 'bootstrap' counts series and does not move
  coherence                |sum X* Y|^2 / (sum |X|^2 sum |Y|^2) of the segments' transforms, at the frequencies k fs / nfft
  the multitaper family    X_k = the transform of the signal times taper k (the tapers, their concentrations and which are kept are numbers
                           of the call); power 2 sum l_k |X_k|^2 / sum l_k; Thomson's F; the jackknife of the log power; the cross
                           spectra, their coherence. The adaptive weights: P = F(P, S, sigma^2) at the answer, so
                           dP = (F_S dS + F_sigma dsigma^2) / (1 - F_P)
  tfr_array_multitaper     the signal against each tapered wavelet, a matrix of the wavelet's taps, then the output's own squares
  covariances              the centred signal's products; the shrinkages of Ledoit and Wolf, Chen (OAS) and Schaefer and Strimmer as they
                           are computed; the M-estimators ('hub', 'stu', 'tyl') their own steps, each matrix's until it arrives: the
                           derivative of the steps taken (discretise, then differentiate), their number standing still
  hilbert2, envelope       the transform's bins that are kept, each with its weight, put back at their (moved) places
  closest_STFT_dual_window the sums over the samples a whole number of steps apart

REFUSED in words: a coherence, a phase or an envelope of 0 (no derivative there); adaptive iterations that stopped before their fixed
point. No rule, and refused: covariances' 'mcd' (which samples it keeps is a search that starts from random subsets and compares
determinants); sfreq, bandwidth, fmin and fmax of the multitaper family as tensors: they say how many tapers and which bins there are,
the shape of the answer, and a rule is bound before their numbers are known.
CARE: signal/rules_roots.mojo's; the loops are over wavelets' frequencies and an estimator's steps. State: none. Unsafe memory
operations: none."""
from std.math import ceil
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting, _from_last, _index, _spread
from autograd.rankn import rn_broadcast
from autograd.rule_text import rule_cut, rule_row
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number that enters the gradient's bits
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, json_count, json_float_text, json_item, json_kind, json_member, json_parse,
)
from core.json_schema_value import json_number_value
from signal.rules_roots import (
    Pair, pair_add, pair_answer, pair_mul, pair_numbers, pair_sub, pair_times, served_beside, setting,
)
from signal.rules_signal2 import _constant, _Segments, _window

#: the rule's number in the family's table (signal/rule_rows_signal.mojo)
comptime FN_RULE_SPECTRA = 20415

#: the functions, and what a refusal says each serves (tools/ops/rule_readers.py reads the arguments from it)
comptime SPECTRA_SERVES: StaticString = """
signal.lombscargle|x, y, freqs and weights
signal.lombscargle_model|x, y, frequency, x_fit and weights
signal.lombscargle_false_alarm_probability|power, x, dy and fmax, of every method but 'bootstrap'
signal.coherence|x, y and fs
signal.psd_array_multitaper|x
signal.multitaper_ftest|x
signal.multitaper_jackknife|x
signal.csd_array_multitaper|X
signal.coherence_multitaper|X
signal.tfr_array_multitaper|data
signal.covariances|X, of every estimator but 'mcd'
signal.hilbert2|x
signal.envelope|z
signal.closest_STFT_dual_window|win and desired_dual
"""

#: the most numbers of a matrix a rule writes out (256 MB)
comptime _MOST_NUMBERS = 67108864
#: the steps an M-estimator of covariances takes at most, and the squared share of its size it has arrived at
#: (signal/csp.mojo XD_STEPS, XD_NEAR_SQ, not imported: the rules compile no kernel)
comptime _FIXED_STEPS = 50
comptime _FIXED_NEAR = "0.0001"


def fn_spectra_find(name: String) raises -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(SPECTRA_SERVES, name, row) < 0:
        return -1
    return FN_RULE_SPECTRA


def fn_spectra_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(SPECTRA_SERVES, name, row) < 0:
        return String("")
    return String(". Its rule serves ") + rule_cut(row, ord("|"))[1]


def fn_spectra_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    var made = -1
    if name == "lombscargle":
        made = _periodogram(call, s)
    elif name == "lombscargle_model":
        made = _fitted_wave(call, s)
    elif name == "lombscargle_false_alarm_probability":
        made = _false_alarm(call, s)
    elif name == "coherence":
        made = _coherence(call, s)
    elif name == "tfr_array_multitaper":
        made = _wavelets(call, s)
    elif name == "covariances":
        made = _covariances(call, s)
    elif name == "hilbert2":
        made = _analytic_plane(call, s)
    elif name == "envelope":
        made = _envelope(call, s)
    elif name == "closest_STFT_dual_window":
        made = _closest_dual(call, s)
    else:
        made = _multitaper(call, s, name)
    return -1 if made < 0 else served_beside(s, made, SPECTRA_SERVES, call.name)


# ================================================================================================ steps
def _waves(mut s: RuleStatement, k: Int, m: Int, n: Int) raises -> Pair:
    """cos and sin of 2 pi k m / n for the whole numbers k (a line, the rows) and m (a line, the columns): k m less its whole turns, taken
    in two parts so that every product is a whole number float32 holds (n below 32768)."""
    return waves_over(s, k, m, s.constant(Float64(n)))


def waves_over(mut s: RuleStatement, k: Int, m: Int, n: Int) raises -> Pair:
    """`_waves` of a length n that is a value of the program (one number)."""
    var names: List[String] = [String("k"), String("m"), String("n")]
    var rows = s.p.dim(k, 0)
    var columns = s.p.dim(m, 0)
    var args: List[Int] = [s.p.reshape(k, [rows, 1]), s.p.reshape(m, [1, columns]), n]
    var turn = String("B=64*m;B=B-n*floor(B/n);H=floor(k/64);A=(k-64*H)*m+H*B;U=6.283185307179586/n*(A-n*floor(A/n));")
    var re = s.formula(turn + "cos(U)", names, args)
    var im = s.formula(turn + "sin(U)", names, args)
    return Pair(rows, re, im)


def _as_lines(mut s: RuleStatement, x: Int, axis: Int) raises -> Int:
    """x's lines along `axis`, (lines, samples)."""
    var order = List[Int]()
    for k in range(s.p.rank(x)):  # small-loop(the array's axes)
        if k != axis:
            order.append(k)
    order.append(axis)
    var turned = s.p.permute(x, order)
    var n = s.p.dim(x, axis)
    return s.p.reshape(turned, [s.p.shapes[x].count() // n, n])


def _from_lines(mut s: RuleStatement, y: Int, dims_in: List[Int], axis: Int) raises -> Int:
    """The lines y (lines, m) as the array of extents `dims_in` with m at `axis`."""
    var lead = List[Int]()
    for k in range(len(dims_in)):  # small-loop(the array's axes)
        if k != axis:
            lead.append(dims_in[k])
    lead.append(s.p.dim(y, 1))
    return _from_last(s.p, s.p.reshape(y, lead), axis)


def _axis_at(call: RuleCall, default: Int, rank: Int) -> Int:
    """The call's axis counted from 0; -1 for one the array does not have."""
    var axis = call.whole("axis", default)
    if axis < 0:
        axis += rank
    return axis if axis >= 0 and axis < rank else -1


def _seen(mut s: RuleStatement, x: Pair, waves: Pair, sign: Float64) raises -> Pair:
    """x (.., m) times exp(i sign U) of the table (rows, m) or its turn: (.., rows). im -1: x is real."""
    var c = s.p.transpose(waves.re)
    var d = s.p.scale(s.p.transpose(waves.im), Float32(sign))
    var re = s.p.matmul(x.re, c)
    var im = s.p.matmul(x.re, d)
    if x.im >= 0:
        re = s.p.sub(re, s.p.matmul(x.im, d))
        im = s.p.add(im, s.p.matmul(x.im, c))
    return Pair(waves.n, re, im)


struct _Bins(Movable):
    """Bins of a transform of n values and where each goes in one of `num`: frequencies of the source, of the answer, weights."""
    var source: List[Float64]
    var place: List[Float64]
    var weight: List[Float64]

    def __init__(out self):
        self.source = List[Float64]()
        self.place = List[Float64]()
        self.weight = List[Float64]()

    def add(mut self, source: Int, place: Int, weight: Float64):
        self.source.append(Float64(source))
        self.place.append(Float64(place))
        self.weight.append(weight)


def _through_bins(mut s: RuleStatement, x: Pair, n: Int, num: Int, bins: _Bins) raises -> Pair:
    """The num values whose transform has the bins `bins` of x's (lines, n): sum_b weight X_source exp(2 pi i place t / num) / n."""
    var most = _MOST_NUMBERS // max(n, num)
    var count = len(bins.source)
    if count == 0 or count > most or max(n, num) > 32768:
        return Pair(0, -1, -1)
    var samples = _counting(s.p, n)
    var seen = _seen(s, x, _waves(s, _constant(s.p, bins.source), samples, n), -1.0)
    var weight = s.p.scale(s.p.reshape(_constant(s.p, bins.weight), [1, count]), Float32(1.0 / Float64(n)))
    seen = pair_times(s, seen, weight)
    var back = _waves(s, _counting(s.p, num), _constant(s.p, bins.place), num)
    return _seen(s, seen, back, 1.0)


# ================================================================================================ Lomb and Scargle
def _weights_of(call: RuleCall, mut s: RuleStatement, name: String, n: Int) raises -> Int:
    """The observations' weights, of sum 1, as a line; -1 for another count of them."""
    var w = s.arg(name)
    if w < 0:
        return s.p.full([n], Float32(1.0 / Float64(n)))
    w = s.p.line(w)
    if s.p.dim(w, 0) != n:
        return -1
    if name == "dy":
        w = s.p.reciprocal(s.p.mul(w, w))
    return s.p.div(w, s.total(w))


struct _Wave(Movable):
    """The fit at each frequency: a, b, YC, YS (columns), the means C and S of the cosine and the sine and Y (one value, -1: no floating
    mean), YY and the mean taken off y (-1: none)."""
    var a: Int
    var b: Int
    var yc: Int
    var ys: Int
    var c: Int
    var d: Int
    var y: Int
    var yy: Int
    var mean: Int

    def __init__(out self):
        self.a = -1
        self.b = -1
        self.yc = -1
        self.ys = -1
        self.c = -1
        self.d = -1
        self.y = -1
        self.yy = -1
        self.mean = -1


def _turned(mut s: RuleStatement, call: RuleCall, f: Int, t: Int) raises -> Pair:
    """The cosine and the sine of the phase at the frequencies f (a column) and the times t (a row), its whole turns taken away."""
    var text = String("W=f*t;") if call.text("frequency_unit", String("angular")) == "cycles" else String("W=f*t*0.15915494309189535;")
    var names: List[String] = [String("f"), String("t")]
    var c = s.formula(text + "cos(6.283185307179586*(W-floor(W)))", names, [f, t])
    var d = s.formula(text + "sin(6.283185307179586*(W-floor(W)))", names, [f, t])
    return Pair(1, c, d)


def _waves_fitted(call: RuleCall, mut s: RuleStatement, f: Int, floating: Bool, mut fit: _Wave) raises -> Bool:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0:
        return False
    x = s.p.line(x)
    y = s.p.line(y)
    var n = s.p.dim(x, 0)
    var count = s.p.dim(f, 0)
    var w = _weights_of(call, s, String("weights"), n)
    if s.p.dim(y, 0) != n or w < 0 or count > _MOST_NUMBERS // n:
        return False
    if call.truth("precenter", False):
        fit.mean = s.mean(y, [0])
        y = s.p.sub(y, fit.mean)
    var wave = _turned(s, call, s.p.reshape(f, [count, 1]), s.p.reshape(x, [1, n]))
    var column = s.p.reshape(w, [n, 1])
    var wy = s.p.mul(w, y)
    var cc = s.p.matmul(s.p.mul(wave.re, wave.re), column)
    var cs = s.p.matmul(s.p.mul(wave.re, wave.im), column)
    var ss = s.p.matmul(s.p.mul(wave.im, wave.im), column)
    fit.yc = s.p.matmul(wave.re, s.p.reshape(wy, [n, 1]))
    fit.ys = s.p.matmul(wave.im, s.p.reshape(wy, [n, 1]))
    fit.yy = s.total(s.p.mul(wy, y))
    if floating:
        fit.y = s.total(wy)
        fit.c = s.p.matmul(wave.re, column)
        fit.d = s.p.matmul(wave.im, column)
        cc = s.p.sub(cc, s.p.mul(fit.c, fit.c))
        ss = s.p.sub(ss, s.p.mul(fit.d, fit.d))
        cs = s.p.sub(cs, s.p.mul(fit.c, fit.d))
        fit.yc = s.p.sub(fit.yc, s.p.mul(fit.c, fit.y))
        fit.ys = s.p.sub(fit.ys, s.p.mul(fit.d, fit.y))
        fit.yy = s.p.sub(fit.yy, s.p.mul(fit.y, fit.y))
    var names: List[String] = [String("c"), String("s"), String("x"), String("p"), String("q")]
    var args: List[Int] = [cc, ss, cs, fit.yc, fit.ys]
    fit.a = s.formula(String("(s*p-x*q)/(c*s-x*x)"), names, args)
    fit.b = s.formula(String("(c*q-x*p)/(c*s-x*x)"), names, args)
    return True


def _periodogram(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var f = s.arg(String("freqs"))
    if f < 0:
        return -1
    var fit = _Wave()
    if not _waves_fitted(call, s, s.p.line(f), call.truth("floating_mean", False), fit):
        return -1
    var how = call.text("normalize", String("normalize") if call.truth("normalize", False) else String("power"))
    if how == "amplitude":
        return pair_answer(s, call, Pair(s.p.dim(fit.a, 0), s.p.line(fit.a), s.p.line(fit.b)))
    var power = s.p.line(s.p.add(s.p.mul(fit.a, fit.yc), s.p.mul(fit.b, fit.ys)))
    if how == "normalize":
        return s.p.div(power, fit.yy)
    return s.p.scale(power, Float32(0.5 * Float64(s.p.shapes[s.arg(String("x"))].count())))


def _fitted_wave(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var at = s.arg(String("x_fit"))
    var f = setting(s, call, String("frequency"), 1.0)
    if at < 0 or s.p.dim(f, 0) != 1:
        return -1
    var floating = call.truth("floating_mean", True)
    var fit = _Wave()
    if not _waves_fitted(call, s, f, floating, fit):
        return -1
    var count = s.p.shapes[at].count()
    var wave = _turned(s, call, s.p.reshape(f, [1, 1]), s.p.reshape(at, [1, count]))
    var made = s.p.add(s.p.mul(wave.re, fit.a), s.p.mul(wave.im, fit.b))
    if floating:
        var less = s.p.add(s.p.mul(fit.a, fit.c), s.p.mul(fit.b, fit.d))
        made = s.p.add(made, s.p.sub(s.p.reshape(fit.y, [1, 1]), less))
    made = s.p.line(made)
    return s.p.add(made, fit.mean) if fit.mean >= 0 else made


def _false_alarm(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var z = s.arg(String("power"))
    var x = s.arg(String("x"))
    var how = call.text("method", String("baluev"))
    if z < 0 or x < 0 or how == "bootstrap" or s.wants(String("y")):
        return -1
    x = s.p.line(x)
    var n = s.p.dim(x, 0)
    var w = _weights_of(call, s, String("dy"), n)
    var fmax = setting(s, call, String("fmax"), 1.0)
    if w < 0 or s.p.dim(fmax, 0) != 1 or n < 4:
        return -1
    if call.text("frequency_unit", String("angular")) != "cycles":
        fmax = s.p.scale(fmax, Float32(0.15915494309189535))
    var norm = call.text("normalization", String("standard"))
    var nk = Float64(n - 3)
    var names: List[String] = [String("z"), String("k"), String("h")]
    var args: List[Int] = [z, s.constant(nk), s.constant(Float64(n - 1))]
    var single = String("exp(-z)")
    var falls = String("exp(-z)")
    var rises = String("z")
    var degrees = 0.0
    if norm == "standard":
        single = String("pow(1-z,0.5*k)")
        falls = String("pow(1-z,0.5*(k-1))")
        rises = String("0.5*h*z")
        degrees = Float64(n - 1)
    elif norm == "model":
        single = String("pow(1+z,-0.5*k)")
        falls = single.copy()
        rises = String("0.5*k*z")
        degrees = nk
    elif norm == "log":
        single = String("exp(-0.5*k*z)")
        falls = String("exp(-0.5*z*(k-0.5))")
        rises = String("0.25*k*(expm1(z)*exp(-0.5*z))*2")
        degrees = nk
    var one = s.formula(single, names, args)
    if how == "single":
        return one
    if how == "naive":
        var span = s.p.add(s.p.largest(x, [0]), s.p.largest(s.p.scale(x, Float32(-1)), [0]))
        return s.formula(String("-expm1(t*log1p(-f))"), [String("t"), String("f")], [s.p.mul(fmax, span), one])
    var gamma = s.constant(1.0)
    if degrees > 0.0:
        gamma = s.constant(0.0)
        if degrees > 1.0:
            gamma = s.formula(String("sqrt(2/n)*exp(lgamma(0.5*n)-lgamma(0.5*(n-1)))"), [String("n")], [s.constant(degrees)])
    var middle = s.p.sub(x, s.total(s.p.mul(w, x)))
    var spread = s.total(s.p.mul(w, s.p.mul(middle, middle)))
    var wide = s.p.mul(s.p.mul(fmax, gamma), s.p.sqrt(s.p.scale(spread, Float32(12.566370614359172))))
    var tau = s.p.mul(s.formula(falls + "*sqrt(" + rises + ")", names, args), wide)
    if how == "davies":
        return s.p.add(one, tau)
    return s.formula(String("f*exp(-t)-expm1(-t)"), [String("f"), String("t")], [one, tau])


# ================================================================================================ Welch's coherence
def _segments_seen(mut s: RuleStatement, call: RuleCall, x: Int, n: Int, seg: _Segments, window: Int, waves: Pair) raises -> Pair:
    """The transforms (lines, segments, frequencies) of the windowed segments of the lines x (lines, n)."""
    var starts = s.p.scale(s.p.reshape(_counting(s.p, seg.count), [seg.count, 1]), Float32(seg.step))
    var places = s.p.add(starts, s.p.reshape(_counting(s.p, seg.size), [1, seg.size]))
    var cut = s.p.permute(_index(s.p, s.p.transpose(x), [places], [seg.count, seg.size]), [2, 0, 1])
    if seg.trend.byte_length() > 0:
        cut = s.p.sub(cut, s.mean(cut, [2]))
    if seg.trend == "linear" and seg.size > 1:
        var line = s.p.add(_counting(s.p, seg.size), s.constant(-0.5 * Float64(seg.size - 1)))
        line = s.p.reshape(line, [1, 1, seg.size])
        var slope = s.p.div(s.p.sum(s.p.mul(cut, line), [2]), s.p.sum(s.p.mul(line, line), [2]))
        cut = s.p.sub(cut, s.p.mul(slope, line))
    return _seen(s, Pair(1, s.p.mul(cut, window), -1), waves, -1.0)


def _coherence(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("x"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(x) != s.p.rank(y) or call.output > 1:
        return -1
    var rank = s.p.rank(x)
    var axis = _axis_at(call, -1, rank)
    if axis < 0 or s.p.dim(x, axis) != s.p.dim(y, axis):
        return -1
    var n = s.p.dim(x, axis)
    var dims = rn_broadcast(s.p.shapes[x], s.p.shapes[y]).dims()
    var seg = _Segments(call, n, 2, String("constant"), True)
    var keep = seg.nfft // 2 + 1
    if call.output == 0:  # (the frequencies, k fs / nfft)
        return s.p.mul(s.p.scale(_counting(s.p, keep), Float32(1.0 / Float64(seg.nfft))), setting(s, call, String("fs"), 1.0))
    var lines = 1
    for k in range(rank):  # small-loop(the array's axes)
        lines *= dims[k] if k != axis else 1
    if seg.count < 1 or seg.nfft > 32768 or keep > _MOST_NUMBERS // seg.size or lines * seg.count > _MOST_NUMBERS // max(keep, seg.size):
        return -1
    var window = s.p.reshape(_window(s.p, call, seg.size, String("\"hann_periodic\"")), [1, 1, seg.size])
    var waves = _waves(s, _counting(s.p, keep), _counting(s.p, seg.size), seg.nfft)
    var a = _segments_seen(s, call, _as_lines(s, _spread(s.p, x, dims), axis), n, seg, window, waves)
    var b = _segments_seen(s, call, _as_lines(s, _spread(s.p, y, dims), axis), n, seg, window, waves)
    var re = s.p.sum(s.p.add(s.p.mul(a.re, b.re), s.p.mul(a.im, b.im)), [1])
    var im = s.p.sum(s.p.sub(s.p.mul(a.re, b.im), s.p.mul(a.im, b.re)), [1])
    var xx = s.p.sum(s.p.add(s.p.mul(a.re, a.re), s.p.mul(a.im, a.im)), [1])
    var yy = s.p.sum(s.p.add(s.p.mul(b.re, b.re), s.p.mul(b.im, b.im)), [1])
    var made = s.formula(String("(r*r/x+i*i/x)/y"), [String("r"), String("i"), String("x"), String("y")], [re, im, xx, yy])
    return _from_lines(s, s.p.reshape(made, [lines, keep]), dims, axis)


# ================================================================================================ the multitaper family
struct _Tapers(Movable):
    """What a multitaper call decides without a sample: the tapers (kmax, samples), their concentrations where they are kept and 0
    elsewhere (a line of kmax), and how many are kept (one value)."""
    var rows: Int
    var weight: Int
    var kept: Int
    var count: Int

    def __init__(out self):
        self.rows = -1
        self.weight = -1
        self.kept = -1
        self.count = 0


def _tapers(mut s: RuleStatement, samples: Int, half: Float64, count: Int, low_bias: Bool) raises -> _Tapers:
    """The Slepian tapers, and MNE's low_bias: those of a concentration above 0.9, or the first where none is."""
    var made = _Tapers()
    made.count = count
    var held = s.p.call(String("signal.windows.dpss"), List[Int](),
                        String("\"M\": ") + String(samples) + ", \"NW\": " + json_float_text(half) + ", \"Kmax\": " + String(count)
                        + ", \"sym\": false, \"norm\": 2, \"return_ratios\": true", [count, samples])
    made.rows = s.hold(s.p.output(held, 1, [count, samples]))
    var ratio = s.hold(s.p.output(held, 2, [count]))
    var on = s.p.full([count], Float32(1))
    if low_bias:
        var most = s.formula(String("gt(r,0.9)"), [String("r")], [ratio])
        var first = s.formula(String("eq(k,0)"), [String("k")], [_counting(s.p, count)])
        on = s.p.pick(s.p.largest(most, [0]), most, first)
    made.kept = s.p.sum(on, [0])
    made.weight = s.p.mul(ratio, on)
    return made^


def _numbers_only(s: RuleStatement, names: String) -> Bool:
    """None of the settings `names`, a list with commas, is a tensor."""
    var parts = names.split(",")
    for k in range(len(parts)):  # small-loop(a few names)
        if s.arg(String(parts[k])) >= 0:
            return False
    return True


def _half_bandwidth(call: RuleCall, samples: Int, rate: Float64) -> Float64:
    var width = call.real("bandwidth", -1.0)
    return width * Float64(samples) / (2.0 * rate) if width > 0.0 else 4.0


def _first_bin(nfft: Int, rate: Float64, least: Float64) -> Int:
    """The first bin of numpy's rfftfreq that is not below `least` (signal/multitaper.mojo `mt_plan`)."""
    var step = 1.0 / (Float64(nfft) * (1.0 / rate))
    for i in range(nfft // 2 + 1):  # small-loop(the grid, once per binding)
        if Float64(i) * step >= least:
            return i
    return 0


def _tapered(mut s: RuleStatement, x: Int, tapers: _Tapers, first: Int, bins: Int, nfft: Int) raises -> Pair:
    """The transforms (signals, kmax, bins) of the signals x (signals, samples) times each taper, at the bins from `first` on."""
    var signals = s.p.dim(x, 0)
    var samples = s.p.dim(x, 1)
    var held = s.p.mul(s.p.reshape(x, [signals, 1, samples]), s.p.reshape(tapers.rows, [1, tapers.count, samples]))
    var used = min(samples, nfft)
    held = s.p.narrow(held, 2, 0, used)
    var k = s.p.add(_counting(s.p, bins), s.constant(Float64(first)))
    return _seen(s, Pair(1, held, -1), _waves(s, k, _counting(s.p, used), nfft), -1.0)


def _edge_weight(mut s: RuleStatement, first: Int, bins: Int, nfft: Int) raises -> Int:
    """1/2 at the bin 0 and at half the rate, 1 between: what MNE counts the squares there by."""
    var line = s.p.add(_counting(s.p, bins), s.constant(Float64(first)))
    return s.formula(String("where(eq(k,0)+eq(2*k,n),0.5,1)"), [String("k"), String("n")], [line, s.constant(Float64(nfft))])


def _multitaper(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var cross = name == "csd_array_multitaper" or name == "coherence_multitaper"
    var x = s.arg(String("X") if cross else String("x"))
    if x < 0 or not _numbers_only(s, String("sfreq,fmin,fmax,bandwidth,t0,tmin,tmax,alpha")):
        return -1
    # (the frequencies and the tapers' weights do not move with the signal)
    var still = ((name == "psd_array_multitaper" and call.output > 1) or (name == "multitaper_ftest" and call.output == 2)
                 or (name == "multitaper_jackknife" and call.output == 4) or (name == "csd_array_multitaper" and call.output == 2)
                 or (name == "coherence_multitaper" and call.output == 1))
    if still:
        return s.p.scale(s.hold(s.p.line(s.answer)), Float32(1))
    if cross:
        return _cross(call, s, x, name == "coherence_multitaper")
    var samples = s.p.dim(x, -1)
    var signals = s.p.shapes[x].count() // samples
    var rate = call.real("sfreq", 1.0)
    var half = _half_bandwidth(call, samples, rate)
    var count = Int(2.0 * half)
    if samples < 2 or samples > 32768 or count < 1 or samples // 2 + 1 > _MOST_NUMBERS // samples:
        return -1
    if signals * count > _MOST_NUMBERS // samples:
        return -1
    var spectra = name == "psd_array_multitaper" and call.output == 1
    var dims = call.out_shape.dims()
    if call.complex:
        _ = dims.pop()
    var bins = dims[len(dims) - 1]
    var first = _first_bin(samples, rate, call.real("fmin", 0.0))
    x = s.p.reshape(x, [signals, samples])
    if call.truth("remove_dc", True):
        x = s.p.sub(x, s.mean(x, [1]))
    var tapers = _tapers(s, samples, half, count, call.truth("low_bias", True))
    var full = call.text("normalization", String("length")) == "full"
    var scale = Float32(1.0 / rate) if full else Float32(1)
    if name == "multitaper_ftest":
        return _harmonic(call, s, _tapered(s, x, tapers, first, bins, samples), tapers, signals, bins)
    var edge = _edge_weight(s, first, bins, samples)
    if spectra:
        # (the tapers kept are the first ones: their concentrations fall)
        var kept = call.out_shape.count() // (2 * signals * bins)
        var seen = _tapered(s, x, tapers, first, bins, samples)
        var by = s.p.scale(s.p.sqrt(edge), scale)
        var re = s.p.mul(s.p.narrow(seen.re, 1, 0, kept), by)
        var im = s.p.mul(s.p.narrow(seen.im, 1, 0, kept), by)
        return pair_answer(s, call, Pair(signals * kept * bins, s.p.line(re), s.p.line(im)))
    var adaptive = name == "psd_array_multitaper" and call.truth("adaptive", False)
    if adaptive:
        # the whole one-sided grid: the variance is its trapezoid
        var keep = samples // 2 + 1
        var squares = _squares(s, _tapered(s, x, tapers, 0, keep, samples), _edge_weight(s, 0, keep, samples))
        var known = s.p.scale(s.hold(s.p.reshape(s.answer, [signals, bins])), Float32(rate) if full else Float32(1))
        return s.p.scale(_adapted(s, squares, tapers, known, first, bins, keep), scale)
    var squares = _squares(s, _tapered(s, x, tapers, first, bins, samples), edge)
    var power = s.p.scale(_fixed(s, squares, tapers), scale)
    if name == "psd_array_multitaper" or call.output == 0:
        return s.p.reshape(power, [signals, bins])
    return _jackknife(call, s, squares, tapers, power, signals, bins)


def _squares(mut s: RuleStatement, seen: Pair, edge: Int) raises -> Int:
    return s.p.mul(s.p.add(s.p.mul(seen.re, seen.re), s.p.mul(seen.im, seen.im)), edge)


def _fixed(mut s: RuleStatement, squares: Int, tapers: _Tapers) raises -> Int:
    """2 sum l_k S_k / sum l_k, (signals, 1, bins)."""
    var weight = s.p.reshape(tapers.weight, [1, tapers.count, 1])
    return s.p.scale(s.p.div(s.p.sum(s.p.mul(squares, weight), [1]), s.p.sum(weight, [1])), Float32(2))


def _adapted(mut s: RuleStatement, squares: Int, tapers: _Tapers, known: Int, first: Int, bins: Int, keep: Int) raises -> Int:
    """The adaptive estimate at its fixed point `known` (signals, bins), from the squares on the whole grid (module note); with fewer than
    three tapers the fixed weights', as MNE's."""
    var signals = s.p.dim(known, 0)
    var fixed = _fixed(s, squares, tapers)
    # (sum - (first + last) / 2) / (2 bins)
    var ends = s.p.ends(fixed, 2, Float32(0.5), Float32(1), Float32(0.5))
    var spread = s.p.scale(s.p.sum(ends, [2]), Float32(0.5 / Float64(keep)))
    var here = s.p.narrow(squares, 2, first, bins)
    var at = s.p.reshape(known, [signals, 1, bins])
    var weight = s.p.reshape(tapers.weight, [1, tapers.count, 1])
    var names: List[String] = [String("l"), String("p"), String("v")]
    var share = s.formula(String("D=l*p+(1-l)*v;l/(D*D)"), names, [weight, at, spread])
    var total = s.p.sum(share, [1])
    var made = s.p.scale(s.p.div(s.p.sum(s.p.mul(share, here), [1]), total), Float32(2))
    # the slope of that in P itself
    var fall = s.hold(s.formula(String("D=l*p+(1-l)*v;-2*l*l/(D*D*D)"), names, [weight, at, spread]))
    var above = s.p.sum(s.p.mul(fall, here), [1])
    var below = s.p.sum(fall, [1])
    var slope = s.hold(s.formula(String("(2*a-m*b)/t"), [String("a"), String("m"), String("b"), String("t")], [above, made, below, total]))
    var moved = s.p.div(s.p.sub(made, s.hold(made)), s.p.sub(s.p.full([1, 1, 1], Float32(1)), slope))
    var many = s.p.reshape(s.p.compare(RULE_GE, tapers.kept, s.constant(3.0)), [1, 1, 1])
    if s.side == 1:
        var off = s.formula(String("m*(1-le(abs(a-b),0.002*b))"), [String("m"), String("a"), String("b")], [many, s.hold(made), at])
        s.refuse(off, String("the adaptive weights' iterations stopped before their fixed point"))
    var one = s.p.pick(many, s.p.add(at, moved), s.p.narrow(fixed, 2, first, bins))
    return s.p.reshape(one, [signals, bins])


def _harmonic(call: RuleCall, mut s: RuleStatement, seen: Pair, tapers: _Tapers, signals: Int, bins: Int) raises -> Int:
    """Thomson's F and the line's amplitude mu = sum U_k X_k / sum U_k^2, U_k the taper's sum."""
    var on = s.p.sign(tapers.weight)
    var u = s.p.mul(s.p.line(s.p.sum(tapers.rows, [1])), on)
    u = s.p.reshape(u, [1, tapers.count, 1])
    on = s.p.reshape(on, [1, tapers.count, 1])
    var total = s.p.sum(s.p.mul(u, u), [1])
    var re = s.p.div(s.p.sum(s.p.mul(u, seen.re), [1]), total)
    var im = s.p.div(s.p.sum(s.p.mul(u, seen.im), [1]), total)
    if call.output == 1:
        return pair_answer(s, call, Pair(signals * bins, s.p.line(re), s.p.line(im)))
    var x = s.p.sub(s.p.mul(seen.re, on), s.p.mul(re, u))
    var y = s.p.sub(s.p.mul(seen.im, on), s.p.mul(im, u))
    var rest = s.p.sum(s.p.add(s.p.mul(x, x), s.p.mul(y, y)), [1])
    var names: List[String] = [String("k"), String("a"), String("b"), String("u"), String("r")]
    var made = s.formula(String("(k-1)*(a*a+b*b)*u/r"), names, [s.p.reshape(tapers.kept, [1, 1, 1]), re, im, total, rest])
    return s.p.reshape(made, [signals, bins])


def _jackknife(call: RuleCall, mut s: RuleStatement, squares: Int, tapers: _Tapers, power: Int, signals: Int, bins: Int) raises -> Int:
    """The variance of the log of the leave-one-out estimates (1), and the interval P exp(-+ q sd) (2, 3)."""
    var weight = s.p.reshape(s.p.mul(tapers.weight, tapers.weight), [1, tapers.count, 1])
    var on = s.p.sign(weight)
    var each = s.p.mul(squares, weight)
    var above = s.p.sub(s.p.sum(each, [1]), each)
    var below = s.p.sub(s.p.sum(weight, [1]), weight)
    var level = s.formula(String("where(gt(m,0),log(2*a/b),0)"), [String("m"), String("a"), String("b")], [on, above, below])
    var count = s.p.reshape(tapers.kept, [1, 1, 1])
    var mean = s.p.div(s.p.sum(level, [1]), count)
    var apart = s.p.mul(s.p.sub(level, mean), on)
    var spread = s.p.sum(s.p.mul(apart, apart), [1])
    spread = s.p.mul(spread, s.formula(String("(k-1)*(k-1)/(k*(k-0.5))"), [String("k")], [count]))
    if call.output == 1:
        return s.p.reshape(spread, [signals, bins])
    var level_at = s.constant(1.0 - 0.5 * call.real("alpha", 0.05))
    var edge = s.formula(String("t.ppf[q,df](a,k-1)"), [String("a"), String("k")], [level_at, count])
    var sign = String("-") if call.output == 2 else String("")
    var made = s.formula(String("p*exp(") + sign + "q*sqrt(v))", [String("p"), String("q"), String("v")], [power, edge, spread])
    return s.p.reshape(made, [signals, bins])


def _cross(call: RuleCall, mut s: RuleStatement, x_in: Int, coherence: Bool) raises -> Int:
    """The cross spectra (bins, channels, channels) of X (epochs, channels, samples), and their coherence."""
    if s.p.rank(x_in) != 3 or call.out_shape.ndim != 3:
        return -1
    var epochs = s.p.dim(x_in, 0)
    var channels = s.p.dim(x_in, 1)
    var record = s.p.dim(x_in, 2)
    var bins = call.out_shape.d[0]
    var rate = call.real("sfreq", 1.0)
    # the samples between tmin and tmax (signal/cross_entry.mojo `_time_window`)
    var start = 0
    var stop = 0
    var t0 = call.real("t0", 0.0)
    var low = call.real("tmin", t0) - 1e-10
    var high = call.real("tmax", t0 + Float64(record) / rate) + 1e-10
    for i in range(record):  # small-loop(the time grid, once per binding)
        var at = Float64(i) * (1.0 / rate) + t0
        if at < low:
            start = i + 1
        if at < high:
            stop = i + 1
    var samples = stop - start
    if samples < 2 or samples > 32768:
        return -1
    var nfft = call.whole("n_fft", samples)
    var half = _half_bandwidth(call, samples, rate)
    var count = Int(2.0 * half)
    var signals = epochs * channels
    if count < 1 or nfft < 1 or nfft > 32768 or bins > _MOST_NUMBERS // samples or signals * count > _MOST_NUMBERS // samples:
        return -1
    var first = _first_bin(nfft, rate, max(call.real("fmin", 0.0), 5e-324))
    var x = s.p.reshape(s.p.narrow(x_in, 2, start, samples), [signals, samples])
    x = s.p.sub(x, s.mean(x, [1]))
    var low_bias = call.truth("low_bias", True)
    var tapers = _tapers(s, samples, half, count, low_bias)
    var edge = s.p.sqrt(_edge_weight(s, first, bins, nfft))
    var seen = _tapered(s, x, tapers, first, bins, nfft)
    var weight = s.p.reshape(s.p.sqrt(tapers.weight), [1, count, 1])
    var scale = 2.0 / (rate * Float64(epochs))
    var total = s.p.sum(s.p.mul(weight, weight), [1])
    if call.truth("adaptive", False) and not coherence:
        # each signal's own weights d_k, proportional to sqrt(l_k) / (l_k P + (1 - l_k) sigma^2) at its own estimate P
        if nfft != samples:
            return -1
        var keep = samples // 2 + 1
        var squares = _squares(s, _tapered(s, x, tapers, 0, keep, samples), _edge_weight(s, 0, keep, samples))
        var members = (String("\"x\": {\"@input\": 0}, \"sfreq\": ") + json_float_text(rate) + ", \"bandwidth\": "
                       + json_float_text(2.0 * rate * half / Float64(samples)) + ", \"adaptive\": true, \"low_bias\": "
                       + (String("true") if low_bias else String("false")) + ", \"max_iter\": " + String(call.whole("max_iter", 250)))
        var known = s.p.call(String("signal.psd_array_multitaper"), [s.hold(x)], members, [signals, keep])
        var power = _adapted(s, squares, tapers, s.hold(known), 0, keep, keep)
        var fixed = _fixed(s, squares, tapers)
        var spread = s.p.scale(s.p.sum(s.p.ends(fixed, 2, Float32(0.5), Float32(1), Float32(0.5)), [2]), Float32(0.5 / Float64(keep)))
        var many = s.p.reshape(s.p.compare(RULE_GE, tapers.kept, s.constant(3.0)), [1, 1, 1])
        var own = s.formula(String("where(gt(m,0),r/(r*r*p+(1-r*r)*v),r)"), [String("m"), String("r"), String("p"), String("v")],
                            [many, weight, s.p.reshape(s.p.narrow(power, 1, first, bins), [signals, 1, bins]), spread])
        weight = s.p.div(own, s.p.sqrt(s.p.sum(s.p.mul(own, own), [1])))
    else:
        weight = s.p.div(weight, s.p.sqrt(total))
    var by = s.p.scale(s.p.mul(weight, edge), Float32(dsqrt64(scale)))
    # (bins, channels, epochs times tapers)
    var parts = List[Int]()
    for side in range(2):  # small-loop(the real and the imaginary parts)
        var one = s.p.reshape(s.p.mul(seen.re if side == 0 else seen.im, by), [epochs, channels, count, bins])
        parts.append(s.p.reshape(s.p.permute(one, [3, 1, 0, 2]), [bins, channels, epochs * count]))
    var re_turned = s.p.transpose(parts[0])
    var im_turned = s.p.transpose(parts[1])
    var re = -1
    var im = -1
    if coherence or call.output == 0:
        re = s.p.add(s.p.matmul(parts[0], re_turned), s.p.matmul(parts[1], im_turned))
    if coherence or call.output == 1:
        im = s.p.sub(s.p.matmul(parts[1], re_turned), s.p.matmul(parts[0], im_turned))
    if not coherence:
        return re if call.output == 0 else im
    var unit = s.p.pattern(channels, RULE_EQ)
    var own = s.p.sum(s.p.mul(re, unit), [2])
    # (a channel's coherence with itself is 1 whatever moves)
    return s.formula(String("where(eq(e,1),1,sqrt(where(eq(e,1),1,a*a+b*b))/sqrt(p*q))"),
                     [String("e"), String("a"), String("b"), String("p"), String("q")], [unit, re, im, own, s.p.transpose(own)])


# ================================================================================================ the wavelets
def _listed(call: RuleCall, name: String, mut into: List[Float64]) raises -> Bool:
    """The numbers of an array argument the call wrote out ({"@array": ..}), or of a named list; False for a tensor."""
    var at = call.at(name)
    if at >= 0:
        into = call.values[at].numbers.copy()
        if len(into) == 0:
            into.append(call.values[at].number)
        return True
    if call.arguments.byte_length() == 0:
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var node = json_member(doc, root, name)
    if node < 0:
        return False
    if json_kind(doc, node) != JSON_ARRAY and json_kind(doc, node) != JSON_NUMBER:
        node = json_member(doc, node, String("@array"))
    if node < 0:
        return False
    if json_kind(doc, node) == JSON_NUMBER:
        into.append(json_number_value(doc.text[node].copy()))
        return True
    if json_kind(doc, node) != JSON_ARRAY:
        return False
    for k in range(json_count(doc, node)):  # small-loop(a list argument's numbers, once per binding)
        var item = json_item(doc, node, k)
        if json_kind(doc, item) != JSON_NUMBER:
            return False
        into.append(json_number_value(doc.text[item].copy()))
    return True


def _wavelets(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var data = s.arg(String("data"))
    var freqs = List[Float64]()
    var cycles = List[Float64]()
    if data < 0 or s.p.rank(data) != 3 or s.wants(String("freqs")) or not _numbers_only(s, String("sfreq,n_cycles,time_bandwidth")):
        return -1
    if not _listed(call, String("freqs"), freqs):
        return -1
    if not _listed(call, String("n_cycles"), cycles):
        cycles = [7.0]
    var epochs = s.p.dim(data, 0)
    var channels = s.p.dim(data, 1)
    var record = s.p.dim(data, 2)
    var signals = epochs * channels
    var rate = call.real("sfreq", 1.0)
    var width = call.real("time_bandwidth", 4.0)
    var tapers = Int(width - 1.0)
    var decim = call.whole("decim", 1)
    var step = decim if decim > 0 else -decim
    if step == 0 or tapers < 1 or len(freqs) < 1 or len(freqs) > 256 or (len(cycles) != 1 and len(cycles) != len(freqs)):
        return -1
    var shown = (record + step - 1) // step
    if tapers * shown > _MOST_NUMBERS // (2 * record * len(freqs)):
        return -1
    var x = s.p.transpose(s.p.reshape(data, [signals, record]))
    var place = s.p.scale(s.p.reshape(_counting(s.p, shown), [shown, 1]), Float32(decim))
    if decim < 0:
        place = s.p.add(place, s.p.full([1, 1], Float32(record - 1)))
    place = s.p.sub(place, s.p.reshape(_counting(s.p, record), [1, record]))
    var res = List[Int]()
    var ims = List[Int]()
    var gains = List[Int]()
    for f in range(len(freqs)):  # small-loop(the frequencies: each a wavelet of its own length)
        var reach = (cycles[f] if len(cycles) > 1 else cycles[0]) / freqs[f]
        var length = Int(ceil(reach / (1.0 / rate)))
        if length < 1:
            return -1
        var made = _tapers(s, length, 0.5 * width, tapers, False)
        var line = s.p.reshape(_counting(s.p, length), [1, length])
        var names: List[String] = [String("k"), String("f"), String("h")]
        var args: List[Int] = [line, s.constant(freqs[f] / rate), s.constant(0.5 * reach * freqs[f])]
        var turn = String("W=f*k-h;")
        var re = s.p.mul(made.rows, s.formula(turn + "cos(6.283185307179586*(W-floor(W)))", names, args))
        var im = s.p.mul(made.rows, s.formula(turn + "sin(6.283185307179586*(W-floor(W)))", names, args))
        if call.truth("zero_mean", True):
            re = s.p.sub(re, s.mean(re, [1]))
            im = s.p.sub(im, s.mean(im, [1]))
        var size = s.p.sqrt(s.p.scale(s.p.sum(s.p.add(s.p.mul(re, re), s.p.mul(im, im)), [1]), Float32(0.5)))
        # tap j of the wavelet meets sample k at the time t: j = t + (length - 1) // 2 - k, a 0 past its ends
        var tap = s.p.add(place, s.p.full([1, 1], Float32((length - 1) // 2)))
        tap = s.formula(String("where(ge(j,0)*lt(j,n),j,n)"), [String("j"), String("n")], [tap, s.constant(Float64(length))])
        var shape: List[Int] = [shown, record]
        for side in range(2):  # small-loop(the two parts)
            var taps = s.p.pad(s.p.transpose(s.p.div(re if side == 0 else im, size)), 0, 0, 1)
            var table = s.hold(s.p.permute(_index(s.p, taps, [tap], shape), [2, 0, 1]))
            var one = s.p.reshape(s.p.matmul(table, x), [tapers, 1, shown, signals])
            if side == 0:
                res.append(one)
            else:
                ims.append(one)
        var share = made.weight
        if tapers > 1:
            share = s.p.scale(s.p.div(share, s.total(share)), Float32(2))
        gains.append(s.p.reshape(share, [1, tapers, 1, 1]))
    var count = len(freqs)
    var re = s.p.permute(s.p.join(res, 1), [3, 0, 1, 2])  # (signals, tapers, frequencies, times)
    var im = s.p.permute(s.p.join(ims, 1), [3, 0, 1, 2])
    if call.output == 0:
        return pair_answer(s, call, Pair(signals * tapers * count * shown, s.p.line(re), s.p.line(im)))
    var squares = s.p.add(s.p.mul(re, re), s.p.mul(im, im))
    if call.output == 1:
        var known = s.hold(s.p.line(s.answer))
        var under = s.p.line(squares)
        var a = s.p.line(re)
        var b = s.p.line(im)
        var moved = s.along(known, b, s.p.div(a, under))
        return s.along(moved, a, s.p.scale(s.p.div(b, under), Float32(-1)))
    var power = -1
    var locked = -1
    if call.output != 4:
        power = s.p.reshape(s.p.sum(s.p.mul(squares, s.p.join(gains, 2)), [1]), [epochs, channels, count, shown])
        if call.output == 2:
            return power
        power = s.mean(power, [0])
        if call.output == 3:
            return power
    var size = s.p.sqrt(squares)
    var parts: List[Int] = [s.p.div(re, size), s.p.div(im, size)]
    for side in range(2):  # small-loop(the two parts)
        parts[side] = s.mean(s.p.reshape(parts[side], [epochs, channels, tapers, count, shown]), [0])
    locked = s.p.sqrt(s.p.add(s.p.mul(parts[0], parts[0]), s.p.mul(parts[1], parts[1])))
    locked = s.p.sum(locked, [2])
    if call.output == 4:
        return s.p.line(locked)
    var total = channels * count * shown
    return pair_answer(s, call, Pair(total, s.p.line(power), s.p.scale(s.p.line(locked), Float32(1.0 / Float64(tapers)))))


# ================================================================================================ covariances
def _covariances(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var how = call.text("estimator", String("cov"))
    if x < 0 or s.p.rank(x) != 3 or how == "mcd":
        return -1
    var epochs = s.p.dim(x, 0)
    var c = s.p.dim(x, 1)
    var t = s.p.dim(x, 2)
    x = s.p.sub(x, s.mean(x, [2]))
    var over = 1.0 / Float64(t - 1 if how == "cov" else t)
    var made = s.p.scale(s.p.matmul(x, s.p.transpose(x)), Float32(over))
    if how == "scm" or how == "cov":
        return made
    var unit = s.p.pattern(c, RULE_EQ)
    var own = s.p.sum(s.p.mul(made, unit), [2])  # the variances, (epochs, c, 1)
    var correlation = s.formula(String("where(eq(e,1),1,a/sqrt(p*q))"), [String("e"), String("a"), String("p"), String("q")],
                                [unit, made, own, s.p.transpose(own)])
    if how == "corr":
        return correlation
    var names: List[String] = [String("a"), String("m"), String("b"), String("n"), String("d")]
    var n = s.constant(Float64(t))
    var d = s.constant(Float64(c))
    if how == "lwf" or how == "oas":
        if c == 1:
            return made
        var mu = s.mean(own, [1])
        var square = s.p.sum(s.p.mul(made, made), [1, 2])
        var share: Int
        if how == "lwf":
            var size = s.p.sum(s.p.mul(x, x), [1])
            var fourth = s.p.sum(s.p.mul(size, size), [2])
            share = s.formula(String("P=(b/n-a)/(d*n);Q=(a-d*m*m)/d;where(eq(Q,0)+eq(P,0),0,where(lt(Q,P),1,P/where(eq(Q,0),1,Q)))"),
                              names, [square, mu, fourth, n, d])
        else:
            share = s.formula(String("A=a/(d*d);P=A+m*m;Q=(n+1)*(A-m*m/d);where(eq(Q,0),1,where(gt(P,Q),1,P/where(eq(Q,0),1,Q)))"),
                              names, [square, mu, square, n, d])
        return s.formula(String("(1-l)*a+l*m*e"), [String("l"), String("a"), String("m"), String("e")], [share, made, mu, unit])
    if how == "sch":
        var z2 = s.p.div(s.p.mul(x, x), own)
        var row = s.p.sum(z2, [1])
        var fours = s.p.sub(s.p.sum(s.p.mul(row, row), [2]), s.p.sum(s.p.mul(z2, z2), [1, 2]))
        var r2 = s.p.sub(s.p.sum(s.p.mul(correlation, correlation), [1, 2]), s.p.full([1, 1, 1], Float32(c)))
        var gamma = s.formula(String("P=gt(r,0);G=(f-n*r)/(n*(n-1)*where(P,r,1));where(P,where(lt(G,0),0,where(gt(G,1),1,G)),0)"),
                              [String("f"), String("r"), String("n")], [fours, r2, n])
        return s.formula(String("n/(n-1)*a*where(eq(e,1),1,1-g)"), [String("n"), String("a"), String("e"), String("g")],
                         [n, made, unit, gamma])
    # the M-estimators: C <- sum phi(d) x x' / t, d = x' C^-1 x, each epoch's until it has arrived
    var slope = s.constant(1.0 / Float64(c))
    var base = s.constant(0.0)
    if how == "stu":
        slope = s.constant(2.0 / (2.0 * Float64(c) + 5.0))
        base = s.constant(5.0 / (2.0 * Float64(c) + 5.0))
    elif how == "hub":
        var knee = s.formula(String("gammaincinv(0.5*d,0.9)"), [String("d")], [d])
        base = s.hold(s.formula(String("gammainc(0.5*(d+1),k)+k*(1-0.9)/d"), [String("d"), String("k")], [d, knee]))
        slope = s.p.div(base, s.hold(knee))
    elif how != "tyl":
        return -1
    var state = made
    var done = s.p.full([epochs, 1, 1], Float32(0))
    var by: List[String] = [String("d"), String("s"), String("b")]
    var text = String("where(gt(d*s,b),d*s,b)") if how == "hub" else String("d*s+b")
    for _ in range(_FIXED_STEPS):  # small-loop(the estimator's steps, as many as the function takes at most)
        var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [state, x], [epochs, c, t])
        var far = s.p.sum(s.p.mul(solved, x), [1])
        var weighed = s.p.div(x, s.formula(text, by, [far, slope, base]))
        var next = s.p.scale(s.p.matmul(weighed, s.p.transpose(x)), Float32(1.0 / Float64(t)))
        var step = s.hold(s.p.sub(next, state))
        var held = s.hold(state)
        var moved = s.p.sum(s.p.mul(step, step), [1, 2])
        var size = s.p.sum(s.p.mul(held, held), [1, 2])
        var here = s.formula(String("le(m,") + _FIXED_NEAR + "*s)", [String("m"), String("s")], [moved, size])
        state = s.p.pick(done, state, next)
        done = s.most_of(done, here)
    if how == "tyl":
        var trace = s.p.sum(s.p.mul(state, unit), [1, 2])
        return s.p.scale(s.p.div(state, trace), Float32(c))
    return state


# ================================================================================================ bins kept and put back
def _analytic_plane(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("x"))
    if x < 0 or not call.complex:
        return -1
    if s.p.rank(x) < 2:
        x = s.p.reshape(x, [1, s.p.shapes[x].count()])
    var rank = s.p.rank(x)
    var axes = call.whole_list("axes")
    if len(axes) == 0:
        axes = [-2, -1]
    var lengths = call.whole_list("N")
    if len(axes) != 2 or len(lengths) > 2:
        return -1
    var made = Pair(1, x, -1)
    for i in range(2):  # small-loop(the two axes)
        var axis = axes[i] if axes[i] >= 0 else axes[i] + rank
        if axis < 0 or axis >= rank:
            return -1
        var n = s.p.dim(made.re, axis)
        if len(lengths) > 0:
            n = lengths[i] if len(lengths) == 2 else lengths[0]
        # (zeros past the end, or fewer samples; an even length's unpaired frequency is left out, as SciPy's)
        var re = s.p.fit(made.re, axis, n)
        var im = s.p.fit(made.im, axis, n) if made.im >= 0 else -1
        var dims = s.p.dims(re)
        var bins = _Bins()
        for k in range((n + 1) // 2):  # small-loop(the positive frequencies, once per binding)
            bins.add(k, k, 2.0 if k > 0 else 1.0)
        var lines = Pair(1, _as_lines(s, re, axis), _as_lines(s, im, axis) if im >= 0 else -1)
        var moved = _through_bins(s, lines, n, n, bins)
        if moved.n == 0:
            return -1
        made = Pair(1, _from_lines(s, moved.re, dims, axis), _from_lines(s, moved.im, dims, axis))
    return pair_answer(s, call, Pair(call.out_shape.count() // 2, s.p.line(made.re), s.p.line(made.im)))


def _envelope(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var z = s.arg(String("z"))
    if z < 0:
        return -1
    var pairs = call.in_complex[call.array(String("z"))]
    var parts = Pair(1, z, -1)
    if pairs:
        parts = Pair(1, s.p.pair_part(z, 0), s.p.pair_part(z, 1))
    var dims = s.p.dims(parts.re)
    var axis = _axis_at(call, -1, len(dims))
    if axis < 0:
        return -1
    var n = dims[axis]
    var num = call.whole("n_out", n)
    var lo = call.whole("bp_low", 1)
    if call.named("bp_low") and call.at("bp_low") < 0:
        lo = -(n // 2)
    var hi = call.whole("bp_high", (n + 1) // 2)
    var band = _Bins()
    for f in range(lo, min(hi, lo + num)):  # small-loop(the band's bins, once per binding)
        if pairs:
            band.add(f, f - lo, 1.0)
        elif 2 * (f if f >= 0 else n + f) <= n:
            band.add(f, f - lo, 2.0 if f > 0 else 1.0)
    var lines = Pair(1, _as_lines(s, parts.re, axis), _as_lines(s, parts.im, axis) if pairs else -1)
    var shown = _through_bins(s, lines, n, num, band)
    if shown.n == 0:
        return -1
    var size = s.p.add(s.p.mul(shown.re, shown.re), s.p.mul(shown.im, shown.im))
    if not call.truth("squared", False):
        size = s.p.sqrt(size)
    var level = _from_lines(s, size, dims, axis)
    var how = call.text("residual", String("lowpass"))
    if call.named("residual") and call.at("residual") < 0:
        return level
    # the bins outside the band, in the transform of `num` values (signal/spectral_work.mojo `_resampled`)
    var rest = _Bins()
    var m = min(n, num)
    var least = 0 if not pairs else -((m - 1) // 2)
    for f in range(least, m // 2 + 1):  # small-loop(the bins both lengths hold, once per binding)
        var unpaired = m % 2 == 0 and 2 * f == m
        var here = f if 2 * f < n else f - n
        var kept = here < lo or (how == "all" and here >= hi)
        if not pairs:
            if kept:
                rest.add(f, f, 1.0 if f == 0 or (unpaired and num >= n) else 2.0)
        elif not unpaired:
            if kept:
                rest.add(f, f, 1.0)
        elif num > n:
            if kept:
                rest.add(f, f, 0.5)
                rest.add(f, -f, 0.5)
        else:
            if kept:
                rest.add(f, f, 1.0)
            if num < n and (-f < lo or (how == "all" and -f >= hi)):
                rest.add(-f, f, 1.0)
    var below: Pair
    if len(rest.source) == 0:
        below = Pair(1, s.p.scale(size, Float32(0)), s.p.scale(size, Float32(0)))
    else:
        below = _through_bins(s, lines, n, num, rest)
        if below.n == 0:
            return -1
    var first = _from_lines(s, below.re, dims, axis)
    var both = s.p.dims(level)
    both.insert(0, 1)
    var stacked = s.p.join([s.p.reshape(level, both), s.p.reshape(first, both)], 0)
    if not call.complex:
        return stacked
    var second = _from_lines(s, below.im, dims, axis)
    var other = s.p.join([s.p.reshape(s.p.scale(level, Float32(0)), both), s.p.reshape(second, both)], 0)
    return pair_answer(s, call, Pair(call.out_shape.count() // 2, s.p.line(stacked), s.p.line(other)))


# ================================================================================================ the closest dual window
def _closest_dual(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var win = pair_numbers(s, call, String("win"))
    var hop = call.whole("hop", 0)
    var m = win.n
    if m < 1 or hop < 1 or hop > m or s.arg(String("hop")) >= 0 or call.output > 1:
        return -1
    var wished = Pair(m, s.p.full([m], Float32(1)), s.p.full([m], Float32(0)))
    if s.arg(String("desired_dual")) >= 0:
        wished = pair_numbers(s, call, String("desired_dual"))
        if wished.n != m:
            return -1
    var rows = (m + hop - 1) // hop
    var room = rows * hop - m
    # the sums over the samples a whole number of steps apart, read back at every sample
    var power = _combed(s, s.p.add(s.p.mul(win.re, win.re), s.p.mul(win.im, win.im)), rows, hop, room, m)
    var dual = pair_times(s, win, s.p.reciprocal(power))
    var turned = Pair(m, win.re, s.p.scale(win.im, Float32(-1)))
    var product = pair_mul(s, turned, wished)
    var cross = Pair(m, _combed(s, product.re, rows, hop, room, m), _combed(s, product.im, rows, hop, room, m))
    var part = pair_mul(s, dual, cross)
    var factor = Pair(1, s.constant(1.0), s.constant(0.0))
    if call.truth("scaled", True):
        var against = pair_mul(s, Pair(m, part.re, s.p.scale(part.im, Float32(-1))), dual)
        var size = s.total(s.p.add(s.p.mul(part.re, part.re), s.p.mul(part.im, part.im)))
        factor = Pair(1, s.p.div(s.total(against.re), size), s.p.div(s.total(against.im), size))
    if call.output == 1:
        return pair_answer(s, call, factor)
    return pair_answer(s, call, pair_add(s, dual, pair_mul(s, pair_sub(s, wished, part), factor)))


def _combed(mut s: RuleStatement, line: Int, rows: Int, hop: Int, room: Int, m: Int) raises -> Int:
    var table = s.p.reshape(s.p.pad(line, 0, 0, room), [rows, hop])
    var sums = _spread(s.p, s.p.sum(table, [0]), [rows, hop])
    return s.p.narrow(s.p.line(sums), 0, 0, m)
