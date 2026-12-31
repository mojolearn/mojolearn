# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRANSFORMS THAT ARE OBJECTS, AS FORMULAS OF WHAT THEIR METHODS TAKE (lane w1246, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): scipy.signal's CZT, ZoomFFT and ShortTimeFFT. A method is a function of the object's stored
numbers and its own arguments, so the gradient passes in both.

  czt_apply, zoom_fft_apply   X_k = sum_n x_n a^-n w^(n k): x times the transform of the unit vectors; with Z the transform of n x_n,
                              dX_k = Z_k (k dw / w - da / a), and for zoom_fft dX_k = -2 pi i Z_k d(f_k / fs)
  czt_apply_points            a w^-k: signal/rules_forms.mojo `spiral`; zoom_fft_apply_points: exp(2 pi i f_k / fs)
  short_time_fft, stft_from_  the window, scaled to a spectrum, and its dual, w over the sum of |w|^2 at every step
  dual, stft_scaled
  short_time_stft,            S[q, p] = sum_i x[k_p + i] conj(w_i) exp(-2 pi i f_q (i - r) / mfft), the signal padded past its ends, each slice less
  short_time_spectrogram      its line; |S|^2, or S_x conj(S_y)
  short_time_istft            the slices' inverse transforms times the dual window, each sample the sum of the slices over it

AN OBJECT'S SETTINGS (hop, fs, mfft, mode, scaling, phase) reach its methods as an array, whose numbers a rule does not see when it is
bound: the slices' places, the frequencies and the padding are computed in the program from them. That array holds whole numbers and
codes beside fs: no gradient passes in it, and it is refused by its name.
CARE: signal/rules_roots.mojo's; nothing loops over samples or slices. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _add_at, _counting, _from_last, _index, _spread
from autograd.rule_text import rule_cut, rule_row
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number that enters the gradient's bits
from signal.rules_forms import spiral
from signal.rules_roots import (
    Pair, given_setting, pair_answer, pair_div, pair_given, pair_held, pair_mul, pair_numbers, pair_sub, pair_times,
    served_beside, setting,
)
from signal.rules_signal2 import _value_text
from signal.rules_spectra import _as_lines, _axis_at, _from_lines, waves_over

#: the rule's number in the family's table (signal/rule_rows_signal.mojo)
comptime FN_RULE_OBJECTS = 20417

#: the functions, and what a refusal says each serves (tools/ops/rule_readers.py reads the arguments from it)
comptime OBJECTS_SERVES: StaticString = """
signal.czt_apply|x, w and a
signal.czt_apply_points|w and a
signal.zoom_fft_apply|x, fn and fs
signal.zoom_fft_apply_points|fn and fs
signal.short_time_fft|win and dual_win
signal.stft_from_dual|dual_win
signal.stft_from_win_equals_dual|desired_win
signal.stft_scaled|win and dual_win
signal.short_time_stft|x and win
signal.short_time_spectrogram|x, y and win
signal.short_time_istft|S, win and dual_win
"""

comptime _MOST_NUMBERS = 67108864


def fn_objects_find(name: String) raises -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(OBJECTS_SERVES, name, row) < 0:
        return -1
    return FN_RULE_OBJECTS


def fn_objects_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(OBJECTS_SERVES, name, row) < 0:
        return String("")
    return String(". Its rule serves ") + rule_cut(row, ord("|"))[1]


def fn_objects_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    var made = -1
    if name == "czt_apply" or name == "zoom_fft_apply":
        made = _chirped(call, s, name == "zoom_fft_apply")
    elif name == "czt_apply_points":
        made = spiral(call, s)
    elif name == "zoom_fft_apply_points":
        made = _arc(call, s)
    elif name == "short_time_istft":
        made = _put_back(call, s)
    elif name.startswith("short_time_") and name != "short_time_fft":
        made = _slices(call, s, name == "short_time_spectrogram")
    else:
        made = _windows(call, s, name)
    return -1 if made < 0 else served_beside(s, made, OBJECTS_SERVES, call.name)


# ================================================================================================ the chirp transforms
def _places(call: RuleCall, mut s: RuleStatement, m: Int) raises -> Int:
    """f_k / fs of zoom_fft's m frequencies: fn (0 and it, for one number) in m steps, the last one f2 with `endpoint`."""
    var f = setting(s, call, String("fn"), 1.0)
    var count = s.p.dim(f, 0)
    if count > 2:
        return -1
    var first = s.p.narrow(f, 0, 0, 1) if count == 2 else s.constant(0.0)
    var last = s.p.narrow(f, 0, count - 1, 1)
    var steps = Float64(max(m - 1, 1) if call.truth("endpoint", False) else m)
    var names: List[String] = [String("a"), String("b"), String("k"), String("r"), String("n")]
    return s.formula(String("(a+k*(b-a)/n)/r"), names,
                     [first, last, _counting(s.p, m), setting(s, call, String("fs"), 2.0), s.constant(steps)])


def _chirped(call: RuleCall, mut s: RuleStatement, zoom: Bool) raises -> Int:
    var x = s.arg(String("x"))
    if x < 0 or not call.complex or s.arg(String("n")) >= 0 or s.arg(String("m")) >= 0:
        return -1
    var pairs = call.in_complex[call.array(String("x"))]
    var parts = Pair(1, x, -1)
    if pairs:
        parts = Pair(1, s.p.pair_part(x, 0), s.p.pair_part(x, 1))
    var dims = s.p.dims(parts.re)
    var axis = _axis_at(call, -1, len(dims))
    if axis < 0:
        return -1
    var n = dims[axis]
    var m = call.out_shape.d[axis]
    if n > _MOST_NUMBERS // (2 * m):
        return -1
    # the transform of each unit vector: row j holds a^-j w^(j k)
    var args: List[Int] = [s.p.pattern(n, RULE_EQ)]
    var members = rule_mark(String("x"), 0) + ", \"m\": " + String(m)
    if zoom:
        members += ", \"fs\": " + _held_value(call, s, String("fs"), args, String("2"))
        members += ", \"fn\": " + _held_value(call, s, String("fn"), args, String("1.0"))
        members += ", \"endpoint\": " + (String("true") if call.truth("endpoint", False) else String("false"))
    else:
        var words: List[String] = [String("w"), String("a")]
        for k in range(2):  # small-loop(the ratio and the first point)
            var at = s.arg(words[k])
            if at >= 0:
                args.append(s.hold(at))
                members += ", " + rule_mark(words[k], len(args) - 1, call.in_complex[call.array(words[k])])
    var table = s.p.call(String("signal.zoom_fft") if zoom else String("signal.czt"), args, members, [n, m, 2])
    var turn = Pair(1, s.p.pair_part(table, 0), s.p.pair_part(table, 1))
    var lines = Pair(1, _as_lines(s, parts.re, axis), _as_lines(s, parts.im, axis) if pairs else -1)
    var made = _by_table(s, lines, turn)
    # what moves with the points: the transform of n x_n
    var place = s.p.reshape(_counting(s.p, n), [1, n])
    var held = Pair(1, s.p.mul(s.hold(lines.re), place), s.p.mul(s.hold(lines.im), place) if pairs else -1)
    var slope = -1
    var across = -1
    var k = _counting(s.p, m)
    if zoom:
        if s.arg(String("fn")) >= 0 or s.arg(String("fs")) >= 0:
            var at = _places(call, s, m)
            if at < 0:
                return -1
            slope = s.p.full([m], Float32(0))
            across = s.p.scale(s.p.sub(at, s.hold(at)), Float32(-6.283185307179586))
    else:
        var share = Pair(m, s.p.full([m], Float32(0)), s.p.full([m], Float32(0)))
        if s.arg(String("w")) >= 0:
            var w = pair_given(s, call, String("w"))
            var still = pair_held(s, w)
            var part = pair_div(s, pair_sub(s, w, still), still)
            share = Pair(m, s.p.mul(part.re, k), s.p.mul(part.im, k))
        if s.arg(String("a")) >= 0:
            var a = pair_given(s, call, String("a"))
            var still = pair_held(s, a)
            share = pair_sub(s, share, pair_div(s, pair_sub(s, a, still), still))
        slope = share.re
        across = share.im
    if slope >= 0:
        var more = pair_mul(s, _by_table(s, held, turn), Pair(m, slope, across))
        made = Pair(1, s.p.add(made.re, more.re), s.p.add(made.im, more.im))
    var re = _from_lines(s, made.re, dims, axis)
    var im = _from_lines(s, made.im, dims, axis)
    return pair_answer(s, call, Pair(call.out_shape.count() // 2, s.p.line(re), s.p.line(im)))


def _held_value(call: RuleCall, mut s: RuleStatement, name: String, mut args: List[Int], default: String) raises -> String:
    """The JSON of setting `name` for a call that no gradient passes: as the caller wrote it, or its tensor."""
    var at = s.arg(name)
    if at < 0:
        return _value_text(call, name, default)
    var line = s.hold(at)
    if s.p.shapes[at].count() == 1:
        line = s.p.reshape(line, List[Int]())
    args.append(line)
    return String("{\"@value\": ") + String(len(args) - 1) + "}"


def _by_table(mut s: RuleStatement, x: Pair, turn: Pair) raises -> Pair:
    """The lines x (lines, n), real (im -1) or complex, times the complex table (n, m)."""
    var re = s.p.matmul(x.re, turn.re)
    var im = s.p.matmul(x.re, turn.im)
    if x.im >= 0:
        re = s.p.sub(re, s.p.matmul(x.im, turn.im))
        im = s.p.add(im, s.p.matmul(x.im, turn.re))
    return Pair(1, re, im)


def _arc(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var m = call.out_shape.count() // 2
    if not call.complex or m < 1:
        return -1
    var at = _places(call, s, m)
    if at < 0:
        return -1
    var turn = String("W=t;6.283185307179586*(W-floor(W))")
    var angle = s.formula(turn, [String("t")], [at])
    return pair_answer(s, call, Pair(m, s.cos(angle), s.sin(angle)))


# ================================================================================================ the windows
def _dual_of(mut s: RuleStatement, win: Pair, hop: Int) raises -> Pair:
    """The canonical dual window: each sample over the sum of |w|^2 at the samples a whole number of steps `hop` (one value) away."""
    return pair_times(s, win, s.p.reciprocal(_combs(s, win, hop)))


def _combs(mut s: RuleStatement, win: Pair, hop: Int) raises -> Int:
    """That sum at each sample."""
    var m = win.n
    var place = s.formula(String("i-h*floor(i/h)"), [String("i"), String("h")], [_counting(s.p, m), hop])
    var power = s.p.add(s.p.mul(win.re, win.re), s.p.mul(win.im, win.im))
    var sums = _add_at(s.p, [m], [place], [m], power)
    return _index(s.p, sums, [place], [m])


def _scale_of(mut s: RuleStatement, win: Pair, how: String, rate: Int) raises -> Int:
    """What scales a window to a 'magnitude' or a 'psd' spectrum."""
    if how == "psd":
        var power = s.total(s.p.add(s.p.mul(win.re, win.re), s.p.mul(win.im, win.im)))
        return s.p.reciprocal(s.p.sqrt(s.p.mul(power, rate)))
    var re = s.total(win.re)
    var im = s.total(win.im)
    return s.p.reciprocal(s.p.sqrt(s.p.add(s.p.mul(re, re), s.p.mul(im, im))))


def _windows(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """An object's window (output 0), its dual (1) and its two factors (16, 17); its other fields are places and sizes."""
    var from_dual = name == "stft_from_dual"
    var scaled = name == "stft_scaled"
    var equal = name == "stft_from_win_equals_dual"
    var win = pair_numbers(s, call, String("dual_win") if from_dual else (String("desired_win") if equal else String("win")))
    if win.n < 1 or not (call.output < 2 or call.output == 16 or call.output == 17) or s.arg(String("fs")) >= 0 or s.arg(String("hop")) >= 0:
        return -1
    var hop: Int
    var rate: Int
    var how: String
    var before = s.constant(0.0)
    if scaled:
        var held = s.arg(String("settings"))
        if held < 0 or s.p.shapes[held].count() != 7:
            return -1
        held = s.hold(s.p.line(held))
        hop = s.p.narrow(held, 0, 0, 1)
        rate = s.p.narrow(held, 0, 1, 1)
        before = s.p.narrow(held, 0, 4, 1)
        how = call.text("scaling", String(""))
    else:
        hop = s.constant(Float64(call.whole("hop", 1)))
        rate = s.constant(call.real("fs", 1.0))
        how = call.text("scale_to", String(""))
    var dual: Pair
    var name_dual = String("dual_win")
    if from_dual:
        dual = win.copy()
        win = _dual_of(s, dual, hop)
    elif equal:  # (the window that is its own dual: over the root of the same sum)
        win = pair_times(s, win, s.p.reciprocal(s.p.sqrt(_combs(s, win, hop))))
        dual = win.copy()
    elif s.arg(name_dual) >= 0 and s.p.shapes[s.arg(name_dual)].count() > 0:
        dual = pair_given(s, call, name_dual)
        if dual.n != win.n:
            return -1
    else:
        dual = _dual_of(s, win, hop)
    if how == "magnitude" or how == "psd":
        var by = _scale_of(s, win, how, rate)
        if scaled:  # (a window that has this scale already stays)
            var code = s.constant(1.0 if how == "magnitude" else 2.0)
            by = s.p.pick(s.p.compare(RULE_EQ, before, code), s.constant(1.0), by)
        win = pair_times(s, win, by)
        dual = pair_div(s, dual, Pair(1, by, s.constant(0.0)))
    elif how == "unitary" and equal:
        var root = dsqrt64(Float64(call.whole("mfft", win.n)))
        win = pair_times(s, win, s.constant(1.0 / root))
        dual = pair_times(s, dual, s.constant(root))
    elif how != "":
        return -1
    if call.output < 2:
        return pair_answer(s, call, win.copy() if call.output == 0 else dual.copy())
    var asked = String("magnitude") if call.output == 16 else String("psd")
    if how == asked:
        return s.constant(1.0)
    return _scale_of(s, win, asked, rate)


# ================================================================================================ the slices
struct _Plan(Movable):
    """The object's numbers as values of the program: hop, mfft, mode, scaling, the roll of a slice's samples and the first slice."""
    var hop: Int
    var mfft: Int
    var mode: Int
    var scaling: Int
    var roll: Int
    var first: Int

    def __init__(out self):
        self.hop = -1
        self.mfft = -1
        self.mode = -1
        self.scaling = -1
        self.roll = -1
        self.first = -1


def _planned(mut s: RuleStatement, win: Pair) raises -> _Plan:
    """The settings read; hop -1 where they are not there. The first slice (signal/short_fft_fn.mojo `before`): as many steps before
    the signal as touch its start, none where the window's end is zeros."""
    var made = _Plan()
    var held = s.arg(String("settings"))
    if held < 0 or s.p.shapes[held].count() != 7:
        return made^
    held = s.hold(s.p.line(held))
    made.hop = s.p.narrow(held, 0, 0, 1)
    made.mfft = s.p.narrow(held, 0, 2, 1)
    made.mode = s.p.narrow(held, 0, 3, 1)
    made.scaling = s.p.narrow(held, 0, 4, 1)
    var m = win.n
    var middle = s.constant(Float64(m // 2))
    var size = s.constant(Float64(m))
    made.roll = s.formula(String("S=p+c;where(eq(g,0),0,S-m*floor(S/m))"), [String("g"), String("p"), String("c"), String("m")],
                          [s.p.narrow(held, 0, 5, 1), s.p.narrow(held, 0, 6, 1), middle, size])
    var there = s.formula(String("where(eq(a,0)*eq(b,0),-1,i)"), [String("a"), String("b"), String("i")],
                          [s.hold(win.re), s.hold(win.im), _counting(s.p, m)])
    var last = s.p.largest(there, [0])
    made.first = s.formula(String("where(lt(l,m-c-h),0,floor(-(m-c)/h)+1)"), [String("l"), String("m"), String("c"), String("h")],
                           [last, size, middle, made.hop])
    return made^


def _bins_of(mut s: RuleStatement, plan: _Plan, bins: Int) raises -> Int:
    """The frequency of each bin in its mode's order, as whole numbers."""
    return s.formula(String("where(eq(m,1),k-floor(0.5*n),k)"), [String("k"), String("m"), String("n")], [_counting(s.p, bins), plan.mode, plan.mfft])


def _pair_scale(mut s: RuleStatement, plan: _Plan, line: Int) raises -> Int:
    """What 'onesided2X' multiplies a bin by that stands for two: sqrt 2 of a 'psd', 2 otherwise."""
    return s.formula(String("where(eq(m,3)*gt(k,0)*lt(2*k,n),where(eq(c,2),1.4142135623730951,2),1)"),
                     [String("m"), String("k"), String("n"), String("c")], [plan.mode, line, plan.mfft, plan.scaling])


def _frames(call: RuleCall, mut s: RuleStatement, x: Int, start: Int, plan: _Plan, slices: Int, m: Int) raises -> Int:
    """The slices (lines, slices, m) of the lines x (lines, n), padded past their ends as the call says, each less its line."""
    var lines = s.p.dim(x, 0)
    var n = s.p.dim(x, 1)
    var steps = s.p.reshape(_counting(s.p, slices), [slices, 1])
    var within = s.p.reshape(_counting(s.p, m), [1, m])
    var place = s.formula(String("s+p*h+i"), [String("s"), String("p"), String("h"), String("i")], [start, steps, plan.hop, within])
    # the samples the padding is made of: [l, h)
    var low = s.formula(String("where(gt(s,0),s,0)"), [String("s")], [start])
    var high = s.formula(String("E=s+p*h+m;where(lt(E,n),E,n)"), [String("s"), String("p"), String("h"), String("m"), String("n")],
                         [start, s.constant(Float64(slices)), plan.hop, s.constant(Float64(m)), s.constant(Float64(n))])
    var pad = call.text("padding", String("zeros"))
    var names: List[String] = [String("k"), String("l"), String("h")]
    var args: List[Int] = [place, low, high]
    var inside = s.formula(String("ge(k,l)*lt(k,h)"), names, args)
    var at: Int
    if pad == "even" or pad == "odd":
        at = s.formula(String("N=h-l-1;P=where(gt(N,0),N,1);T=floor((k-l)/P);R=k-l-T*P;l+where(gt(N,0),where(eq(T-2*floor(0.5*T),0),R,P-R),0)"),
                       names, args)
    else:
        at = s.formula(String("where(lt(k,l),l,where(ge(k,h),h-1,k))"), names, args)
    var shape: List[Int] = [slices, m]
    var turned = s.p.transpose(x)
    var made = s.p.permute(_index(s.p, turned, [s.hold(at)], shape), [2, 0, 1])
    if pad == "zeros":
        made = s.p.mul(made, inside)
    elif pad == "odd":
        # climbing by last - first with every length of the samples, turned over on the way back
        var one: List[Int] = [1]
        var first = s.p.reshape(_index(s.p, turned, [low], one), [lines, 1, 1])
        var last = s.p.reshape(_index(s.p, turned, [s.p.sub(high, s.constant(1.0))], one), [lines, 1, 1])
        var turns = s.formula(String("N=h-l-1;where(gt(N,0),floor((k-l)/where(gt(N,0),N,1)),0)"), names, args)
        made = s.formula(String("where(eq(i,1),v,where(eq(t-2*floor(0.5*t),0),v+t*(b-a),2*b-v+(t-1)*(b-a)))"),
                         [String("i"), String("v"), String("t"), String("a"), String("b")], [inside, made, turns, first, last])
    var trend = call.text("detr", String(""))
    if trend == "":
        return made
    made = s.p.sub(made, s.mean(made, [2]))
    if trend.startswith("l") and m > 1:
        var line = s.p.reshape(s.p.add(_counting(s.p, m), s.constant(-0.5 * Float64(m - 1))), [1, 1, m])
        var slope = s.p.div(s.p.sum(s.p.mul(made, line), [2]), s.p.sum(s.p.mul(line, line), [2]))
        made = s.p.sub(made, s.p.mul(slope, line))
    return made


def _seen_slices(call: RuleCall, mut s: RuleStatement, name: String, win: Pair, plan: _Plan, axis: Int, bins: Int, slices: Int,
                 mut dims: List[Int]) raises -> Pair:
    """S (lines, slices, bins) of the signal argument `name`."""
    var x = s.arg(name)
    var pairs = call.in_complex[call.array(name)]
    var parts = Pair(1, x, -1)
    if pairs:
        parts = Pair(1, s.p.pair_part(x, 0), s.p.pair_part(x, 1))
    dims = s.p.dims(parts.re)
    var m = win.n
    var lead = plan.first
    if call.at("p0") >= 0:
        lead = s.constant(Float64(call.whole("p0", 0)))
    var start = s.formula(String("p*h-c+o"), [String("p"), String("h"), String("c"), String("o")],
                          [lead, plan.hop, s.constant(Float64(m // 2)), s.constant(Float64(call.whole("k_offset", 0)))])
    var frame = Pair(1, _frames(call, s, _as_lines(s, parts.re, axis), start, plan, slices, m), -1)
    if pairs:
        frame.im = _frames(call, s, _as_lines(s, parts.im, axis), start, plan, slices, m)
    # times conj(w) exp(-2 pi i f (i - r) / mfft): the table (m, bins)
    var line = _bins_of(s, plan, bins)
    var turn = waves_over(s, s.p.sub(_counting(s.p, m), plan.roll), line, plan.mfft)
    var wave = Pair(1, turn.re, s.p.scale(turn.im, Float32(-1)))
    var column = Pair(1, s.p.reshape(win.re, [m, 1]), s.p.reshape(s.p.scale(win.im, Float32(-1)), [m, 1]))
    return pair_times(s, _by_table(s, frame, pair_mul(s, wave, column)), _pair_scale(s, plan, line))


def _slices(call: RuleCall, mut s: RuleStatement, power: Bool) raises -> Int:
    var win = pair_numbers(s, call, String("win"))
    if win.n < 1 or s.arg(String("x")) < 0:
        return -1
    var plan = _planned(s, win)
    var shape = call.out_shape.dims()
    if call.complex:
        _ = shape.pop()
    var axis = _axis_at(call, -1, len(shape) - 1)
    if plan.hop < 0 or axis < 0:
        return -1
    var bins = shape[axis]
    var slices = shape[len(shape) - 1]
    if win.n > _MOST_NUMBERS // max(bins, slices):
        return -1
    var dims = List[Int]()
    var seen = _seen_slices(call, s, String("x"), win, plan, axis, bins, slices, dims)
    if not power:
        return pair_answer(s, call, Pair(call.out_shape.count() // 2, s.p.line(_laid(s, seen.re, dims, axis)),
                                         s.p.line(_laid(s, seen.im, dims, axis))))
    if s.arg(String("y")) < 0:
        return _laid(s, s.p.add(s.p.mul(seen.re, seen.re), s.p.mul(seen.im, seen.im)), dims, axis)
    var other = _seen_slices(call, s, String("y"), win, plan, axis, bins, slices, dims)
    var both = pair_mul(s, seen, Pair(1, other.re, s.p.scale(other.im, Float32(-1))))
    return pair_answer(s, call, Pair(call.out_shape.count() // 2, s.p.line(_laid(s, both.re, dims, axis)),
                                     s.p.line(_laid(s, both.im, dims, axis))))


def _laid(mut s: RuleStatement, y: Int, dims: List[Int], axis: Int) raises -> Int:
    """The lines' slices y (lines, slices, bins) with the bins in the axis's place and the slices last."""
    var lead = List[Int]()
    for k in range(len(dims)):  # small-loop(the signal's axes)
        if k != axis:
            lead.append(dims[k])
    lead.append(s.p.dim(y, 1))
    lead.append(s.p.dim(y, 2))
    return _from_last(s.p, s.p.reshape(y, lead), axis)


def _put_back(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """istft: sample k is the sum over the slices p of dual[w] z_p[w], w = k - p hop + m // 2, z_p the inverse transform of slice p."""
    var given = s.arg(String("S"))
    var win = pair_numbers(s, call, String("win"))
    if given < 0 or win.n < 1:
        return -1
    var plan = _planned(s, win)
    var bin_parts = Pair(1, given, -1)
    if call.in_complex[call.array(String("S"))]:
        bin_parts = Pair(1, s.p.pair_part(given, 0), s.p.pair_part(given, 1))
    var rank = s.p.rank(bin_parts.re)
    var f_axis = call.whole("f_axis", -2)
    var t_axis = call.whole("t_axis", -1)
    f_axis += rank if f_axis < 0 else 0
    t_axis += rank if t_axis < 0 else 0
    if plan.hop < 0 or rank < 2 or f_axis == t_axis or min(f_axis, t_axis) < 0 or max(f_axis, t_axis) >= rank:
        return -1
    var dual: Pair
    if s.arg(String("dual_win")) >= 0 and s.p.shapes[s.arg(String("dual_win"))].count() > 0:
        dual = pair_given(s, call, String("dual_win"))
        if dual.n != win.n:
            return -1
    else:
        dual = _dual_of(s, win, plan.hop)
    var m = win.n
    var order = List[Int]()
    var lead = List[Int]()
    for k in range(rank):  # small-loop(the array's axes)
        if k != f_axis and k != t_axis:
            order.append(k)
            lead.append(s.p.dim(bin_parts.re, k))
    order.append(t_axis)
    order.append(f_axis)
    var slices = s.p.dim(bin_parts.re, t_axis)
    var bins = s.p.dim(bin_parts.re, f_axis)
    var lines = s.p.shapes[bin_parts.re].count() // max(slices * bins, 1)
    var place = f_axis if f_axis < rank - 1 else t_axis
    var shape = call.out_shape.dims()
    if call.complex:
        _ = shape.pop()
    if lines < 1 or place >= len(shape) or m > _MOST_NUMBERS // max(bins, slices):
        return -1
    var count = shape[place]
    # the slices' values at their own samples: exp(2 pi i f (w - r) / mfft) / mfft, the bins of a one-sided spectrum that stand for two
    # twice, less what 'onesided2X' put on them; the real part then
    var line = _bins_of(s, plan, bins)
    var turn = waves_over(s, line, s.p.sub(_counting(s.p, m), plan.roll), plan.mfft)
    var weight = s.formula(String("where(ge(m,2)*gt(k,0)*lt(2*k,n),2,1)/n"), [String("m"), String("k"), String("n")], [plan.mode, line, plan.mfft])
    weight = s.p.div(weight, _pair_scale(s, plan, line))
    var seen = Pair(1, s.p.mul(s.p.reshape(s.p.permute(bin_parts.re, order), [lines, slices, bins]), weight), -1)
    if bin_parts.im >= 0:
        seen.im = s.p.mul(s.p.reshape(s.p.permute(bin_parts.im, order), [lines, slices, bins]), weight)
    var values = _by_table(s, seen, turn)
    var one_sided = not call.complex
    var made = pair_mul(s, values, dual)
    if one_sided:
        made = Pair(1, s.p.mul(values.re, dual.re), -1)
    # where each lands: k = p hop + w - m // 2 - k0, one place more for what falls outside
    var names: List[String] = [String("p"), String("q"), String("h"), String("w"), String("c"), String("n")]
    var target = s.formula(String("K=(p+q)*h+w-c;where(ge(K,0)*lt(K,n),K,n)"), names,
                           [s.p.reshape(_counting(s.p, slices), [slices, 1]), plan.first, plan.hop, s.p.reshape(_counting(s.p, m), [1, m]),
                            s.constant(Float64(m // 2 + call.whole("k0", 0))), s.constant(Float64(count))])
    var wide: List[Int] = [slices, m]
    var parts = List[Int]()
    for side in range(1 if one_sided else 2):  # small-loop(the parts)
        var rows = s.p.permute(made.re if side == 0 else made.im, [1, 2, 0])
        var sums = _add_at(s.p, [count + 1, lines], [target], wide, rows)
        var y = s.p.reshape(s.p.transpose(s.p.narrow(sums, 0, 0, count)), _with_last(lead, count))
        parts.append(_from_last(s.p, y, place))
    if one_sided:
        return parts[0]
    return pair_answer(s, call, Pair(call.out_shape.count() // 2, s.p.line(parts[0]), s.p.line(parts[1])))


def _with_last(lead: List[Int], count: Int) -> List[Int]:
    var dims = lead.copy()
    dims.append(count)
    return dims^
