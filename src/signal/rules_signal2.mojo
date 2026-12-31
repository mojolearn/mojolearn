# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE OTHER LINEAR MAPS OF scipy.signal AND THE POWERS MADE FROM THEM (lane w917, 2026-12-25;
~/mojolearn-evidence/w904/tasks.md, task R3): zero-phase filters, 2-D convolutions, resampling, detrending, the analytic
signal, short-time transforms and spectral densities, the chirp transform, smoothing and wavelets. As in
signal/rules_linear.mojo a map y = A x has the gradient A^T G, and A^T is made of the library's own functions as
nodes and the session's operations: no rule holds a matrix of the signal's size, a filter's taps or a window of its own.
Every map is a filter, a transform or a sum after an EXTENSION of the signal past its ends, so `_unextend`, the adjoint of
each extension, stands once.

A SIGNAL here is its lines along the axis, (lines, n) (`_rows`, `_unrows`).

THE EXTENSIONS, x of n samples, t < 0 or t >= n (`_unextend` adds what the forward read there to the sample it was read
from; to any distance): zeros; the end sample; period n; the half-sample mirror, period 2 n, its images of one sign or of
alternating signs; the whole-sample mirror, period 2 n - 2; the odd one 2 x_end - (whole-sample mirror), which is the line
through both end samples plus the whole-sample mirror, its images of alternating signs, of what is left; the line through the last two.

THE RULES (^T: the adjoint; R: read backwards)
  filtfilt, sosfiltfilt    y = crop R S R S ext x, S u = F (u - u_0) + g u_0: the filter F from rest and its gain at a constant,
                           g = sum b / sum a, which is what lfilter_zi's states do. S^T v = R F R v, plus at the first sample
                           <s, v>, s the filter's answer to those states alone. d b, d a: lfilter's sums over u - u_0 and
                           F (u - u_0), and (u_0 sum v) / sum a times 1 and -g. The default extension of sosfiltfilt is 3 samples
                           shorter for each section whose b2 and a2 are 0, which only the numbers say: the rule takes the longest
                           one and holds the first value over what is too long (a filter in its steady state stays there)
  decimate                 every q-th sample of sosfiltfilt or sosfilt by signal.cheby1's sections, or upfirdn by signal.firwin's
                           taps: G laid on the samples kept, then that filter's adjoint
  upfirdn, resample_poly   y_m = sum h[m down - j up] x_j: upfirdn of G by h backwards with up and down exchanged, read from the
                           place of j = 0; d h_k = sum G[m] x[(m down - k) / up]
  convolve2d, correlate2d  G correlated (convolved) with in2, then the edges' adjoint on each axis; d in2 = the extended in1
                           correlated with G; d fillvalue = the first of these summed past the edges
  sepfir2d                 the columns' filter read backwards, then the rows', each with its mirrored edges; d hrow, d hcol
  resample                 irfft^T, the unpaired frequency's weight, the window, rfft^T (complex values: the two-sided forms)
  detrend                  x less its projection on the lines: symmetric, its own adjoint
  hilbert                  x + i H x, H^T = -H: Re G - Im hilbert(Im G)
  stft                     rfft^T of each segment, the window, the segment's trend, overlapped and added, the boundary's adjoint
  istft                    G over the norm, cut into segments, the window, irfft^T
  welch, periodogram,      P = c mean_s |Z_s|^2 (one-sided: twice between the ends), Z the spectra of the segments, which the
  spectrogram, csd         forward keeps for a recording call: d Z = 2 c G Z / S, then stft^T; csd = c mean conj(X) Y
  czt, zoom_fft            X_k = sum_n x_n a^-n w^(n k) is symmetric in n and k but for a^-n: the same transform of conj G, times
                           a^-n, conjugated
  savgol_filter            G convolved with the window's weights, then the edge's adjoint; 'interp': the end half windows by the
                           weights savgol_filter itself gives the unit vectors of one window
  dwt, wavedec             idwt of G (its filters are dwt's read backwards: the wavelet's own for an orthogonal one, rbio's
                           for bior and bior's for rbio), of coefficients with enough zeros around them to cover the
                           extension, then the mode's adjoint; wavedec: level by level
  idwt, waverec            dwt of G by the same wavelet with zeros past its ends (periodization: periodic)
  cwt                      y_s = K_s * x: G convolved with K_s backwards, K_s cwt's own answer to a unit impulse; summed over scales
  cspline1d, qspline1d,    a two-sided even filter over the half-sample mirror: a symmetric matrix, its own adjoint
  cspline2d, qspline2d, spline_filter, symiirorder1, symiirorder2

AN OUTPUT THAT DOES NOT DEPEND ON THE SIGNAL'S VALUES (the frequencies and times beside a spectrum) has the derivative 0,
and the rule says so: a mean frequency sum(f P) / sum(P) has its gradient through P.

REFUSED IN WORDS (`_refused`, before any gradient is written): filtfilt's method='gust', whose end states solve a least-squares
problem of their own; average='median' over three segments or more, an order statistic; the w and a of czt given as
tensors; a precision of a spline filter coarser than float32, whose cut-off sums are not a symmetric map; an order-0 decimate.

WIDTHS. As in rules_linear.mojo: float32, the session's width; a design's numbers are float64 until they reach a
filter, which rounds them once, as the forward's.

ONE BODY. No module of signal is imported: its filters, transforms and tables are asked for as function nodes, and the
lengths a program is built from come from core/signal_lengths.mojo, a leaf with no import and no state that signal's entry
decides by too.

WHAT A BACKWARD COSTS beside its forward: values of the size of the extended signal, of its segments or of the answer, a
fixed number of them (filtfilt with b, a or sos: two a section), on the device where the forward ran. The two that did
more than that no longer do (lane w1026): the gradient of upfirdn's h is the library's own sum over the places where a
tap meets a sample (signal.upfirdn_backward: neither signal is laid on the fine grid of up n places); and welch,
periodogram, spectrogram and csd read the spectra of their segments from the forward, which keeps them for a recording
call whose input requires a gradient (`RuleCall.kept`; core/function_call.mojo FUNCTION_KEEPS_OUTPUT) and answers them to
no other caller: the backward holds no input and runs no short-time transform.

CARE: once per node and set of shapes; the loops are over axes, sections, levels and arguments, never over samples. A call
that needs no gradient runs none of this. State: none. Unsafe memory operations: none."""
from core.json_schema_value import json_number_value
from core.member_dtypes import MEMBER_C64, MEMBER_C128, MEMBER_F64
from core.member_schema_types import SCHEMA_VALUE_NUMBERS
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, json_count, json_item, json_kind, json_member, json_number_int, json_parse,
    json_float_text, json_string, json_write, JSON_STRING,
)
# the lengths the functions decide by, in a leaf with no import: no body of signal is compiled here (its module note)
from core.signal_lengths import (
    PAD_NONE, PAD_ODD, SIG_EXT_ANTIREFLECT, SIG_EXT_ANTISYMMETRIC, SIG_EXT_CONSTANT, SIG_EXT_PERIODIC, SIG_EXT_PERIODIZATION,
    SIG_EXT_REFLECT, SIG_EXT_SMOOTH, SIG_EXT_ZERO, dwt_length, dwt_max_level, idwt_length, sig_gcd, sig_istft_lengths,
    sig_output_len, sig_pad_edge, sig_resample_cut, sig_resample_identity, sig_seg_finish, sig_seg_nperseg,
    sig_stft_geometry, wave_mode_code, wavelet_adjoint, wavelet_order, wavelet_taps,
)
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GT, RULE_LE,
)
from autograd.rankn import ShapeN
from autograd.rule_text import rule_value_text
from signal.rules_linear import rule_filter_back as _filter_back  # (the filters' one adjoint)
from x_fft.fft_rule import fft_adjoint_pass  # (the transforms' one derivative: the numbers each adjoint's node holds)

#: the rules' numbers in the table of autograd/function_rules.mojo: 8930 .. 8949
comptime FN_RULE_SIGNAL2_FIRST = 8930
comptime FN_RULE_SIGNAL2_LAST = 8949
comptime _ZERO_PHASE = 8930   # filtfilt, sosfiltfilt
comptime _DECIMATE = 8931
comptime _UPFIRDN = 8932
comptime _RESAMPLE_POLY = 8933
comptime _PLANE = 8934        # convolve2d, correlate2d
comptime _SEPARABLE = 8935    # sepfir2d
comptime _RESAMPLE = 8936
comptime _SYMMETRIC_MAP = 8937  # detrend and the spline filters
comptime _HILBERT = 8938
comptime _STFT = 8939
comptime _ISTFT = 8940
comptime _POWER = 8941        # welch, periodogram, spectrogram
comptime _CSD = 8942
comptime _CHIRP = 8943        # czt, zoom_fft
comptime _SAVGOL = 8944
comptime _DWT = 8945
comptime _IDWT = 8946
comptime _WAVEDEC = 8947
comptime _WAVEREC = 8948
comptime _CWT = 8949

# the session operation codes beside the kit's (autograd/ops_api.mojo OPS_*; the adjoints of a transform over one axis,
# autograd/spectral_session.mojo OPS_SPX_ADJOINT plus its kind; not imported: they import the tape)
comptime _OP_EXPAND = 71
comptime _OP_PAD = 73
comptime _OP_CUMSUM = 75
comptime _OP_FFT_BACK = 265
comptime _OP_IFFT_BACK = 266
comptime _OP_RFFT_BACK = 267
comptime _OP_IRFFT_BACK = 268

# the extensions (module note)
comptime _ZERO = 0
comptime _NEAREST = 1
comptime _WRAP = 2
comptime _SYMMETRIC = 3
comptime _ANTISYMMETRIC = 4
comptime _MIRROR = 5
comptime _ODD = 6
comptime _SMOOTH = 7

#: the overlap-add norm below which istft divides by 1 (signal/window_units.mojo _NOLA_FLOOR)
comptime _NOLA_FLOOR = Float32(1e-10)


def fn_signal2_find(name: String) -> Int:
    """The rule of the signal function `name`, -1 for none. Once per function node per session."""
    if not name.startswith("signal."):
        return -1
    if name == "signal.filtfilt" or name == "signal.sosfiltfilt":
        return _ZERO_PHASE
    if name == "signal.decimate":
        return _DECIMATE
    if name == "signal.upfirdn":
        return _UPFIRDN
    if name == "signal.resample_poly":
        return _RESAMPLE_POLY
    if name == "signal.convolve2d" or name == "signal.correlate2d":
        return _PLANE
    if name == "signal.sepfir2d":
        return _SEPARABLE
    if name == "signal.resample":
        return _RESAMPLE
    if name == "signal.detrend" or _spline(name):
        return _SYMMETRIC_MAP
    if name == "signal.hilbert":
        return _HILBERT
    if name == "signal.stft":
        return _STFT
    if name == "signal.istft":
        return _ISTFT
    if name == "signal.welch" or name == "signal.periodogram" or name == "signal.spectrogram":
        return _POWER
    if name == "signal.csd":
        return _CSD
    if name == "signal.czt" or name == "signal.zoom_fft":
        return _CHIRP
    if name == "signal.savgol_filter":
        return _SAVGOL
    if name == "signal.dwt":
        return _DWT
    if name == "signal.idwt":
        return _IDWT
    if name == "signal.wavedec":
        return _WAVEDEC
    if name == "signal.waverec":
        return _WAVEREC
    if name == "signal.cwt":
        return _CWT
    return -1


def fn_signal2_kept(rule: Int) -> Bool:
    """The rules that read their function's kept output (lane w1026; autograd/function_rules.mojo `fn_rule_kept`): the
    spectra of the segments, which welch, periodogram, spectrogram and csd make on their way and answer to a recording
    call."""
    return rule == _POWER or rule == _CSD


def _spline(name: String) -> Bool:
    return (name == "signal.cspline1d" or name == "signal.qspline1d" or name == "signal.cspline2d"
            or name == "signal.qspline2d" or name == "signal.spline_filter" or name == "signal.symiirorder1"
            or name == "signal.symiirorder2")


def fn_signal2_words(name: String) -> String:
    """What the rule of the signal function `name` serves, for the refusal of what it does not; empty: a function without
    a rule here. Error path only."""
    var rule = fn_signal2_find(name)
    if rule < 0:
        return String("")
    if name == "signal.filtfilt":
        return String(". Its rule serves b, a and x with method='pad'")
    if name == "signal.sosfiltfilt":
        return String(". Its rule serves sos and x")
    if rule == _UPFIRDN:
        return String(". Its rule serves h and x")
    if rule == _PLANE:
        return String(". Its rule serves in1, in2 and fillvalue, all real")
    if rule == _SEPARABLE:
        return String(". Its rule serves input, hrow and hcol")
    if rule == _CSD:
        return String(". Its rule serves x and y; a window is given by its name or its numbers, not as a tensor")
    if name == "signal.czt":
        return String(". Its rule serves x; w and a are given as numbers, not as tensors")
    if name == "signal.resample":
        return String(". Its rule serves x; a window is given by its name or its numbers and t as numbers, not as tensors")
    if rule == _IDWT:
        return String(". Its rule serves cA and cD")
    if rule == _WAVEREC:
        return String(". Its rule serves the coefficient arrays, with respect to coeffs")
    if rule == _ISTFT:
        return String(". Its rule serves Zxx; a window is given by its name or its numbers, not as a tensor")
    return String(". Its rule serves the signal alone; its other arguments are given as numbers and words, not as tensors")


def fn_signal2_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note). `arguments`: the
    node's arguments as JSON text, for the two numbers of czt that are array arguments."""
    if rule == _ZERO_PHASE:
        return _zero_phase(call, r)
    if rule == _UPFIRDN:
        return _upfirdn(call, r)
    if rule == _PLANE:
        return _plane(call, r)
    if rule == _SEPARABLE:
        return _separable(call, r)
    if rule == _CSD:
        return _csd(call, r)
    if rule == _IDWT:
        return _idwt(call, r)
    if rule == _WAVEREC:
        return _waverec(call, r)
    if rule == _CHIRP:
        return _chirp(call, r, arguments)
    # the functions of one array
    if len(call.array_keys) != 1 or call.in_ids[0] or call.in_shapes[0].ndim < 1:
        return False
    if rule == _WAVEDEC:
        return _wavedec(call, r)
    if rule == _DWT:
        return _dwt(call, r)
    # the output the signal's values make; the others are the frequencies and times beside it
    var values = 0
    if rule == _STFT or call.name == "signal.spectrogram":
        values = 2
    elif rule == _ISTFT or rule == _POWER:
        values = 1
    if call.output != values:
        return _constant_output(r)
    if rule == _STFT:
        return _stft(call, r)
    if rule == _ISTFT:
        return _istft(call, r)
    if rule == _POWER:
        return _power(call, r)
    if rule == _DECIMATE:
        return _decimate(call, r)
    if rule == _RESAMPLE_POLY:
        return _resample_poly(call, r)
    if rule == _RESAMPLE:
        return _resample(call, r)
    if rule == _SYMMETRIC_MAP:
        return _symmetric_map(call, r)
    if rule == _HILBERT:
        return _hilbert(call, r)
    if rule == _SAVGOL:
        return _savgol(call, r)
    if rule == _CWT:
        return _cwt(call, r)
    return False


# ---------------------------------------------------------------- what a rule may answer beside a program

def _constant_output(mut r: RuleBuild) raises -> Bool:
    """The rule of an output the arrays' values do not enter (the frequencies and times beside a spectrum): the derivative
    is 0 in every argument, given as such (`RuleBuild.zero_rest`; lane w927: with nothing given, the check that every
    gradient asked is given refused the backward by the argument's name)."""
    r.zero_rest()
    return True


def _refused(mut r: RuleBuild, words: String) raises -> Bool:
    """No derivative for these arguments whatever the numbers: every backward through the node is refused in `words`."""
    var always = r.guard.full([1], Float32(1))
    r.refuse_if(always, words)
    _ = r.gradient()
    return True


# ---------------------------------------------------------------- the node's arguments as text and tensors

def _value_text(call: RuleCall, name: String, default: String) raises -> String:
    """Named value `name` as JSON (a name, a number, a list of numbers); one with a structure of its own (a window's (name,
    parameters) list, a mapping) as the words the call itself wrote, out of the node's arguments, which the binder's one
    writer made. `default`, JSON too, when it was not given."""
    var k = -1
    for j in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[j] == name:
            k = j
    if k < 0:
        return default.copy()
    var fine = True
    var text = rule_value_text(call.values[k], fine)
    if fine:
        return text^
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(call.arguments.byte_length(), 1))
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var node = json_member(doc, root, name)
    if node < 0:
        raise Error("TypeError: " + call.name + ": argument '" + name + "' has no form a gradient's program can hand on")
    var bytes = List[UInt8]()
    json_write(doc, node, bytes)
    return String(from_utf8=Span(bytes))


def _member(call: RuleCall, name: String, default: String) raises -> String:
    """The JSON member that hands named value `name` on as it was given."""
    return String(", \"") + name + "\": " + _value_text(call, name, default)


def _numbers_text(numbers: List[Float64]) -> String:
    """A float64 array of one axis as the saved form's own array (autograd/function_args.mojo)."""
    var text = String("{\"@array\": [")
    for k in range(len(numbers)):  # small-loop(a window's or a filter's values the caller wrote out)
        if k > 0:
            text += ", "
        text += json_float_text(numbers[k])
    text += "], \"@dtype\": " + String(MEMBER_F64) + ", \"@shape\": [" + String(len(numbers)) + "]}"
    return text^


def _constant(mut p: RuleProgram, numbers: List[Float64]) raises -> Int:
    """The caller's numbers as a tensor, each rounded once to float32: their convolution with 1."""
    var one = p.full([1], Float32(1))
    return p.call(String("signal.convolve"), [one],
                  String("\"in1\": ") + _numbers_text(numbers) + ", " + rule_mark(String("in2"), 0)
                  + ", \"mode\": \"full\", \"method\": \"direct\"", [len(numbers)])


def _given_values(call: RuleCall, name: String) -> Bool:
    """Named value `name` is a list of numbers."""
    var k = call.at(name)
    return k >= 0 and call.values[k].kind == SCHEMA_VALUE_NUMBERS


def _window(mut p: RuleProgram, call: RuleCall, size: Int, default: String) raises -> Int:
    """The window's `size` values as the call reads it: its own numbers, or signal.get_window's for its name (periodic
    unless the name says otherwise, as the spectral functions take it). (size,)."""
    if _given_values(call, String("window")):
        return _constant(p, call.values[call.at("window")].numbers)
    return p.call(String("signal.get_window"), List[Int](),
                  String("\"window\": ") + _window_text(call, default) + ", \"Nx\": " + String(size), [size])


def _window_text(call: RuleCall, default: String) raises -> String:
    """The window argument; one not given, or None, is `default`."""
    if call.at("window") < 0:
        return default.copy()
    return _value_text(call, String("window"), default)


# ---------------------------------------------------------------- lines

def _axis_of(call: RuleCall, name: String, default: Int, rank: Int) -> Int:
    """The axis named `name`, from 0; -1 when it is not one of `rank`'s."""
    var axis = call.whole(name, default)
    if axis < 0:
        axis += rank
    return axis if axis >= 0 and axis < rank else -1


def _rows(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    """v's lines along `axis`, (lines, n)."""
    var order = List[Int]()
    for k in range(p.rank(v)):  # small-loop(the array's axes: at most 8)
        if k != axis:
            order.append(k)
    order.append(axis)
    var n = p.dim(v, axis)
    var count = p.shapes[v].count() // n
    var last = p.permute(v, order)
    return p.reshape(last, [count, n])


def _unrows(mut p: RuleProgram, v: Int, shape: List[Int], axis: Int) raises -> Int:
    """The array of `shape` whose lines along `axis` are v."""
    var rank = len(shape)
    var dims = List[Int]()
    var order = List[Int]()
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        if k != axis:
            dims.append(shape[k])
        order.append(k if k < axis else (rank - 1 if k == axis else k - 1))
    dims.append(shape[axis])
    var last = p.reshape(v, dims)
    return p.permute(last, order)


def _pair_rows(mut p: RuleProgram, v: Int, axis: Int) raises -> Int:
    """The lines of complex values (their parts v's last axis) along `axis`: (lines, n, 2)."""
    var order = List[Int]()
    var rank = p.rank(v) - 1
    for k in range(rank):  # small-loop(the array's axes: at most 7)
        if k != axis:
            order.append(k)
    order.append(axis)
    order.append(rank)
    var n = p.dim(v, axis)
    var count = p.shapes[v].count() // (2 * n)
    var last = p.permute(v, order)
    return p.reshape(last, [count, n, 2])


def _unpair_rows(mut p: RuleProgram, v: Int, shape: List[Int], axis: Int) raises -> Int:
    """The complex array of logical `shape` whose lines along `axis` are v (lines, n, 2)."""
    var rank = len(shape)
    var dims = List[Int]()
    var order = List[Int]()
    for k in range(rank):  # small-loop(the array's axes: at most 7)
        if k != axis:
            dims.append(shape[k])
        order.append(k if k < axis else (rank - 1 if k == axis else k - 1))
    dims.append(shape[axis])
    dims.append(2)
    order.append(rank)
    var last = p.reshape(v, dims)
    return p.permute(last, order)


def _part(mut p: RuleProgram, v: Int, which: Int) raises -> Int:
    """The real (0) or imaginary (1) parts of the pairs v."""
    var one = p.narrow(v, -1, which, 1)
    var dims = p.dims(v)
    _ = dims.pop()
    return p.reshape(one, dims)


def _pairs(mut p: RuleProgram, re: Int, im: Int) raises -> Int:
    """The complex values of parts re and im, of one shape."""
    var dims = p.dims(re)
    var axis = len(dims)
    dims.append(1)
    var a = p.reshape(re, dims)
    var b = p.reshape(im, dims)
    return p.join([a, b], axis)


def _logical(call: RuleCall, i: Int, pairs: Bool) -> List[Int]:
    """Input i's shape without the axis of its complex parts."""
    var dims = call.in_shapes[i].dims()
    if pairs:
        _ = dims.pop()
    return dims^


def _places(mut p: RuleProgram, n: Int) raises -> Int:
    """1, 2, .., n, as (1, n)."""
    var ones = p.full([1, n], Float32(1))
    var shape = p.shapes[ones]
    return p.node(_OP_CUMSUM, [ones], [1, 0, 0], List[Float32](), shape)


# ---------------------------------------------------------------- the extensions and their adjoints

def _tile(mut p: RuleProgram, base: Int, left: Int, total: Int) raises -> Int:
    """`total` places of the lines of `base` repeated without end, from `left` places before their start."""
    var lines = p.dim(base, 0)
    var period = p.dim(base, 1)
    var first = (period - left % period) % period
    var copies = (first + total + period - 1) // period
    if copies == 1:
        return p.narrow(base, 1, first, total)
    var one = p.reshape(base, [lines, 1, period])
    var dims: List[Int] = [lines, copies, period]
    var many = p.node(_OP_EXPAND, [one], dims, List[Float32](), ShapeN.of(dims))
    var line = p.reshape(many, [lines, copies * period])
    return p.narrow(line, 1, first, total)


def _extend(mut p: RuleProgram, x: Int, left: Int, right: Int, kind: Int, fill: Float32) raises -> Int:
    """The lines x with `left` and `right` samples past their ends: zeros (`fill`), period n, the half-sample mirror, and,
    fewer than n of them, the whole-sample mirror, the odd extension and the end sample."""
    if left == 0 and right == 0:
        return x
    var n = p.dim(x, 1)
    var total = left + n + right
    if kind == _ZERO:
        var dims: List[Int] = [p.dim(x, 0), total]
        return p.node(_OP_PAD, [x], [0, left, 0, right], [fill], ShapeN.of(dims))
    if kind == _WRAP:
        return _tile(p, x, left, total)
    var line: List[Int] = [1]
    if kind == _SYMMETRIC:
        var back = p.flip(x, line)
        var both = p.join([x, back], 1)
        return _tile(p, both, left, total)
    var parts = List[Int]()
    var head = p.narrow(x, 1, 0, 1)
    var tail = p.narrow(x, 1, n - 1, 1)
    if left > 0:
        parts.append(_past(p, x, head, 1, left, kind))
    parts.append(x)
    if right > 0:
        parts.append(_past(p, x, tail, n - 1 - right, right, kind))
    return p.join(parts, 1)


def _past(mut p: RuleProgram, x: Int, end: Int, start: Int, count: Int, kind: Int) raises -> Int:
    """The `count` samples past the end sample `end` of the lines x, those inside the end being start .. start + count - 1."""
    if kind == _NEAREST:
        var zeros = p.full([1, count], Float32(0))
        return p.add(end, zeros)
    var inside = p.narrow(x, 1, start, count)
    var back = p.flip(inside, [1])
    if kind == _MIRROR:
        return back
    var twice = p.scale(end, Float32(2))
    return p.sub(twice, back)


def _fold(mut p: RuleProgram, v: Int, period: Int, left: Int) raises -> Int:
    """v, whose place `left` is place 0 of a line of `period`, summed over the periods: (lines, period)."""
    var lines = p.dim(v, 0)
    var total = p.dim(v, 1)
    var before = (period - left % period) % period
    var copies = (before + total + period - 1) // period
    var whole = p.pad(v, 1, before, copies * period - before - total)
    if copies == 1:
        return whole
    var cut = p.reshape(whole, [lines, copies, period])
    var one = p.sum(cut, [1])
    return p.reshape(one, [lines, period])


def _mirrored(mut p: RuleProgram, w: Int, n: Int, sign: Float32) raises -> Int:
    """What the whole-sample mirror of period 2 n - 2 (one period w) read from each of n >= 2 samples, its image times
    `sign`."""
    var head = p.narrow(w, 1, 0, n)
    if n == 2:
        return head
    var tail = p.narrow(w, 1, n, n - 2)
    var back = p.flip(tail, [1])
    var laid = p.pad(p.scale(back, sign), 1, 1, 1)
    return p.add(head, laid)


def _unextend(mut p: RuleProgram, v: Int, n: Int, left: Int, kind: Int) raises -> Int:
    """The adjoint of an extension: v over the extended line, `left` places before sample 0, to the n samples."""
    var total = p.dim(v, 1)
    var right = total - left - n
    if left == 0 and right == 0:
        return v
    if kind == _ZERO:
        return p.narrow(v, 1, left, n)
    var line: List[Int] = [1]
    if n == 1 and kind != _ANTISYMMETRIC:
        return p.sum(v, line)  # one sample stands everywhere
    if kind == _WRAP:
        return _fold(p, v, n, left)
    if kind == _SYMMETRIC or kind == _ANTISYMMETRIC:
        var w = _fold(p, v, 2 * n, left)
        var head = p.narrow(w, 1, 0, n)
        var tail = p.flip(p.narrow(w, 1, n, n), line)
        if kind == _SYMMETRIC:
            return p.add(head, tail)
        return p.sub(head, tail)
    if kind == _MIRROR:
        var w = _fold(p, v, 2 * n - 2, left)
        return _mirrored(p, w, n, Float32(1))
    var inner = p.narrow(v, 1, left, n)
    if kind == _ODD:
        return _unodd(p, v, inner, n, left)
    # the end sample, or the line through the last two: at distance s, end + s (end - near)
    if left > 0:
        var past = p.narrow(v, 1, 0, left)
        var at_end = p.sum(past, line)
        if kind == _SMOOTH:
            var far = p.flip(_places(p, left), line)
            var slope = p.sum(p.mul(past, far), line)
            at_end = p.add(at_end, slope)
            inner = p.sub(inner, p.pad(slope, 1, 1, n - 2))
        inner = p.add(inner, p.pad(at_end, 1, 0, n - 1))
    if right > 0:
        var past = p.narrow(v, 1, left + n, right)
        var at_end = p.sum(past, line)
        if kind == _SMOOTH:
            var far = _places(p, right)
            var slope = p.sum(p.mul(past, far), line)
            at_end = p.add(at_end, slope)
            inner = p.sub(inner, p.pad(slope, 1, n - 2, 1))
        inner = p.add(inner, p.pad(at_end, 1, n - 1, 0))
    return inner


def _unodd(mut p: RuleProgram, v: Int, inner: Int, n: Int, left: Int) raises -> Int:
    """The odd extension's adjoint (n >= 2). The extension of x is L + E (x - L), L the line through both end samples and E
    the whole-sample mirror whose images change sign. Over the places past the ends alone (`side`, 0 between them), so what is
    added to the end samples is made of the few values that were read from them."""
    var total = p.dim(v, 1)
    var line: List[Int] = [1]
    var side = p.sub(v, p.pad(inner, 1, left, total - left - n))
    var w = _fold(p, side, 2 * n - 2, left)
    var image = _mirrored(p, w, n, Float32(-1))
    # sum of g_t t / (n - 1), t the place counted from sample 0: the weight of the last end sample in L
    var step = Float32(1.0 / Float64(n - 1))
    var places = _places(p, total)
    var t = p.scale(p.sub(places, p.number(places, Float32(left + 1))), step)
    var inside = _places(p, n)
    var j = p.scale(p.sub(inside, p.number(inside, Float32(1))), step)
    var last = p.sub(p.sum(p.mul(side, t), line), p.sum(p.mul(image, j), line))
    var both = p.sub(p.sum(side, line), p.sum(image, line))
    var first = p.sub(both, last)
    var made = p.add(inner, image)
    made = p.add(made, p.pad(first, 1, 0, n - 1))
    return p.add(made, p.pad(last, 1, n - 1, 0))


# ---------------------------------------------------------------- filters

def _full_convolution(mut p: RuleProgram, v: Int, taps: Int) raises -> Int:
    """The lines v convolved with the values `taps`, every place where they meet."""
    var w = p.shapes[taps].count()
    var row = p.reshape(taps, [1, w])
    return p.call(String("signal.convolve"), [v, row],
                  rule_mark(String("in1"), 0) + ", " + rule_mark(String("in2"), 1)
                  + ", \"mode\": \"full\", \"method\": \"direct\"", [p.dim(v, 0), p.dim(v, 1) + w - 1])


def _taps_back(mut p: RuleProgram, g: Int, x: Int, taps: Int) raises -> Int:
    """(taps,): the gradient of the taps h of y[t] = sum_k h[k] x[t + taps - 1 - k], g the gradient of the lines y and x
    their signal, taps - 1 longer: value k is the sum over t and the lines of g[t] x[t + taps - 1 - k]."""
    var lines = p.dim(g, 0)
    var image = p.reshape(x, [1, lines, 1, p.dim(x, 1)])
    var kernel = p.reshape(g, [1, lines, 1, p.dim(g, 1)])
    var sums = p.conv2d(image, kernel)
    var ordered = p.flip(sums, [3])
    return p.reshape(ordered, [taps])


def _filter(mut p: RuleProgram, b: Int, a: Int, x: Int) raises -> Int:
    var shape = p.dims(x)
    return p.call(String("signal.lfilter"), [b, a, x],
                  rule_mark(String("b"), 0) + ", " + rule_mark(String("a"), 1) + ", " + rule_mark(String("x"), 2)
                  + ", \"axis\": -1", shape)


def _settled(mut p: RuleProgram, parts: List[Int], sections: Int, states: Int, length: Int) raises -> Int:
    """(1, length): what the filter `parts` (b and a, or the sections) answers to nothing from the states of a constant 1
    (lfilter_zi, sosfilt_zi); -1 for a filter without states."""
    if states == 0:
        return -1
    var nothing = p.full([length], Float32(0))
    var y: Int
    if len(parts) == 2:
        var coefficients = rule_mark(String("b"), 0) + ", " + rule_mark(String("a"), 1)
        var zi = p.call(String("signal.lfilter_zi"), parts, coefficients, [states])
        y = p.call(String("signal.lfilter"), [parts[0], parts[1], nothing, zi],
                   coefficients + ", " + rule_mark(String("x"), 2) + ", " + rule_mark(String("zi"), 3), [length])
    else:
        var zi = p.call(String("signal.sosfilt_zi"), parts, rule_mark(String("sos"), 0), [sections, 2])
        y = p.call(String("signal.sosfilt"), [parts[0], nothing, zi],
                   rule_mark(String("sos"), 0) + ", " + rule_mark(String("x"), 1) + ", " + rule_mark(String("zi"), 2),
                   [length])
    return p.reshape(y, [1, length])


def _rest_back(mut p: RuleProgram, parts: List[Int], v: Int) raises -> Int:
    """The adjoint of the filter `parts` from rest, over the lines v."""
    if len(parts) == 2:
        return _filter_back(p, parts[0], parts[1], v, 1)
    var line: List[Int] = [1]
    var backwards = p.flip(v, line)
    var shape = p.dims(v)
    var filtered = p.call(String("signal.sosfilt"), [parts[0], backwards],
                          rule_mark(String("sos"), 0) + ", " + rule_mark(String("x"), 1) + ", \"axis\": -1", shape)
    return p.flip(filtered, line)


def _steady_back(mut p: RuleProgram, parts: List[Int], settled: Int, v: Int) raises -> Int:
    """S^T v, S the filter begun in the steady state of its line's first sample (module note)."""
    var w = _rest_back(p, parts, v)
    if settled < 0:
        return w
    var first = p.sum(p.mul(v, settled), [1])
    return p.add(w, p.pad(first, 1, 0, p.dim(v, 1) - 1))


struct _Held(Copyable, Movable):
    """The first `shift` places of a line, which read the value of the place after them: `kept` 1 at every other place,
    `first` 1 at the place read; both (1, length), -1 where no place is held."""
    var kept: Int
    var first: Int

    def __init__(out self):
        self.kept = -1
        self.first = -1

    def __init__(out self, mut p: RuleProgram, shift: Int, length: Int) raises:
        var past = p.sub(_places(p, length), shift)
        self.kept = p.compare(RULE_GT, past, p.number(past, Float32(0)))
        self.first = p.compare(RULE_EQ, past, p.number(past, Float32(1)))

    def over(self, mut p: RuleProgram, u: Int) raises -> Int:
        if self.kept < 0:
            return u
        var value = p.sum(p.mul(u, self.first), [1])
        return p.pick(self.kept, u, value)

    def back(self, mut p: RuleProgram, v: Int) raises -> Int:
        if self.kept < 0:
            return v
        var none = p.number(v, Float32(0))
        var inside = p.pick(self.kept, v, none)
        var held = p.sum(p.pick(self.kept, none, v), [1])
        return p.add(inside, p.mul(self.first, held))


def _shorter(mut p: RuleProgram, sos: Int, longest: Int, taken: Int) raises -> Int:
    """(1, 1): by how much the default extension of sosfiltfilt is shorter than the `taken` samples (at most `longest`): 3
    for each section whose last coefficient is 0, the fewer of the b2 and the a2 (signal/sig_decide.mojo sig_sos_ntaps)."""
    var b2 = p.narrow(sos, 1, 2, 1)
    var a2 = p.narrow(sos, 1, 5, 1)
    var none = p.number(b2, Float32(0))
    var zb = p.sum(p.compare(RULE_EQ, b2, none), [0])
    var za = p.sum(p.compare(RULE_EQ, a2, none), [0])
    var fewer = p.pick(p.compare(RULE_LE, zb, za), zb, za)
    var less = p.scale(fewer, Float32(3))
    if longest == taken:
        return less
    return p.sub(less, p.number(less, Float32(longest - taken)))


def _zero_phase_back(mut p: RuleProgram, parts: List[Int], sections: Int, states: Int, g: Int, edge: Int, kind: Int,
                     held: _Held) raises -> Int:
    """The gradient of the signal's lines through a filter run forward and backward over their extension by `edge`."""
    var n = p.dim(g, 1)
    var line: List[Int] = [1]
    var settled = _settled(p, parts, sections, states, n + 2 * edge)
    var v = p.flip(p.pad(g, 1, edge, edge), line)
    v = held.back(p, _steady_back(p, parts, settled, v))
    v = p.flip(v, line)
    v = held.back(p, _steady_back(p, parts, settled, v))
    return _unextend(p, v, n, edge, kind)


def _zero_phase(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var second = call.name == "signal.sosfiltfilt"
    var ix = call.array("x")
    var ib = call.array("sos") if second else call.array("b")
    var ia = -1 if second else call.array("a")
    if call.output != 0 or len(call.array_keys) != (2 if second else 3) or ix < 0 or ib < 0 or (ia < 0 and not second):
        return False
    if not second and call.text("method", String("pad")).lower() == "gust":
        return _refused(r, String("method='gust' takes its end states from a least-squares problem of its own, which the ")
                        + "rule does not differentiate; it serves b, a and x with method='pad'")
    var shape = call.in_shapes[ix].dims()
    var rank = len(shape)
    var axis = _axis_of(call, String("axis"), -1, rank)
    if axis < 0:
        return False
    var n = shape[axis]
    var kind = _ODD
    if call.named("padtype"):
        var word = call.text("padtype", String("none"))
        kind = _ZERO if word == "none" else (_MIRROR if word == "even" else (_NEAREST if word == "constant" else _ODD))
    var sections = call.in_shapes[ib].count() // 6 if second else 1
    var lb = 3 if second else call.in_shapes[ib].count()
    var la = 3 if second else call.in_shapes[ia].count()
    var given = call.at("padlen") >= 0
    var by_numbers = second and not given and kind != _ZERO  # the extension's length follows from the sections' zeros
    var longest = 3 * (2 * sections + 1)
    var edge = 0
    if by_numbers:
        edge = min(longest, n - 1)
    elif kind != _ZERO:
        edge = sig_pad_edge(PAD_ODD, given, call.whole("padlen", 0), max(la, lb), n, String("filtfilt"))
    var coefficients = r.wants(ib) or r.wants(ia)
    var b = r.keep_input(ib)
    var a = -1 if second else r.keep_input(ia)
    var x = r.keep_input(ix) if coefficients else -1
    var g = r.gradient()
    g = _rows(r.backward, g, axis)
    var parts = List[Int]()
    b = r.backward.values(b, call.in_ids[ib])  # (coefficients the call wrote as whole numbers are integers)
    if second:
        parts.append(r.backward.reshape(b, [sections, 6]))
    else:
        b = r.backward.reshape(b, [lb])
        a = r.backward.reshape(r.backward.values(a, call.in_ids[ia]), [la])
        parts.append(b)
        parts.append(a)
    var held = _Held()
    if by_numbers:
        var shift = _shorter(r.backward, parts[0], longest, edge)
        held = _Held(r.backward, shift, n + 2 * edge)
    if not coefficients:
        var states = 2 * sections if second else max(la, lb) - 1
        var dx = _zero_phase_back(r.backward, parts, sections, states, g, edge, kind, held)
        dx = _unrows(r.backward, dx, shape, axis)
        r.give(ix, dx)
        return True
    x = _rows(r.backward, r.backward.values(x, call.in_ids[ix]), axis)
    var bs = List[Int]()
    var as_ = List[Int]()
    for s in range(sections):  # small-loop(the filter's sections: a handful)
        if second:
            var row = r.backward.narrow(parts[0], 0, s, 1)
            bs.append(r.backward.reshape(r.backward.narrow(row, 1, 0, 3), [3]))
            as_.append(r.backward.reshape(r.backward.narrow(row, 1, 3, 3), [3]))
        else:
            bs.append(b)
            as_.append(a)
    var v = _coefficients_back(r.backward, bs, as_, lb, la, x, g, edge, kind, held)
    var dx = _unrows(r.backward, _unextend(r.backward, v, n, edge, kind), shape, axis)
    r.give(ix, dx)
    if not second:
        var db = r.backward.reshape(bs[0], call.in_shapes[ib].dims())
        var da = r.backward.reshape(as_[0], call.in_shapes[ia].dims())
        r.give(ib, db)
        r.give(ia, da)
        return True
    var rows = List[Int]()
    var zero = r.backward.full([1], Float32(0))  # a section's a0 is the constant 1
    for s in range(sections):  # small-loop(as above)
        var tail = r.backward.narrow(as_[s], 0, 1, 2)
        var row = r.backward.join([bs[s], zero, tail], 0)
        rows.append(r.backward.reshape(row, [1, 6]))
    var table = r.backward.reshape(r.backward.join(rows, 0), call.in_shapes[ib].dims())
    r.give(ib, table)
    return True


def _coefficients_back(mut p: RuleProgram, mut bs: List[Int], mut as_: List[Int], lb: Int, la: Int, x: Int, g: Int,
                       edge: Int, kind: Int, held: _Held) raises -> Int:
    """The gradient of the extended signal through the two passes of the sections (bs, as_), whose own gradients take their
    places in `bs` and `as_` (module note: d b, d a)."""
    var sections = len(bs)
    var length = p.dim(x, 1) + 2 * edge
    var line: List[Int] = [1]
    var one = p.full([1], Float32(1))
    var sums = List[Int]()
    var gains = List[Int]()
    var settled = List[Int]()
    for s in range(sections):  # small-loop(the filter's sections: a handful)
        sums.append(p.sum(as_[s], [0]))
        gains.append(p.div(p.sum(bs[s], [0]), sums[s]))
        settled.append(_settled(p, [bs[s], as_[s]], 1, max(la, lb) - 1, length))
    # the passes forward again: what each section read, less its first sample, that sample, and what the filter made of it
    var moved = List[Int]()
    var starts = List[Int]()
    var made = List[Int]()
    var u = _extend(p, x, edge, edge, kind, Float32(0))
    for turn in range(2):  # small-loop(forward and backward)
        u = held.over(p, u)
        for s in range(sections):  # small-loop(as above)
            var start = p.narrow(u, 1, 0, 1)
            starts.append(start)
            moved.append(p.sub(u, start))
            made.append(_filter(p, bs[s], as_[s], moved[len(moved) - 1]))
            if turn == 0 or s < sections - 1:
                u = p.add(made[len(made) - 1], p.mul(start, gains[s]))
        if turn == 0:
            u = p.flip(u, line)
    var db = List[Int](length=sections, fill=-1)
    var da = List[Int](length=sections, fill=-1)
    var v = p.flip(p.pad(g, 1, edge, edge), line)
    for k in range(2):  # small-loop(the passes, the last first)
        for back in range(sections):  # small-loop(as above, from the last)
            var s = sections - 1 - back
            var at = (1 - k) * sections + s
            var through = _filter_back(p, one, as_[s], v, 1)
            var constant = p.sum(p.mul(starts[at], p.sum(v, line)), [0])
            var share = p.div(p.reshape(constant, [1]), sums[s])
            var tb = p.add(_taps_back(p, through, p.pad(moved[at], 1, lb - 1, 0), lb), share)
            var ta = p.add(_taps_back(p, through, p.pad(made[at], 1, la - 1, 0), la), p.mul(share, gains[s]))
            ta = p.scale(ta, Float32(-1))
            db[s] = tb if k == 0 else p.add(db[s], tb)
            da[s] = ta if k == 0 else p.add(da[s], ta)
            v = _steady_back(p, [bs[s], as_[s]], settled[s], v)
        v = held.back(p, v)
        if k == 0:
            v = p.flip(v, line)
    bs = db^
    as_ = da^
    return v


def _upsampled(mut p: RuleProgram, v: Int, every: Int, length: Int) raises -> Int:
    """The lines v with every - 1 zeros after each value, cropped or filled with zeros to `length`."""
    var lines = p.dim(v, 0)
    var m = p.dim(v, 1)
    var apart = p.pad(p.reshape(v, [lines, m, 1]), 2, 0, every - 1)
    return p.fit(p.reshape(apart, [lines, m * every]), 1, length)


def _decimate(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var shape = call.in_shapes[0].dims()
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    var q = call.whole("q", 0)
    if axis < 0 or q < 1:
        return False
    var n = shape[axis]
    var zero_phase = call.truth("zero_phase", True)
    var g = r.gradient()
    g = _rows(r.backward, g, axis)
    var dx: Int
    if call.text("ftype", String("iir")) == "fir":
        var count = call.whole("n", 20 * q) + 1
        var taps = _lowpass(r.backward, count, q, String("\"hamming\""))
        if zero_phase and q == 1:
            dx = g  # the answer is a copy
        elif zero_phase:
            var cut = sig_resample_cut(1, q, n, count)
            dx = _polyphase_back(r.backward, taps, count, g, 1, cut.down, cut.pre, cut.r, n)
        else:
            dx = _polyphase_back(r.backward, taps, count, g, 1, q, 0, 0, n)
    else:
        var order = call.whole("n", 8)
        if order < 1:
            return False
        var sections = (order + 1) // 2
        var sos = r.backward.call(String("signal.cheby1"), List[Int](),
                                  String("\"N\": ") + String(order) + ", \"rp\": 0.05, \"Wn\": " + String(0.8 / Float64(q))
                                  + ", \"output\": \"sos\"", [sections, 6])
        var parts: List[Int] = [sos]
        g = _upsampled(r.backward, g, q, n)
        if zero_phase:
            var longest = 3 * (2 * sections + 1)
            var edge = min(longest, n - 1)
            var shift = _shorter(r.backward, sos, longest, edge)
            var held = _Held(r.backward, shift, n + 2 * edge)
            dx = _zero_phase_back(r.backward, parts, sections, 2 * sections, g, edge, _ODD, held)
        else:
            dx = _rest_back(r.backward, parts, g)
    dx = _unrows(r.backward, dx, shape, axis)
    r.give(0, dx)
    return True


def _lowpass(mut p: RuleProgram, count: Int, rate: Int, window: String) raises -> Int:
    """The filter resample_poly and decimate design: signal.firwin(count, 1 / rate, window)."""
    return p.call(String("signal.firwin"), List[Int](),
                  String("\"numtaps\": ") + String(count) + ", \"cutoff\": " + String(1.0 / Float64(rate))
                  + ", \"window\": " + window, [count])


def _polyphase_back(mut p: RuleProgram, taps: Int, count: Int, g: Int, up: Int, down: Int, before: Int, skipped: Int,
                    n: Int) raises -> Int:
    """The gradient of the n samples x of y[m] = sum_j h[(m + skipped) down - before - j up] x[j], h the `count` taps: with
    h' = h read backwards after enough zeros, upfirdn(h', G, down, up) at the places of j = 0 .. n - 1."""
    var line: List[Int] = [0]
    var whole = count + before
    var fill = (up - (whole - 1) % up) % up
    var length = whole + fill
    # h with `before` zeros first, read backwards, `fill` zeros first
    var back = p.pad(p.flip(taps, line), 0, fill, before)
    var laid = p.pad(g, 1, skipped, 0)
    var lines = p.dim(g, 0)
    var made = sig_output_len(length, p.dim(laid, 1), down, up)
    var v = p.call(String("signal.upfirdn"), [back, laid],
                   rule_mark(String("h"), 0) + ", " + rule_mark(String("x"), 1) + ", \"up\": " + String(down)
                   + ", \"down\": " + String(up) + ", \"axis\": -1", [lines, made])
    var start = (length - 1) // up
    v = p.fit(v, 1, start + n)
    return p.narrow(v, 1, start, n)


def _upfirdn(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ih = call.array("h")
    var ix = call.array("x")
    if call.output != 0 or len(call.array_keys) != 2 or ih < 0 or ix < 0:
        return False
    # (the function serves zeros past the signal's ends alone, mode='constant' and cval=0: the adjoints below are theirs)
    var shape = call.in_shapes[ix].dims()
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    if axis < 0:
        return False
    var n = shape[axis]
    var up = call.whole("up", 1)
    var down = call.whole("down", 1)
    var count = call.in_shapes[ih].count()
    var h = r.keep_input(ih) if r.wants(ix) else -1
    var x = r.keep_input(ix) if r.wants(ih) else -1
    var g = r.gradient()
    g = _rows(r.backward, g, axis)
    if r.wants(ix):
        h = r.backward.reshape(r.backward.values(h, call.in_ids[ih]), [count])
        var dx = _polyphase_back(r.backward, h, count, g, up, down, 0, 0, n)
        dx = _unrows(r.backward, dx, shape, axis)
        r.give(ix, dx)
    if r.wants(ih):
        x = _rows(r.backward, r.backward.values(x, call.in_ids[ix]), axis)
        # d h_k = sum over the lines and m of G[m] x[(m down - k) / up], the m where the quotient is a sample's place: the
        # library's own sum over those places (signal.upfirdn_backward, lane w992), in the memory of the two signals.
        # (Lane w1026: before, both were laid on the fine grid, up n places a line, and correlated there)
        var members = (rule_mark(String("dy"), 0) + ", " + rule_mark(String("x"), 1) + ", \"len_h\": " + String(count)
                       + ", \"up\": " + String(up) + ", \"down\": " + String(down) + ", \"axis\": -1")
        var dh = r.backward.call(String("signal.upfirdn_backward"), [g, x], members, [count])
        dh = r.backward.reshape(dh, call.in_shapes[ih].dims())
        r.give(ih, dh)
    return True


def _resample_poly(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var shape = call.in_shapes[0].dims()
    var axis = _axis_of(call, String("axis"), 0, len(shape))
    var up = call.whole("up", 0)
    var down = call.whole("down", 0)
    if axis < 0 or up < 1 or down < 1:
        return False
    var g = r.gradient()
    if sig_resample_identity(up, down):
        r.give(0, g)  # the answer is a copy
        return True
    var n = shape[axis]
    var count: Int
    var taps: Int
    if _given_values(call, String("window")):
        count = len(call.values[call.at("window")].numbers)
        taps = _constant(r.backward, call.values[call.at("window")].numbers)
    else:
        # firwin(20 rate + 1, 1 / rate), rate the larger reduced one
        var rate = max(up, down) // sig_gcd(up, down)
        count = 20 * rate + 1
        taps = _lowpass(r.backward, count, rate, _window_text(call, String("[\"kaiser\", \"5.0\"]")))
    var cut = sig_resample_cut(up, down, n, count)
    var lines = _rows(r.backward, g, axis)
    var dx = _polyphase_back(r.backward, taps, count, lines, cut.up, cut.down, cut.pre, cut.r, n)
    dx = r.backward.scale(dx, Float32(cut.up))
    dx = _unrows(r.backward, dx, shape, axis)
    r.give(0, dx)
    return True


def _framed(mut p: RuleProgram, x: Int, left: List[Int], right: List[Int], kind: Int) raises -> Int:
    """The array x with `left` and `right` samples past its edges, axis by axis."""
    var v = _extend(p, x, left[1], right[1], kind, Float32(0))
    v = _extend(p, p.transpose(v), left[0], right[0], kind, Float32(0))
    return p.transpose(v)


def _plane(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """convolve2d, correlate2d: y[o] = sum_k in1(o + start - k) k2[k], in1 extended, k2 in2 (correlate2d: in2 backwards) and
    `start` where the mode begins in the full answer. A fill value c adds c at every place past the edges: the places are
    `outside`, and d c is the extended array's gradient there, summed."""
    var i1 = call.array("in1")
    var i2 = call.array("in2")
    var filled = call.array("fillvalue")
    if call.output != 0 or len(call.array_keys) != (2 if filled < 0 else 3) or i1 < 0 or i2 < 0:
        return False
    if filled >= 0 and call.in_shapes[filled].count() != 1:
        return False
    if call.in_shapes[i1].ndim != 2 or call.in_shapes[i2].ndim != 2:
        return False
    var s1 = call.in_shapes[i1].dims()
    var s2 = call.in_shapes[i2].dims()
    var so = call.out_shape.dims()
    var correlation = call.name == "signal.correlate2d"
    var mode = call.text("mode", String("full"))
    var word = call.text("boundary", String("fill"))
    var kind = _WRAP if word == "wrap" or word == "circular" else (
        _SYMMETRIC if word == "symm" or word == "symmetric" else _ZERO)
    var past = filled >= 0 and kind == _ZERO  # a fill value stands past the edges
    if mode == "valid":  # nothing past an edge is read, whichever input is the larger
        kind = _ZERO
        past = False
    var left = List[Int]()
    var right = List[Int]()
    for d in range(2):  # small-loop(the two axes)
        var start = 0
        if mode == "same":
            start = s2[d] // 2 if correlation else (s2[d] - 1) // 2
        elif mode == "valid":
            start = min(s1[d], s2[d]) - 1
        left.append(s2[d] - 1 - start)
        right.append(so[d] + start - s1[d])
    var to_fill = past and r.wants(filled)
    var first = r.keep_input(i1) if r.wants(i2) else -1
    var other = r.keep_input(i2) if r.wants(i1) or to_fill else -1
    var given = r.keep_input(filled) if past and r.wants(i2) else -1
    var g = r.gradient()
    var both = rule_mark(String("in1"), 0) + ", " + rule_mark(String("in2"), 1)
    var outside = -1
    if past and (to_fill or r.wants(i2)):  # 1 past the edges, 0 on the array
        var ones = r.backward.full(s1, Float32(1))
        var inside = _framed(r.backward, ones, left, right, _ZERO)
        outside = r.backward.sub(r.backward.number(inside, Float32(1)), inside)
    if filled >= 0 and not past:  # (the answer does not read it)
        r.give_zero(filled)
    if r.wants(i1) or to_fill:
        other = r.backward.values(other, call.in_ids[i2])
        var v = r.backward.call(String("signal.convolve2d") if correlation else String("signal.correlate2d"), [g, other],
                                both + ", \"mode\": \"full\"", [so[0] + s2[0] - 1, so[1] + s2[1] - 1])
        if to_fill:
            r.give(filled, r.backward.mul(v, outside))
        v = _unextend(r.backward, v, s1[1], left[1], kind)
        v = _unextend(r.backward, r.backward.transpose(v), s1[0], left[0], kind)
        v = r.backward.transpose(v)
        r.give(i1, v)
    if r.wants(i2):
        first = r.backward.values(first, call.in_ids[i1])
        var x = _framed(r.backward, first, left, right, kind)
        if past:
            var c = r.backward.reshape(r.backward.values(given, call.in_ids[filled]), [1, 1])
            x = r.backward.add(x, r.backward.mul(outside, c))
        var d2 = r.backward.call(String("signal.correlate2d"), [x, g], both + ", \"mode\": \"valid\"", s2)
        if not correlation:
            d2 = r.backward.flip(d2, [0, 1])
        r.give(i2, d2)
    return True


def _separable(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """sepfir2d: along a line y[j] = sum_k h[k] x(j + c - k), c the middle tap, the edge samples repeated past the ends."""
    var ix = call.array("input")
    var ir = call.array("hrow")
    var ic = call.array("hcol")
    if call.output != 0 or len(call.array_keys) != 3 or ix < 0 or ir < 0 or ic < 0 or call.in_shapes[ix].ndim != 2:
        return False
    var rows = call.in_shapes[ix].d[0]
    var cols = call.in_shapes[ix].d[1]
    var wr = call.in_shapes[ir].count()
    var wc = call.in_shapes[ic].count()
    var inner = r.wants(ix) or r.wants(ir)  # a gradient that passes the columns' filter
    var hrow = r.keep_input(ir) if r.wants(ix) or r.wants(ic) else -1
    var hcol = r.keep_input(ic) if inner else -1
    var x = r.keep_input(ix) if r.wants(ir) or r.wants(ic) else -1
    var g = r.backward.transpose(r.gradient())  # (cols, rows): lines along the columns
    var line: List[Int] = [0]
    if x >= 0:
        x = r.backward.values(x, call.in_ids[ix])
    if hrow >= 0:
        hrow = r.backward.reshape(r.backward.values(hrow, call.in_ids[ir]), [wr])
    if r.wants(ic):
        var one = r.backward.full([1], Float32(1))
        var filtered = r.backward.call(String("signal.sepfir2d"), [x, hrow, one],
                                       rule_mark(String("input"), 0) + ", " + rule_mark(String("hrow"), 1) + ", "
                                       + rule_mark(String("hcol"), 2), [rows, cols])
        var source = _extend(r.backward, r.backward.transpose(filtered), wc // 2, wc // 2, _SYMMETRIC, Float32(0))
        var dc = _taps_back(r.backward, g, source, wc)
        dc = r.backward.reshape(dc, call.in_shapes[ic].dims())
        r.give(ic, dc)
    if not inner:
        return True
    hcol = r.backward.reshape(r.backward.values(hcol, call.in_ids[ic]), [wc])
    var v = _full_convolution(r.backward, g, r.backward.flip(hcol, line))
    v = r.backward.transpose(_unextend(r.backward, v, rows, wc // 2, _SYMMETRIC))
    if r.wants(ir):
        var source = _extend(r.backward, x, wr // 2, wr // 2, _SYMMETRIC, Float32(0))
        var dr = _taps_back(r.backward, v, source, wr)
        dr = r.backward.reshape(dr, call.in_shapes[ir].dims())
        r.give(ir, dr)
    if r.wants(ix):
        var dx = _full_convolution(r.backward, v, r.backward.flip(hrow, line))
        dx = _unextend(r.backward, dx, cols, wr // 2, _SYMMETRIC)
        r.give(ix, dx)
    return True


# ---------------------------------------------------------------- maps that are their own adjoint, and the analytic signal

def _symmetric_map(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The same call on G."""
    var cut = call.real("precision", 0.0)
    if cut > 1.2e-7 and cut < 1.0:
        return _refused(r, String("a precision of ") + String(cut) + " cuts the mirrored sums off before float32's last bit, "
                        + "and the map is then no longer its own adjoint; the rule serves the default precision")
    var members = rule_mark(call.array_keys[0], 0)
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] != "device":
            members += _member(call, call.keys[k], String("null"))
    var g = r.gradient()
    var shape = r.backward.dims(g)
    var v = r.backward.call(call.name, [g], members, shape)
    r.give(0, v)
    return True


def _hilbert(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var shape = call.in_shapes[0].dims()
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    if axis < 0:
        return False
    var g = r.gradient()
    g = _pair_rows(r.backward, g, axis)
    var length = r.backward.dim(g, 1)
    var im = _part(r.backward, g, 1)
    var turned = r.backward.call(String("signal.hilbert"), [im], rule_mark(String("x"), 0) + ", \"axis\": -1",
                                 [r.backward.dim(g, 0), length, 2])
    var v = r.backward.sub(_part(r.backward, g, 0), _part(r.backward, turned, 1))
    v = r.backward.fit(v, 1, shape[axis])
    v = _unrows(r.backward, v, shape, axis)
    r.give(0, v)
    return True


# ---------------------------------------------------------------- resampling by the transform

def _resample(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var real = not call.complex
    var rank = call.out_shape.ndim - (0 if real else 1)
    var pairs = call.in_shapes[0].ndim == rank + 1
    var shape = _logical(call, 0, pairs)
    var axis = _axis_of(call, String("axis"), 0, len(shape))
    var num = call.whole("num", 0)
    if axis < 0 or num < 1 or len(shape) != rank:
        return False
    var n = shape[axis]
    var shared = min(n, num)
    var even = shared % 2 == 0
    var size = Float32(Float64(num) / Float64(n))
    var g = r.gradient()
    ref p = r.backward
    # the window at the transform's own frequencies: a named one is about its middle
    var weights = -1
    if call.at("window") >= 0:
        weights = _window(p, call, n, String("null"))
        if not _given_values(call, String("window")):
            weights = p.call(String("fft.fftshift"), [weights], rule_mark(String("x"), 0), [n])
    var v: Int
    if real:
        v = _rows(p, g, axis)
        var lines = p.dim(v, 0)
        var half = num // 2 + 1
        v = p.node(_OP_IRFFT_BACK, [v], [0, 1, num, lines, half], fft_adjoint_pass(3), ShapeN.of([lines, half, 2]))
        v = p.narrow(v, 1, 0, shared // 2 + 1)
        if even and num != n:
            # the frequency half of the shorter length: a pair joined in it, or split over the longer one
            v = p.ends(v, 1, Float32(1), Float32(1), Float32(2) if num < n else Float32(0.5))
        var kept = n // 2 + 1
        v = p.fit(v, 1, kept)
        if weights >= 0:
            # a real signal's window folded over the two signs
            var folded = weights
            if n > 1:
                var rest = p.flip(p.narrow(weights, 0, 1, n - 1), [0])
                var other = p.join([p.narrow(weights, 0, 0, 1), rest], 0)
                folded = p.scale(p.add(weights, other), Float32(0.5))
            v = p.mul(v, p.reshape(p.narrow(folded, 0, 0, kept), [1, kept, 1]))
        v = p.scale(v, size)
        v = p.node(_OP_RFFT_BACK, [v], [0, 1, n, lines, n], fft_adjoint_pass(2), ShapeN.of([lines, n]))
        v = _unrows(p, v, shape, axis)
    else:
        v = _pair_rows(p, g, axis)
        var lines = p.dim(v, 0)
        v = p.node(_OP_IFFT_BACK, [v], [0, 1, num, lines, num], fft_adjoint_pass(1), ShapeN.of([lines, num, 2]))
        var negative = (shared - 1) // 2
        var parts = List[Int]()
        parts.append(p.narrow(v, 1, 0, (shared + 1) // 2))
        if not even:
            if n > shared:
                parts.append(p.full([lines, n - shared, 2], Float32(0)))
        elif num < n:
            var joined = p.narrow(v, 1, num // 2, 1)
            parts.append(joined)
            if n - num > 1:
                parts.append(p.full([lines, n - num - 1, 2], Float32(0)))
            parts.append(joined)
        elif num > n:
            var split = p.add(p.narrow(v, 1, n // 2, 1), p.narrow(v, 1, num - n // 2, 1))
            parts.append(p.scale(split, Float32(0.5)))
        else:
            parts.append(p.narrow(v, 1, n // 2, 1))
        if negative > 0:
            parts.append(p.narrow(v, 1, num - negative, negative))
        v = p.join(parts, 1)
        if weights >= 0:
            v = p.mul(v, p.reshape(weights, [1, n, 1]))
        v = p.scale(v, size)
        if call.text("domain", String("time")) != "freq":
            v = p.node(_OP_FFT_BACK, [v], [0, 1, n, lines, n], fft_adjoint_pass(0), ShapeN.of([lines, n, 2]))
        v = _unpair_rows(p, v, shape, axis)
        if not pairs:
            v = _part(p, v, 0)
    r.give(0, v)
    return True


# ---------------------------------------------------------------- the short-time transforms and the spectral densities

struct _Segments(Copyable, Movable):
    """How a spectral function cuts its signal (core/signal_lengths.mojo decides, as for the call)."""
    var size: Int
    var step: Int
    var nfft: Int
    var count: Int
    var onesided: Bool
    var root: Bool    # scaled by the rate and the window's sum of squares ('density', 'psd'), else by its sum
    var trend: String  # "constant", "linear" or "" (none)
    var fs: Float64
    var edge: Int
    var kind: Int

    def __init__(out self, call: RuleCall, n: Int, divisor: Int, trend: String, root: Bool) raises:
        var size = n
        if _given_values(call, String("window")):
            size = len(call.values[call.at("window")].numbers)
        elif divisor > 0:
            size = sig_seg_nperseg(call.at("nperseg") >= 0, call.whole("nperseg", 0), n)
        if divisor > 0:
            var cut = sig_seg_finish(size, call.at("noverlap") >= 0, call.whole("noverlap", 0), call.at("nfft") >= 0,
                                     call.whole("nfft", 0), divisor, String("stft"))
            self.step = size - cut.noverlap
            self.nfft = cut.nfft
            self.count = (n - cut.noverlap) // self.step
        else:  # periodogram: one segment, as long as the shorter of the signal and nfft
            self.nfft = call.whole("nfft", n)
            size = min(n, self.nfft)
            self.step = size
            self.count = 1
        self.size = size
        self.onesided = call.truth("return_onesided", True)
        self.root = root
        self.fs = call.real("fs", 1.0)
        self.edge = 0
        self.kind = _ZERO
        self.trend = trend.copy()
        if call.named("detrend"):
            var word = call.text("detrend", String(""))
            self.trend = String("linear") if word.startswith("l") else (
                String("constant") if word.startswith("c") else String(""))

    def keep(self) -> Int:
        return self.nfft // 2 + 1 if self.onesided else self.nfft


def _window_scale(mut p: RuleProgram, w: Int, root: Bool, fs: Float64) raises -> Int:
    """One over sqrt(fs sum w^2) (`root`) or over sum w, one value: what stft scales each transform of a windowed segment
    by."""
    var over: Int
    if root:
        over = p.sqrt(p.scale(p.sum(p.mul(w, w), [0]), Float32(fs)))
    else:
        over = p.sum(w, [0])
    return p.reciprocal(over)


def _scaled_window(mut p: RuleProgram, w: Int, root: Bool, fs: Float64) raises -> Int:
    """The window's values over sqrt(fs sum w^2) (`root`) or over sum w: stft's factor of each sample."""
    return p.mul(w, _window_scale(p, w, root, fs))


def _kept_spectra(mut p: RuleProgram, kept: Int, first: Int, lines: Int, scale: Int) raises -> Int:
    """The spectra of the segments, (lines, count, frequencies, 2), whose squares are the densities' powers: those the forward
    kept (lane w1026; signal/fn_entry.mojo `_kept_spectra`: the transforms of the windowed segments before any scale, a
    second signal's lines after the first's), the `lines` lines from `first`, times the window's scale. One product.
    (Removed with it: `_transformed`, which made the same spectra a second time by signal.stft, the same transform of the
    same windowed segments scaled by the same number.)"""
    return p.mul(p.narrow(kept, 0, first, lines), scale)


def _overlapped(mut p: RuleProgram, v: Int, step: Int) raises -> Int:
    """The segments v (lines, count, size), each `step` places after the one before, added up: (lines, (count - 1) step +
    size). A segment is cut into blocks of `step`; block b of segment s belongs to block b + s of the line. With a row a
    block number and one place more than the line has blocks, reading the rows on end and cutting them one place shorter moves
    row b by b places."""
    var lines = p.dim(v, 0)
    var count = p.dim(v, 1)
    var size = p.dim(v, 2)
    if count == 1 or step == size:
        return p.reshape(v, [lines, count * size])
    var blocks = (size + step - 1) // step
    var total = count + blocks - 1
    var w = p.reshape(p.pad(v, 2, 0, blocks * step - size), [lines, count, blocks, step])
    w = p.pad(p.permute(w, [0, 2, 1, 3]), 2, 0, blocks)
    w = p.reshape(w, [lines, blocks * (total + 1), step])
    w = p.reshape(p.narrow(w, 1, 0, blocks * total), [lines, blocks, total, step])
    w = p.reshape(p.sum(w, [1]), [lines, total * step])
    return p.narrow(w, 1, 0, (count - 1) * step + size)


def _cut(mut p: RuleProgram, v: Int, count: Int, size: Int, step: Int) raises -> Int:
    """The adjoint of `_overlapped`: the `count` segments of the lines v."""
    var lines = p.dim(v, 0)
    if count == 1 or step == size:
        return p.reshape(v, [lines, count, size])
    var blocks = (size + step - 1) // step
    var total = count + blocks - 1
    var one = p.reshape(p.fit(v, 1, total * step), [lines, 1, total, step])
    var dims: List[Int] = [lines, blocks, total, step]
    var w = p.node(_OP_EXPAND, [one], dims, List[Float32](), ShapeN.of(dims))
    w = p.pad(p.reshape(w, [lines, blocks * total, step]), 1, 0, blocks)
    w = p.narrow(p.reshape(w, [lines, blocks, total + 1, step]), 2, 0, count)
    w = p.reshape(p.permute(w, [0, 2, 1, 3]), [lines, count, blocks * step])
    return p.narrow(w, 2, 0, size)


def _segments_back(mut p: RuleProgram, v: Int, seg: _Segments, factor: Int, n: Int) raises -> Int:
    """stft^T: v (lines, count, frequencies, 2) to the lines' n samples; `factor` `_scaled_window`'s."""
    var lines = p.dim(v, 0)
    var words: List[Int] = [0, 2, seg.nfft, lines, seg.count, seg.size]
    var w: Int
    if seg.onesided:
        w = p.node(_OP_RFFT_BACK, [v], words, fft_adjoint_pass(2), ShapeN.of([lines, seg.count, seg.size]))
    else:
        w = p.node(_OP_FFT_BACK, [v], words, fft_adjoint_pass(0), ShapeN.of([lines, seg.count, seg.size, 2]))
        w = _part(p, w, 0)
    w = p.mul(w, factor)
    if seg.trend.byte_length() > 0:
        w = p.call(String("signal.detrend"), [w],
                   rule_mark(String("data"), 0) + ", \"axis\": -1, \"type\": \"" + seg.trend + "\"",
                   [lines, seg.count, seg.size])
    # zeros past the extended signal were read as they are, and samples past the last segment not at all
    var line = p.fit(_overlapped(p, w, seg.step), 1, n + 2 * seg.edge)
    return _unextend(p, line, n, seg.edge, seg.kind)


def _sided(mut p: RuleProgram, v: Int, axis: Int, seg: _Segments, factor: Float32) raises -> Int:
    """The gradient of a density times `factor`, and twice it between the ends of a one-sided spectrum."""
    if not seg.onesided:
        return p.scale(v, factor)
    var twice = Float32(2) * factor
    return p.ends(v, axis, factor, twice, factor if seg.nfft % 2 == 0 else twice)


def _stft(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var shape = call.in_shapes[0].dims()
    var rank = len(shape)
    var axis = _axis_of(call, String("axis"), -1, rank)
    if axis < 0:
        return False
    var n = shape[axis]
    var seg = _Segments(call, n, 2, String(""), call.text("scaling", String("spectrum")) == "psd")
    var extended = not call.named("boundary") or call.is_text("boundary")
    if extended:
        var word = call.text("boundary", String("zeros"))
        seg.kind = _MIRROR if word == "even" else (_ODD if word == "odd" else (_NEAREST if word == "constant" else _ZERO))
    var geometry = sig_stft_geometry(n, seg.size, seg.size - seg.step, PAD_ODD if extended else PAD_NONE,
                                     call.truth("padded", True))
    seg.edge = geometry.edge
    seg.count = geometry.nseg
    var g = r.gradient()
    ref p = r.backward
    var order = List[Int]()
    for k in range(rank):  # small-loop(the signal's axes: at most 6)
        if k != axis:
            order.append(k)
    order.append(rank)
    order.append(axis)
    order.append(rank + 1)
    var v = p.permute(g, order)
    v = p.reshape(v, [p.shapes[g].count() // (2 * seg.count * seg.keep()), seg.count, seg.keep(), 2])
    var factor = _scaled_window(p, _window(p, call, seg.size, String("\"hann_periodic\"")), seg.root, seg.fs)
    v = _segments_back(p, v, seg, factor, n)
    v = _unrows(p, v, shape, axis)
    r.give(0, v)
    return True


def _power(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """welch, periodogram, spectrogram."""
    var shape = call.in_shapes[0].dims()
    var rank = len(shape)
    var axis = _axis_of(call, String("axis"), -1, rank)
    if axis < 0:
        return False
    var whole = shape[axis]
    var each = call.name == "signal.spectrogram"
    var single = call.name == "signal.periodogram"
    var window = _window_text(call, String("[\"tukey_periodic\", \"0.25\"]") if each else (
        String("\"boxcar\"") if single else String("\"hann_periodic\"")))
    var seg = _Segments(call, whole, 0 if single else (8 if each else 2), String("constant"),
                        call.text("scaling", String("density")) == "density")
    if _median(call, seg):
        return _median_refused(r)
    if not call.kept:
        return False
    var n = seg.size if single else whole  # periodogram reads the first nfft samples
    var lines = call.in_shapes[0].count() // whole
    # lane w1026: the spectra of the segments are the forward's own, kept for a recording call (`RuleCall.kept`): the
    # backward holds no input and runs no short-time transform
    var held = r.keep_kept([lines, seg.count, seg.keep(), 2])
    var g = r.gradient()
    ref p = r.backward
    var taper = _window(p, call, seg.size, window)
    var scale = _window_scale(p, taper, seg.root, seg.fs)
    var spectra = _kept_spectra(p, held, 0, lines, scale)
    if each:
        var order = List[Int]()
        for k in range(rank):  # small-loop(the signal's axes: at most 7)
            if k != axis:
                order.append(k)
        order.append(rank)
        order.append(axis)
        g = p.reshape(p.permute(g, order), [lines, seg.count, seg.keep(), 1])
    else:
        g = p.reshape(_rows(p, g, axis), [lines, 1, seg.keep(), 1])
    g = _sided(p, g, 2, seg, Float32(2) if each else Float32(2.0 / Float64(seg.count)))
    var factor = p.mul(taper, scale)
    var v = _segments_back(p, p.mul(spectra, g), seg, factor, n)
    v = _unrows(p, p.fit(v, 1, whole), shape, axis)
    r.give(0, v)
    return True


def _median(call: RuleCall, seg: _Segments) -> Bool:
    """The segments are met by their median, which for one or two of them is their mean."""
    return seg.count > 2 and call.text("average", String("mean")) == "median"


def _median_refused(mut r: RuleBuild) raises -> Bool:
    return _refused(r, String("average='median' takes the middle one of the segments' values, which has no derivative where ")
                    + "two of them meet; the rule serves average='mean'")


def _csd(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.output == 0:
        return _constant_output(r)
    var ix = call.array("x")
    var iy = call.array("y")
    if call.output != 1 or len(call.array_keys) != 2 or ix < 0 or iy < 0 or not call.complex:
        return False
    # the broadcast of both shapes; along the axis the shorter signal has zeros after it
    var dims = call.out_shape.dims()
    _ = dims.pop()
    var rank = len(dims)
    var axis = _axis_of(call, String("axis"), -1, rank)
    var sx = _aligned(call.in_shapes[ix], rank)
    var sy = _aligned(call.in_shapes[iy], rank)
    if axis < 0 or len(sx) != rank or len(sy) != rank:
        return False
    var n = max(sx[axis], sy[axis])
    var seg = _Segments(call, n, 2, String("constant"), call.text("scaling", String("density")) == "density")
    if _median(call, seg):
        return _median_refused(r)
    var window = _window_text(call, String("\"hann_periodic\""))
    if not call.kept:
        return False
    # each signal's gradient reads the other one's spectra alone, made over that signal's own lines as the forward's are.
    # Lane w1026: they are the forward's own, kept for a recording call (`RuleCall.kept`: x's lines, then y's), and no input
    # is held
    var lines_x = call.in_shapes[ix].count() // sx[axis]
    var lines_y = call.in_shapes[iy].count() // sy[axis]
    var held = r.keep_kept([lines_x + lines_y, seg.count, seg.keep(), 2])
    var g = r.gradient()
    g = _pair_rows(r.backward, g, axis)
    g = _sided(r.backward, g, 1, seg, Float32(1.0 / Float64(seg.count)))
    var taper = _window(r.backward, call, seg.size, window)
    var scale = _window_scale(r.backward, taper, seg.root, seg.fs)
    var factor = r.backward.mul(taper, scale)
    if r.wants(ix):
        var other = _kept_spectra(r.backward, held, lines_x, lines_y, scale)
        var v = _cross_back(r.backward, g, other, True, sx, sy, dims, axis, seg, factor, n)
        v = r.backward.reshape(v, call.in_shapes[ix].dims())
        r.give(ix, v)
    if r.wants(iy):
        var other = _kept_spectra(r.backward, held, 0, lines_x, scale)
        var v = _cross_back(r.backward, g, other, False, sy, sx, dims, axis, seg, factor, n)
        v = r.backward.reshape(v, call.in_shapes[iy].dims())
        r.give(iy, v)
    return True


def _aligned(shape: ShapeN, rank: Int) -> List[Int]:
    """The extents of `shape` with 1s before them to `rank` axes."""
    var own = shape.dims()
    while len(own) < rank:  # small-loop(the broadcast's axes: at most 7)
        own.insert(0, 1)
    return own^


def _cross_back(mut p: RuleProgram, g: Int, spectra: Int, conjugate: Bool, own: List[Int], other: List[Int],
                dims: List[Int], axis: Int, seg: _Segments, factor: Int, n: Int) raises -> Int:
    """The gradient, of shape `own`, of one signal of csd: P = conj(X) Y, Re = xr yr + xi yi, Im = xr yi - xi yr, so that of
    X is conj(G) Y (`conjugate`) and that of Y is G X. g: (lines of the answer, frequencies, 2); spectra: (lines of the other
    signal, segments, frequencies, 2); `own`, `other`, `dims`: the two signals' extents and the answer's, `axis` the signals'.
    An axis the signal was repeated along is summed in the product itself, a frequency at a time (a matrix product), so that
    nothing of the size of the answer times the segments is held: the products are of the size of the signal's own spectra."""
    var lead = List[Int]()  # the answer's axes of lines, and the other signal's
    var beside = List[Int]()
    var both = List[Int]()  # their places: along which both signals run (or neither) ..
    var free = List[Int]()  # .. this one alone ..
    var summed = List[Int]()  # .. and the other alone
    var b = 1
    var f = 1
    var s = 1
    for d in range(len(dims)):  # small-loop(the answer's axes: at most 7)
        if d == axis:
            continue
        if own[d] == 1 and dims[d] > 1:
            summed.append(len(lead))
            s *= dims[d]
        elif other[d] == 1 and dims[d] > 1:
            free.append(len(lead))
            f *= dims[d]
        else:
            both.append(len(lead))
            b *= dims[d]
        lead.append(dims[d])
        beside.append(other[d])
    var keep = seg.keep()
    # G as (both, frequencies, free, summed), the spectra as (both, frequencies, summed, segments)
    var g_dims = lead.copy()
    g_dims.append(keep)
    var g_order = both.copy()
    g_order.append(len(lead))
    g_order.extend(free.copy())
    g_order.extend(summed.copy())
    var z_dims = beside.copy()
    z_dims.append(seg.count)
    z_dims.append(keep)
    var z_order = both.copy()
    z_order.append(len(lead) + 1)
    z_order.extend(summed.copy())
    z_order.extend(free.copy())  # (of length 1 there)
    z_order.append(len(lead))
    var gs = List[Int]()
    var zs = List[Int]()
    for part in range(2):  # small-loop(the real and the imaginary parts)
        var one = p.permute(p.reshape(_part(p, g, part), g_dims), g_order)
        gs.append(p.reshape(one, [b, keep, f, s]))
        var two = p.permute(p.reshape(_part(p, spectra, part), z_dims), z_order)
        zs.append(p.reshape(two, [b, keep, s, seg.count]))
    var re = _met(p, gs[0], zs[0], s)
    var im = _met(p, gs[0], zs[1], s)
    var turned_re = _met(p, gs[1], zs[1], s)
    var turned_im = _met(p, gs[1], zs[0], s)
    if conjugate:
        re = p.add(re, turned_re)
        im = p.sub(im, turned_im)
    else:
        re = p.sub(re, turned_re)
        im = p.add(im, turned_im)
    var lines: List[Int] = [b * f, seg.count, keep]
    re = p.reshape(p.permute(re, [0, 2, 3, 1]), lines)
    im = p.reshape(p.permute(im, [0, 2, 3, 1]), lines)
    var v = _segments_back(p, _pairs(p, re, im), seg, factor, n)
    v = p.narrow(v, 1, 0, own[axis])  # (the zeros after the shorter signal)
    # the lines stand by `both`, then `free`: their axes back to the signal's order
    var places = both.copy()
    places.extend(free.copy())
    var made = List[Int]()
    for k in range(len(places)):  # small-loop(the signal's axes: at most 7)
        made.append(lead[places[k]])
        places[k] = places[k] if places[k] < axis else places[k] + 1
    made.append(own[axis])
    places.append(axis)
    var order = List[Int]()
    for d in range(len(dims)):  # small-loop(as above)
        for k in range(len(places)):  # small-loop(as above)
            if places[k] == d:
                order.append(k)
    return p.reshape(p.permute(p.reshape(v, made), order), own)


def _met(mut p: RuleProgram, g: Int, z: Int, summed: Int) raises -> Int:
    """g (b, k, f, s) times z (b, k, s, c), summed over s: (b, k, f, c)."""
    if summed == 1:
        return p.mul(g, z)
    return p.matmul(g, z)


def _istft(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """x[j] = sum_s f_s[p - s step] w[p - s step] c / norm[p], p = j + crop, f_s the inverse transform of segment s, c stft's
    divisor and norm the segments' sum of w^2, 1 where that is not above 1e-10."""
    var shape = _logical(call, 0, True)
    var rank = len(shape)
    if rank < 2:
        return False
    var count = shape[rank - 1]
    var frequencies = shape[rank - 2]
    var onesided = call.truth("input_onesided", True)
    var cut = sig_istft_lengths(frequencies, call.at("nperseg") >= 0, call.whole("nperseg", 0), call.at("nfft") >= 0,
                                call.whole("nfft", 0), call.at("noverlap") >= 0, call.whole("noverlap", 0), onesided)
    var size = cut.nperseg
    var step = size - cut.noverlap
    var crop = size // 2 if call.truth("boundary", True) else 0
    var g = r.gradient()
    ref p = r.backward
    var made = call.out_shape.d[rank - 2]
    var lines = call.in_shapes[0].count() // (2 * count * frequencies)
    # the norm of each sample, and the window times c
    var w = _window(p, call, size, String("\"hann_periodic\""))
    var squares = p.mul(w, w)
    var every: List[Int] = [1, count, size]
    var added = _overlapped(p, p.node(_OP_EXPAND, [squares], every, List[Float32](), ShapeN.of(every)), step)
    added = p.narrow(added, 1, crop, made)
    var above = p.compare(RULE_GT, added, p.number(added, _NOLA_FLOOR))
    var norm = p.pick(above, added, p.number(added, Float32(1)))
    var scale: Int
    if call.text("scaling", String("spectrum")) == "psd":
        scale = p.sqrt(p.scale(p.sum(squares, [0]), Float32(call.real("fs", 1.0))))
    else:
        scale = p.sum(w, [0])
    var factor = p.mul(w, scale)
    # G over the norm as segments, a complex signal's two parts as lines of their own
    var parts = 1 if onesided else 2
    if onesided:
        g = p.reshape(g, [lines, made])
    else:
        g = p.permute(p.reshape(g, [lines, made, 2]), [0, 2, 1])
        g = p.reshape(g, [2 * lines, made])
    var v = _cut(p, p.pad(p.div(g, norm), 1, crop, crop), count, size, step)
    v = p.fit(p.mul(v, factor), 2, cut.nfft)
    var words: List[Int] = [0, 2, cut.nfft, lines, count, frequencies]
    var answer = ShapeN.of([lines, count, frequencies, 2])
    if onesided:
        v = p.node(_OP_IRFFT_BACK, [v], words, fft_adjoint_pass(3), answer)
    else:
        v = p.permute(p.reshape(v, [lines, parts, count, cut.nfft]), [0, 2, 3, 1])
        v = p.node(_OP_IFFT_BACK, [v], words, fft_adjoint_pass(1), answer)
    v = p.reshape(p.permute(v, [0, 2, 1, 3]), call.in_shapes[0].dims())
    r.give(0, v)
    return True


# ---------------------------------------------------------------- the chirp transform

def _written_number(arguments: String, name: String, mut re: Float64, mut im: Float64) raises -> Int:
    """The one number the call wrote for array argument `name`: 1, its parts in re and im; 0: not given; 2: a tensor."""
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=max(arguments.byte_length(), 1))
    var view = arguments.as_bytes()
    for i in range(len(view)):  # small-loop(the arguments' JSON bytes, once per binding)
        raw.append(view[i])
    var root = json_parse(doc, raw)
    var node = json_member(doc, root, name)
    if node >= 0 and json_kind(doc, node) == JSON_NUMBER:  # (a number as a C caller may write it, unmarked)
        re = json_number_value(doc.text[node].copy())
        im = Float64(0)
        return 1
    if node < 0 or json_kind(doc, node) != JSON_OBJECT:
        return 0
    var held = json_member(doc, node, "@array")
    if held < 0:
        return 2
    var items = List[Int]()
    if json_kind(doc, held) == JSON_ARRAY:
        for i in range(json_count(doc, held)):  # small-loop(one number: one item or two)
            items.append(json_item(doc, held, i))
    else:
        items.append(held)
    var dtype = json_member(doc, node, "@dtype")
    var code = json_number_int(doc, dtype) if dtype >= 0 else MEMBER_F64
    var complex = code == MEMBER_C64 or code == MEMBER_C128
    if len(items) != (2 if complex else 1):
        return 2
    for i in range(len(items)):  # small-loop(as above)
        if json_kind(doc, items[i]) != JSON_NUMBER:
            return 2
    re = json_number_value(doc.text[items[0]].copy())
    im = json_number_value(doc.text[items[1]].copy()) if complex else Float64(0)
    return 1


def _complex_text(re: Float64, im: Float64) -> String:
    """One complex128 number as the saved form's array of no axis."""
    return (String("{\"@array\": [") + String(re) + ", " + String(im) + "], \"@dtype\": " + String(MEMBER_C128)
            + ", \"@shape\": []}")


def _turning(mut p: RuleProgram, x: Int, n: Int, turns: Float64, dims: List[Int]) raises -> Int:
    """sum_k x_k exp(-2 pi i k j `turns`), j = 0 .. n - 1, over the last axis: signal.zoom_fft."""
    return p.call(String("signal.zoom_fft"), [x],
                  rule_mark(String("x"), 0) + ", \"fn\": [0.0, " + String(Float64(n) * turns) + "], \"m\": " + String(n)
                  + ", \"fs\": 1.0, \"axis\": -1", dims)


def _spiralling(mut p: RuleProgram, x: Int, n: Int, w: String, dims: List[Int]) raises -> Int:
    """sum_k x_k w^(k j), j = 0 .. n - 1, over the last axis: signal.czt."""
    return p.call(String("signal.czt"), [x],
                  rule_mark(String("x"), 0) + ", \"m\": " + String(n) + ", \"w\": " + w + ", \"axis\": -1", dims)


def _chirp(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """czt, zoom_fft: X_k = sum_n x_n a^-n w^(n k)."""
    var ix = call.array("x")
    if call.output != 0 or ix < 0 or not call.complex or call.in_ids[ix]:
        return False
    var rank = call.out_shape.ndim - 1
    var pairs = call.in_shapes[ix].ndim == rank + 1
    var shape = _logical(call, ix, pairs)
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    if axis < 0 or len(shape) != rank:
        return False
    var n = shape[axis]
    var m = call.out_shape.d[axis]
    # w = exp(-2 pi i `turns`), or the number the call gave; 1 / a likewise
    var turns = 1.0 / Float64(m)
    var start = Float64(0)
    var w = String("")
    var a = String("")
    if call.name == "signal.zoom_fft":
        var k = call.at("fn")
        if k < 0:
            return False
        ref band = call.values[k]
        var many = len(band.numbers)
        var f1 = band.numbers[0] if many == 2 else Float64(0)
        var f2 = band.numbers[many - 1] if many > 0 else band.number
        var fs = call.real("fs", 2.0)
        turns = (f2 - f1) / (fs * Float64(m - 1 if call.truth("endpoint", False) else m))
        start = f1 / fs
    else:
        var re = Float64(0)
        var im = Float64(0)
        var given = _written_number(arguments, String("w"), re, im)
        if given == 1:
            w = _complex_text(re, im)
        var begun = _written_number(arguments, String("a"), re, im)
        if begun == 1 and not (re == 1.0 and im == 0.0):
            var size = re * re + im * im
            a = _complex_text(re / size, -im / size)
        if given == 2 or begun == 2:
            return _refused(r, String("w and a are read where the rule is made, and one of them is a tensor; the rule ")
                            + "serves x, with w and a given as numbers")
    var g = r.gradient()
    g = _pair_rows(r.backward, g, axis)
    ref p = r.backward
    var lines = p.dim(g, 0)
    # the transform of conj G = Gr - i Gi, both parts in one call
    var both = p.permute(g, [2, 0, 1])
    var dims: List[Int] = [2, lines, n, 2]
    var made: Int
    if w.byte_length() == 0:
        made = _turning(p, both, n, turns, dims)
    else:
        made = _spiralling(p, both, n, w, dims)
    var of_re = p.reshape(p.narrow(made, 0, 0, 1), [lines, n, 2])
    var of_im = p.reshape(p.narrow(made, 0, 1, 1), [lines, n, 2])
    var re = p.add(_part(p, of_re, 0), _part(p, of_im, 1))
    var im = p.sub(_part(p, of_re, 1), _part(p, of_im, 0))
    if start != 0.0 or a.byte_length() > 0:
        # a^-j, j = 0 .. n - 1: the same transform of (0, 1)
        var second = p.pad(p.full([1], Float32(1)), 0, 1, 0)
        var spun: Int
        if a.byte_length() == 0:
            spun = _turning(p, second, n, start, [n, 2])
        else:
            spun = _spiralling(p, second, n, a, [n, 2])
        var cr = _part(p, spun, 0)
        var ci = _part(p, spun, 1)
        var turned = p.sub(p.mul(cr, re), p.mul(ci, im))
        im = p.add(p.mul(cr, im), p.mul(ci, re))
        re = turned
    var v: Int
    if pairs:
        v = _unpair_rows(p, _pairs(p, re, p.scale(im, Float32(-1))), shape, axis)
    else:
        v = _unrows(p, re, shape, axis)
    r.give(ix, v)
    return True


# ---------------------------------------------------------------- the Savitzky-Golay filter

def _savgol(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """y[i] = sum_j c_j x(i + j - left), j < size, x extended; 'interp': the first and the last half window from the
    polynomials of the first and the last window."""
    var shape = call.in_shapes[0].dims()
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    var size = call.whole("window_length", 0)
    if axis < 0 or size < 1:
        return False
    var n = shape[axis]
    var mode = call.text("mode", String("interp"))
    var half = size // 2
    var short = 1 if size % 2 == 0 else 0
    var g = r.gradient()
    g = _rows(r.backward, g, axis)
    ref p = r.backward
    var fitted = (_member(call, String("window_length"), String("0")) + _member(call, String("polyorder"), String("0"))
                  + _member(call, String("deriv"), String("0")) + _member(call, String("delta"), String("1.0")))
    var v = -1
    if mode != "interp" or n > 2 * half:
        # (the members begin with a comma: `use` first)
        var c = p.call(String("signal.savgol_coeffs"), List[Int](), String("\"use\": \"dot\"") + fitted, [size])
        if mode == "interp":
            var middle = _full_convolution(p, p.narrow(g, 1, half, n - 2 * half), c)
            v = p.pad(middle, 1, short, 0)
        else:
            var kind = _ZERO if mode == "constant" else (_WRAP if mode == "wrap" else (
                _MIRROR if mode == "mirror" else _NEAREST))
            v = _unextend(p, _full_convolution(p, g, c), n, half - short, kind)
    if mode == "interp" and half > 0:
        # row i of `ends`: the weights of a window's samples in its place i
        var units = p.pattern(size, RULE_EQ)
        var ends = p.call(String("signal.savgol_filter"), [units],
                          rule_mark(String("x"), 0) + fitted + ", \"axis\": 0, \"mode\": \"interp\"", [size, size])
        var first = p.matmul(p.narrow(g, 1, 0, half), p.narrow(ends, 0, 0, half))
        var last = p.matmul(p.narrow(g, 1, n - half, half), p.narrow(ends, 0, size - half, half))
        var edges = p.add(p.pad(first, 1, 0, n - size), p.pad(last, 1, n - size, 0))
        v = edges if v < 0 else p.add(v, edges)
    v = _unrows(p, v, shape, axis)
    r.give(0, v)
    return True


# ---------------------------------------------------------------- wavelets

struct _Wavelet(Copyable, Movable):
    """A discrete wavelet transform's settings: the JSON text of the wavelet of its transpose (`wavelet_adjoint`) and the
    filters' length, the mode (SIG_EXT_*) and its extension; `periodic`: periodization, whose transforms have forms of their
    own."""
    var text: String
    var taps: Int
    var mode: Int
    var kind: Int
    var periodic: Bool

    def __init__(out self, call: RuleCall) raises:
        var name = call.text("wavelet", String(""))
        self.taps = wavelet_taps(wavelet_order(name))
        self.text = String("\"") + wavelet_adjoint(name) + "\""
        self.mode = wave_mode_code(call.text("mode", String("symmetric")).lower())
        self.periodic = self.mode == SIG_EXT_PERIODIZATION
        self.kind = _SYMMETRIC
        if self.mode == SIG_EXT_ZERO:
            self.kind = _ZERO
        elif self.mode == SIG_EXT_CONSTANT:
            self.kind = _NEAREST
        elif self.mode == SIG_EXT_REFLECT:
            self.kind = _MIRROR
        elif self.mode == SIG_EXT_PERIODIC:
            self.kind = _WRAP
        elif self.mode == SIG_EXT_ANTISYMMETRIC:
            self.kind = _ANTISYMMETRIC
        elif self.mode == SIG_EXT_SMOOTH:
            self.kind = _SMOOTH
        elif self.mode == SIG_EXT_ANTIREFLECT:
            self.kind = _ODD

    def settings(self) -> String:
        """The members of a transform that reads zeros past its ends, or periodically."""
        return (String(", \"wavelet\": ") + self.text + ", \"mode\": " + (String("\"periodization\"") if self.periodic
                                                                         else String("\"zero\"")) + ", \"axis\": -1")

    def length(self, n: Int) -> Int:
        """The coefficients of n samples."""
        return dwt_length(n, self.taps, self.mode)

    def samples(self, m: Int) -> Int:
        """The samples of m coefficients."""
        return idwt_length(m, self.taps, self.mode)


def _dwt_back(mut p: RuleProgram, g: Int, detail: Bool, n: Int, wave: _Wavelet) raises -> Int:
    """dwt^T: the gradient g of the approximation or the detail coefficients (lines, m) to the n samples."""
    var lines = p.dim(g, 0)
    var name = String("cD") if detail else String("cA")
    var members = rule_mark(name, 0) + wave.settings()
    if wave.periodic:
        var whole = 2 * p.dim(g, 1)
        var v = p.call(String("signal.idwt"), [g], members, [lines, whole])
        if n == whole:
            return v
        # an odd length stands with its last sample twice
        return p.add(p.narrow(v, 1, 0, n), p.pad(p.narrow(v, 1, n, 1), 1, n - 1, 0))
    var around = (wave.taps - 2) // 2
    var wide = p.pad(g, 1, around, around)
    var v = p.call(String("signal.idwt"), [wide], members, [lines, wave.samples(p.dim(wide, 1))])
    return _unextend(p, v, n, wave.taps - 2, wave.kind)


def _dwt(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var shape = call.in_shapes[0].dims()
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    var wave = _Wavelet(call)
    if axis < 0 or wave.taps < 2 or call.output > 1:
        return False
    var g = r.gradient()
    g = _rows(r.backward, g, axis)
    var v = _dwt_back(r.backward, g, call.output == 1, shape[axis], wave)
    v = _unrows(r.backward, v, shape, axis)
    r.give(0, v)
    return True


def _wavedec(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """[cA_L, cD_L, .., cD_1]: item 0 through every level's approximation, item j the detail of level L + 1 - j."""
    var shape = call.in_shapes[0].dims()
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    var wave = _Wavelet(call)
    var item = call.output - 1  # (the one output's part j is number j + 1: autograd/function_node.mojo THE NUMBERS)
    if axis < 0 or wave.taps < 2 or item < 0:
        return False
    var level = call.whole("level", dwt_max_level(shape[axis], wave.taps))
    if item > level:
        return False
    var lengths: List[Int] = [shape[axis]]
    for k in range(level):  # small-loop(the levels)
        lengths.append(wave.length(lengths[k]))
    var v = r.gradient()
    v = _rows(r.backward, v, axis)
    var k = level if item == 0 else level + 1 - item
    var detail = item > 0
    while k > 0:  # small-loop(the levels, from the item's own up)
        v = _dwt_back(r.backward, v, detail, lengths[k - 1], wave)
        detail = False
        k -= 1
    v = _unrows(r.backward, v, shape, axis)
    r.give(0, v)
    return True


def _idwt_back(mut p: RuleProgram, g: Int, m: Int, wave: _Wavelet) raises -> Int:
    """idwt^T: the gradient of the approximation coefficients, (lines, m); output 1 of the same call is the details'."""
    return p.call(String("signal.dwt"), [g], rule_mark(String("data"), 0) + wave.settings(), [p.dim(g, 0), m])


def _idwt(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ia = call.array("cA")
    var ide = call.array("cD")
    if call.output != 0 or (ia < 0 and ide < 0) or len(call.array_keys) != (1 if ia < 0 or ide < 0 else 2):
        return False
    var shape = call.in_shapes[ia if ia >= 0 else ide].dims()
    var axis = _axis_of(call, String("axis"), -1, len(shape))
    var wave = _Wavelet(call)
    if axis < 0 or wave.taps < 2:
        return False
    var g = r.gradient()
    g = _rows(r.backward, g, axis)
    var lines = r.backward.dim(g, 0)
    var approximation = _idwt_back(r.backward, g, shape[axis], wave)
    if r.wants(ide):
        var details = r.backward.output(approximation, 1, [lines, shape[axis]])
        details = _unrows(r.backward, details, shape, axis)
        r.give(ide, details)
    if r.wants(ia):
        approximation = _unrows(r.backward, approximation, shape, axis)
        r.give(ia, approximation)
    return True


def _waverec(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """idwt from the coarsest level up; an approximation one longer than its details was read without its last value."""
    var count = len(call.array_keys)
    if call.output != 0 or count < 1:
        return False
    var rank = call.in_shapes[call.array_inputs[0]].ndim
    var axis = _axis_of(call, String("axis"), -1, rank)
    var wave = _Wavelet(call)
    if axis < 0 or wave.taps < 2:
        return False
    var v = r.gradient()
    v = _rows(r.backward, v, axis)
    var lines = r.backward.dim(v, 0)
    for back in range(count - 1):  # small-loop(the levels, the finest first)
        var i = call.array_inputs[count - 1 - back]
        var shape = call.in_shapes[i].dims()
        var m = shape[axis]
        v = _idwt_back(r.backward, v, m, wave)
        if r.wants(i):
            var details = r.backward.output(v, 1, [lines, m])
            details = _unrows(r.backward, details, shape, axis)
            r.give(i, details)
        # what this level read as its approximation: the level's below, or the first array
        var below = call.in_shapes[call.array_inputs[count - 2 - back]].d[axis]
        v = r.backward.fit(v, 1, below if back == count - 2 else wave.samples(below))
    var first = call.array_inputs[0]
    v = _unrows(r.backward, v, call.in_shapes[first].dims(), axis)
    r.give(first, v)
    return True


def _cwt(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """coefs[s, t] = sum_u K_s[t - u] x[u], |t - u| < n: K_s the transform of a unit impulse with n - 1 zeros on each side."""
    var shape = call.in_shapes[0].dims()
    var rank = len(shape)
    var axis = _axis_of(call, String("axis"), -1, rank)
    if axis < 0 or call.out_shape.ndim != rank + 1:
        return False
    var n = shape[axis]
    var scales = call.out_shape.d[0]
    var g = r.gradient()
    ref p = r.backward
    # (scales, lines, n)
    var order: List[Int] = [0]
    for k in range(rank):  # small-loop(the signal's axes: at most 7)
        if k != axis:
            order.append(k + 1)
    order.append(axis + 1)
    var lines = p.shapes[g].count() // (scales * n)
    g = p.reshape(p.permute(g, order), [scales, lines, n])
    var impulse = p.pad(p.full([1], Float32(1)), 0, n - 1, n - 1)
    var answers = p.call(String("signal.cwt"), [impulse],
                         rule_mark(String("data"), 0) + _member(call, String("scales"), String("null"))
                         + _member(call, String("wavelet"), String("null")) + _member(call, String("precision"), String("12"))
                         + ", \"axis\": -1", [scales, 2 * n - 1])
    var kernel = p.reshape(p.flip(answers, [1]), [scales, 1, 2 * n - 1])
    var v = p.call(String("signal.fftconvolve"), [kernel, g],
                   rule_mark(String("in1"), 0) + ", " + rule_mark(String("in2"), 1)
                   + ", \"mode\": \"valid\", \"axes\": [2]", [scales, lines, n])
    v = p.reshape(p.sum(v, [0]), [lines, n])
    v = _unrows(p, v, shape, axis)
    r.give(0, v)
    return True


# ================================================================================================ the packet tree
def _packet_fold(mut p: RuleProgram, g: Int, level: Int, lengths: List[Int], by_frequency: Bool, wave: _Wavelet) raises -> Int:
    """The adjoint of the decomposition into the 2^level nodes of one level: g, (nodes * lines, lengths[level]), the nodes in the
    order asked, to the signal's (lines, lengths[0]). A parent's two children stand side by side, 'a' first; by frequency the
    children of every second parent stand the other way round (pywt's Gray code i ^ (i >> 1): the last character of place
    2 q is the last bit of q), and their parents stand by frequency again."""
    var v = g
    for k in range(level, 0, -1):  # small-loop(the tree's levels)
        var m = lengths[k]
        var parents = 1 << (k - 1)
        var lines = p.dim(v, 0) // (2 * parents)
        var low: Int
        var high: Int
        if by_frequency and parents > 1:
            var four = p.reshape(v, [parents // 2, 4, lines, m])
            low = p.join([p.narrow(four, 1, 0, 1), p.narrow(four, 1, 3, 1)], 1)
            high = p.join([p.narrow(four, 1, 1, 1), p.narrow(four, 1, 2, 1)], 1)
        else:
            var two = p.reshape(v, [parents, 2, lines, m])
            low = p.narrow(two, 1, 0, 1)
            high = p.narrow(two, 1, 1, 1)
        low = p.reshape(low, [parents * lines, m])
        high = p.reshape(high, [parents * lines, m])
        low = _dwt_back(p, low, False, lengths[k - 1], wave)
        high = _dwt_back(p, high, True, lengths[k - 1], wave)
        v = p.add(low, high)
    return v


def packet_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """signal.WaveletPacket's get_level, tree[path] and reconstruct in the data the tree was made of (the node's last input;
    signal/rule_rows_transforms.mojo). A node is dwt after dwt, a or d by its path, and a level all of them, so the gradient is
    `_dwt_back` from the path's last character to its first. reconstruct is idwt of the leaves level by level, its answer cut to
    each level's length: idwt's adjoint down to the leaves, then the decomposition's. The root is the data, but after
    reconstruct(update=True) it is what that call answered, and the guard refuses it. `order` and `path` are the call's own, read
    from its text (the named values here are the construction's)."""
    var x = len(call.in_shapes) - 1
    if x < 0 or call.in_ids[x] or call.output != 0 or call.complex:
        return False
    var given = call.in_shapes[x].dims()
    if len(given) < 1 or len(given) > 2:
        return False
    var shape = given.copy()
    if len(given) == 1:  # (a 1-D signal is one row)
        shape = [1, given[0]]
    var axis = _axis_of(call, String("axis"), -1, 2)
    var wave = _Wavelet(call)
    if axis < 0 or wave.taps < 2:
        return False
    var n = shape[axis]
    var lines = shape[1 - axis]
    if n < 1 or lines < 1:
        return False
    var deepest = call.whole("maxlevel", -1)
    if deepest < 0:
        deepest = dwt_max_level(n, wave.taps)
    var lengths: List[Int] = [n]
    for k in range(deepest):  # small-loop(the tree's levels)
        lengths.append(wave.length(lengths[k]))
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var root = json_parse(doc, raw)
    var v: Int
    if call.name.endswith(".get_level"):
        if call.out_shape.ndim != 2:
            return False
        var nodes = call.out_shape.d[0]
        var level = 0
        while (1 << level) < nodes:  # small-loop(the tree's levels)
            level += 1
        if level < 1 or level > deepest or (1 << level) != nodes or call.out_shape.d[1] != lines * lengths[level]:
            return False
        var order = json_member(doc, root, String("order"))
        var by_frequency = order >= 0 and json_kind(doc, order) == JSON_STRING and json_string(doc, order) == "freq"
        v = r.gradient()
        if axis == 0:  # (a node's row holds its coefficients as they lie: every column's first one, then the second)
            v = r.backward.reshape(v, [nodes, lengths[level], lines])
            v = r.backward.permute(v, [0, 2, 1])
        v = r.backward.reshape(v, [nodes * lines, lengths[level]])
        v = _packet_fold(r.backward, v, level, lengths, by_frequency, wave)
    elif call.name.endswith(".__getitem__"):
        var at = json_member(doc, root, String("path"))
        if at < 0 or json_kind(doc, at) != JSON_STRING:
            return False
        var path = json_string(doc, at)
        var letters = path.as_bytes()
        var level = len(letters)
        if level > deepest or call.out_shape.count() != lines * lengths[level]:
            return False
        if level == 0:
            var held = r.guard.reshape(r.n, given)
            var same = r.guard.compare(RULE_EQ, held, x)
            var moved = r.guard.sub(r.guard.full(given, Float32(1)), same)
            r.refuse_if(moved, String("reconstruct(update=True) put its own answer in the place of the tree's data: ask for the ")
                        + "gradient of what reconstruct answered")
        var node = shape.copy()
        node[axis] = lengths[level]
        v = r.gradient()
        v = r.backward.reshape(v, node)
        v = _rows(r.backward, v, axis)
        for k in range(level, 0, -1):  # small-loop(the path's characters)
            v = _dwt_back(r.backward, v, Int(letters[k - 1]) == ord("d"), lengths[k - 1], wave)
    else:
        if call.out_shape.count() != lines * n:
            return False
        v = r.gradient()
        v = r.backward.reshape(v, shape)
        v = _rows(r.backward, v, axis)
        for k in range(1, deepest + 1):  # small-loop(the tree's levels)
            var m = lengths[k]
            var count = r.backward.dim(v, 0)
            var wide = r.backward.fit(v, 1, wave.samples(m))
            var low = _idwt_back(r.backward, wide, m, wave)
            var high = r.backward.output(low, 1, [count, m])
            # (each parent's children side by side, before its next line)
            var parents = 1 << (k - 1)
            low = r.backward.reshape(low, [parents, 1, lines, m])
            high = r.backward.reshape(high, [parents, 1, lines, m])
            v = r.backward.reshape(r.backward.join([low, high], 1), [2 * parents * lines, m])
        v = _packet_fold(r.backward, v, deepest, lengths, False, wave)
    v = _unrows(r.backward, v, shape, axis)
    v = r.backward.reshape(v, given)
    r.give(x, v)
    return True
