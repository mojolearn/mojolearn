# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF scipy.signal's RESPONSES, 2-D CONVOLUTIONS, SMOOTHERS AND WAVEFORMS (lane w752, 2026-12-23): the
table "mojolearn.signal.samples.v1", one Python-free `NativeDescriptorCall` per column (`signal_samples_fn_v1[DEVICE]`:
DEVICE False the host column, True this library's GPU), whose work is signal/samples_run.mojo's over the one body
signal/samples_cells.mojo. core/schema/functions/signal_samples.json describes the public functions.

THE REQUEST (descriptor; borrowed until return):
  addresses (SM_ADDRESSES): 0 .. 2 the arrays in the row's order (0: not given), 3 and 4 the lists of numbers (float64)
  ints (SM_INTS): 9 k array k's rank, 9 k + 1 .. 9 k + 8 its extents (k = 0 .. 2), 27 + k its dtype; 30, 31 the counts of
    lists 3, 4; 32 .. 39 the operation's parameters, as its function names them
  floats (SM_FLOATS): 0 .. 5 the operation's
THE RESULT: a RESULT this entry mints. An answer made of the caller's samples is float32 when every array of samples is,
else float64; a response and a waveform are complex128 / float64. The arithmetic is float64 on every column.

ON THE HOST, on every column: the admission, a smoother's weights (a few dozen numbers, made of the call's integers), and the
float64 form of what is uploaded (the samples' words; the frequencies in radians, one product each), split over the cores. A response's value at a frequency is a cell, on the device for a device request.

THE SAVITZKY-GOLAY WEIGHTS (`savgol_row`): the least-squares polynomial of the window, or a derivative of it, at one place.
The polynomials orthogonal over the window's places are made by their three-term recurrence, so no system is solved and a
long window or a high order loses no digits; SciPy solves the powers' normal problem by lstsq, the same weights.

CARE: once per call. No state."""
from core.d64_words import dsqrt64, dw
from core.device_lent import LentAnswers, on_device_array  # lane w890: an array lent on the device
from core.device_write import on_device
from core.fn_entry_kit import (
    FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, FnArray, FnIntPtr, FnResult, fn_array, fn_numbers, fn_shape_text,
)
from core.fn_words import fn_word_int
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.tails64 import log1p64
from image.ndi_admit import NDI_MAX_ELEMENTS
from image.ndi_body import ndi_rank_few
from image.ndi_program import NdiProgram, NdiWindow
from image.resample_body import IMG_FMODE_CONSTANT
from image.seam_ndi import seam_ndi_ranked
from signal.design_cells import StepArgs
from signal.form_cells import FC_ROOTS, FH_COLS, FH_ROOTS, FORM_HEAD, form_roots_words
from signal.form_run import FORM_WORDS, FormRun
from signal.result_put import few_on_cpu, put_i64, put_number, put_vector
from signal.samples_cells import (
    EDGE_FIT, SA_CHIRP_HYPERBOLIC, SA_CHIRP_LINEAR, SA_CHIRP_LOGARITHMIC, SA_CHIRP_QUADRATIC,
    SA_CHIRP_QUADRATIC_END, SA_CONVOLVE2D, SA_CONVOLVE2D_PAIRS, SA_DELAY, SA_PULSE, SA_PULSE_ENVELOPE, SA_RESPONSE_ANALOG,
    SA_RESPONSE_DIGITAL, SA_RESPONSE_ROOTS_ANALOG, SA_RESPONSE_ROOTS_DIGITAL, SA_RESPONSE_SECTIONS, SA_SAVGOL,
    SA_SAWTOOTH, SA_SAWTOOTH_EACH, SA_SQUARE, SA_SQUARE_EACH, SA_SWEEP_POLY,
)
from signal.samples_run import SampleTables, samples_run, samples_words
from signal.sig_math import C64, PI64, log64, m64
from signal.system_cells import SC_JOINED, SC_TALLY, TALLY_RUN
from signal.system_run import frequencies_from
from signal.device.coef_device import CoefArray, coef_pairs, coef_put, coef_sos_words  # lane w1281
from signal.device.sig_device import _SIG_DEVCTX_SLOT

comptime SM_ABI = "mojolearn.signal.samples.v1"
comptime SM_OPERATION_COUNT = 19
comptime SM_OPERATIONS = "0 freqz -;1 freqz_sos -;2 freqz_zpk -;3 freqs -;4 freqs_zpk -;5 group_delay -;6 convolve2d -;7 correlate2d -;8 correlation_lags -;9 order_filter -;10 medfilt -;11 medfilt2d -;12 savgol_coeffs -;13 savgol_filter -;14 chirp -;15 gausspulse -;16 sawtooth -;17 square -;18 sweep_poly -"
comptime SM_ADDRESSES = 5
comptime SM_INTS = 40
comptime SM_FLOATS = 6

comptime SM_FREQZ = 0
comptime SM_FREQZ_SOS = 1
comptime SM_FREQZ_ZPK = 2
comptime SM_FREQS = 3
comptime SM_FREQS_ZPK = 4
comptime SM_GROUP_DELAY = 5
comptime SM_CONVOLVE2D = 6
comptime SM_CORRELATE2D = 7
comptime SM_CORRELATION_LAGS = 8
comptime SM_ORDER_FILTER = 9
comptime SM_MEDFILT = 10
comptime SM_MEDFILT2D = 11
comptime SM_SAVGOL_COEFFS = 12
comptime SM_SAVGOL_FILTER = 13
comptime SM_CHIRP = 14
comptime SM_GAUSSPULSE = 15
comptime SM_SAWTOOTH = 16
comptime SM_SQUARE = 17
comptime SM_SWEEP_POLY = 18

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: the frequencies of one task
comptime FREQ_CHUNK = 65536


# ---------------------------------------------------------------- the operands


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, 27 + k)


def samples_here(x: FnArray, there: Bool) raises -> List[UInt64]:
    """`samples_of` an operand of `SampleTables`; none of one that lies on the device (`lend_a`, `lend_b` name it)."""
    if there:
        return List[UInt64]()
    return samples_of(x)


def samples_of(x: FnArray) raises -> List[UInt64]:
    """x's words as float64 (float32, float64, int32, int64; a complex array as its pairs), over the host's cores."""
    var n = x.count()
    if n == 0:
        return List[UInt64]()
    if x.dtype == FN_F32:
        return samples_words[DType.float32](x.address, n)
    if x.dtype == FN_F64:
        return samples_words[DType.float64](x.address, n)
    if x.dtype == FN_C128:
        return samples_words[DType.float64](x.address, 2 * n)
    if x.dtype == FN_C64:
        return samples_words[DType.float32](x.address, 2 * n)
    if x.dtype == FN_I32:
        return samples_words[DType.int32](x.address, n)
    if x.dtype == FN_I64:
        return samples_words[DType.int64](x.address, n)
    raise Error("TypeError: mojolearn.signal: an array of dtype code " + String(x.dtype) + " is not a number array")


def _roots(x: FnArray, what: String) raises -> List[C64]:
    """A filter's roots or coefficients, 1-D, real or complex128 (a number is one of one)."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    var pair = x.dtype == FN_C128
    var words = fn_numbers(x.address, x.count() * (2 if pair else 1))
    var v = List[C64]()
    for i in range(x.count()):  # small-loop(a filter's roots)
        v.append(C64(words[2 * i], words[2 * i + 1]) if pair else C64(words[i], Float64(0)))
    return v^


def _as_words(values: List[Float64]) -> List[UInt64]:
    var w = List[UInt64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a filter's or a waveform's few numbers, or the frequencies)
        w.append(dw(values[i]))
    return w^


def _root_words(roots: List[C64]) -> List[UInt64]:
    var w = List[UInt64]()
    for i in range(len(roots)):  # small-loop(a filter's roots)
        w.append(dw(roots[i].re))
        w.append(dw(roots[i].im))
    return w^


def _none() -> List[UInt64]:
    return List[UInt64]()


def _single(name: String, dtype: Int) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


# ---------------------------------------------------------------- the responses


struct _Frequencies(Movable):
    """The caller's frequencies `f` and the radians `w` the response is taken at."""
    var f: List[Float64]
    var w: List[Float64]

    def __init__(out self):
        self.f = List[Float64]()
        self.w = List[Float64]()


def _digital(a: FnIntPtr, q: FnIntPtr, f: _F64P, nyquist: Bool) raises -> _Frequencies:
    """worN of a digital response: 32 its form (0 None, 1 a count, 2 frequencies), 33 the count, 34 whole; f[0] fs."""
    var fs = f[unsafe_offset=0]
    if not (fs > 0.0 and fs - fs == 0.0):
        raise Error("ValueError: Sampling frequency fs must be positive and finite, got " + String(fs))
    var form = fn_word_int(q, 32)
    var g = _Frequencies()
    if form == 2:
        g.f = fn_numbers(a[unsafe_offset=3], q[unsafe_offset=30])
        var given = len(g.f)
        g.w = List[Float64](length=given, fill=Float64(0))

        def radians(t: Int) {mut g, imm fs, imm given}:
            for i in range(t * FREQ_CHUNK, min((t + 1) * FREQ_CHUNK, given)):  # parallel: this task's frequencies
                g.w[i] = m64(2.0 * PI64, g.f[i]) / fs

        host_parallelize(radians, (given + FREQ_CHUNK - 1) // FREQ_CHUNK, given * 8)
        return g^
    var n = fn_word_int(q, 33) if form == 1 else 512
    if n < 0:
        raise Error("ValueError: worN must be nonnegative, got " + String(n))
    var whole = q[unsafe_offset=34] != 0
    var steps = max(n - 1 if nyquist and not whole else n, 1)
    # the share of the half circle a step is counted in (of the whole one, twice)
    var turns = Float64(2.0 if whole else 1.0)
    g.f = List[Float64](length=n, fill=Float64(0))
    g.w = List[Float64](length=n, fill=Float64(0))

    def spaced(t: Int) {mut g, imm fs, imm steps, imm turns, imm n}:
        for i in range(t * FREQ_CHUNK, min((t + 1) * FREQ_CHUNK, n)):  # parallel: this task's frequencies
            var share = Float64(i) / Float64(steps) * turns
            g.f[i] = m64(share, fs) * 0.5
            g.w[i] = m64(share, PI64)

    host_parallelize(spaced, (n + FREQ_CHUNK - 1) // FREQ_CHUNK, n * 8)
    return g^


def _analog[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, above: FnArray, below: FnArray, coefficients: Bool) raises -> _Frequencies:
    """worN of an analog response (32, 33 as `_digital`); `above` and `below` are its roots, or its `coefficients` (none: the one
    coefficient 1), which are looked at on the column."""
    var form = fn_word_int(q, 32)
    var g = _Frequencies()
    if form == 2:
        g.f = fn_numbers(a[unsafe_offset=3], q[unsafe_offset=30])
    else:
        var n = fn_word_int(q, 33) if form == 1 else 200
        if n < 0:
            raise Error("ValueError: Number of samples, " + String(n) + ", must be non-negative.")
        var alone = coefficients and below.address == 0
        var nb = above.count() if above.address != 0 else 0
        var na = 1 if alone else (below.count() if below.address != 0 else 0)
        var longer = max(max(nb, na), 1)
        var z = FORM_HEAD
        var p = z + 2 * nb
        var ends = p + 2 * na
        var num = ends + 2
        var den = num + 2 * nb
        var room = den + 2 * na
        var t = FormRun[DEVICE](room + 2 * form_roots_words(longer), longer)
        t.pairs(num if coefficients else z, above)
        if alone:
            t.run.put(den, [dw(1.0), dw(0.0)])
        else:
            t.pairs(den if coefficients else p, below)
        if coefficients:
            t.run.put(FH_COLS, [UInt64(nb), UInt64(na)])
            t.run.run[FC_ROOTS](2, 1000 * longer * longer, StepArgs(num, den, z, p, room, form_roots_words(longer)))
        else:
            t.run.put(FH_ROOTS, [UInt64(nb), UInt64(na)])
        g.f = frequencies_from(t, z, p, ends, n)
    g.w = g.f.copy()
    return g^


def _response_fields(g: _Frequencies, mut at: Int) raises -> FnResult:
    var names: List[String] = [String("w"), String("h")]
    var dtypes: List[Int] = [FN_F64, FN_C128]
    var r = FnResult(names^, dtypes^)
    put_vector(r, 0, g.f)
    at = r.alloc(1, [len(g.f)])
    return r^


def _coefficients_there(x: FnArray, what: String) raises -> CoefArray:
    """`_roots`' array where it lies, by its shape."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    return CoefArray(x.address, x.count(), x.dtype)


def _response_there(operation: Int, first: FnArray, second: FnArray, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """`_response` of a filter of which an array lies on the device (lane w1281): its coefficients are laid out there
    (signal/device/coef_device.mojo), the same cells read them, and both answers stay there. The frequencies that an analog
    filter is given none of are the host's: their ends come home, two numbers. A GPU column's."""
    var stay = LentAnswers(True)
    var at_a = 0
    var at_b = 0
    var words_a = 0
    var words_b = 0
    var g: _Frequencies
    var sizes = List[Int64]()
    if operation == SM_FREQZ_SOS:
        g = _digital(a, q, f, False)
        if first.rank() != 2:
            raise Error("ValueError: sos array must be 2D")
        if first.dims[1] != 6:
            raise Error("ValueError: sos array must be shape (n_sections, 6)")
        if first.dims[0] == 0:
            raise Error("ValueError: Cannot compute frequencies with no sections")
        if coef_sos_words(stay, CoefArray(first.address, first.count(), first.dtype), at_a).not_one > 0:
            raise Error("ValueError: sos[:, 3] should be all ones")
        words_a = first.count()
        sizes.append(Int64(first.dims[0]))
    else:
        var roots = operation == SM_FREQZ_ZPK or operation == SM_FREQS_ZPK
        var one = _coefficients_there(first, String("z") if roots else String("b"))
        words_a = 2 * one.count
        if not roots and one.count == 0:
            raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
        at_a = coef_pairs(stay, one)
        var count = 1  # (freqz without a: the one coefficient 1, a host word of the tables)
        if second.address != 0:
            var two = _coefficients_there(second, String("p") if roots else String("a"))
            count = two.count
            if not roots and count == 0:
                raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
            words_b = 2 * count
            at_b = coef_pairs(stay, two)
        if operation == SM_FREQS or operation == SM_FREQS_ZPK:
            g = _analog[True](a, q, first, second, not roots)
        else:
            g = _digital(a, q, f, not roots and q[unsafe_offset=35] != 0)
        sizes.append(Int64(one.count))
        sizes.append(Int64(count))
        if roots:
            sizes.append(Int64(len(g.w)))
    var count = len(g.w)
    var names: List[String] = [String("w"), String("h")]
    var dtypes: List[Int] = [FN_F64, FN_C128]
    var r = FnResult(names^, dtypes^)
    var frequencies = stay.alloc(r, 0, [count])
    var dst = stay.alloc(r, 1, [count])
    var c = _as_words(g.w)
    if operation == SM_FREQZ_ZPK or operation == SM_FREQS_ZPK:
        c.append(dw(f[unsafe_offset=1]))
    var unit: List[C64] = [C64(Float64(1), Float64(0))]
    var t = SampleTables(_none(), _root_words(unit), c^, sizes^)
    if words_a > 0:
        t.lend_a(at_a, words_a, FN_F64)
    if words_b > 0:
        t.lend_b(at_b, words_b, FN_F64)
    t.there = True
    var work = 20 * (words_a + words_b)
    if operation == SM_FREQZ_SOS:
        samples_run[SA_RESPONSE_SECTIONS, DType.uint64, 2, True](t, count, work, dst)
    elif operation == SM_FREQZ:
        samples_run[SA_RESPONSE_DIGITAL, DType.uint64, 2, True](t, count, work, dst)
    elif operation == SM_FREQS:
        samples_run[SA_RESPONSE_ANALOG, DType.uint64, 2, True](t, count, work, dst)
    elif operation == SM_FREQS_ZPK:
        samples_run[SA_RESPONSE_ROOTS_ANALOG, DType.uint64, 2, True](t, count, work, dst)
    else:
        samples_run[SA_RESPONSE_ROOTS_DIGITAL, DType.uint64, 2, True](t, count, work, dst)
    coef_put(g.f, frequencies)
    _ = len(g.f)  # read by the copy above, which has waited
    stay.give(r)
    return r^


def _response[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var first = _array(a, q, 0)
    var second = _array(a, q, 1)
    comptime if DEVICE:
        if on_device(first.dtype | second.dtype):
            return _response_there(operation, first, second, a, q, f)
    var at = 0
    if operation == SM_FREQZ_SOS:
        var g = _digital(a, q, f, False)
        if first.rank() != 2:
            raise Error("ValueError: sos array must be 2D")
        if first.dims[1] != 6:
            raise Error("ValueError: sos array must be shape (n_sections, 6)")
        var sections = first.dims[0]
        var sos = fn_numbers(first.address, first.count())
        for s in range(sections):  # small-loop(the sections)
            if sos[6 * s + 3] != 1.0:
                raise Error("ValueError: sos[:, 3] should be all ones")
        if sections == 0:
            raise Error("ValueError: Cannot compute frequencies with no sections")
        var r = _response_fields(g, at)
        var t = SampleTables(_as_words(sos), _none(), _as_words(g.w), [Int64(sections)])
        samples_run[SA_RESPONSE_SECTIONS, DType.uint64, 2, DEVICE](t, len(g.w), 60 * sections, at)
        return r^
    if operation == SM_FREQZ or operation == SM_FREQS:
        var b = _roots(first, String("b"))
        var av = List[C64](length=1, fill=C64(Float64(1), Float64(0)))
        if second.address != 0:
            av = _roots(second, String("a"))
        if len(b) == 0 or len(av) == 0:
            raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
        var g: _Frequencies
        if operation == SM_FREQZ:
            g = _digital(a, q, f, q[unsafe_offset=35] != 0)
        else:
            g = _analog[DEVICE](a, q, first, second, True)
        var r = _response_fields(g, at)
        var work = 20 * (len(b) + len(av))
        var t = SampleTables(_root_words(b), _root_words(av), _as_words(g.w), [Int64(len(b)), Int64(len(av))])
        if operation == SM_FREQZ:
            samples_run[SA_RESPONSE_DIGITAL, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
        else:
            samples_run[SA_RESPONSE_ANALOG, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
        return r^
    var z = _roots(first, String("z"))
    var p = _roots(second, String("p"))
    var g: _Frequencies
    if operation == SM_FREQZ_ZPK:
        g = _digital(a, q, f, False)
    else:
        g = _analog[DEVICE](a, q, first, second, False)
    var r = _response_fields(g, at)
    var c = _as_words(g.w)
    c.append(dw(f[unsafe_offset=1]))
    var t = SampleTables(_root_words(z), _root_words(p), c^, [Int64(len(z)), Int64(len(p)), Int64(len(g.w))])
    var work = 20 * (len(z) + len(p) + 2)
    if operation == SM_FREQZ_ZPK:
        samples_run[SA_RESPONSE_ROOTS_DIGITAL, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
    else:
        samples_run[SA_RESPONSE_ROOTS_ANALOG, DType.uint64, 2, DEVICE](t, len(g.w), work, at)
    return r^


def _group_delay[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """The product of b and a is made on the column; where one of them lies on the device both answers stay there. Of a GPU library's
    call how many of the frequencies are singular, or near it, comes home for the warning, two counts a run of them."""
    var above = _array(a, q, 0)
    var below = _array(a, q, 1)
    var nb = _coefficients_there(above, String("b")).count if above.address != 0 else 0
    var na = _coefficients_there(below, String("a")).count if below.address != 0 else 0
    if nb == 0 or na == 0:
        raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
    var g = _digital(a, q, f, False)
    var n = len(g.w)
    var terms = nb + na - 1
    var at_a = FORM_HEAD + 2 * nb
    var product = at_a + 2 * na
    var flags = product + 2 * terms
    var tallies = flags + n
    var runs = (n + TALLY_RUN - 1) // TALLY_RUN
    var delays = tallies + 2 * runs  # (the device's, of a call whose answers come home)
    var plan = FormRun[DEVICE](delays + (n if DEVICE else 0), max(nb, na))
    plan.pairs(FORM_HEAD, above)
    plan.pairs(at_a, below)
    # b times the denominator conjugated and reversed
    plan.run.run[SC_JOINED](terms, 8 * nb * na, StepArgs(FORM_HEAD, nb, at_a, na, product))
    var names: List[String] = [String("w"), String("gd")]
    var dtypes: List[Int] = [FN_F64, FN_F64]
    var r = FnResult(names^, dtypes^)
    var words: List[Int64] = [Int64(terms), Int64(na - 1)]
    var singular = 0
    var near = 0
    comptime if DEVICE:
        var stay = LentAnswers(plan.stay.there)
        var t = SampleTables(_none(), _none(), _as_words(g.w), words^)
        t.lend_a(plan.run.address(product), 2 * terms, FN_F64)
        t.there = True  # (the delays, where they stay or in the plan's words, and the flags)
        var gd = plan.run.address(delays)
        if stay.there:
            coef_put(g.f, stay.alloc(r, 0, [n]))
            _ = len(g.f)  # read by the copy above, which has waited
            gd = stay.alloc(r, 1, [n])
        else:
            put_vector(r, 0, g.f)
        samples_run[SA_DELAY, DType.uint64, 2, True, True](t, n, 30 * terms, gd, plan.run.address(flags))
        if not stay.there:
            plan.answer(r, 1, delays, [n], FORM_WORDS)
        if n > 0:
            plan.run.run[SC_TALLY](runs, 2 * n, StepArgs(flags, n, tallies))
            var counts = plan.run.take(tallies, 2 * runs)
            for i in range(runs):  # driver-loop: over the runs of frequencies
                singular += Int(counts[2 * i])
                near += Int(counts[2 * i + 1])
        stay.give(r)
    else:
        put_vector(r, 0, g.f)
        var gd = r.alloc(1, [n])
        var t = SampleTables(plan.run.take(product, 2 * terms), _none(), _as_words(g.w), words^)
        var marks = List[Float64](length=max(n, 1), fill=Float64(0))
        samples_run[SA_DELAY, DType.uint64, 2, False, True](t, n, 30 * terms, gd, Int(marks.unsafe_ptr()))
        for i in range(n):  # small-loop(the frequencies' flags, for the warning's count)
            singular += 1 if marks[i] == 1.0 else 0
            near += 1 if marks[i] == 2.0 else 0
    _ = plan^  # its words are read by the runs above, which have waited
    if singular > 0:
        r.notice(1, "The group delay is singular at " + String(singular) + " of the frequencies, setting to 0")
    elif near > 0:
        r.notice(1, "The filter's denominator is extremely small at " + String(near)
            + " of the frequencies, around which a singularity may be present")
    return r^


# ---------------------------------------------------------------- the 2-D convolution


@always_inline
def _is_pairs(x: FnArray) -> Bool:
    return x.dtype == FN_C64 or x.dtype == FN_C128


@always_inline
def _part_dtype(x: FnArray) -> Int:
    """The dtype of a complex number's two parts; a real array's own."""
    if x.dtype == FN_C64:
        return FN_F32
    return FN_F64 if x.dtype == FN_C128 else x.dtype


def _fill_words(given: FnArray, pairs: Bool, name: String) raises -> List[UInt64]:
    """The two parts of `fillvalue`, 0 where none is given. scipy casts it to the answer's dtype, so a complex one goes with
    complex inputs alone."""
    var words: List[UInt64] = [dw(0.0), dw(0.0)]
    if not given.given():
        return words^
    if given.count() != 1:
        raise Error("ValueError: mojolearn.signal." + name + ": fillvalue must be one number, got shape "
                    + fn_shape_text(given.dims))
    if given.dtype == FN_C128 and not pairs:
        raise Error("TypeError: mojolearn.signal." + name + ": a complex fillvalue goes with a complex in1 or in2")
    var parts = fn_numbers(given.address, 2 if given.dtype == FN_C128 else 1)
    for k in range(len(parts)):  # small-loop(one number's parts)
        words[k] = dw(parts[k])
    return words^


def _plane[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """Arrays 0 in1, 1 in2, 2 fillvalue (one number). 32 mode (0 full, 1 same, 2 valid), 33 boundary (EDGE_*)."""
    var x = _array(a, q, 0)
    var h = _array(a, q, 1)
    var x_there = on_device_array(x)
    var h_there = on_device_array(h)
    var name = String("convolve2d") if operation == SM_CONVOLVE2D else String("correlate2d")
    if x.rank() != 2 or h.rank() != 2:
        raise Error("ValueError: " + name + " inputs must both be 2-D arrays")
    var mode = q[unsafe_offset=32]
    var flip = operation == SM_CONVOLVE2D
    var backwards = False
    if mode == 2:
        var first = x.dims[0] >= h.dims[0] and x.dims[1] >= h.dims[1]
        var other = h.dims[0] >= x.dims[0] and h.dims[1] >= x.dims[1]
        if not first and not other:
            raise Error("ValueError: For 'valid' mode, one must be at least as large as the other in every dimension")
        if not first:
            swap(x, h)
            swap(x_there, h_there)
            backwards = not flip
    if x.count() == 0 or h.count() == 0:
        raise Error("ValueError: mojolearn.signal." + name + ": the inputs must not be empty")
    var r1 = x.dims[0]
    var c1 = x.dims[1]
    var r2 = h.dims[0]
    var c2 = h.dims[1]
    var rows = r1
    var cols = c1
    # the place in in1 of the kernel's first element at the answer's first
    var top = (r2 - 1) // 2
    var left = (c2 - 1) // 2
    if mode == 0:
        rows = r1 + r2 - 1
        cols = c1 + c2 - 1
        top = 0 if flip else r2 - 1
        left = 0 if flip else c2 - 1
    elif mode == 2:
        rows = r1 - r2 + 1
        cols = c1 - c2 + 1
        top = r2 - 1 if flip else 0
        left = c2 - 1 if flip else 0
    if not flip:
        top = -top
        left = -left
    var x_pairs = _is_pairs(x)
    var h_pairs = _is_pairs(h)
    var pairs = x_pairs or h_pairs
    var fill = _fill_words(_array(a, q, 2), pairs, name)
    var single = _part_dtype(x) == FN_F32 and _part_dtype(h) == FN_F32
    var kind = FN_F32 if single else FN_F64
    if pairs:
        kind = FN_C64 if single else FN_C128
    var r = _single(String("out"), kind)
    var shape: List[Int] = [rows, cols]
    var stay = LentAnswers(x_there or h_there)
    var dst = stay.alloc(r, 0, shape)
    var words: List[Int64] = [
        Int64(r1), Int64(c1), Int64(r2), Int64(c2), Int64(rows), Int64(cols), Int64(top), Int64(left),
        Int64(1 if flip else 0), Int64(1 if backwards else 0), Int64(q[unsafe_offset=33]), Int64(1 if x_pairs else 0),
        Int64(1 if h_pairs else 0),
    ]
    var t = SampleTables(samples_here(x, x_there), samples_here(h, h_there), fill^, words^)
    if x_there:
        t.lend_a(x.address, x.count() * (2 if x_pairs else 1), _part_dtype(x))
    if h_there:
        t.lend_b(h.address, h.count() * (2 if h_pairs else 1), _part_dtype(h))
    t.there = stay.there
    if pairs and single:
        samples_run[SA_CONVOLVE2D_PAIRS, DType.uint32, 2, DEVICE](t, rows * cols, 32 * r2 * c2, dst)
    elif pairs:
        samples_run[SA_CONVOLVE2D_PAIRS, DType.uint64, 2, DEVICE](t, rows * cols, 32 * r2 * c2, dst)
    elif single:
        samples_run[SA_CONVOLVE2D, DType.uint32, 1, DEVICE](t, rows * cols, 8 * r2 * c2, dst)
    else:
        samples_run[SA_CONVOLVE2D, DType.uint64, 1, DEVICE](t, rows * cols, 8 * r2 * c2, dst)
    stay.give(r)
    return r^


def _lags(q: FnIntPtr) raises -> FnResult:
    """32 mode, 33 in1_len, 34 in2_len."""
    var mode = q[unsafe_offset=32]
    var n = q[unsafe_offset=33]
    var m = q[unsafe_offset=34]
    if n < 0 or m < 0:
        raise Error("ValueError: mojolearn.signal.correlation_lags: the lengths must not be negative")
    var first = 1 - m
    var count = max(n + m - 1, 0)
    if mode == 1:
        # SciPy takes n of the full lags around their middle one
        first += count // 2 - n // 2
        count = min(n, count)
    elif mode == 2:
        first = 0 if n >= m else n - m
        count = abs(n - m) + 1
    var lags = List[Int](capacity=count)
    for i in range(count):  # small-loop(a run of whole numbers: no arithmetic on samples)
        lags.append(first + i)
    var r = _single(String("lags"), FN_I64)
    put_i64(r, 0, lags, [count])
    return r^


# ---------------------------------------------------------------- the smoothers


def _rank_filter[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """order_filter (array 1 the footprint, 32 the rank), medfilt and medfilt2d (list 3 the window's sizes, None: 3)."""
    var x = _array(a, q, 0)
    var there = on_device_array(x)
    var dims = x.dims.copy()
    if len(dims) == 0:
        dims.append(1)
    var nd = len(dims)
    if operation == SM_MEDFILT2D and nd != 2:
        raise Error("ValueError: mojolearn.signal.medfilt2d: input must be 2-D, got shape " + fn_shape_text(x.dims))
    var size = List[Int]()
    var mask = List[Float64]()
    var rank = q[unsafe_offset=32]
    var wide = False
    if operation == SM_ORDER_FILTER:
        var domain = _array(a, q, 1)
        for d in range(domain.rank()):  # small-loop(the footprint's axes)
            if domain.dims[d] % 2 != 1:
                raise Error("ValueError: Each dimension of domain argument should have an odd number of elements.")
            size.append(domain.dims[d])
        if domain.rank() != nd:
            raise Error("RuntimeError: footprint array has incorrect shape.")
        mask = fn_numbers(domain.address, domain.count())
    else:
        var given = List[Float64](length=1, fill=Float64(3))
        if a[unsafe_offset=3] != 0 and q[unsafe_offset=30] > 0:
            given = fn_numbers(a[unsafe_offset=3], q[unsafe_offset=30])
        if len(given) != 1 and len(given) != nd:
            raise Error("ValueError: mojolearn.signal: kernel_size must hold one size, or one an axis, got "
                + String(len(given)) + " for " + String(nd) + " axes")
        for d in range(nd):  # small-loop(the array's axes)
            var asked = given[d if len(given) > 1 else 0]
            var k = Int(asked)
            if k < 1 or k % 2 != 1 or Float64(k) != asked:
                raise Error("ValueError: Each element of kernel_size should be odd.")
            size.append(k)
            wide = wide or k > dims[d]
    var whole = 1
    for d in range(nd):  # small-loop(the array's axes)
        whole *= size[d]
    var kept = List[Int]()
    for k in range(whole):  # small-loop(the footprint)
        if len(mask) == 0 or mask[k] != 0.0:
            kept.append(k)
    var count = len(kept)
    if operation != SM_ORDER_FILTER:
        rank = count // 2
    elif rank < 0:
        rank += count
    if rank < 0 or rank >= count:
        raise Error("RuntimeError: rank not within filter footprint size")
    if x.count() > NDI_MAX_ELEMENTS:
        raise Error("ValueError: mojolearn.signal: the input has " + String(x.count()) + " elements; at most "
            + String(NDI_MAX_ELEMENTS) + " are supported")
    var single = x.dtype == FN_F32
    if not single and x.dtype != FN_F64:
        raise Error("TypeError: mojolearn.signal: an array of dtype code " + String(x.dtype) + " is not a number array")
    var r = _single(String("out"), FN_F32 if single else FN_F64)
    var stay = LentAnswers(there)
    var dst = stay.alloc(r, 0, dims)
    if x.count() > 0:
        # SciPy's order_filter and medfilt are its rank_filter with the mode 'constant'; so are these: one program of one
        # pass of image/ndi_body.mojo's rank, over the caller's own words
        var p = NdiProgram(dims, Float64(0))
        p.ranked(0, 1, NdiWindow(size^, kept^, List[Float32]()), List[Int](length=nd, fill=0), IMG_FMODE_CONSTANT, rank,
                 ndi_rank_few[DType.float32]() if single else ndi_rank_few[DType.uint64]())
        seam_ndi_ranked[DEVICE](x.address, p, single, dst, there)  # (lane w912's `lent`: both addresses lie on the device)
    stay.give(r)
    if wide and operation == SM_MEDFILT:
        r.notice(1, String("kernel_size exceeds volume extent: the volume will be zero-padded."))
    return r^


def savgol_row(window: Int, order: Int, deriv: Int, delta: Float64, pos: Float64) -> List[Float64]:
    """The weight of each place of the window in the deriv-th derivative at place `pos` of its polynomial (module note)."""
    var made = List[Float64](length=window, fill=Float64(0))
    if deriv > order:
        return made^
    # places scaled into [-1, 1] about the window's middle
    var middle = Float64(window - 1) * 0.5
    var scale = 2.0 / Float64(window)
    var x = List[Float64]()
    for j in range(window):  # small-loop(the window)
        x.append((Float64(j) - middle) * scale)
    var t = (pos - middle) * scale
    var p0 = List[Float64](length=window, fill=Float64(0))
    var p1 = List[Float64](length=window, fill=Float64(1))
    var d0 = List[Float64](length=deriv + 1, fill=Float64(0))
    var d1 = List[Float64](length=deriv + 1, fill=Float64(0))
    d1[0] = Float64(1)
    var norm0 = Float64(1.0)
    for k in range(order + 1):  # small-loop(the degrees)
        var norm = Float64(0.0)
        for j in range(window):  # small-loop(the window)
            norm += m64(p1[j], p1[j])
        var weight = d1[deriv] / norm
        for j in range(window):  # small-loop(the window)
            made[j] += m64(weight, p1[j])
        # p_{k+1} = x p_k - (|p_k|^2 / |p_{k-1}|^2) p_{k-1}, and the same relation differentiated
        var ratio = norm / norm0 if k > 0 else Float64(0.0)
        for j in range(window):  # small-loop(the window)
            var up = m64(x[j], p1[j]) - m64(ratio, p0[j])
            p0[j] = p1[j]
            p1[j] = up
        for m in range(deriv, -1, -1):  # small-loop(the derivatives, the highest first: each reads the one below)
            var up = m64(t, d1[m]) - m64(ratio, d0[m])
            if m > 0:
                up += m64(Float64(m), d1[m - 1])
            d0[m] = d1[m]
            d1[m] = up
        norm0 = norm
    var factor = Float64(1.0)
    for _ in range(deriv):  # small-loop(the derivatives)
        factor = m64(factor, scale / delta)
    for j in range(window):  # small-loop(the window)
        made[j] = m64(made[j], factor)
    return made^


def _savgol_admit(window: Int, order: Int, deriv: Int) raises:
    if order >= window:
        raise Error("ValueError: polyorder must be less than window_length.")
    if order < 0 or deriv < 0:
        raise Error("ValueError: mojolearn.signal: polyorder and deriv must not be negative")


def _savgol_coeffs(q: FnIntPtr, f: _F64P) raises -> FnResult:
    """32 window_length, 33 polyorder, 34 deriv, 35 pos given, 36 use (0 conv, 1 dot); f[0] delta, f[1] pos."""
    var window = q[unsafe_offset=32]
    _savgol_admit(window, q[unsafe_offset=33], q[unsafe_offset=34])
    var pos = f[unsafe_offset=1] if fn_word_int(q, 35) != 0 else Float64(window - 1) * 0.5
    if not (pos >= 0.0 and pos < Float64(window)):
        raise Error("ValueError: pos must be nonnegative and less than window_length.")
    var row = savgol_row(window, q[unsafe_offset=33], q[unsafe_offset=34], f[unsafe_offset=0], pos)
    if q[unsafe_offset=36] == 0:
        row.reverse()
    var r = _single(String("c"), FN_F64)
    put_vector(r, 0, row)
    return r^


def _savgol_filter[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """32 window_length, 33 polyorder, 34 deriv, 35 axis, 36 mode (EDGE_*); f[0] delta, f[1] cval."""
    var x = _array(a, q, 0)
    var there = on_device_array(x)
    var window = q[unsafe_offset=32]
    var edge = q[unsafe_offset=36]
    _savgol_admit(window, q[unsafe_offset=33], q[unsafe_offset=34])
    if x.rank() < 1:
        raise Error("ValueError: mojolearn.signal.savgol_filter: x must have at least one axis")
    var axis = q[unsafe_offset=35] + x.rank() if q[unsafe_offset=35] < 0 else q[unsafe_offset=35]
    if axis < 0 or axis >= x.rank():
        raise Error("ValueError: axis " + String(q[unsafe_offset=35]) + " is out of bounds for array of dimension " + String(x.rank()))
    var n = x.dims[axis]
    if edge == EDGE_FIT and window > n:
        raise Error("ValueError: If mode is 'interp', window_length must be less than or equal to the size of x.")
    var inner = 1
    for d in range(axis + 1, x.rank()):  # small-loop(the axes after it)
        inner *= x.dims[d]
    var single = x.dtype == FN_F32
    var r = _single(String("y"), FN_F32 if single else FN_F64)
    var stay = LentAnswers(there)
    var dst = stay.alloc(r, 0, x.dims)
    var total = x.count()
    if total == 0:
        return r^
    # a row a place of the window (the edges' polynomials), then the middle's; only the rows the edges read are made
    var rows = List[UInt64](length=(window + 1) * window, fill=0)
    var half = window // 2
    if edge == EDGE_FIT:
        for pos in range(window):  # small-loop(the window's places)
            if pos < half or pos >= window - half:
                var row = savgol_row(window, q[unsafe_offset=33], q[unsafe_offset=34], f[unsafe_offset=0], Float64(pos))
                for j in range(window):  # small-loop(the window)
                    rows[pos * window + j] = dw(row[j])
    var middle = savgol_row(window, q[unsafe_offset=33], q[unsafe_offset=34], f[unsafe_offset=0], Float64(window - 1) * 0.5)
    for j in range(window):  # small-loop(the window)
        rows[window * window + j] = dw(middle[j])
    var words: List[Int64] = [Int64(n), Int64(inner), Int64(window), Int64(edge)]
    var t = SampleTables(samples_here(x, there), rows^, [dw(f[unsafe_offset=1])], words^)
    if there:
        t.lend_a(x.address, total, x.dtype)
        t.there = True
    if single:
        samples_run[SA_SAVGOL, DType.uint32, 1, DEVICE](t, total, 8 * window, dst)
    else:
        samples_run[SA_SAVGOL, DType.uint64, 1, DEVICE](t, total, 8 * window, dst)
    stay.give(r)
    return r^


# ---------------------------------------------------------------- the waveforms


def _waveform[OP: Int, WORDS: Int, DEVICE: Bool, SPLIT: Bool = False](
    x: FnArray, there: Bool, b: List[Float64], c: List[Float64], dst: Int, second: Int = 0
) raises:
    """`there`: the times lie, and the answers are left, on the device."""
    var t = SampleTables(samples_here(x, there), _as_words(b), _as_words(c), [Int64(len(b))])
    if there and x.count() > 0:
        t.lend_a(x.address, x.count(), x.dtype)
        t.there = True
    samples_run[OP, DType.uint64, WORDS, DEVICE, SPLIT](t, x.count(), 200, dst, second)


def _chirp_run[WORDS: Int, DEVICE: Bool](x: FnArray, there: Bool, q: FnIntPtr, f: _F64P, dst: Int) raises:
    """32 method (0 linear, 1 quadratic, 2 logarithmic, 3 hyperbolic), 33 vertex_zero; f: f0, t1, f1, phi."""
    var method = q[unsafe_offset=32]
    var f0 = f[unsafe_offset=0]
    var t1 = f[unsafe_offset=1]
    var f1 = f[unsafe_offset=2]
    var none = List[Float64]()
    if method == 2 and m64(f0, f1) <= 0.0:
        raise Error("ValueError: For a logarithmic chirp, f0 and f1 must be nonzero and have the same sign.")
    if method == 3 and (f0 == 0.0 or f1 == 0.0):
        raise Error("ValueError: For a hyperbolic chirp, f0 and f1 must be nonzero.")
    var c: List[Float64] = [f[unsafe_offset=3] / 180.0, f0, t1, f1, Float64(0.0)]
    if method >= 2 and f0 == f1:
        method = 0  # one frequency throughout
        t1 = Float64(1.0)
    if t1 == 0.0:
        raise Error("ZeroDivisionError: float division by zero")
    if method == 0:
        c[4] = (f1 - f0) / t1
        _waveform[SA_CHIRP_LINEAR, WORDS, DEVICE](x, there, none, c, dst)
    elif method == 1:
        c[4] = (f1 - f0) / m64(t1, t1)
        if q[unsafe_offset=33] != 0:
            _waveform[SA_CHIRP_QUADRATIC, WORDS, DEVICE](x, there, none, c, dst)
        else:
            _waveform[SA_CHIRP_QUADRATIC_END, WORDS, DEVICE](x, there, none, c, dst)
    elif method == 2:
        # (log1p where the two frequencies are near: the quotient's last place was the rate's fourth digit at f1 = f0 (1 + 1e-12))
        var gain = (f1 - f0) / f0
        c[4] = t1 / (log1p64(gain) if gain > -0.5 and gain < 1.0 else log64(f1 / f0))
        _waveform[SA_CHIRP_LOGARITHMIC, WORDS, DEVICE](x, there, none, c, dst)
    else:
        c[4] = -m64(f1, t1) / (f0 - f1)
        _waveform[SA_CHIRP_HYPERBOLIC, WORDS, DEVICE](x, there, none, c, dst)


def _pulse[DEVICE: Bool](x: FnArray, there: Bool, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """32 retquad, 33 retenv, 34 t='cutoff' (the time at which the envelope is down by tpr dB, alone); f: fc, bw, bwr,
    tpr."""
    if q[unsafe_offset=34] == 0 and not x.given() and x.rank() == 0:  # (an empty array has a rank)
        raise Error("TypeError: gausspulse: t is required: times, or 'cutoff'")
    if q[unsafe_offset=34] != 0 and x.given():
        raise Error("TypeError: gausspulse: t is an array of times or 'cutoff', one of them")
    if f[unsafe_offset=0] < 0.0:
        raise Error("ValueError: Center frequency (fc=" + String(f[unsafe_offset=0]) + ") must be >=0.")
    if f[unsafe_offset=1] <= 0.0:
        raise Error("ValueError: Fractional bandwidth (bw=" + String(f[unsafe_offset=1]) + ") must be > 0.")
    if f[unsafe_offset=2] >= 0.0:
        raise Error("ValueError: Reference level for bandwidth (bwr=" + String(f[unsafe_offset=2]) + ") must be < 0 dB")
    var width = m64(m64(PI64, f[unsafe_offset=0]), f[unsafe_offset=1])
    # exp(-a t^2) whose spectrum is down by bwr dB at half the bandwidth
    var c: List[Float64] = [-m64(width, width) / (4.0 * m64(f[unsafe_offset=2] / 20.0, Float64(2.302585092994046))), f[unsafe_offset=0]]
    var names: List[String] = [String("yI"), String("yQ"), String("yenv")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_F64]
    var r = FnResult(names^, dtypes^)
    var none = List[Float64]()
    if q[unsafe_offset=34] != 0:
        if f[unsafe_offset=3] >= 0.0:
            raise Error("ValueError: Reference level for time cutoff must be < 0 dB")
        # exp(-a t^2) = 10^(tpr / 20)
        put_number(r, 0, dsqrt64(-m64(f[unsafe_offset=3] / 20.0, Float64(2.302585092994046)) / c[0]))
        return r^
    var stay = LentAnswers(there)
    if q[unsafe_offset=32] == 0:
        _waveform[SA_PULSE, 1, DEVICE](x, there, none, c, stay.alloc(r, 0, x.dims))
    else:
        var in_phase = stay.alloc(r, 0, x.dims)
        _waveform[SA_PULSE, 2, DEVICE, True](x, there, none, c, in_phase, stay.alloc(r, 1, x.dims))
    if q[unsafe_offset=33] != 0:
        _waveform[SA_PULSE_ENVELOPE, 1, DEVICE](x, there, none, c, stay.alloc(r, 2, x.dims))
    stay.give(r)
    return r^


def _broadcast(x: FnArray, y: FnArray, mut shape: List[Int]) raises -> List[Int64]:
    """The shape two arrays broadcast to, and the words signal/samples_cells.mojo `_broadcast_at` finds each one's element
    by: the axes' count, then for each axis, the last first, its extent and the two arrays' steps along it."""
    var rank = max(x.rank(), y.rank())
    shape = List[Int](length=rank, fill=1)
    var words = List[Int64](capacity=1 + 3 * rank)
    words.append(Int64(rank))
    var step_x = 1
    var step_y = 1
    for back in range(rank):  # small-loop(the axes, at most 8)
        var n = x.dims[x.rank() - 1 - back] if back < x.rank() else 1
        var m = y.dims[y.rank() - 1 - back] if back < y.rank() else 1
        if n != m and n != 1 and m != 1:
            raise Error("ValueError: operands could not be broadcast together with shapes " + fn_shape_text(x.dims) + " "
                + fn_shape_text(y.dims))
        var extent = m if n == 1 else n
        shape[rank - 1 - back] = extent
        words.append(Int64(extent))
        words.append(Int64(step_x if n != 1 else 0))
        words.append(Int64(step_y if m != 1 else 0))
        step_x *= n
        step_y *= m
    return words^


def _periodic[ONE: Int, EACH: Int, DEVICE: Bool](x: FnArray, there: Bool, given: FnArray, default: Float64) raises -> FnResult:
    """sawtooth and square: the times x, and the share of the period (`given`; `default` where it is not), one number (the
    cell ONE) or an array that broadcasts against the times (EACH)."""
    var share = given.copy()
    var share_there = on_device_array(share)
    var r = _single(String("y"), FN_F64)
    var stay = LentAnswers(there or share_there)
    var alone = not share.given() or (share.count() == 1 and share.rank() <= x.rank())
    var shape = x.dims.copy()
    var words = List[Int64]()
    if not alone:
        words = _broadcast(x, share, shape)
    var total = 1
    for d in range(len(shape)):  # small-loop(the axes)
        total *= shape[d]
    var dst = stay.alloc(r, 0, shape)
    if total > 0:
        var shares: List[UInt64] = [dw(default)]
        if share.given():
            shares = samples_here(share, share_there)
        var t = SampleTables(samples_here(x, there), shares^, _none(), words^)
        if there:
            t.lend_a(x.address, x.count(), x.dtype)
        if share_there:
            t.lend_b(share.address, share.count(), share.dtype)
        t.there = stay.there
        if alone:
            samples_run[ONE, DType.uint64, 1, DEVICE](t, total, 200, dst)
        else:
            samples_run[EACH, DType.uint64, 1, DEVICE](t, total, 240, dst)
    stay.give(r)
    return r^


def _waves[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var x = _array(a, q, 0)
    var there = on_device_array(x)
    if operation == SM_GAUSSPULSE:
        return _pulse[DEVICE](x, there, q, f)
    var stay = LentAnswers(there)
    if operation == SM_CHIRP:
        var turning = q[unsafe_offset=34] != 0
        var r = _single(String("y"), FN_C128 if turning else FN_F64)
        var dst = stay.alloc(r, 0, x.dims)
        if turning:
            _chirp_run[2, DEVICE](x, there, q, f, dst)
        else:
            _chirp_run[1, DEVICE](x, there, q, f, dst)
        stay.give(r)
        return r^
    if operation == SM_SAWTOOTH:
        return _periodic[SA_SAWTOOTH, SA_SAWTOOTH_EACH, DEVICE](x, there, _array(a, q, 1), Float64(1.0))
    if operation == SM_SQUARE:
        return _periodic[SA_SQUARE, SA_SQUARE_EACH, DEVICE](x, there, _array(a, q, 1), Float64(0.5))
    var r = _single(String("y"), FN_F64)
    var dst = stay.alloc(r, 0, x.dims)
    # the polynomial integrated from zero
    var poly = fn_numbers(a[unsafe_offset=3], q[unsafe_offset=30])
    var whole = List[Float64]()
    for i in range(len(poly)):  # small-loop(the coefficients)
        whole.append(poly[i] / Float64(len(poly) - i))
    whole.append(Float64(0))
    _waveform[SA_SWEEP_POLY, 1, DEVICE](x, there, whole, [f[unsafe_offset=0] / 180.0], dst)
    stay.give(r)
    return r^


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation <= SM_FREQS_ZPK:
        return _response[DEVICE](operation, a, q, f)
    if operation == SM_GROUP_DELAY:
        return _group_delay[DEVICE](a, q, f)
    if operation <= SM_CORRELATE2D:
        return _plane[DEVICE](operation, a, q)
    if operation == SM_CORRELATION_LAGS:
        return few_on_cpu(_lags(q))
    if operation <= SM_MEDFILT2D:
        return _rank_filter[DEVICE](operation, a, q)
    if operation == SM_SAVGOL_COEFFS:
        return few_on_cpu(_savgol_coeffs(q, f))
    if operation == SM_SAVGOL_FILTER:
        return _savgol_filter[DEVICE](a, q, f)
    return _waves[DEVICE](operation, a, q, f)


def _run_lent[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """`_run` of a call that was lent an array on the device (lane w890). A GPU column's: the family's context is the
    session's queue (core/session_queue.mojo), so nothing is lent for the call (lane w898)."""
    comptime if DEVICE:
        return _run[DEVICE](operation, a, q, f)
    else:
        raise Error("RuntimeError: mojolearn.signal samples entry: a device array in the CPU library")


def signal_samples_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.signal.samples.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SM_ADDRESSES or np != SM_INTS or nf != SM_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.signal samples entry: the request layout differs")
        if operation < 0 or operation >= SM_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.signal samples entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var fields: FnResult
        if on_device(q[unsafe_offset=27] | q[unsafe_offset=28]):
            fields = _run_lent[DEVICE](operation, a, q, f)
        else:
            fields = _run[DEVICE](operation, a, q, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
