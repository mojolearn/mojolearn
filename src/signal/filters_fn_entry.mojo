# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE FILTER DESIGNS AND FORMS (lane w752, 2026-12-23): the table "mojolearn.signal.filters.v1", one
Python-free `NativeDescriptorCall` for the functions of core/schema/functions/signal_filters.json. The work is host
arithmetic on a filter's own numbers (signal/analog_design.mojo, fir_design.mojo, filter_forms.mojo: their module notes
say why), so one entry serves every column and the bits are the same everywhere; no function here takes a signal.

THE REQUEST (descriptor; borrowed until return):
  addresses (FI_ADDRESSES): 0 .. 3 the arrays in the row's order (float64 or complex128, cast by the core; 0: not given),
    4 the window's text, 5 .. 7 the lists of numbers in the row's order (float64)
  ints (FI_INTS): 9 k array k's rank, 9 k + 1 .. 9 k + 8 its extents (k = 0 .. 3), 36 + k its dtype; 40 N or numtaps,
    41 btype, 42 analog, 43 output (0 zpk, 1 ba, 2 sos), 44 the filter type (FT_*), 45 fs, 46 rp and 47 rs given,
    48 .. 50 the counts of lists 5 .. 7, 51 the window's form (0 None, 1 text, 2 a number), 52 its text's bytes,
    53 input, nfreqs (0 None) or maxiter, 54 antisymmetric or grid_density, 55 rtype or remez's type, 56 pairing (-1 None)
  floats (FI_FLOATS): 0 fs, 1 rp, gpass, wo, tol, ripple or a, 2 rs, gstop, bw or width, 3 k, 4 the window as a number
THE RESULT: a RESULT this entry mints, its fields named as the row's outputs.

SciPy 1.18.1's order of checks and its words where it has words. CARE: once per call. No state."""
from std.math import ceil
from core.d64_words import dv, dw
from core.fn_entry_kit import (
    FN_C128, FN_F64, FN_I64, FnArray, FnIntPtr, FnResult, fn_array, fn_numbers, fn_shape_text, fn_text,
)
from core.fn_words import fn_word_int
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.analog_design import (
    FT_BESSEL_PHASE, FT_ELLIP, TfForm, iir_analog_prototype, iir_order, iir_zpk,
    tf_band, tf_bilinear, tf_highpass, tf_lowpass, zpk_change_band, zpk_to_digital,
)
from signal.design import (
    FT_BUTTER, FT_CHEBY1, FT_CHEBY2, Zpk, design_error, iir_check, kaiser_atten, kaiser_beta, window_values, zpk2tf_a,
    zpk2tf_b,
)
from signal.design_words import (
    BT_BANDPASS, BT_BANDSTOP, BT_HIGHPASS, BT_LOWPASS, DW, ZP_MINIMAL, ZP_NEAREST, zpk2sos_slots, zpk2sos_unit,
    zpk2sos_ws_words,
)
from signal.filter_forms import (
    BAD_COEFFICIENTS, Normal, RootForm, StateForm, fractions_whole, initial_state, partial_fractions, sos_roots,
    states_tf, tf_roots, tf_states, unique_groups,
)
from signal.fir_design import fir_equiripple, fir_least_squares, fir_sampled
from signal.fn_entry import _roots_in, _window_text_spec
from signal.sig_math import C64, PI64, m64
from signal.windows import WIN_KAISER, WinSpec

comptime FILTERS_ABI = "mojolearn.signal.filters.v1"
comptime FI_OPERATION_COUNT = 43
comptime FI_OPERATIONS = "0 iirfilter -;1 ellip -;2 bessel -;3 iirdesign -;4 buttord -;5 cheb1ord -;6 cheb2ord -;7 ellipord -;8 buttap -;9 cheb1ap -;10 cheb2ap -;11 ellipap -;12 besselap -;13 bilinear -;14 lp2lp -;15 lp2hp -;16 lp2bp -;17 lp2bs -;18 bilinear_zpk -;19 lp2lp_zpk -;20 lp2hp_zpk -;21 lp2bp_zpk -;22 lp2bs_zpk -;23 kaiserord -;24 kaiser_beta -;25 kaiser_atten -;26 firwin2 -;27 firls -;28 remez -;29 tf2zpk -;30 tf2sos -;31 sos2zpk -;32 tf2ss -;33 ss2tf -;34 zpk2ss -;35 ss2zpk -;36 normalize -;37 residue -;38 residuez -;39 invres -;40 invresz -;41 unique_roots -;42 lfiltic -"
comptime FI_ADDRESSES = 8
comptime FI_INTS = 60
comptime FI_FLOATS = 6

comptime FI_IIRFILTER = 0
comptime FI_ELLIP = 1
comptime FI_BESSEL = 2
comptime FI_IIRDESIGN = 3
comptime FI_BUTTORD = 4
comptime FI_CHEB1ORD = 5
comptime FI_CHEB2ORD = 6
comptime FI_ELLIPORD = 7
comptime FI_BUTTAP = 8
comptime FI_CHEB1AP = 9
comptime FI_CHEB2AP = 10
comptime FI_ELLIPAP = 11
comptime FI_BESSELAP = 12
comptime FI_BILINEAR = 13
comptime FI_LP2LP = 14
comptime FI_LP2HP = 15
comptime FI_LP2BP = 16
comptime FI_LP2BS = 17
comptime FI_BILINEAR_ZPK = 18
comptime FI_LP2LP_ZPK = 19
comptime FI_LP2HP_ZPK = 20
comptime FI_LP2BP_ZPK = 21
comptime FI_LP2BS_ZPK = 22
comptime FI_KAISERORD = 23
comptime FI_KAISER_BETA = 24
comptime FI_KAISER_ATTEN = 25
comptime FI_FIRWIN2 = 26
comptime FI_FIRLS = 27
comptime FI_REMEZ = 28
comptime FI_TF2ZPK = 29
comptime FI_TF2SOS = 30
comptime FI_SOS2ZPK = 31
comptime FI_TF2SS = 32
comptime FI_SS2TF = 33
comptime FI_ZPK2SS = 34
comptime FI_SS2ZPK = 35
comptime FI_NORMALIZE = 36
comptime FI_RESIDUE = 37
comptime FI_RESIDUEZ = 38
comptime FI_INVRES = 39
comptime FI_INVRESZ = 40
comptime FI_UNIQUE_ROOTS = 41
comptime FI_LFILTIC = 42

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the request


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    return fn_array(a, q, k, 9 * k, 36 + k)


def _flat(x: FnArray, what: String) raises -> List[Float64]:
    """A real vector; a number is one of one element."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    return fn_numbers(x.address, x.count()) if x.address != 0 else List[Float64]()


def _complex(x: FnArray, what: String) raises -> List[C64]:
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    var words = _roots_in(x, what, String("filters"))
    var v = List[C64]()
    for i in range(len(words) // 2):  # small-loop(a filter's roots or coefficients)
        v.append(C64(words[2 * i], words[2 * i + 1]))
    return v^


def _list(a: FnIntPtr, q: FnIntPtr, k: Int) -> List[Float64]:
    """List k (0 .. 2)."""
    return fn_numbers(a[5 + k], q[48 + k]) if a[5 + k] != 0 else List[Float64]()


def _given_zpk(a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> Zpk:
    var d = Zpk()
    d.z = _complex(_array(a, q, 0), String("z"))
    d.p = _complex(_array(a, q, 1), String("p"))
    d.k = f[3]
    return d^


def _fs(q: FnIntPtr, f: _F64P, default: Float64) raises -> Float64:
    """fs, None being `default`."""
    return default if q[45] == 0 else _fs_number(f)


def _fs_number(f: _F64P) raises -> Float64:
    if not (f[0] > 0.0 and f[0] - f[0] == 0.0):
        raise Error("ValueError: Sampling frequency fs must be positive and finite, got " + String(f[0]))
    return f[0]


# ---------------------------------------------------------------- the result


def _fields(var names: List[String], var dtypes: List[Int]) -> FnResult:
    return FnResult(names^, dtypes^)


def _put(mut r: FnResult, which: Int, values: List[Float64], shape: List[Int]) raises:
    var dst = _F64P(unsafe_from_address=r.alloc(which, shape))
    for i in range(len(values)):  # small-loop(a filter's numbers)
        dst[i] = values[i]


def _put_vector(mut r: FnResult, which: Int, values: List[Float64]) raises:
    _put(r, which, values, [len(values)])


def _put_number(mut r: FnResult, which: Int, value: Float64) raises:
    var scalar = List[Int]()
    _F64P(unsafe_from_address=r.alloc(which, scalar))[0] = value


def _put_int(mut r: FnResult, which: Int, value: Int) raises:
    var scalar = List[Int]()
    _I64P(unsafe_from_address=r.alloc(which, scalar))[0] = Int64(value)


def _put_complex(mut r: FnResult, which: Int, values: List[C64]) raises:
    var shape: List[Int] = [len(values)]
    var dst = _F64P(unsafe_from_address=r.alloc(which, shape))
    for i in range(len(values)):  # small-loop(a filter's numbers)
        dst[2 * i] = values[i].re
        dst[2 * i + 1] = values[i].im


def _either(var names: List[String], values: List[List[C64]]) raises -> FnResult:
    """Fields that are float64 when every number of the answer is real, else complex128 (SciPy's rule for real roots)."""
    var real = True
    for k in range(len(values)):  # small-loop(two or three fields)
        for i in range(len(values[k])):  # small-loop(a filter's numbers)
            real = real and values[k][i].im == 0.0
    var r = _fields(names^, List[Int](length=len(values), fill=FN_F64 if real else FN_C128))
    for k in range(len(values)):  # small-loop(two or three fields)
        if not real:
            _put_complex(r, k, values[k])
            continue
        var v = List[Float64]()
        for i in range(len(values[k])):  # small-loop(a filter's numbers)
            v.append(values[k][i].re)
        _put_vector(r, k, v)
    return r^


def _zpk_fields() -> FnResult:
    return _fields([String("z"), String("p"), String("k")], [FN_C128, FN_C128, FN_F64])


def _ba_fields() -> FnResult:
    return _fields([String("b"), String("a")], [FN_F64, FN_F64])


def _zpk_result(d: Zpk) raises -> FnResult:
    var r = _zpk_fields()
    _put_complex(r, 0, d.z)
    _put_complex(r, 1, d.p)
    _put_number(r, 2, d.k)
    return r^


def _bad(mut r: FnResult, bad: Bool):
    if bad:
        r.notice(1, String(BAD_COEFFICIENTS))


def _normal_result(b: List[Float64], rows: Int, cols: Int, a: List[Float64]) raises -> FnResult:
    """normalize's answer: a single numerator is a vector, as SciPy squeezes it."""
    var n = Normal(b, rows, cols, a)
    var r = _ba_fields()
    if rows == 1:
        _put_vector(r, 0, n.num)
    else:
        _put(r, 0, n.num, [rows, n.cols])
    _put_vector(r, 1, n.den)
    _bad(r, n.bad)
    return r^




def _words(d: Zpk) -> List[UInt64]:
    var w = List[UInt64]()
    for i in range(len(d.z)):  # small-loop(the zeros)
        w.append(dw(d.z[i].re))
        w.append(dw(d.z[i].im))
    for i in range(len(d.p)):  # small-loop(the poles)
        w.append(dw(d.p[i].re))
        w.append(dw(d.p[i].im))
    w.append(dw(d.k))
    return w^


def _sections(d: Zpk, pairing_in: Int, analog: Bool, mut count: Int) raises -> List[Float64]:
    """zpk2sos (signal/design_words.mojo `zpk2sos_unit`), its admission SciPy's."""
    var pairing = pairing_in
    if pairing == -1:
        pairing = ZP_MINIMAL if analog else ZP_NEAREST
    if analog and pairing != ZP_MINIMAL:
        raise Error("ValueError: for analog zpk2sos conversion, pairing must be \"minimal\"")
    var nz = len(d.z)
    var np = len(d.p)
    if pairing == ZP_MINIMAL and np < nz:
        raise Error("ValueError: for analog zpk2sos conversion, must have len(p)>=len(z)")
    var x = _words(d)
    var made = List[UInt64](length=1 + 6 * zpk2sos_slots(nz, np), fill=0)
    var room = List[UInt64](length=zpk2sos_ws_words(nz, np), fill=0)
    var status = zpk2sos_unit(DW(unsafe_from_address=Int(x.unsafe_ptr())), nz, np, pairing, analog,
                              DW(unsafe_from_address=Int(made.unsafe_ptr())),
                              DW(unsafe_from_address=Int(room.unsafe_ptr())))
    _ = len(x)  # read and written through their pointers above
    _ = len(room)
    design_error(status)
    count = Int(made[0])
    var sos = List[Float64]()
    for i in range(6 * count):  # small-loop(the sections)
        sos.append(dv(made[1 + i]))
    return sos^


# ---------------------------------------------------------------- the designs


def _iir_result(d: Zpk, output: Int, analog: Bool) raises -> FnResult:
    """iirfilter's three forms: the fields b, a, z, p, k, sos, those of the form asked for."""
    var r = _fields([String("b"), String("a"), String("z"), String("p"), String("k"), String("sos")],
                    [FN_F64, FN_F64, FN_C128, FN_C128, FN_F64, FN_F64])
    if output == 1:
        _put_vector(r, 0, zpk2tf_b(d))
        _put_vector(r, 1, zpk2tf_a(d))
    elif output == 0:
        _put_complex(r, 2, d.z)
        _put_complex(r, 3, d.p)
        _put_number(r, 4, d.k)
    else:
        var count = 0
        var sos = _sections(d, -1, analog, count)
        _put(r, 5, sos, [count, 6])
    return r^


def _iir(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var ftype = FT_ELLIP if operation == FI_ELLIP else q[44]
    var rp = f[1]
    var rs = f[2]
    var fs = _fs(q, f, 0.0)
    # ellip's two are required, bessel has none; iirfilter's may be None
    var has_rp = operation == FI_ELLIP or (operation == FI_IIRFILTER and q[46] != 0)
    var has_rs = operation == FI_ELLIP or (operation == FI_IIRFILTER and q[47] != 0)
    if has_rp and rp < 0.0:
        raise Error("ValueError: passband ripple (rp) must be positive")
    if has_rs and rs < 0.0:
        raise Error("ValueError: stopband attenuation (rs) must be positive")
    if ftype == FT_CHEBY1 and not has_rp:
        raise Error("ValueError: passband ripple (rp) must be provided to design a Chebyshev I filter.")
    if ftype == FT_CHEBY2 and not has_rs:
        raise Error("ValueError: stopband attenuation (rs) must be provided to design a Chebyshev II filter.")
    if ftype == FT_ELLIP and not (has_rp and has_rs):
        raise Error("ValueError: Both rp and rs must be provided to design an elliptic filter.")
    var analog = q[42] != 0
    var wn = iir_check(q[40], _list(a, q, 0), rp, rs, q[41], analog, FT_BUTTER, fs, q[45] != 0)
    return _iir_result(iir_zpk(ftype, q[40], wn, rp, rs, q[41], analog), q[43], analog)


def _order_result(order: Int, wn: List[Float64], zero: Bool) raises -> FnResult:
    var r = _fields([String("ord"), String("wn")], [FN_I64, FN_F64])
    _put_int(r, 0, order)
    if len(wn) == 1:
        _put_number(r, 1, wn[0])
    else:
        _put_vector(r, 1, wn)
    if zero:
        r.notice(2, String("Order is zero...check input parameters."))
    return r^


def _orders(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var kind = FT_BUTTER
    if operation == FI_CHEB1ORD:
        kind = FT_CHEBY1
    elif operation == FI_CHEB2ORD:
        kind = FT_CHEBY2
    elif operation == FI_ELLIPORD:
        kind = FT_ELLIP
    var found = iir_order(kind, _list(a, q, 0), _list(a, q, 1), f[1], f[2], q[42] != 0, _fs(q, f, 0.0), q[45] != 0)
    return _order_result(found.order, found.wn, found.zero_order)


def _iirdesign(a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var ftype = q[44]
    if ftype >= FT_BESSEL_PHASE:
        raise Error("ValueError: bessel does not have order selection. Use iirfilter function.")
    var wp = _list(a, q, 0)
    var ws = _list(a, q, 1)
    var gpass = f[1]
    var gstop = f[2]
    var analog = q[42] != 0
    var fs = _fs(q, f, 0.0)
    if len(wp) == len(ws) and len(wp) >= 1 and len(wp) <= 2 and gpass > 0.0 and gstop > 0.0 and gpass <= gstop:
        var limit = fs / 2.0 if q[45] != 0 else Float64(1.0)
        for i in range(len(wp)):  # small-loop(one or two edges)
            if wp[i] <= 0.0 or ws[i] <= 0.0:
                raise Error("ValueError: Values for wp, ws must be greater than 0")
        for i in range(len(wp)):  # small-loop(one or two edges)
            if not analog and (wp[i] >= limit or ws[i] >= limit):
                if q[45] == 0:
                    raise Error("ValueError: Values for wp, ws must be less than 1")
                raise Error("ValueError: Values for wp, ws must be less than fs/2 (fs=" + String(fs) + " -> fs/2="
                    + String(limit) + ")")
        if len(wp) == 2 and not ((ws[0] < wp[0] and wp[1] < ws[1]) or (wp[0] < ws[0] and ws[1] < wp[1])):
            raise Error("ValueError: Passband must lie strictly inside stopband or vice versa")
    var found = iir_order(ftype, wp, ws, gpass, gstop, analog, fs, q[45] != 0)
    var above = wp[0] >= ws[0]
    var btype = BT_HIGHPASS if above else BT_LOWPASS
    if len(wp) == 2:
        btype = BT_BANDPASS if above else BT_BANDSTOP
    var wn = iir_check(found.order, found.wn, gpass, gstop, btype, analog, FT_BUTTER, fs, q[45] != 0)
    return _iir_result(iir_zpk(ftype, found.order, wn, gpass, gstop, btype, analog), q[43], analog)


def _prototype(operation: Int, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var ftype = q[44]
    if operation == FI_BUTTAP:
        ftype = FT_BUTTER
    elif operation == FI_CHEB1AP:
        ftype = FT_CHEBY1
    elif operation == FI_CHEB2AP:
        ftype = FT_CHEBY2
    elif operation == FI_ELLIPAP:
        ftype = FT_ELLIP
    return _zpk_result(iir_analog_prototype(ftype, q[40], f[1], f[2]))


def _change(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """bilinear and lp2* of coefficients."""
    var b = _flat(_array(a, q, 0), String("b"))
    var av = _flat(_array(a, q, 1), String("a"))
    if len(b) == 0 or len(av) == 0:
        raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
    var t: TfForm
    if operation == FI_BILINEAR:
        t = tf_bilinear(b, av, _fs_number(f))
    elif operation == FI_LP2LP:
        t = tf_lowpass(b, av, f[1])
    elif operation == FI_LP2HP:
        t = tf_highpass(b, av, f[1])
    else:
        t = tf_band(b, av, f[1], f[2], operation == FI_LP2BS)
    return _normal_result(t.b, 1, len(t.b), t.a)


def _change_zpk(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var d = _given_zpk(a, q, f)
    if operation == FI_BILINEAR_ZPK:
        return _zpk_result(zpk_to_digital(d, _fs_number(f)))
    var btype = BT_LOWPASS
    if operation == FI_LP2HP_ZPK:
        btype = BT_HIGHPASS
    elif operation == FI_LP2BP_ZPK:
        btype = BT_BANDPASS
    elif operation == FI_LP2BS_ZPK:
        btype = BT_BANDSTOP
    return _zpk_result(zpk_change_band(d, btype, f[1], f[2]))


def _fir(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var numtaps = q[40]
    var taps: List[Float64]
    if operation == FI_FIRWIN2:
        var nyq = 0.5 * _fs(q, f, 2.0)
        var window = List[Float64]()
        var form = fn_word_int(q, 51)
        if form != 0 and numtaps > 0:
            var spec = WinSpec(WIN_KAISER, f[4], Float64(0), 1, False)
            if form == 1:
                spec = _window_text_spec(fn_text(a[4], q[52]), String("firwin2"))
            window = window_values(spec, numtaps, True)
        taps = fir_sampled(numtaps, _list(a, q, 0), _list(a, q, 1), q[53], window, q[54] != 0, nyq)
    elif operation == FI_FIRLS:
        taps = fir_least_squares(numtaps, _list(a, q, 0), _list(a, q, 1), _list(a, q, 2), 0.5 * _fs(q, f, 2.0))
    else:
        taps = fir_equiripple(numtaps, _list(a, q, 0), _list(a, q, 1), _list(a, q, 2), q[55], q[53], q[54],
                              _fs(q, f, 1.0))
    var r = _fields([String("taps")], [FN_F64])
    _put_vector(r, 0, taps)
    return r^


def _kaiser(operation: Int, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == FI_KAISERORD:
        var ripple = abs(f[1])
        if ripple < 8.0:
            raise Error("ValueError: Requested maximum ripple attenuation " + String(ripple)
                + " is too small for the Kaiser formula.")
        if not (f[2] > 0.0):
            raise Error("ValueError: mojolearn.signal.kaiserord: width must be positive, got " + String(f[2]))
        var r = _fields([String("numtaps"), String("beta")], [FN_I64, FN_F64])
        _put_int(r, 0, Int(ceil((ripple - 7.95) / 2.285 / m64(PI64, f[2]) + 1.0)))
        _put_number(r, 1, kaiser_beta(ripple))
        return r^
    if operation == FI_KAISER_BETA:
        var r = _fields([String("beta")], [FN_F64])
        _put_number(r, 0, kaiser_beta(f[1]))
        return r^
    var r = _fields([String("a")], [FN_F64])
    _put_number(r, 0, kaiser_atten(q[40], f[2]))
    return r^


# ---------------------------------------------------------------- the forms


def _roots_result(d: RootForm) raises -> FnResult:
    var r = _zpk_fields()
    _put_complex(r, 0, d.z)
    _put_complex(r, 1, d.p)
    _put_number(r, 2, d.k)
    _bad(r, d.bad)
    return r^


def _numerators(x: FnArray, mut rows: Int, mut cols: Int) raises -> List[Float64]:
    """One numerator, or one a row."""
    if x.rank() > 2:
        raise Error("ValueError: Numerator polynomial must be rank-1 or rank-2 array.")
    rows = x.dims[0] if x.rank() == 2 else 1
    cols = x.dims[x.rank() - 1] if x.rank() > 0 else 1
    return fn_numbers(x.address, x.count())


def _states_result(s: StateForm) raises -> FnResult:
    var r = _fields([String("A"), String("B"), String("C"), String("D")], [FN_F64, FN_F64, FN_F64, FN_F64])
    _put(r, 0, s.a, [s.n, s.n])
    _put(r, 1, s.b, [s.n, s.inputs])
    _put(r, 2, s.c, [s.outputs, s.n])
    _put(r, 3, s.d, [s.outputs, s.inputs])
    _bad(r, s.bad)
    return r^


def _matrix(x: FnArray, what: String, mut rows: Int, mut cols: Int) raises -> List[Float64]:
    """np.atleast_2d."""
    if x.rank() > 2:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 2-D, got shape " + fn_shape_text(x.dims))
    rows = x.dims[0] if x.rank() == 2 else 1
    cols = x.dims[x.rank() - 1] if x.rank() > 0 else 1
    return fn_numbers(x.address, x.count())


def _states_in(a: FnIntPtr, q: FnIntPtr) raises -> StateForm:
    """scipy's abcd_normalize of four given matrices."""
    var n = 0
    var n2 = 0
    var am = _matrix(_array(a, q, 0), String("A"), n, n2)
    var br = 0
    var inputs = 0
    var bm = _matrix(_array(a, q, 1), String("B"), br, inputs)
    var outputs = 0
    var cc = 0
    var cm = _matrix(_array(a, q, 2), String("C"), outputs, cc)
    var dr = 0
    var dc = 0
    var dm = _matrix(_array(a, q, 3), String("D"), dr, dc)
    if n != n2 or br != n or cc != n or dr != outputs or dc != inputs:
        raise Error("ValueError: mojolearn.signal: A, B, C and D must be (n, n), (n, p), (q, n) and (q, p), got ("
            + String(n) + ", " + String(n2) + "), (" + String(br) + ", " + String(inputs) + "), (" + String(outputs) + ", "
            + String(cc) + ") and (" + String(dr) + ", " + String(dc) + ")")
    var s = StateForm(n, inputs, outputs)
    s.a = am^
    s.b = bm^
    s.c = cm^
    s.d = dm^
    return s^


def _forms(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == FI_SOS2ZPK:
        var x = _array(a, q, 0)
        if x.rank() != 2 or x.dims[1] != 6:
            raise Error("ValueError: mojolearn.signal.sos2zpk: sos must be shape (n_sections, 6), got "
                + fn_shape_text(x.dims))
        return _roots_result(sos_roots(fn_numbers(x.address, x.count()), x.dims[0]))
    if operation == FI_SS2TF or operation == FI_SS2ZPK:
        var s = _states_in(a, q)
        var den = List[Float64]()
        var num = states_tf(s, q[53], den)
        if operation == FI_SS2ZPK:
            if s.outputs != 1:
                raise Error("ValueError: mojolearn.signal.ss2zpk: the system has " + String(s.outputs)
                    + " outputs; its zeros are those of one output")
            return _roots_result(tf_roots(num, den))
        var r = _fields([String("num"), String("den")], [FN_F64, FN_F64])
        _put(r, 0, num, [s.outputs, s.n + 1])
        _put_vector(r, 1, den)
        return r^
    if operation == FI_ZPK2SS:
        var d = _given_zpk(a, q, f)
        var b = zpk2tf_b(d)
        return _states_result(tf_states(b, 1, len(b), zpk2tf_a(d)))
    var rows = 0
    var cols = 0
    var b = _numerators(_array(a, q, 0), rows, cols)
    var den = _array(a, q, 1)
    if den.rank() > 1:
        raise Error("ValueError: Denominator polynomial must be rank-1 array.")
    var av = _flat(den, String("a"))
    if operation == FI_NORMALIZE:
        return _normal_result(b, rows, cols, av)
    if operation == FI_TF2SS:
        return _states_result(tf_states(b, rows, cols, av))
    if rows != 1:
        raise Error("ValueError: mojolearn.signal: b must be 1-D, got " + String(rows) + " numerators")
    var roots = tf_roots(b, av)
    if operation == FI_TF2ZPK:
        return _roots_result(roots)
    var d = Zpk()
    d.z = roots.z.copy()
    d.p = roots.p.copy()
    d.k = roots.k
    var count = 0
    var sos = _sections(d, q[56], q[42] != 0, count)
    var r = _fields([String("sos")], [FN_F64])
    _put(r, 0, sos, [count, 6])
    _bad(r, roots.bad)
    return r^


def _fractions(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == FI_UNIQUE_ROOTS:
        var g = unique_groups(_complex(_array(a, q, 0), String("p")), f[1], q[55])
        var real = True
        for i in range(len(g.roots)):  # small-loop(the groups)
            real = real and g.roots[i].im == 0.0
        var r = _fields([String("unique"), String("multiplicity")], [FN_F64 if real else FN_C128, FN_I64])
        if real:
            var v = List[Float64]()
            for i in range(len(g.roots)):  # small-loop(the groups)
                v.append(g.roots[i].re)
            _put_vector(r, 0, v)
        else:
            _put_complex(r, 0, g.roots)
        var shape: List[Int] = [len(g.counts)]
        var dst = _I64P(unsafe_from_address=r.alloc(1, shape))
        for i in range(len(g.counts)):  # small-loop(the groups)
            dst[i] = Int64(g.counts[i])
        return r^
    var z_form = operation == FI_RESIDUEZ or operation == FI_INVRESZ
    var first = _complex(_array(a, q, 0), String("b"))
    var second = _complex(_array(a, q, 1), String("a"))
    if operation == FI_RESIDUE or operation == FI_RESIDUEZ:
        var parts = partial_fractions(first, second, f[1], q[55], z_form)
        var all = List[List[C64]]()
        all.append(parts.r.copy())
        all.append(parts.p.copy())
        all.append(parts.k.copy())
        return _either([String("r"), String("p"), String("k")], all)
    var den = List[C64]()
    var num = fractions_whole(first, second, _complex(_array(a, q, 2), String("k")), f[1], z_form, den)
    var both = List[List[C64]]()
    both.append(num.copy())
    both.append(den.copy())
    return _either([String("b"), String("a")], both)


def _run(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation <= FI_BESSEL:
        return _iir(operation, a, q, f)
    if operation == FI_IIRDESIGN:
        return _iirdesign(a, q, f)
    if operation <= FI_ELLIPORD:
        return _orders(operation, a, q, f)
    if operation <= FI_BESSELAP:
        return _prototype(operation, q, f)
    if operation <= FI_LP2BS:
        return _change(operation, a, q, f)
    if operation <= FI_LP2BS_ZPK:
        return _change_zpk(operation, a, q, f)
    if operation <= FI_KAISER_ATTEN:
        return _kaiser(operation, q, f)
    if operation <= FI_REMEZ:
        return _fir(operation, a, q, f)
    if operation <= FI_NORMALIZE:
        return _forms(operation, a, q, f)
    if operation <= FI_UNIQUE_ROOTS:
        return _fractions(operation, a, q, f)
    var zi = initial_state(_flat(_array(a, q, 0), String("b")), _flat(_array(a, q, 1), String("a")),
                           _flat(_array(a, q, 2), String("y")), _flat(_array(a, q, 3), String("x")))
    var r = _fields([String("zi")], [FN_F64])
    _put_vector(r, 0, zi)
    return r^


def signal_filters_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.signal.filters.v1" (module note)."""
    try:
        if (na != FI_ADDRESSES or np != FI_INTS or nf != FI_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.signal filters entry: the request layout differs")
        if operation < 0 or operation >= FI_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.signal filters entry: unknown operation " + String(operation))
        var fields = _run(operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                          _F64P(unsafe_from_address=ff))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
