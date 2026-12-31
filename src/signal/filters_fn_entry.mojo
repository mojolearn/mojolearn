# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE FILTER DESIGNS AND FORMS (lane w752, 2026-12-23): the table "mojolearn.signal.filters.v1", one
Python-free `NativeDescriptorCall` for the functions of core/schema/functions/signal_filters.json. The work is host
arithmetic on a filter's own few numbers (signal/analog_design.mojo, filter_forms.mojo: their module notes say why) but
for firwin2, firls and remez, whose work grows with the taps and is done on the library's column (signal/fir_design.mojo);
the bits are the same everywhere and no function here takes a signal.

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
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_BAD_COEFFICIENTS
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.analog_design import (
    FT_ELLIP, TfForm, iir_analog_prototype, iir_order, iir_zpk,
    tf_band, tf_bilinear, tf_highpass, tf_lowpass, zpk_change_band, zpk_to_digital,
)
from signal.design import (
    FT_BUTTER, FT_CHEBY1, FT_CHEBY2, Zpk, design_error, iir_check, kaiser_atten, kaiser_beta, words_dw,
    zpk2tf_a, zpk2tf_b,
)
from signal.design_words import (
    BT_BANDPASS, BT_BANDSTOP, BT_HIGHPASS, BT_LOWPASS, ZP_MINIMAL, ZP_NEAREST, zpk2sos_slots, zpk2sos_unit,
    zpk2sos_ws_words, zpk2tf_unit, zpk2tf_ws_words,
)
from signal.filter_forms import (
    BAD_COEFFICIENTS, ComplexNormal, ComplexStates, RootForm, complex_tf_roots, complex_tf_states, fractions_whole,
    initial_state, partial_fractions, real_parts, sos_roots, state_roots, states_given, states_tf, unique_groups,
)
from signal.fir_design import fir_equiripple, fir_least_squares, fir_sampled
from signal.fn_entry import _roots_in
from signal.poly_math import poly_real
from signal.result_put import put_complex, put_f64, put_i64, put_int, put_number, put_vector
from signal.sig_math import C64, PI64, m64
from signal.table_windows import point_window
from signal.window_name import window_made, window_named
from signal.windows import WIN_KAISER, WinSpec

#: whether this library's column is the GPU (firwin2's, firls's, remez's)
comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST

comptime FI_ABI = "mojolearn.signal.filters.v1"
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
    return fn_numbers(a[unsafe_offset=5 + k], q[unsafe_offset=48 + k]) if a[unsafe_offset=5 + k] != 0 else List[Float64]()


def _given_zpk(a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> Zpk:
    var d = Zpk()
    d.z = _complex(_array(a, q, 0), String("z"))
    d.p = _complex(_array(a, q, 1), String("p"))
    d.k = f[unsafe_offset=3]
    return d^


def _fs(q: FnIntPtr, f: _F64P, default: Float64) raises -> Float64:
    """fs, None being `default`."""
    return default if q[unsafe_offset=45] == 0 else _fs_number(f)


def _fs_number(f: _F64P) raises -> Float64:
    if not (f[unsafe_offset=0] > 0.0 and f[unsafe_offset=0] - f[unsafe_offset=0] == 0.0):
        raise Error("ValueError: Sampling frequency fs must be positive and finite, got " + String(f[unsafe_offset=0]))
    return f[unsafe_offset=0]


# ---------------------------------------------------------------- the result


def _fields(var names: List[String], var dtypes: List[Int]) -> FnResult:
    return FnResult(names^, dtypes^)


def _put_complex(mut r: FnResult, which: Int, values: List[C64]) raises:
    put_complex(r, which, values, [len(values)])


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
        put_vector(r, k, v)
    return r^


def _zpk_fields() -> FnResult:
    return _fields([String("z"), String("p"), String("k")], [FN_C128, FN_C128, FN_F64])


def _zpk_result(d: Zpk) raises -> FnResult:
    var r = _zpk_fields()
    _put_complex(r, 0, d.z)
    _put_complex(r, 1, d.p)
    put_number(r, 2, d.k)
    return r^


def _bad(mut r: FnResult, bad: Bool):
    if bad:
        r.notice(MEMBER_NOTICE_CATEGORY_BAD_COEFFICIENTS, String(BAD_COEFFICIENTS))


def _put_either(mut r: FnResult, which: Int, values: List[C64], paired: Bool, shape: List[Int]) raises:
    """Into the field `which`, complex128 (`paired`) or float64: the numbers' real parts."""
    if paired:
        put_complex(r, which, values, shape)
    else:
        put_f64(r, which, real_parts(values), shape)


def _normal_result(b: List[C64], rows: Int, cols: Int, a: List[C64], paired: Bool) raises -> FnResult:
    """normalize's answer: a single numerator is a vector, as SciPy squeezes it. paired: complex128, as one of the inputs."""
    var n = ComplexNormal(b, rows, cols, a)
    var r = _fields([String("b"), String("a")], List[Int](length=2, fill=FN_C128 if paired else FN_F64))
    var shape: List[Int] = [n.cols]
    if rows != 1:
        shape = [rows, n.cols]
    _put_either(r, 0, n.num, paired, shape)
    _put_either(r, 1, n.den, paired, [len(n.den)])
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
    var status = zpk2sos_unit(words_dw(x), nz, np, pairing, analog, words_dw(made), words_dw(room))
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
        put_vector(r, 0, zpk2tf_b(d))
        put_vector(r, 1, zpk2tf_a(d))
    elif output == 0:
        _put_complex(r, 2, d.z)
        _put_complex(r, 3, d.p)
        put_number(r, 4, d.k)
    else:
        var count = 0
        var sos = _sections(d, -1, analog, count)
        put_f64(r, 5, sos, [count, 6])
    return r^


def _iir(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var ftype = FT_ELLIP if operation == FI_ELLIP else q[unsafe_offset=44]
    var rp = f[unsafe_offset=1]
    var rs = f[unsafe_offset=2]
    var fs = _fs(q, f, 0.0)
    # ellip's two are required, bessel has none; iirfilter's may be None
    var has_rp = operation == FI_ELLIP or (operation == FI_IIRFILTER and q[unsafe_offset=46] != 0)
    var has_rs = operation == FI_ELLIP or (operation == FI_IIRFILTER and q[unsafe_offset=47] != 0)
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
    var analog = q[unsafe_offset=42] != 0
    var wn = iir_check(q[unsafe_offset=40], _list(a, q, 0), rp, rs, q[unsafe_offset=41], analog, FT_BUTTER, fs, q[unsafe_offset=45] != 0)
    return _iir_result(iir_zpk(ftype, q[unsafe_offset=40], wn, rp, rs, q[unsafe_offset=41], analog), q[unsafe_offset=43], analog)


def _order_result(order: Int, wn: List[Float64], zero: Bool) raises -> FnResult:
    var r = _fields([String("ord"), String("wn")], [FN_I64, FN_F64])
    put_int(r, 0, order)
    if len(wn) == 1:
        put_number(r, 1, wn[0])
    else:
        put_vector(r, 1, wn)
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
    var found = iir_order(kind, _list(a, q, 0), _list(a, q, 1), f[unsafe_offset=1], f[unsafe_offset=2], q[unsafe_offset=42] != 0, _fs(q, f, 0.0), q[unsafe_offset=45] != 0)
    return _order_result(found.order, found.wn, found.zero_order)


def _iirdesign(a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var ftype = q[unsafe_offset=44]  # FT_BUTTER to FT_ELLIP: the row refuses the Bessel names, which have no order selection
    var wp = _list(a, q, 0)
    var ws = _list(a, q, 1)
    var gpass = f[unsafe_offset=1]
    var gstop = f[unsafe_offset=2]
    var analog = q[unsafe_offset=42] != 0
    var fs = _fs(q, f, 0.0)
    if len(wp) == len(ws) and len(wp) >= 1 and len(wp) <= 2 and gpass > 0.0 and gstop > 0.0 and gpass <= gstop:
        var limit = fs / 2.0 if q[unsafe_offset=45] != 0 else Float64(1.0)
        for i in range(len(wp)):  # small-loop(one or two edges)
            if wp[i] <= 0.0 or ws[i] <= 0.0:
                raise Error("ValueError: Values for wp, ws must be greater than 0")
        for i in range(len(wp)):  # small-loop(one or two edges)
            if not analog and (wp[i] >= limit or ws[i] >= limit):
                if q[unsafe_offset=45] == 0:
                    raise Error("ValueError: Values for wp, ws must be less than 1")
                raise Error("ValueError: Values for wp, ws must be less than fs/2 (fs=" + String(fs) + " -> fs/2="
                    + String(limit) + ")")
        if len(wp) == 2 and not ((ws[0] < wp[0] and wp[1] < ws[1]) or (wp[0] < ws[0] and ws[1] < wp[1])):
            raise Error("ValueError: Passband must lie strictly inside stopband or vice versa")
    var found = iir_order(ftype, wp, ws, gpass, gstop, analog, fs, q[unsafe_offset=45] != 0)
    var above = wp[0] >= ws[0]
    var btype = BT_HIGHPASS if above else BT_LOWPASS
    if len(wp) == 2:
        btype = BT_BANDPASS if above else BT_BANDSTOP
    var wn = iir_check(found.order, found.wn, gpass, gstop, btype, analog, FT_BUTTER, fs, q[unsafe_offset=45] != 0)
    return _iir_result(iir_zpk(ftype, found.order, wn, gpass, gstop, btype, analog), q[unsafe_offset=43], analog)


def _prototype(operation: Int, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var ftype = q[unsafe_offset=44]
    if operation == FI_BUTTAP:
        ftype = FT_BUTTER
    elif operation == FI_CHEB1AP:
        ftype = FT_CHEBY1
    elif operation == FI_CHEB2AP:
        ftype = FT_CHEBY2
    elif operation == FI_ELLIPAP:
        ftype = FT_ELLIP
    return _zpk_result(iir_analog_prototype(ftype, q[unsafe_offset=40], f[unsafe_offset=1], f[unsafe_offset=2]))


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
        t = tf_lowpass(b, av, f[unsafe_offset=1])
    elif operation == FI_LP2HP:
        t = tf_highpass(b, av, f[unsafe_offset=1])
    else:
        t = tf_band(b, av, f[unsafe_offset=1], f[unsafe_offset=2], operation == FI_LP2BS)
    return _normal_result(poly_real(t.b), 1, len(t.b), poly_real(t.a), False)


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
    return _zpk_result(zpk_change_band(d, btype, f[unsafe_offset=1], f[unsafe_offset=2]))


def _fir(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var numtaps = q[unsafe_offset=40]
    var taps: List[Float64]
    if operation == FI_FIRWIN2:
        var nyq = 0.5 * _fs(q, f, 2.0)
        var window = List[Float64]()
        var form = fn_word_int(q, 51)
        if form == 1 and numtaps > 0:
            window = window_made[_DEVICE](window_named(fn_text(a[unsafe_offset=4], q[unsafe_offset=52]), String("firwin2")), numtaps, True)
        elif form != 0 and numtaps > 0:
            window = point_window[_DEVICE](WinSpec(WIN_KAISER, f[unsafe_offset=4], Float64(0), 1, False), numtaps, True)
        taps = fir_sampled[_DEVICE](numtaps, _list(a, q, 0), _list(a, q, 1), q[unsafe_offset=53], window, q[unsafe_offset=54] != 0, nyq)
    elif operation == FI_FIRLS:
        taps = fir_least_squares[_DEVICE](numtaps, _list(a, q, 0), _list(a, q, 1), _list(a, q, 2), 0.5 * _fs(q, f, 2.0))
    else:
        taps = fir_equiripple[_DEVICE](numtaps, _list(a, q, 0), _list(a, q, 1), _list(a, q, 2), q[unsafe_offset=55], q[unsafe_offset=53], q[unsafe_offset=54],
                                       _fs(q, f, 1.0))
    var r = _fields([String("taps")], [FN_F64])
    put_vector(r, 0, taps)
    return r^


def _kaiser(operation: Int, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == FI_KAISERORD:
        var ripple = abs(f[unsafe_offset=1])
        if ripple < 8.0:
            raise Error("ValueError: Requested maximum ripple attenuation " + String(ripple)
                + " is too small for the Kaiser formula.")
        if not (f[unsafe_offset=2] > 0.0):
            raise Error("ValueError: mojolearn.signal.kaiserord: width must be positive, got " + String(f[unsafe_offset=2]))
        var r = _fields([String("numtaps"), String("beta")], [FN_I64, FN_F64])
        put_int(r, 0, Int(ceil((ripple - 7.95) / 2.285 / m64(PI64, f[unsafe_offset=2]) + 1.0)))
        put_number(r, 1, kaiser_beta(ripple))
        return r^
    if operation == FI_KAISER_BETA:
        var r = _fields([String("beta")], [FN_F64])
        put_number(r, 0, kaiser_beta(f[unsafe_offset=1]))
        return r^
    var r = _fields([String("a")], [FN_F64])
    put_number(r, 0, kaiser_atten(q[unsafe_offset=40], f[unsafe_offset=2]))
    return r^


# ---------------------------------------------------------------- the forms


def _roots_result(d: RootForm, paired: Bool = False) raises -> FnResult:
    """paired: the gain is complex128, as the coefficients are."""
    var r = _fields([String("z"), String("p"), String("k")], [FN_C128, FN_C128, FN_C128 if paired else FN_F64])
    _put_complex(r, 0, d.z)
    _put_complex(r, 1, d.p)
    _put_either(r, 2, [C64(d.k, d.k_im)], paired, List[Int]())
    _bad(r, d.bad)
    return r^


def _coefficients(x: FnArray) raises -> List[C64]:
    """The numbers of an array of a filter's coefficients, float64 or complex128, in their order."""
    if x.dtype != FN_C128:
        return poly_real(fn_numbers(x.address, x.count()))
    var words = fn_numbers(x.address, 2 * x.count())
    var v = List[C64](capacity=x.count())
    for i in range(x.count()):  # small-loop(a filter's coefficients)
        v.append(C64(words[2 * i], words[2 * i + 1]))
    return v^


def _numerators(x: FnArray, mut rows: Int, mut cols: Int) raises -> List[C64]:
    """One numerator, or one a row."""
    if x.rank() > 2:
        raise Error("ValueError: Numerator polynomial must be rank-1 or rank-2 array.")
    rows = x.dims[0] if x.rank() == 2 else 1
    cols = x.dims[x.rank() - 1] if x.rank() > 0 else 1
    return _coefficients(x)


def _states_result(s: ComplexStates, paired: Bool) raises -> FnResult:
    var r = _fields([String("A"), String("B"), String("C"), String("D")], List[Int](length=4, fill=FN_C128 if paired else FN_F64))
    _put_either(r, 0, s.a, paired, [s.n, s.n])
    _put_either(r, 1, s.b, paired, [s.n, 1])
    _put_either(r, 2, s.c, paired, [s.outputs, s.n])
    _put_either(r, 3, s.d, paired, [s.outputs, 1])
    _bad(r, s.bad)
    return r^


def _zpk_states(d: Zpk) raises -> FnResult:
    """zpk2ss: tf2ss of zpk2tf's two polynomials (signal/design_words.mojo `zpk2tf_unit`: numpy.poly's, real where the roots
    come in conjugate pairs)."""
    var nz = len(d.z)
    var np = len(d.p)
    var x = _words(d)
    var made = List[UInt64](length=2 + 2 * (nz + 1) + 2 * (np + 1), fill=0)
    var room = List[UInt64](length=2 * zpk2tf_ws_words(nz, np), fill=0)
    var roots = words_dw(x)
    var dst = words_dw(made)
    var ws = words_dw(room)
    for u in range(2):  # small-loop(the numerator and the denominator)
        zpk2tf_unit(u, roots, 1, nz, np, 1, dst, ws)
    _ = len(x)  # read and written through their pointers above
    _ = len(room)
    var b = List[C64](capacity=nz + 1)
    for i in range(nz + 1):  # small-loop(the numerator's coefficients)
        b.append(C64(dv(made[2 + 2 * i]), dv(made[3 + 2 * i])))
    var a = List[C64](capacity=np + 1)
    for i in range(nz + 1, nz + np + 2):  # small-loop(the denominator's coefficients)
        a.append(C64(dv(made[2 + 2 * i]), dv(made[3 + 2 * i])))
    return _states_result(complex_tf_states(b, 1, len(b), a), made[0] != 0 or made[1] != 0)


def _forms(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == FI_SOS2ZPK:
        var x = _array(a, q, 0)
        if x.rank() != 2 or x.dims[1] != 6:
            raise Error("ValueError: mojolearn.signal.sos2zpk: sos must be shape (n_sections, 6), got "
                + fn_shape_text(x.dims))
        return _roots_result(sos_roots(fn_numbers(x.address, x.count()), x.dims[0]))
    if operation == FI_SS2TF or operation == FI_SS2ZPK:
        var s = states_given(_array(a, q, 0), _array(a, q, 1), _array(a, q, 2), _array(a, q, 3))
        if operation == FI_SS2ZPK:
            if s.outputs != 1:
                raise Error("ValueError: mojolearn.signal.ss2zpk: the system has " + String(s.outputs)
                    + " outputs; its zeros are those of one output")
            return _roots_result(state_roots(s, q[unsafe_offset=53]))
        var den = List[Float64]()
        var num = states_tf(s, q[unsafe_offset=53], den)
        var r = _fields([String("num"), String("den")], [FN_F64, FN_F64])
        put_f64(r, 0, num, [s.outputs, s.n + 1])
        put_vector(r, 1, den)
        return r^
    if operation == FI_ZPK2SS:
        return _zpk_states(_given_zpk(a, q, f))
    var rows = 0
    var cols = 0
    var num = _array(a, q, 0)
    var b = _numerators(num, rows, cols)
    var den = _array(a, q, 1)
    if den.rank() > 1:
        raise Error("ValueError: Denominator polynomial must be rank-1 array.")
    var av = _coefficients(den)
    var paired = num.dtype == FN_C128 or den.dtype == FN_C128
    if operation == FI_NORMALIZE:
        return _normal_result(b, rows, cols, av, paired)
    if operation == FI_TF2SS:
        return _states_result(complex_tf_states(b, rows, cols, av), paired)
    if rows != 1:
        raise Error("ValueError: mojolearn.signal: b must be 1-D, got " + String(rows) + " numerators")
    var roots = complex_tf_roots(b, av)
    if operation == FI_TF2ZPK:
        return _roots_result(roots, paired)
    var d = Zpk()
    d.z = roots.z.copy()
    d.p = roots.p.copy()
    d.k = roots.k
    var count = 0
    var sos = _sections(d, q[unsafe_offset=56], q[unsafe_offset=42] != 0, count)
    var r = _fields([String("sos")], [FN_F64])
    put_f64(r, 0, sos, [count, 6])
    _bad(r, roots.bad)
    return r^


def _fractions(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == FI_UNIQUE_ROOTS:
        var g = unique_groups(_complex(_array(a, q, 0), String("p")), f[unsafe_offset=1], q[unsafe_offset=55])
        var real = True
        for i in range(len(g.roots)):  # small-loop(the groups)
            real = real and g.roots[i].im == 0.0
        var r = _fields([String("unique"), String("multiplicity")], [FN_F64 if real else FN_C128, FN_I64])
        if real:
            var v = List[Float64]()
            for i in range(len(g.roots)):  # small-loop(the groups)
                v.append(g.roots[i].re)
            put_vector(r, 0, v)
        else:
            _put_complex(r, 0, g.roots)
        put_i64(r, 1, g.counts, [len(g.counts)])
        return r^
    var z_form = operation == FI_RESIDUEZ or operation == FI_INVRESZ
    var first = _complex(_array(a, q, 0), String("b"))
    var second = _complex(_array(a, q, 1), String("a"))
    if operation == FI_RESIDUE or operation == FI_RESIDUEZ:
        var parts = partial_fractions(first, second, f[unsafe_offset=1], q[unsafe_offset=55], z_form)
        var all = List[List[C64]]()
        all.append(parts.r.copy())
        all.append(parts.p.copy())
        all.append(parts.k.copy())
        return _either([String("r"), String("p"), String("k")], all)
    var den = List[C64]()
    var num = fractions_whole(first, second, _complex(_array(a, q, 2), String("k")), f[unsafe_offset=1], q[unsafe_offset=55], z_form, den)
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
    put_vector(r, 0, zi)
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
