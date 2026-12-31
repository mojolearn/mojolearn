# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF THE FILTER DESIGNS AND FORMS (lane w752, 2026-12-23): the table "mojolearn.signal.filters.v1", one
Python-free `NativeDescriptorCall` for the functions of core/schema/functions/signal_filters.json. A design from numbers is
host arithmetic on a filter's own few (signal/analog_design.mojo: its module note says why) but for firwin2, firls and
remez, whose work grows with the taps and is done on the library's column (signal/fir_design.mojo). A form of a filter that
is given by arrays (operations 13 .. 22 and 29 .. 42) is made on the library's column too (signal/form_run.mojo over
signal/form_cells.mojo), and its answers stay on the device when one of its arrays was lent there. The bits are the same
everywhere and no function here takes a signal.

THE REQUEST (descriptor; borrowed until return):
  addresses (FI_ADDRESSES): 0 .. 3 the arrays in the row's order (float64 or complex128, cast by the core, or lent on the
    device, float32 too: the device bit in the array's dtype; 0: not given),
    4 the window's text, 5 .. 7 the lists of numbers in the row's order (float64)
  ints (FI_INTS): 9 k array k's rank, 9 k + 1 .. 9 k + 8 its extents (k = 0 .. 3), 36 + k its dtype; 40 N or numtaps,
    41 btype, 42 analog, 43 output (0 zpk, 1 ba, 2 sos), 44 the filter type (FT_*), 45 fs, 46 rp and 47 rs given,
    48 .. 50 the counts of lists 5 .. 7, 51 the window's form (0 None, 1 text, 2 a number), 52 its text's bytes,
    53 input, nfreqs (0 None) or maxiter, 54 antisymmetric or grid_density, 55 rtype or remez's type, 56 pairing (-1 None),
    57 firwin2, firls, remez: the caller keeps the taps on the device (the schema's "device_answers")
  floats (FI_FLOATS): 0 fs, 1 rp, gpass, wo, tol, ripple or a, 2 rs, gstop, bw or width, 3 k, 4 the window as a number
THE RESULT: a RESULT this entry mints, its fields named as the row's outputs.

SciPy 1.18.1's order of checks and its words where it has words. CARE: once per call. No state."""
from std.math import ceil
from core.d64_words import dsqrt64, dv, dw
from core.device_lent import LentAnswers
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import (
    FN_C128, FN_F64, FN_I64, FnArray, FnIntPtr, FnResult, fn_array, fn_numbers, fn_shape_text, fn_text,
)
from core.fn_words import fn_word_int
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_BAD_COEFFICIENTS
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.analog_design import FT_ELLIP, iir_analog_prototype, iir_order, iir_zpk
from signal.design import (
    FT_BUTTER, FT_CHEBY1, FT_CHEBY2, Zpk, design_error, iir_check, kaiser_atten, kaiser_beta, words_dw,
    zpk2tf_a, zpk2tf_b,
)
from signal.design_cells import StepArgs
from signal.design_words import (
    BT_BANDPASS, BT_BANDSTOP, BT_HIGHPASS, BT_LOWPASS, ZP_MINIMAL, ZP_NEAREST, zpk2sos_slots, zpk2sos_unit,
    zpk2sos_ws_words, zpk2tf_ws_words,
)
from signal.filter_forms import BAD_COEFFICIENTS, states_shaped
from signal.fir_design import fir_equiripple, fir_least_squares, fir_sampled
from signal.form_cells import (
    FC_CHANGE, FC_CHANGE_ROOTS, FC_FRACTIONS, FC_GROUPS, FC_NORMAL, FC_PAIR, FC_POLYNOMIALS, FC_ROOTS, FC_SECTION_GAIN,
    FC_SECTION_ROOTS, FC_SECTIONS, FC_STATE, FC_STATES, FC_TRIM, FC_UNSLOW, FC_WHOLE, FH_BAD, FH_COLS, FH_DEN,
    FH_GAIN, FH_GROUPS, FH_K, FH_PAIRING, FH_REAL, FH_ROOTS, FH_ROOTS_STATUS, FH_SECTIONS, FH_STATES, FH_STATUS,
    FORM_BILINEAR, FORM_HEAD, FS_OK, SECTION_ROOM, form_change_length, form_change_words, form_fractions_words,
    form_roots_words, form_sections_words, form_transfer_words, form_whole_words,
)
from signal.form_run import FORM_PAIRS, FORM_REALS, FORM_WORDS, FormRun, form_refused
from signal.form_steps import FQ_TRANSFER
from signal.result_put import few_on_cpu, put_complex, put_f64, put_int, put_number, put_vector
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


def _list(a: FnIntPtr, q: FnIntPtr, k: Int) -> List[Float64]:
    """List k (0 .. 2)."""
    return fn_numbers(a[unsafe_offset=5 + k], q[unsafe_offset=48 + k]) if a[unsafe_offset=5 + k] != 0 else List[Float64]()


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


def _zpk_fields() -> FnResult:
    return _fields([String("z"), String("p"), String("k")], [FN_C128, FN_C128, FN_F64])


def _zpk_result(d: Zpk) raises -> FnResult:
    var r = _zpk_fields()
    _put_complex(r, 0, d.z)
    _put_complex(r, 1, d.p)
    put_number(r, 2, d.k)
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


comptime _MINIMAL_POLES = "ValueError: for analog zpk2sos conversion, must have len(p)>=len(z)"


def _pairing(given: Int, analog: Bool) raises -> Int:
    """zpk2sos's pairing, None (-1) being SciPy's."""
    var pairing = given
    if pairing == -1:
        pairing = ZP_MINIMAL if analog else ZP_NEAREST
    if analog and pairing != ZP_MINIMAL:
        raise Error("ValueError: for analog zpk2sos conversion, pairing must be \"minimal\"")
    return pairing


def _sections(d: Zpk, analog: Bool, mut count: Int) raises -> List[Float64]:
    """zpk2sos (signal/design_words.mojo `zpk2sos_unit`) of a design made here, its admission SciPy's."""
    var pairing = _pairing(-1, analog)
    var nz = len(d.z)
    var np = len(d.p)
    if pairing == ZP_MINIMAL and np < nz:
        raise Error(_MINIMAL_POLES)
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
        var sos = _sections(d, analog, count)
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


def _band_of(operation: Int, first: Int) -> Int:
    """The change of a function of coefficients (`first` bilinear) or of roots (`first` bilinear_zpk), which stand in one order."""
    if operation == first:
        return FORM_BILINEAR
    if operation == first + 1:
        return BT_LOWPASS
    if operation == first + 2:
        return BT_HIGHPASS
    return BT_BANDPASS if operation == first + 3 else BT_BANDSTOP


def _change[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """bilinear and lp2* of coefficients."""
    var b = _line(_array(a, q, 0), String("b"))
    var av = _line(_array(a, q, 1), String("a"))
    var nb = _count(b)
    var na = _count(av)
    if nb == 0 or na == 0:
        raise Error("ValueError: mojolearn.signal: b and a must have at least one coefficient")
    var change = _band_of(operation, FI_BILINEAR)
    var by = f[unsafe_offset=1] if change != FORM_BILINEAR else dsqrt64(_fs_number(f) * 2.0)
    var longer = max(nb, na)
    var most = form_change_length(longer)
    var at_a = FORM_HEAD + nb
    var changed_b = at_a + na
    var changed_a = changed_b + 2 * most
    var num = changed_a + 2 * most
    var den = num + 2 * most
    var room = den + 2 * most
    var t = FormRun[DEVICE](room + 2 * form_change_words(longer), most)
    t.numbers(FORM_HEAD, b)
    t.numbers(at_a, av)
    t.run.run[FC_CHANGE](2, 8 * longer * longer * longer,
                         StepArgs(FORM_HEAD, nb, at_a, na, changed_b, changed_a, room, change, d0=dw(by),
                                  d1=dw(f[unsafe_offset=2])))
    t.run.run[FC_NORMAL](1, 40 * most, StepArgs(changed_b, 1, -1, changed_a, 0, num, den, 0))
    return _normal_answer(t, 1, num, den, False)


def _change_zpk[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var z = _line(_array(a, q, 0), String("z"))
    var p = _line(_array(a, q, 1), String("p"))
    var nz = _count(z)
    var np = _count(p)
    if np < nz:
        raise Error("ValueError: Improper transfer function. Must have at least as many poles as zeros.")
    var change = _band_of(operation, FI_BILINEAR_ZPK)
    var by = f[unsafe_offset=1] if change != FORM_BILINEAR else _fs_number(f)
    var slots = 2 * np + 2
    var at_p = FORM_HEAD + 2 * slots
    var room = at_p + 2 * slots
    var t = FormRun[DEVICE](room + 4 * slots, np)
    t.pairs(FORM_HEAD, z)
    t.pairs(at_p, p)
    t.run.run[FC_CHANGE_ROOTS](1, 100 * slots, StepArgs(FORM_HEAD, nz, at_p, np, room, 0, 0, change, d0=dw(by),
                                                        d1=dw(f[unsafe_offset=2]), d2=dw(f[unsafe_offset=3])))
    return _roots_answer(t, FORM_HEAD, at_p, False)


def _fir(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var numtaps = q[unsafe_offset=40]
    var r = _fields([String("taps")], [FN_F64])
    var stay = LentAnswers(_DEVICE and fn_word_int(q, 57) != 0)
    if operation == FI_FIRWIN2:
        var nyq = 0.5 * _fs(q, f, 2.0)
        var window = List[Float64]()
        var form = fn_word_int(q, 51)
        if form == 1 and numtaps > 0:
            window = window_made[_DEVICE](window_named(fn_text(a[unsafe_offset=4], q[unsafe_offset=52]), String("firwin2")), numtaps, True)
        elif form != 0 and numtaps > 0:
            window = point_window[_DEVICE](WinSpec(WIN_KAISER, f[unsafe_offset=4], Float64(0), 1, False), numtaps, True)
        fir_sampled[_DEVICE](numtaps, _list(a, q, 0), _list(a, q, 1), q[unsafe_offset=53], window, q[unsafe_offset=54] != 0, nyq, r, stay)
    elif operation == FI_FIRLS:
        fir_least_squares[_DEVICE](numtaps, _list(a, q, 0), _list(a, q, 1), _list(a, q, 2), 0.5 * _fs(q, f, 2.0), r, stay)
    else:
        fir_equiripple[_DEVICE](numtaps, _list(a, q, 0), _list(a, q, 1), _list(a, q, 2), q[unsafe_offset=55], q[unsafe_offset=53], q[unsafe_offset=54],
                                _fs(q, f, 1.0), r, stay)
    stay.give(r)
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


def _line(x: FnArray, what: String) raises -> FnArray:
    """A vector of a filter's numbers, wherever it lies; a number is one of one element."""
    if x.rank() > 1:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 1-D, got shape " + fn_shape_text(x.dims))
    return x.copy()


def _count(x: FnArray) -> Int:
    """Its numbers: none where it was not given, or holds none."""
    return x.count() if x.address != 0 else 0


def _is_paired(x: FnArray) -> Bool:
    return (x.dtype & ~DEVICE_ARRAY_BIT) == FN_C128


def _bad(mut r: FnResult, head: List[UInt64]):
    if head[FH_BAD] != 0:
        r.notice(MEMBER_NOTICE_CATEGORY_BAD_COEFFICIENTS, String(BAD_COEFFICIENTS))


def _normal_answer[DEVICE: Bool](mut t: FormRun[DEVICE], rows: Int, num: Int, den: Int, paired: Bool) raises -> FnResult:
    """normalize's answer, from FC_NORMAL's words: a single numerator is a vector, as SciPy squeezes it. paired: complex128, as one
    of the inputs."""
    var head = t.head()
    form_refused(Int(head[FH_STATUS]))
    var r = _fields([String("b"), String("a")], List[Int](length=2, fill=FN_C128 if paired else FN_F64))
    var what = FORM_PAIRS if paired else FORM_REALS
    var shape: List[Int] = [Int(head[FH_COLS])]
    if rows != 1:
        shape = [rows, Int(head[FH_COLS])]
    t.answer(r, 0, num, shape, what)
    t.answer(r, 1, den, [Int(head[FH_DEN])], what)
    _bad(r, head)
    t.give(r)
    return r^


def _roots_refused(head: List[UInt64]) raises:
    for which in range(2):  # small-loop(the zeros and the poles)
        form_refused(Int(head[FH_ROOTS_STATUS + which]))


def _roots_answer[DEVICE: Bool](mut t: FormRun[DEVICE], z: Int, p: Int, paired: Bool) raises -> FnResult:
    """z, p and k, k from the head; paired: the gain is complex128, as the coefficients are."""
    var head = t.head()
    form_refused(Int(head[FH_STATUS]))
    _roots_refused(head)
    var r = _fields([String("z"), String("p"), String("k")], [FN_C128, FN_C128, FN_C128 if paired else FN_F64])
    t.answer(r, 0, z, [Int(head[FH_ROOTS])], FORM_PAIRS)
    t.answer(r, 1, p, [Int(head[FH_ROOTS + 1])], FORM_PAIRS)
    t.answer(r, 2, FH_GAIN, List[Int](), FORM_PAIRS if paired else FORM_WORDS)
    _bad(r, head)
    t.give(r)
    return r^


def _states_answer[DEVICE: Bool](mut t: FormRun[DEVICE], rows: Int, at: Int, paired: Bool) raises -> FnResult:
    """A, B, C and D, from FC_STATES' words."""
    var head = t.head()
    form_refused(Int(head[FH_STATUS]))
    var n = Int(head[FH_STATES])
    var what = FORM_PAIRS if paired else FORM_REALS
    var r = _fields([String("A"), String("B"), String("C"), String("D")], List[Int](length=4, fill=FN_C128 if paired else FN_F64))
    t.answer(r, 0, at, [n, n], what)
    t.answer(r, 1, at + 2 * n * n, [n, 1], what)
    t.answer(r, 2, at + 2 * n * (n + 1), [rows, n], what)
    t.answer(r, 3, at + 2 * n * (n + 1 + rows), [rows, 1], what)
    _bad(r, head)
    t.give(r)
    return r^


def _system_forms[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """ss2tf and ss2zpk."""
    var n = 0
    var inputs = 0
    var outputs = 0
    states_shaped(_array(a, q, 0), _array(a, q, 1), _array(a, q, 2), _array(a, q, 3), n, inputs, outputs)
    var roots = operation == FI_SS2ZPK
    if roots and outputs != 1:
        raise Error("ValueError: mojolearn.signal.ss2zpk: the system has " + String(outputs)
            + " outputs; its zeros are those of one output")
    var which = q[unsafe_offset=53]
    if which >= inputs or which < -inputs:
        raise Error("ValueError: System does not have the input specified.")
    if which < 0:
        which += inputs
    var line = n + 1
    var given = FORM_HEAD
    var num = given + n * n + n * inputs + outputs * n + outputs * inputs
    var den = num + outputs * line
    var room = den + line
    # ss2zpk: the coefficients as pairs, the normal ones, the roots and the search's own
    var pairs = room + form_transfer_words(n, outputs)
    var t = FormRun[DEVICE](pairs + (12 * line + 2 * form_roots_words(line) if roots else 0), 1)
    var at = given
    for k in range(4):  # small-loop(A, B, C, D)
        var x = _array(a, q, k)
        t.numbers(at, x)
        at += _count(x)
    t.run.team[FQ_TRANSFER](StepArgs(given, n, inputs, outputs, which, num, room, 1 if roots else 0))
    if not roots:
        var r = _fields([String("num"), String("den")], [FN_F64, FN_F64])
        t.answer(r, 0, num, [outputs, line], FORM_WORDS)
        t.answer(r, 1, den, [line], FORM_WORDS)
        t.give(r)
        return r^
    t.run.run[FC_PAIR](2 * line, 4 * line, StepArgs(num, pairs))
    var plain = pairs + 4 * line
    var z = plain + 4 * line
    var p = z + 2 * line
    t.run.run[FC_NORMAL](1, 40 * line, StepArgs(pairs, 1, line, pairs + 2 * line, line, plain, plain + 2 * line, 0))
    t.run.run[FC_ROOTS](2, 1000 * line * line, StepArgs(plain, plain + 2 * line, z, p, p + 2 * line, form_roots_words(line)))
    t.run.run[FC_UNSLOW](1, 8 * line, StepArgs(z, p))
    return _roots_answer(t, z, p, False)


def _zpk_states[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """zpk2ss: tf2ss of zpk2tf's two polynomials (signal/design_words.mojo `zpk2tf_unit`: numpy.poly's, real where the roots
    come in conjugate pairs)."""
    var z = _line(_array(a, q, 0), String("z"))
    var p = _line(_array(a, q, 1), String("p"))
    var nz = _count(z)
    var np = _count(p)
    var made = FORM_HEAD + 2 * nz + 2 * np + 1
    var b = made + 2
    var den = b + 2 * (nz + 1)
    var num = den + 2 * (np + 1)
    var plain = num + 2 * (nz + 1)
    var states = plain + 2 * (np + 1)
    var n = max(np, 1)
    var room = states + 2 * (n * n + 2 * n + 1)
    var t = FormRun[DEVICE](room + 2 * zpk2tf_ws_words(nz, np), max(nz, n * n))
    t.pairs(FORM_HEAD, z)
    t.pairs(FORM_HEAD + 2 * nz, p)
    t.number(made - 1, f[unsafe_offset=3])
    t.run.run[FC_POLYNOMIALS](2, 8 * n * n, StepArgs(FORM_HEAD, nz, np, made, room))
    t.run.run[FC_NORMAL](1, 40 * n, StepArgs(b, 1, nz + 1, den, np + 1, num, plain, 0))
    t.run.run[FC_STATES](1, 10 * n * n, StepArgs(num, 1, plain, states))
    var flags = t.run.take(made, 2)  # whether a polynomial has a complex coefficient
    return _states_answer(t, 1, states, flags[0] != 0 or flags[1] != 0)


def _forms[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == FI_SOS2ZPK:
        var x = _array(a, q, 0)
        if x.rank() != 2 or x.dims[1] != 6:
            raise Error("ValueError: mojolearn.signal.sos2zpk: sos must be shape (n_sections, 6), got "
                + fn_shape_text(x.dims))
        var sections = x.dims[0]
        var z = FORM_HEAD + 6 * sections
        var p = z + 4 * sections
        var gains = p + 4 * sections
        var room = gains + 3 * sections
        var t = FormRun[DEVICE](room + SECTION_ROOM * sections, 1)
        t.numbers(FORM_HEAD, x)
        # the zeros' and the poles' counts, and no refusal of FC_ROOTS, which does not run
        t.run.put(FH_ROOTS, [UInt64(2 * sections), UInt64(2 * sections), UInt64(FS_OK), UInt64(FS_OK)])
        t.run.run[FC_SECTION_ROOTS](sections, 2000 * sections, StepArgs(FORM_HEAD, z, p, gains, room))
        t.run.run[FC_SECTION_GAIN](1, 4 * sections, StepArgs(gains, sections))
        return _roots_answer(t, z, p, False)
    if operation == FI_SS2TF or operation == FI_SS2ZPK:
        return _system_forms[DEVICE](operation, a, q)
    if operation == FI_ZPK2SS:
        return _zpk_states[DEVICE](a, q, f)
    var above = _array(a, q, 0)
    if above.rank() > 2:
        raise Error("ValueError: Numerator polynomial must be rank-1 or rank-2 array.")
    var rows = above.dims[0] if above.rank() == 2 else 1
    var cols = above.dims[above.rank() - 1] if above.rank() > 0 else _count(above)
    var below = _array(a, q, 1)
    if below.rank() > 1:
        raise Error("ValueError: Denominator polynomial must be rank-1 array.")
    var count = _count(below)
    var paired = _is_paired(above) or _is_paired(below)
    var of_roots = operation == FI_TF2ZPK or operation == FI_TF2SOS
    if of_roots and rows != 1:
        raise Error("ValueError: mojolearn.signal: b must be 1-D, got " + String(rows) + " numerators")
    var many = rows * cols
    var given = FORM_HEAD + 2 * many
    var num = given + 2 * count
    var den = num + 2 * many
    var next = den + 2 * count  # what follows the normal form
    var longer = max(max(cols, count), 1)
    var slots = longer + 2  # (zpk2sos pads the roots: signal/design_words.mojo `zpk2sos_slots`)
    var n = longer
    var more = 0
    if of_roots:
        more = 4 * slots + max(2 * form_roots_words(longer), form_sections_words(slots)) + 6 * slots
    elif operation == FI_TF2SS:
        more = 2 * (n * n + n + rows * n + rows)
    var t = FormRun[DEVICE](next + more, max(max(many, count), n * max(n, rows) if operation == FI_TF2SS else 1))
    t.pairs(FORM_HEAD, above)
    t.pairs(given, below)
    t.run.run[FC_NORMAL](1, 40 * (many + count), StepArgs(FORM_HEAD, rows, cols, given, count, num, den, 0))
    if operation == FI_NORMALIZE:
        return _normal_answer(t, rows, num, den, paired)
    if operation == FI_TF2SS:
        t.run.run[FC_STATES](1, 10 * n * (n + rows), StepArgs(num, rows, den, next))
        return _states_answer(t, rows, next, paired)
    var p = next + 2 * slots
    var room = p + 2 * slots
    t.run.run[FC_ROOTS](2, 1000 * longer * longer, StepArgs(num, den, next, p, room, form_roots_words(longer)))
    if operation == FI_TF2ZPK:
        return _roots_answer(t, next, p, paired)
    var analog = q[unsafe_offset=42] != 0
    var pairing = _pairing(q[unsafe_offset=56], analog)
    var sos = next + more - 6 * slots
    t.run.run[FC_SECTIONS](1, 200 * slots * slots, StepArgs(next, p, 0, sos, room, slots, pairing, 1 if analog else 0))
    var head = t.head()
    form_refused(Int(head[FH_STATUS]))
    _roots_refused(head)
    if pairing == ZP_MINIMAL and head[FH_ROOTS + 1] < head[FH_ROOTS]:
        raise Error(_MINIMAL_POLES)
    design_error(Int(head[FH_PAIRING]))
    var r = _fields([String("sos")], [FN_F64])
    t.answer(r, 0, sos, [Int(head[FH_SECTIONS]), 6], FORM_WORDS)
    _bad(r, head)
    t.give(r)
    return r^


def _kind_of(head: List[UInt64]) -> Int:
    """Fields that are float64 when every number of the answer is real, else complex128 (SciPy's rule for real roots)."""
    return FN_F64 if head[FH_REAL] != 0 else FN_C128


def _fractions[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    var tol = dw(f[unsafe_offset=1])
    var how = q[unsafe_offset=55]
    if operation == FI_UNIQUE_ROOTS:
        var x = _line(_array(a, q, 0), String("p"))
        var n = _count(x)
        var values = FORM_HEAD + 2 * n
        var counts = values + 2 * n
        var t = FormRun[DEVICE](counts + 2 * n, n)
        t.pairs(FORM_HEAD, x)
        t.run.run[FC_GROUPS](1, 20 * n * n, StepArgs(FORM_HEAD, n, values, counts, counts + n, how, d0=tol))
        var head = t.head()
        var found: List[Int] = [Int(head[FH_GROUPS])]
        var kind = _kind_of(head)
        var r = _fields([String("unique"), String("multiplicity")], [kind, FN_I64])
        t.answer(r, 0, values, found, FORM_REALS if kind == FN_F64 else FORM_PAIRS)
        t.answer(r, 1, counts, found, FORM_WORDS)
        t.give(r)
        return r^
    var z_form = operation == FI_RESIDUEZ or operation == FI_INVRESZ
    if z_form:
        how += 4  # (signal/form_cells.mojo FC_FRACTIONS, FC_WHOLE)
    var first = _line(_array(a, q, 0), String("b"))
    var second = _line(_array(a, q, 1), String("a"))
    var nb = _count(first)
    var na = _count(second)
    var at_a = FORM_HEAD + 2 * nb
    if operation == FI_RESIDUE or operation == FI_RESIDUEZ:
        var b = at_a + 2 * na
        var den = b + 2 * nb
        var turned = den + 2 * na
        var found = turned + 2 * na
        var residues = found + 2 * na
        var poles = residues + 2 * na
        var part = poles + 2 * na
        var room = part + 2 * nb
        var t = FormRun[DEVICE](room + max(form_fractions_words(nb, na), form_roots_words(na)), max(nb, na))
        t.pairs(FORM_HEAD, first)
        t.pairs(at_a, second)
        t.run.run[FC_TRIM](1, 8 * (nb + na), StepArgs(FORM_HEAD, nb, at_a, na, b, den, 1 if z_form else 0, turned))
        t.run.run[FC_ROOTS](1, 1000 * na * na, StepArgs(0, turned, 0, found, room - form_roots_words(na), form_roots_words(na), 1))
        t.run.run[FC_FRACTIONS](1, 40 * na * (na + nb), StepArgs(b, den, found, residues, poles, part, room, how, d0=tol))
        var head = t.head()
        form_refused(Int(head[FH_STATUS]))
        form_refused(Int(head[FH_ROOTS_STATUS + 1]))
        var kind = _kind_of(head)
        var what = FORM_REALS if kind == FN_F64 else FORM_PAIRS
        var many: List[Int] = [Int(head[FH_ROOTS + 1])]
        var r = _fields([String("r"), String("p"), String("k")], List[Int](length=3, fill=kind))
        t.answer(r, 0, residues, many, what)
        t.answer(r, 1, poles, many, what)
        t.answer(r, 2, part, [Int(head[FH_K])], what)
        t.give(r)
        return r^
    var third = _line(_array(a, q, 2), String("k"))
    var nk = _count(third)
    if na == 0:
        raise Error("ValueError: mojolearn.signal: p holds no pole")
    var at_k = at_a + 2 * na
    var den = at_k + 2 * nk
    var num = den + 2 * (na + 1)
    var room = num + 2 * (na + nk + 1)
    var t = FormRun[DEVICE](room + form_whole_words(na), max(max(nb, na + nk + 1), 1))
    t.pairs(FORM_HEAD, first)
    t.pairs(at_a, second)
    t.pairs(at_k, third)
    t.run.run[FC_WHOLE](1, 10 * na * na * (na + 1), StepArgs(FORM_HEAD, nb, at_a, na, at_k, den, room, how, d0=tol, d1=UInt64(nk)))
    var head = t.head()
    var kind = _kind_of(head)
    var what = FORM_REALS if kind == FN_F64 else FORM_PAIRS
    var r = _fields([String("b"), String("a")], List[Int](length=2, fill=kind))
    t.answer(r, 0, num, [Int(head[FH_COLS])], what)
    t.answer(r, 1, den, [na + 1], what)
    t.give(r)
    return r^


def _initial_state[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """lfiltic."""
    var names: List[String] = [String("b"), String("a"), String("y"), String("x")]
    var given = List[FnArray](capacity=4)
    var places = List[Int](capacity=5)
    places.append(FORM_HEAD)
    for k in range(4):  # small-loop(the four lines)
        given.append(_line(_array(a, q, k), names[k]))
        places.append(places[k] + _count(given[k]))
    var nb = _count(given[0])
    var na = _count(given[1])
    if na < 1:
        raise Error("ValueError: There must be at least one `a` coefficient.")
    var states = max(max(nb, na) - 1, 0)
    var t = FormRun[DEVICE](places[4] + states, 1)
    for k in range(4):  # small-loop(the four lines)
        t.numbers(places[k], given[k])
    if dv(t.run.take(places[1], 1)[0]) == 0.0:
        raise Error("ValueError: First `a` filter coefficient must be non-zero.")
    t.run.run[FC_STATE](states, 4 * states * (states + 1), StepArgs(places[0], nb, places[1], na, places[2], _count(given[2]),
                                                                  places[4], d0=UInt64(_count(given[3]))))
    var r = _fields([String("zi")], [FN_F64])
    t.answer(r, 0, places[4], [states], FORM_WORDS)
    t.give(r)
    return r^


def _run_forms[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """The functions of a filter's arrays, on the library's column."""
    if operation <= FI_LP2BS:
        return _change[DEVICE](operation, a, q, f)
    if operation <= FI_LP2BS_ZPK:
        return _change_zpk[DEVICE](operation, a, q, f)
    if operation <= FI_NORMALIZE:
        return _forms[DEVICE](operation, a, q, f)
    if operation <= FI_UNIQUE_ROOTS:
        return _fractions[DEVICE](operation, a, q, f)
    return _initial_state[DEVICE](a, q)


def _run(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation <= FI_BESSEL:
        return few_on_cpu(_iir(operation, a, q, f))
    if operation == FI_IIRDESIGN:
        return few_on_cpu(_iirdesign(a, q, f))
    if operation <= FI_ELLIPORD:
        return few_on_cpu(_orders(operation, a, q, f))
    if operation <= FI_BESSELAP:
        return few_on_cpu(_prototype(operation, q, f))
    if operation >= FI_KAISERORD and operation <= FI_KAISER_ATTEN:
        return few_on_cpu(_kaiser(operation, q, f))
    if operation >= FI_FIRWIN2 and operation <= FI_REMEZ:
        return _fir(operation, a, q, f)
    comptime if not _DEVICE:
        if on_device(q[unsafe_offset=36] | q[unsafe_offset=37] | q[unsafe_offset=38] | q[unsafe_offset=39]):
            raise Error("RuntimeError: mojolearn.signal filters entry: a device array in the CPU library")
    return _run_forms[_DEVICE](operation, a, q, f)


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
