# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The filter designs of `mojolearn.signal` (lane nf-signal, 2026-12-01): FIR by the window method (`firwin`), IIR
Butterworth and Chebyshev types I and II (`butter`, `cheby1`, `cheby2` through scipy.signal.iirfilter's sequence:
analog prototype, frequency transform, bilinear transform), the conversions to transfer-function (`ba`) and
second-order-section (`sos`) form, and the initial-state tables `lfilter_zi` / `sosfilt_zi`. scipy.signal's names,
parameters and definitions.

ONE BODY (lane gpu-owed-2, 2026-12-02): the arithmetic is signal/design_words.mojo's units over float64 words, run on
the host cores by signal/host/design_host.mojo and on the device by signal/device/design_device.mojo (the public
designs: SIG_OP_DESIGN on the call's column). This file holds the admission (the refusals in scipy's words, the band
edges, the critical frequencies divided by fs / 2) and the float64-list forms the door's filters and the native
suite call (filtfilt's initial states, resample_poly's FIR, the spectral windows), each a call of the host column.
Before, the float64 bodies lived here (host only, made by the door for every device).

PINNED DECISIONS (the family's hazard rows; every tie has one stated rule):
  * zpk2sos pairing ('nearest', scipy's default for digital filters). The next pole is the one closest to the unit
    circle: argmin |1 - |p||, TIE -> the lowest index in the pole list. A zero is paired by
    argsort(|z - p1|), STABLE (TIE -> the lowest index), then the first real / complex / any one as scipy's
    `_nearest_real_complex_idx` asks.
  * _cplxreal: a value is real when |im| <= 100 eps |z|; the conjugate halves are ordered by a STABLE sort on
    (real part, |imaginary part|) (ties keep the input order), as numpy.lexsort.
  * lfilter_zi solves (I - A^T) zi = B by its closed form (sum the rows: zi_0 = sum(B) / sum(a); then
    zi_{i+1} = (a_{i+1} zi_0 + zi_i) - B_i), with no pivot and so no pivot decision; sum(a) == 0 (a pole at z = 1) is
    refused in words, where scipy's solver raises LinAlgError.
  * the Kaiser I0 series stops on a pinned word (core/d64_math.mojo `dbessel_i0`).
"""
from core.d64_words import dw, dv
from signal.sig_math import C64, m64, pow64, PI64
from signal.windows import WinSpec, WIN_EXPONENTIAL, WIN_DPSS, WIN_GIVEN
from signal.spectral_admit import dpss_nw_check
from signal.design_words import (
    DW, FT_BUTTER as _FT_BUTTER, FT_CHEBY1 as _FT_CHEBY1, FT_CHEBY2 as _FT_CHEBY2, BT_LOWPASS as _BT_LOWPASS,
    BT_HIGHPASS as _BT_HIGHPASS, BT_BANDPASS as _BT_BANDPASS, BT_BANDSTOP as _BT_BANDSTOP, IIR_ZPK, DS_OK,
    DS_NO_CONJUGATE, DS_NO_PAIR, DS_POLE_AT_ONE, DS_NO_A, iir_roots, iir_out_words, poly_into, zpk2sos_words, dnorm,
)
from signal.host.design_host import (
    design_window_host, design_firwin_host, design_iir_host, design_lzi_host, design_szi_host,
)

comptime FT_BUTTER = _FT_BUTTER
comptime FT_CHEBY1 = _FT_CHEBY1
comptime FT_CHEBY2 = _FT_CHEBY2

comptime BT_LOWPASS = _BT_LOWPASS
comptime BT_HIGHPASS = _BT_HIGHPASS
comptime BT_BANDPASS = _BT_BANDPASS
comptime BT_BANDSTOP = _BT_BANDSTOP


@always_inline
def _dw_of(values: List[Float64]) -> DW:
    return DW(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def words_dw(mut words: List[UInt64]) -> DW:
    """A host table in the argument form of the design units the kernels run too (signal/design_words.mojo). The caller
    names `words` again after the last read or write through it. The one such conversion of the host's designs."""
    return words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def design_error(status: Int) raises:
    """A design's status word in scipy's words (signal/design_words.mojo DS_*)."""
    if status == DS_NO_CONJUGATE:
        raise Error("ValueError: Array contains complex value with no matching conjugate.")
    if status == DS_NO_PAIR:
        raise Error("RuntimeError: mojolearn.signal: zpk2sos found no zero to pair")
    if status == DS_POLE_AT_ONE:
        raise Error("ValueError: mojolearn.signal.lfilter_zi: the denominator has a root at z = 1 (sum(a) == 0); "
                    + "the steady state does not exist")
    if status == DS_NO_A:
        raise Error("ValueError: There must be at least one nonzero `a` coefficient.")
    if status != DS_OK:
        raise Error("RuntimeError: mojolearn.signal: a design returned status " + String(status))


# ---------------------------------------------------------------- windows


def window_check(spec: WinSpec, length: Int, call_sym: Bool) raises:
    """scipy.signal.windows' refusals for `length` points (the symmetry a name's suffix fixes, else `call_sym`)."""
    var sym = spec.sym_for(call_sym)
    if length < 0:
        raise Error("ValueError: Window length M must be a non-negative integer")
    if spec.code == WIN_EXPONENTIAL and sym and spec.count >= 1 and not spec.center_none:
        raise Error("ValueError: If sym==True, center must be None.")
    if length > 1 and spec.code == WIN_DPSS:
        # scipy.signal.windows.dpss's refusals, its order (after `_len_guards`, before `_extend`; lane new-signal)
        dpss_nw_check(spec.p0, length)


def window_values(spec: WinSpec, length: Int, call_sym: Bool) raises -> List[Float64]:
    """scipy.signal.windows.<name>(length, *params, sym=sym): float64 words (the host column's units). `sym` is the
    symmetry a '_periodic' / '_symmetric' name fixes, else `call_sym` (lane w671: the spectral functions pass
    False, SciPy's get_window(window, nperseg) default)."""
    var sym = spec.sym_for(call_sym)
    window_check(spec, length, sym)
    var out = List[Float64](length=length, fill=Float64(0))
    if length > 0:
        design_window_host(spec.code, dw(spec.p0), dw(spec.p1), spec.count, spec.center_none, length, sym,
                           _dw_of(out))
    return out^


# ---------------------------------------------------------------- firwin


def kaiser_beta(a: Float64) -> Float64:
    """scipy.signal.kaiser_beta."""
    if a > Float64(50):
        return m64(Float64(0.1102), a - Float64(8.7))
    if a > Float64(21):
        return m64(Float64(0.5842), pow64(a - Float64(21), Float64(0.4))) + m64(Float64(0.07886), a - Float64(21))
    return Float64(0)


def kaiser_atten(numtaps: Int, width: Float64) -> Float64:
    """scipy.signal.kaiser_atten: 2.285 (numtaps - 1) pi width + 7.95."""
    return m64(m64(m64(Float64(2.285), Float64(numtaps - 1)), PI64), width) + Float64(7.95)


def firwin_edges(numtaps: Int, cut: List[Float64], pass_zero: Bool) raises -> List[Float64]:
    """scipy.signal.firwin's admission with the cutoffs already divided by the Nyquist frequency (`cut`): the band
    edges in order (0 first when pass_zero, 1 last when the filter passes Nyquist)."""
    if numtaps < 1:
        raise Error("ValueError: numtaps must be a positive integer, got " + String(numtaps))
    var nc = len(cut)
    if nc == 0:
        raise Error("ValueError: At least one cutoff frequency must be given.")
    for i in range(nc):  # driver-loop: over the cutoffs
        if cut[i] <= Float64(0) or cut[i] >= Float64(1):
            raise Error("ValueError: Invalid cutoff frequency: frequencies must be greater than 0 and less than fs/2.")
        if i > 0 and cut[i] <= cut[i - 1]:
            raise Error("ValueError: Invalid cutoff frequencies: the frequencies must be strictly increasing.")
    var pass_nyquist = ((nc & 1) == 1) != pass_zero
    if pass_nyquist and numtaps % 2 == 0:
        raise Error("ValueError: A filter with an even number of coefficients must have zero response at the "
                    + "Nyquist frequency.")
    var edges = List[Float64]()
    if pass_zero:
        edges.append(Float64(0))
    for i in range(nc):  # driver-loop: over the cutoffs
        edges.append(cut[i])
    if pass_nyquist:
        edges.append(Float64(1))
    return edges^


def firwin_design(numtaps: Int, cut: List[Float64], var spec: WinSpec, pass_zero: Bool, scale: Bool) raises -> List[Float64]:
    """scipy.signal.firwin (the host column's units): the band sums in band order times the symmetric window (the
    periodic one for a '_periodic' name),
    scaled to unity gain at the first band's reference frequency when `scale`."""
    var edges = firwin_edges(numtaps, cut, pass_zero)
    var sym = spec.sym_for(True)  # SciPy's fftbins=False, unless the name says '_periodic' (lane w671)
    window_check(spec, numtaps, sym)
    var h = List[Float64](length=numtaps, fill=Float64(0))
    design_firwin_host(numtaps, _dw_of(edges), len(edges), spec.code, dw(spec.p0), dw(spec.p1), spec.count,
                       spec.center_none, scale, _dw_of(h), sym)
    _ = len(edges)
    return h^


def firwin_of_window(cut: List[Float64], window: List[Float64], pass_zero: Bool, scale: Bool) raises -> List[Float64]:
    """`firwin_design` of a window given by its points, as many as the taps: a window that takes a table (lane w1091;
    signal/table_windows.mojo makes them). They follow the band's edges, the form of the column's own firwin program."""
    var numtaps = len(window)
    var edges = firwin_edges(numtaps, cut, pass_zero)
    var ne = len(edges)
    edges.extend(window.copy())
    var h = List[Float64](length=numtaps, fill=Float64(0))
    design_firwin_host(numtaps, _dw_of(edges), ne, WIN_GIVEN, 0, 0, 0, False, scale, _dw_of(h), True)
    _ = len(edges)
    return h^


# ---------------------------------------------------------------- zpk


struct Zpk(Movable):
    """Zeros, poles and gain of a design (complex float64)."""

    var z: List[C64]
    var p: List[C64]
    var k: Float64

    def __init__(out self):
        self.z = List[C64]()
        self.p = List[C64]()
        self.k = Float64(1)


def iir_check(order: Int, wn_in: List[Float64], rp: Float64, rs: Float64, btype: Int, analog: Bool, ftype: Int,
              fs: Float64, has_fs: Bool) raises -> List[Float64]:
    """scipy.signal.iirfilter's admission: the critical frequencies (divided by fs / 2 when fs is given), checked in
    scipy's order and words."""
    if order < 1:
        raise Error("ValueError: mojolearn.signal: the filter order N must be a positive integer, got " + String(order))
    var wn = wn_in.copy()
    if has_fs:
        if analog:
            raise Error("ValueError: fs cannot be specified for an analog filter")
        for i in range(len(wn)):  # driver-loop: over the critical frequencies
            wn[i] = wn[i] / (fs * Float64(0.5))
    for i in range(len(wn)):  # driver-loop: over the critical frequencies
        if not (wn[i] > Float64(0)):
            raise Error("ValueError: filter critical frequencies must be greater than 0")
    if len(wn) > 1 and not (wn[0] < wn[1]):
        raise Error("ValueError: Wn[0] must be less than Wn[1]")
    if ftype == FT_CHEBY1 and rp < Float64(0):
        raise Error("ValueError: passband ripple (rp) must be positive")
    if ftype == FT_CHEBY2 and rs < Float64(0):
        raise Error("ValueError: stopband attenuation (rs) must be positive")
    if not analog:
        for i in range(len(wn)):  # driver-loop: over the critical frequencies
            if wn[i] >= Float64(1):
                if has_fs:
                    raise Error("ValueError: Digital filter critical frequencies must be 0 < Wn < fs/2 (fs="
                                + String(fs) + " -> fs/2=" + String(fs * Float64(0.5)) + ")")
                raise Error("ValueError: Digital filter critical frequencies must be 0 < Wn < 1")
    if btype == BT_LOWPASS or btype == BT_HIGHPASS:
        if len(wn) != 1:
            raise Error("ValueError: Must specify a single critical frequency Wn for lowpass or highpass filter")
    elif len(wn) != 2:
        raise Error("ValueError: Wn must specify start and stop frequencies for bandpass or bandstop filter")
    return wn^


def iir_design(order: Int, wn_in: List[Float64], rp: Float64, rs: Float64, btype: Int, analog: Bool, ftype: Int,
               fs: Float64, has_fs: Bool) raises -> Zpk:
    """scipy.signal.iirfilter for ftype butter / cheby1 / cheby2: the zeros, poles and gain (the host column's
    `iir_unit`)."""
    var wn = iir_check(order, wn_in, rp, rs, btype, analog, ftype, fs, has_fs)
    var words = List[UInt64](length=iir_out_words(order, IIR_ZPK), fill=0)
    design_iir_host(order, dw(wn[0]), dw(wn[len(wn) - 1]), len(wn), dw(rp), dw(rs), btype, analog, ftype, IIR_ZPK,
                    words_dw(words))
    design_error(Int(words[0]))
    var nz = Int(words[1])
    var np = Int(words[2])
    var out = Zpk()
    out.k = dv(words[3])
    for i in range(nz):  # driver-loop: over the zeros
        out.z.append(C64(dv(words[4 + 2 * i]), dv(words[5 + 2 * i])))
    for i in range(np):  # driver-loop: over the poles
        out.p.append(C64(dv(words[4 + 2 * nz + 2 * i]), dv(words[5 + 2 * nz + 2 * i])))
    return out^


# ---------------------------------------------------------------- ba and sos


def _root_words(v: List[C64], length: Int) -> List[UInt64]:
    """The roots as (re, im) words in a table of `length` complex slots."""
    var w = List[UInt64](length=2 * max(length, 1), fill=0)
    for i in range(len(v)):  # driver-loop: over the roots
        w[2 * i] = dw(v[i].re)
        w[2 * i + 1] = dw(v[i].im)
    return w^


def _poly(roots: List[C64], k: Float64, scaled: Bool) -> List[Float64]:
    var n = len(roots)
    var rw = _root_words(roots, n)
    var table = List[UInt64](length=2 * (n + 1), fill=0)
    var out = List[Float64](length=n + 1, fill=Float64(0))
    poly_into(words_dw(rw), n, words_dw(table), _dw_of(out), dw(k), scaled)
    _ = len(rw)
    _ = len(table)
    return out^


def zpk2tf_b(f: Zpk) -> List[Float64]:
    """b = k poly(z) (signal/design_words.mojo `poly_into`)."""
    return _poly(f.z, f.k, True)


def zpk2tf_a(f: Zpk) -> List[Float64]:
    return _poly(f.p, Float64(1), False)


def zpk2sos(f: Zpk) raises -> List[Float64]:
    """scipy.signal.zpk2sos(z, p, k, pairing='nearest') of a digital design: n_sections x 6 words, row-major
    (signal/design_words.mojo `zpk2sos_words`)."""
    var r = max(len(f.z), len(f.p)) + 2
    var z = _root_words(f.z, r)
    var p = _root_words(f.p, r)
    var sos = List[Float64](length=6 * r, fill=Float64(0))
    var ws = List[UInt64](length=8 * r + 2 * (r + 1) + 16, fill=0)
    var nsec = 0
    var st = zpk2sos_words(words_dw(z), len(f.z), words_dw(p), len(f.p), dw(f.k), _dw_of(sos), r, words_dw(ws), nsec)
    _ = len(z)
    _ = len(p)
    _ = len(ws)
    design_error(st)
    var out = List[Float64](capacity=6 * nsec)
    for i in range(6 * nsec):  # driver-loop: over the table's words
        out.append(sos[i])
    return out^


# ---------------------------------------------------------------- lfilter_zi, sosfilt_zi


def normalize_ba(b_in: List[Float64], a_in: List[Float64], mut b: List[Float64], mut a: List[Float64]) raises:
    """scipy's preparation: leading zeros of `a` stripped, both divided by a[0] when it is not 1 (signal/
    design_words.mojo `dnorm`, the designs' rule), both padded with zeros to max(len(a), len(b))."""
    var start = 0
    while start < len(a_in) - 1 and a_in[start] == Float64(0):  # driver-loop: over a's leading zeros
        start += 1
    if len(a_in) == 0 or a_in[start] == Float64(0):
        raise Error("ValueError: There must be at least one nonzero `a` coefficient.")
    var a0 = dw(a_in[start])
    a = List[Float64]()
    b = List[Float64]()
    for i in range(start, len(a_in)):  # driver-loop: over the coefficients
        a.append(dv(dnorm(dw(a_in[i]), a0)))
    for i in range(len(b_in)):  # driver-loop: over the coefficients
        b.append(dv(dnorm(dw(b_in[i]), a0)))
    while len(a) < len(b):  # driver-loop: pad
        a.append(Float64(0))
    while len(b) < len(a):  # driver-loop: pad
        b.append(Float64(0))


def lfilter_zi_states(b: List[Float64], a: List[Float64]) raises -> Int:
    """L = max(len(a) less its leading zeros, len(b)) - 1, the states lfilter_zi returns; a without a nonzero
    coefficient is refused."""
    var start = 0
    while start < len(a) - 1 and a[start] == Float64(0):  # driver-loop: over a's leading zeros
        start += 1
    if len(a) == 0 or a[start] == Float64(0):
        raise Error("ValueError: There must be at least one nonzero `a` coefficient.")
    return max(len(a) - start, len(b)) - 1


def lfilter_zi_design(b_in: List[Float64], a_in: List[Float64]) raises -> List[Float64]:
    """scipy.signal.lfilter_zi by the closed form in the module note (the host column's `lzi_unit`): L words."""
    var big_l = lfilter_zi_states(b_in, a_in)
    var x = List[Float64](capacity=len(b_in) + len(a_in))
    for i in range(len(b_in)):  # driver-loop: over b
        x.append(b_in[i])
    for i in range(len(a_in)):  # driver-loop: over a
        x.append(a_in[i])
    var out = List[Float64](length=max(big_l, 1), fill=Float64(0))
    var xp = _dw_of(x)
    design_error(design_lzi_host(xp, len(b_in), xp.unsafe_offset(len(b_in)), len(a_in), _dw_of(out)))
    _ = len(x)
    var zi = List[Float64](capacity=big_l)
    for i in range(big_l):  # driver-loop: over the states
        zi.append(out[i])
    return zi^


def sosfilt_zi_design(sos: List[Float64], n_sections: Int) raises -> List[Float64]:
    """scipy.signal.sosfilt_zi (the host column's units): n_sections x 2 words; section s is scale_s
    lfilter_zi(b_s, a_s) with scale_s = prod_{r < s} sum(b_r) / sum(a_r)."""
    var out = List[Float64](length=2 * n_sections, fill=Float64(0))
    if n_sections > 0:
        design_error(design_szi_host(_dw_of(sos), n_sections, _dw_of(out)))
    return out^
