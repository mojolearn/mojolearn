# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal door's typed decisions (lane oracle-G4, 2026-12-04): the lengths, pads, scales and tables the door
used to form inline from the admitted words, moved here so that the door (bindings/signal_door.mojo) and the
reference check (checks/native_tests/oracle_signal.mojo) make them through ONE function each. Every function takes
typed values only (no Python object): the door's UNPACK reads the arguments, these decide, the program words carry
the result to RUN. The arithmetic is the door's, unchanged and in the same order (bits unchanged), called once per
public call exactly where the door formed it inline (no added cost); the one change is istft's nfft default (a
bug fix, `sig_istft_lengths`).

    sig_output_len       scipy.signal._upfirdn._output_len
    sig_pad_edge         scipy's _validate_pad (filtfilt / sosfiltfilt): the extension length, its refusals
    sig_sos_ntaps        sosfiltfilt's default ntaps (scipy: 2 n_sections + 1 - min(#b2 == 0, #a2 == 0))
    sig_resample_plan    resample_poly's sequence: gcd reduction, the FIR, its leading zeros, the dropped outputs
    sig_seg_nperseg      welch / csd / stft / spectrogram's nperseg for a window given by name
    sig_seg_finish       their noverlap and nfft defaults and refusals
    sig_stft_geometry    stft's boundary extension, padded length and segment count
    sig_istft_lengths    istft's nperseg / nfft / noverlap defaults and refusals (nfft's default fixed here)
    sig_istft_n_out      istft's output length after the boundary crop
The scales and istft's tables are signal/window_units.mojo's, on the call's column (lane w778).

Moved here by lane FW-FN1 (wave 6, 2026-12-04), unchanged, from the door's inline loops (bindings/signal_door.mojo
`_freq_array`, `_times`, istft's time axis, firwin's cutoffs over fs / 2, cwt's per-scale taps / gain / frequency):

    sig_freq_values      numpy's rfftfreq / fftfreq of nfft points at spacing 1 / fs (the returned f)
    sig_segment_times    scipy's segment times (first + s step) / fs - shift (the returned t)
    sig_sample_times     istft's time axis, arange(n) / fs
    sig_firwin_cut       firwin's cutoffs over the Nyquist frequency fs / 2
    sig_cwt_plan         cwt's taps per scale (refused in scale order), the float32 gain -sqrt(scale), the frequencies
"""
from signal.sig_math import m64, sqrt64
from signal.sig_body import PAD_NONE
from signal.windows import WinSpec
from signal.design import firwin_design
from signal.wavelets import CwtTables, cwt_taps


def sig_output_len(len_h: Int, in_len: Int, up: Int, down: Int) -> Int:
    """scipy.signal._upfirdn._output_len: ceil(((in_len - 1) up + len_h) / down) in integers. Lane oracle-3,
    2026-12-05: was the length of the filter padded to a multiple of `up` (SciPy before 1.4), one or more outputs
    too many when len_h is not a multiple of up (upfirdn([1], x, 3) gave 3 len(x) words, SciPy 3 len(x) - 2)."""
    return ((in_len - 1) * up + len_h - 1) // down + 1


def sig_pad_edge(padtype: Int, has_padlen: Bool, padlen: Int, ntaps: Int, n: Int, fname: String) raises -> Int:
    """scipy's _validate_pad: no padding for padtype None, else padlen (default 3 ntaps), below the length."""
    if padtype == PAD_NONE:
        return 0
    var edge = 3 * ntaps
    if has_padlen:
        edge = padlen
        if edge < 0:
            raise Error("ValueError: mojolearn.signal." + fname + ": padlen must be non-negative, got " + String(edge))
    if n <= edge:
        raise Error("ValueError: The length of the input vector x must be greater than padlen, which is "
                    + String(edge) + ".")
    return edge


def sig_sos_ntaps(sos: List[Float64], nsec: Int) -> Int:
    """sosfiltfilt's ntaps: 2 n_sections + 1 - min(#sos[:, 2] == 0, #sos[:, 5] == 0)."""
    var zb = 0
    var za = 0
    for s in range(nsec):  # driver-loop: over the sections
        if sos[6 * s + 2] == Float64(0):
            zb += 1
        if sos[6 * s + 5] == Float64(0):
            za += 1
    return 2 * nsec + 1 - min(zb, za)


def sig_gcd(a: Int, b: Int) -> Int:
    var x = a
    var y = b
    while y != 0:  # driver-loop: Euclid's steps
        var t = x % y
        x = y
        y = t
    return x


struct SigResample(Movable):
    """resample_poly's plan: the reduced rates, the output length, the FIR (times up) and its offsets."""

    var up: Int
    var down: Int
    var n_out: Int
    var pre: Int
    var r: Int
    var h: List[Float64]

    def __init__(out self):
        self.up = 1
        self.down = 1
        self.n_out = 0
        self.pre = 0
        self.r = 0
        self.h = List[Float64]()


def sig_resample_identity(up: Int, down: Int) -> Bool:
    """True when up / down reduce to 1 / 1 (scipy returns a copy before reading the window)."""
    var g = sig_gcd(up, down)
    return up // g == 1 and down // g == 1


def sig_resample_plan(up_in: Int, down_in: Int, n_in: Int, given_fir: Bool, fir: List[Float64], spec: WinSpec,
                      fname: String) raises -> SigResample:
    """scipy's sequence: up and down reduced by their gcd; the FIR h = up firwin(2 half_len + 1, 1 / max(up, down),
    window) with half_len = 10 max(up, down) (or the given coefficients `fir`, half_len = (len - 1) // 2); n_pre_pad
    = down - half_len mod down leading zero taps; the first (half_len + n_pre_pad) // down outputs dropped;
    ceil(n up / down) outputs kept. `spec` is read only when the window is not the FIR itself and the rates do not
    reduce to 1 / 1; `fir` only when `given_fir`."""
    if up_in < 1 or down_in < 1:
        raise Error("ValueError: up and down must be >= 1")
    var p = SigResample()
    var g = sig_gcd(up_in, down_in)
    p.up = up_in // g
    p.down = down_in // g
    var n_out = n_in * p.up
    p.n_out = n_out // p.down + (1 if n_out % p.down != 0 else 0)
    var half_len: Int
    if p.up == 1 and p.down == 1:
        # scipy returns a copy of x: the one-tap filter [1] (a flushed copy)
        p.h.append(Float64(1))
        half_len = 0
    elif given_fir:
        # the FIR coefficients themselves (scipy: a list or an array)
        if len(fir) == 0:
            raise Error("ValueError: mojolearn.signal." + fname + ": window must not be empty")
        half_len = (len(fir) - 1) // 2
        for i in range(len(fir)):  # driver-loop: over the taps
            p.h.append(fir[i] * Float64(p.up))
    else:
        var max_rate = max(p.up, p.down)
        half_len = 10 * max_rate
        var cut = List[Float64]()
        cut.append(Float64(1) / Float64(max_rate))
        p.h = firwin_design(2 * half_len + 1, cut, spec, True, True)
        for i in range(len(p.h)):  # driver-loop: over the taps
            p.h[i] = p.h[i] * Float64(p.up)
    if not (p.up == 1 and p.down == 1):
        p.pre = p.down - half_len % p.down
        p.r = (half_len + p.pre) // p.down
    return p^


@fieldwise_init
struct SigSeg(ImplicitlyCopyable, Movable):
    """welch / csd / stft / spectrogram / istft segment lengths."""

    var nperseg: Int
    var noverlap: Int
    var nfft: Int


def sig_seg_nperseg(has_nperseg: Bool, nperseg: Int, n: Int) raises -> Int:
    """nperseg for a window given by name: the given one (default 256), at most the signal's length."""
    var out = 256 if not has_nperseg else nperseg
    if out < 1:
        raise Error("ValueError: nperseg must be a positive integer")
    if out > n:
        out = n
    return out


def sig_seg_finish(nperseg: Int, has_noverlap: Bool, noverlap: Int, has_nfft: Bool, nfft: Int, overlap_div: Int,
                   fname: String) raises -> SigSeg:
    """noverlap (default nperseg // overlap_div: 2 for welch, csd and stft, 8 for spectrogram) and nfft (default
    nperseg), with scipy's refusals."""
    var ov = nperseg // overlap_div if not has_noverlap else noverlap
    if ov >= nperseg:
        raise Error("ValueError: noverlap must be less than nperseg.")
    if ov < 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": noverlap must be non-negative")
    var nf = nperseg if not has_nfft else nfft
    if nf < nperseg:
        raise Error("ValueError: nfft must be greater than or equal to nperseg.")
    return SigSeg(nperseg, ov, nf)


@fieldwise_init
struct SigStft(ImplicitlyCopyable, Movable):
    """stft's geometry: the extension per side, the extended and padded length, the segment count."""

    var edge: Int
    var n_tot: Int
    var nseg: Int


def sig_stft_geometry(n: Int, nperseg: Int, noverlap: Int, padtype: Int, padded: Bool) -> SigStft:
    """scipy's stft: nperseg // 2 samples of extension per side unless boundary is None, then zeros up to a whole
    number of steps when padded."""
    var step = nperseg - noverlap
    var edge = nperseg // 2 if padtype != PAD_NONE else 0
    var n_tot = n + 2 * edge
    if padded:
        var r = (nperseg - n_tot) % step
        if r < 0:
            r += step
        n_tot += r % nperseg
    return SigStft(edge, n_tot, (n_tot - noverlap) // step)


def sig_istft_lengths(nfreq: Int, has_nperseg: Bool, nperseg: Int, has_nfft: Bool, nfft: Int, has_noverlap: Bool,
                      noverlap: Int, onesided: Bool = True) raises -> SigSeg:
    """istft's nperseg (default n_default = 2 (nfreq - 1), or nfreq for a two-sided input: lane w671, SciPy's
    `input_onesided=False`), nfft and noverlap (default nperseg // 2), with scipy's refusals, in the door's order.
    nfft's default is scipy's: for a one-sided input nperseg when nperseg is n_default + 1 (an odd segment, no FFT
    padding), else n_default, the FFT length the STFT was made with (scipy/signal/_spectral_py.py istft :1816-1839).
    BUG FIXED (lane oracle-G4, 2026-12-04, found reading scipy.signal.istft against the door): the default was
    nperseg, so an STFT made with nfft > nperseg (zero-padded segments) was inverted with the wrong irfft length
    unless nfft was passed again; checks/oracle_fixtures/signal/istft.oracle case `nfft_default_from_bins`."""
    var n_default = 2 * (nfreq - 1) if onesided else nfreq
    var np = n_default if not has_nperseg else nperseg
    if np < 1:
        raise Error("ValueError: nperseg must be a positive integer")
    var nf = (np if (onesided and np == n_default + 1) else n_default) if not has_nfft else nfft
    if nf < np:
        raise Error("ValueError: nfft must be greater than or equal to nperseg.")
    var ov = np // 2 if not has_noverlap else noverlap
    if ov >= np or ov < 0:
        raise Error("ValueError: noverlap must be less than nperseg.")
    return SigSeg(np, ov, nf)


def sig_istft_n_out(nperseg: Int, nseg: Int, step: Int, crop: Int) raises -> Int:
    """istft's output length: the segments' span less `crop` samples at each end (nperseg // 2 with `boundary`). The
    factors, the overlap-add norm and SciPy's NOLA test are made on the call's column (signal/window_units.mojo)."""
    var n_out = nperseg + (nseg - 1) * step - 2 * crop
    if n_out < 1:
        raise Error("ValueError: mojolearn.signal.istft: the inverse is empty after the boundary crop")
    return n_out


def sig_freq_values(nfft: Int, keep: Int, onesided: Bool, fs: Float64) -> List[Float64]:
    """numpy's rfftfreq (one-sided) or fftfreq (two-sided) of nfft points at spacing 1 / fs: k val with
    val = 1 / (nfft (1 / fs)), float64 (moved unchanged from the door's `_freq_array`)."""
    var freqs = List[Float64]()
    var val = Float64(1) / (Float64(nfft) * (Float64(1) / fs))
    var positive = (nfft - 1) // 2 + 1
    for k in range(keep):  # driver-loop: over the kept frequencies
        var j = k if (onesided or k < positive) else k - nfft
        freqs.append(m64(Float64(j), val))
    return freqs^


def sig_segment_times(count: Int, first: Float64, step: Int, shift: Float64, fs: Float64) -> List[Float64]:
    """scipy's segment times: (first + s step) / fs - shift, s = 0 .. count - 1, float64 (moved unchanged from the
    door's `_times`)."""
    var t = List[Float64]()
    for s in range(count):  # driver-loop: over the segments
        t.append((first + Float64(s * step)) / fs - shift)
    return t^


def sig_sample_times(count: Int, fs: Float64) -> List[Float64]:
    """istft's time axis: arange(count) / fs, float64 (moved unchanged from the door's istft)."""
    var tv = List[Float64]()
    for i in range(count):  # driver-loop: scipy's time axis, arange(x.shape[0]) / fs
        tv.append(Float64(i) / fs)
    return tv^


def sig_firwin_cut(cutoff: List[Float64], fs: Float64) -> List[Float64]:
    """firwin's cutoffs over the Nyquist frequency 0.5 fs (moved unchanged from the door's firwin)."""
    var nyq = Float64(0.5) * fs
    var cut = List[Float64]()
    for i in range(len(cutoff)):  # driver-loop: over the cutoffs
        cut.append(cutoff[i] / nyq)
    return cut^


struct SigCwt(Movable):
    """cwt's per-scale words: the taps (float64, rounded once to float32 by the door), the float32 gain
    -sqrt(scale) of each program, the returned frequencies central / scale / sampling_period."""

    var taps: List[List[Float64]]
    var gain: List[Float32]
    var freqs: List[Float64]

    def __init__(out self):
        self.taps = List[List[Float64]]()
        self.gain = List[Float32]()
        self.freqs = List[Float64]()


def sig_cwt_plan(tables: CwtTables, scales: List[Float64], period: Float64) raises -> SigCwt:
    """cwt's plan (moved unchanged from the door's two loops over the scales): every scale's taps first, refused in
    scale order when fewer than two (pywt's words), then per scale its gain and frequency."""
    var p = SigCwt()
    for si in range(len(scales)):  # driver-loop: over the scales
        var taps = cwt_taps(tables, scales[si])
        if len(taps) < 2:
            raise Error("ValueError: Selected scale of " + String(scales[si]) + " too small.")
        p.taps.append(taps^)
    for si in range(len(scales)):  # driver-loop: over the scales
        p.gain.append(Float32(-sqrt64(scales[si])))
        p.freqs.append(tables.central / scales[si] / period)
    return p^
