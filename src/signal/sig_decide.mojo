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
The scales, istft's tables and the answers' f and t are signal/window_units.mojo's, on the call's column (lanes w778, w783).

Moved here by lane FW-FN1 (wave 6, 2026-12-04), unchanged, from the door's inline loops (bindings/signal_door.mojo:
firwin's cutoffs over fs / 2, cwt's per-scale taps / gain / frequency):

    sig_firwin_cut       firwin's cutoffs over the Nyquist frequency fs / 2
    sig_cwt_plan         cwt's taps per scale (refused in scale order), the float32 gain -sqrt(scale), the frequencies
"""
from signal.sig_math import sqrt64
from core.signal_lengths import (  # moved there whole (lane w917a); imported back for this module's importers
    SigSeg, SigStft, sig_gcd, sig_istft_lengths, sig_output_len, sig_pad_edge, sig_resample_cut, sig_resample_identity,
    sig_seg_finish, sig_seg_nperseg, sig_stft_geometry,
)
from signal.wavelets import CwtTables, cwt_taps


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


def sig_resample_plan(up_in: Int, down_in: Int, n_in: Int, fir: List[Float64], fname: String) raises -> SigResample:
    """scipy's sequence: up and down reduced by their gcd; the FIR h = up fir, half_len = (len - 1) // 2 (`fir` the
    caller's, or firwin(20 r + 1, 1 / r, window), r = max(up, down), made on the column by the entry); n_pre_pad
    = down - half_len mod down leading zero taps; the first (half_len + n_pre_pad) // down outputs dropped;
    ceil(n up / down) outputs kept. `fir` is not read when the rates reduce to 1 / 1."""
    if up_in < 1 or down_in < 1:
        raise Error("ValueError: up and down must be >= 1")
    var p = SigResample()
    var cut = sig_resample_cut(up_in, down_in, n_in, len(fir))
    p.up = cut.up
    p.down = cut.down
    p.n_out = cut.n_out
    p.pre = cut.pre
    p.r = cut.r
    if p.up == 1 and p.down == 1:
        # scipy returns a copy of x: the one-tap filter [1] (a flushed copy)
        p.h.append(Float64(1))
        return p^
    if len(fir) == 0:
        raise Error("ValueError: mojolearn.signal." + fname + ": window must not be empty")
    # the table of coefficients the program takes, packed once as every filter's is
    for i in range(len(fir)):  # driver-loop: over the taps
        p.h.append(fir[i] * Float64(p.up))
    return p^


def sig_istft_n_out(nperseg: Int, nseg: Int, step: Int, crop: Int) raises -> Int:
    """istft's output length: the segments' span less `crop` samples at each end (nperseg // 2 with `boundary`). The
    factors, the overlap-add norm and SciPy's NOLA test are made on the call's column (signal/window_units.mojo)."""
    var n_out = nperseg + (nseg - 1) * step - 2 * crop
    if n_out < 1:
        raise Error("ValueError: mojolearn.signal.istft: the inverse is empty after the boundary crop")
    return n_out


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


def sig_cwt_plan(tables: CwtTables, central: Float64, scales: List[Float64], period: Float64) raises -> SigCwt:
    """cwt's plan (moved unchanged from the door's two loops over the scales): every scale's taps first, refused in
    scale order when fewer than two (pywt's words), then per scale its gain and frequency. `central`: the wavelet's central
    frequency (signal/dft64.mojo `wavelet_central`)."""
    var p = SigCwt()
    for si in range(len(scales)):  # driver-loop: over the scales
        var taps = cwt_taps(tables, scales[si])
        if len(taps) < 2:
            raise Error("ValueError: Selected scale of " + String(scales[si]) + " too small.")
        p.taps.append(taps^)
    for si in range(len(scales)):  # driver-loop: over the scales
        p.gain.append(Float32(-sqrt64(scales[si])))
        p.freqs.append(central / scales[si] / period)
    return p^
