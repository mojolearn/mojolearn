# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW OF A SPECTRAL CALL, MADE WHERE THE SEGMENTS ARE (lane w778, 2026-12-23). welch, periodogram, csd, stft,
spectrogram and istft hand RUN a request instead of a table made on the host: the window's code and parameters (or the
caller's float64 words), the sampling rate and which scale the call wants. The column makes the points, their two sums,
the scale and, for istft, the overlap-add norm: the host column over its cores (signal/host/window_host.mojo), the
device by kernels (signal/device/window_device.mojo). Before, the points, the sums and the norm (nseg terms at each
output position) were loops of the host whatever the device; a periodogram's window is as long as its signal.

THE REQUEST (WQ_WORDS Int64 words; its address is the program's word 16 for the segment forms, word 22 for istft; the
program's word 3 is the caller's window, float64 words, or 0 for a window by its code):
  0 the window's code (signal/windows.mojo)   1 its parameter count   2 1: exponential's center given as None
  3 1: the symmetric window   4, 5 the parameters' float64 bits   6 the scale (WS_*)   7 the sampling rate's bits
  8 istft: the address of one Int64, set to 1 when a position fails SciPy's NOLA test

THE SUMS. sum(w) and sum(w^2) are folded in runs of WSUM_RUN points, ascending, then the runs' sums in runs, until one
pair is left: the same tree on every column, each level parallel. Up to WSUM_RUN points it is the ascending sum.

Nothing here allocates, launches or keeps state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, ddiv, dgt, dmul, dsqrt, dto_f32, dw
from signal.design_words import DW

comptime WQ_WORDS = 9
comptime WQ_CODE = 0
comptime WQ_COUNT = 1
comptime WQ_CENTER_NONE = 2
comptime WQ_SYM = 3
comptime WQ_P0 = 4
comptime WQ_P1 = 5
comptime WQ_SCALE = 6
comptime WQ_FS = 7
comptime WQ_NOLA = 8

#: 1 / (fs sum w^2): welch, periodogram, csd, spectrogram, scaling='density'
comptime WS_DENSITY = 0
#: 1 / (sum w)^2: the same, scaling='spectrum'
comptime WS_SPECTRUM = 1
#: stft: 1 / sqrt(fs sum w^2) for 'psd', 1 / sum w for 'spectrum'
comptime WS_STFT_PSD = 2
comptime WS_STFT_SPECTRUM = 3
#: istft, which multiplies the window: sqrt(fs sum w^2) and sum w
comptime WS_ISTFT_PSD = 4
comptime WS_ISTFT_SPECTRUM = 5

#: the points (or pairs) of one run of the sums
comptime WSUM_RUN = 256
#: SciPy's threshold of the overlap-add norm
comptime _NOLA_FLOOR = dw(Float64(1e-10))


@always_inline
def wsum_runs(n: Int) -> Int:
    return max((n + WSUM_RUN - 1) // WSUM_RUN, 1)


def wsum_words(n: Int) -> Int:
    """The words of every level's pairs, one level after the other; the last pair holds the two sums."""
    var runs = wsum_runs(n)
    var words = 2 * runs
    while runs > 1:  # the levels of the tree
        runs = wsum_runs(runs)
        words += 2 * runs
    return words


@always_inline
def wsum_unit[POINTS: Bool](r: Int, n: Int, src: DW, dst: DW):
    """Run r of n: of the window's points (POINTS: sum w and sum w^2), or of the pairs of the level below."""
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(r * WSUM_RUN, min((r + 1) * WSUM_RUN, n)):  # the run, ascending
        comptime if POINTS:
            var w = src[i]
            s1 = dadd(s1, w)
            s2 = dadd(s2, dmul(w, w))
        else:
            s1 = dadd(s1, src[2 * i])
            s2 = dadd(s2, src[2 * i + 1])
    dst[2 * r] = s1
    dst[2 * r + 1] = s2


@always_inline
def window_scale(form: Int, s1: D64, s2: D64, fs: D64) -> D64:
    """The scale of WS_* from the two sums."""
    if form == WS_DENSITY:
        return ddiv(D64_ONE, dmul(fs, s2))
    if form == WS_SPECTRUM:
        return ddiv(D64_ONE, dmul(s1, s1))
    if form == WS_STFT_PSD:
        return ddiv(D64_ONE, dsqrt(dmul(fs, s2)))
    if form == WS_STFT_SPECTRUM:
        return ddiv(D64_ONE, s1)
    if form == WS_ISTFT_PSD:
        return dsqrt(dmul(fs, s2))
    return s1


@always_inline
def window_word(w: D64) -> Float32:
    """A float64 word as the kernels read it: rounded once."""
    return dto_f32(dcanon(w))


@always_inline
def istft_norm(j: Int, win: DW, nperseg: Int, nseg: Int, step: Int, crop: Int) -> D64:
    """The summed squared window at output position j, the segments that cover it ascending; 0 where SciPy's NOLA test
    fails (at most 1e-10), and the caller stores 1 there."""
    var p = j + crop
    var first = max((p - nperseg + step) // step, 0)
    var last = min(p // step, nseg - 1)
    var sum = D64_ZERO
    for s in range(first, last + 1):  # the segments that cover p
        var w = win[p - s * step]
        sum = dadd(sum, dmul(w, w))
    return sum if dgt(sum, _NOLA_FLOOR) else D64_ZERO
