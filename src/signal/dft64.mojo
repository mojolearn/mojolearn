# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FLOAT64 TRANSFORM OF THE FILTER DESIGNS, and the two designs made of it, scipy.signal.minimum_phase and firwin2's
taps (SciPy 1.18.1, _fir_filter_design.py; lanes w752b and w783; on the call's column by lane w793, 2026-12-23). The FFT
family's transform is float32; minimum_phase takes the logarithm of a filter's response in its stop band, down to 1e-7 of
its least value, which only float64 holds, and a design's answer is float64.

`Dft64`: a power of two by radix-2 stages (Stockham's order), their angles the family's twiddle rule (dcos_sin), a table made
once a call; another length by Bluestein's convolution over them, its filter transformed once a call. The steps are
signal/design_cells.mojo's, run by signal/design_run.mojo: every column makes the same words. The numbers are a filter's own
and never a signal's. No state."""
from core.d64_words import D64_HALF, D64_ONE, dw, dv
from signal.design_cells import (
    DC_CAUSAL, DC_CHIRP_FILTER, DC_CHIRP_IN, DC_CHIRP_OUT, DC_COPY, DC_EXP, DC_LIFT, DC_LOAD, DC_LOG, DC_MESH, DC_PRODUCT,
    DC_REAL, DC_SIZE, DC_SPECTRUM, DC_STAGE, DC_TAPS, DC_WAVE, StepArgs,
)
from signal.design_run import DesignRun
from signal.design_steps import DQ_LEAST, DQ_RIPPLES, design_fold_words
from signal.samples_run import samples_words
from signal.sig_math import m64
from signal.system_cells import SC_UNEVEN


struct Dft64(ImplicitlyCopyable, Movable):
    """The places of a transform of n complex values among a design's words: the wave, Bluestein's filter (none for a power of
    two) and two arrays, p and q, that the stages write in turns."""
    var n: Int
    var top: Int
    var wave: Int
    var filter: Int
    var p: Int
    var q: Int
    var end: Int

    def __init__(out self, n: Int, at: Int):
        self.n = n
        var top = 1
        while top < n:  # small-loop(the doublings)
            top *= 2
        self.wave = at
        if top != n:
            while top < 2 * n - 1:  # small-loop(the doublings)
                top *= 2
        self.top = top
        self.filter = self.wave + top
        self.p = self.filter + (0 if top == n else 2 * top)
        self.q = self.p + 2 * top
        self.end = self.q + 2 * top

    def other(self, at: Int) -> Int:
        return self.q if at == self.p else self.p

    def prepare[DEVICE: Bool](self, mut run: DesignRun[DEVICE]) raises:
        """The wave and the filter, once a call."""
        run.run[DC_WAVE](self.top // 2, 20 * self.top, StepArgs(self.wave, self.top))
        if self.top != self.n:
            run.run[DC_CHIRP_FILTER](self.top, 40 * self.top, StepArgs(self.p, self.top, self.n))
            var at = self.stages(run, self.p, False)
            run.run[DC_COPY](2 * self.top, 2 * self.top, StepArgs(at, self.filter))

    def stages[DEVICE: Bool](self, mut run: DesignRun[DEVICE], src: Int, inverse: Bool) raises -> Int:
        """The unscaled transform of the `top` values at src (p or q); answers its place, p or q."""
        var at = src
        var half = self.top // 2
        var span = 1
        while span < self.top:  # driver-loop: over the stages (at most 30)
            var to = self.other(at)
            run.run[DC_STAGE](half, 14 * half, StepArgs(at, to, half, span, self.wave, 1 if inverse else 0))
            at = to
            span *= 2
        return at

    def transform[DEVICE: Bool](self, mut run: DesignRun[DEVICE], src: Int, inverse: Bool) raises -> Int:
        """The transform of the n values at src (p or q), the inverse not divided by n; answers its place, p or q."""
        if self.top == self.n:
            return self.stages(run, src, inverse)
        var turned = 1 if inverse else 0
        var to = self.other(src)
        run.run[DC_CHIRP_IN](self.top, 50 * self.n, StepArgs(src, to, self.n, turned))
        var at = self.stages(run, to, False)
        run.run[DC_PRODUCT](self.top, 8 * self.top, StepArgs(at, self.filter, turned))
        at = self.stages(run, at, True)
        to = self.other(at)
        run.run[DC_CHIRP_OUT](self.n, 50 * self.n, StepArgs(at, to, self.n, turned, d0=dw(1.0 / Float64(self.top))))
        return to


def _numbers(words: List[UInt64]) -> List[Float64]:
    var values = List[Float64](capacity=len(words))
    for i in range(len(words)):  # small-loop(a copy of the taps)
        values.append(dv(words[i]))
    return values^


def wavelet_central(psi: List[Float64]) raises -> Float64:
    """pywt.central_frequency of a wavelet sampled on n points of [-8, 8], n a power of two, at least 2: index = argmax
    |DFT(psi)[1:]| + 2, folded above n / 2, over the 16 units of the grid. psi is real, so bin n - k mirrors bin k and the
    argmax is taken over 1 .. n / 2 (TIE -> the lowest bin). On the host's cores: a table of the design, once a call (lane
    w886: signal/wavelets.mojo held a transform of its own, on one core)."""
    var n = len(psi)
    var given = List[UInt64](capacity=n)
    for i in range(n):  # small-loop(the wavelet's points)
        given.append(dw(psi[i]))
    var t = Dft64(n, n)
    var run = DesignRun[False](given^, t.end)
    t.prepare(run)
    run.run[DC_LOAD](n, n, StepArgs(0, n, t.p))
    var at = t.transform(run, t.p, False)
    var spectrum = run.take(at, 2 * (n // 2 + 1))
    var best = 1
    var most = -1.0
    for k in range(1, n // 2 + 1):  # small-loop(the bins up to the mirror)
        var re = dv(spectrum[2 * k])
        var im = dv(spectrum[2 * k + 1])
        var size = m64(re, re) + m64(im, im)
        if size > most:
            most = size
            best = k
    var index = best + 1
    if Float64(index) > Float64(n) * 0.5:
        index = n - index + 2
    return 1.0 / (16.0 / Float64(index - 1))


def minimum_phase_run[DEVICE: Bool](address: Int, n: Int, dtype: Int, there: Bool, hilbert: Bool, n_fft_in: Int, half: Bool,
                                    mut uneven: Int, mut made: Int, mut kept: Int) raises -> DesignRun[DEVICE]:
    """minimum_phase of the n taps at `address`, float64 numbers of the host or (`there`) `dtype` ones on the device; n_fft_in 0:
    SciPy's own length. The run answered holds the `kept` taps made at the word `made`, and at `uneven` whether h is not symmetric:
    SciPy documents a warning for such a filter; its code gives one only when every tap of the second half is larger than its
    pair, so most such filters pass in silence. Here one pair that differs is enough."""
    if n <= 2:
        raise Error("ValueError: h must be 1-D and at least 2 samples long")
    var n_half = n // 2
    if hilbert and not half:
        raise Error("ValueError: `half=False` is only supported when `method='homomorphic'`")
    var length = n_fft_in
    if length == 0:
        # the power of two at or past 200 (n - 1)
        length = 1
        while length < 200 * (n - 1):  # small-loop(the doublings)
            length *= 2
    if length < n:
        raise Error("ValueError: n_fft must be at least len(h)==" + String(n))
    kept = n_half + n % 2 if half else n
    # the words: the taps, the magnitudes, two folds' scratch, the two words of the ripples (or the least positive magnitude),
    # the taps made, the transform, whether the taps are uneven
    var size = n
    var folds = size + length
    var ripples = folds + 2 * design_fold_words(length)
    made = ripples + 2
    var t = Dft64(length, made + kept)
    uneven = t.end
    var run = DesignRun[DEVICE](List[UInt64]() if there else samples_words[DType.float64](address, n), t.end + 1)
    if there:
        run.lend(0, address, n, dtype)
    run.run[SC_UNEVEN](1, 4 * n, StepArgs(0, n, uneven, d0=dw(1e-8), d1=dw(1e-6)))
    t.prepare(run)
    var by = dw(1.0 / Float64(length))
    run.run[DC_LOAD](length, length, StepArgs(0, n, t.p))
    var at = t.transform(run, t.p, False)
    run.run[DC_SIZE](length, 30 * length, StepArgs(at, size, 1 if hilbert else 0, n_half, length))
    if hilbert:
        run.team[DQ_RIPPLES](StepArgs(size, length, folds, ripples))
        run.run[DC_LIFT](length, 10 * length, StepArgs(size, ripples))
        run.run[DC_LOG](length, 40 * length, StepArgs(size, at, -1, d0=D64_ONE))
    else:
        run.team[DQ_LEAST](StepArgs(size, length, folds, ripples))
        run.run[DC_LOG](length, 40 * length, StepArgs(size, at, ripples, d0=D64_HALF if half else D64_ONE))
    at = t.transform(run, at, True)
    run.run[DC_CAUSAL](length, 4 * length, StepArgs(at, length, 1 if hilbert else 0, d0=by))
    at = t.transform(run, at, False)
    run.run[DC_EXP](length, 80 * length, StepArgs(at, size if hilbert else -1))
    at = t.transform(run, at, True)
    run.run[DC_REAL](kept, kept, StepArgs(at, made, d0=by))
    return run^


def sampled_taps[DEVICE: Bool](numtaps: Int, freq: List[Float64], gain: List[Float64], nyq: Float64, points: Int,
                               window: List[Float64], antisymmetric: Bool) raises -> List[Float64]:
    """firwin2's taps from its admitted points (freq rising, no two alike); `window` numtaps values, or none: the response at
    points + 1 mesh frequencies, turned by the filter's delay, and the first taps of its inverse transform of 2 points
    values, times the window. (points log points operations and not a sum over the mesh a tap: lane w793.)"""
    var n = len(freq)
    var length = 2 * points
    var odd = 1 if antisymmetric else 0
    var given = List[UInt64](capacity=2 * n + len(window))
    for i in range(n):  # small-loop(the caller's breakpoints)
        given.append(dw(freq[i]))
    for i in range(n):  # small-loop(the caller's breakpoints)
        given.append(dw(gain[i]))
    for i in range(len(window)):  # small-loop(a copy of the window)
        given.append(dw(window[i]))
    # the words: the given points, the window, the mesh, the taps, the transform
    var mesh = len(given)
    var made = mesh + points + 1
    var t = Dft64(length, made + numtaps)
    var run = DesignRun[DEVICE](given^, t.end)
    t.prepare(run)
    run.run[DC_MESH](points + 1, 40 * points, StepArgs(mesh, points, n, 0, d0=dw(nyq)))
    run.run[DC_SPECTRUM](length, 40 * length, StepArgs(mesh, t.p, points, numtaps, odd))
    var at = t.transform(run, t.p, True)
    run.run[DC_TAPS](numtaps, 4 * numtaps,
                     StepArgs(at, made, numtaps, odd, 2 * n if len(window) > 0 else -1, d0=dw(1.0 / Float64(length))))
    return _numbers(run.take(made, numtaps))
