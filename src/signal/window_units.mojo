# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW OF A SPECTRAL CALL, MADE WHERE THE SEGMENTS ARE (lane w778, 2026-12-23). welch, periodogram, csd, stft,
spectrogram and istft hand RUN a request instead of a table made on the host: the window's code and parameters (or the
caller's float64 words), the sampling rate and which scale the call wants. The column makes the points, their two sums,
the scale and, for istft, the overlap-add norm: the host column over its cores (signal/host/window_host.mojo), the
device by kernels (signal/device/window_device.mojo). Before, the points, the sums and the norm (nseg terms at each
output position) were loops of the host whatever the device; a periodogram's window is as long as its signal.

THE REQUEST is `WindowAsk`, one typed struct: the program's word 16 (the segment forms) or 22 (istft) carries its address to
the column's table, as every word of a program that names storage does, and signal/sig_plan.mojo `sig_program_read` is
the one place that reads it back (`SigProgram.window`); its own fields are typed pointers.

THE SUMS. sum(w) and sum(w^2) are folded in runs of WSUM_RUN points, ascending, then the runs' sums in runs, until one
pair is left: the same tree on every column, each level parallel. Up to WSUM_RUN points it is the ascending sum.

THE AXES (lane w783). The answer's f and t are as long as the spectrum and the segments are, so the column makes them too:
the request carries up to two `AxisAsk`, a formula and where its float64 words go. Every axis is
((first + j step) times) / over - less with j the point's number (`frequency_axis`: from the middle on less nfft), each
operation exact where its operand is 0 or 1, so the words are SciPy's: j val, (first + s step) / fs - shift, i / fs.

Nothing here allocates, launches or keeps state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, ddiv, dfrom_int, dgt, dmul, dsqrt, dsub, dto_f32, dw
from signal.design_words import DW

#: float64 words of the caller's
comptime AskWords = MutPointer[UInt64, MutUntrackedOrigin]


struct AxisAsk(ImplicitlyCopyable, Movable):
    """One axis of the answer: `count` words at `at` (0: none asked); the formula is the module note's THE AXES."""
    var at: AskWords
    var count: Int
    var wrap: Int  # the first point whose number is counted from the end
    var period: Int
    var step: Int
    var first: D64
    var times: D64
    var over: D64
    var less: D64

    def __init__(out self, at: AskWords, count: Int = 0):
        self.at = at
        self.count = count
        self.wrap = count
        self.period = 0
        self.step = 1
        self.first = D64_ZERO
        self.times = D64_ONE
        self.over = D64_ONE
        self.less = D64_ZERO


def frequency_axis(at: AskWords, nfft: Int, keep: Int, onesided: Bool, fs: Float64) -> AxisAsk:
    """numpy's rfftfreq (one-sided) or fftfreq (two-sided) of nfft points at spacing 1 / fs: j val, val = 1 / (nfft (1 / fs))."""
    var ask = AxisAsk(at, keep)
    ask.times = dw(Float64(1) / (Float64(nfft) * (Float64(1) / fs)))
    if not onesided:
        ask.wrap = (nfft - 1) // 2 + 1
        ask.period = nfft
    return ask


def segment_axis(at: AskWords, count: Int, first: Float64, step: Int, shift: Float64, fs: Float64) -> AxisAsk:
    """scipy's segment times (first + s step) / fs - shift, s = 0 .. count - 1; with first 0, step 1, shift 0 istft's
    arange(count) / fs."""
    var ask = AxisAsk(at, count)
    ask.step = step
    ask.first = dw(first)
    ask.over = dw(fs)
    ask.less = dw(shift)
    return ask


struct WindowAsk(Copyable, Movable):
    """What a spectral call asks of its window (module note, THE REQUEST). The caller owns the list it is made from
    and names it after RUN."""
    var code: Int  # the window's code (signal/windows.mojo), its parameter count and their float64 bits
    var count: Int
    var center_none: Int  # 1: exponential's center given as None
    var sym: Bool
    var p0: UInt64
    var p1: UInt64
    var scale: Int  # WS_*
    var fs: D64
    var given: MutPointer[UInt64, MutUntrackedOrigin]  # the caller's float64 window
    var given_count: Int  # its points; 0: the window by its code
    var nola: Int64  # written by RUN of istft: 1 when a position fails SciPy's NOLA test
    var axis0: AxisAsk  # the answer's axes (module note, THE AXES); none until the caller sets them
    var axis1: AxisAsk
    var axes_there: Bool  # (lane w890) the axes' words are device memory, written there by the launch

    def __init__(out self, mut given: List[Float64], code: Int, scale: Int, fs: D64):
        self.code = code
        self.count = 0
        self.center_none = 0
        self.sym = False
        self.p0 = 0
        self.p1 = 0
        self.scale = scale
        self.fs = fs
        self.given = given.unsafe_ptr().unsafe_bitcast[UInt64]().unsafe_origin_cast[MutUntrackedOrigin]()
        self.given_count = len(given)
        self.nola = 0
        self.axis0 = AxisAsk(self.given)
        self.axis1 = AxisAsk(self.given)
        self.axes_there = False


comptime WindowPtr = MutPointer[WindowAsk, MutUntrackedOrigin]

#: 1 / (fs sum w^2): welch, periodogram, csd, spectrogram, scaling='density'
comptime WS_DENSITY = 0
#: 1 / (sum w)^2: the same, scaling='spectrum'
comptime WS_SPECTRUM = 1
#: stft: 1 / sqrt(fs sum w^2) for 'psd', 1 / sum w for 'spectrum'. For given values whose sum is negative SciPy's stft
#: divides by |sum w| and its istft multiplies by sum w, so its round trip returns -x; here both use sum w and it returns x
comptime WS_STFT_PSD = 2
comptime WS_STFT_SPECTRUM = 3
#: istft, which multiplies the window: sqrt(fs sum w^2) and sum w
comptime WS_ISTFT_PSD = 4
comptime WS_ISTFT_SPECTRUM = 5

#: the points (or pairs) of one run of the sums. A run is one thread's chain of additions (software ones on a GPU without
#: float64) and a level is one launch, so the length trades the chain against the launches: a tree of 256 takes one launch
#: up to 256 points, two up to 2^16, three up to 2^24. Half of it halves the chain and takes three from 2^14 on; twice it
#: doubles the chain and keeps two up to 2^18. It follows from those costs, not from any input's size; no route reads it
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
            var w = src[unsafe_offset=i]
            s1 = dadd(s1, w)
            s2 = dadd(s2, dmul(w, w))
        else:
            s1 = dadd(s1, src[unsafe_offset=2 * i])
            s2 = dadd(s2, src[unsafe_offset=2 * i + 1])
    dst[unsafe_offset=2 * r] = s1
    dst[unsafe_offset=2 * r + 1] = s2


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
def axis_unit(i: Int, wrap: Int, period: Int, step: Int, first: D64, times: D64, over: D64, less: D64) -> D64:
    """Point i of an axis (module note, THE AXES)."""
    var j = i if i < wrap else i - period
    return dcanon(dsub(ddiv(dmul(dadd(first, dfrom_int(j * step)), times), over), less))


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
        var w = win[unsafe_offset=p - s * step]
        sum = dadd(sum, dmul(w, w))
    return sum if dgt(sum, _NOLA_FLOOR) else D64_ZERO
