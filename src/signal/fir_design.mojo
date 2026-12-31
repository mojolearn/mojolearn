# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FIR designs (lane w752, 2026-12-23), beside signal/design.mojo's firwin: scipy.signal 1.18.1's firwin2
(frequency sampling), firls (least squares) and remez (Parks and McClellan's equiripple design). They work on a filter's
taps, never on a signal, in float64, every product pinned, the same words on every machine, and are made on the call's
column (lane w793; firls and remez were the host's before). Here are the admission of a caller's few band edges and the
order of the steps; the steps are signal/design_cells.mojo's, run by signal/design_run.mojo.

FIRWIN2 is admitted here; its mesh and its taps are signal/dft64.mojo's.
FIRLS solves its normal equations by Cholesky, a column a step, every row of it by itself, with the right side as the
factor's last row; then an unknown a step, the last first. The integrals, the equations and these steps are one launch of a
team of threads (signal/design_steps.mojo; FIRLS_STAGES of them for a long filter) and one wait. Where the bands leave the
taps undetermined, a pivot lost in rounding, the answer is SciPy's, the solution of least norm: one more launch and wait.
REMEZ is the exchange algorithm of McClellan, Parks and Rabiner, SciPy's compiled one. THE GRID is theirs: steps of
0.5 / (grid_density cosines) from a band's lower edge, the last of them moved to the upper edge. An exchange takes the
deviation in closed form, the polynomial by the barycentric form of Lagrange's interpolation, and the extremes of the
weighted error as the next points: the extremes of every block of the grid on its own, then the blocks' lists joined in
pairs. THE STOPPING RULE is theirs: the exchange that moves no point is the last (or whose
largest error is the deviation to 1e-12, which is the same optimum with level neighbours), and after maxiter exchanges
the last one's polynomial is the answer, as theirs is. THE REFUSAL is theirs too: a deviation that did not grow, which only
rounding does. Theirs looks after every exchange and this one after the last, since the exchanges after it may still
settle. Every step is float64 with pinned products and ties go to the lower grid point, so every machine makes the same
exchanges and the same taps. An exchange is three launches, the points' polynomial, the grid's errors with their extremes,
the next points, and one wait, for the verdict. The best approximation on a grid is unique, so SciPy's taps are
these up to the rounding of the last solve (a few units of float64's precision times the order), not bit by bit. The taps
are a sum over the response's frequencies each, numtaps^2 / 2 terms, fewer than one exchange's errors.

No state."""
from core.d64_words import dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FnResult
from signal.design_cells import (
    DC_ERRORS, DC_GRID, DC_PICKS, DC_RESPONSE, DC_RESPONSE_TAPS, DC_RUNS, DC_WAVE, REMEZ_BANDPASS, RX_PICK, StepArgs,
)
from signal.design_run import DesignRun
from signal.design_steps import (
    DQ_EQUATIONS, DQ_EXCHANGE, DQ_LEAST_NORM, DQ_POINTS, LeastSquaresWords, RemezWords, RV_COUNT, RV_DEVIATION, RV_LARGEST,
    RV_MOVED, RV_WORDS,
)
from signal.dft64 import sampled_taps
from signal.result_put import put_vector
from signal.sig_math import m64

#: the stages of firls (LeastSquaresWords.stages) that one launch takes: a launch stays short of a display GPU's time limit
comptime FIRLS_STAGES = 256


# ---------------------------------------------------------------- firwin2


def fir_sampled[DEVICE: Bool](numtaps: Int, freq_in: List[Float64], gain: List[Float64], nfreqs_in: Int,
                              window: List[Float64], antisymmetric: Bool, nyq: Float64, mut fields: FnResult,
                              mut stay: LentAnswers) raises:
    """firwin2, into field 0; nfreqs_in 0: the default; `window`: numtaps values, or none. The loops here are over the caller's given
    points, a handful of breakpoints by nature; the mesh and the taps are made on the column."""
    if len(freq_in) != len(gain):
        raise Error("ValueError: freq and gain must be of same length.")
    if nfreqs_in > 0 and numtaps >= nfreqs_in:
        raise Error("ValueError: ntaps must be less than nfreqs, but firwin2 was called with ntaps=" + String(numtaps)
            + " and nfreqs=" + String(nfreqs_in))
    if numtaps < 1:
        raise Error("ValueError: mojolearn.signal.firwin2: numtaps must be positive, got " + String(numtaps))
    var n = len(freq_in)
    if n < 2 or freq_in[0] != 0.0 or freq_in[n - 1] != nyq:
        raise Error("ValueError: freq must start with 0 and end with fs/2.")
    var repeated = False
    for i in range(n - 1):  # small-loop(the frequencies)
        if not (freq_in[i + 1] >= freq_in[i]):
            raise Error("ValueError: The values in freq must be nondecreasing.")
        repeated = repeated or freq_in[i + 1] == freq_in[i]
    for i in range(n - 2):  # small-loop(the frequencies)
        if freq_in[i + 2] == freq_in[i]:
            raise Error("ValueError: A value in freq must not occur more than twice.")
    if freq_in[1] == 0.0:
        raise Error("ValueError: Value 0 must not be repeated in freq")
    if freq_in[n - 2] == nyq:
        raise Error("ValueError: Value fs/2 must not be repeated in freq")
    var even = numtaps % 2 == 0
    if not antisymmetric and even and gain[n - 1] != 0.0:
        raise Error("ValueError: A Type II filter must have zero gain at the Nyquist frequency.")
    if antisymmetric and not even and (gain[0] != 0.0 or gain[n - 1] != 0.0):
        raise Error("ValueError: A Type III filter must have zero gain at zero and Nyquist frequencies.")
    if antisymmetric and even and gain[0] != 0.0:
        raise Error("ValueError: A Type IV filter must have zero gain at zero frequency.")
    var nfreqs = nfreqs_in
    if nfreqs == 0:
        var top = 1
        while top < numtaps:  # small-loop(the doublings)
            top *= 2
        nfreqs = 1 + top
    var freq = freq_in.copy()
    if repeated:
        var eps = m64(2.220446049250313e-16, nyq)
        for i in range(n - 1):  # small-loop(the frequencies)
            if freq[i] == freq[i + 1]:
                freq[i] = freq[i] - eps
                freq[i + 1] = freq[i + 1] + eps
        for i in range(n - 1):  # small-loop(the frequencies)
            if not (freq[i + 1] > freq[i]):
                raise Error("ValueError: freq cannot contain numbers that are too close (within eps * (fs/2): "
                    + String(eps) + ") to a repeated value")
    sampled_taps[DEVICE](numtaps, freq, gain, nyq, max(nfreqs - 1, 1), window, antisymmetric, fields, stay)


# ---------------------------------------------------------------- firls


def fir_least_squares[DEVICE: Bool](numtaps: Int, bands_in: List[Float64], desired: List[Float64],
                                    weight_in: List[Float64], nyq: Float64, mut fields: FnResult,
                                    mut stay: LentAnswers) raises:
    """firls, into field 0; weight_in empty: one for every band."""
    if numtaps % 2 == 0 or numtaps < 1:
        raise Error("ValueError: numtaps must be odd and >= 1")
    if len(bands_in) % 2 != 0:
        raise Error("ValueError: bands must contain frequency pairs.")
    var bands = List[Float64]()
    for i in range(len(bands_in)):  # small-loop(the edges)
        bands.append(bands_in[i] / nyq)
        if not (bands[i] >= 0.0 and bands[i] <= 1.0):
            raise Error("ValueError: bands must be between 0 and 1 relative to Nyquist")
    if len(desired) != len(bands):
        raise Error("ValueError: desired must have one entry per frequency, got " + String(len(desired)) + " gains for "
            + String(len(bands)) + " frequencies.")
    var pairs = len(bands) // 2
    for i in range(pairs):  # small-loop(the bands)
        if bands[2 * i + 1] <= bands[2 * i] or (i > 0 and bands[2 * i] < bands[2 * i - 2]):
            raise Error("ValueError: bands must be monotonically nondecreasing and have width > 0.")
    for i in range(1, pairs):  # small-loop(the bands)
        if bands[2 * i - 1] > bands[2 * i]:
            raise Error("ValueError: bands must not overlap.")
    for i in range(len(desired)):  # small-loop(the edges)
        if desired[i] < 0.0:
            raise Error("ValueError: desired must be non-negative.")
    var weight = weight_in.copy()
    if len(weight) == 0:
        weight = List[Float64](length=pairs, fill=Float64(1))
    if len(weight) != pairs:
        raise Error("ValueError: weight must be the same size as the number of band pairs (" + String(pairs) + ").")
    for i in range(pairs):  # small-loop(the bands)
        if weight[i] < 0.0:
            raise Error("ValueError: weight must be non-negative.")
    # the words from the first on (LeastSquaresWords): a word set when the equations do not determine the taps, the bands'
    # edges, weights, slopes and lines at 0
    var p = LeastSquaresWords(numtaps, pairs)
    var given = List[UInt64](capacity=p.taps)
    given.append(0)
    for i in range(2 * pairs):  # small-loop(the edges)
        given.append(dw(bands[i]))
    for i in range(pairs):  # small-loop(the bands)
        given.append(dw(weight[i]))
    var bases = List[UInt64](capacity=pairs)
    for i in range(pairs):  # small-loop(the bands)
        var slope = (desired[2 * i + 1] - desired[2 * i]) / (bands[2 * i + 1] - bands[2 * i])
        given.append(dw(slope))
        bases.append(dw(desired[2 * i] - m64(bands[2 * i], slope)))
    given.extend(bases^)
    var run = DesignRun[DEVICE](given^, p.end)
    # a pivot of this share of its diagonal is the rounding of the order's products: 8 units of 2^-52 each
    var share = dw(Float64(p.order) * 1.7763568394002505e-15)
    var stages = p.stages()
    for first in range(0, stages, FIRLS_STAGES):  # driver-loop: over the launches (one up to 251 taps)
        run.team[DQ_EQUATIONS](StepArgs(numtaps, pairs, first, min(first + FIRLS_STAGES, stages), d0=share))
    # (a host answer comes in one transfer with the word that says it is the answer)
    var made = run.take(0, 1 if stay.there else p.taps + numtaps)
    if made[0] == 0 and not stay.there:
        var taps = List[Float64](capacity=numtaps)
        for i in range(numtaps):  # small-loop(a copy of the taps)
            taps.append(dv(made[p.taps + i]))
        put_vector(fields, 0, taps)
        return
    if made[0] != 0:
        # the square of the share the least norm's rest ends at, 4 units of 2^-52 each
        var enough = Float64(p.order) * 8.881784197001252e-16
        run.team[DQ_LEAST_NORM](StepArgs(numtaps, pairs, d0=dw(m64(enough, enough))))
    run.vector(p.taps, numtaps, fields, stay)


# ---------------------------------------------------------------- remez


def fir_equiripple[DEVICE: Bool](numtaps: Int, bands: List[Float64], desired: List[Float64], weight_in: List[Float64],
                                 kind: Int, maxiter: Int, density: Int, fs: Float64, mut fields: FnResult,
                                 mut stay: LentAnswers) raises:
    """remez, into field 0; weight_in empty: one for every band."""
    var nb = len(desired)
    if numtaps < 1 or density < 1 or maxiter < 1:
        raise Error("ValueError: mojolearn.signal.remez: numtaps, maxiter and grid_density must be positive")
    if nb < 1 or len(bands) != 2 * nb or (len(weight_in) != 0 and len(weight_in) != nb):
        raise Error("ValueError: The inputs desired and weight must have same length.\n  The input bands must have twice "
            + "this length.")
    var edges = List[Float64]()
    for i in range(2 * nb):  # small-loop(the edges)
        edges.append(bands[i] / fs)
        if i > 0 and not (edges[i] >= edges[i - 1]):
            raise Error("ValueError: Bands must be monotonic starting at zero.")
    if not (edges[0] >= 0.0 and edges[2 * nb - 1] <= 0.5):
        raise Error("ValueError: Band edges should be less than 1/2 the sampling frequency")
    var negative = kind != REMEZ_BANDPASS
    var odd = numtaps % 2 == 1
    # the cosines of the approximation: the response is Q(w) times a sum of `cosines` of them
    var cosines = numtaps // 2 + (1 if odd and not negative else 0)
    if cosines < 1:
        raise Error("ValueError: mojolearn.signal.remez: a filter of this type needs more than " + String(numtaps) + " tap")
    var step = 0.5 / Float64(density * cosines)
    var counts = List[Int]()  # the steps in each band
    var sizes = List[Int]()  # its points
    var grid = 0
    for i in range(nb):  # small-loop(the bands)
        if negative and i == 0:
            edges[0] = max(edges[0], step)
        var hi = edges[2 * i + 1]
        # McClellan's grid: steps from the lower edge while they stay in the band, the last of them moved to the upper
        # edge (the 1e-9 of a step keeps a band of a whole number of steps whole, whatever its division rounds to)
        var count = max(Int((hi - edges[2 * i]) / step + 1e-9), 0)
        # the factor Q vanishes at 1/2 (even symmetric, odd antisymmetric): that point is left out
        var last = count - 1 if i == nb - 1 and odd == negative and hi > 0.5 - step else count
        counts.append(count)
        sizes.append(last + 1)
        grid += last + 1
    var nz = cosines + 1
    if grid < nz:
        raise Error("ValueError: mojolearn.signal.remez: the bands are too narrow for this many taps")
    # the words: the exchange's (RemezWords), then the response, the wave, the taps; the caller has none to give
    var p = RemezWords(grid, nz)
    var half = (numtaps - 1) // 2 if odd else numtaps // 2
    var response = p.end
    var wave = response + half + 1
    var taps = wave + 4 * numtaps
    var run = DesignRun[DEVICE](List[UInt64](), taps + numtaps)
    var place = 0
    for i in range(nb):  # driver-loop: over the bands
        run.run[DC_GRID](sizes[i], 80 * sizes[i], StepArgs(
            p.g, grid, place, counts[i], kind, 1 if odd else 0, d0=dw(edges[2 * i]), d1=dw(edges[2 * i + 1]),
            d2=dw(step), d3=dw(desired[i]), d4=dw(weight_in[i] if len(weight_in) > 0 else Float64(1))))
        place += sizes[i]
    run.run[DC_PICKS](nz, 2 * nz, StepArgs(p.z + RX_PICK * nz, grid, cosines))
    var before = Float64(-1)  # the last exchange's deviation
    for turn in range(1, maxiter + 1):  # driver-loop: over the exchanges
        run.team[DQ_POINTS](StepArgs(grid, nz))
        run.run_blocks[DC_ERRORS, DC_RUNS](grid, 8 * grid * nz, StepArgs(p.g, grid, p.z, nz, p.found, p.held))
        run.team[DQ_EXCHANGE](StepArgs(grid, nz))
        var seen = run.take(0, RV_WORDS)
        var deviation = abs(dv(seen[RV_DEVIATION]))
        var lost = deviation - deviation != 0.0
        # settled: fewer extremes than points (the error is level at this precision: the points are kept), no point moved, or
        # the largest error is the deviation
        if not lost and (Int(seen[RV_COUNT]) < nz or dv(seen[RV_MOVED]) == 0.0
                         or dv(seen[RV_LARGEST]) <= m64(deviation, 1.0 + 1e-12)):
            break
        if lost or (turn == maxiter and deviation <= before):
            raise Error("ValueError: Failure to converge at iteration " + String(turn)
                + ", try reducing transition band width.")
        before = deviation
    # the taps: the response at numtaps equally spaced frequencies, by the inverse cosine or sine sum
    run.run[DC_RESPONSE](half + 1, 8 * (half + 1) * nz, StepArgs(p.z, nz, numtaps, kind, response))
    run.run[DC_WAVE](2 * numtaps, 80 * numtaps, StepArgs(wave, 2 * numtaps))
    run.run[DC_RESPONSE_TAPS](numtaps, 4 * numtaps * half,
                              StepArgs(response, wave, numtaps, half, 1 if negative else 0, taps))
    run.vector(taps, numtaps, fields, stay)
