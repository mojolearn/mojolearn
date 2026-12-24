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
factor's last row; then an unknown a step, the last first. (numtaps + 1) + 1 steps for (numtaps + 1) / 2 unknowns, and one
wait at the end. Bands that leave the taps undetermined are refused; SciPy answers one of the many solutions there.
REMEZ is the exchange algorithm of McClellan, Parks and Rabiner, SciPy's compiled one. THE GRID is theirs: steps of
0.5 / (grid_density cosines) from a band's lower edge, the last of them moved to the upper edge. An exchange takes the
deviation in closed form, the polynomial by the barycentric form of Lagrange's interpolation, and the extremes of the
weighted error as the next points: the extremes of every block of the grid on its own, then the blocks' lists joined in
pairs. THE STOPPING RULE is theirs: the exchange that moves no point is the last (or whose
largest error is the deviation to 1e-12, which is the same optimum with level neighbours); after maxiter exchanges
without that the design is refused. Every step is float64 with pinned products and ties go to the lower grid point, so
every machine makes the same exchanges and the same taps. An exchange waits twice, for the number of its extremes and for
whether they moved: which step is next depends on them. The best approximation on a grid is unique, so SciPy's taps are
these up to the rounding of the last solve (a few units of float64's precision times the order), not bit by bit. The taps
are a sum over the response's frequencies each, numtaps^2 / 2 terms, fewer than one exchange's errors.

No state."""
from core.d64_words import dv, dw
from signal.design_cells import (
    DC_CHOLESKY, DC_BACK, DC_DROP_END, DC_DROP_PAIR, DC_EQUATIONS, DC_ERRORS, DC_GATHER, DC_GRID, DC_JOIN, DC_LEVEL,
    DC_MOMENTS, DC_MOST, DC_MOST_SIZE, DC_MOVED, DC_NEIGHBOURS, DC_PICKS, DC_RESPONSE, DC_RESPONSE_TAPS, DC_RUNS, DC_SUM,
    DC_SYMMETRIC, DC_TERMS, DC_TWO, DC_WAVE, DC_WEIGH, DC_WHERE_LEAST, DESIGN_BLOCK, REMEZ_BANDPASS, RG_ARRAYS, RG_ERROR,
    RX_ARRAYS, RX_BARY, RX_ONE, RX_PICK, RX_TWO, StepArgs,
)
from signal.design_run import DesignRun, design_fold_words
from signal.dft64 import sampled_taps
from signal.sig_math import m64


# ---------------------------------------------------------------- firwin2


def fir_sampled[DEVICE: Bool](numtaps: Int, freq_in: List[Float64], gain: List[Float64], nfreqs_in: Int,
                              window: List[Float64], antisymmetric: Bool, nyq: Float64) raises -> List[Float64]:
    """firwin2; nfreqs_in 0: the default; `window`: numtaps values, or none. The loops here are over the caller's given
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
    return sampled_taps[DEVICE](numtaps, freq, gain, nyq, max(nfreqs - 1, 1), window, antisymmetric)


# ---------------------------------------------------------------- firls


def fir_least_squares[DEVICE: Bool](numtaps: Int, bands_in: List[Float64], desired: List[Float64],
                                    weight_in: List[Float64], nyq: Float64) raises -> List[Float64]:
    """firls; weight_in empty: one for every band."""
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
    var middle = (numtaps - 1) // 2
    var order = middle + 1
    # the words: a word set when the equations do not determine the taps, the bands' edges, weights, slopes and lines at 0
    var given = List[UInt64](capacity=1 + 5 * pairs)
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
    # then the taps, the integrals, the diagonal's rest, the unknowns, and the matrix with the right side as its last row
    var taps = len(given)
    var integrals = taps + numtaps
    var rest = integrals + numtaps
    var unknowns = rest + order
    var matrix = unknowns + order
    var side = matrix + order * order
    var run = DesignRun[DEVICE](given^, side + order)
    run.run[DC_MOMENTS](numtaps, numtaps * pairs * 160,
                        StepArgs(integrals, side, order, 1, 1 + 2 * pairs, 1 + 3 * pairs, 1 + 4 * pairs, pairs))
    run.run[DC_EQUATIONS](order * order, order * order, StepArgs(matrix, integrals, order, rest))
    run.run[DC_CHOLESKY](1, 1, StepArgs(matrix, rest, order, -1, 0))
    for j in range(order):  # driver-loop: over the factor's columns
        run.run[DC_CHOLESKY](order - j, 2 * (j + 2) * (order - j), StepArgs(matrix, rest, order, j, 0))
    run.run[DC_BACK](1, 1, StepArgs(matrix, unknowns, order, order))
    for k in range(order - 1, 0, -1):  # driver-loop: over the unknowns
        run.run[DC_BACK](k, 2 * k, StepArgs(matrix, unknowns, order, k))
    run.run[DC_SYMMETRIC](numtaps, numtaps, StepArgs(unknowns, taps, middle))
    var made = run.take(0, taps + numtaps)
    if made[0] != 0:
        raise Error("LinAlgError: mojolearn.signal.firls: the bands and weights do not determine " + String(numtaps)
            + " taps; use fewer taps or wider bands")
    var answer = List[Float64](capacity=numtaps)
    for i in range(numtaps):  # small-loop(a copy of the taps)
        answer.append(dv(made[taps + i]))
    return answer^


# ---------------------------------------------------------------- remez


def fir_equiripple[DEVICE: Bool](numtaps: Int, bands: List[Float64], desired: List[Float64], weight_in: List[Float64],
                                 kind: Int, maxiter: Int, density: Int, fs: Float64) raises -> List[Float64]:
    """remez; weight_in empty: one for every band."""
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
    # the words: two that a wait brings home, the deviation, the grid's arrays, the extremes', two lists of extremes and their
    # counts, the errors two neighbours make, two folds' scratch, the response, the wave, the taps
    var blocks = (grid + DESIGN_BLOCK - 1) // DESIGN_BLOCK
    var room = blocks * DESIGN_BLOCK
    var half = (numtaps - 1) // 2 if odd else numtaps // 2
    var g = 3
    var error = g + RG_ERROR * grid
    var z = g + RG_ARRAYS * grid
    var found = z + RX_ARRAYS * nz
    var spare = found + room
    var held = spare + room
    var held_spare = held + blocks
    var pairs = held_spare + blocks
    var fold_one = pairs + grid
    var fold_two = fold_one + design_fold_words(grid)
    var response = fold_two + design_fold_words(grid)
    var wave = response + half + 1
    var taps = wave + 4 * numtaps
    var run = DesignRun[DEVICE](List[UInt64](length=3, fill=UInt64(0)), taps + numtaps)
    var place = 0
    for i in range(nb):  # driver-loop: over the bands
        run.run[DC_GRID](sizes[i], 80 * sizes[i], StepArgs(
            g, grid, place, counts[i], sizes[i] - 1, kind, 1 if odd else 0, d0=dw(edges[2 * i]), d1=dw(edges[2 * i + 1]),
            d2=dw(step), d3=dw(desired[i]), d4=dw(weight_in[i] if len(weight_in) > 0 else Float64(1))))
        place += sizes[i]
    run.run[DC_PICKS](nz, 2 * nz, StepArgs(z + RX_PICK * nz, grid, cosines))
    var settled = False
    for _ in range(maxiter):  # driver-loop: over the exchanges
        run.run[DC_GATHER](nz, 4 * nz, StepArgs(g, grid, z, nz))
        run.run[DC_WEIGH](nz, 3 * nz * nz, StepArgs(z, nz))
        var most = run.fold[DC_MOST_SIZE](z + RX_BARY * nz, nz, fold_one)
        run.run[DC_TERMS](nz, 5 * nz, StepArgs(z, nz, most))
        var top = run.fold[DC_SUM](z + RX_ONE * nz, nz, fold_one)
        var low = run.fold[DC_SUM](z + RX_TWO * nz, nz, fold_two)
        run.run[DC_LEVEL](nz, 4 * nz, StepArgs(z, nz, top, low, 2))
        run.run[DC_ERRORS](grid, 8 * grid * nz, StepArgs(g, grid, z, nz))
        # the extremes of the error, a run of one sign giving its largest
        run.run[DC_RUNS](blocks, 8 * grid, StepArgs(g, grid, found, held))
        var parts = blocks
        var width = DESIGN_BLOCK
        while parts > 1:  # driver-loop: over the joins
            run.run[DC_JOIN](room, 10 * room, StepArgs(found, held, spare, held_spare, width, error, parts))
            swap(found, spare)
            swap(held, held_spare)
            parts = (parts + 1) // 2
            width *= 2
        run.run[DC_TWO](1, 1, StepArgs(held, 2, 0))
        var seen = run.take(0, 2)
        var count = Int(seen[0])
        var deviation = dv(seen[1])
        if deviation - deviation != 0.0:
            break
        if count < nz:
            # the error is level at this precision: the points are kept
            settled = True
            break
        # too many: the smaller end goes, or the neighbours of the smallest error
        while count > nz:  # driver-loop: over the extra extremes
            if count == nz + 1:
                run.run[DC_DROP_END](nz, 4 * nz, StepArgs(found, spare, error, nz))
                count -= 1
            else:
                run.run[DC_NEIGHBOURS](count - 1, 4 * count, StepArgs(found, pairs, error))
                var least = run.fold[DC_WHERE_LEAST](-1, count - 1, fold_one, pairs)
                run.run[DC_DROP_PAIR](count - 2, 2 * count, StepArgs(found, spare, least))
                count -= 2
            swap(found, spare)
        run.run[DC_MOVED](nz, 4 * nz, StepArgs(found, error, z, nz))
        var moved = run.fold[DC_MOST](z + RX_ONE * nz, nz, fold_one)
        var largest = run.fold[DC_MOST](z + RX_TWO * nz, nz, fold_two)
        run.run[DC_TWO](1, 1, StepArgs(moved, largest, 0))
        seen = run.take(0, 2)
        if dv(seen[0]) == 0.0 or dv(seen[1]) <= m64(abs(deviation), 1.0 + 1e-12):
            settled = True
            break
    if not settled:
        raise Error("ValueError: Failure to converge at iteration " + String(maxiter)
            + ", try reducing transition band width.")
    # the taps: the response at numtaps equally spaced frequencies, by the inverse cosine or sine sum
    run.run[DC_RESPONSE](half + 1, 8 * (half + 1) * nz, StepArgs(z, nz, numtaps, kind, response))
    run.run[DC_WAVE](2 * numtaps, 80 * numtaps, StepArgs(wave, 2 * numtaps))
    run.run[DC_RESPONSE_TAPS](numtaps, 4 * numtaps * half,
                              StepArgs(response, wave, numtaps, half, 1 if negative else 0, taps))
    var made = run.take(taps, numtaps)
    var answer = List[Float64](capacity=numtaps)
    for t in range(numtaps):  # small-loop(a copy of the taps)
        answer.append(dv(made[t]))
    return answer^
