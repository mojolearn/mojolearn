# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FIR designs on the host (lane w752, 2026-12-23), beside signal/design.mojo's firwin: scipy.signal 1.18.1's firwin2
(frequency sampling), firls (least squares) and remez (Parks and McClellan's equiripple design). They work on a filter's
taps, never on a signal: host float64 whatever device a call names, every product pinned, the same words on every machine;
work that grows with the square of the taps is split over the cores.

FIRWIN2 sums its inverse transform term by term, tap by tap (the FFT family's is float32); the angles are its twiddle rule
in float64 (x_fft/fft_plan.mojo `fft_cos_sin64`).
FIRLS solves its normal equations by Cholesky (`_cholesky`, over the cores). WHY IT STAYS ON THE HOST: its input is a few
band edges, its (numtaps + 1) / 2 unknowns are a filter's length and not a signal's, and its answer is float64,
which the equations need (bands that leave part of the axis free make them ill-conditioned); a GPU without float64 would
run the order^3 / 6 products in software and every column as a launch that waits for the one before. Bands that leave the
taps undetermined are refused; SciPy answers one of the many solutions there.
REMEZ is the exchange algorithm of McClellan, Parks and Rabiner, SciPy's compiled one. THE GRID is theirs: steps of
0.5 / (grid_density cosines) from a band's lower edge, the last of them moved to the upper edge. An exchange takes the
deviation in closed form, the polynomial by the barycentric form of Lagrange's interpolation, and the extremes of the
weighted error as the next points. THE STOPPING RULE is theirs: the exchange that moves no point is the last (or whose
largest error is the deviation to 1e-12, which is the same optimum with level neighbours); after maxiter exchanges
without that the design is refused. Every step is float64 with pinned products and ties go to the lower grid point, so
every machine makes the same exchanges and the same taps. The best approximation on a grid is unique, so SciPy's taps are
these up to the rounding of the last solve (a few units of float64's precision times the order), not bit by bit.

No state."""
from std.math import ceil
from core.host_parallel import host_parallelize
from signal.sig_math import PI64, cospi64, m64, sinpi64, sqrt64
from x_fft.fft_plan import fft_cos_sin64

comptime REMEZ_BANDPASS = 1
comptime REMEZ_DIFFERENTIATOR = 2
comptime REMEZ_HILBERT = 3


def _wave(turns: Int, sine: Bool) -> List[Float64]:
    """cos(2 pi i / turns), or for `sine` its minus sine, for every i: a sum over taps and frequencies reads each angle
    many times and makes it once."""
    var wave = List[Float64](length=turns, fill=Float64(0))

    def one(i: Int) {mut wave, imm turns, imm sine}:
        var cs = fft_cos_sin64(i, turns)
        wave[i] = -cs[1] if sine else cs[0]

    host_parallelize(one, turns, turns * 40)
    return wave^


# ---------------------------------------------------------------- firwin2


def fir_sampled(numtaps: Int, freq_in: List[Float64], gain: List[Float64], nfreqs_in: Int, window: List[Float64],
                antisymmetric: Bool, nyq: Float64) raises -> List[Float64]:
    """firwin2; nfreqs_in 0: the default; `window`: numtaps values, or none."""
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
    var points = max(nfreqs - 1, 1)
    var response = List[Float64](length=nfreqs, fill=Float64(0))
    var piece = 0
    for i in range(nfreqs):  # small-loop(the mesh: one walk along the pieces)
        var x = m64(nyq, Float64(i) / Float64(points))
        while piece < n - 2 and x >= freq[piece + 1]:  # small-loop(the pieces)
            piece += 1
        var slope = (gain[piece + 1] - gain[piece]) / (freq[piece + 1] - freq[piece])
        response[i] = gain[n - 1] if x >= freq[n - 1] else gain[piece] + m64(slope, x - freq[piece])
    # the inverse transform of response exp(-i pi (numtaps - 1) / 2 k / points) (times i when antisymmetric), length
    # 2 points: its term k is response cos(2 pi k (2 t - numtaps + 1) / (4 points)), or minus the sine
    var length = 2 * points
    var taps = List[Float64](length=numtaps, fill=Float64(0))
    var windowed = len(window) > 0
    var wave = _wave(4 * points, antisymmetric)
    for k in range(1, points):  # small-loop(the mesh)
        response[k] = m64(2.0, response[k])

    def tap(t: Int) {mut taps, imm response, imm window, imm windowed, imm numtaps, imm points, imm length, imm wave}:
        var turns = 4 * points
        var step = (2 * t - numtaps + 1) % turns
        if step < 0:
            step += turns
        var sum = Float64(0.0)
        var at = 0
        for k in range(points + 1):  # parallel: this task's tap
            sum += m64(response[k], wave[at])
            at += step
            if at >= turns:
                at -= turns
        var v = sum / Float64(length)
        taps[t] = m64(v, window[t]) if windowed else v

    host_parallelize(tap, numtaps, numtaps * points * 4)
    if antisymmetric and not even:
        taps[numtaps // 2] = Float64(0)
    return taps^


# ---------------------------------------------------------------- firls


def _sinc(x: Float64) -> Float64:
    return Float64(1.0) if x == 0.0 else sinpi64(x) / m64(PI64, x)


def _cholesky(mut a: List[Float64], n: Int) -> Bool:
    """The Cholesky factor of the symmetric n x n matrix whose lower triangle is in `a`, in its place: column by column,
    a column's rows split over the cores (its cost, 2 j (n - j) operations, decides whether they are), every sum
    ascending, so no word depends on the split. False: the matrix is not positive definite."""
    for j in range(n):  # serial by nature: the columns
        var d = a[j * n + j]
        for k in range(j):  # small-loop(the pivot's row)
            d -= m64(a[j * n + k], a[j * n + k])
        if not (d > 0.0):
            return False
        var pivot = sqrt64(d)
        a[j * n + j] = pivot

        def below(t: Int) {mut a, imm n, imm j, imm pivot}:
            var i = j + 1 + t
            var s = a[i * n + j]
            for k in range(j):  # parallel: this task's row
                s -= m64(a[i * n + k], a[j * n + k])
            a[i * n + j] = s / pivot

        host_parallelize(below, n - j - 1, 2 * j * (n - j))
    return True


def fir_least_squares(numtaps: Int, bands_in: List[Float64], desired: List[Float64], weight_in: List[Float64],
                      nyq: Float64) raises -> List[Float64]:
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
    var m = (numtaps - 1) // 2
    var order = m + 1
    var q = List[Float64](length=numtaps, fill=Float64(0))
    var b = List[Float64](length=order, fill=Float64(0))
    var slopes = List[Float64]()
    var bases = List[Float64]()
    for i in range(pairs):  # small-loop(the bands)
        slopes.append((desired[2 * i + 1] - desired[2 * i]) / (bands[2 * i + 1] - bands[2 * i]))
        bases.append(desired[2 * i] - m64(bands[2 * i], slopes[i]))

    def moments(n: Int) {mut q, mut b, imm bands, imm weight, imm slopes, imm bases, imm pairs, imm order}:
        for i in range(pairs):  # parallel: this task's tap, over the bands
            var f1 = bands[2 * i]
            var f2 = bands[2 * i + 1]
            var s1 = m64(f1, _sinc(m64(f1, Float64(n))))
            var s2 = m64(f2, _sinc(m64(f2, Float64(n))))
            q[n] += m64(weight[i], s2 - s1)
            if n < order:
                var slope = slopes[i]
                var base = bases[i]
                var v = m64(s2, m64(slope, f2) + base) - m64(s1, m64(slope, f1) + base)
                if n == 0:
                    v -= m64(slope, m64(f2, f2) - m64(f1, f1)) * 0.5
                else:
                    var pn = m64(PI64, Float64(n))
                    v += m64(slope, cospi64(m64(Float64(n), f2)) - cospi64(m64(Float64(n), f1))) / m64(pn, pn)
                b[n] += m64(weight[i], v)

    host_parallelize(moments, numtaps, numtaps * pairs * 160)
    # the normal equations: Toeplitz plus Hankel
    var l = List[Float64](length=order * order, fill=Float64(0))

    def equation(i: Int) {mut l, imm q, imm order}:
        for j in range(i + 1):  # parallel: this task's equation, its lower triangle
            l[i * order + j] = q[i - j] + q[i + j]

    host_parallelize(equation, order, order * order)
    if not _cholesky(l, order):
        raise Error("LinAlgError: mojolearn.signal.firls: the bands and weights do not determine " + String(numtaps)
            + " taps; use fewer taps or wider bands")
    for i in range(order):  # small-loop(the forward substitution)
        var s = b[i]
        for k in range(i):  # small-loop(the unknowns before it)
            s -= m64(l[i * order + k], b[k])
        b[i] = s / l[i * order + i]
    for i in range(order - 1, -1, -1):  # small-loop(the backward substitution)
        var s = b[i]
        for k in range(i + 1, order):  # small-loop(the unknowns after it)
            s -= m64(l[k * order + i], b[k])
        b[i] = s / l[i * order + i]
    var taps = List[Float64](length=numtaps, fill=Float64(0))
    taps[m] = 2.0 * b[0]
    for i in range(1, order):  # small-loop(the taps)
        taps[m - i] = b[i]
        taps[m + i] = b[i]
    return taps^


# ---------------------------------------------------------------- remez


struct _Grid(Movable):
    """The dense grid: the cosines cos(2 pi f) of its frequencies f in [0, 1/2], the wanted response and the weight."""
    var c: List[Float64]
    var want: List[Float64]
    var weight: List[Float64]

    def __init__(out self):
        self.c = List[Float64]()
        self.want = List[Float64]()
        self.weight = List[Float64]()


def _lagrange(x: List[Float64], y: List[Float64], b: List[Float64], c: Float64) -> Float64:
    """The barycentric form at the cosine c."""
    var num = Float64(0.0)
    var den = Float64(0.0)
    for i in range(len(x)):  # small-loop(the extremes)
        var d = c - x[i]
        if d == 0.0:
            return y[i]
        var w = b[i] / d
        num += m64(w, y[i])
        den += w
    return num / den


def fir_equiripple(numtaps: Int, bands: List[Float64], desired: List[Float64], weight_in: List[Float64], kind: Int,
                   maxiter: Int, density: Int, fs: Float64) raises -> List[Float64]:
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
    var g = _Grid()
    var ends = List[Int]()
    for i in range(nb):  # small-loop(the bands)
        var lo = edges[2 * i]
        var hi = edges[2 * i + 1]
        if negative and i == 0:
            lo = max(lo, step)
        # McClellan's grid: steps from the lower edge while they stay in the band, the last of them moved to the upper
        # edge (the 1e-9 of a step keeps a band of a whole number of steps whole, whatever its division rounds to)
        var count = max(Int((hi - lo) / step + 1e-9), 0)
        # the factor Q vanishes at 1/2 (even symmetric, odd antisymmetric): that point is left out
        var last = count - 1 if i == nb - 1 and odd == negative and hi > 0.5 - step else count
        for j in range(last + 1):  # small-loop(a band's grid)
            var f = hi if j == count else lo + m64(step, Float64(j))
            var want = desired[i]
            var w = weight_in[i] if len(weight_in) > 0 else Float64(1)
            if kind == REMEZ_DIFFERENTIATOR:
                want = m64(want, f)
                w = w / f if desired[i] >= 0.0001 else w
            var factor = Float64(1.0)
            if not negative and not odd:
                factor = cospi64(f)
            elif negative and odd:
                factor = sinpi64(2.0 * f)
            elif negative:
                factor = sinpi64(f)
            g.c.append(cospi64(2.0 * f))
            g.want.append(want / factor)
            g.weight.append(m64(w, factor))
        ends.append(len(g.c) - 1)
    var grid = len(g.c)
    var nz = cosines + 1
    if grid < nz:
        raise Error("ValueError: mojolearn.signal.remez: the bands are too narrow for this many taps")
    var pick = List[Int]()
    for i in range(nz):  # small-loop(the extremes)
        pick.append((i * (grid - 1)) // cosines)
    var x = List[Float64](length=nz, fill=Float64(0))
    var y = List[Float64](length=nz, fill=Float64(0))
    var bary = List[Float64](length=nz, fill=Float64(0))
    var error = List[Float64](length=grid, fill=Float64(0))
    var settled = False
    for _ in range(maxiter):  # small-loop(the exchanges)
        for i in range(nz):  # small-loop(the extremes)
            x[i] = g.c[pick[i]]
        # 1 / prod 2 (x_i - x_j): the factors taken in turns from both ends keep the product in range
        var top = Float64(0.0)
        var low = Float64(0.0)
        var sign = Float64(1.0)
        var most = Float64(0.0)

        def weigh(i: Int) {mut bary, imm x, imm nz}:
            var stride = (nz - 2) // 15 + 1
            var d = Float64(1.0)
            for from_ in range(stride):  # small-loop(the strides)
                for j in range(from_, nz, stride):  # small-loop(the other extremes)
                    if j != i:
                        d = m64(d, 2.0 * (x[i] - x[j]))
            bary[i] = 1.0 / d

        host_parallelize(weigh, nz, nz * nz * 3)
        for i in range(nz):  # small-loop(the extremes)
            most = max(most, abs(bary[i]))
        for i in range(nz):  # small-loop(the extremes)
            bary[i] = bary[i] / most
            top += m64(bary[i], g.want[pick[i]])
            low += m64(sign, bary[i]) / g.weight[pick[i]]
            sign = -sign
        var deviation = top / low
        sign = Float64(1.0)
        for i in range(nz):  # small-loop(the extremes)
            y[i] = g.want[pick[i]] - m64(sign, deviation) / g.weight[pick[i]]
            sign = -sign
        if deviation - deviation != 0.0:
            break

        def errors(e: Int) {mut error, imm x, imm y, imm bary, imm g}:
            error[e] = m64(g.weight[e], g.want[e] - _lagrange(x, y, bary, g.c[e]))

        host_parallelize(errors, grid, grid * nz * 8)
        # the extremes of the error, a run of one sign giving its largest
        var found = List[Int]()
        var start = 0
        for i in range(nb):  # small-loop(the bands)
            for e in range(start, ends[i] + 1):  # small-loop(a band's grid)
                var v = error[e]
                var before = e == start or (v > error[e - 1] if v > 0.0 else v < error[e - 1])
                var after = e == ends[i] or (v >= error[e + 1] if v > 0.0 else v <= error[e + 1])
                if v == 0.0 or not before or not after:
                    continue
                if len(found) > 0 and (error[found[len(found) - 1]] > 0.0) == (v > 0.0):
                    if abs(v) > abs(error[found[len(found) - 1]]):
                        found[len(found) - 1] = e
                else:
                    found.append(e)
            start = ends[i] + 1
        # too many: the smaller end goes, or the neighbours of the smallest error
        while len(found) > nz:  # small-loop(the extra extremes)
            var last = len(found) - 1
            if len(found) == nz + 1:
                if abs(error[found[0]]) < abs(error[found[last]]):
                    _ = found.pop(0)
                else:
                    _ = found.pop()
                continue
            var at = 0
            for i in range(last):  # small-loop(the extremes)
                if (max(abs(error[found[i]]), abs(error[found[i + 1]]))
                        < max(abs(error[found[at]]), abs(error[found[at + 1]]))):
                    at = i
            _ = found.pop(at + 1)
            _ = found.pop(at)
        if len(found) < nz:
            # the error is level at this precision: the points are kept
            settled = True
            break
        var same = True
        var largest = Float64(0.0)
        for i in range(nz):  # small-loop(the extremes)
            same = same and found[i] == pick[i]
            largest = max(largest, abs(error[found[i]]))
        pick = found.copy()
        if same or largest <= m64(abs(deviation), 1.0 + 1e-12):
            settled = True
            break
    if not settled:
        raise Error("ValueError: Failure to converge at iteration " + String(maxiter)
            + ", try reducing transition band width.")
    # the taps: the response at numtaps equally spaced frequencies, by the inverse cosine or sine sum
    var half = (numtaps - 1) // 2 if odd else numtaps // 2
    var response = List[Float64](length=half + 1, fill=Float64(0))

    def respond(k: Int) {mut response, imm x, imm y, imm bary, imm numtaps, imm negative, imm odd}:
        var f = Float64(k) / Float64(numtaps)
        # a frequency and its negative; 0, and the frequency 1/2 of an even length, stand alone
        var weight = Float64(1.0) if k == 0 or 2 * k == numtaps else Float64(2.0)
        var factor = Float64(1.0)
        if not negative and not odd:
            factor = cospi64(f)
        elif negative and odd:
            factor = sinpi64(2.0 * f)
        elif negative:
            factor = sinpi64(f)
        response[k] = m64(weight, m64(factor, _lagrange(x, y, bary, cospi64(2.0 * f))))

    host_parallelize(respond, half + 1, (half + 1) * nz * 8)
    var taps = List[Float64](length=numtaps, fill=Float64(0))
    var wave = _wave(2 * numtaps, negative)

    def tap(t: Int) {mut taps, imm response, imm wave, imm numtaps, imm half, imm negative}:
        # the phase of tap t at frequency k / numtaps, in units of 1 / (2 numtaps) of a turn
        var turns = 2 * numtaps
        var step = (2 * t - (numtaps - 1)) % turns
        if step < 0:
            step += turns
        var s = Float64(0.0) if negative else response[0]
        var at = 0
        for k in range(1, half + 1):  # parallel: this task's tap, over half the frequencies
            at += step
            if at >= turns:
                at -= turns
            s += m64(response[k], wave[at])
        taps[t] = s / Float64(numtaps)

    host_parallelize(tap, numtaps, numtaps * half * 4)
    return taps^
