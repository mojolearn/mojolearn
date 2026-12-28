# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A STRUCTURAL MODEL AS WORDS: what statsmodels' UnobservedComponents lays out in `setup`, written once a fit by the host
and read by the one body both columns run (statespace/components.mojo). No launch; no import of a filter's body.

THE STATES, in statsmodels' order: level, trend, the dummy seasonal's period - 1, each frequency seasonal's two a harmonic,
the cycle's two, the autoregression's `ar`, and, with mle_regression False, one coefficient a regressor. All of them start
diffuse but the autoregression's, which start from their stationary distribution. A model of the irregular component (and
regressors) alone holds one state that does nothing.

THE PARAMETERS, in statsmodels' order: the variances (irregular, level, trend, seasonal, one a frequency seasonal, cycle,
ar), the cycle's frequency and damping, the autoregressive coefficients, the regressors' coefficients.

THE WORDS (statespace/request.mojo UCS_*): the header, then h (the observation row), the diffuse states (1 or 0), each
state's variance (its place among the parameters, -1 without noise), the transition matrix (the cycle's and the
autoregression's own entries are the parameters': the body writes them), the regressors' centres and scales.

THE REGRESSORS' COLUMNS are centred on their mean when the model has a level (which takes the difference up) and divided by
a power of two near their largest entry, so that a price near 1000 keeps its float32 digits (`uc_columns`); the body gives
the level and the coefficients back in the caller's units.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr
from statespace.arith import scos, ssin
from statespace.request import (
    UCS_N, UCS_KV, UCS_K, UCS_KX, UCS_IRR, UCS_CYC, UCS_DAMP, UCS_AR, UCS_P, UCS_XS, UCS_LO, UCS_HI, UCS_EXACT, UCS_ND,
    UCS_RANK, UCS_IDLE, UCS_NQ, UCS_LOGS, UCS_HEAD,
)

#: the name codes of the parameters (statespace_member.mojo's param_names): the variances and the cycle's two; a frequency
#: seasonal's is UC_NAME_FREQ x harmonics + period; the autoregressive coefficient i is -(1 + i), a regressor's j
#: -(UC_NAME_BETA + j)
comptime UC_NAME_IRREGULAR = 0
comptime UC_NAME_LEVEL = 1
comptime UC_NAME_TREND = 2
comptime UC_NAME_SEASONAL = 3
comptime UC_NAME_CYCLE = 4
comptime UC_NAME_AR = 5
comptime UC_NAME_FREQUENCY = 6
comptime UC_NAME_DAMPING = 7
comptime UC_NAME_FREQ = Float64(1048576.0)
comptime UC_NAME_BETA = 101

comptime _TWO_PI = Float64(6.283185307179586)


struct UcParts(Copyable, Movable):
    """The components of one model (UnobservedComponents' parameters after its defaults and additions)."""
    var irregular: Bool
    var level: Bool
    var trend: Bool
    var stochastic_level: Bool
    var stochastic_trend: Bool
    var period: Int  # the dummy seasonal's, 0 none
    var stochastic_seasonal: Bool
    var freq_periods: List[Float64]
    var freq_harmonics: List[Int]
    var freq_stochastic: List[Bool]
    var cycle: Bool
    var stochastic_cycle: Bool
    var damped_cycle: Bool
    var ar: Int
    var regressors: Int
    var mle_regression: Bool
    var exact: Bool
    var shortest: Float64  # the cycle's period bounds
    var longest: Float64

    def __init__(out self):
        self.irregular = False
        self.level = False
        self.trend = False
        self.stochastic_level = False
        self.stochastic_trend = False
        self.period = 0
        self.stochastic_seasonal = False
        self.freq_periods = List[Float64]()
        self.freq_harmonics = List[Int]()
        self.freq_stochastic = List[Bool]()
        self.cycle = False
        self.stochastic_cycle = False
        self.damped_cycle = False
        self.ar = 0
        self.regressors = 0
        self.mle_regression = True
        self.exact = False
        self.shortest = 2.0
        self.longest = 0.0  # 0: no longest period

    def states(self) -> Int:
        """statsmodels' k_states before the one that does nothing (0: that one alone)."""
        var n = (1 if self.level else 0) + (1 if self.trend else 0) + max(self.period - 1, 0) + (2 if self.cycle else 0)
        for i in range(len(self.freq_harmonics)):  # small-loop(the frequency seasonals)
            n += 2 * self.freq_harmonics[i]
        return n + self.ar + (0 if self.mle_regression else self.regressors)

    def stochastic(self) -> Bool:
        """Whether a component other than the irregular one has noise."""
        if (self.level and self.stochastic_level) or (self.trend and self.stochastic_trend) or self.ar > 0:
            return True
        if (self.period >= 2 and self.stochastic_seasonal) or (self.cycle and self.stochastic_cycle):
            return True
        for i in range(len(self.freq_stochastic)):  # small-loop(the frequency seasonals)
            if self.freq_stochastic[i]:
                return True
        return False


def uc_spec_words(parts: UcParts) -> Tuple[List[Float32], List[Float64]]:
    """(the model's words, its parameters' name codes); the words' regressor columns are centred on 0 with scale 1 until
    `uc_columns`. Once per fit, over at most 16 states."""
    var states = parts.states()
    var n = max(states, 1)
    var kx = parts.regressors
    var w = List[Float32](length=UCS_HEAD + 3 * n + n * n + 2 * kx, fill=Float32(0.0))
    var h = UCS_HEAD
    var diffuse = h + n
    var noise = diffuse + n
    var f = noise + n
    var codes = List[Float64]()
    for i in range(n):
        w[noise + i] = Float32(-1.0)
        w[diffuse + i] = Float32(1.0) if states > 0 else Float32(0.0)
    if parts.irregular:
        codes.append(Float64(UC_NAME_IRREGULAR))
    var noisy = 0
    var at = 0
    if parts.level:
        w[h] = Float32(1.0)
        w[f] = Float32(1.0)
        if parts.trend:
            w[f + 1] = Float32(1.0)
        if parts.stochastic_level:
            w[noise] = Float32(len(codes))
            codes.append(Float64(UC_NAME_LEVEL))
            noisy += 1
        at += 1
    if parts.trend:
        w[f + at * n + at] = Float32(1.0)
        if parts.stochastic_trend:
            w[noise + at] = Float32(len(codes))
            codes.append(Float64(UC_NAME_TREND))
            noisy += 1
        at += 1
    if parts.period >= 2:
        w[h + at] = Float32(1.0)
        for j in range(parts.period - 1):
            w[f + at * n + at + j] = Float32(-1.0)
        for i in range(1, parts.period - 1):
            w[f + (at + i) * n + at + i - 1] = Float32(1.0)
        if parts.stochastic_seasonal:
            w[noise + at] = Float32(len(codes))
            codes.append(Float64(UC_NAME_SEASONAL))
            noisy += 1
        at += parts.period - 1
    for s in range(len(parts.freq_periods)):  # small-loop(the frequency seasonals)
        for j in range(parts.freq_harmonics[s]):  # small-loop(one seasonal's harmonics)
            var angle = Float32(_TWO_PI * Float64(j + 1) / parts.freq_periods[s])
            var c = scos(angle)
            var d = ssin(angle)
            w[h + at] = Float32(1.0)
            w[f + at * n + at] = c
            w[f + at * n + at + 1] = d
            w[f + (at + 1) * n + at] = -d
            w[f + (at + 1) * n + at + 1] = c
            if parts.freq_stochastic[s]:
                w[noise + at] = Float32(len(codes))
                w[noise + at + 1] = Float32(len(codes))
                noisy += 2
            at += 2
        if parts.freq_stochastic[s]:
            codes.append(UC_NAME_FREQ * Float64(parts.freq_harmonics[s]) + parts.freq_periods[s])
    w[UCS_CYC] = Float32(-1.0)
    if parts.cycle:
        w[UCS_CYC] = Float32(at)
        w[h + at] = Float32(1.0)
        if parts.stochastic_cycle:
            w[noise + at] = Float32(len(codes))
            w[noise + at + 1] = Float32(len(codes))
            codes.append(Float64(UC_NAME_CYCLE))
            noisy += 2
        at += 2
    w[UCS_AR] = Float32(-1.0)
    if parts.ar > 0:
        w[UCS_AR] = Float32(at)
        w[h + at] = Float32(1.0)
        w[noise + at] = Float32(len(codes))
        codes.append(Float64(UC_NAME_AR))
        noisy += 1
        for i in range(parts.ar):
            w[diffuse + at + i] = Float32(0.0)
            if i > 0:
                w[f + (at + i) * n + at + i - 1] = Float32(1.0)
        at += parts.ar
    w[UCS_XS] = Float32(-1.0)
    if kx > 0 and not parts.mle_regression:
        w[UCS_XS] = Float32(at)
        for j in range(kx):
            w[f + (at + j) * n + at + j] = Float32(1.0)
    var kv = len(codes)
    if parts.cycle:
        codes.append(Float64(UC_NAME_FREQUENCY))
        if parts.damped_cycle:
            codes.append(Float64(UC_NAME_DAMPING))
    for i in range(parts.ar):
        codes.append(-Float64(1 + i))
    w[UCS_N] = Float32(n)
    w[UCS_KV] = Float32(kv)
    w[UCS_K] = Float32(len(codes))
    if parts.mle_regression:
        for j in range(kx):
            codes.append(-Float64(UC_NAME_BETA + j))
    w[UCS_KX] = Float32(kx)
    w[UCS_IRR] = Float32(1.0) if parts.irregular else Float32(0.0)
    w[UCS_DAMP] = Float32(1.0) if parts.damped_cycle else Float32(0.0)
    w[UCS_P] = Float32(parts.ar)
    # the frequency's bounds, 2 pi over the period's
    w[UCS_LO] = Float32(_TWO_PI / parts.longest) if parts.longest > 0.0 else Float32(0.0)
    w[UCS_HI] = Float32(_TWO_PI / parts.shortest)
    w[UCS_EXACT] = Float32(1.0) if parts.exact else Float32(0.0)
    w[UCS_ND] = Float32(states - parts.ar)
    w[UCS_RANK] = w[UCS_ND]
    w[UCS_IDLE] = Float32(1.0) if (states == 0 and kx == 0) else Float32(0.0)
    w[UCS_NQ] = Float32(noisy)
    for j in range(kx):
        w[f + n * n + kx + j] = Float32(1.0)
    return (w^, codes^)


def uc_spec_whole(w: List[Float32], n: Int, k: Int, kx: Int) -> Bool:
    """Whether loaded words are a model's of n states, k parameters and kx regressors: every place in them is inside the
    states and the parameters. Once per load."""
    if len(w) < UCS_HEAD or n < 1 or n > 16 or kx < 0 or kx > 16 or len(w) != UCS_HEAD + 3 * n + n * n + 2 * kx:
        return False
    var kv = Int(w[UCS_KV])
    var p = Int(w[UCS_P])
    var cyc = Int(w[UCS_CYC])
    var ar = Int(w[UCS_AR])
    var xs = Int(w[UCS_XS])
    var searched = kv + p + ((2 if w[UCS_DAMP] != Float32(0.0) else 1) if cyc >= 0 else 0)
    if Int(w[UCS_N]) != n or Int(w[UCS_KX]) != kx or Int(w[UCS_K]) != searched or searched + (kx if xs < 0 else 0) != k:
        return False
    if kv < 0 or p < 0 or cyc + 2 > n or (p > 0 and (ar < 0 or ar + p > n)) or (xs >= 0 and xs + kx > n):
        return False
    for i in range(n):  # small-loop(the states)
        if Int(w[UCS_HEAD + 2 * n + i]) >= kv:
            return False
    return Int(w[UCS_NQ]) >= 0 and Int(w[UCS_NQ]) <= n


def uc_name(code: Float64) -> String:
    """statsmodels' name of the parameter `code` (UC_NAME_*)."""
    if code >= UC_NAME_FREQ:
        var harmonics = Int(code / UC_NAME_FREQ)
        var period = code - UC_NAME_FREQ * Float64(harmonics)
        var shown = String(Int(period)) if Float64(Int(period)) == period else String(period)
        return String("sigma2.freq_seasonal_") + shown + "(" + String(harmonics) + ")"
    var at = Int(code)
    if at <= -UC_NAME_BETA:
        return String("beta.x") + String(-at - UC_NAME_BETA + 1)
    if at < 0:
        return String("ar.L") + String(-at)
    var names: List[String] = ["sigma2.irregular", "sigma2.level", "sigma2.trend", "sigma2.seasonal", "sigma2.cycle",
                               "sigma2.ar", "frequency.cycle", "damping.cycle"]
    return names[at] if at < len(names) else String("")


def uc_centre_columns(mut w: List[Float32], raw: List[Float32], rows: Int, level: Bool):
    """The centre and scale of each regressor's column over its `rows` rows (module note), into the words; one task a
    column. Once per fit."""
    var kx = Int(w[UCS_KX])
    if kx == 0:
        return
    var n = Int(w[UCS_N])
    var centre_at = UCS_HEAD + 3 * n + n * n
    var found = List[Float32](length=2 * kx, fill=Float32(0.0))
    var src = host_list_ptr(raw)
    var dst = host_list_ptr(found)

    def column(j: Int) {imm src, imm dst, imm rows, imm kx, imm level}:
        var centre = Float32(0.0)
        if level:
            var total = Float64(0.0)
            for t in range(rows):  # native data loop (one regressor's rows, once per fit)
                total += Float64(src[unsafe_offset=t * kx + j])
            centre = Float32(total / Float64(rows))
        var largest = Float32(0.0)
        for t in range(rows):  # native data loop (one regressor's rows, once per fit)
            largest = max(largest, abs(src[unsafe_offset=t * kx + j] - centre))
        var scale = Float32(1.0)
        if largest > Float32(0.0):
            while scale < largest and scale < Float32(1.0e30):
                scale *= Float32(2.0)
            while scale > Float32(2.0) * largest and scale > Float32(1.0e-30):
                scale *= Float32(0.5)
        dst[unsafe_offset=j] = centre
        dst[unsafe_offset=kx + j] = scale

    host_parallelize(column, kx, 2 * rows * kx)
    var logs = Float64(0.0)
    for j in range(kx):  # small-loop(the regressors)
        w[centre_at + j] = found[j]
        w[centre_at + kx + j] = found[kx + j]
        var s = Float64(found[kx + j])
        while s > 1.0:  # log 2 a doubling (the scales are powers of two)
            logs += 0.6931471805599453
            s *= 0.5
        while s < 1.0:
            logs -= 0.6931471805599453
            s *= 2.0
    w[UCS_LOGS] = Float32(logs) if w[UCS_XS] >= Float32(0.0) else Float32(0.0)
    _ = len(raw)  # read through src above
    _ = len(found)


def uc_columns(w: List[Float32], raw: List[Float32], rows: Int) -> List[Float32]:
    """The regressors' rows as the body reads them: (x - centre) / scale. One task a block of rows."""
    var kx = Int(w[UCS_KX])
    var n = Int(w[UCS_N])
    var centre_at = UCS_HEAD + 3 * n + n * n
    var out = List[Float32](length=max(rows * kx, 1), fill=Float32(0.0))
    var src = host_list_ptr(raw)
    var dst = host_list_ptr(out)
    var words = host_list_ptr(w).unsafe_offset(centre_at)
    comptime BLOCK = 4096

    def block(c: Int) {imm src, imm dst, imm words, imm rows, imm kx}:
        for t in range(c * BLOCK, min(rows, (c + 1) * BLOCK)):  # native data loop (one block of rows, once per fit)
            for j in range(kx):
                var i = t * kx + j
                dst[unsafe_offset=i] = (src[unsafe_offset=i] - words[unsafe_offset=j]) / words[unsafe_offset=kx + j]

    host_parallelize(block, (rows + BLOCK - 1) // BLOCK, 2 * rows * kx)
    _ = len(raw)  # read through the pointers above
    _ = len(w)
    return out^


def uc_rank(w: List[Float32], columns: List[Float32], first: Int, rows: Int) -> Int:
    """How many of the diffuse states' directions a series of `rows` observed steps resolves: all of them, but for a state
    no observation reaches (the second state of a harmonic of half the period) or one a regressor repeats. The diffuse
    covariance's own recursion in float64, at a cycle's frequency inside its bounds; `first` the series' first row of
    `columns`. It ends at the step that resolves the last one, so its cost is about that of one step a state."""
    var n = Int(w[UCS_N])
    var nd = Int(w[UCS_ND])
    var kx = Int(w[UCS_KX])
    var xs = Int(w[UCS_XS])
    var cyc = Int(w[UCS_CYC])
    if nd == 0:
        return 0
    var f = List[Float64](length=n * n, fill=0.0)
    var p = List[Float64](length=n * n, fill=0.0)
    var h = List[Float64](length=n, fill=0.0)
    for i in range(n):
        h[i] = Float64(w[UCS_HEAD + i])
        p[i * n + i] = Float64(w[UCS_HEAD + n + i])
        for j in range(n):
            f[i * n + j] = Float64(w[UCS_HEAD + 3 * n + i * n + j])
    if cyc >= 0:
        # any frequency inside the bounds but a seasonal harmonic's gives the rank the search sees
        var angle = Float32(w[UCS_LO] + (w[UCS_HI] - w[UCS_LO]) * Float32(0.3819660112))
        var c = Float64(scos(angle))
        var s = Float64(ssin(angle))
        f[cyc * n + cyc] = c
        f[cyc * n + cyc + 1] = s
        f[(cyc + 1) * n + cyc] = -s
        f[(cyc + 1) * n + cyc + 1] = c
    # without regressor states the observation row is one row: n more steps resolve nothing new (Cayley and Hamilton)
    var steps = rows if xs >= 0 else min(rows, 2 * n)
    var m = List[Float64](length=n, fill=0.0)
    var tmp = List[Float64](length=n * n, fill=0.0)
    var found = 0
    for t in range(steps):  # driver-loop: over the diffuse steps of one model (serial by nature)
        if xs >= 0:
            for j in range(kx):
                h[xs + j] = Float64(columns[(first + t) * kx + j])
        var v = 0.0
        var reach = 0.0
        for i in range(n):
            var s = 0.0
            for j in range(n):
                s += p[i * n + j] * h[j]
            m[i] = s
            v += h[i] * s
            reach += h[i] * h[i] * p[i * n + i]
        if v > 1.0e-10 * reach and v > 1.0e-10:
            found += 1
            if found == nd:
                return nd
            for i in range(n):
                for j in range(n):
                    p[i * n + j] -= m[i] * m[j] / v
        for i in range(n):
            for j in range(n):
                var s = 0.0
                for k in range(n):
                    s += f[i * n + k] * p[k * n + j]
                tmp[i * n + j] = s
        for i in range(n):
            for j in range(n):
                var s = 0.0
                for k in range(n):
                    s += tmp[i * n + k] * f[j * n + k]
                p[i * n + j] = s
    return found
