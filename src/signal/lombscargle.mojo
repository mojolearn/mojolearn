# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GENERALIZED LOMB-SCARGLE PERIODOGRAM over float64 words (lane new-signal, 2026-12-06): scipy.signal.lombscargle
(x, y, freqs, precenter=False, normalize=False, *, weights=None, floating_mean=False), statement for statement where
SciPy states it (scipy 1.15, its equation numbers), with astropy's best-fit model and false-alarm probability. One body
for the host cores (signal/host/ls_host.mojo) and every device (signal/device/ls_device.mojo); float64 WORDS
(core/d64_words.mojo) because times are large and the phase w t needs every bit a double has.

FREQUENCY UNITS (an easy source of plausible wrong answers): SciPy's `freqs` are ANGULAR frequencies (radians per
unit of x: w = 2 pi f); astropy's are cycles per unit of x. `frequency_unit` names the choice ('angular', SciPy's and
the default; 'cycles'); the phase is then
    angular:  w t      = pi (w t / pi)   -> cos(pi u), sin(pi u) at u = (w t) / pi  (`dcospi` / `dsinpi`)
    cycles:   2 pi f t = pi (2 f t)      -> u = 2 f t (exact doubling; the reduction of `dcospi` is exact)

THE ESTIMATE, per frequency (`ls_freq_unit`; the frequencies are independent units), weights w normalised to sum 1
(times 1 / sum w, SciPy's form), y centred first when precenter (y - mean y):
  pass 1 (c = cos w t, s = sin w t, sums over the observations ascending):
      CC = sum w c^2, CS = sum w c s, SS = 1 - CC;  floating_mean: C = sum w c, S = sum w s, CC -= C^2, SS -= S^2,
      CS -= C S
  tau = atan2(2 CS, CC - SS) / 2: taken as cos tau, sin tau by the half angle of (cos 2 tau, sin 2 tau) =
      (CC - SS, 2 CS) / r, r = hypot (atan2's range (-pi, pi] puts tau in (-pi/2, pi/2]: cos tau >= 0, sin tau with
      the sign of sin 2 tau); for cos 2 tau >= 0 cos tau = sqrt((1 + cos 2 tau) / 2), sin tau = sin 2 tau / (2 cos
      tau), else sin tau = +-sqrt((1 - cos 2 tau) / 2), cos tau = |sin 2 tau / (2 sin tau)| (no radicand cancels).
      SciPy rounds tau and evaluates cos(w t - tau); here the
      rotation c' = c cos tau + s sin tau, s' = s cos tau - c sin tau: the same quantity, its own rounding (the fixture
      tolerance says so).
  pass 2: YC = sum w y c', YS = sum w y s', CC = sum w c'^2, SS = 1 - CC; floating_mean: C = sum w c', S = sum w s',
      YC -= Y C, YS -= Y S, CC -= C^2, SS -= S^2 (Y = sum w y)
  CC, SS below epsneg (2^-53) are set to epsneg; a = YC / CC, b = YS / SS;
  'power' (normalize=False):     2 (a YC + b YS) x (N / 4)
  'normalize' (normalize=True):  2 (a YC + b YS) x (0.5 / YY),  YY = sum w y y (- Y^2 with floating_mean)
  'amplitude':                   (a + i b) e^{i tau}  (complex: (re, im) words)
THE MODEL at one frequency (astropy LombScargle.model): y(t) = a c'(t) + b s'(t) + offset, offset = Y - a C - b S with
floating_mean (else 0), plus mean(y) when precenter.
THE FALSE-ALARM PROBABILITY (astropy.timeseries _statistics, normalization 'standard' = SciPy's 'normalize' with
floating_mean=True): N observations, NH = N - 1, NK = N - 3, fap_single(z) = (1 - z)^(NK / 2);
  'single' fap_single; 'naive' 1 - (1 - fap_single)^(fmax T) as -expm1(fmax T log1p(-fap_single)),
  T = max x - min x; 'davies' fap_single + tau; 'baluev' 1 - (1 - fap_single) exp(-tau) as -expm1(-tau) +
  fap_single exp(-tau) (astropy's forms; core/special_d64.mojo `sd_log1p_core` / `sd_expm1_core`, the one float64
  log1p / expm1); tau = gamma(NH) W (1 - z)^((NK - 1) / 2) sqrt(NH z / 2), W = fmax Teff,
  Teff = sqrt(4 pi Dt), Dt the weighted variance of x (weights 1 / dy^2), gamma(N) = sqrt(2 / N) exp(lgamma(N / 2) -
  lgamma((N - 1) / 2)); fmax in cycles (an angular fmax is divided by 2 pi).
  The other normalizations (Baluev 2008, MNRAS 385, 1279, Table 1, in astropy's constants):
  'model' z / (1 - z):  fap_single (1 + z)^(-NK / 2), tau gamma(NK) W (1 + z)^(-NK / 2) sqrt(NK z / 2)
  'log' -ln(1 - z):     exp(-NK z / 2),               gamma(NK) W exp(-z (NK - 1/2) / 2) sqrt(NK sinh(z / 2))
  'psd' z YY sum(1 / dy^2) / 2:  exp(-z),             W exp(-z) sqrt(z)
  'bootstrap' counts resampled series instead (signal/ls_bootstrap.mojo).
THE PREPARATION (`ls_prep`, once per call: the weights' sum, the mean, Y, YY, the time span and variance) is a fixed-
order pass over the observations, serial by nature (one unit; O(N) against the frequencies' O(N F)).
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_SIGN, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dlt, dle, dgt,
    dge, deq, dneg, dabs, dfrom_int, dmax, dmin,
)
from core.d64_math import D64_PI, dsinpi, dcospi, dpow, dlgamma
from core.special_d64 import sd_expm1_core, sd_log1p_core
from signal.design_words import DW

comptime LS_UNIT_ANGULAR = 0
comptime LS_UNIT_CYCLES = 1
comptime LS_NORM_POWER = 0
comptime LS_NORM_NORMALIZE = 1
comptime LS_NORM_AMPLITUDE = 2
comptime LS_FAP_BALUEV = 0
comptime LS_FAP_DAVIES = 1
comptime LS_FAP_NAIVE = 2
comptime LS_FAP_SINGLE = 3
comptime LS_FAP_BOOTSTRAP = 4  # signal/ls_bootstrap.mojo
#: the false-alarm probability's normalizations of a power (astropy's names)
comptime LS_NORM_FAP_STANDARD = 0
comptime LS_NORM_FAP_MODEL = 1
comptime LS_NORM_FAP_LOG = 2
comptime LS_NORM_FAP_PSD = 3

#: the preparation's scalar words (`ls_prep`): Y, YY, mean y, sum w (raw), Dt, min x, max x
comptime LS_SCAL_Y = 0
comptime LS_SCAL_YY = 1
comptime LS_SCAL_MEAN = 2
comptime LS_SCAL_DT = 3
comptime LS_SCAL_TMIN = 4
comptime LS_SCAL_TMAX = 5
comptime LS_SCAL_WORDS = 6

comptime _EPSNEG = UInt64(0x3CA0000000000000)  # 2^-53, numpy finfo(float64).epsneg
comptime LS_EPSNEG = _EPSNEG
comptime _QUARTER = UInt64(0x3FD0000000000000)
comptime _FOUR = UInt64(0x4010000000000000)
#: the model's fit words (`ls_model_fit_unit`): a, b, cos tau, sin tau, the offset
comptime LS_FIT_WORDS = 5


@always_inline
def ls_phase(freq: D64, t: D64, unit: Int) -> D64:
    """u with phase = pi u (module note: FREQUENCY UNITS)."""
    if unit == LS_UNIT_CYCLES:
        return dmul(dmul(D64_TWO, freq), t)
    return ddiv(dmul(freq, t), D64_PI)


@always_inline
def ls_raw_weight(w_in: DW, i: Int, has_w: Bool, dy_form: Bool) -> D64:
    """Observation i's raw weight: 1 (none), the caller's weight, or 1 / dy^2 (astropy's uncertainties, the FAP)."""
    if not has_w:
        return D64_ONE
    if dy_form:
        return ddiv(D64_ONE, dmul(w_in[unsafe_offset=i], w_in[unsafe_offset=i]))
    return w_in[unsafe_offset=i]


def ls_prep(x: DW, y: DW, w_in: DW, has_w: Bool, dy_form: Bool, n: Int, precenter: Bool, floating: Bool, w: DW,
            yc: DW, wy: DW, scal: DW):
    """The normalised weights (w_i x (1 / sum w)), the (centred) y, w y, and the scalars LS_SCAL_* (module note:
    THE PREPARATION). Serial by nature (fixed-order sums)."""
    var sw = D64_ZERO
    var sy = D64_ZERO
    var tmin = x[unsafe_offset=0]
    var tmax = x[unsafe_offset=0]
    for i in range(n):  # the observations, ascending
        sw = dadd(sw, ls_raw_weight(w_in, i, has_w, dy_form))
        sy = dadd(sy, y[unsafe_offset=i])
        tmin = dmin(tmin, x[unsafe_offset=i])
        tmax = dmax(tmax, x[unsafe_offset=i])
    var inv = ddiv(D64_ONE, sw)
    var mean = ddiv(sy, dfrom_int(n))
    var big_y = D64_ZERO
    var yy = D64_ZERO
    var tbar = D64_ZERO
    for i in range(n):  # the observations, ascending
        var wi = dmul(ls_raw_weight(w_in, i, has_w, dy_form), inv)
        var yi = dsub(y[unsafe_offset=i], mean) if precenter else y[unsafe_offset=i]
        w[unsafe_offset=i] = wi
        yc[unsafe_offset=i] = yi
        wy[unsafe_offset=i] = dmul(wi, yi)
        big_y = dadd(big_y, wy[unsafe_offset=i])
        yy = dadd(yy, dmul(wy[unsafe_offset=i], yi))
        tbar = dadd(tbar, dmul(wi, x[unsafe_offset=i]))
    if floating:
        yy = dsub(yy, dmul(big_y, big_y))
    var dt = D64_ZERO
    for i in range(n):  # the weighted variance of x, ascending
        var d = dsub(x[unsafe_offset=i], tbar)
        dt = dadd(dt, dmul(w[unsafe_offset=i], dmul(d, d)))
    scal[unsafe_offset=LS_SCAL_Y] = big_y
    scal[unsafe_offset=LS_SCAL_YY] = yy
    scal[unsafe_offset=LS_SCAL_MEAN] = mean
    scal[unsafe_offset=LS_SCAL_DT] = dt
    scal[unsafe_offset=LS_SCAL_TMIN] = tmin
    scal[unsafe_offset=LS_SCAL_TMAX] = tmax


struct LsFit(ImplicitlyCopyable, Movable):
    """The fit at one frequency: a, b, YC, YS, the rotation (cos tau, sin tau), C', S' (pass 2's sums)."""
    var a: D64
    var b: D64
    var yc: D64
    var ys: D64
    var ct: D64
    var st: D64
    var c2: D64
    var s2: D64

    def __init__(out self):
        self.a = D64_ZERO
        self.b = D64_ZERO
        self.yc = D64_ZERO
        self.ys = D64_ZERO
        self.ct = D64_ONE
        self.st = D64_ZERO
        self.c2 = D64_ZERO
        self.s2 = D64_ZERO


@always_inline
def ls_rotation(cc: D64, ss: D64, cs: D64) -> Tuple[D64, D64]:
    """cos tau and sin tau of pass 1's sums (module note: THE ESTIMATE); (1, 0) where they name no angle."""
    var a2 = dmul(D64_TWO, cs)
    var b2 = dsub(cc, ss)
    var r = dsqrt(dadd(dmul(a2, a2), dmul(b2, b2)))
    if deq(r, D64_ZERO):
        return (D64_ONE, D64_ZERO)
    var cos2 = ddiv(b2, r)
    var sin2 = ddiv(a2, r)
    # AUDIT FIX (audit-new-signal, 2026-12-06): each branch takes the root whose radicand has no cancellation.
    # Before, cos tau was always sqrt((1 + cos 2tau) / 2): near 2 tau = +-pi that radicand cancels, and cos tau
    # lost up to half its digits (1e-8 relative at 2 tau = pi - 1e-4). tau in (-pi/2, pi/2] (atan2's range):
    # cos tau >= 0, sin tau has the sign of sin 2tau (of a2, -0 included: atan2(-0, x < 0) = -pi).
    if dge(cos2, D64_ZERO):
        var ct = dsqrt(dmul(dadd(D64_ONE, cos2), D64_HALF))
        return (ct, ddiv(sin2, dmul(D64_TWO, ct)))
    var sa = dsqrt(dmul(dsub(D64_ONE, cos2), D64_HALF))
    var st = dneg(sa) if (a2 & D64_SIGN) != 0 else sa
    return (dabs(ddiv(sin2, dmul(D64_TWO, st))), st)


def ls_fit(freq: D64, x: DW, w: DW, wy: DW, n: Int, unit: Int, floating: Bool, big_y: D64) -> LsFit:
    """The two passes at one frequency (module note: THE ESTIMATE)."""
    var cc = D64_ZERO
    var cs = D64_ZERO
    var c1 = D64_ZERO
    var s1 = D64_ZERO
    for i in range(n):  # pass 1, the observations ascending
        var u = ls_phase(freq, x[unsafe_offset=i], unit)
        var c = dcospi(u)
        var s = dsinpi(u)
        var wc = dmul(w[unsafe_offset=i], c)
        cc = dadd(cc, dmul(wc, c))
        cs = dadd(cs, dmul(wc, s))
        if floating:
            c1 = dadd(c1, wc)
            s1 = dadd(s1, dmul(w[unsafe_offset=i], s))
    var ss = dsub(D64_ONE, cc)
    if floating:
        cc = dsub(cc, dmul(c1, c1))
        ss = dsub(ss, dmul(s1, s1))
        cs = dsub(cs, dmul(c1, s1))
    var f = LsFit()
    var turn = ls_rotation(cc, ss, cs)
    f.ct = turn[0]
    f.st = turn[1]
    var yc = D64_ZERO
    var ys = D64_ZERO
    var cc2 = D64_ZERO
    var c2 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(n):  # pass 2, the observations ascending
        var u = ls_phase(freq, x[unsafe_offset=i], unit)
        var c = dcospi(u)
        var s = dsinpi(u)
        var cr = dadd(dmul(c, f.ct), dmul(s, f.st))
        var sr = dsub(dmul(s, f.ct), dmul(c, f.st))
        yc = dadd(yc, dmul(wy[unsafe_offset=i], cr))
        ys = dadd(ys, dmul(wy[unsafe_offset=i], sr))
        var wc = dmul(w[unsafe_offset=i], cr)
        cc2 = dadd(cc2, dmul(wc, cr))
        if floating:
            c2 = dadd(c2, wc)
            s2 = dadd(s2, dmul(w[unsafe_offset=i], sr))
    var ss2 = dsub(D64_ONE, cc2)
    if floating:
        yc = dsub(yc, dmul(big_y, c2))
        ys = dsub(ys, dmul(big_y, s2))
        cc2 = dsub(cc2, dmul(c2, c2))
        ss2 = dsub(ss2, dmul(s2, s2))
    if dlt(cc2, _EPSNEG):
        cc2 = _EPSNEG
    if dlt(ss2, _EPSNEG):
        ss2 = _EPSNEG
    f.a = ddiv(yc, cc2)
    f.b = ddiv(ys, ss2)
    f.yc = yc
    f.ys = ys
    f.c2 = c2
    f.s2 = s2
    return f


def ls_freq_unit(j: Int, freqs: DW, x: DW, w: DW, wy: DW, n: Int, unit: Int, floating: Bool, norm: Int, scal: DW,
                 dst: DW):
    """Frequency j's periodogram word (two words (re, im) for 'amplitude') into dst."""
    var fit = ls_fit(freqs[unsafe_offset=j], x, w, wy, n, unit, floating, scal[unsafe_offset=LS_SCAL_Y])
    if norm == LS_NORM_AMPLITUDE:
        dst[unsafe_offset=2 * j] = dsub(dmul(fit.a, fit.ct), dmul(fit.b, fit.st))
        dst[unsafe_offset=2 * j + 1] = dadd(dmul(fit.a, fit.st), dmul(fit.b, fit.ct))
        return
    var p = dmul(D64_TWO, dadd(dmul(fit.a, fit.yc), dmul(fit.b, fit.ys)))
    if norm == LS_NORM_POWER:
        dst[unsafe_offset=j] = dmul(p, dmul(dfrom_int(n), _QUARTER))
    else:
        dst[unsafe_offset=j] = dmul(p, ddiv(D64_HALF, scal[unsafe_offset=LS_SCAL_YY]))


def ls_model_fit_unit(freq: D64, x: DW, w: DW, wy: DW, n: Int, unit: Int, floating: Bool, precenter: Bool, scal: DW,
                      fw: DW):
    """The fit at the model's one frequency and its offset into fw[0 .. LS_FIT_WORDS) (a, b, cos tau, sin tau,
    offset): ONE unit per call, read by every `ls_model_point` (AUDIT FIX, audit-new-signal: the device's model
    kernel recomputed this O(N) fit in every thread, O(N M) for M fit times; now one launch of one thread)."""
    var fit = ls_fit(freq, x, w, wy, n, unit, floating, scal[unsafe_offset=LS_SCAL_Y])
    fw[unsafe_offset=0] = fit.a
    fw[unsafe_offset=1] = fit.b
    fw[unsafe_offset=2] = fit.ct
    fw[unsafe_offset=3] = fit.st
    fw[unsafe_offset=4] = ls_model_offset(fit, floating, precenter, scal)


@always_inline
def ls_model_point(i: Int, freq: D64, t_fit: DW, unit: Int, fw: DW, dst: DW):
    """Model word i at time t_fit[i]: a c' + b s' + offset (module note: THE MODEL), the fit words `fw` of
    `ls_model_fit_unit`."""
    var u = ls_phase(freq, t_fit[unsafe_offset=i], unit)
    var c = dcospi(u)
    var s = dsinpi(u)
    var cr = dadd(dmul(c, fw[unsafe_offset=2]), dmul(s, fw[unsafe_offset=3]))
    var sr = dsub(dmul(s, fw[unsafe_offset=2]), dmul(c, fw[unsafe_offset=3]))
    dst[unsafe_offset=i] = dadd(dadd(dmul(fw[unsafe_offset=0], cr), dmul(fw[unsafe_offset=1], sr)), fw[unsafe_offset=4])


def ls_model_offset(fit: LsFit, floating: Bool, precenter: Bool, scal: DW) -> D64:
    """Y - a C' - b S' with floating_mean (else 0), plus mean(y) when precenter."""
    var off = D64_ZERO
    if floating:
        off = dsub(dsub(scal[unsafe_offset=LS_SCAL_Y], dmul(fit.a, fit.c2)), dmul(fit.b, fit.s2))
    if precenter:
        off = dadd(off, scal[unsafe_offset=LS_SCAL_MEAN])
    return off


def ls_gamma(nn: Int) -> D64:
    """astropy `_gamma(N)`: sqrt(2 / N) exp(lgamma(N / 2) - lgamma((N - 1) / 2))."""
    var n = dfrom_int(nn)
    var g = dsub(dlgamma(dmul(n, D64_HALF)), dlgamma(dmul(dsub(n, D64_ONE), D64_HALF)))
    return dmul(dsqrt(ddiv(D64_TWO, n)), dexp(g))


@always_inline
def ls_fap_point(z: D64, n: Int, method: Int, norm: Int, w_eff: D64, n_eff: D64, gam: D64) -> D64:
    """The false-alarm probability of power z in the normalization `norm` (LS_NORM_FAP_*, module note); w_eff = fmax Teff,
    n_eff = fmax T, gam = `ls_fap_scal_unit`'s."""
    var nh = dfrom_int(n - 1)
    var nk = dfrom_int(n - 3)
    var half_nk = dmul(D64_HALF, nk)
    var fap_s: D64
    if norm == LS_NORM_FAP_STANDARD:
        fap_s = dpow(dsub(D64_ONE, z), half_nk)
    elif norm == LS_NORM_FAP_MODEL:
        fap_s = dpow(dadd(D64_ONE, z), dneg(half_nk))
    elif norm == LS_NORM_FAP_LOG:
        fap_s = dexp(dneg(dmul(half_nk, z)))
    else:
        fap_s = dexp(dneg(z))
    if method == LS_FAP_SINGLE:
        return fap_s
    if method == LS_FAP_NAIVE:
        # astropy's form: -expm1(n_eff log1p(-fap_s)) (AUDIT FIX, audit-new-signal: was 1 - exp(n_eff log(1 -
        # fap_s)) with a first-order switch below n_eff fap_s = 1e-8, which lost eps / fap_s of relative accuracy in
        # log(1 - fap_s) above the switch: 2.5e-9 at fap_s = 4e-8)
        return dneg(sd_expm1_core(dmul(n_eff, sd_log1p_core(dneg(fap_s)))))
    var falls: D64  # tau's falling factor, and the square of its rising one
    var rises: D64
    if norm == LS_NORM_FAP_STANDARD:
        falls = dpow(dsub(D64_ONE, z), dmul(D64_HALF, dsub(nk, D64_ONE)))
        rises = dmul(dmul(D64_HALF, nh), z)
    elif norm == LS_NORM_FAP_MODEL:
        falls = fap_s
        rises = dmul(half_nk, z)
    elif norm == LS_NORM_FAP_LOG:
        var a = dmul(D64_HALF, z)
        falls = dexp(dneg(dmul(a, dsub(nk, D64_HALF))))
        rises = dmul(half_nk, dsub(sd_expm1_core(a), sd_expm1_core(dneg(a))))  # NK sinh(z / 2)
    else:
        falls = fap_s
        rises = z
    var tau = dmul(dmul(dmul(gam, w_eff), falls), dsqrt(rises))
    if method == LS_FAP_DAVIES:
        return dadd(fap_s, tau)
    # astropy's form: -expm1(-tau) + fap_s exp(-tau) (AUDIT FIX: was 1 - (1 - fap_s) exp(-tau), which cancels for a
    # small tau and fap_s)
    var e = dexp(dneg(tau))
    return dadd(dneg(sd_expm1_core(dneg(tau))), dmul(fap_s, e))


def ls_fap_scal_unit(fmax: D64, unit: Int, n: Int, norm: Int, scal: DW, fw: DW):
    """The false-alarm probability's per-call words into fw (the fit words' slot): W = fmax Teff, fmax T (fmax in
    cycles: an angular fmax divided by 2 pi) and gamma(N - 1) ('model' and 'log': gamma(N - 3); 'psd': 1).
    ONE unit per call (AUDIT FIX, audit-new-signal: the device recomputed the two lgammas, exp and sqrt in every thread)."""
    var fm = fmax if unit == LS_UNIT_CYCLES else ddiv(fmax, dmul(D64_TWO, D64_PI))
    var teff = dsqrt(dmul(dmul(_FOUR, D64_PI), scal[unsafe_offset=LS_SCAL_DT]))
    var span = dsub(scal[unsafe_offset=LS_SCAL_TMAX], scal[unsafe_offset=LS_SCAL_TMIN])
    fw[unsafe_offset=0] = dmul(fm, teff)
    fw[unsafe_offset=1] = dmul(fm, span)
    var gam = D64_ONE
    if norm == LS_NORM_FAP_STANDARD:
        gam = ls_gamma(n - 1)
    elif norm != LS_NORM_FAP_PSD:
        gam = ls_gamma(n - 3) if n > 4 else D64_ZERO  # (gamma(1) = 0: lgamma's pole at 0)
    fw[unsafe_offset=2] = gam
