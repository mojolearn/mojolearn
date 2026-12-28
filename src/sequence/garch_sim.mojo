# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GARCH(p, o, q) SIMULATION with normal or standardized Student-t innovations (audit-new-finance, 2026-12-06): the
element bodies of the sequence executor's ops OP_GARCH_SIM and OP_GARCH_SIM_MEAN (`apply_garch_sim`, dispatched by
sequence/dispatch.mojo in the range OP_GSIM_FIRST..OP_GSIM_LAST), the SAME function on the host executor (elements
across the host's cores, sequence/exec.mojo) and on every device (one thread per element, sequence/exec_device.mojo).
The executor bodies that stage them: sequence/garch_sim_impl.mojo.

Two modes of OP_GARCH_SIM, one element per PATH (series b, path s of S; the paths are independent: they run in
parallel, never in a serial loop; the steps of one path are a recursion, serial by nature):

  GSIM_MODE_SIMULATE  arch's `arch_model(...).simulate(params, nobs, burn)` (arch/univariate/volatility.py
      `GARCH.simulate`, power 2): the variance starts at the unconditional value omega / (1 - sum alpha - sum gamma / 2
      - sum beta) (omega when that persistence is >= 1, as arch), the first max(p, o, q) steps take it, the recursion
      runs nobs + burn steps and the first `burn` are dropped. Outputs per step: the value mu + e_t and the
      volatility sqrt(sigma2_t) (arch's `data` and `volatility`).
  GSIM_MODE_FORECAST  arch's `forecast(horizon, method='simulation', simulations=S)` from the end of the fitted sample
      (arch `GARCH._simulation_forecast`): the recursion's state is the last max(p, o, q) fitted residuals r_t = y_t -
      mu and variances sigma_t^2 (the fit's conditional volatility squared); step 1's variance is the one-step
      forecast, every later step draws. Outputs per step: the simulated value mu + e_t and its variance sigma2_t
      (arch's `simulations.values` and `simulations.residual_variances`). OP_GARCH_SIM_MEAN then folds the S paths'
      variances of each (series, step), paths ascending from +0, divided by S: arch's `forecast.variance` under
      method='simulation'.

THE RECURSION (power 2; the fit's order and the forecast's operations, sequence/garch.mojo op_garch):
  sigma2_t = omega + sum_j alpha_j e_{t-1-j}^2 + sum_j gamma_j e_{t-1-j}^2 [e_{t-1-j} < 0] + sum_j beta_j sigma2_{t-1-j}
  (each term `fma3` onto the running value, alpha then gamma then beta, j ascending), e_t = eps_t sqrt(sigma2_t).

THE INNOVATIONS (standardized: mean 0, variance 1), from the product's counter-based streams
(randstreams/stream.mojo; a draw is a pure function of (seed, stream, index), so the words do not depend on the
thread, the launch shape or the column):
  normal     eps_t = z_t, z_t = rs_normal_at(stream(b, s, GSIM_SHOCK), t)
  Student-t  eps_t = z_t sqrt((nu - 2) / V_t), V_t = rs_gamma_at(stream(b, s, GSIM_MIX), t, nu / 2, 2) ~ chi2(nu)
             (z / sqrt(V / nu) is Student-t with nu degrees of freedom, variance nu / (nu - 2); the factor sqrt((nu - 2)
             / nu) standardizes it: arch's StudentsT.simulate draws `stats.t(nu).rvs * sqrt((nu - 2) / nu)`)
  stream(b, s, purpose) = (b S + s) GSIM_PURPOSES + purpose; index t = the step (burn included in mode 0).
The draws differ from numpy's generator (a different stream): compare distributions and moments with arch, never
paths.

THE GENERAL FORM (OP_GARCH_SIM_LAW + law, one kernel a law: the law is compile-time): the draws above, and
  skewed t   w = -(1 - lambda) |x| with probability (1 - lambda) / 2, else (1 + lambda) |x|, x a standardized Student-t
             of eta degrees; eps = (w - a) / b, a and b the density's (sequence/garch.mojo `GarchDist`): Hansen's
             density in b eps + a is the t's stretched by 1 - lambda on the left and 1 + lambda on the right
  ged        eps = +- (Gamma(1 / nu))^(1 / nu) sqrt(Gamma(1 / nu) / Gamma(3 / nu)), either sign with probability 1/2
  bootstrap  eps = r_i / sigma_i, i drawn evenly from the fitted observations (FORECAST; arch's `method='bootstrap'`)
with the power (the ring holds |e|^power and sigma^power) and the regression mean (sequence/garch_spec.mojo): a SIMULATE path's values are 0 for its first max(lag) steps and mu + sum_j b_j mean(window j) + sum_k c_k x[t, k] + e_t
after them, as arch's `_simulate_mean`; a FORECAST path's starting residuals are the fit's.

Args of OP_GARCH_SIM:
  p0 params [B, width] (mu, omega, alpha[p], gamma[o], beta[q], (nu)); p1 y [B, n] and p2 sigma [B, n] (mode
  FORECAST: the fitted series and its conditional volatility); p3 values out [B S, L]; p4 volatility (SIMULATE) /
  variance (FORECAST) out [B S, L]; p5 scratch [B S, 3 GSIM_MAX_LAG]; i0 B, i1 S, i2 L (nobs / horizon), i3 p, i4 o,
  i5 q, i6 burn (SIMULATE) / n (FORECAST), i7 mode, i8 dist (sequence/garch_words.mojo GARCH_DIST_*), i9 width, i10
  the seed's low 32 bits, i11 its high 32 bits. The general form also: p7 the lag windows [lo[nl], hi[nl]]; p8 the
  regressors [burn + L, kx] (SIMULATE) or [n, kx] (FORECAST); p5's rows 3 GSIM_MAX_LAG + the longest lag; f0 the
  power, f1 nl, f2 kx, f3 the held-back observations, f4 the longest lag.
Args of OP_GARCH_SIM_MEAN: p4 the variances [B S, L], p6 out [B, L]; i0 B, i1 S, i2 L; element = b L + step.
"""
from sequence.ops import FP, Args, add, dummy_ptr, fma3, ld, mul, st, sub
from checks.numerics import ftz, identical_div, identical_exp, identical_sqrt
from core.special_scalar import special_lgamma_pos
from randstreams.stream import (
    rs_stream, rs_normal_at, rs_gamma_consts, rs_gamma_at, rs_gamma_log_at, rs_u32_at, rs_uniform_at,
)
from sequence.garch import (
    GarchDist, GarchGen, garch_from_variance, garch_regressor, garch_shock, garch_std_resid, garch_to_variance,
)
from sequence.garch_words import GARCH_DIST_GED, GARCH_DIST_NORMAL, GARCH_DIST_SKEWT, GARCH_DIST_T

#: the ops (a range of their own, after nf-leftovers-2's 7720..7729; sequence/dispatch.mojo asserts it is disjoint)
comptime OP_GARCH_SIM = 7760
comptime OP_GARCH_SIM_MEAN = 7761
#: the general form's kernels: this code + the law (sequence/garch_words.mojo GARCH_DIST_*, then GSIM_BOOTSTRAP)
comptime OP_GARCH_SIM_LAW = 7762
comptime GSIM_BOOTSTRAP = 4
#: `op_garch_sim`'s compile-time law of the plain form: normal or Student-t by the word i8
comptime GSIM_PLAIN = -1
comptime OP_GSIM_FIRST = 7760
comptime OP_GSIM_LAST = 7769

comptime GSIM_MODE_SIMULATE = 0
comptime GSIM_MODE_FORECAST = 1

#: the purposes of one path's streams
comptime GSIM_SHOCK = 0
comptime GSIM_MIX = 1
comptime GSIM_PURPOSES = 2

#: the longest lag a fit has (sequence/ops_impl.mojo `garch_impl`: at most 8 parameters, so max(p, o, q) <= 7); the
#: ring of one path holds GSIM_MAX_LAG words of e^2, of the asymmetric e^2 and of sigma2
comptime GSIM_MAX_LAG = 8


@always_inline
def gsim_stream(b: Int, s: Int, S: Int, purpose: Int) -> UInt64:
    return UInt64(b * S + s) * UInt64(GSIM_PURPOSES) + UInt64(purpose)


@always_inline
def gsim_seed(lo: Int, hi: Int) -> UInt64:
    return (UInt64(hi) << 32) | (UInt64(lo) & UInt64(0xFFFFFFFF))


@always_inline
def _shock(seed: UInt64, b: Int, s: Int, S: Int, t: Int, dist_t: Bool, nu: Float32, gd: Float32,
           gc: Float32) -> Float32:
    """The standardized innovation of step t of path (b, s) (module note)."""
    var z = rs_normal_at(rs_stream(seed, gsim_stream(b, s, S, GSIM_SHOCK)), UInt64(t), Float32(0.0), Float32(1.0))
    if not dist_t:
        return z
    var v = rs_gamma_at(rs_stream(seed, gsim_stream(b, s, S, GSIM_MIX)), UInt64(t), mul(Float32(0.5), nu),
                        Float32(2.0), gd, gc)
    return mul(z, ftz(identical_sqrt(ftz(identical_div(sub(nu, Float32(2.0)), v)))))


#: where the skewed t's side uniforms stand in a path's shock stream, past every normal's index
comptime _GSIM_SIDE: UInt64 = UInt64(1) << 40


struct GsimLaw(ImplicitlyCopyable, Movable):
    """One path's innovation law, its constants formed once before the steps."""
    var nu: Float32
    var gd: Float32
    var gc: Float32
    var dens: GarchDist
    #: the skewed t's lambda; the generalized error's half of lgamma(1 / nu) - lgamma(3 / nu)
    var side: Float32

    @always_inline
    def __init__(out self):
        self.nu = Float32(0.0)
        self.gd = Float32(0.0)
        self.gc = Float32(0.0)
        self.dens = GarchDist()
        self.side = Float32(0.0)

    @staticmethod
    @always_inline
    def of[LAW: Int](shapes: FP) -> GsimLaw:
        var made = GsimLaw()
        comptime if LAW == GARCH_DIST_T or LAW == GARCH_DIST_SKEWT:
            made.nu = ld(shapes, 0)
            var consts = rs_gamma_consts(mul(Float32(0.5), made.nu))
            made.gd = consts[0]
            made.gc = consts[1]
            comptime if LAW == GARCH_DIST_SKEWT:
                made.side = ld(shapes, 1)
                made.dens = GarchDist(made.nu, made.side)
        elif LAW == GARCH_DIST_GED:
            made.nu = ftz(identical_div(Float32(1.0), ld(shapes, 0)))
            var consts = rs_gamma_consts(made.nu)
            made.gd = consts[0]
            made.gc = consts[1]
            made.side = mul(Float32(0.5), sub(special_lgamma_pos(made.nu), special_lgamma_pos(mul(Float32(3.0), made.nu))))
        return made


@always_inline
def garch_draw[LAW: Int](seed: UInt64, b: Int, s: Int, S: Int, t: Int, law: GsimLaw) -> Float32:
    """The standardized innovation of step t of path (b, s) under a law of the general form (module note); the
    bootstrap's draws are read from the fitted series by `op_garch_sim`."""
    comptime if LAW == GARCH_DIST_SKEWT:
        var x = abs(_shock(seed, b, s, S, t, True, law.nu, law.gd, law.gc))
        var u = rs_uniform_at(rs_stream(seed, gsim_stream(b, s, S, GSIM_SHOCK)), _GSIM_SIDE + UInt64(t), Float32(0.0),
                              Float32(1.0))
        var left = sub(Float32(1.0), law.side)
        var w = mul(add(Float32(1.0), law.side), x)
        if u < mul(Float32(0.5), left):
            w = mul(Float32(0.0) - left, x)
        return ftz(identical_div(sub(w, law.dens.a), law.dens.b))
    elif LAW == GARCH_DIST_GED:
        var g = rs_gamma_log_at(rs_stream(seed, gsim_stream(b, s, S, GSIM_MIX)), UInt64(t), law.nu, law.gd, law.gc)
        var e = ftz(identical_exp(fma3(law.nu, g, law.side)))
        var word = rs_u32_at(rs_stream(seed, gsim_stream(b, s, S, GSIM_SHOCK)), UInt64(t))
        return e if (word & UInt32(1)) == UInt32(0) else Float32(0.0) - e
    else:
        return _shock(seed, b, s, S, t, LAW == GARCH_DIST_T, law.nu, law.gd, law.gc)


@always_inline
def _variance(par: FP, p: Int, o: Int, q: Int, rr: FP, ar: FP, sg: FP, t: Int, m: Int) -> Float32:
    """sigma2_t from the ring (slot (t - 1 - j) mod m holds step t - 1 - j; t >= m)."""
    var v = ld(par, 0)
    for j in range(p):  # small-loop(over the ARCH lags, at most 7)
        v = fma3(ld(par, 1 + j), ld(rr, (t - 1 - j) % m), v)
    for j in range(o):  # small-loop(over the asymmetric lags, at most 7)
        v = fma3(ld(par, 1 + p + j), ld(ar, (t - 1 - j) % m), v)
    for j in range(q):  # small-loop(over the GARCH lags, at most 7)
        v = fma3(ld(par, 1 + p + o + j), ld(sg, (t - 1 - j) % m), v)
    return v


@always_inline
def _keep[G: Bool](rr: FP, ar: FP, sg: FP, slot: Int, e: Float32, v: Float32, ge: GarchGen):
    var e2 = garch_shock[G](e, ge)
    st(rr, slot, e2)
    st(ar, slot, e2 if e < Float32(0.0) else Float32(0.0))
    st(sg, slot, v)


@always_inline
def _mean_at(y: FP, row: FP, a: Args, t: Int, x: FP) -> Float32:
    """The regression mean of observation t of the series y: mu + sum_j b_j (regressor j), j ascending."""
    var nl = Int(a.f1)
    var kx = Int(a.f2)
    var m = ld(row, 0)
    for j in range(nl + kx):  # small-loop(the mean's regressors)
        m = fma3(ld(row, 1 + j), garch_regressor(y, x, a.p7, nl, kx, t, j), m)
    return m


@always_inline
def _mean_step(ring: FP, longest: Int, row: FP, a: Args, step: Int) -> Float32:
    """`_mean_at` of a simulated path, whose last `longest` values are in `ring` (value i in slot i mod longest)."""
    var nl = Int(a.f1)
    var kx = Int(a.f2)
    var m = ld(row, 0)
    for j in range(nl):  # small-loop(the lag windows)
        var lo = Int(ld(a.p7, j))
        var hi = Int(ld(a.p7, nl + j))
        var s = Float32(0.0)
        for k in range(lo, hi):  # small-loop(one lag window)
            s = add(s, ld(ring, (step - 1 - k) % longest))
        m = fma3(ld(row, 1 + j), ftz(identical_div(s, Float32(hi - lo))), m)
    for j in range(kx):  # small-loop(the regressors)
        m = fma3(ld(row, 1 + nl + j), ld(a.p8, step * kx + j), m)
    return m


def op_garch_sim[LAW: Int](t: Int, a: Args):
    """Path t = b S + s (module note). LAW GSIM_PLAIN: the plain form; else the general form's law."""
    comptime G = LAW != GSIM_PLAIN
    var B = a.i0
    var S = a.i1
    var L = a.i2
    if t >= B * S:
        return
    var b = t // S
    var s = t - b * S
    var p = a.i3
    var o = a.i4
    var q = a.i5
    var mode = a.i7
    var dist_t = a.i8 == GARCH_DIST_T
    var width = a.i9
    var seed = gsim_seed(a.i10, a.i11)
    var m = p if p > o else o
    if q > m:
        m = q
    if m < 1:
        m = 1
    var row = a.p0.unsafe_offset(b * width)
    var mu = ld(row, 0)
    var par = row.unsafe_offset(1)
    var nu = Float32(0.0)
    var gd = Float32(0.0)
    var gc = Float32(0.0)
    var ge = GarchGen()
    var law = GsimLaw()
    var longest = 0
    var words = 3 * GSIM_MAX_LAG
    comptime if G:
        par = row.unsafe_offset(1 + Int(a.f1) + Int(a.f2))
        ge = GarchGen(a.f0, 0, dummy_ptr())
        law = GsimLaw.of[LAW](par.unsafe_offset(1 + p + o + q))
        longest = Int(a.f4)
        words += longest
    else:
        if dist_t:
            nu = ld(row, 1 + 1 + p + o + q)
            var consts = rs_gamma_consts(mul(Float32(0.5), nu))
            gd = consts[0]
            gc = consts[1]
    var ring = a.p5.unsafe_offset(t * words)
    var rr = ring
    var ar = ring.unsafe_offset(GSIM_MAX_LAG)
    var sg = ring.unsafe_offset(2 * GSIM_MAX_LAG)
    var out_v = a.p3.unsafe_offset(t * L)
    var out_s = a.p4.unsafe_offset(t * L)
    if mode == GSIM_MODE_SIMULATE:
        var burn = a.i6
        # arch: the unconditional variance when the persistence is below one, else omega
        var pers = Float32(0.0)
        for j in range(p):  # small-loop(over the ARCH lags)
            pers = add(pers, ld(par, 1 + j))
        for j in range(o):  # small-loop(over the asymmetric lags)
            pers = fma3(Float32(0.5), ld(par, 1 + p + j), pers)
        for j in range(q):  # small-loop(over the GARCH lags)
            pers = add(pers, ld(par, 1 + p + o + j))
        var omega = ld(par, 0)
        var init = omega
        if sub(Float32(1.0), pers) > Float32(0.0):
            init = ftz(identical_div(omega, sub(Float32(1.0), pers)))
        for step in range(L + burn):  # small-loop(over one path's steps: a recursion, serial by nature)
            var v = init
            if step >= m:
                v = _variance(par, p, o, q, rr, ar, sg, step, m)
            var vol = ftz(identical_sqrt(garch_to_variance[G](v, ge)))
            var eps = Float32(0.0)
            comptime if G:
                eps = garch_draw[LAW](seed, b, s, S, step, law)
            else:
                eps = _shock(seed, b, s, S, step, dist_t, nu, gd, gc)
            var e = mul(eps, vol)
            _keep[G](rr, ar, sg, step % m, e, v, ge)
            var value = mu
            comptime if G:
                # arch's `_simulate_mean`: 0 for the first longest-lag steps, then the mean of the path's own values
                value = Float32(0.0)
                if step >= longest:
                    value = add(_mean_step(ring.unsafe_offset(3 * GSIM_MAX_LAG), longest, row, a, step), e)
                if longest > 0:
                    st(ring, 3 * GSIM_MAX_LAG + step % longest, value)
            else:
                value = add(mu, e)
            if step >= burn:
                st(out_v, step - burn, value)
                st(out_s, step - burn, vol)
        return
    # GSIM_MODE_FORECAST: the ring from the last m fitted residuals and variances, chronological; step k of the
    # forecast is ring step m + k
    var n = a.i6
    var y = a.p1.unsafe_offset(b * n)
    var sig = a.p2.unsafe_offset(b * n)
    for j in range(m):  # small-loop(over the m starting lags)
        var i = n - m + j
        var center = mu
        comptime if G:
            center = _mean_at(y, row, a, i, a.p8)
        var r = sub(ld(y, i), center)
        var sd = ld(sig, i)
        _keep[G](rr, ar, sg, j, r, garch_from_variance[G](mul(sd, sd), ge), ge)
    for k in range(L):  # small-loop(over one path's horizon: a recursion, serial by nature)
        var step = m + k
        var v = _variance(par, p, o, q, rr, ar, sg, step, m)
        var variance = garch_to_variance[G](v, ge)
        var eps = Float32(0.0)
        comptime if LAW == GSIM_BOOTSTRAP:
            # a fitted observation's standardized residual, the observation drawn evenly
            var hold = Int(a.f3)
            var word = rs_u32_at(rs_stream(seed, gsim_stream(b, s, S, GSIM_SHOCK)), UInt64(k))
            var i = hold + Int((UInt64(word) * UInt64(n - hold)) >> 32)
            eps = garch_std_resid(sub(ld(y, i), _mean_at(y, row, a, i, a.p8)), ld(sig, i))
        elif G:
            eps = garch_draw[LAW](seed, b, s, S, k, law)
        else:
            eps = _shock(seed, b, s, S, k, dist_t, nu, gd, gc)
        var e = mul(eps, ftz(identical_sqrt(variance)))
        _keep[G](rr, ar, sg, step % m, e, v, ge)
        # (a forecast's paths: the value about the mean's constant; the caller reads the variances)
        st(out_v, k, add(mu, e))
        st(out_s, k, variance)


def op_garch_sim_mean(t: Int, a: Args):
    """Element t = b L + step: the mean over the S paths of that step's variance, paths ascending from +0."""
    var B = a.i0
    var S = a.i1
    var L = a.i2
    if t >= B * L:
        return
    var b = t // L
    var k = t - b * L
    var acc = Float32(0.0)
    for s in range(S):  # small-loop(over the paths of one (series, step), ascending: the fixed fold order)
        acc = add(acc, ld(a.p4, (b * S + s) * L + k))
    st(a.p6, t, ftz(identical_div(acc, Float32(S))))


@always_inline
def apply_garch_sim[OP: Int](t: Int, a: Args):
    comptime if OP == OP_GARCH_SIM:
        op_garch_sim[GSIM_PLAIN](t, a)
    elif OP >= OP_GARCH_SIM_LAW and OP <= OP_GARCH_SIM_LAW + GSIM_BOOTSTRAP:
        op_garch_sim[OP - OP_GARCH_SIM_LAW](t, a)
    elif OP == OP_GARCH_SIM_MEAN:
        op_garch_sim_mean(t, a)
