# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Stochastic differential equation paths (lane nf-montecarlo, 2026-12-01): geometric Brownian motion, the
Ornstein-Uhlenbeck process and the Heston model, by Euler-Maruyama, Milstein or the exact scheme where one exists.
One path is one unit: the device runs one thread per path (mcrisk/kernels.mojo), the host column contiguous path
ranges per core (mcrisk/host_run.mojo), both through `sde_path_unit`.

THE DRAWS (mcrisk/streams.mojo, purpose MC_PURPOSE_PATH, unit = the path index): a one-factor model (GBM, OU) reads
normal number k of the path at step k (`mc_normal_at` layout: block k // 2, half k % 2; the pair is fetched once per
two steps); the Heston model reads block k at step k, both halves: z1 = the first, the variance's independent part
the second, z2 = rho z1 + sqrt(1 - rho^2) z'. So path p, step k reads the same words on every device and core count,
and a re-run with the same random_state gives the same paths.

THE SCHEMES (x the state, dt the step, z the step's normal; every product pinned, every sum in the written order):
  GBM     euler     x + (mu x) dt + (sigma x)(sqrt(dt) z)
          milstein  euler + (sigma^2 dt / 2) x (z^2 - 1)
          exact     x exp((mu - sigma^2 / 2) dt + sigma sqrt(dt) z)
  OU      euler     x + kappa (theta - x) dt + (sigma sqrt(dt)) z      (milstein is the same scheme: additive noise)
          exact     theta + (x - theta) e^{-kappa dt} + sigma sqrt((1 - e^{-2 kappa dt}) / (2 kappa)) z
  Heston  euler     full truncation, v+ = max(v, 0) (TIE RULE: v == 0 gives +0):
                    S' = S + (mu S) dt + (sqrt(v+) S)(sqrt(dt) z1)
                    v' = v + kappa (theta - v+) dt + (xi sqrt(v+))(sqrt(dt) z2)
          milstein  euler + (v+ dt / 2) S (z1^2 - 1) on S and + (xi^2 dt / 4)(z2^2 - 1) on v
The per-call constants (dt, sqrt(dt), the exact-scheme drift and volatility, the OU decay and spread,
sqrt(1 - rho^2)) are computed ONCE per call by `sde_params` on the host and handed to every unit: no unit
recomputes them and both columns read the same words. Where a setting lies on the device, one thread computes them there
in the same way (`sde_settings_unit`) before the paths' launch.
"""
from std.memory import bitcast
from core.d64_words import ddiv, dfrom_f32, dfrom_int, dto_f32
from mcrisk.arith import FPtr, mc_m, mc_nan, mc_q, mc_a, mc_s, mc_exp, mc_sqrt, mc_pos
from mcrisk.streams import McSeed, mc_normal_pair, MC_PURPOSE_PATH

comptime SDE_GBM = 0
comptime SDE_OU = 1
comptime SDE_HESTON = 2

comptime SDE_EULER = 0
comptime SDE_MILSTEIN = 1
comptime SDE_EXACT = 2


@fieldwise_init
struct SdeParams(Copyable, Movable):
    """The per-call words of an SDE simulation (module docstring)."""
    var model: Int
    var method: Int
    var n_steps: Int
    var x0: Float32
    var v0: Float32
    var mu: Float32
    var sigma: Float32
    var kappa: Float32
    var theta: Float32
    var xi: Float32
    var rho: Float32
    var dt: Float32
    var sqdt: Float32       # sqrt(dt)
    var rho_c: Float32      # sqrt(1 - rho^2)
    var drift_x: Float32    # GBM exact: (mu - sigma^2 / 2) dt
    var vol_x: Float32      # GBM exact: sigma sqrt(dt); OU euler: sigma sqrt(dt)
    var half_s2dt: Float32  # GBM milstein: sigma^2 dt / 2; Heston milstein on v: xi^2 dt / 4
    var decay: Float32      # OU exact: e^{-kappa dt}
    var ou_sd: Float32      # OU exact: sigma sqrt((1 - e^{-2 kappa dt}) / (2 kappa))


#: the float32 words of a run whose settings lie on the device: the nine settings, then the constants made of them, in the
#: order of SdeParams from x0 on (`sde_settings_unit` writes them, `sde_params_of` reads them)
comptime SDE_SETTINGS = 9
comptime SDE_WORDS = 16


@always_inline
def sde_dims(model: Int) -> Int:
    return 2 if model == SDE_HESTON else 1


@always_inline
def sde_params(model: Int, method: Int, n_steps: Int, x0: Float32, v0: Float32, mu: Float32, sigma: Float32,
               kappa: Float32, theta: Float32, xi: Float32, rho: Float32, dt: Float32) -> SdeParams:
    """The per-call constants, once (module docstring)."""
    var sqdt = mc_sqrt(dt)
    var rho_c = mc_sqrt(mc_s(Float32(1), mc_m(rho, rho)))
    var s2 = mc_m(sigma, sigma)
    var drift_x = mc_m(mc_s(mu, mc_m(Float32(0.5), s2)), dt)
    var vol_x = mc_m(sigma, sqdt)
    var half = mc_m(mc_m(Float32(0.5), s2), dt)
    if model == SDE_HESTON:
        half = mc_m(mc_m(Float32(0.25), mc_m(xi, xi)), dt)
    var decay = mc_exp(-mc_m(kappa, dt))
    var ou_sd = Float32(0)
    if model == SDE_OU and kappa > Float32(0):
        var var_ = mc_q(mc_s(Float32(1), mc_m(decay, decay)), mc_m(Float32(2), kappa))
        ou_sd = mc_m(sigma, mc_sqrt(var_))
    return SdeParams(model, method, n_steps, x0, v0, mu, sigma, kappa, theta, xi, rho, dt, sqdt, rho_c, drift_x, vol_x,
                     half, decay, ou_sd)


@always_inline
def _outside(x: Float32, least: Int) -> Bool:
    """Whether a setting is outside its range, by its word: not finite; with `least` 1 below 0; with 2 not above 0."""
    var b = bitcast[DType.uint32](x)
    var size = b & UInt32(0x7FFFFFFF)
    if size >= UInt32(0x7F800000):
        return True
    if least == 0:
        return False
    if size == UInt32(0):
        return least == 2
    return size != b


@always_inline
def sde_settings_unit(w: FPtr, model: Int, method: Int, n_steps: Int, horizon: Bool):
    """The SDE_WORDS words of a run whose settings lie on the device, from the first nine: `sde_params` there. `horizon`:
    word 8 is the horizon T and not the step, which is T / n_steps in float64 rounded once, as the entry makes it. A
    setting outside its range (mcrisk/mcrisk_run.mojo `mcrisk_sde_check`'s) makes every state of every path NaN."""
    var x0 = w[unsafe_offset=0]
    var v0 = w[unsafe_offset=1]
    var mu = w[unsafe_offset=2]
    var sigma = w[unsafe_offset=3]
    var kappa = w[unsafe_offset=4]
    var theta = w[unsafe_offset=5]
    var xi = w[unsafe_offset=6]
    var rho = w[unsafe_offset=7]
    var dt = w[unsafe_offset=8]
    var bad = _outside(x0, 0) or _outside(mu, 0)
    if horizon:
        bad = bad or _outside(dt, 2)
        dt = dto_f32(ddiv(dfrom_f32(dt), dfrom_int(n_steps)))
    if model == SDE_HESTON:
        bad = bad or _outside(v0, 1) or _outside(kappa, 1) or _outside(theta, 1) or _outside(xi, 1)
        bad = bad or (bitcast[DType.uint32](rho) & UInt32(0x7FFFFFFF)) > UInt32(0x3F800000)
    else:
        bad = bad or _outside(sigma, 1)
    if model == SDE_OU:
        bad = bad or _outside(kappa, 2 if method == SDE_EXACT else 1) or _outside(theta, 0)
    if bad:
        x0 = mc_nan()
        v0 = mc_nan()
    var prm = sde_params(model, method, n_steps, x0, v0, mu, sigma, kappa, theta, xi, rho, dt)
    w[unsafe_offset=0] = prm.x0
    w[unsafe_offset=1] = prm.v0
    w[unsafe_offset=8] = prm.dt
    w[unsafe_offset=9] = prm.sqdt
    w[unsafe_offset=10] = prm.rho_c
    w[unsafe_offset=11] = prm.drift_x
    w[unsafe_offset=12] = prm.vol_x
    w[unsafe_offset=13] = prm.half_s2dt
    w[unsafe_offset=14] = prm.decay
    w[unsafe_offset=15] = prm.ou_sd


@always_inline
def sde_params_of(w: FPtr, model: Int, method: Int, n_steps: Int) -> SdeParams:
    """The parameters of a run from its SDE_WORDS words."""
    return SdeParams(model, method, n_steps, w[unsafe_offset=0], w[unsafe_offset=1], w[unsafe_offset=2],
                     w[unsafe_offset=3], w[unsafe_offset=4], w[unsafe_offset=5], w[unsafe_offset=6], w[unsafe_offset=7],
                     w[unsafe_offset=8], w[unsafe_offset=9], w[unsafe_offset=10], w[unsafe_offset=11],
                     w[unsafe_offset=12], w[unsafe_offset=13], w[unsafe_offset=14], w[unsafe_offset=15])


@always_inline
def sde_step_1d(prm: SdeParams, x: Float32, z: Float32) -> Float32:
    """One step of a one-factor model (GBM or OU) from x with the step's normal z."""
    if prm.model == SDE_GBM:
        if prm.method == SDE_EXACT:
            return mc_m(x, mc_exp(mc_a(prm.drift_x, mc_m(prm.vol_x, z))))
        var drift = mc_m(mc_m(prm.mu, x), prm.dt)
        var diff = mc_m(mc_m(prm.sigma, x), mc_m(prm.sqdt, z))
        var y = mc_a(mc_a(x, drift), diff)
        if prm.method == SDE_MILSTEIN:
            y = mc_a(y, mc_m(mc_m(prm.half_s2dt, x), mc_s(mc_m(z, z), Float32(1))))
        return y
    # SDE_OU
    if prm.method == SDE_EXACT:
        return mc_a(prm.theta, mc_a(mc_m(mc_s(x, prm.theta), prm.decay), mc_m(prm.ou_sd, z)))
    var pull = mc_m(mc_m(prm.kappa, mc_s(prm.theta, x)), prm.dt)
    return mc_a(x, mc_a(pull, mc_m(prm.vol_x, z)))


@always_inline
def sde_path_unit(dst: FPtr, prm: SdeParams, seed: McSeed, p: Int):
    """Path p: its n_steps + 1 states (dims words each) into dst[p, :, :]."""
    var steps = prm.n_steps
    if prm.model == SDE_HESTON:
        var base = p * (steps + 1) * 2
        var s = prm.x0
        var v = prm.v0
        dst[unsafe_offset=base] = s
        dst[unsafe_offset=base + 1] = v
        for k in range(steps):  # the path's steps (a recurrence: step k + 1 reads step k)
            var zz = mc_normal_pair(seed, MC_PURPOSE_PATH, p, k)
            var z1 = zz[0]
            var z2 = mc_a(mc_m(prm.rho, z1), mc_m(prm.rho_c, zz[1]))
            var vp = mc_pos(v)
            var sv = mc_sqrt(vp)
            var ds = mc_a(mc_m(mc_m(prm.mu, s), prm.dt), mc_m(mc_m(sv, s), mc_m(prm.sqdt, z1)))
            var dv = mc_a(mc_m(mc_m(prm.kappa, mc_s(prm.theta, vp)), prm.dt),
                          mc_m(mc_m(prm.xi, sv), mc_m(prm.sqdt, z2)))
            if prm.method == SDE_MILSTEIN:
                ds = mc_a(ds, mc_m(mc_m(mc_m(mc_m(Float32(0.5), vp), prm.dt), s), mc_s(mc_m(z1, z1), Float32(1))))
                dv = mc_a(dv, mc_m(prm.half_s2dt, mc_s(mc_m(z2, z2), Float32(1))))
            s = mc_a(s, ds)
            v = mc_a(v, dv)
            dst[unsafe_offset=base + 2 * (k + 1)] = s
            dst[unsafe_offset=base + 2 * (k + 1) + 1] = v
        return
    var base = p * (steps + 1)
    var x = prm.x0
    dst[unsafe_offset=base] = x
    var z0 = Float32(0)
    var z1 = Float32(0)
    for k in range(steps):  # the path's steps (a recurrence: step k + 1 reads step k)
        var z: Float32
        if (k & 1) == 0:
            var zz = mc_normal_pair(seed, MC_PURPOSE_PATH, p, k // 2)
            z0 = zz[0]
            z1 = zz[1]
            z = z0
        else:
            z = z1
        x = sde_step_1d(prm, x, z)
        dst[unsafe_offset=base + k + 1] = x
