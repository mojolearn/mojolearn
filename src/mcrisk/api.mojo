# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed Monte Carlo pricing and risk requests and their native descriptor ABI (lane nf-montecarlo, 2026-12-01).

Both mcrisk bindings export `mcrisk_native_api_v1` (mcrisk/device.mojo on the GPU image, mcrisk/host.mojo on the CPU
image); the door (bindings/mcrisk_native_door.mojo) connects the selected binding's table once per call and calls it
with the GIL released. Every buffer is the caller's (an address); the door keeps it alive through the call. No
Python import.

Each operation answers 0, or the index of the first unit whose status word is not 0 (MC_IV), or -1.

Operations (request words: addresses `aa`, integers `pp`, float64 words `ff`). A "stride" is 0 (a scalar broadcast to
every unit) or 1 (one word per unit).
    MC_MODE      -> the compiled numeric mode.
    MC_BS        aa = [S, K, t, r, sigma, q, cp, dst] (f32; cp +1 call / -1 put);
                 pp = [n, what, stride S, K, t, r, sigma, q, cp, lent].
    MC_IV        aa = [price, S, K, t, r, q, cp, dst (n f32), status (n i32)];
                 pp = [n, maxiter, stride price, S, K, t, r, q, cp, lent]; ff = [tol]. The host table writes
                 `status`; the device table keeps the words on the device.
    MC_SDE       aa = [dst (n_paths, n_steps + 1, dims) f32];
                 pp = [model, method, n_paths, n_steps, seed_lo, seed_hi];
                 ff = [x0, v0, mu, sigma, kappa, theta, xi, rho, dt].
                 With MC_SDE_LENT in the model word, aa has nine more: by word of ff the device address of the one
                 float32 that is the setting's value (the last: the horizon, not dt), 0 where ff holds it (`sde_lent`).
    MC_PRICE     aa = [result (4 f32: price, standard error, payoff sum, payoff square sum)];
                 pp = [kind, n_paths, n_steps, seed_lo, seed_hi, antithetic, barrier kind];
                 ff = [cp, S0, K, T, r, sigma, q, barrier, rebate].
    MC_AMERICAN  aa = [result (4 f32)]; pp = [n_paths, n_steps, seed_lo, seed_hi, antithetic];
                 ff = [cp, S0, K, T, r, sigma, q].
    MC_VAR       aa = [pnl (n, m) f32, var (m) f32, es (m) f32]; pp = [n, m, k, lent (bit 1: both answers)].
    MC_MCVAR     aa = [weights (m), mean (m), cov (m, m), var (1), es (1), pnl (n) or 0];
                 pp = [n, m, k, seed_lo, seed_hi, dist]; ff = [df].
    MC_STRESS    aa = [positions (m), shocks (s, m), dst (s)]; pp = [s, m, lent].
    MC_COPULA    aa = [params (P f32), data (n, d) f32 or 0, dst f32, status (1 i32)];
                 pp = [family, task, n, d, seed_lo, seed_hi, P]   (mcrisk/copula.mojo COP_*).

"lent" (lane w913): bit k says address k is device memory on the session's queue, an input read or an answer written
where it lies (core/device_lent.mojo). 0 on the host table, which is never lent one.
"""
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.native_descriptor_abi import NativeDescriptorCall

comptime MC_MODE = 0
comptime MC_BS = 1
comptime MC_IV = 2
comptime MC_SDE = 3
comptime MC_PRICE = 4
comptime MC_AMERICAN = 5
comptime MC_VAR = 6
comptime MC_MCVAR = 7
comptime MC_STRESS = 8
comptime MC_COPULA = 9
comptime MC_COUNT = 10
#: lane w1327: OR-ed into MC_SDE's model word (the model is its low byte; 256 is mcrisk/requests.mojo MC_SDE_THERE): settings
#: that lie on the device. A GPU table's only
comptime MC_SDE_LENT = 512


@fieldwise_init
struct McDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def mode(self) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, MC_MODE, a, p, f)

    def bs(self, a: Array[Int, 8], p: Array[Int, 10]) raises -> Int:
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, MC_BS, a, p, f)

    def iv(self, a: Array[Int, 9], p: Array[Int, 10], tol: Float64) raises -> Int:
        var f: Array[Float64, 1] = [tol]
        return native_descriptor_call_fixed(self.entry, MC_IV, a, p, f)

    def sde(self, a: Array[Int, 1], p: Array[Int, 6], f: Array[Float64, 9]) raises -> Int:
        return native_descriptor_call_fixed(self.entry, MC_SDE, a, p, f)

    def sde_lent(self, a: Array[Int, 10], p: Array[Int, 6], f: Array[Float64, 9]) raises -> Int:
        """`sde` of settings that lie on the device (p[0] has MC_SDE_LENT)."""
        return native_descriptor_call_fixed(self.entry, MC_SDE, a, p, f)

    def price(self, a: Array[Int, 1], p: Array[Int, 7], f: Array[Float64, 9]) raises -> Int:
        return native_descriptor_call_fixed(self.entry, MC_PRICE, a, p, f)

    def american(self, a: Array[Int, 1], p: Array[Int, 5], f: Array[Float64, 7]) raises -> Int:
        return native_descriptor_call_fixed(self.entry, MC_AMERICAN, a, p, f)

    def value_at_risk(self, a: Array[Int, 3], p: Array[Int, 4]) raises -> Int:
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, MC_VAR, a, p, f)

    def mcvar(self, a: Array[Int, 6], p: Array[Int, 6], df: Float64) raises -> Int:
        var f: Array[Float64, 1] = [df]
        return native_descriptor_call_fixed(self.entry, MC_MCVAR, a, p, f)

    def stress(self, a: Array[Int, 3], p: Array[Int, 3]) raises -> Int:
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, MC_STRESS, a, p, f)

    def copula(self, a: Array[Int, 4], p: Array[Int, 7]) raises -> Int:
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, MC_COPULA, a, p, f)
