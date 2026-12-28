# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The state-space checks' fixtures (lane nf-kalman, 2026-12-01): a model and its observations as owned lists, and
the request over them (statespace/request.mojo), for the host suite (statespace/checks/kalman_suite.mojo) and the
device suite (statespace/checks/device_suite.mojo). No module state; no `main()` here."""
from statespace.request import (
    KalmanRequest, SS_OP_FILTER, SS_OP_SMOOTH, SS_OP_LOGLIK, SS_OP_INFO, SS_KIND_LINEAR, ss_bucket, f32_bits,
    UCS_N, UCS_K, UCS_NQ, UCS_RANK,
)
from statespace.uc_spec import UcParts, uc_spec_words, uc_rank

# the structural components a check's model has, as bits
comptime SS_UC_LEVEL = 1
comptime SS_UC_TREND = 2
comptime SS_UC_STOCH_LEVEL = 4
comptime SS_UC_STOCH_TREND = 8
comptime SS_UC_STOCH_SEASONAL = 16
comptime SS_UC_IRREGULAR = 32


def uc_words_of(parts: UcParts) -> List[Float32]:
    """The model's words with the rank its member would write (no regressors)."""
    var laid = uc_spec_words(parts)
    var w = laid[0].copy()
    w[UCS_RANK] = Float32(uc_rank(w, List[Float32](), 0, 64))
    return w^


def uc_words(flags: Int, period: Int) -> List[Float32]:
    """The words of the model of `flags` (SS_UC_*) and a dummy seasonal of `period` (0 none)."""
    var parts = UcParts()
    parts.irregular = (flags & SS_UC_IRREGULAR) != 0
    parts.level = (flags & SS_UC_LEVEL) != 0
    parts.trend = (flags & SS_UC_TREND) != 0
    parts.stochastic_level = (flags & SS_UC_STOCH_LEVEL) != 0
    parts.stochastic_trend = (flags & SS_UC_STOCH_TREND) != 0
    parts.period = period
    parts.stochastic_seasonal = (flags & SS_UC_STOCH_SEASONAL) != 0
    return uc_words_of(parts)


def uc_states(flags: Int, period: Int) -> Int:
    return Int(uc_words(flags, period)[UCS_N])


def uc_params(flags: Int, period: Int) -> Int:
    return Int(uc_words(flags, period)[UCS_K])


def uc_posdef(flags: Int, period: Int) -> Int:
    return Int(uc_words(flags, period)[UCS_NQ])


def eye(n: Int, scale: Float32) -> List[Float32]:
    var a = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):
        a[i * n + i] = scale
    return a^


def zeros(n: Int) -> List[Float32]:
    return List[Float32](length=n, fill=Float32(0.0))


def u01(i: Int, salt: Int) -> Float64:
    """A fixed value in [0, 1) per (i, salt): a splitmix64 word (no generator state)."""
    var z = UInt64(i) * 0x9E3779B97F4A7C15 + UInt64(salt + 1) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    z = z ^ (z >> 31)
    return Float64(z >> 11) * (1.0 / 9007199254740992.0)


struct Case(Movable):
    """One model, its observations (nf filters x nt steps x m) and the outputs a run writes."""
    var nf: Int
    var nt: Int
    var n: Int
    var m: Int
    var x: List[Float32]
    var f: List[Float32]
    var h: List[Float32]
    var q: List[Float32]
    var r: List[Float32]
    var bo: List[Float32]
    var dof: List[Float32]
    var x0: List[Float32]
    var p0: List[Float32]
    var iv0: List[Float32]
    var im0: List[Float32]
    var mean: List[Float32]
    var cov: List[Float32]
    var ll: List[Float32]
    var status: List[Int32]
    # the intermediate results (task T10), sized and asked by `ask_extras` (empty: not asked)
    var x_innov: List[Float32]
    var x_scov: List[Float32]
    var x_gain: List[Float32]
    var x_pmean: List[Float32]
    var x_pcov: List[Float32]
    var x_llt: List[Float32]
    var x_sdist: List[Float32]
    # a structural model's words and its regressors (nf x nt x columns), empty for a filter
    var spec: List[Float32]
    var xreg: List[Float32]

    def __init__(out self, nf: Int, nt: Int, n: Int, m: Int):
        self.spec = List[Float32]()
        self.xreg = List[Float32]()
        self.nf = nf
        self.nt = nt
        self.n = n
        self.m = m
        self.x = zeros(nf * nt * m)
        self.f = eye(n, Float32(1.0))
        self.h = List[Float32](length=m * n, fill=Float32(0.0))
        for k in range(min(m, n)):
            self.h[k * n + k] = Float32(1.0)
        self.q = eye(n, Float32(1.0))
        self.r = eye(m, Float32(1.0))
        self.bo = zeros(n)
        self.dof = zeros(m)
        self.x0 = zeros(n)
        self.p0 = eye(n, Float32(1.0))
        self.iv0 = zeros(n)
        self.im0 = zeros(n * n)
        self.mean = zeros(nf * nt * n)
        self.cov = zeros(nf * nt * n * n)
        self.ll = zeros(nf)
        self.status = List[Int32](length=nf, fill=Int32(0))
        self.x_innov = List[Float32]()
        self.x_scov = List[Float32]()
        self.x_gain = List[Float32]()
        self.x_pmean = List[Float32]()
        self.x_pcov = List[Float32]()
        self.x_llt = List[Float32]()
        self.x_sdist = List[Float32]()

    def request(mut self, op: Int, kind: Int = SS_KIND_LINEAR) -> KalmanRequest:
        """The request over this case's lists (they stay alive with the case); every model array shared."""
        var r = KalmanRequest()
        r.op = op
        r.kind = kind
        r.nb = ss_bucket(self.n, self.m)
        r.nf = self.nf
        r.nt = self.nt
        r.n = self.n
        r.m = self.m
        r.x = Int(self.x.unsafe_ptr())
        r.f = Int(self.f.unsafe_ptr())
        r.h = Int(self.h.unsafe_ptr())
        r.q = Int(self.q.unsafe_ptr())
        r.r = Int(self.r.unsafe_ptr())
        r.bo = Int(self.bo.unsafe_ptr())
        r.dof = Int(self.dof.unsafe_ptr())
        r.x0 = Int(self.x0.unsafe_ptr())
        r.p0 = Int(self.p0.unsafe_ptr())
        r.iv0 = Int(self.iv0.unsafe_ptr())
        r.im0 = Int(self.im0.unsafe_ptr())
        r.out_mean = Int(self.mean.unsafe_ptr())
        r.out_cov = Int(self.cov.unsafe_ptr())
        r.out_ll = Int(self.ll.unsafe_ptr())
        r.out_status = Int(self.status.unsafe_ptr())
        r.p_dt = f32_bits(Float32(1.0))
        r.p_alpha = f32_bits(Float32(1.0))
        r.p_beta = f32_bits(Float32(2.0))
        r.p_kappa = f32_bits(Float32(0.0))
        return r^

    def ask_extras(mut self, mut r: KalmanRequest, kpd: Int):
        """Every intermediate result asked on `r` (task T10), into this case's lists sized for it: (B, T, m),
        (B, T, m, m), (B, T, n, m), (B, T + 1, n), (B, T + 1, n, n), (B, T) and, with kpd > 0 (a structural fit's
        k_posdef), (B, kpd, T) words, each filled with a word no result takes (-7) so an unwritten one shows."""
        var nf = self.nf
        var nt = self.nt
        var n = self.n
        var m = self.m
        var mark = Float32(-7.0)
        self.x_innov = List[Float32](length=nf * nt * m, fill=mark)
        self.x_scov = List[Float32](length=nf * nt * m * m, fill=mark)
        self.x_gain = List[Float32](length=nf * nt * n * m, fill=mark)
        self.x_pmean = List[Float32](length=nf * (nt + 1) * n, fill=mark)
        self.x_pcov = List[Float32](length=nf * (nt + 1) * n * n, fill=mark)
        self.x_llt = List[Float32](length=nf * nt, fill=mark)
        r.out_innov = Int(self.x_innov.unsafe_ptr())
        r.out_scov = Int(self.x_scov.unsafe_ptr())
        r.out_gain = Int(self.x_gain.unsafe_ptr())
        r.out_pmean = Int(self.x_pmean.unsafe_ptr())
        r.out_pcov = Int(self.x_pcov.unsafe_ptr())
        r.out_llt = Int(self.x_llt.unsafe_ptr())
        if kpd > 0:
            self.x_sdist = List[Float32](length=nf * kpd * nt, fill=mark)
            r.out_sdist = Int(self.x_sdist.unsafe_ptr())


def static_scalar(nt: Int, r_var: Float32, mu0: Float32, p0: Float32) -> Case:
    """A constant scalar state observed with noise variance r_var: F = 1, Q = 0, H = 1 (the closed-form posterior
    case). Observations 1 + 0.5 u - 0.25 (u from `u01`)."""
    var c = Case(1, nt, 1, 1)
    c.q[0] = Float32(0.0)
    c.r[0] = r_var
    c.x0[0] = mu0
    c.p0[0] = p0
    for t in range(nt):
        c.x[t] = Float32(1.0 + 0.5 * u01(t, 7) - 0.25)
    return c^


def tracking(nf: Int, nt: Int, dt: Float32) -> Case:
    """nf constant-velocity targets (state px, py, vx, vy) observed in position, each with its own track."""
    var c = Case(nf, nt, 4, 2)
    c.f[0 * 4 + 2] = dt
    c.f[1 * 4 + 3] = dt
    for i in range(16):
        c.q[i] = Float32(0.0)
    var qa = Float32(0.05)
    c.q[0] = smallq(dt, qa, 3)
    c.q[5] = smallq(dt, qa, 3)
    c.q[10] = smallq(dt, qa, 1)
    c.q[15] = smallq(dt, qa, 1)
    c.r[0] = Float32(0.25)
    c.r[3] = Float32(0.25)
    c.p0 = eye(4, Float32(10.0))
    for b in range(nf):
        var vx = 1.0 + 0.5 * u01(b, 11)
        var vy = -0.5 + u01(b, 13)
        for t in range(nt):
            var base = (b * nt + t) * 2
            c.x[base] = Float32(vx * Float64(t) * Float64(dt) + 0.5 * (u01(base, 17) - 0.5))
            c.x[base + 1] = Float32(vy * Float64(t) * Float64(dt) + 0.5 * (u01(base, 19) - 0.5))
    return c^


def smallq(dt: Float32, qa: Float32, power: Int) -> Float32:
    var v = Float64(qa)
    for _ in range(power):
        v *= Float64(dt)
    return Float32(v)
