# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One subject's predictions, residuals and simulation (lane nlme-1): the
bodies the post-fit diagnostics, `predict` and `simulate` run, one device
thread or one host task per subject, as the objective (nlme/subject.mojo).

PER RECORD (every record, dose and observation alike):
    PRED   f(t; THETA, eta = 0), the population prediction
    IPRED  f(t; THETA, eta-hat), the individual prediction
PER OBSERVATION (NaN on other records):
    IWRES  (DV - IPRED) / sqrt(V(IPRED))
    CWRES  the conditional weighted residuals (Hooker, Staatz and Karlsson,
           Pharm Res 2007): C^(-1/2) (y - f(eta-hat) + G eta-hat) with
           C = G OMEGA G' + diag(V) and C^(1/2) its Cholesky factor; V at
           IPRED for FOCEI, at PRED for FO and FOCE.

THE CHOLESKY FACTOR WITHOUT AN n x n MATRIX. C = D^(1/2) (I + U U') D^(1/2)
with D = diag V and U = D^(-1/2) G L (L the factor of OMEGA, q columns). The
factor of I + U U' is the product of q factors of identity-plus-rank-one
matrices, each applied in one ordered pass over the subject's observations:
for I + u u', L_jj = r_j = sqrt(1 + (u_j pi_j)^2) and L_jk = u_j beta_k (k < j)
with pi_j = 1 / prod_{k<j} r_k and beta_k = u_k pi_k^2 / r_k (the rank-one
update of the identity's factor, solved forward: x_j = (b_j - u_j acc) / r_j,
acc += beta_j x_j). The residual vector and the remaining columns of U go
through each factor in turn. O(n q^2) per subject, no n x n storage.

SIMULATION draws eta = L z and DV = f + sqrt(V(f)) eps with z, eps standard
normal from a counter-based generator (splitmix64 of seed, subject, index;
Box-Muller in the family's float32 arithmetic), so every column and every
vendor draws the same numbers for the same seed whatever the launch shape.
"""
from nlme.arith import ml, ad, sb, dv, lg, sq, sqr, is_finite32, nan32
from nlme.layout import (
    MK, MQ, METHOD_FO, METHOD_FOCEI, METHOD_LAPLACE, RF_TIME, RF_DV, RF_STRIDE, WS_STRIDE, WS_STRIDE3,
    DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES, DG_STRIDE, METHOD_FOCE,
)
from nlme.small_linalg import Vec8, dot5, chol5, chol_inverse
from nlme.spec import Spec, subject_params, NF, NI
from nlme.subject import individual, subject_dose, eta_grad, resid_var, inner_search, _is_obs, inner_eval, _f0_pass
from nlme.jet import NlmeArena
from checks.numerics import identical_cos


def nlme_subject_diagnostics[K: Int, //](s: Spec[K], phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF,
                                         scratch: NF, eta: NF, posthoc: Bool, residuals: Bool, dg: NF,
                                         ar: NlmeArena):
    """PRED and IPRED of every record of the subject (DG_* words of each
    record), IWRES and CWRES of its observations when `residuals`. With
    `posthoc` the etas are first searched (the FOCEI conditional mode, from
    the given eta: NONMEM's POSTHOC step after FO) and written back. `ar`: the
    thread's workspace (the two dosing runs in its regions 0 and 1; lane
    nlme-gpu-frame-1)."""
    # the per-record scratch stride at the spec's width (lane pmx-gaps-1; WS_STRIDE at width MK)
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    var par = subject_params(s, phi, cov)
    var et = Vec8(0.0)
    for a in range(s.q):
        et[a] = eta[a]
    if not par.ok:
        for r in range(r0, r1):
            for w in range(DG_STRIDE):
                dg[r * DG_STRIDE + w] = nan32()
        return
    if posthoc:
        et = inner_search(s, par, et, rf, ri, r0, r1, scratch, True, ar)
        for a in range(s.q):
            eta[a] = et[a]
    var ind0 = individual(s, par, Vec8(0.0), ar, 0)
    var ind = individual(s, par, et, ar, 1)
    # PRED and IPRED at every record (rows after the last observation too): two runs of the dosing engine, live
    # together (workspace regions 0 and 1)
    var dose0 = subject_dose[False](s, ind0, ar, 0, rf, ri, r0, r1, True)
    var f0 = dose0.jet()
    var dose = subject_dose[False](s, ind, ar, 1, rf, ri, r0, r1, True)
    var fj = dose.jet()
    # once per subject: Laplace, as FOCEI, conditions V on f(eta) (lane nlme-2)
    var interaction = s.method == METHOD_FOCEI or s.method == METHOD_LAPLACE
    for r in range(r0, r1):
        dose0.record(rf, ri, r, True, f0)
        var pred = f0.v if ind0.ok else nan32()
        dose.record(rf, ri, r, True, fj)
        var ipred = fj.v if ind.ok else nan32()
        dg[r * DG_STRIDE + DG_PRED] = pred
        dg[r * DG_STRIDE + DG_IPRED] = ipred
        dg[r * DG_STRIDE + DG_IWRES] = nan32()
        dg[r * DG_STRIDE + DG_CWRES] = nan32()
        if not residuals or not _is_obs(ri, r) or not ind.ok:
            continue
        var y = rf[r * RF_STRIDE + RF_DV]
        dg[r * DG_STRIDE + DG_IWRES] = dv(sb(y, ipred), sq(resid_var(s, par, ipred)))
        # CWRES inputs into the scratch: b = (y - E) / sd, U = G L / sd, sd
        var vc = resid_var(s, par, ipred) if interaction else resid_var(s, par, pred)
        var sd = sq(vc)
        var g = eta_grad(s, ind, fj)
        var e = sb(y, sb(ipred, dot5(g, et, s.q)))
        var base = r * WS
        scratch[base] = dv(e, sd)
        for m in range(s.q):
            var acc = Float32(0.0)
            for a in range(m, s.q):
                acc = ad(acc, ml(g[a], par.lchol[a * MQ + m]))
            scratch[base + 1 + m] = dv(acc, sd)
    if not residuals or not ind.ok:
        return
    for m in range(s.q):
        var pi = Float32(1.0)
        var acc_b = Float32(0.0)
        var acc = Vec8(0.0)
        for r in range(r0, r1):
            if not _is_obs(ri, r):
                continue
            var base = r * WS
            var vj = scratch[base + 1 + m]
            var t = ml(vj, pi)
            var rj = sq(ad(Float32(1.0), sqr(t)))
            var beta = dv(ml(vj, sqr(pi)), rj)
            pi = dv(pi, rj)
            var xb = dv(sb(scratch[base], ml(vj, acc_b)), rj)
            acc_b = ad(acc_b, ml(beta, xb))
            scratch[base] = xb
            for m2 in range(m + 1, s.q):
                var x = dv(sb(scratch[base + 1 + m2], ml(vj, acc[m2])), rj)
                acc[m2] = ad(acc[m2], ml(beta, x))
                scratch[base + 1 + m2] = x
    for r in range(r0, r1):
        if _is_obs(ri, r):
            dg[r * DG_STRIDE + DG_CWRES] = scratch[r * WS]


def nlme_subject_stats(ri: NI, dg: NF, r0: Int, r1: Int, eta: NF, q: Int, dst: NF):
    """The shrinkage sums of one subject into dst[0 .. 3 + 2q): sum IWRES,
    sum IWRES^2 and the count over its observations (record order), then
    eta_a and eta_a^2."""
    var s1 = Float32(0.0)
    var s2 = Float32(0.0)
    var cnt = Float32(0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var w = dg[r * DG_STRIDE + DG_IWRES]
        if not is_finite32(w):
            continue
        s1 = ad(s1, w)
        s2 = ad(s2, sqr(w))
        cnt = ad(cnt, Float32(1.0))
    dst[0] = s1
    dst[1] = s2
    dst[2] = cnt
    for a in range(q):
        dst[3 + a] = eta[a]
        dst[3 + q + a] = sqr(eta[a])


def nlme_subject_ebv[K: Int, //](s: Spec[K], phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, scratch: NF,
                                 eta: NF, dst: NF, ar: NlmeArena):
    """Lane pmx-gaps-2, once per fit (NONMEM's EBV shrinkage): the conditional variance of each of the subject's
    random effects at its EBE, the diagonal of M^-1 with M = OMEGA^-1 + sum_j (g_j g_j' / V_j + interaction term)
    (nlme/subject.mojo `inner_eval`: the first-order approximation of half the Hessian of the individual objective,
    the matrix FOCE / FOCEI already use), into dst[0 .. q); V at f(eta) except for FOCE (at f(0), its own
    population pass first). NaN when M is not positive definite at the EBE."""
    var par = subject_params(s, phi, cov)
    var et = Vec8(0.0)
    for a in range(s.q):
        et[a] = eta[a]
    for a in range(s.q):
        dst[a] = nan32()
    if not par.ok:
        return
    var interaction = s.method != METHOD_FOCE
    if not interaction:
        if not _f0_pass(s, par, rf, ri, r0, r1, scratch, ar):
            return
    var inn = inner_eval(s, par, et, rf, ri, r0, r1, scratch, interaction, ar)
    if not inn.ok:
        return
    var lm = inn.m.copy()
    if not chol5(lm, s.q):
        return
    var minv = chol_inverse(lm, s.q)
    for a in range(s.q):
        dst[a] = minv[a * MQ + a]


@always_inline
def _mix64(x0: UInt64) -> UInt64:
    """splitmix64's finaliser (integer arithmetic: exact on every column)."""
    var z = x0 + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


@always_inline
def _uniform(seed: UInt64, stream: UInt64, idx: UInt64) -> Float32:
    """A uniform in (0, 1): 24 bits of the mixed counter, plus half a step."""
    var h = _mix64(_mix64(seed ^ (stream * UInt64(0xD1B54A32D192ED03))) + idx)
    var top = Float32(Int((h >> 40) & UInt64(0xFFFFFF)))
    return ad(ml(top, Float32(5.9604644775390625e-08)), Float32(2.98023223876953125e-08))


@always_inline
def nlme_normal(seed: UInt64, stream: UInt64, idx: UInt64) -> Float32:
    """A standard normal (Box-Muller, the cosine branch)."""
    var u1 = _uniform(seed, stream, idx * UInt64(2))
    var u2 = _uniform(seed, stream, idx * UInt64(2) + UInt64(1))
    var rad = sq(ml(Float32(-2.0), lg(u1)))
    return ml(rad, identical_cos(ml(Float32(6.2831854820251465), u2)))


def nlme_subject_simulate[K: Int, //](s: Spec[K], phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, seed: UInt64,
                          subject: Int, replicate: Int, n_sub: Int, eta_out: NF, y_out: NF, ar: NlmeArena):
    """Simulated DV of each observation record (NaN elsewhere) under the
    model at phi, with this subject's eta drawn from N(0, OMEGA) and written
    to eta_out. Replicate r of subject i draws from its own streams,
    unit u = r n_sub + i (eta stream 2u, residual stream 2u + 1; lane
    nlme-sim-1): replicate 0 is the single simulation's draws, and no
    replicate depends on the launch shape or the replicate count."""
    var par = subject_params(s, phi, cov)
    var unit = replicate * n_sub + subject
    var z = Vec8(0.0)
    for a in range(s.q):
        z[a] = nlme_normal(seed, UInt64(2 * unit), UInt64(a))
    var et = Vec8(0.0)
    for a in range(s.q):
        var acc = Float32(0.0)
        for b in range(a + 1):
            acc = ad(acc, ml(par.lchol[a * MQ + b], z[b]))
        et[a] = acc
        eta_out[a] = acc
    var ind = individual(s, par, et, ar, 0)
    var dose = subject_dose[False](s, ind, ar, 0, rf, ri, r0, r1)
    var fj = dose.jet()
    var ok = par.ok and ind.ok
    for r in range(r0, r1):
        y_out[r] = nan32()
        if not ok:
            continue   # the whole subject is NaN: its rows are not run
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var f = fj.v
        var eps = nlme_normal(seed, UInt64(2 * unit + 1), UInt64(r - r0))
        y_out[r] = ad(f, ml(sq(resid_var(s, par, f)), eps))
