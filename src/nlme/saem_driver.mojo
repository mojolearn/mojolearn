# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAEM: THE DRIVER (lane saem-1, 2026-11-29). Host code over the outer
parameters only (at most 30) and the SAEM statistics (94 words): every pass
over subjects and chains is one call of the backend (`SaemBackend`: one launch
of one thread per unit on the device column, one parallel split on the host
column), which returns the unit sums already reduced in the fixed tree of
nlme/reduce.mojo. The driver arithmetic is float64 with pinned products
(checks/numerics.mojo identical_mul64), portable exp / log and IEEE division
and square root, so every host makes the same decisions from the same sums.

THE ITERATION k (saemix `saemix.main`, Monolix): the simulation step at
theta_{k-1} (nlme/saem.mojo), the random-walk scales adapted from the
acceptance rates, then for k > n_burn the stochastic approximation
s_k = s_{k-1} + gamma_k (S(z_k) / n_chains - s_{k-1}) of the sufficient
statistics with gamma_k = 1 / j^exploratory_alpha in the j-th exploratory
iteration (1 by default) and 1 / j^smoothing_alpha in the j-th smoothing
iteration (1 / j by default), and the M-step:
  closed form   the mu-referenced fixed effects (log THETA of a parameter with
                an exponential random effect and the THETAs of its power or
                exponential covariate effects) by generalised least squares
                with OMEGA_{k-1}; OMEGA = (1/N) sum_i (w_i - X_i beta)(.)';
                an additive or proportional SIGMA from the residual sums;
  annealing     during the first n_annealing iterations after the burn-in,
                OMEGA_aa = max(annealing_factor OMEGA_aa,k-1, OMEGA_aa) (the
                correlations of a full block kept) and the residual sd
                likewise (saemix alpha.sa);
  numerical     every other THETA and a combined error's SIGMA: `nlme_optimize`
                (the family's BFGS, nlme/driver.mojo) on the complete-data
                objective at the chains' states, at most optimization_iter
                iterations, then phi_B += gamma_k (phi_B^opt - phi_B).

AFTER THE ITERATIONS, at the estimate: n_fim_iter further simulation steps
(gamma_t = 1 / t) give each subject's conditional mean and variance of eta
and the Fisher information by stochastic approximation (Louis' missing
information principle; Delyon, Lavielle and Moulines 1999):
    I = sum_i ( E[H_i]/2 - E[g_i g_i']/4 + Delta_i Delta_i'/4 ),
g_i and H_i the gradient and Hessian of subject i's complete-data -2 log
likelihood, Delta_i its conditional mean score; cov(phi) = I^-1 and the
reported covariance J cov(phi) J'. The log-likelihood by importance sampling
(a Student t proposal centred at the conditional mean, n_is_samples draws per
subject); by linearisation the family's FOCEI objective at the estimate with
the conditional modes (searched from the conditional means), and its S-matrix
information S/4 (NONMEM $COV MATRIX=S). The diagnostics and shrinkage are the
FOCEI ones at the conditional modes (nlme/fit.mojo nlme_fit_on's tail).
"""
from std.math import sqrt
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from checks.numerics import identical_mul64, identical_exp64, identical_log64
from cholesky.trsm_cell import trsm_term64, trsm_pivot64  # lane w530-t6: the one substitution cell (float64)
from nlme.arith import ml, dv, is_over32
from pkpd.engine import PK_STREAMS_MAX, PK_PENDING_MAX
from nlme.layout import MQ, MC, OUT_LO, COVMAT_SANDWICH, ERROR_ADDITIVE, ERROR_PROPORTIONAL
from nlme.driver import (
    NlmeObjective, NlmeBackend, NlmeOptions, NlmeFitResult, NlmeShape, nlme_optimize, nlme_reported, nlme_omega,
    nlme_shrinkage, _phi32, _chol64, _chol64_inverse, _finite64, nlme_sum_ofv,
    nlme_correlation, nlme_shrinkage_forms, nlme_optimize_on,
)
from nlme.bounds import NlmeFree
from nlme.fit import NlmeRequest
from nlme.saem import (
    SA_W, SA_WW, SA_XW, SA_RADD, SA_RPROP, SA_STAT_COLS, SA_ACC2, SA_TRY2, SA_ACC3, SA_TRY3, DS_X, DS_XX,
    SPAR_WORDS, SPAR_RW, saem_block_size,
)
from nlme.saem_types import SaemSettings, SaemClasses, SaemFitResult
from nlme.diagnostics import _mix64

#: The SAEM streams' seed domains (the simulation step; importance sampling),
#: so neither shares a stream with `simulate`.
comptime SAEM_TAG_MCMC = UInt64(0x5AE3C4A1B2D3E4F5)
comptime SAEM_TAG_IS = UInt64(0x15A4D3C2B1E0F9A8)
comptime _PI = Float64(3.141592653589793)
comptime _OMEGA_FLOOR = Float64(1.0e-10)


@always_inline
def saem_seed(seed: UInt64, tag: UInt64) -> UInt64:
    return _mix64(seed ^ tag)


trait SaemBackend(NlmeObjective):
    """One column's SAEM passes (nlme/saem_host.mojo, nlme/saem_device.mojo).
    `evaluate` (NlmeObjective) is the complete-data objective at the chains'
    states: the sums of [L, dL/dphi] over the units divided by n_chains, the
    gradient kept only where the numerical M-step moves a parameter; `accept`
    keeps nothing. `spar` is SPAR_WORDS words: phi, then the random-walk
    scales at SPAR_RW."""

    def design(mut self) raises -> List[Float32]:
        """The subject sums of the design rows (DS_COLS words)."""
        ...

    def init_chains(mut self, spar: List[Float32]) raises:
        """Every chain at eta = 0."""
        ...

    def mcmc(mut self, spar: List[Float32], it: Int) raises -> List[Float32]:
        """One simulation step of every unit; the unit sums of its statistics (SA_COLS words)."""
        ...

    def fim_step(mut self, spar: List[Float32], gamma: Float32, fim: Bool) raises -> List[Float32]:
        """The post-estimation step after a simulation step: the conditional moments (and, under
        `fim`, the scores) with step gamma; the subject sums of the Louis terms (p x p words, under `fim`)."""
        ...

    def fim_cross(mut self) raises -> List[Float32]:
        """sum_i Delta_i Delta_i' (p x p)."""
        ...

    def cond_mean(mut self) raises -> List[Float32]:
        """The conditional means of eta (n_sub x MQ)."""
        ...

    def cond_var(mut self) raises -> List[Float32]:
        """The conditional variances of eta (n_sub x MQ)."""
        ...

    def is_ll(mut self, phi: List[Float32], n_is: Int, nu: Int, ct: Float32) raises -> List[Float32]:
        """The subject sum of -2 log sum_m w_m (one word)."""
        ...


@always_inline
def _m(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


def saem_objective_words(sums: List[Float32], bmask: List[Float32], n_chain: Int, want_grad: Bool) -> List[Float32]:
    """The complete-data objective's unit sums as the optimiser reads them
    (both columns' `evaluate`, on the same tree sums: the same words): divided
    by the chain count, the gradient kept where `bmask` is set. The OFV's low word
    (OUT_LO, lane nlme-2: the compensation of the unit tree, which
    nlme_optimize adds to word 0 in nlme_sum_ofv) is divided the same way
    (merge-wave-5)."""
    var res = sums.copy()
    var inv = dv(Float32(1.0), Float32(n_chain))
    res[0] = ml(res[0], inv)
    res[OUT_LO] = ml(res[OUT_LO], inv)
    for i in range(len(bmask)):  # driver-loop: over the outer parameters
        res[1 + i] = ml(res[1 + i], inv) if (want_grad and bmask[i] != Float32(0.0)) else Float32(0.0)
    return res^


def saem_gamma(k: Int, k1: Int, alpha_e: Float64, alpha_s: Float64) -> Float64:
    """The step of the k-th iteration after the burn-in (module note)."""
    if k <= k1:
        if alpha_e == Float64(0.0):
            return Float64(1.0)
        return identical_exp64(-_m(alpha_e, identical_log64(Float64(k))))
    var j = k - k1
    if alpha_s == Float64(1.0):
        return Float64(1.0) / Float64(j)
    return identical_exp64(-_m(alpha_s, identical_log64(Float64(j))))


def saem_t_const(nu: Int) -> Float64:
    """log Gamma((nu + 1)/2) - log Gamma(nu/2) - log(nu pi)/2 for an integer
    nu, by the recurrence r(nu + 2) = r(nu) (nu + 1)/nu of the ratio
    r = Gamma((nu + 1)/2) / Gamma(nu/2) (r(1) = 1/sqrt(pi), r(2) = sqrt(pi)/2):
    IEEE operations only, the same on every host."""
    var n = 1 if nu % 2 == 1 else 2
    var r = Float64(1.0) / sqrt(_PI) if n == 1 else sqrt(_PI) / Float64(2.0)
    while n < nu:  # driver-loop: over the recurrence (nu / 2 steps)
        r = _m(r, Float64(n + 1) / Float64(n))
        n += 2
    return identical_log64(r) - _m(Float64(0.5), identical_log64(_m(Float64(nu), _PI)))


def _fill_spar(mut spar: List[Float32], phi: List[Float64], rw: List[Float64]):
    for i in range(len(phi)):  # driver-loop: over the outer parameters
        spar[i] = Float32(phi[i])
    for i in range(MQ * MQ):  # driver-loop: over the random-walk scales
        spar[SPAR_RW + i] = Float32(rw[i])


def _check_stats(stv: List[Float32], it: Int) raises:
    # lane w802, THE OVERFLOW WORD (nlme/arith.mojo `over32`): the residual sums are +infinity where a subject's
    # dosing queue overflowed at its chain's parameters (nlme/passes.mojo `pas_data`) and no other subject was
    # undefined; the same refusal, with its cause (one compare per iteration of the word the loop below reads)
    if is_over32(stv[SA_RADD]):
        raise Error("ValueError: SAEM: at the chains' parameters (iteration " + String(it) + ") a subject's "
                    + "infusions overlap beyond what the dosing engine holds (more than " + String(PK_STREAMS_MAX)
                    + " running, or " + String(PK_PENDING_MAX) + " dose series pending, at once): the modelled "
                    + "duration D1 or rate R1, or the bioavailability F1, makes each infusion last many dosing "
                    + "intervals (ADDL / II); check their initial estimates and bounds")
    for i in range(SA_STAT_COLS):  # driver-loop: over the statistics' words
        if not ((stv[i] - stv[i]) == Float32(0.0)):
            raise Error("ValueError: SAEM: the model is not defined at the chains' parameters (iteration "
                        + String(it) + "); check THETA, OMEGA, SIGMA and the data")


def _adapt(mut rw: List[Float64], stv: List[Float32], q: Int, it: Int, st: SaemSettings):
    """saemix's adaptation: rw[., m] *= 1 + rw_step (accepted / tried - target), for kernel 2's
    column (block size 1) and kernel 3's column of this iteration's block size."""
    if st.n2 > 0:
        for a in range(q):  # driver-loop: over the etas
            var tr = Float64(stv[SA_TRY2 + a])
            if tr > Float64(0.0):
                var rate = Float64(stv[SA_ACC2 + a]) / tr
                rw[a * MQ] = _m(rw[a * MQ], Float64(1.0) + _m(st.rw_step, rate - st.target_acceptance))
    if st.n3 > 0:
        var m = saem_block_size(q, it)
        for a in range(q):  # driver-loop: over the etas
            var tr = Float64(stv[SA_TRY3 + a])
            if tr > Float64(0.0):
                var rate = Float64(stv[SA_ACC3 + a]) / tr
                rw[a * MQ + m - 1] = _m(rw[a * MQ + m - 1], Float64(1.0) + _m(st.rw_step, rate - st.target_acceptance))


@always_inline
def _target(cls: SaemClasses, sa: List[Float64], u: Int, b: Int) -> Float64:
    """sum_i r_iu w_ib (SA'd): r_iu = 1 for an intercept, x_ic for a covariate effect."""
    var c = cls.u_cov[u]
    if c < 0:
        return sa[SA_W + b]
    return sa[SA_XW + c * MQ + b]


def _chol_solve64(l: List[Float64], n: Int, b: List[Float64]) -> List[Float64]:
    """(L L') x = b in float64: each step and pivot is the substitution cell's float64 form
    (cholesky/trsm_cell.mojo `trsm_term64` / `trsm_pivot64`: t - l * x in one rounding, then t / d; lane w530-t6: was
    `s - _m(l, y)`, the product rounded first: bits change)."""
    var y = List[Float64](length=n, fill=Float64(0.0))
    for i in range(n):  # driver-loop: over the unknowns
        var s = b[i]
        for k in range(i):  # driver-loop: over the unknowns
            s = trsm_term64(l[i * n + k], y[k], s)
        y[i] = trsm_pivot64(s, l[i * n + i])
    var x = List[Float64](length=n, fill=Float64(0.0))
    for ii in range(n):  # driver-loop: over the unknowns
        var i = n - 1 - ii
        var s = y[i]
        for k in range(i + 1, n):  # driver-loop: over the unknowns
            s = trsm_term64(l[k * n + i], x[k], s)
        x[i] = trsm_pivot64(s, l[i * n + i])
    return x^


def _set_omega(sh: NlmeShape, om: List[Float64], mut phi: List[Float64]):
    """OMEGA (q x q) into phi's OMEGA block (nlme/layout.mojo): log sd of a
    diagonal OMEGA, or the Cholesky factor of a full block (log diagonal, then
    the strict lower entries row by row); a full block that is not positive
    definite keeps its diagonal only."""
    var q = sh.q
    var base = sh.k + sh.c
    if not sh.full:
        for a in range(q):  # driver-loop: over the etas
            phi[base + a] = _m(Float64(0.5), identical_log64(om[a * q + a]))
        return
    var l = om.copy()
    if not _chol64(l, q):
        l = List[Float64](length=q * q, fill=Float64(0.0))
        for a in range(q):  # driver-loop: over the etas
            l[a * q + a] = om[a * q + a]
        _ = _chol64(l, q)
    for a in range(q):  # driver-loop: over the etas
        phi[base + a] = identical_log64(l[a * q + a])
    var idx = base + q
    for a in range(1, q):  # driver-loop: over OMEGA's rows
        for b in range(a):  # driver-loop: over OMEGA's columns
            phi[idx] = l[a * q + b]
            idx += 1


def _mstep_closed(sh: NlmeShape, cls: SaemClasses, sa: List[Float64], gram: List[Float64], n_sub: Int,
                  n_obs: Int, anneal: Bool, tau: Float64, mut phi: List[Float64]) raises:
    """The closed-form M-step from the SA'd statistics (module note)."""
    var q = sh.q
    var nb = len(cls.u_eta)
    var n = Float64(n_sub)
    var om_prev = nlme_omega(sh, phi)
    var lam = om_prev.copy()
    if not _chol64(lam, q):
        raise Error("RuntimeError: SAEM: OMEGA is not positive definite at the M-step")
    lam = _chol64_inverse(lam, q)
    var beta = List[Float64](length=nb, fill=Float64(0.0))
    if nb > 0:
        var am = List[Float64](length=nb * nb, fill=Float64(0.0))
        var rhs = List[Float64](length=nb, fill=Float64(0.0))
        for u in range(nb):  # driver-loop: over the regression unknowns
            var au = cls.u_eta[u]
            for v in range(nb):  # driver-loop: over the regression unknowns
                am[u * nb + v] = _m(lam[au * q + cls.u_eta[v]], gram[u * nb + v])
            var acc = Float64(0.0)
            for b in range(q):  # driver-loop: over the etas
                acc = acc + _m(lam[au * q + b], _target(cls, sa, u, b))
            rhs[u] = acc
        if not _chol64(am, nb):
            raise Error("RuntimeError: SAEM: the M-step's normal equations are not positive definite")
        beta = _chol_solve64(am, nb, rhs)
        for u in range(nb):  # driver-loop: over the regression unknowns
            phi[cls.u_phi[u]] = beta[u]
    # OMEGA = (1/N) [S_ww - M1 - M1' + M2], M1[a, b] = sum_{u of a} beta_u T(u, b), M2 = sum beta_u beta_v G(u, v)
    var omh = List[Float64](length=q * q, fill=Float64(0.0))
    for a in range(q):  # driver-loop: over OMEGA's rows
        for b in range(q):  # driver-loop: over OMEGA's columns
            if not sh.full and a != b:
                continue
            var x = sa[SA_WW + a * MQ + b]
            for u in range(nb):  # driver-loop: over the regression unknowns
                if cls.u_eta[u] == a:
                    x = x - _m(beta[u], _target(cls, sa, u, b))
                if cls.u_eta[u] == b:
                    x = x - _m(beta[u], _target(cls, sa, u, a))
            for u in range(nb):  # driver-loop: over the regression unknowns
                if cls.u_eta[u] != a:
                    continue
                for v in range(nb):  # driver-loop: over the regression unknowns
                    if cls.u_eta[v] == b:
                        x = x + _m(_m(beta[u], beta[v]), gram[u * nb + v])
            omh[a * q + b] = x / n
    for a in range(q):  # driver-loop: over the etas
        omh[a * q + a] = max(omh[a * q + a], _OMEGA_FLOOR)
    if anneal:
        var f = List[Float64](length=q, fill=Float64(1.0))
        for a in range(q):  # driver-loop: over the etas
            var na = max(_m(tau, om_prev[a * q + a]), omh[a * q + a])
            f[a] = sqrt(na / omh[a * q + a])
        for a in range(q):  # driver-loop: over OMEGA's rows
            for b in range(q):  # driver-loop: over OMEGA's columns
                omh[a * q + b] = _m(_m(f[a], f[b]), omh[a * q + b])
    _set_omega(sh, omh, phi)
    if sh.error == ERROR_ADDITIVE or sh.error == ERROR_PROPORTIONAL:
        var sg0 = sh.k + sh.c + sh.nom
        var ssum = sa[SA_RADD] if sh.error == ERROR_ADDITIVE else sa[SA_RPROP]
        var sd = sqrt(max(ssum, Float64(0.0)) / Float64(n_obs))
        if anneal:
            sd = max(_m(tau, identical_exp64(phi[sg0])), sd)
        if not (sd > Float64(0.0)):
            raise Error("RuntimeError: SAEM: the residual error estimate is zero")
        phi[sg0] = identical_log64(sd)


def _cov_from_info(sh: NlmeShape, phi: List[Float64], info: List[Float64], mut rep: List[Float64],
                   mut se: List[Float64], mut cov: List[Float64]) -> Bool:
    """The reported estimates, their covariance J I^-1 J' and standard errors
    from an information matrix I in phi (NaN when I is not positive definite)."""
    var p = sh.p
    var jac = List[Float64](length=p * p, fill=Float64(0.0))
    rep = nlme_reported(sh, phi, jac)
    var nan = nan_f64()
    se = List[Float64](length=p, fill=nan)
    cov = List[Float64](length=p * p, fill=nan)
    var a = info.copy()
    if not _chol64(a, p):
        return False
    var inv = _chol64_inverse(a, p)
    var jc = List[Float64](length=p * p, fill=Float64(0.0))
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            var acc = Float64(0.0)
            for k in range(p):  # driver-loop: over the outer parameters
                acc = acc + _m(jac[i * p + k], inv[k * p + j])
            jc[i * p + j] = acc
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            var acc = Float64(0.0)
            for k in range(p):  # driver-loop: over the outer parameters
                acc = acc + _m(jc[i * p + k], jac[j * p + k])
            cov[i * p + j] = acc
        var v = cov[i * p + i]
        se[i] = sqrt(v) if v >= Float64(0.0) else nan
    return True


def _gram(cls: SaemClasses, ds: List[Float32], n_sub: Int) raises -> List[Float64]:
    """G(u, v) = sum_i r_iu r_iv of the regression unknowns (once per fit),
    refused when one random effect's own regressors are collinear."""
    var nb = len(cls.u_eta)
    var g = List[Float64](length=max(1, nb * nb), fill=Float64(0.0))
    for u in range(nb):  # driver-loop: over the regression unknowns
        var cu = cls.u_cov[u]
        for v in range(nb):  # driver-loop: over the regression unknowns
            var cv = cls.u_cov[v]
            if cu < 0 and cv < 0:
                g[u * nb + v] = Float64(n_sub)
            elif cu < 0:
                g[u * nb + v] = Float64(ds[DS_X + cv])
            elif cv < 0:
                g[u * nb + v] = Float64(ds[DS_X + cu])
            else:
                g[u * nb + v] = Float64(ds[DS_XX + cu * MC + cv])
    for a in range(MQ):  # driver-loop: over the eta slots
        var idx = List[Int]()
        for u in range(nb):  # driver-loop: over the regression unknowns
            if cls.u_eta[u] == a:
                idx.append(u)
        var m = len(idx)
        if m <= 1:
            continue
        var sub = List[Float64](length=m * m, fill=Float64(0.0))
        for i in range(m):  # driver-loop: over one eta's regressors
            for j in range(m):  # driver-loop: over one eta's regressors
                sub[i * m + j] = g[idx[i] * nb + idx[j]]
        if not _chol64(sub, m):
            raise Error("ValueError: SAEM: a covariate effect on a parameter with an exponential random effect "
                        "does not vary across the subjects (its regression is singular)")
    return g^


def saem_fit_on[S: SaemBackend, B: NlmeBackend](mut sb: S, mut be: B, req: NlmeRequest, st: SaemSettings,
                                                 cls: SaemClasses, n_sub: Int, n_obs: Int) raises -> SaemFitResult:
    """SAEM from req.phi (module note). `sb` runs the SAEM passes; `be` is the
    family's FOCEI backend over the same records (linearisation, conditional
    modes, diagnostics)."""
    var sh = req.sh.copy()
    var p = sh.p
    var q = sh.q
    var phi = req.phi.copy()
    var res = SaemFitResult()
    # random-walk scales: sqrt(OMEGA_aa) rw_init for every block size (saemix domega2)
    var om0 = nlme_omega(sh, phi)
    var rw = List[Float64](length=MQ * MQ, fill=Float64(0.0))
    for a in range(q):  # driver-loop: over the etas
        for m in range(q):  # driver-loop: over the block sizes
            rw[a * MQ + m] = _m(sqrt(om0[a * q + a]), st.rw_init)
    var spar = List[Float32](length=SPAR_WORDS, fill=Float32(0.0))
    _fill_spar(spar, phi, rw)
    var gram = _gram(cls, sb.design(), n_sub)
    sb.init_chains(spar)
    var sa = List[Float64](length=SA_STAT_COLS, fill=Float64(0.0))
    var total = st.n_burn + st.n_exploratory + st.n_smoothing
    var inv_c = Float64(1.0) / Float64(st.n_chains)
    var jac = List[Float64](length=p * p, fill=Float64(0.0))
    res.history = List[Float64](capacity=total * p)
    var n_eval = 0
    var opts = NlmeOptions(st.optimization_iter, st.optimization_tol, False, COVMAT_SANDWICH)  # merge-wave-5: nlme-2's matrix field (no covariance step here)
    # lane pmx-gaps-2: the numerical M-step's result and its (empty) bounds map made once, outside the iterations
    # (the optimiser overwrites every field it reports: phi, ofv, grad, n_iter, n_eval, status)
    var opt = NlmeFitResult()
    var no_map = NlmeFree()
    for it in range(1, total + 1):  # driver-loop: over SAEM iterations
        _fill_spar(spar, phi, rw)
        var stv = sb.mcmc(spar, it)
        _check_stats(stv, it)
        _adapt(rw, stv, q, it, st)
        if it > st.n_burn:
            var k = it - st.n_burn
            var gamma = saem_gamma(k, st.n_exploratory, st.exploratory_alpha, st.smoothing_alpha)
            for i in range(SA_STAT_COLS):  # driver-loop: over the statistics' words
                sa[i] = sa[i] + _m(gamma, _m(Float64(stv[i]), inv_c) - sa[i])
            var anneal = k <= st.n_annealing
            _mstep_closed(sh, cls, sa, gram, n_sub, n_obs, anneal, st.annealing_factor, phi)
            if cls.has_b:
                nlme_optimize_on[S, False](sb, no_map, phi, p, opts, opt)
                n_eval += opt.n_eval
                for i in range(p):  # driver-loop: over the outer parameters
                    if cls.bmask[i] != Float32(0.0):
                        phi[i] = phi[i] + _m(gamma, opt.phi[i] - phi[i])
        var rep = nlme_reported(sh, phi, jac)
        for i in range(p):  # driver-loop: over the outer parameters
            res.history.append(rep[i])
    # ---- after the iterations, at the estimate: conditional moments and the SA Fisher information
    var fim = req.opts.covariance
    var gacc = List[Float64](length=p * p, fill=Float64(0.0))
    for t in range(1, st.n_fim_iter + 1):  # driver-loop: over the post-estimation iterations
        _fill_spar(spar, phi, rw)
        var stv = sb.mcmc(spar, total + t)
        _check_stats(stv, total + t)
        _adapt(rw, stv, q, total + t, st)
        var gamma = Float64(1.0) / Float64(t)
        var gs = sb.fim_step(spar, Float32(gamma), fim)
        if fim:
            for i in range(p * p):  # driver-loop: over the information's entries (p <= 30)
                gacc[i] = gacc[i] + _m(gamma, Float64(gs[i]) - gacc[i])
    var nan = nan_f64()
    if fim:
        var cross = sb.fim_cross()
        var info = List[Float64](length=p * p, fill=Float64(0.0))
        for i in range(p * p):  # driver-loop: over the information's entries (p <= 30)
            info[i] = gacc[i] + _m(Float64(0.25), Float64(cross[i]))
        var rep_s = List[Float64]()
        var se_s = List[Float64]()
        var cov_s = List[Float64]()
        res.base.cov_ok = _cov_from_info(sh, phi, info, rep_s, se_s, cov_s)
        if not res.base.cov_ok:
            # lane pmx-gaps-1: the failure is named, in the family's NONMEM-style words (nlme/driver.mojo
            # `_cov_fail`); the standard errors stay NaN, never replaced
            res.base.cov_message = String("FISHER INFORMATION MATRIX (STOCHASTIC APPROXIMATION) NOT POSITIVE "
                                          + "DEFINITE. COVARIANCE STEP ABORTED")
        res.base.rep = rep_s^
        res.base.se = se_s^
        res.base.cov_rep = cov_s^
    else:
        res.base.rep = nlme_reported(sh, phi, jac)
        res.base.se = List[Float64](length=p, fill=nan)
        res.base.cov_rep = List[Float64](length=p * p, fill=nan)
    # merge-wave-5: lane nlme-2's covariance outputs (correlation, its eigenvalues and condition number) for the
    # SA Fisher-information covariance, as nlme_covariance makes them; NaN when it was not asked or failed
    # (cond stays NaN; cov_message "" from NlmeFitResult() unless the information failed, lane pmx-gaps-1)
    if fim and res.base.cov_ok:
        res.base.corr = List[Float64](length=p * p, fill=Float64(0.0))
        nlme_correlation(res.base, p)
    else:
        res.base.corr = List[Float64](length=p * p, fill=nan)
        res.base.eig = List[Float64](length=p, fill=nan)
    res.cond_mean = sb.cond_mean()
    res.cond_var = sb.cond_var()
    # ---- the log-likelihood by importance sampling
    var l2pi = identical_log64(_m(Float64(2.0), _PI))
    var isv = sb.is_ll(_phi32(phi), st.n_is_samples, st.is_df, Float32(saem_t_const(st.is_df)))
    var ofv_is = Float64(isv[0]) + _m(Float64(n_sub), _m(Float64(2.0), identical_log64(Float64(st.n_is_samples)))
                                      + _m(Float64(q), l2pi))
    res.base.ofv = ofv_is
    res.loglik_is = _m(Float64(-0.5), ofv_is + _m(Float64(n_obs), l2pi))
    # ---- linearisation: the FOCEI objective at the estimate, from the conditional means to the modes
    be.set_etas(res.cond_mean)
    var phi32 = _phi32(phi)
    var lin = be.evaluate(phi32, True)
    be.accept()
    res.ofv_lin = nlme_sum_ofv(lin)  # merge-wave-5: with nlme-2's compensated low word, as nlme_fit_on reads it
    res.loglik_lin = _m(Float64(-0.5), res.ofv_lin + _m(Float64(n_obs), l2pi))
    res.base.grad = List[Float64](length=p, fill=Float64(0.0))
    for i in range(p):  # driver-loop: over the outer parameters
        res.base.grad[i] = Float64(lin[1 + i])
    if fim:
        var s32 = be.cross_products(p)
        var info_l = List[Float64](length=p * p, fill=Float64(0.0))
        for i in range(p * p):  # driver-loop: over S's entries (p <= 30)
            info_l[i] = _m(Float64(0.25), Float64(s32[i]))
        var rep_l = List[Float64]()
        var se_l = List[Float64]()
        var cov_l = List[Float64]()
        res.cov_lin_ok = _cov_from_info(sh, phi, info_l, rep_l, se_l, cov_l)
        res.se_lin = se_l^
        res.cov_lin = cov_l^
    else:
        res.se_lin = List[Float64](length=p, fill=nan)
        res.cov_lin = List[Float64](length=p * p, fill=nan)
    res.base.dg = be.diagnostics(phi32, False, True)
    res.base.eta = be.etas()
    var stt = be.stats(q)
    var omega = nlme_omega(sh, phi)
    nlme_shrinkage(stt, q, n_sub, omega, res.base)
    # lane pmx-gaps-2: NONMEM's VR and EBV forms (the EBV form from the FOCEI conditional variances at the modes)
    nlme_shrinkage_forms(be.ebv(phi32, q), q, n_sub, omega, res.base)
    res.base.n_iter = total
    res.base.n_eval = n_eval + 1
    res.base.status = 0
    res.base.phi = phi^
    return res^
