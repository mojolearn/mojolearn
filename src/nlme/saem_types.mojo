# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAEM's typed settings, its parameter classes and its result (lane saem-1,
2026-11-29). The door (bindings/nlme_saem_unpack.mojo) fills `SaemSettings`
once per fit; `saem_classes` reads the model's spec words once per fit. Typed
Mojo only."""
from nlme.layout import (
    MQ, MC, SP_ETA_OF, SP_ETA_KIND, SP_COV_PARAM, SP_COV_KIND, SP_ERROR, ETA_EXPONENTIAL, COV_LINEAR,
    ERROR_COMBINED,
)
from nlme.driver import NlmeFitResult, NlmeShape
from nlme.saem import SW_NCHAIN, SW_NSUB, SW_N1, SW_N2, SW_N3, SW_PSI, SW_ETAP, SW_COVA, SW_WORDS


struct SaemSettings(Copyable, Movable):
    """The SAEM settings (python/mojolearn/_pmx_estimator.py documents each; the saemix
    and Monolix names beside them)."""
    var n_burn: Int            # saemix nbiter.burn
    var n_exploratory: Int     # K1: saemix nbiter.saemix[1], Monolix nbExploratoryIterations
    var n_smoothing: Int       # K2: saemix nbiter.saemix[2], Monolix nbSmoothingIterations
    var exploratory_alpha: Float64  # Monolix exploratoryAlpha: step 1 / k^alpha in K1
    var smoothing_alpha: Float64    # Monolix smoothingAlpha: step 1 / k^alpha in K2
    var n_annealing: Int       # saemix nbiter.sa (iterations of K1 with annealing)
    var annealing_factor: Float64   # saemix alpha.sa, Monolix tauOmega / tauErrorModel
    var n_chains: Int          # saemix nb.chains
    var n1: Int                # saemix nbiter.mcmc: kernel 1, 2, 3 iterations
    var n2: Int
    var n3: Int
    var target_acceptance: Float64  # saemix proba.mcmc
    var rw_step: Float64       # saemix stepsize.rw
    var rw_init: Float64       # saemix rw.init
    var optimization_iter: Int      # Monolix optimizationIterations
    var optimization_tol: Float64   # Monolix optimizationTolerance
    var n_fim_iter: Int        # Monolix standard errors by stochastic approximation: iterations
    var n_is_samples: Int      # saemix nmc.is
    var is_df: Int             # saemix nu.is
    var seed: UInt64           # saemix seed

    def __init__(out self):
        self.n_burn = 5
        self.n_exploratory = 300
        self.n_smoothing = 100
        self.exploratory_alpha = Float64(0.0)
        self.smoothing_alpha = Float64(1.0)
        self.n_annealing = 150
        self.annealing_factor = Float64(0.97)
        self.n_chains = 1
        self.n1 = 2
        self.n2 = 2
        self.n3 = 2
        self.target_acceptance = Float64(0.4)
        self.rw_step = Float64(0.4)
        self.rw_init = Float64(0.5)
        self.optimization_iter = 20
        self.optimization_tol = Float64(1e-4)
        self.n_fim_iter = 200
        self.n_is_samples = 5000
        self.is_df = 4
        self.seed = UInt64(23456)


@always_inline
def _finite(x: Float64) -> Bool:
    return (x - x) == Float64(0.0)


def saem_check(st: SaemSettings, n_sub: Int) raises:
    """Every refusal of the SAEM settings, once per fit."""
    if st.n_burn < 0 or st.n_exploratory < 0 or st.n_smoothing < 0:
        raise Error("ValueError: n_burn, n_exploratory and n_smoothing must be non-negative")
    if st.n_exploratory + st.n_smoothing < 1:
        raise Error("ValueError: SAEM needs at least one exploratory or smoothing iteration")
    if not _finite(st.exploratory_alpha) or st.exploratory_alpha < Float64(0.0):
        raise Error("ValueError: exploratory_alpha must be finite and non-negative")
    if not _finite(st.smoothing_alpha) or not (st.smoothing_alpha > Float64(0.0)) or st.smoothing_alpha > Float64(1.0):
        raise Error("ValueError: smoothing_alpha must be in (0, 1]")
    if st.n_annealing < 0:
        raise Error("ValueError: n_annealing must be non-negative")
    if not _finite(st.annealing_factor) or not (st.annealing_factor > Float64(0.0)) or st.annealing_factor > Float64(1.0):
        raise Error("ValueError: annealing_factor must be in (0, 1]")
    if st.n_chains < 1:
        raise Error("ValueError: n_chains must be at least 1")
    if Int64(st.n_chains) * Int64(n_sub) >= Int64(2147483647):
        raise Error("ValueError: n_chains times the subjects exceeds 2^31")
    if st.n1 < 0 or st.n2 < 0 or st.n3 < 0 or st.n1 + st.n2 + st.n3 < 1:
        raise Error("ValueError: n_kernel_iter must be three non-negative counts, not all zero")
    if not (st.target_acceptance > Float64(0.0)) or not (st.target_acceptance < Float64(1.0)):
        raise Error("ValueError: target_acceptance must be in (0, 1)")
    if not _finite(st.rw_step) or st.rw_step < Float64(0.0) or not (st.rw_step * st.target_acceptance < Float64(1.0)):
        raise Error("ValueError: rw_step must be non-negative with rw_step * target_acceptance < 1")
    if not _finite(st.rw_init) or not (st.rw_init > Float64(0.0)):
        raise Error("ValueError: rw_init must be finite and positive")
    if st.optimization_iter < 1:
        raise Error("ValueError: optimization_iter must be at least 1")
    if not _finite(st.optimization_tol) or not (st.optimization_tol > Float64(0.0)):
        raise Error("ValueError: optimization_tol must be finite and positive")
    if st.n_fim_iter < 1:
        raise Error("ValueError: n_fim_iter must be at least 1")
    if st.n_is_samples < 1:
        raise Error("ValueError: n_is_samples must be at least 1")
    if st.is_df < 1 or st.is_df > 1000:
        raise Error("ValueError: is_df must be an integer between 1 and 1000")


struct SaemClasses(Copyable, Movable):
    """How each outer parameter is estimated (once per fit):
    closed form (log THETA of a parameter with an exponential random effect,
    the THETA of a power or exponential covariate effect on such a parameter,
    OMEGA, an additive or a proportional SIGMA) or by the numerical M-step
    (every other THETA, a combined error's SIGMA): `bmask`."""
    var psi: List[Int]       # MQ: 1 when eta a is exponential (its chain holds log P)
    var etap: List[Int]      # MQ: the structural parameter of eta a (-1 for none)
    var cova: List[Int]      # MC: 1 when covariate effect c is mu-referenced
    var bmask: List[Float32]  # p: 1 for a parameter of the numerical M-step
    var has_b: Bool
    var u_eta: List[Int]     # regression unknown -> its eta
    var u_cov: List[Int]     # regression unknown -> its covariate effect (-1: the intercept, log THETA)
    var u_phi: List[Int]     # regression unknown -> its phi index

    def __init__(out self):
        self.psi = List[Int](length=MQ, fill=0)
        self.etap = List[Int](length=MQ, fill=-1)
        self.cova = List[Int](length=MC, fill=0)
        self.bmask = List[Float32]()
        self.has_b = False
        self.u_eta = List[Int]()
        self.u_cov = List[Int]()
        self.u_phi = List[Int]()


def saem_classes(spec: List[Int32], sh: NlmeShape) -> SaemClasses:
    var cls = SaemClasses()
    var mu_ref = List[Bool](length=sh.k, fill=False)
    for k in range(sh.k):  # driver-loop: over the structural parameters
        var a = Int(spec[SP_ETA_OF + k])
        if a >= 0:
            cls.etap[a] = k
            if Int(spec[SP_ETA_KIND + k]) == ETA_EXPONENTIAL:
                cls.psi[a] = 1
                mu_ref[k] = True
    for e in range(sh.c):  # driver-loop: over the covariate effects
        if mu_ref[Int(spec[SP_COV_PARAM + e])] and Int(spec[SP_COV_KIND + e]) != COV_LINEAR:
            cls.cova[e] = 1
    cls.bmask = List[Float32](length=sh.p, fill=Float32(0.0))
    for k in range(sh.k):  # driver-loop: over the structural parameters
        if not mu_ref[k]:
            cls.bmask[k] = Float32(1.0)
    for e in range(sh.c):  # driver-loop: over the covariate effects
        if cls.cova[e] == 0:
            cls.bmask[sh.k + e] = Float32(1.0)
    # lane pmx-gaps-2: both combined forms (codes 2, 3) estimate their two sds numerically
    if Int(spec[SP_ERROR]) >= ERROR_COMBINED:
        for i in range(sh.nsig):  # driver-loop: over the residual parameters
            cls.bmask[sh.k + sh.c + sh.nom + i] = Float32(1.0)
    for i in range(sh.p):  # driver-loop: over the outer parameters
        if cls.bmask[i] != Float32(0.0):
            cls.has_b = True
    for a in range(sh.q):  # driver-loop: over the etas
        if cls.psi[a] == 0:
            continue
        var k = cls.etap[a]
        cls.u_eta.append(a)
        cls.u_cov.append(-1)
        cls.u_phi.append(k)
        for e in range(sh.c):  # driver-loop: over the covariate effects
            if cls.cova[e] != 0 and Int(spec[SP_COV_PARAM + e]) == k:
                cls.u_eta.append(a)
                cls.u_cov.append(e)
                cls.u_phi.append(sh.k + e)
    return cls^


def saem_words(cls: SaemClasses, st: SaemSettings, n_sub: Int) -> List[Int32]:
    var sw = List[Int32](length=SW_WORDS, fill=Int32(0))
    sw[SW_NCHAIN] = Int32(st.n_chains)
    sw[SW_NSUB] = Int32(n_sub)
    sw[SW_N1] = Int32(st.n1)
    sw[SW_N2] = Int32(st.n2)
    sw[SW_N3] = Int32(st.n3)
    for a in range(MQ):  # driver-loop: over the eta slots
        sw[SW_PSI + a] = Int32(cls.psi[a])
        sw[SW_ETAP + a] = Int32(cls.etap[a])
    for e in range(MC):  # driver-loop: over the covariate effect slots
        sw[SW_COVA + e] = Int32(cls.cova[e])
    return sw^


struct SaemFitResult(Movable):
    """The SAEM fit: the family's result (estimates, the stochastic
    approximation covariance, the importance-sampling OFV, conditional modes,
    diagnostics) and what only SAEM has."""
    var base: NlmeFitResult
    var ofv_lin: Float64           # the FOCEI objective at the estimate (linearisation)
    var loglik_is: Float64         # log-likelihood by importance sampling (with its constants)
    var loglik_lin: Float64        # log-likelihood by linearisation (with its constants)
    var cov_lin: List[Float64]     # reported covariance by linearisation (p x p)
    var se_lin: List[Float64]
    var cov_lin_ok: Bool
    var cond_mean: List[Float32]   # n_sub x MQ: the conditional mean of eta
    var cond_var: List[Float32]    # n_sub x MQ: the conditional variance of eta
    var history: List[Float64]     # n_iter x p: the reported estimates after each iteration

    def __init__(out self):
        self.base = NlmeFitResult()
        self.ofv_lin = Float64(0.0)
        self.loglik_is = Float64(0.0)
        self.loglik_lin = Float64(0.0)
        self.cov_lin = List[Float64]()
        self.se_lin = List[Float64]()
        self.cov_lin_ok = False
        self.cond_mean = List[Float32]()
        self.cond_var = List[Float32]()
        self.history = List[Float64]()
