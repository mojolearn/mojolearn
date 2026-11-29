# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed estimator settings and their request (lane nlme-1): what the
door unpacks from the constructor values (bindings/nlme_native_door.mojo
`_settings`) and what the native check builds directly
(nlme/checks/nlme_check.mojo). `nlme_request` validates the values and lays
out the spec words and the starting phi (nlme/layout.mojo). Typed Mojo only."""
from std.math import sqrt
from checks.numerics import identical_log64, identical_mul64
from nlme.layout import (
    MKMAX, MP, MQ, MC, SPEC_WORDS, FSPEC_WORDS, SP_MODEL, SP_METHOD, SP_ERROR, SP_K, SP_Q, SP_C, SP_OMFULL, SP_NSIG,
    SP_P, SP_MAXINNER, SP_ZF, SP_NOM, SP_ETA_OF, SP_ETA_KIND, SP_COV_PARAM, SP_COV_COL, SP_COV_KIND,
    FS_COV_REF, FS_INNER_TOL, COV_POWER, COVMAT_SANDWICH, COVMAT_S, METHOD_FO, METHOD_SAEM, model_params,
    omega_params, sigma_params,
)
from nlme.driver import NlmeOptions, NlmeShape
from nlme.fit import NlmeRequest


struct NlmeSettings(Copyable, Movable):
    var model: Int
    var method: Int
    var error: Int
    var theta: List[Float64]       # K initial typical values
    var eta_of: List[Int]          # MKMAX: eta index of each parameter, -1 for none (lane pmx-gaps-1: every width)
    var eta_kind: List[Int]        # MKMAX
    var q: Int
    var omega: List[Float64]       # q variances, or q x q (row-major) when omega_full
    var omega_full: Bool
    var sigma: List[Float64]       # residual variances
    var c: Int
    var cov_param: List[Int]       # MC
    var cov_col: List[Int]
    var cov_kind: List[Int]
    var cov_ref: List[Float64]
    var cov_init: List[Float64]
    var max_iter: Int
    var max_inner: Int
    var tol: Float64
    var covariance: Bool
    var matrix: Int                # COVMAT_* (lane nlme-2)

    def __init__(out self, model: Int, method: Int, error: Int):
        self.model = model
        self.method = method
        self.error = error
        self.theta = List[Float64]()
        self.eta_of = List[Int](length=MKMAX, fill=-1)
        self.eta_kind = List[Int](length=MKMAX, fill=0)
        self.q = 0
        self.omega = List[Float64]()
        self.omega_full = False
        self.sigma = List[Float64]()
        self.c = 0
        self.cov_param = List[Int](length=MC, fill=0)
        self.cov_col = List[Int](length=MC, fill=0)
        self.cov_kind = List[Int](length=MC, fill=0)
        self.cov_ref = List[Float64](length=MC, fill=Float64(0.0))
        self.cov_init = List[Float64](length=MC, fill=Float64(0.0))
        self.max_iter = 200
        self.max_inner = 50
        self.tol = Float64(1e-6)
        self.covariance = True
        self.matrix = COVMAT_SANDWICH


@always_inline
def _finite_positive(x: Float64) -> Bool:
    return (x - x) == Float64(0.0) and x > Float64(0.0)


def nlme_request(st: NlmeSettings) raises -> NlmeRequest:
    """Validate the settings and lay out the spec words and phi0."""
    var k = model_params(st.model)
    if k == 0:
        raise Error("ValueError: unknown model code " + String(st.model))
    if len(st.theta) != k:
        raise Error("ValueError: theta must have " + String(k) + " values for this model, got " + String(len(st.theta)))
    for i in range(k):  # driver-loop: over the structural parameters
        if not _finite_positive(st.theta[i]):
            raise Error("ValueError: every theta value must be finite and positive")
    var q = st.q
    if q < 1 or q > MQ:
        raise Error("ValueError: the model needs between 1 and " + String(MQ) + " random effects")
    var om_phi = List[Float64]()
    var full = st.omega_full
    if full:
        if len(st.omega) != q * q:
            raise Error("ValueError: a full omega must be " + String(q) + " x " + String(q))
        var a64 = st.omega.copy()
        for i in range(q):  # driver-loop: over OMEGA's rows
            for j in range(i):  # driver-loop: over OMEGA's columns
                if a64[i * q + j] != a64[j * q + i]:
                    raise Error("ValueError: omega must be symmetric")
        for j in range(q):  # driver-loop: over OMEGA's columns
            var dd = a64[j * q + j]
            for kk in range(j):  # driver-loop: over OMEGA's columns
                dd = dd - identical_mul64(a64[j * q + kk], a64[j * q + kk])
            if not _finite_positive(dd):
                raise Error("ValueError: omega must be positive definite")
            var l = sqrt(dd)
            a64[j * q + j] = l
            for i in range(j + 1, q):  # driver-loop: over OMEGA's rows
                var s = a64[i * q + j]
                for kk in range(j):  # driver-loop: over OMEGA's columns
                    s = s - identical_mul64(a64[i * q + kk], a64[j * q + kk])
                a64[i * q + j] = s / l
        for a in range(q):  # driver-loop: over the etas
            om_phi.append(identical_log64(a64[a * q + a]))
        for a in range(1, q):  # driver-loop: over OMEGA's rows
            for b in range(a):  # driver-loop: over OMEGA's columns
                om_phi.append(a64[a * q + b])
    else:
        if len(st.omega) != q:
            raise Error("ValueError: omega must hold " + String(q) + " variances (one per eta) or a " + String(q)
                        + " x " + String(q) + " matrix")
        for a in range(q):  # driver-loop: over the etas
            if not _finite_positive(st.omega[a]):
                raise Error("ValueError: every omega variance must be finite and positive")
            om_phi.append(Float64(0.5) * identical_log64(st.omega[a]))
    var nsig = sigma_params(st.error)
    if len(st.sigma) != nsig:
        raise Error("ValueError: sigma must hold " + String(nsig) + " variance(s) for this error model")
    for i in range(nsig):  # driver-loop: over the residual parameters
        if not _finite_positive(st.sigma[i]):
            raise Error("ValueError: every sigma variance must be finite and positive")
    var c = st.c
    if c < 0 or c > MC:
        raise Error("ValueError: at most " + String(MC) + " covariate effects are supported")
    for e in range(c):  # driver-loop: over the covariate effects
        if st.cov_param[e] < 0 or st.cov_param[e] >= k or st.cov_col[e] < 0:
            raise Error("ValueError: a covariate effect names no parameter or column of this model")
        if not ((st.cov_ref[e] - st.cov_ref[e]) == Float64(0.0)) or not ((st.cov_init[e] - st.cov_init[e]) == Float64(0.0)):
            raise Error("ValueError: a covariate's reference and initial value must be finite")
        if st.cov_kind[e] == COV_POWER and not (st.cov_ref[e] > Float64(0.0)):
            raise Error("ValueError: a power covariate effect needs a positive reference")
    if st.max_iter < 1 or st.max_inner < 1:
        raise Error("ValueError: max_iter and max_inner_iter must be at least 1")
    if not _finite_positive(st.tol):
        raise Error("ValueError: tol must be finite and positive")
    # merge-wave-5: SAEM (4, lane saem-1) after Laplace (3, lane nlme-2); the door routes SAEM to its own driver
    if st.method < METHOD_FO or st.method > METHOD_SAEM:
        raise Error("ValueError: unknown method code " + String(st.method))
    if st.matrix < COVMAT_SANDWICH or st.matrix > COVMAT_S:
        raise Error("ValueError: unknown covariance matrix code " + String(st.matrix))
    var nom = omega_params(q, full)
    var p = k + c + nom + nsig
    # lane pmx-gaps-1: the per-subject output row holds MP outer parameters; only a seven-parameter
    # three-compartment model with a full OMEGA, many covariate effects and a combined error can exceed it
    if p > MP:
        raise Error("ValueError: the model has " + String(p) + " estimated parameters; at most " + String(MP)
                    + " are supported (use fewer covariate effects, a diagonal omega or fewer etas)")
    var spec = List[Int32](length=SPEC_WORDS, fill=Int32(0))
    spec[SP_MODEL] = Int32(st.model)
    spec[SP_METHOD] = Int32(st.method)
    spec[SP_ERROR] = Int32(st.error)
    spec[SP_K] = Int32(k)
    spec[SP_Q] = Int32(q)
    spec[SP_C] = Int32(c)
    spec[SP_OMFULL] = Int32(1) if full else Int32(0)
    spec[SP_NSIG] = Int32(nsig)
    spec[SP_P] = Int32(p)
    spec[SP_MAXINNER] = Int32(st.max_inner)
    spec[SP_ZF] = Int32(k + c)
    spec[SP_NOM] = Int32(nom)
    for i in range(MKMAX):  # driver-loop: over the structural parameter slots
        spec[SP_ETA_OF + i] = Int32(st.eta_of[i])
        spec[SP_ETA_KIND + i] = Int32(st.eta_kind[i])
    for e in range(MC):  # driver-loop: over the covariate effect slots
        spec[SP_COV_PARAM + e] = Int32(st.cov_param[e])
        spec[SP_COV_COL + e] = Int32(st.cov_col[e])
        spec[SP_COV_KIND + e] = Int32(st.cov_kind[e])
    var fs = List[Float32](length=FSPEC_WORDS, fill=Float32(0.0))
    for e in range(MC):  # driver-loop: over the covariate effect slots
        fs[FS_COV_REF + e] = Float32(st.cov_ref[e])
    fs[FS_INNER_TOL] = Float32(1.0e-5)
    var phi = List[Float64](capacity=p)
    for i in range(k):  # driver-loop: over the structural parameters
        phi.append(identical_log64(st.theta[i]))
    for e in range(c):  # driver-loop: over the covariate effects
        phi.append(st.cov_init[e])
    for i in range(nom):  # driver-loop: over the OMEGA parameters
        phi.append(om_phi[i])
    for i in range(nsig):  # driver-loop: over the residual parameters
        phi.append(Float64(0.5) * identical_log64(st.sigma[i]))
    var sh = NlmeShape(k, c, q, full, st.error, nom, nsig, p)
    return NlmeRequest(spec^, fs^, phi^, sh, st.method, NlmeOptions(st.max_iter, st.tol, st.covariance, st.matrix),
                       List[Float32](), UInt64(0), False, 1)
