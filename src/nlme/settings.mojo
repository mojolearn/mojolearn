# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    omega_params, sigma_params, MKX, SP_EXT, SP_ALAG_K, SP_F_K, SP_R_K, SP_D_K, ERROR_ADDITIVE, ERROR_COMBINED1,
)
from nlme.driver import NlmeOptions, NlmeShape
from nlme.fit import NlmeRequest
from nlme.bounds import NlmeFree, FREE_IDENTITY, FREE_FIXED, FREE_LOWER, FREE_UPPER, FREE_BOTH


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
    # lane pmx-gaps-2: THETA bounds (NONMEM $THETA (lower, initial, upper)) and FIX, per structural THETA (MKMAX
    # slots) and per covariate THETA (MC slots); OMEGA FIX per diagonal entry or for the whole (full) block; SIGMA FIX
    var theta_has_lo: List[Bool]
    var theta_lo: List[Float64]
    var theta_has_hi: List[Bool]
    var theta_hi: List[Float64]
    var theta_fixed: List[Bool]
    var cov_has_lo: List[Bool]
    var cov_lo: List[Float64]
    var cov_has_hi: List[Bool]
    var cov_hi: List[Float64]
    var cov_fixed: List[Bool]
    var omega_fixed: List[Bool]    # MQ: a diagonal OMEGA's entries
    var omega_block_fixed: Bool    # the whole OMEGA (diagonal or full block)
    var sigma_fixed: List[Bool]    # 2
    # lane pmx-gaps-2: ALAG1 and F1 as estimated structural parameters (after the model's own, in that order)
    var dose_alag: Bool
    var dose_f: Bool
    # lane w802: R1 and D1 (the modelled rate and duration of RATE -1 / RATE -2 infusions into CMT 1), after those
    var dose_r: Bool
    var dose_d: Bool

    def __init__(out self, model: Int, method: Int, error: Int):
        self.dose_alag = False
        self.dose_f = False
        self.dose_r = False
        self.dose_d = False
        self.theta_has_lo = List[Bool](length=MKMAX, fill=False)
        self.theta_lo = List[Float64](length=MKMAX, fill=Float64(0.0))
        self.theta_has_hi = List[Bool](length=MKMAX, fill=False)
        self.theta_hi = List[Float64](length=MKMAX, fill=Float64(0.0))
        self.theta_fixed = List[Bool](length=MKMAX, fill=False)
        self.cov_has_lo = List[Bool](length=MC, fill=False)
        self.cov_lo = List[Float64](length=MC, fill=Float64(0.0))
        self.cov_has_hi = List[Bool](length=MC, fill=False)
        self.cov_hi = List[Float64](length=MC, fill=Float64(0.0))
        self.cov_fixed = List[Bool](length=MC, fill=False)
        self.omega_fixed = List[Bool](length=MQ, fill=False)
        self.omega_block_fixed = False
        self.sigma_fixed = List[Bool](length=2, fill=False)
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
    # lane pmx-gaps-2: ALAG1 and F1 follow the model's own parameters; with them, or the combined error whose
    # standard deviations add, the fit runs at the extended width MKX (nlme/layout.mojo)
    var k_model = k
    var alag_k = -1
    var f_k = -1
    if st.dose_alag:
        alag_k = k
        k += 1
    if st.dose_f:
        f_k = k
        k += 1
    # lane w802: then R1 and D1
    var r_k = -1
    var d_k = -1
    if st.dose_r:
        r_k = k
        k += 1
    if st.dose_d:
        d_k = k
        k += 1
    var ext = st.dose_alag or st.dose_f or st.dose_r or st.dose_d or st.error == ERROR_COMBINED1
    if k > MKX:
        raise Error("ValueError: the model has " + String(k_model) + " parameters; with ALAG1 / F1 / R1 / D1 at most "
                    + String(MKX) + " structural parameters are supported")
    if st.error < ERROR_ADDITIVE or st.error > ERROR_COMBINED1:
        raise Error("ValueError: unknown error model code " + String(st.error))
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
    spec[SP_EXT] = Int32(1) if ext else Int32(0)
    spec[SP_ALAG_K] = Int32(alag_k)
    spec[SP_F_K] = Int32(f_k)
    spec[SP_R_K] = Int32(r_k)
    spec[SP_D_K] = Int32(d_k)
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
    var fr = _free_map(st, phi, k, c, q, full, nom, nsig)
    return NlmeRequest(spec^, fs^, phi^, sh^, st.method, NlmeOptions(st.max_iter, st.tol, st.covariance, st.matrix),
                       List[Float32](), UInt64(0), False, 1, fr^)


@always_inline
def _finite(x: Float64) -> Bool:
    return (x - x) == Float64(0.0)


def _bounded(mut fr: NlmeFree, i: Int, has_lo: Bool, lo: Float64, has_hi: Bool, hi: Float64, init: Float64,
             structural: Bool, what: String) raises:
    """Phi entry i's transform from its bounds (nlme/bounds.mojo); `init` is the natural-scale initial value. A
    structural THETA's natural lower bound is 0 (phi holds its log)."""
    if (has_lo and not _finite(lo)) or (has_hi and not _finite(hi)):
        raise Error("ValueError: the bounds of " + what + " must be finite numbers (None for no bound)")
    if structural and has_lo and lo < Float64(0.0):
        raise Error("ValueError: the lower bound of " + what + " must be at least 0 (a typical value is positive)")
    var lower = has_lo and (lo > Float64(0.0) or not structural)
    var l = lo if has_lo else Float64(0.0)
    if (lower or (structural and has_hi)) and not (l < init):
        raise Error("ValueError: the initial value of " + what + " must lie above its lower bound (NONMEM's "
                    "lower < initial < upper)")
    if has_hi and not (init < hi):
        raise Error("ValueError: the initial value of " + what + " must lie below its upper bound (NONMEM's "
                    "lower < initial < upper)")
    fr.lo[i] = l
    fr.hi[i] = hi if has_hi else Float64(0.0)
    if has_hi and (lower or structural):
        fr.code[i] = FREE_BOTH
    elif has_hi:
        fr.code[i] = FREE_UPPER
    elif lower:
        fr.code[i] = FREE_LOWER


def _free_map(st: NlmeSettings, phi: List[Float64], k: Int, c: Int, q: Int, full: Bool, nom: Int,
              nsig: Int) raises -> NlmeFree:
    """THETA bounds and fixed parameters (lane pmx-gaps-2): per phi entry its transform (nlme/bounds.mojo). Without
    any bound or FIX the map is empty (`mapped` False) and the fit runs the code it ran before the map existed."""
    var p = len(phi)
    var fr = NlmeFree()
    fr.p = p
    fr.code = List[Int](length=p, fill=FREE_IDENTITY)
    fr.lo = List[Float64](length=p, fill=Float64(0.0))
    fr.hi = List[Float64](length=p, fill=Float64(0.0))
    fr.log_out = List[Bool](length=p, fill=False)
    fr.hold = phi.copy()
    fr.given = List[Float64](length=k, fill=Float64(0.0))
    for i in range(k):  # driver-loop: over the structural parameters
        fr.log_out[i] = True
        fr.given[i] = st.theta[i]
        var what = "THETA " + String(i + 1)
        _bounded(fr, i, st.theta_has_lo[i], st.theta_lo[i], st.theta_has_hi[i], st.theta_hi[i], st.theta[i], True,
                 what)
        if st.theta_fixed[i]:
            fr.code[i] = FREE_FIXED
    for e in range(c):  # driver-loop: over the covariate effects
        var what = "covariate effect " + String(e + 1)
        _bounded(fr, k + e, st.cov_has_lo[e], st.cov_lo[e], st.cov_has_hi[e], st.cov_hi[e], st.cov_init[e], False,
                 what)
        if st.cov_fixed[e]:
            fr.code[k + e] = FREE_FIXED
    var om = k + c
    if st.omega_block_fixed:
        for i in range(nom):  # driver-loop: over the OMEGA parameters
            fr.code[om + i] = FREE_FIXED
    else:
        for a in range(MQ):  # driver-loop: over the eta slots
            if st.omega_fixed[a] and (full or a >= q):
                raise Error("ValueError: omega_fixed per eta needs a diagonal omega with that eta; a full OMEGA block "
                            "is fixed whole (omega_fixed=True), as NONMEM's $OMEGA BLOCK(n) FIX")
            if st.omega_fixed[a]:
                fr.code[om + a] = FREE_FIXED
    for i in range(2):  # driver-loop: over the residual parameter slots
        if st.sigma_fixed[i] and i >= nsig:
            raise Error("ValueError: sigma_fixed names more residual parameters than the error model has")
        if st.sigma_fixed[i]:
            fr.code[om + nom + i] = FREE_FIXED
    for i in range(p):  # driver-loop: over the outer parameters
        if fr.code[i] != FREE_IDENTITY:
            fr.mapped = True
        if fr.code[i] != FREE_FIXED:
            fr.idx.append(i)
    if not fr.mapped:
        return NlmeFree()
    if len(fr.idx) == 0:
        raise Error("ValueError: every parameter is fixed; nothing is left to estimate")
    if st.method == METHOD_SAEM:
        raise Error("ValueError: THETA bounds and fixed parameters are supported by method 'fo', 'foce', 'focei' "
                    "and 'laplace'; with method='saem' leave theta_bounds, covariate_bounds and the *_fixed "
                    "settings at None")
    return fr^
