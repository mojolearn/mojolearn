# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The mixed-models binding's typed operations table "mojolearn.mixedmodels.v1" (GPU-gap round, lane cov-nf-b,
2026-12-01): the operation words, the address / integer / float layouts of each operation, the decode of a call and
the publication of its outputs into the caller's buffers. Both tables use it: the device image's
(mixedmodels/native.mojo, GEE on the device column) and the host image's (mixedmodels/host/native.mojo, the host
column). The door (bindings/mixedmodels_gee_door.mojo) hands the words over with the GIL released (the shared
native descriptor transport, core/native_descriptor_abi.mojo; astro/plan.mojo's form). Typed Mojo only, no Python,
no GPU import, no module state."""
from mixedmodels.common import I32P, MmLayout, mm_f64_at as _f64, mm_layout
from mixedmodels.gee import GeeFit
from mixedmodels.lmm import LmmFit, lmm_packed
from mixedmodels.glmm import GlmmFit

comptime MM_NATIVE_ABI_NAME = "mojolearn.mixedmodels.v1"
comptime MM_NATIVE_OP_NUMERIC_MODE = 0
comptime MM_NATIVE_OP_GEE_FIT = 1
comptime MM_NATIVE_OP_LMM_FIT = 2
comptime MM_NATIVE_OP_GLMM_FIT = 3
comptime MM_NATIVE_OP_CONF_INT = 4
comptime MM_NATIVE_OP_PREDICT = 5
comptime MM_NATIVE_OP_GEE_GENERAL = 6  # its words: mixedmodels/gee_general.mojo GG_* / GI_*
comptime MM_NATIVE_OP_LMM_GENERAL = 7  # its words: mixedmodels/lmm_general.mojo LG_* / LI_*
comptime MM_NATIVE_OP_GEE_JOINT = 8  # lane w1116: the Jacobian of GEE's estimating equations at a fit's answer (JA_* / JW_*)
#: lane w1116: the gradient and Hessian of MixedGLM's Laplace objective at a fit's answer (KA_* / KW_*), and the gradient
#: of MixedLM's profiled objective at a fit's theta (LMM_GENERAL's own words: mixedmodels/lmm_general.mojo
#: `lmm_general_slope`)
comptime MM_NATIVE_OP_GLMM_CURVATURE = 9
comptime MM_NATIVE_OP_LMM_SLOPE = 10
comptime MM_NATIVE_OPERATIONS = 11
#: the most float words an operation takes
comptime MM_NATIVE_FLOATS = 3

#: GLMM_CURVATURE (mixedmodels/glmm_curvature.mojo): addresses, the model's rows as GLMM_FIT takes them (endog, exog,
#: exog_re, the int32 group codes), the fitted point (fe_params, then theta: K words), then the output, K + K K float64
#: words (the gradient, then the Hessian row-major); integer words n, p, q, groups, family; one float word: 0 for the
#: ANALYTIC derivatives (mixedmodels/glmm_deriv_words.mojo; what the member asks), or above 0 the relative step of the
#: central differences (mixedmodels/curvature.mojo MM_CURVATURE_STEP is 2^-10), the cross-check no product call asks.
comptime KA_Y = 0
comptime KA_X = 1
comptime KA_Z = 2
comptime KA_CODES = 3
comptime KA_POINT = 4
comptime KA_OUT = 5
comptime KA_LEN = 6
comptime KW_N = 0
comptime KW_P = 1
comptime KW_Q = 2
comptime KW_GROUPS = 3
comptime KW_FAMILY = 4
comptime KW_LEN = 5
comptime KF_STEP = 0
comptime KF_LEN = 1


def glmm_curvature_native_check(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """The table's own refusal of a malformed GLMM_CURVATURE call (the member admitted the values)."""
    if len(a) != KA_LEN or len(p) != KW_LEN or len(f) != KF_LEN:
        raise Error("mixedmodels native ABI: MixedGLM's curvature takes 6 addresses, 5 integer and 1 float words")
    for k in range(KA_LEN):  # small-loop(the call's addresses)
        if a[k] == 0:
            raise Error("mixedmodels native ABI: null address " + String(k))
    if p[KW_N] < 1 or p[KW_P] < 1 or p[KW_Q] < 1 or p[KW_GROUPS] < 1 or not (f[KF_STEP] >= 0.0):
        raise Error("mixedmodels native ABI: empty MixedGLM problem")


def glmm_curvature_native_point(a: List[Int], p: List[Int]) -> List[Float64]:
    """The fitted point's K = p + q (q + 1) / 2 words, copied from the caller's buffer."""
    var count = p[KW_P] + (p[KW_Q] * (p[KW_Q] + 1)) // 2
    var src = _f64(a[KA_POINT])
    var point = List[Float64](length=count, fill=0.0)
    for k in range(count):  # small-loop(the point's words)
        point[k] = src[unsafe_offset=k]
    return point^

#: GEE_JOINT (mixedmodels/gee_joint_words.mojo; asked by the member at the first read of `score_jacobian`): addresses,
#: the model's rows as GEE_FIT takes them (endog, exog, the offset, the exposure and the time or one dummy word each,
#: the int32 group codes), the fitted coefficients (p), then the output, `gee_joint_out(p)` float64 words.
comptime JA_Y = 0
comptime JA_X = 1
comptime JA_OFF = 2
comptime JA_EXPOSURE = 3
comptime JA_CODES = 4
comptime JA_TIME = 5
comptime JA_PARAMS = 6
comptime JA_OUT = 7
comptime JA_LEN = 8
#: GEE_JOINT integer words (JW_ESTIMATED: the fit estimated its dependence parameter)
comptime JW_N = 0
comptime JW_P = 1
comptime JW_GROUPS = 2
comptime JW_FAMILY = 3
comptime JW_COV = 4
comptime JW_ESTIMATED = 5
comptime JW_DDOF = 6
comptime JW_HAS_TIME = 7
comptime JW_HAS_OFFSET = 8
comptime JW_HAS_EXPOSURE = 9
comptime JW_LEN = 10
#: GEE_JOINT float words: the fitted dependence parameter
comptime JF_ALPHA = 0
comptime JF_LEN = 1


def gee_joint_native_check(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """The table's own refusal of a malformed GEE_JOINT call (the member admitted the values)."""
    if len(a) != JA_LEN or len(p) != JW_LEN or len(f) != JF_LEN:
        raise Error("mixedmodels native ABI: GEE's Jacobian takes 8 addresses, 10 integer and 1 float words")
    for k in range(JA_LEN):  # small-loop(the call's addresses)
        if a[k] == 0:
            raise Error("mixedmodels native ABI: null address " + String(k))
    if p[JW_N] < 1 or p[JW_P] < 1 or p[JW_GROUPS] < 1:
        raise Error("mixedmodels native ABI: empty GEE problem")


def gee_joint_native_layout(a: List[Int], p: List[Int]) -> MmLayout:
    """The group layout of the call, as `gee_native_layout` makes the fit's (the same placement of the same codes)."""
    return mm_layout(I32P(unsafe_from_address=a[JA_CODES]), p[JW_N], p[JW_GROUPS], _f64(a[JA_TIME]),
                     p[JW_HAS_TIME] != 0)

#: GEE_FIT addresses: the inputs (endog, exog row-major, the offset or one dummy word, the int32 group codes,
#: the time or one dummy word, the start), then the outputs (params p, robust p x p, naive p x p, means n,
#: residuals n, the float64 scalars [scale, alpha, score_norm], the Int scalars [n_iter, converged]), then the
#: exposure or one dummy word. The fixed part offset + log exposure is computed by the column that fits.
comptime GA_Y = 0
comptime GA_X = 1
comptime GA_OFF = 2
comptime GA_CODES = 3
comptime GA_TIME = 4
comptime GA_BETA0 = 5
comptime GA_PARAMS = 6
comptime GA_ROBUST = 7
comptime GA_NAIVE = 8
comptime GA_MU = 9
comptime GA_RESID = 10
comptime GA_SCALARS = 11
comptime GA_COUNTS = 12
comptime GA_EXPOSURE = 13
comptime GA_LEN = 14
#: GEE_FIT integer words
comptime GW_N = 0
comptime GW_P = 1
comptime GW_GROUPS = 2
comptime GW_FAMILY = 3
comptime GW_COV = 4
comptime GW_UPDATE_DEP = 5
comptime GW_MAXITER = 6
comptime GW_DDOF = 7
comptime GW_HAS_TIME = 8
comptime GW_HAS_OFFSET = 9
comptime GW_HAS_EXPOSURE = 10
comptime GW_START = 11  # 1: no start_params, and the family starts from the responses (gee_words.mojo THE START)
comptime GW_DEP_EVERY = 12  # params_niter
comptime GW_DEP_FIRST = 13  # first_dep_update
comptime GW_LEN = 14
#: GEE_FIT float words
comptime GF_CTOL = 0
comptime GF_SCALING = 1
comptime GF_LEN = 2


def gee_native_check(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """The table's own refusal of a malformed GEE call (the door admitted the values; this checks the transport)."""
    if len(a) != GA_LEN or len(p) != GW_LEN or len(f) != GF_LEN:
        raise Error("mixedmodels native ABI: GEE takes 14 addresses, 14 integer and 2 float words")
    for k in range(GA_LEN):  # small-loop(the call's addresses)
        if a[k] == 0:
            raise Error("mixedmodels native ABI: null address " + String(k))
    if p[GW_N] < 1 or p[GW_P] < 1 or p[GW_GROUPS] < 1:
        raise Error("mixedmodels native ABI: empty GEE problem")


def gee_native_layout(a: List[Int], p: List[Int]) -> MmLayout:
    """The group layout of the call (an integer stable placement, once per fit, on the host of either image)."""
    return mm_layout(I32P(unsafe_from_address=a[GA_CODES]), p[GW_N], p[GW_GROUPS], _f64(a[GA_TIME]),
                     p[GW_HAS_TIME] != 0)


def gee_native_beta0(a: List[Int], p: List[Int]) -> List[Float64]:
    var n = p[GW_P]
    var src = _f64(a[GA_BETA0])
    var out = List[Float64](length=n, fill=0.0)
    for k in range(n):  # small-loop(coefficients)
        out[k] = src[unsafe_offset=k]
    return out^


def gee_native_publish(a: List[Int], p: List[Int], fit: GeeFit):
    """Copy the fit into the caller's output buffers (sizes from the integer words)."""
    var n = p[GW_N]
    var q = p[GW_P]
    var params = _f64(a[GA_PARAMS])
    var robust = _f64(a[GA_ROBUST])
    var naive = _f64(a[GA_NAIVE])
    var mu = _f64(a[GA_MU])
    var resid = _f64(a[GA_RESID])
    for k in range(q):  # small-loop(coefficients)
        params[unsafe_offset=k] = fit.params[k]
    for k in range(q * q):  # small-loop(the covariance words)
        robust[unsafe_offset=k] = fit.cov_robust[k]
        naive[unsafe_offset=k] = fit.cov_naive[k]
    for i in range(n):  # data-loop: one copy of each row's two outputs (publication, no arithmetic)
        mu[unsafe_offset=i] = fit.mu[i]
        resid[unsafe_offset=i] = fit.resid[i]
    var scalars = _f64(a[GA_SCALARS])
    scalars[unsafe_offset=0] = fit.scale
    scalars[unsafe_offset=1] = fit.alpha
    scalars[unsafe_offset=2] = fit.score_norm
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[GA_COUNTS])
    counts[unsafe_offset=0] = fit.n_iter
    counts[unsafe_offset=1] = 1 if fit.converged else 0


#: LMM_FIT addresses (MixedLM): the inputs (endog, exog, exog_re row-major, the int32 group codes), then the outputs
#: (fe_params p, the covariance of the packed parameters `lmm_packed` squared (MixedGLM: of the fixed effects, p x p),
#: cov_re q x q, random_effects groups x q, fitted n, resid n, theta q (q + 1) / 2, the
#: float64 scalars [scale, objective], the Int scalars [n_iter, n_eval, converged]).
comptime LA_Y = 0
comptime LA_X = 1
comptime LA_Z = 2
comptime LA_CODES = 3
comptime LA_FE = 4
comptime LA_COV = 5
comptime LA_COV_RE = 6
comptime LA_RE = 7
comptime LA_FITTED = 8
comptime LA_RESID = 9
comptime LA_THETA = 10
comptime LA_SCALARS = 11
comptime LA_COUNTS = 12
comptime LA_LEN = 13
#: LMM_FIT integer words
comptime LW_N = 0
comptime LW_P = 1
comptime LW_Q = 2
comptime LW_GROUPS = 3
comptime LW_REML = 4
comptime LW_MAXITER = 5
comptime LW_LEN = 6
#: LMM_FIT float words
comptime LF_XATOL = 0
comptime LF_FATOL = 1
comptime LF_LEN = 2


def lmm_native_check(a: List[Int], p: List[Int], f: List[Float64]) raises:
    if len(a) != LA_LEN or len(p) != LW_LEN or len(f) != LF_LEN:
        raise Error("mixedmodels native ABI: LMM takes 13 addresses, 6 integer and 2 float words")
    for k in range(LA_LEN):  # small-loop(the call's addresses)
        if a[k] == 0:
            raise Error("mixedmodels native ABI: null address " + String(k))
    if p[LW_N] < 1 or p[LW_P] < 1 or p[LW_Q] < 1 or p[LW_GROUPS] < 1:
        raise Error("mixedmodels native ABI: empty LMM problem")


def mm_native_codes(address: Int) -> I32P:
    return I32P(unsafe_from_address=address)


def mm_native_layout(codes: Int, n: Int, groups: Int) -> MmLayout:
    """The group layout of a mixed model (no time order): admission's integer stable placement, on the host."""
    return mm_layout(I32P(unsafe_from_address=codes), n, groups, _f64(codes), False)


def _copy_out(dst: Int, src: List[Float64], count: Int):
    var d = _f64(dst)
    for k in range(count):  # data-loop: one copy of each published word (publication, no arithmetic)
        d[unsafe_offset=k] = src[k]


def lmm_native_publish(a: List[Int], p: List[Int], fit: LmmFit):
    var n = p[LW_N]
    var q = p[LW_P]
    var r = p[LW_Q]
    var g = p[LW_GROUPS]
    _copy_out(a[LA_FE], fit.fe_params, q)
    _copy_out(a[LA_COV], fit.cov, lmm_packed(q, r) * lmm_packed(q, r))
    _copy_out(a[LA_COV_RE], fit.cov_re, r * r)
    _copy_out(a[LA_RE], fit.random_effects, g * r)
    _copy_out(a[LA_FITTED], fit.fitted, n)
    _copy_out(a[LA_RESID], fit.resid, n)
    _copy_out(a[LA_THETA], fit.theta, (r * (r + 1)) // 2)
    var scalars = _f64(a[LA_SCALARS])
    scalars[unsafe_offset=0] = fit.scale
    scalars[unsafe_offset=1] = fit.objective
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[LA_COUNTS])
    counts[unsafe_offset=0] = fit.n_iter
    counts[unsafe_offset=1] = fit.n_eval
    counts[unsafe_offset=2] = 1 if fit.converged else 0


#: GLMM_FIT (MixedGLM) uses LMM_FIT's layouts: the same addresses (LA_FITTED holds the fitted means, LA_SCALARS
#: [objective, sum log y!]), the same integer words with LW_REML's slot holding the family code (GLW_FAMILY), the
#: same float words.
comptime GLW_FAMILY = 4


def glmm_native_publish(a: List[Int], p: List[Int], fit: GlmmFit):
    var n = p[LW_N]
    var q = p[LW_P]
    var r = p[LW_Q]
    var g = p[LW_GROUPS]
    _copy_out(a[LA_FE], fit.fe_params, q)
    _copy_out(a[LA_COV], fit.cov_fe, q * q)
    _copy_out(a[LA_COV_RE], fit.cov_re, r * r)
    _copy_out(a[LA_RE], fit.random_effects, g * r)
    _copy_out(a[LA_FITTED], fit.mu, n)
    _copy_out(a[LA_RESID], fit.resid, n)
    _copy_out(a[LA_THETA], fit.theta, (r * (r + 1)) // 2)
    var scalars = _f64(a[LA_SCALARS])
    scalars[unsafe_offset=0] = fit.objective
    scalars[unsafe_offset=1] = fit.log_factorials
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[LA_COUNTS])
    counts[unsafe_offset=0] = fit.n_iter
    counts[unsafe_offset=1] = fit.n_eval
    counts[unsafe_offset=2] = 1 if fit.converged else 0


#: CONF_INT: addresses [params p, bse p, out p x 2], words [p], floats [z] (the normal quantile of 1 - alpha / 2,
#: resolved from the parameter alpha by the door, once per call).
comptime CA_PARAMS = 0
comptime CA_BSE = 1
comptime CA_OUT = 2
comptime CA_LEN = 3
#: PREDICT: addresses [exog n x p, offset or a dummy word, exposure or a dummy word, params p, out n, the Int
#: refusal word (1: an exposure is not positive)], words [n, p, family, has_offset, has_exposure].
comptime PA_X = 0
comptime PA_OFFSET = 1
comptime PA_EXPOSURE = 2
comptime PA_PARAMS = 3
comptime PA_OUT = 4
comptime PA_BAD = 5
comptime PA_LEN = 6
comptime PW_N = 0
comptime PW_P = 1
comptime PW_FAMILY = 2
comptime PW_HAS_OFFSET = 3
comptime PW_HAS_EXPOSURE = 4
comptime PW_LEN = 5


def reads_native_check(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    var want_a = CA_LEN if op == MM_NATIVE_OP_CONF_INT else PA_LEN
    var want_p = 1 if op == MM_NATIVE_OP_CONF_INT else PW_LEN
    var want_f = 1 if op == MM_NATIVE_OP_CONF_INT else 0
    if len(a) != want_a or len(p) != want_p or len(f) != want_f:
        raise Error("mixedmodels native ABI: malformed result read")
    for k in range(want_a):  # small-loop(the call's addresses)
        if a[k] == 0:
            raise Error("mixedmodels native ABI: null address " + String(k))


def mm_native_beta(address: Int, p: Int) -> List[Float64]:
    var src = _f64(address)
    var out = List[Float64](length=p if p > 0 else 1, fill=0.0)
    for k in range(p):  # small-loop(coefficients)
        out[k] = src[unsafe_offset=k]
    return out^
