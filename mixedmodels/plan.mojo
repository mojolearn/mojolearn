# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The mixed-models binding's typed operations table "mojolearn.mixedmodels.v1" (GPU-gap round, lane cov-nf-b,
2026-12-01): the operation words, the address / integer / float layouts of each operation, the decode of a call and
the publication of its outputs into the caller's buffers. Both tables use it: the device image's
(mixedmodels/native.mojo, GEE on the device column) and the host image's (mixedmodels/host/native.mojo, the host
column). The door (bindings/mixedmodels_gee_door.mojo) hands the words over with the GIL released (the shared
native descriptor transport, core/native_descriptor_abi.mojo; astro/plan.mojo's form). Typed Mojo only, no Python,
no GPU import, no module state."""
from mixedmodels.common import F64P, I32P, MmLayout, mm_layout
from mixedmodels.gee import GeeFit

comptime MM_NATIVE_ABI_NAME = "mojolearn.mixedmodels.v1"
comptime MM_NATIVE_OP_NUMERIC_MODE = 0
comptime MM_NATIVE_OP_GEE_FIT = 1
comptime MM_NATIVE_OPERATIONS = 2

#: GEE_FIT addresses: the inputs (endog, exog row-major, the fixed linear-predictor part, the int32 group codes,
#: the time or one dummy word, the start), then the outputs (params p, robust p x p, naive p x p, means n,
#: residuals n, the float64 scalars [scale, alpha, score_norm], the Int scalars [n_iter, converged]).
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
comptime GA_LEN = 13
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
comptime GW_LEN = 9
#: GEE_FIT float words
comptime GF_CTOL = 0
comptime GF_SCALING = 1
comptime GF_LEN = 2


@always_inline
def _f64(address: Int) -> F64P:
    return F64P(unsafe_from_address=address)


def gee_native_check(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """The table's own refusal of a malformed GEE call (the door admitted the values; this checks the transport)."""
    if len(a) != GA_LEN or len(p) != GW_LEN or len(f) != GF_LEN:
        raise Error("mixedmodels native ABI: GEE takes 13 addresses, 9 integer and 2 float words")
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
        out[k] = src[k]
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
        params[k] = fit.params[k]
    for k in range(q * q):  # small-loop(the covariance words)
        robust[k] = fit.cov_robust[k]
        naive[k] = fit.cov_naive[k]
    for i in range(n):  # data-loop: one copy of each row's two outputs (publication, no arithmetic)
        mu[i] = fit.mu[i]
        resid[i] = fit.resid[i]
    var scalars = _f64(a[GA_SCALARS])
    scalars[0] = fit.scale
    scalars[1] = fit.alpha
    scalars[2] = fit.score_norm
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[GA_COUNTS])
    counts[0] = fit.n_iter
    counts[1] = 1 if fit.converged else 0
