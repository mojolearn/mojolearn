# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The words of basinhopping's local method where it is not BFGS or L-BFGS-B (lane w787): minimize's own request block
(optimize/words.mojo MW_*) and settings with SciPy's defaults of the method, for optimize/hop_local_body.mojo. Once per
call, on the host; no state."""
from optimize.fn_shared import OptOptions
from optimize.minimize_methods_entry import OptMinRequest, _settings
from optimize.usermodel_objective import OBJ_USER
from optimize.words import (
    MF_FATOL, MF_FTOL, MF_XATOL, MIN_CG, MIN_COBYLA, MIN_DOGLEG, MIN_NELDER_MEAD, MIN_POWELL, MIN_SLSQP, MIN_TNC,
    MIN_TRUST_CONSTR, MW_BOUNDED, MW_INEXACT, MW_LEN, MW_M, MW_MAXCG, MW_MAXCOR, MW_MAXFEV, MW_MAXITER, MW_MAXLS,
    MW_METHOD, MW_N, MW_OBJECTIVE, MW_SUBMAX, XF_LEN,
)

comptime _MOST = 16777216


def hop_method_bounds(method: Int) -> Bool:
    """Whether one of these methods takes bounds."""
    return (method == MIN_NELDER_MEAD or method == MIN_SLSQP or method == MIN_POWELL or method == MIN_TNC
            or method >= MIN_TRUST_CONSTR)  # (and COBYLA, COBYQA)


def hop_method_gradient(method: Int) -> Bool:
    """Whether the method answers the gradient at its minimum."""
    return method != MIN_NELDER_MEAD and method != MIN_POWELL and method < MIN_COBYLA


def hop_local_words(method: Int, n: Int, m: Int, bounded: Bool, tol_given: Bool, tol: Float64, limit: Int,
                    where: String, mut a: List[Float32], mut q: List[Int32]) raises:
    """The method's settings into the first XF_LEN words of `a`, its request block at the end of q. m: the program's
    scratch words; `limit`: the search's most iterations (TNC: evaluations), 0 for SciPy's."""
    var words = List[Int](length=MW_LEN, fill=0)
    words[MW_N] = n
    words[MW_M] = m
    words[MW_METHOD] = method
    words[MW_OBJECTIVE] = OBJ_USER
    words[MW_BOUNDED] = 1 if bounded else 0
    if method < MIN_CG:
        words[MW_MAXCOR] = 1
        words[MW_MAXLS] = 20
        if method == MIN_SLSQP:
            words[MW_MAXITER] = limit if limit > 0 else 100
            a[MF_FTOL] = Float32(tol if tol_given else 1e-6)
        else:  # scipy: one limit given, the other is infinite
            words[MW_MAXITER] = limit if limit > 0 else 200 * n
            words[MW_MAXFEV] = _MOST if limit > 0 else 200 * n
            a[MF_XATOL] = Float32(tol if tol_given else 1e-4)
            a[MF_FATOL] = a[MF_XATOL]
    else:
        var r = OptMinRequest(OBJ_USER, 0, 0, 0, n, m, 1, False, 0, 0, 0, 0.0, bounded, tol_given, tol, 0, 0, 0, False)
        var unsaid = List[String]()  # (no option is given, so none is unknown)
        var o = _settings(OptOptions(), method, n, r, where, unsaid)
        if limit > 0:
            if method == MIN_TNC:
                o.maxfev = limit
            else:
                o.maxiter = limit
                if method == MIN_POWELL:
                    o.maxfev = _MOST
        words[MW_MAXITER] = o.maxfev if method == MIN_TNC else o.maxiter
        words[MW_MAXFEV] = o.maxfev
        if method == MIN_TNC:
            words[MW_MAXCG] = o.maxcg
        elif method >= MIN_DOGLEG:
            words[MW_SUBMAX] = o.submax
            words[MW_INEXACT] = 1 if o.inexact else 0
        for k in range(XF_LEN):  # admission: the method's settings
            a[k] = Float32(o.f[k])
    for k in range(MW_LEN):  # admission: the block's words
        q.append(Int32(words[k]))
