# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""basinhopping's local searches by minimize's other methods (lane w787; scipy's minimizer_kwargs={'method': ...}): one
search from the walk's point, in the walk's own thread or task (optimize/hops_body.mojo `_local`). The methods are
minimize's own entries, called and not copied: optimize/min_body.mojo `opt_min_problem` (Nelder-Mead, SLSQP) and
optimize/method_problem.mojo `opt_min_method_problem` (the others), with the words minimize gives them
(optimize/hop_local_words.mojo). No allocation, no module state."""
from optimize.linalg_body import PF, PI
from optimize.method_problem import opt_method_scratch, opt_min_method_problem
from optimize.min_body import opt_min_problem, opt_min_scratch, opt_min_sqp_rows
from optimize.opt_run import opt_method_success
from optimize.words import (
    MI_FUN, MI_NFEV, MI_STATUS, MIN_CG, MIN_DOGLEG, MIN_NELDER_MEAD, MIN_NEWTON_CG, MIN_POWELL, MIN_SLSQP,
    MIN_SUCCESS, MIN_TNC, MIN_TRUST_CONSTR, MIN_TRUST_EXACT, MIN_TRUST_KRYLOV, MIN_TRUST_NCG, MW_METHOD, MW_N, XI_FUN,
    XI_LEN, XI_NFEV, XI_NJEV, XI_STATUS,
)


@always_inline
def hop_local_scratch(method: Int, n: Int, m: Int) -> Int:
    """The search's info words, its n x n matrix and its own scratch."""
    if method < MIN_CG:
        return XI_LEN + n * n + opt_min_scratch(n, m, 1, opt_min_sqp_rows(method, n, 0, 0), True)
    return XI_LEN + n * n + opt_method_scratch(method, n, m, 0, 0)


@always_inline
def hop_local_search[TRUST: Bool](x: PF, g: PF, plan: PF, pf: PF, pi: PI, bounds: PF, ws: PF, mut f: Float32,
                                  mut nfev: Int, mut njev: Int) -> Bool:
    """One local search from x (in place) by the method of pi[MW_METHOD]; its gradient in g (0 where the method forms
    none), its value in f; whether it succeeded. TRUST: the kernel of the trust-region methods, else of the rest."""
    var n = Int(pi[MW_N])
    var method = Int(pi[MW_METHOD])
    var info = ws
    var mat = ws + XI_LEN
    var own = mat + n * n
    comptime if TRUST:
        if method == MIN_DOGLEG:
            opt_min_method_problem[MIN_DOGLEG](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        elif method == MIN_TRUST_NCG:
            opt_min_method_problem[MIN_TRUST_NCG](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        elif method == MIN_TRUST_KRYLOV:
            opt_min_method_problem[MIN_TRUST_KRYLOV](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        elif method == MIN_TRUST_EXACT:
            opt_min_method_problem[MIN_TRUST_EXACT](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        else:
            opt_min_method_problem[MIN_TRUST_CONSTR](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
    else:
        if method == MIN_NELDER_MEAD or method == MIN_SLSQP:
            opt_min_problem(0, x, plan, plan, x, g, info, pi, pf, own, bounds)
            f = info[MI_FUN]
            nfev += Int(info[MI_NFEV])
            if method == MIN_SLSQP:
                njev += Int(info[MI_NFEV])
            return Int(info[MI_STATUS]) == MIN_SUCCESS
        if method == MIN_CG:
            opt_min_method_problem[MIN_CG](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        elif method == MIN_NEWTON_CG:
            opt_min_method_problem[MIN_NEWTON_CG](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        elif method == MIN_POWELL:
            opt_min_method_problem[MIN_POWELL](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        else:
            opt_min_method_problem[MIN_TNC](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
    f = info[XI_FUN]
    nfev += Int(info[XI_NFEV])
    njev += Int(info[XI_NJEV])
    return opt_method_success(method, Int(info[XI_STATUS]))
