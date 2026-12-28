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
    # (trust-constr's rows are the bounds alone here: C C' is diagonal and its factor is the normal equation's, TF_NORMAL)
    return XI_LEN + n * n + opt_method_scratch(method, n, m, 0, 0, 0)


@no_inline
def hop_local_search[TRUST: Bool](x: PF, g: PF, plan: PF, pf: PF, pi: PI, bounds: PF, ws: PF) -> Bool:
    """One local search from x (in place) by the method of pi[MW_METHOD]; its gradient in g (0 where the method forms
    none); whether it succeeded. Its value and its evaluations of the function and of the gradient are left in the first
    three words of ws. TRUST: the kernel of the trust-region methods, else of the rest. (Not inlined: a walk has two
    places that search, and a kernel would hold every method twice. Pointers alone cross the call: AGENTS.md part 6 on
    called functions in NVIDIA kernels.)"""
    var n = Int(pi[unsafe_offset=MW_N])
    var method = Int(pi[unsafe_offset=MW_METHOD])
    var info = ws
    var mat = ws.unsafe_offset(XI_LEN)
    var own = mat.unsafe_offset(n * n)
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
            var ended = Int(info[unsafe_offset=MI_STATUS]) == MIN_SUCCESS
            var value = info[unsafe_offset=MI_FUN]
            var evaluations = info[unsafe_offset=MI_NFEV]
            ws[unsafe_offset=0] = value
            ws[unsafe_offset=1] = evaluations
            ws[unsafe_offset=2] = evaluations if method == MIN_SLSQP else Float32(0)
            return ended
        if method == MIN_CG:
            opt_min_method_problem[MIN_CG](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        elif method == MIN_NEWTON_CG:
            opt_min_method_problem[MIN_NEWTON_CG](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        elif method == MIN_POWELL:
            opt_min_method_problem[MIN_POWELL](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
        else:
            opt_min_method_problem[MIN_TNC](0, x, plan, plan, x, g, info, mat, pi, pf, own, bounds)
    var ok = opt_method_success(method, Int(info[unsafe_offset=XI_STATUS]))
    var value = info[unsafe_offset=XI_FUN]
    var evaluations = info[unsafe_offset=XI_NFEV]
    var gradients = info[unsafe_offset=XI_NJEV]
    ws[unsafe_offset=0] = value
    ws[unsafe_offset=1] = evaluations
    ws[unsafe_offset=2] = gradients
    return ok
