# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One problem of operation 5 (optimize/words.mojo) by its method, a compile-time parameter: the one entry both columns
call (optimize/device_methods.mojo's kernels, optimize/host/host_methods.mojo's task). The bodies: BFGS, CG, Newton-CG,
Powell and TNC in optimize/min_methods_body.mojo; dogleg, trust-ncg, trust-krylov and trust-exact in
optimize/trust_body.mojo; trust-constr in optimize/trust_constr_body.mojo (lane w730a: moved out of
min_methods_body.mojo, which the other two files read)."""
from optimize.difference_body import HOW_DIFFERENCE, HOW_EXACT, HOW_KEPT
from optimize.linalg_body import PF, PI
from optimize.linalg_body import opt_copy as _copy
from optimize.min_methods_body import (
    _opt_bfgs, _opt_cg, _opt_newton_cg, _opt_powell, _opt_tnc, opt_line_scratch, opt_method_saved_words, opt_newton_kept_scratch,
)
from optimize.trust_body import opt_trust_kept_scratch, opt_trust_region, opt_trust_scratch
from optimize.trust_constr_body import opt_trust_constr, opt_trust_constr_scratch
from optimize.words import (
    MW_EACH, MW_N, MW_M, MW_OBJECTIVE, MW_MAXITER, MW_MAXFEV, MW_MAXCG, MW_SUBMAX, MW_INEXACT, MW_SX0, MW_SA, MW_SB, MW_BOUNDED,
    MW_SCALED, MW_START, MW_MEQ, MW_MINEQ, XF_ALPHA, XI_LEN, MIN_BFGS, MIN_CG, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC,
    MIN_DIFFERENCED, MIN_DOGLEG, MIN_KEPT, MIN_TRUST_EXACT, MIN_TRUST_CONSTR, MW_SCHEME, opt_plain_method,
)
from usermodel.asked import ask_run_begins  # lane w1254: the asking instances


@always_inline
def opt_method_scratch(method: Int, n: Int, m: Int, meq: Int, mineq: Int, room: Int) -> Int:
    """Float32 words of one problem's scratch by `method` (`room`: MW_ROOM, which trust-constr alone reads; a differenced trust-region one's are the plain one's;
    Newton-CG's hold the objective's words twice)."""
    if method <= MIN_TNC:
        return opt_line_scratch(n, m)
    if method == MIN_DIFFERENCED + MIN_NEWTON_CG:
        return opt_line_scratch(n, m) + max(m, 1)
    if method == MIN_KEPT + MIN_NEWTON_CG:
        return opt_newton_kept_scratch(n, m)
    if method > MIN_KEPT:
        return opt_trust_kept_scratch(n, m)
    if method == MIN_TRUST_CONSTR:
        return opt_trust_constr_scratch(n, m, meq, mineq) + room
    return opt_trust_scratch(n, m)


@always_inline
def opt_method_matrix_words(method: Int, n: Int) -> Int:
    """The n x n answer of a problem (BFGS's hess_inv, Powell's direc, the Hessian of dogleg and trust-exact), 0 for
    the other methods."""
    var plain = opt_plain_method(method)
    return n * n if (method == MIN_BFGS or method == MIN_POWELL or plain == MIN_DOGLEG
                     or plain == MIN_TRUST_EXACT) else 0


@always_inline
def opt_method_saved(method: Int, n: Int) -> Int:
    """The words of the arrays an asking instance of `method` saves of a step (usermodel/asked.mojo THE SAVED ITERATION)."""
    return opt_method_saved_words(n, method > MIN_KEPT or opt_method_matrix_words(method, n) > 0)


@always_inline
def opt_min_method_problem[METHOD: Int, ASKS: Bool = False](
    bidx: Int, x0: PF, A: PF, b: PF, xo: PF, jac: PF, info: PF, mat: PF, pi: PI, pf: PF, ws: PF, Cb: PF):
    """Problem `bidx` of the batch by METHOD: x0 / A / b at bidx times their strides, scratch `ws`
    (`opt_method_scratch` words), outputs x_out[bidx], jac_out[bidx], info[bidx] and the method's n x n matrix. METHOD
    above MIN_DIFFERENCED: the method of the code less it, its Hessian's products by the scheme of pi[MW_SCHEME]; above
    MIN_KEPT: those of a matrix kept by the settings `Cb` holds (words.mojo KF_*).

    ASKS (lane w1254; usermodel/asked.mojo): one run of a solve whose objective's program calls the library: A the problem's
    tape, b its ask state (optimize/asked_cells.mojo calls it, and reads the state behind it). trust-constr has no asking
    instance here: its asking unit is optimize/trust_rules_body.mojo's."""
    comptime PLAIN = opt_plain_method(METHOD)
    comptime HOW = HOW_KEPT if METHOD > MIN_KEPT else (HOW_DIFFERENCE if METHOD > MIN_DIFFERENCED else HOW_EXACT)
    var n = Int(pi[unsafe_offset=MW_N])
    var m = Int(pi[unsafe_offset=MW_M])
    var kind = Int(pi[unsafe_offset=MW_OBJECTIVE])
    var x = xo.unsafe_offset(bidx * n)
    _copy(x, x0.unsafe_offset(bidx * Int(pi[unsafe_offset=MW_SX0])), n)
    var Ab = A.unsafe_offset(bidx * Int(pi[unsafe_offset=MW_SA]))
    var bb = b.unsafe_offset(bidx * Int(pi[unsafe_offset=MW_SB]))
    var g = jac.unsafe_offset(bidx * n)
    var row = info.unsafe_offset(bidx * XI_LEN)
    var alpha = pf[unsafe_offset=XF_ALPHA]
    var maxiter = Int(pi[unsafe_offset=MW_MAXITER]) + bidx * Int(pi[unsafe_offset=MW_EACH])
    comptime if ASKS:
        comptime assert METHOD != MIN_TRUST_CONSTR, "trust-constr asks by optimize/trust_rules_body.mojo's unit"
        ask_run_begins(bb)
    comptime if METHOD == MIN_BFGS:
        _opt_bfgs[ASKS](x, n, kind, Ab, bb, m, alpha, maxiter, pf, ws, g, mat.unsafe_offset(bidx * n * n), Int(pi[unsafe_offset=MW_START]) != 0, row)
    elif METHOD == MIN_CG:
        _opt_cg[ASKS](x, n, kind, Ab, bb, m, alpha, maxiter, pf, ws, g, row)
    elif PLAIN == MIN_NEWTON_CG:
        _opt_newton_cg[HOW, ASKS](x, n, kind, Ab, bb, m, alpha, maxiter, pf, ws, g, row, Int(pi[unsafe_offset=MW_SCHEME]), Cb)
    elif METHOD == MIN_POWELL:
        _opt_powell[ASKS](x, n, kind, Ab, bb, m, alpha, maxiter, Int(pi[unsafe_offset=MW_MAXFEV]), pf, Int(pi[unsafe_offset=MW_BOUNDED]) != 0, Cb, ws, g,
                    mat.unsafe_offset(bidx * n * n), Int(pi[unsafe_offset=MW_START]) != 0, row)
    elif METHOD == MIN_TNC:
        _opt_tnc[ASKS](x, n, kind, Ab, bb, m, alpha, Int(pi[unsafe_offset=MW_MAXFEV]), Int(pi[unsafe_offset=MW_MAXCG]), pf, Int(pi[unsafe_offset=MW_BOUNDED]) != 0,
                 Int(pi[unsafe_offset=MW_SCALED]) != 0, Cb, ws, g, row)
    elif METHOD == MIN_TRUST_CONSTR:
        var meq = Int(pi[unsafe_offset=MW_MEQ])
        var mineq = Int(pi[unsafe_offset=MW_MINEQ])
        opt_trust_constr(x, n, kind, Ab, bb, m, alpha, Cb, meq, mineq, maxiter, pf, ws, g, row,
                         Cb.unsafe_offset((meq + mineq) * (n + 1) + 2 * n),
                         ws.unsafe_offset(opt_trust_constr_scratch(n, m, meq, mineq)))
    else:
        # dogleg and trust-exact write their Hessian; the other two take a pointer they never read
        var whole = 0
        comptime if PLAIN == MIN_DOGLEG or PLAIN == MIN_TRUST_EXACT:
            whole = bidx * n * n
        opt_trust_region[PLAIN, HOW, ASKS](x, n, kind, Ab, bb, m, alpha, maxiter, Int(pi[unsafe_offset=MW_SUBMAX]),
                                           Int(pi[unsafe_offset=MW_INEXACT]) != 0, pf, ws, g, mat.unsafe_offset(whole), row, Int(pi[unsafe_offset=MW_SCHEME]), Cb)
