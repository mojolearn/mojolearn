# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize's BFGS, CG, Newton-CG, Powell and TNC (lane w730), dogleg, trust-ncg, trust-krylov, trust-exact and
trust-constr (w730a) behind the C interface: the methods' options (scipy's keys, defaults and refusals), operation 5 of
the family table (optimize/method_problem.mojo on the call's column) and the RESULT, scipy's OptimizeResult of each
method. optimize/optimize_fn_entry.mojo `_minimize` admits the objective, x0, args, bounds and constraints for every
method and hands the admitted request here. scipy's options that are arrays (hess_inv0, direc, scale, offset) are
arguments of their own: the options dict carries numbers. Python-free; no state; once per call, the RESULT's fields
allocated once at their real size."""
from std.memory import unsafe_memcpy
from checks.numerics import _nd_inf
from optimize.linalg_body import opt_sqrt, opt_cholesky
from optimize.lsq_body import lsq_square_full_rank
from optimize.lsq_cells import lsq_at  # lane w749b: its one definition moved beside the per-point cells
from core.fn_f5_shared import f5_field, f5_text_field, f5_addr, f5_mint
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.device_lent import LentAnswers, lent_home  # lane w922
from core.fn_f5_shared import f5_lent
from optimize.device import opt_place
from optimize.iterates_run import opt_iterates, opt_one_start
from optimize.lent_parts import LentParts, opt_bound_words
from optimize.asked_methods_run import AskedAnswers, KeptIterates, asked_method_solve  # lane w1254
from optimize.asked_run import AskedObjective
from optimize.difference_body import DIFF_COMPLEX, DIFF_EXACT, DIFF_KEPT
from optimize.fn_shared import OptOptions, opt_int, opt_put, opt_unknown
from optimize.trust_rules_run import TrustData, TrustRules, trust_rules_solve
from optimize.opt_batch_run import opt_nonneg, opt_out_shape
from optimize.opt_run import opt_method_status, opt_method_message, opt_method_success
from optimize.words import (
    OPT_OP_MIN_METHOD, MIN_BFGS, MIN_CG, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC, MIN_DOGLEG, MIN_TRUST_NCG,
    MIN_TRUST_KRYLOV, MIN_TRUST_EXACT, MIN_TRUST_CONSTR, XI_LEN, XI_STATUS, XI_ITER, XI_NFEV,
    XI_NJEV, XI_FUN, XI_NHEV, XI_CG, XI_OPTIMALITY, XI_VIOLATION, XI_RADIUS, XI_PENALTY, XI_BARRIER, MW_LEN, MW_N, MW_M,
    MW_BATCH, MW_METHOD, MW_OBJECTIVE, MW_MAXITER, MW_MAXFEV, MW_MAXCG, MW_SUBMAX, MW_INEXACT, MW_SX0, MW_SA, MW_SB,
    MW_MEQ, MW_MINEQ, MW_BOUNDED, MW_SCALED, MW_START, XF_LEN, XF_GTOL, XF_FTOL, XF_XTOL, XF_XRTOL, XF_ALPHA, XF_NORM,
    XF_C1, XF_C2, XF_EPS, XF_STEPMX, XF_FMIN, XF_RESCALE, XF_RADIUS, XF_MAX_RADIUS, XF_ETA, XF_PENALTY, XF_BARRIER,
    XF_BARRIER_START, XF_BARRIER_TOL, XF_FACTOR, TF_NORMAL, KF_LEN, MIN_DIFFERENCED, MIN_KEPT, MW_PLAN, MW_ROOM, MW_SCHEME,
)
from usermodel.arith import upow

#: the square root of float32's epsilon, where scipy's TNC takes the square root of its machine precision
comptime _ROOT_EPS = 3.4526698300124393e-04
comptime _EPS = 1.1920928955078125e-07
comptime _MOST = 16777216
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


#: what refuses hess='cs' of an objective whose program calls the library (lane w1254)
comptime HESS_CS_ASKED = "hess='cs' is a complex step through the objective's gradient, which a program that calls a function of the library has not: give hess='2-point' or '3-point', 'BFGS' or 'SR1', or none"


struct OptMinRequest(Movable):
    """The admitted request of one minimize call (`_minimize`): the objective, the starts, the batch, the bounds, the
    constraint rows' counts (trust-constr) and the caller's start matrix (hess_inv0 or direc: its address, 0 none)."""

    var kind: Int
    var x0: Int
    var a: Int
    var b: Int
    var n: Int
    var m: Int
    var batch: Int
    var is_batch: Bool
    var x0_stride: Int
    var a_stride: Int
    var b_stride: Int
    var alpha: Float64
    var bounded: Bool
    var tol_given: Bool
    var tol: Float64
    var meq: Int
    var mineq: Int
    var start: Int
    var scaled: Bool  # TNC: the block holds scale and offset after the bounds
    var lent: Int      # lane w922: bits 0, 1, 2: x0, a, b lie on the device
    var bound: LentParts  # a program's args there, and their places in its plan (at `a`)
    var factor: Int    # trust-constr's factorization_method (words.mojo TF_*)
    var plan: Int      # TF_AUGMENTED: the words of the system's plan behind the block's bounds, and a problem's room for its
    var room: Int      # factor (trust_system.mojo)

    def __init__(out self, kind: Int, x0: Int, a: Int, b: Int, n: Int, m: Int, batch: Int, is_batch: Bool, x0_stride: Int,
                 a_stride: Int, b_stride: Int, alpha: Float64, bounded: Bool, tol_given: Bool, tol: Float64, meq: Int,
                 mineq: Int, start: Int, scaled: Bool):
        """A request of host arrays; `_minimize_on` sets the last two of a call that was lent one."""
        self.kind = kind
        self.x0 = x0
        self.a = a
        self.b = b
        self.n = n
        self.m = m
        self.batch = batch
        self.is_batch = is_batch
        self.x0_stride = x0_stride
        self.a_stride = a_stride
        self.b_stride = b_stride
        self.alpha = alpha
        self.bounded = bounded
        self.tol_given = tol_given
        self.tol = tol
        self.meq = meq
        self.mineq = mineq
        self.start = start
        self.scaled = scaled
        self.lent = 0
        self.bound = LentParts()
        self.factor = TF_NORMAL
        self.plan = 0
        self.room = 0

    def any_lent(self) -> Bool:
        return self.lent != 0 or self.bound.any()


def opt_method_bounds(method: Int) -> Bool:
    """Whether a method of this file takes bounds."""
    return method == MIN_POWELL or method == MIN_TNC or method >= MIN_TRUST_CONSTR  # (and COBYLA, COBYQA)


def opt_method_name(method: Int) -> String:
    """scipy's spelling of a method."""
    if method == MIN_BFGS:
        return "BFGS"
    if method == MIN_CG:
        return "CG"
    if method == MIN_NEWTON_CG:
        return "Newton-CG"
    if method == MIN_POWELL:
        return "Powell"
    if method == MIN_DOGLEG:
        return "dogleg"
    if method == MIN_TRUST_NCG:
        return "trust-ncg"
    if method == MIN_TRUST_KRYLOV:
        return "trust-krylov"
    if method == MIN_TRUST_EXACT:
        return "trust-exact"
    if method == MIN_TRUST_CONSTR:
        return "trust-constr"
    return "TNC"


def opt_admit_start(method: Int, address: Int, order: Int, n: Int, where: String, mut notices: List[String]) raises:
    """scipy's checks of hess_inv0 (`_check_positive_definite`) and direc (its rank, a warning): the caller's order x
    order matrix at `address`. Once per call, only when one is given."""
    var name = String("hess_inv0") if method == MIN_BFGS else String("direc")
    if order != n:
        raise Error("ValueError: " + where + ": " + name + " must be " + String(n) + " by " + String(n)
                    + " for the variables of x0, got " + String(order) + " by " + String(order))
    if method == MIN_POWELL:
        if not lsq_square_full_rank(lsq_at(address), n):
            notices.append("direc input is not full rank, some parameters may not be optimized")
        return
    var src = _F32P(unsafe_from_address=address)
    var copy = List[Float32](capacity=n * n)
    var good = True
    for i in range(n):  # admission: the matrix's rows
        for j in range(n):  # admission: one row
            copy.append(src[unsafe_offset=i * n + j])
            if src[unsafe_offset=i * n + j] != src[unsafe_offset=j * n + i]:
                good = False
    if good:
        good = opt_cholesky(lsq_at(Int(copy.unsafe_ptr())), n)
    _ = len(copy)
    if not good:
        raise Error("ValueError: 'hess_inv0' matrix isn't positive definite.")


struct _Settings(Movable):
    var maxiter: Int
    var maxfev: Int
    var maxcg: Int
    var submax: Int    # trust-exact's subproblem_maxiter
    var inexact: Bool  # trust-krylov's
    var trace: Bool    # return_all: the result has allvecs
    var f: List[Float64]

    def __init__(out self, method: Int, n: Int, factor: Int):
        """scipy's defaults of the method; trust-constr's factorization_method (words.mojo TF_*)."""
        self.maxiter = n * (1000 if method == MIN_POWELL else 200)
        self.maxfev = n * 1000 if method == MIN_POWELL else max(100, 10 * n)
        self.maxcg = -1
        self.submax = 25
        self.inexact = True
        self.trace = False
        self.f = List[Float64](length=XF_LEN, fill=0.0)
        self.f[XF_GTOL] = -1.0 if method == MIN_TNC else 1e-5
        self.f[XF_FTOL] = -1.0 if method == MIN_TNC else 1e-4
        self.f[XF_XTOL] = -1.0 if method == MIN_TNC else (1e-4 if method == MIN_POWELL else 1e-5)
        self.f[XF_NORM] = Float64(_nd_inf())  # scipy's norm=inf
        self.f[XF_C1] = 1e-4
        self.f[XF_C2] = 0.4 if method == MIN_CG else 0.9
        if method >= MIN_DOGLEG:
            self.f[XF_GTOL] = 1e-4
            self.f[XF_RADIUS] = 1.0
            self.f[XF_MAX_RADIUS] = 1000.0
            self.f[XF_ETA] = 0.15
        if method == MIN_TRUST_CONSTR:
            self.maxiter = 1000
            self.f[XF_GTOL] = 1e-8
            self.f[XF_XTOL] = 1e-8
            self.f[XF_PENALTY] = 1.0
            self.f[XF_BARRIER] = 0.1
            self.f[XF_BARRIER_START] = 0.1
            self.f[XF_BARRIER_TOL] = 1e-8
            self.f[XF_FACTOR] = Float64(factor)


def _refuse_array(v: OptOptions, key: String, where: String, mut seen: Int) raises:
    """An option that is an array in scipy: the options dict carries numbers, and minimize takes the array itself."""
    if v.find(key, seen) >= 0:
        raise Error("TypeError: " + where + ": options['" + key + "'] is an array, and the options hold numbers: give it "
                    + "as minimize's own argument " + key)


def _trust_settings(v: OptOptions, method: Int, where: String, mut o: _Settings, mut seen: Int,
                    mut known: List[String]) raises:
    """The options of dogleg, trust-ncg, trust-krylov and trust-exact (_trustregion.py), and of trust-constr."""
    var k = v.find("maxiter", seen)
    if k >= 0:
        o.maxiter = opt_int(v.values[k], "options['maxiter']", where)
    k = v.find("gtol", seen)
    if k >= 0:
        o.f[XF_GTOL] = v.values[k]
    _ = v.find("workers", seen)  # scipy's finite differences: none are taken
    known.append("maxiter")
    known.append("gtol")
    known.append("workers")
    if method == MIN_TRUST_CONSTR:
        _ = v.find("finite_diff_rel_step", seen)
        known.append("finite_diff_rel_step")
        k = v.find("verbose", seen)
        if k >= 0 and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['verbose'] is not available (nothing is printed: "
                        + "read the result's message, status and nit)")
        known.append("verbose")
        var names: List[String] = ["xtol", "barrier_tol", "initial_constr_penalty", "initial_tr_radius",
                                   "initial_barrier_parameter", "initial_barrier_tolerance"]
        var slots: List[Int] = [XF_XTOL, XF_BARRIER_TOL, XF_PENALTY, XF_RADIUS, XF_BARRIER, XF_BARRIER_START]
        for t in range(len(names)):  # small-loop(trust-constr's six numbers)
            k = v.find(names[t], seen)
            if k >= 0:
                o.f[slots[t]] = v.values[k]
            opt_nonneg(o.f[slots[t]], "options['" + names[t] + "']", where)
            known.append(names[t])
        if not (o.f[XF_RADIUS] > 0.0) or not (o.f[XF_PENALTY] > 0.0) or not (o.f[XF_BARRIER] > 0.0):
            raise Error("ValueError: " + where + ": initial_tr_radius, initial_constr_penalty and "
                        + "initial_barrier_parameter must be positive")
        if v.find("factorization_method", seen) >= 0:
            raise Error("TypeError: " + where + ": options['factorization_method'] is a word, and the options hold numbers: "
                        + "give it as minimize's own argument factorization_method")
        _ = v.find("sparse_jacobian", seen)  # read before the request is made (optimize/optimize_fn_entry.mojo `_factor_kind`)
        known.append("sparse_jacobian")
        return
    k = v.find("return_all", seen)
    o.trace = k >= 0 and v.values[k] != 0.0
    known.append("return_all")
    k = v.find("initial_trust_radius", seen)
    if k >= 0:
        o.f[XF_RADIUS] = v.values[k]
    k = v.find("max_trust_radius", seen)
    if k >= 0:
        o.f[XF_MAX_RADIUS] = v.values[k]
    k = v.find("eta", seen)
    if k >= 0:
        o.f[XF_ETA] = v.values[k]
    k = v.find("inexact", seen)  # scipy: read by trust-krylov only, taken by all four
    if k >= 0:
        o.inexact = v.values[k] != 0.0
    k = v.find("subproblem_maxiter", seen)  # scipy: read by trust-exact only, taken by all four
    if k >= 0:
        o.submax = opt_int(v.values[k], "options['subproblem_maxiter']", where)
    known.append("initial_trust_radius")
    known.append("max_trust_radius")
    known.append("eta")
    known.append("inexact")
    known.append("subproblem_maxiter")
    if not (o.f[XF_ETA] >= 0.0 and o.f[XF_ETA] < 0.25):
        raise Error("ValueError: invalid acceptance stringency")
    if not (o.f[XF_MAX_RADIUS] > 0.0):
        raise Error("ValueError: the max trust radius must be positive")
    if not (o.f[XF_RADIUS] > 0.0):
        raise Error("ValueError: the initial trust radius must be positive")
    if not (o.f[XF_RADIUS] < o.f[XF_MAX_RADIUS]):
        raise Error("ValueError: the initial trust radius must be less than the max trust radius")
    if o.submax < 0:
        raise Error("ValueError: maxiter must not be set to a negative number, use np.inf to mean infinite.")
    if o.submax > _MOST:
        raise Error("ValueError: " + where + ": options['subproblem_maxiter'] must be at most 16777216")


def _settings(v: OptOptions, method: Int, n: Int, r: OptMinRequest, where: String,
              mut notices: List[String]) raises -> _Settings:
    """The method's options over scipy's defaults: tol first (minimize's setdefault: an option given wins), then the
    dict; an unknown key is scipy's OptimizeWarning notice. eps, finite_diff_rel_step and workers set scipy's finite
    differences of the gradient, which every objective here has analytically: they change nothing, but for Newton-CG,
    whose eps is the step of its Hessian products."""
    var o = _Settings(method, n, r.factor)
    if r.tol_given:
        opt_nonneg(r.tol, "tol", where)
        if method == MIN_BFGS or method == MIN_CG or method == MIN_TNC or method >= MIN_DOGLEG:
            o.f[XF_GTOL] = r.tol
        if method == MIN_NEWTON_CG or method == MIN_POWELL or method == MIN_TNC or method == MIN_TRUST_CONSTR:
            o.f[XF_XTOL] = r.tol
        if method == MIN_TRUST_CONSTR:
            o.f[XF_BARRIER_TOL] = r.tol
        if method == MIN_POWELL or method == MIN_TNC:
            o.f[XF_FTOL] = r.tol
    var tnc = method == MIN_TNC
    var accuracy = 0.0
    var eta = -1.0
    var rescale = 1.3  # scipy's, for a negative one too
    if v.given and method >= MIN_DOGLEG:
        var seen = 0
        var known = List[String]()
        var k = v.find("disp", seen)
        if k >= 0 and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['disp']=True is not available (nothing is "
                        + "printed: read the result's message, status and nit)")
        known.append("disp")
        _trust_settings(v, method, where, o, seen, known)
        if seen != len(v.keys):
            notices.append(opt_unknown(v, known))
    elif v.given:
        var seen = 0
        var known = List[String]()
        var k = v.find("disp", seen)
        if k >= 0 and v.values[k] != 0.0:
            raise Error("NotImplementedError: " + where + ": options['disp']=True is not available (nothing is "
                        + "printed: read the result's message, status and nit)")
        known.append("disp")
        if not tnc:
            k = v.find("maxiter", seen)
            if k >= 0:
                o.maxiter = opt_int(v.values[k], "options['maxiter']", where)
                if method == MIN_POWELL and not v.has("maxfev"):
                    o.maxfev = _MOST  # scipy: one limit given, the other is infinite
            known.append("maxiter")
            k = v.find("return_all", seen)
            o.trace = k >= 0 and v.values[k] != 0.0
            known.append("return_all")
        if method != MIN_POWELL:
            k = v.find("eps", seen)
            if k >= 0 and method == MIN_NEWTON_CG:
                if not (v.values[k] > 0.0):
                    raise Error("ValueError: " + where + ": options['eps'] must be positive, got " + String(v.values[k]))
                o.f[XF_EPS] = v.values[k]
            _ = v.find("workers", seen)
            known.append("eps")
            known.append("workers")
        if method == MIN_BFGS or method == MIN_CG or tnc:
            k = v.find("gtol", seen)
            if k >= 0:
                o.f[XF_GTOL] = v.values[k]
            _ = v.find("finite_diff_rel_step", seen)
            known.append("gtol")
            known.append("finite_diff_rel_step")
        if method == MIN_BFGS or method == MIN_CG:
            k = v.find("norm", seen)
            if k >= 0:
                o.f[XF_NORM] = v.values[k]
                if v.values[k] == 0.0 or v.values[k] != v.values[k]:
                    raise Error("ValueError: " + where + ": options['norm'] must be a nonzero order of a norm")
            known.append("norm")
        if method == MIN_BFGS:
            k = v.find("xrtol", seen)
            if k >= 0:
                o.f[XF_XRTOL] = v.values[k]
                opt_nonneg(v.values[k], "options['xrtol']", where)
            _refuse_array(v, "hess_inv0", where, seen)
            known.append("xrtol")
        if method == MIN_BFGS or method == MIN_CG or method == MIN_NEWTON_CG:
            k = v.find("c1", seen)
            if k >= 0:
                o.f[XF_C1] = v.values[k]
            k = v.find("c2", seen)
            if k >= 0:
                o.f[XF_C2] = v.values[k]
            known.append("c1")
            known.append("c2")
            if not (0.0 < o.f[XF_C1] and o.f[XF_C1] < o.f[XF_C2] and o.f[XF_C2] < 1.0):
                raise Error("ValueError: 'c1' and 'c2' do not satisfy'0 < c1 < c2 < 1'.")
        if method == MIN_NEWTON_CG or method == MIN_POWELL or tnc:
            k = v.find("xtol", seen)
            if k >= 0:
                o.f[XF_XTOL] = v.values[k]
            known.append("xtol")
        if method == MIN_POWELL or tnc:
            k = v.find("ftol", seen)
            if k >= 0:
                o.f[XF_FTOL] = v.values[k]
            known.append("ftol")
        if method == MIN_POWELL:
            k = v.find("maxfev", seen)
            if k >= 0:
                o.maxfev = opt_int(v.values[k], "options['maxfev']", where)
                if not v.has("maxiter"):
                    o.maxiter = _MOST
            _refuse_array(v, "direc", where, seen)
            known.append("maxfev")
        if tnc:
            k = v.find("maxfun", seen)
            if k >= 0:
                o.maxfev = opt_int(v.values[k], "options['maxfun']", where)
            k = v.find("maxCGit", seen)
            if k >= 0:
                o.maxcg = max(opt_int(v.values[k], "options['maxCGit']", where), -1)
            k = v.find("eta", seen)
            if k >= 0:
                eta = v.values[k]
            k = v.find("stepmx", seen)
            if k >= 0:
                o.f[XF_STEPMX] = v.values[k]
            k = v.find("accuracy", seen)
            if k >= 0:
                accuracy = v.values[k]
            k = v.find("minfev", seen)
            if k >= 0:
                o.f[XF_FMIN] = v.values[k]
            k = v.find("mesg_num", seen)
            if k >= 0 and v.values[k] != 0.0:
                raise Error("NotImplementedError: " + where + ": options['mesg_num'] is not available (nothing is "
                            + "printed: read the result's message, status and nit)")
            k = v.find("rescale", seen)
            if k >= 0 and v.values[k] >= 0.0:
                rescale = v.values[k]
            _refuse_array(v, "scale", where, seen)
            _refuse_array(v, "offset", where, seen)
            known.append("maxfun")
            known.append("maxCGit")
            known.append("eta")
            known.append("stepmx")
            known.append("accuracy")
            known.append("minfev")
            known.append("mesg_num")
            known.append("rescale")
        if seen != len(v.keys):
            notices.append(opt_unknown(v, known))
    if o.maxiter < 0 or o.maxiter > _MOST or o.maxfev < 1 or o.maxfev > _MOST:
        raise Error("ValueError: " + where + ": maxiter must be in [0, 16777216], and maxfev (TNC's maxfun) in "
                    + "[1, 16777216]")
    if tnc:
        # scipy's rules for a value that asks for the default, with float32's precision for its machine precision
        if accuracy <= _EPS:
            accuracy = _ROOT_EPS
        o.f[XF_EPS] = accuracy
        if o.f[XF_GTOL] < 0.0:
            o.f[XF_GTOL] = 1e-2 * Float64(opt_sqrt(Float32(accuracy)))
        if o.f[XF_XTOL] < 0.0:
            o.f[XF_XTOL] = _ROOT_EPS
        if o.f[XF_FTOL] < 0.0:
            o.f[XF_FTOL] = 0.0
        o.f[XF_C2] = eta if (eta >= 0.0 and eta < 1.0) else 0.25
        if o.f[XF_STEPMX] < 10.0 * _ROOT_EPS:
            o.f[XF_STEPMX] = 10.0
        # 10^rescale by the library's own power function (the same word on every machine); 38 is never reached
        o.f[XF_RESCALE] = Float64(upow(Float32(10), Float32(min(rescale, 38.0))))
    opt_nonneg(o.f[XF_GTOL], "options['gtol']", where)
    opt_nonneg(o.f[XF_FTOL], "options['ftol']", where)
    opt_nonneg(o.f[XF_XTOL], "options['xtol']", where)
    return o^


def _square(r: OptMinRequest) -> List[Int]:
    """(n, n), or (B, n, n) of a batch."""
    var s = opt_out_shape(r.is_batch, r.batch, r.n)
    s.append(r.n)
    return s^


def _count_column(name: String, info: List[Float32], word: Int, shape: List[Int], batch: Int) -> ResultArray:
    """Word `word` of every problem's info row as an int32 field."""
    var field = f5_field(name, MEMBER_I32, shape, False)
    var dst = _I32P(unsafe_from_address=f5_addr(field))
    for t in range(batch):  # driver-loop: over the problems of the batch (PACK of the info rows)
        dst[unsafe_offset=t] = Int32(Int(info[t * XI_LEN + word]))
    return field^


def _value_column(name: String, info: List[Float32], word: Int, shape: List[Int], batch: Int) -> ResultArray:
    """Word `word` of every problem's info row as a float32 field."""
    var field = f5_field(name, MEMBER_F32, shape, False)
    var dst = _F32P(unsafe_from_address=f5_addr(field))
    for t in range(batch):  # driver-loop: over the problems of the batch (PACK of the info rows)
        dst[unsafe_offset=t] = info[t * XI_LEN + word]
    return field^


def _host_field(var name: String, shape: List[Int], word: Bool) -> ResultArray:
    """A float32 host field of `shape`; one word, never read, where the answer lies on the device (`word`)."""
    if word:
        return f5_field(name^, MEMBER_F32, List[Int](length=1, fill=1), False)
    return f5_field(name^, MEMBER_F32, shape, False)


def opt_minimize_method(r: OptMinRequest, method: Int, options: OptOptions, bounds: List[Float32],
                        var notices: List[String], table: NativeDescriptorCall, where: String, result: Int,
                        rules: TrustRules, scheme: Int, mut asked: AskedObjective) raises:
    """One minimize call by `method` (MIN_BFGS ..): `bounds` the block (words.mojo `opt_method_block_words`). `rules`:
    trust-constr's programs and kept Hessian (lane w813: optimize/trust_rules_run.mojo; none given: the table's kernel).
    `scheme`: hess's finite difference (difference_body.mojo; trust-constr's is in `rules`), or DIFF_KEPT: `bounds` holds
    the settings of a matrix kept by BFGS or SR1 (words.mojo KF_*), whose methods take no bounds. `asked` (lane w1254): `on`,
    the objective's program calls the library: solved in rounds (optimize/asked_methods_run.mojo), which take it."""
    var n = r.n
    var o = _settings(options, method, n, r, where, notices)
    o.f[XF_ALPHA] = r.alpha
    if o.trace and r.is_batch:
        raise Error(opt_one_start(where))
    if asked.on:
        if scheme == DIFF_COMPLEX:
            raise Error("ValueError: " + where + ": " + HESS_CS_ASKED)
    var ints = List[Int](length=MW_LEN, fill=0)
    ints[MW_N] = n
    ints[MW_M] = r.m
    ints[MW_BATCH] = r.batch
    ints[MW_METHOD] = method
    ints[MW_OBJECTIVE] = r.kind
    ints[MW_MAXITER] = o.maxfev if method == MIN_TNC else o.maxiter
    ints[MW_MAXFEV] = o.maxfev
    if method == MIN_TNC:
        ints[MW_MAXCG] = o.maxcg
        ints[MW_SCALED] = 1 if r.scaled else 0
    elif method >= MIN_DOGLEG:
        ints[MW_SUBMAX] = o.submax
        ints[MW_INEXACT] = 1 if o.inexact else 0
    if method == MIN_TRUST_CONSTR:
        ints[MW_PLAN] = r.plan
        ints[MW_ROOM] = r.room
    if scheme == DIFF_KEPT:
        ints[MW_METHOD] = MIN_KEPT + method
        ints[MW_SCHEME] = 1 if len(bounds) > KF_LEN else 0
    elif scheme != DIFF_EXACT and method != MIN_TRUST_CONSTR:
        ints[MW_METHOD] = MIN_DIFFERENCED + method
        ints[MW_SCHEME] = scheme
    ints[MW_SX0] = r.x0_stride
    ints[MW_SA] = r.a_stride
    ints[MW_SB] = r.b_stride
    ints[MW_MEQ] = r.meq
    ints[MW_MINEQ] = r.mineq
    ints[MW_BOUNDED] = 1 if r.bounded else 0
    ints[MW_START] = 1 if r.start != 0 else 0
    var constr = method == MIN_TRUST_CONSTR
    var whole = method == MIN_DOGLEG or method == MIN_TRUST_EXACT
    var matrix = method == MIN_BFGS or method == MIN_POWELL or whole
    # lane w922: a call that was lent an array on the device keeps its arrays there (`there`), but for the programs' solve,
    # whose answers come home in one block with the numbers the host reads
    var there = LentAnswers(r.any_lent() and not rules.given())
    var x_shape = opt_out_shape(r.is_batch, r.batch, n)
    # trust-constr's gradient is scipy's `grad` (its jac is the constraints' matrices, which the caller gave)
    var g_name = String("grad") if constr else String("jac")
    var mat_name = String("hess_inv")
    if method == MIN_POWELL:
        mat_name = String("direc")
    elif whole:
        mat_name = String("hess")
    var mat_shape = List[Int](length=1, fill=1)  # one word, never read, for a method without a matrix
    if matrix:
        mat_shape = _square(r)
    var stays = there.there
    var x = _host_field("x", x_shape, stays)
    var g = _host_field(g_name, x_shape, stays and method != MIN_POWELL)  # (Powell answers none: the words it writes)
    var mat = _host_field(mat_name, mat_shape, stays and r.start == 0)
    if r.start != 0:
        var mp = _F32P(unsafe_from_address=f5_addr(mat))
        for t in range(r.batch):  # admission: the caller's start, one copy a problem
            unsafe_memcpy(dest=mp.unsafe_offset(t * n * n), src=_F32P(unsafe_from_address=r.start), count=n * n)
    var x_addr = f5_addr(x)
    var g_addr = f5_addr(g)
    var mat_addr = f5_addr(mat)
    if stays:
        # the places are the RESULT's, below: x, the gradient but for Powell, seven fields, njev but for Powell, the matrix
        var words = r.batch * n
        x_addr = there.make("x", MEMBER_F32, x_shape, 4 * words, 0)
        if method != MIN_POWELL:
            g_addr = there.make(g_name, MEMBER_F32, x_shape, 4 * words, 0)
        if matrix:
            mat_addr = there.make(mat_name, MEMBER_F32, mat_shape, 4 * words * n, 6 if method == MIN_POWELL else 7)
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                if r.start != 0:
                    opt_place(mat_addr, f5_addr(mat), words * n)
        ints.append(r.lent | 1 << 3 | (1 << 4 if method != MIN_POWELL else 0) | (1 << 7 if matrix else 0))
        opt_bound_words(ints, r.bound)
    var info = List[Float32](length=r.batch * XI_LEN, fill=Float32(0))
    var visited = List[ResultArray]()
    if rules.given():
        var p = TrustData(n, r.m, r.kind, r.batch)
        p.x0 = r.x0
        p.x0_stride = r.x0_stride
        p.a = r.a
        p.a_stride = r.a_stride
        p.b = r.b
        p.b_stride = r.b_stride
        p.lent = r.lent
        p.bound = r.bound.copy()
        var words = trust_rules_solve[not MEMBER_ROUTE_COLUMN_HOST](p, o.maxiter, o.f, bounds, r.meq, r.mineq, rules, r.room, where)
        x = opt_put("x", words, 0, opt_out_shape(r.is_batch, r.batch, n))
        g = opt_put("grad", words, r.batch * n, opt_out_shape(r.is_batch, r.batch, n))
        for k in range(len(info)):  # PACK: the problems' info rows
            info[k] = words[2 * r.batch * n + k]
    elif asked.on:
        var taken = AskedObjective()
        swap(taken, asked)
        var iterates = KeptIterates()
        if o.trace:  # lane w1264: options['return_all'], kept as the rounds pass
            iterates = KeptIterates(method, lent_home(r.x0, n) if r.lent & 1 != 0 else f5_lent[DType.float32](r.x0, n))
        asked_method_solve[not MEMBER_ROUTE_COLUMN_HOST](
            ints, o.f, r.x0, r.lent & 1 != 0, bounds, r.start, taken^,
            AskedAnswers(x_addr, g_addr if method != MIN_POWELL else 0, mat_addr if matrix else 0, stays), info, iterates, where)
        if o.trace:
            visited.append(iterates.field(Int(info[XI_ITER])))
    else:
        _ = native_descriptor_call(table, OPT_OP_MIN_METHOD,
                                   [r.x0, r.a, r.b, x_addr, g_addr, Int(info.unsafe_ptr()),
                                    Int(bounds.unsafe_ptr()), mat_addr], ints, o.f)
    if o.trace and len(visited) == 0:
        var first = lent_home(r.x0, n) if r.lent & 1 != 0 else f5_lent[DType.float32](r.x0, n)
        visited.append(opt_iterates(table, OPT_OP_MIN_METHOD, r.x0, r.a, r.b, Int(bounds.unsafe_ptr()), ints, o.f, first,
                                    r.start, matrix, Int(info[XI_ITER]), 1))
    _ = len(g.data)  # (Powell's: written through its address above)
    _ = len(bounds)
    var one = List[Int]()
    if r.is_batch:
        one.append(r.batch)
    var funs = f5_field("fun", MEMBER_F32, one, False)
    var codes = f5_field("status", MEMBER_I32, one, False)
    var oks = f5_field("success", MEMBER_U8, one, True)
    var nits = f5_field("nit", MEMBER_I32, one, False)
    var nfevs = f5_field("nfev", MEMBER_I32, one, False)
    var njevs = f5_field("njev", MEMBER_I32, one, False)
    var fp = _F32P(unsafe_from_address=f5_addr(funs))
    var cp = _I32P(unsafe_from_address=f5_addr(codes))
    var op = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f5_addr(oks))
    var ip = _I32P(unsafe_from_address=f5_addr(nits))
    var ep = _I32P(unsafe_from_address=f5_addr(nfevs))
    var jp = _I32P(unsafe_from_address=f5_addr(njevs))
    var texts = List[String]()
    for t in range(r.batch):  # driver-loop: over the problems of the batch (PACK of the info rows)
        var code = Int(info[t * XI_LEN + XI_STATUS])
        fp[unsafe_offset=t] = info[t * XI_LEN + XI_FUN]
        cp[unsafe_offset=t] = Int32(opt_method_status(method, code))
        op[unsafe_offset=t] = UInt8(1) if opt_method_success(method, code) else UInt8(0)
        ip[unsafe_offset=t] = Int32(Int(info[t * XI_LEN + XI_ITER]))
        ep[unsafe_offset=t] = Int32(Int(info[t * XI_LEN + XI_NFEV]))
        jp[unsafe_offset=t] = Int32(Int(info[t * XI_LEN + XI_NJEV]))
        texts.append(opt_method_message(method, code))
    var fields = List[ResultArray]()
    if not stays:
        fields.append(x^)
        if method != MIN_POWELL:
            fields.append(g^)
    fields.append(funs^)
    fields.append(codes^)
    fields.append(oks^)
    fields.append(f5_text_field("message", texts, 1 if r.is_batch else 0))
    fields.append(nits^)
    fields.append(nfevs^)
    if method != MIN_POWELL:
        fields.append(njevs^)
    if matrix and not stays:
        fields.append(mat^)
    if method == MIN_NEWTON_CG or method >= MIN_DOGLEG:
        # (Newton-CG without hess: scipy's nhev is 0, its products are differences of the gradient, counted in njev)
        fields.append(_count_column("nhev", info, XI_NHEV, one, r.batch))
    if constr:
        fields.append(_count_column("cg_niter", info, XI_CG, one, r.batch))
        fields.append(_value_column("optimality", info, XI_OPTIMALITY, one, r.batch))
        fields.append(_value_column("constr_violation", info, XI_VIOLATION, one, r.batch))
        fields.append(_value_column("tr_radius", info, XI_RADIUS, one, r.batch))
        fields.append(_value_column("constr_penalty", info, XI_PENALTY, one, r.batch))
        fields.append(_value_column("barrier_parameter", info, XI_BARRIER, one, r.batch))
    if len(visited) > 0:
        fields.append(visited.pop())
    there.give_into(fields)
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_OPTIMIZE)
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)
