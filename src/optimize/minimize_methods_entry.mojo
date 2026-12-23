# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize's BFGS, CG, Newton-CG, Powell and TNC behind the C interface (lane w730): the methods' options (scipy's keys,
defaults and refusals), operation 5 of the family table (optimize/min_methods_body.mojo on the call's column) and the
RESULT, scipy's OptimizeResult of each method. optimize/optimize_fn_entry.mojo `_minimize` admits the objective, x0,
args and bounds for every method and hands the admitted request here. Python-free; no state; once per call, the
RESULT's fields allocated once at their real size."""
from checks.numerics import _nd_inf
from optimize.linalg_body import opt_sqrt
from core.fn_f5_shared import f5_field, f5_text_field, f5_addr, f5_mint
from core.member_abi import MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.member_notice_text import MEMBER_NOTICE_CATEGORY_OPTIMIZE
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.result_array import result_notices_append
from core.result_store import ResultArray
from optimize.fn_shared import OptOptions, opt_int, opt_unknown
from optimize.opt_batch_run import opt_nonneg, opt_out_shape
from optimize.opt_run import opt_method_status, opt_method_message, opt_method_success
from optimize.words import (
    OPT_OP_MIN_METHOD, MIN_BFGS, MIN_CG, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC, XI_LEN, XI_STATUS, XI_ITER, XI_NFEV,
    XI_NJEV, XI_FUN, MW_LEN, MW_N, MW_M, MW_BATCH, MW_METHOD, MW_OBJECTIVE, MW_MAXITER, MW_MAXFEV, MW_MAXCG, MW_SX0,
    MW_SA, MW_SB, MW_BOUNDED, XF_LEN, XF_GTOL, XF_FTOL, XF_XTOL, XF_XRTOL, XF_ALPHA, XF_NORM, XF_C1, XF_C2, XF_EPS,
    XF_STEPMX, XF_FMIN,
)

#: the square root of float32's epsilon, where scipy's TNC takes the square root of its machine precision
comptime _ROOT_EPS = 3.4526698300124393e-04
comptime _EPS = 1.1920928955078125e-07
comptime _MOST = 16777216
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct OptMinRequest(Movable):
    """The admitted request of one minimize call (`_minimize`): the objective, the starts, the batch, the bounds."""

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
    return "TNC"


struct _Settings(Movable):
    var maxiter: Int
    var maxfev: Int
    var maxcg: Int
    var f: List[Float64]

    def __init__(out self, method: Int, n: Int):
        """scipy's defaults of the method."""
        self.maxiter = n * (1000 if method == MIN_POWELL else 200)
        self.maxfev = n * 1000 if method == MIN_POWELL else max(100, 10 * n)
        self.maxcg = -1
        self.f = List[Float64](length=XF_LEN, fill=0.0)
        self.f[XF_GTOL] = -1.0 if method == MIN_TNC else 1e-5
        self.f[XF_FTOL] = -1.0 if method == MIN_TNC else 1e-4
        self.f[XF_XTOL] = -1.0 if method == MIN_TNC else (1e-4 if method == MIN_POWELL else 1e-5)
        self.f[XF_NORM] = Float64(_nd_inf())  # scipy's norm=inf
        self.f[XF_C1] = 1e-4
        self.f[XF_C2] = 0.4 if method == MIN_CG else 0.9


def _refuse_array(v: OptOptions, key: String, what: String, where: String, mut seen: Int) raises:
    """An option that is an array in scipy: the options dict carries numbers."""
    if v.find(key, seen) >= 0:
        raise Error("NotImplementedError: " + where + ": options['" + key + "'] is not available (" + what + ")")


def _settings(v: OptOptions, method: Int, n: Int, r: OptMinRequest, where: String,
              mut notices: List[String]) raises -> _Settings:
    """The method's options over scipy's defaults: tol first (minimize's setdefault: an option given wins), then the
    dict; an unknown key is scipy's OptimizeWarning notice. eps, finite_diff_rel_step and workers set scipy's finite
    differences of the gradient, which every objective here has analytically: they change nothing, but for Newton-CG,
    whose eps is the step of its Hessian products."""
    var o = _Settings(method, n)
    if r.tol_given:
        opt_nonneg(r.tol, "tol", where)
        if method == MIN_BFGS or method == MIN_CG or method == MIN_TNC:
            o.f[XF_GTOL] = r.tol
        if method == MIN_NEWTON_CG or method == MIN_POWELL or method == MIN_TNC:
            o.f[XF_XTOL] = r.tol
        if method == MIN_POWELL or method == MIN_TNC:
            o.f[XF_FTOL] = r.tol
    var tnc = method == MIN_TNC
    var accuracy = 0.0
    var eta = -1.0
    if v.given:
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
            if k >= 0 and v.values[k] != 0.0:
                raise Error("NotImplementedError: " + where + ": options['return_all']=True is not available (the "
                            + "result holds no allvecs)")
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
            _refuse_array(v, "hess_inv0", "the inverse Hessian starts at the identity, scipy's default", where, seen)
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
            _refuse_array(v, "direc", "the directions start at the coordinate axes, scipy's default", where, seen)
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
                raise Error("NotImplementedError: " + where + ": options['rescale'] is not available (the objective's "
                            + "value is not rescaled during the solve; leave it at -1)")
            _refuse_array(v, "scale", "the variables take scipy's default factors", where, seen)
            _refuse_array(v, "offset", "the variables take scipy's default offsets", where, seen)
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
    opt_nonneg(o.f[XF_GTOL], "options['gtol']", where)
    opt_nonneg(o.f[XF_FTOL], "options['ftol']", where)
    opt_nonneg(o.f[XF_XTOL], "options['xtol']", where)
    return o^


def _square(r: OptMinRequest) -> List[Int]:
    """(n, n), or (B, n, n) of a batch."""
    var s = opt_out_shape(r.is_batch, r.batch, r.n)
    s.append(r.n)
    return s^


def opt_minimize_method(r: OptMinRequest, method: Int, options: OptOptions, bounds: List[Float32],
                        var notices: List[String], table: NativeDescriptorCall, where: String, result: Int) raises:
    """One minimize call by `method` (MIN_BFGS ..): `bounds` lb then ub (one unread word without bounds)."""
    var n = r.n
    var o = _settings(options, method, n, r, where, notices)
    o.f[XF_ALPHA] = r.alpha
    var ints = List[Int](length=MW_LEN, fill=0)
    ints[MW_N] = n
    ints[MW_M] = r.m
    ints[MW_BATCH] = r.batch
    ints[MW_METHOD] = method
    ints[MW_OBJECTIVE] = r.kind
    ints[MW_MAXITER] = o.maxfev if method == MIN_TNC else o.maxiter
    ints[MW_MAXFEV] = o.maxfev
    ints[MW_MAXCG] = o.maxcg
    ints[MW_SX0] = r.x0_stride
    ints[MW_SA] = r.a_stride
    ints[MW_SB] = r.b_stride
    ints[MW_BOUNDED] = 1 if r.bounded else 0
    var x = f5_field("x", MEMBER_F32, opt_out_shape(r.is_batch, r.batch, n), False)
    var g = f5_field("jac", MEMBER_F32, opt_out_shape(r.is_batch, r.batch, n), False)
    var info = List[Float32](length=r.batch * XI_LEN, fill=Float32(0))
    var matrix = method == MIN_BFGS or method == MIN_POWELL
    var mat_shape = List[Int](length=1, fill=1)  # one word, never read, for a method without a matrix
    if matrix:
        mat_shape = _square(r)
    var mat = f5_field(String("hess_inv") if method == MIN_BFGS else String("direc"), MEMBER_F32, mat_shape, False)
    _ = native_descriptor_call(table, OPT_OP_MIN_METHOD,
                               [r.x0, r.a, r.b, f5_addr(x), f5_addr(g), Int(info.unsafe_ptr()),
                                Int(bounds.unsafe_ptr()), f5_addr(mat)], ints, o.f)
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
        fp[t] = info[t * XI_LEN + XI_FUN]
        cp[t] = Int32(opt_method_status(method, code))
        op[t] = UInt8(1) if opt_method_success(method, code) else UInt8(0)
        ip[t] = Int32(Int(info[t * XI_LEN + XI_ITER]))
        ep[t] = Int32(Int(info[t * XI_LEN + XI_NFEV]))
        jp[t] = Int32(Int(info[t * XI_LEN + XI_NJEV]))
        texts.append(opt_method_message(method, code))
    var fields = List[ResultArray]()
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
    if matrix:
        fields.append(mat^)
    if method == MIN_NEWTON_CG:
        # scipy's nhev: the Hessian evaluations, none (its products are differences of the gradient, counted in njev)
        fields.append(f5_field("nhev", MEMBER_I32, one, True))
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_OPTIMIZE)
        result_notices_append(fields, notices, categories)
    f5_mint(fields^, result)
