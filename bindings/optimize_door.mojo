# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DOOR OF python/mojolearn/optimize.py (lane nf-lpqp, 2026-12-01): solve_qp, linprog and minimize, ONE native
# call each:
# `x_optimize_call(op, args, context)`, compiled into both optimize bindings (`_mojolearn_x_optimize`,
# `_mojolearn_x_optimize_host`; the form of bindings/x_image_door.mojo). optimize.py connects the entry once, at
# import, and passes an operation code (`OPT_DOOR_*` below, literals there). The codes belong to this door alone: no
# existing dispatch chain reads them, so no existing call makes one more compare.
#
# UNPACK / RUN / PACK. Each function admits its Python arguments (every array through the one admission path,
# bindings/admitted_input_unpack.mojo, as C-order float32 words, float64 for the simplex method; every setting
# through exact scalar admission, `host_inference_scalar`), makes the references' refusals in their order, works out
# the batch, the shapes and the strides, and hands them to the binding's typed table "mojolearn.optimize.v1"
# (optimize/words.mojo) with the GIL released (RUN holds no Python object). The results are new `mojolearn.Array`s
# the kernels fill in full, set on the result object the call passed in slot 0 (PACK). No Python callback, no Python
# arithmetic on data.
#
# THE BATCH. Every array argument has its single-problem rank (P, A: 2; q, l, u, c, b: 1) or one more, a leading
# batch axis; every batched argument must have the same leading length B, and an unbatched one is shared by all B
# problems (stride 0, optimize/words.mojo). With no batched argument the call is one problem and the results carry
# no batch axis (the references' shapes).
#
# Reference semantics (the docstrings of python/mojolearn/optimize.py say the same to users):
#   solve_qp  osqp.OSQP().setup(P, q, A, l, u, **settings).solve(): OSQP's settings and defaults (rho 0.1, sigma
#       1e-6, alpha 1.6, eps_abs / eps_rel 1e-3, eps_prim_inf / eps_dual_inf 1e-4, max_iter 4000, scaling 10,
#       adaptive_rho True, adaptive_rho_tolerance 5, check_termination 25); adaptive_rho_interval defaults to 25
#       (OSQP's 0 times the setup: a clock is never read, so 0 is refused); polish and verbose must be False. P is
#       read from its upper triangle; l None is -inf, u None is +inf. Results: x, y, info (status, status_val, iter,
#       obj_val, pri_res, dua_res, rho_estimate), as osqp's.
#   linprog  scipy.optimize.linprog(c, A_ub, b_ub, A_eq, b_eq, bounds, method, callback, options, x0, integrality):
#       method 'simplex' (also spelled 'revised simplex': Bland's rule, binary64 words on the GPU and the CPU) or 'pdlp'
#       (the GPU or the CPU); scipy's 'highs*' and 'interior-point' are refused by name. callback and x0 must be None,
#       integrality None or 0. Returns an OptimizeResult: x, fun, slack, con, success, status, message, nit, ineqlin
#       and eqlin (residual, marginals).
#   minimize  scipy.optimize.minimize(fun, x0, args, method, jac, bounds, tol, options) over a BUILT-IN objective
#       family named by `fun` ('rosenbrock', 'quadratic', 'least_squares', 'logistic'; optimize/objective_body.mojo):
#       a Python callable is refused (never called during a solve). method 'L-BFGS-B' (bounds must be None: L-BFGS
#       with a pinned Armijo backtracking line search) or 'Nelder-Mead' (scipy's, adaptive False); jac None or True.
#       Returns an OptimizeResult: x, fun, jac (L-BFGS-B), nit, nfev, status, success, message.
# Every QP and PDLP result is float32 (the references compute in float64): FIXED; the simplex method is float64.
# Defines read here: none.
from std.memory import bitcast
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_get, py_type, py_call, py_setitem, py_setattr, py_contains, py_item
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admitted_typed_once, admitted_typed_c, admitted_unfilled, classical_view,
)
from bindings.admitted_input_run import _typed_kind
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_common_unpack import family_repr, family_type_name, family_is_str
from bindings.family_raw_attr_pack import family_raw_get_or
from bindings.linalg_keys_unpack import linalg_keys
from core.function_device import function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from optimize.words import (
    OPT_OPERATIONS, OPT_OP_QP, OPT_OP_PDLP, OPT_OP_SIMPLEX, OPTIMIZE_NATIVE_ABI_NAME,
    QI_STATUS, QI_ITER, QI_OBJ, QI_PRI, QI_DUA, QI_RHO, QI_LEN,
    QP_SOLVED, QP_MAX_ITER, QP_PRIMAL_INFEASIBLE, QP_DUAL_INFEASIBLE, QP_NON_CONVEX,
    LI_STATUS, LI_ITER, LI_FUN, LI_LEN, LP_SUCCESS, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED,
    OPT_OP_MINIMIZE, MIN_LBFGS, MIN_NELDER_MEAD, OBJ_ROSENBROCK, OBJ_QUADRATIC, OBJ_LEAST_SQUARES, OBJ_LOGISTIC,
    MI_STATUS, MI_ITER, MI_NFEV, MI_FUN, MI_LEN, MIN_SUCCESS, MIN_MAXFEV, MIN_MAXITER, MIN_LINE_SEARCH,
)
# lane nf-usermodels (2026-12-01): mojolearn.optimize.UserObjective (an objective stated as a program)
from optimize.usermodel_objective import OBJ_USER
from optimize.words import MIN_SLSQP, MIN_INFEASIBLE  # lane nf-leftovers-2: the constrained method
from bindings.optimize_usermodel_door import optimize_usermodel_is, optimize_usermodel_buf, optimize_usermodel_scratch

# The operation codes python/mojolearn/optimize.py passes (literals there, in this order).
comptime OPT_DOOR_QP = 1
comptime OPT_DOOR_LINPROG = 2
comptime OPT_DOOR_MINIMIZE = 3

#: The optimize binding and its table's factory entry (bindings/optimize_binding_door.mojo, renamed _mojolearn_x_optimize.mojo at registration).
comptime OPT_BINDING = "_mojolearn_x_optimize"
comptime OPT_HAS_GPU = True
comptime OPT_HAS_CPU = True
#: The bodies index with 32-bit plan words: a dimension or a batch beyond it is refused by name.
comptime OPT_MAX_WORD = 2147483647


# ---------------------------------------------------------------------------------------------------- scalars


def _where(name: String) -> String:
    return "mojolearn.optimize." + name


def _opt_int(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Int:
    var b = native_loaded_module("builtins")
    if py_type(v) is b.bool or py_type(v) is b.float or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be an int, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Int(py=v)


def _opt_real(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Float64:
    var b = native_loaded_module("builtins")
    if py_type(v) is b.bool or family_is_str(v) or v is None:
        raise Error("TypeError: " + where + ": " + what + " must be a real number, got " + family_type_name(v))
    host_inference_scalar(v, context)
    return Float64(py=v)


def _opt_flag(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Bool:
    if v is None or family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be True or False, got " + family_type_name(v))
    host_inference_scalar(v, context, True)
    return Bool(py=v)


def _opt_str(v: PythonObject, what: String, where: String) raises -> String:
    if not family_is_str(v):
        raise Error("TypeError: " + where + ": " + what + " must be a string, got " + family_type_name(v))
    return String(py=v)


def _positive(x: Float64, what: String, where: String) raises:
    if not (x > Float64(0)):
        raise Error("ValueError: " + where + ": " + what + " must be positive, got " + String(x))


def _nonneg(x: Float64, what: String, where: String) raises:
    if not (x >= Float64(0)):
        raise Error("ValueError: " + where + ": " + what + " must be nonnegative, got " + String(x))


@always_inline
def _inf32() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def _inf64() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


# ---------------------------------------------------------------------------------------------------- arrays


def _opt_admit(source: PythonObject, typestr: String, what: String, where: String,
               context: PythonObject) raises -> AdmittedBuf:
    """One array argument as C-order `typestr` words (borrowed when it already is): any numeric dtype, rank 1 to 3,
    at least one element."""
    var nk = linalg_keys()
    classical_admit_value(source, context)
    var value = source
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, nk[].k_ndarray):
        value = classical_view(value, context, what)
    var pin = AdmittedTypedPin()
    var view = admitted_typed_once(value, context, pin, True)
    var rank = len(view.shape)
    if rank < 1 or rank > 3:
        raise Error("ValueError: " + where + ": " + what + " must have 1 to 3 dimensions, got " + String(rank))
    if view.count() == 0:
        raise Error("ValueError: " + where + ": " + what + " is empty")
    for i in range(rank):  # small-loop(rank <= 3)
        if view.shape[i] > OPT_MAX_WORD:
            raise Error("ValueError: " + where + ": " + what + " has a dimension above " + String(OPT_MAX_WORD))
    var item = 0
    var kind = _typed_kind(view, item)
    if kind < 0:
        raise Error("TypeError: " + where + ": " + what + " must be a numeric array")
    return admitted_typed_c(view, pin^, typestr, what, context)


def _opt_admit_or_stub(source: PythonObject, typestr: String, what: String, where: String,
                       context: PythonObject) raises -> AdmittedBuf:
    """`_opt_admit`, or for None a one-word stand-in the kernels never read (its rows are zero): every admitted
    buffer of a call then lives in the call's own scope until its RUN has returned, with its pin."""
    if source is None:
        return admitted_unfilled([1], typestr, context)
    return _opt_admit(source, typestr, what, where, context)


struct OptBatch(Movable):
    """The batch of a call: -1 until a batched argument names it."""
    var size: Int

    def __init__(out self):
        self.size = -1


def _batched(shape: List[Int], base_rank: Int, mut batch: OptBatch, what: String, where: String) raises -> Bool:
    """True when `shape` carries a leading batch axis over its single-problem rank; every batched argument must
    agree on the batch length."""
    if len(shape) == base_rank:
        return False
    if len(shape) != base_rank + 1:
        raise Error("ValueError: " + where + ": " + what + " must have " + String(base_rank) + " dimensions (or "
                    + String(base_rank + 1) + " with a leading batch axis), got " + String(len(shape)))
    if batch.size < 0:
        batch.size = shape[0]
    elif batch.size != shape[0]:
        raise Error("ValueError: " + where + ": " + what + " has a batch of " + String(shape[0])
                    + " problems where another argument has " + String(batch.size))
    return True


@always_inline
def _tail(shape: List[Int], k: Int, batched: Bool) -> Int:
    """Dimension k of the single-problem shape."""
    return shape[k + 1] if batched else shape[k]


def _check_dim(got: Int, want: Int, what: String, where: String) raises:
    if got != want:
        raise Error("ValueError: " + where + ": " + what + " has length " + String(got) + ", expected "
                    + String(want))


def _out_shape(batched: Bool, batch: Int, k: Int) -> List[Int]:
    var s = List[Int]()
    if batched:
        s.append(batch)
    s.append(k)
    return s^


def _provider(args: PythonObject, where: String, context: PythonObject) raises -> PythonObject:
    """The table of the binding this call runs on: the last argument is `device`, the one before it
    `numeric_mode` (read once, after every refusal of the call's own arguments). Every method runs on both columns
    (the simplex method's CPU-only route was removed in the cov-nf-b GPU-gap round)."""
    var last = len(args) - 1
    var b = native_loaded_module("builtins")
    var device = function_device_default()
    if args[last] is not None:
        device = function_device_admit(args[last], where, True, OPT_HAS_CPU, context, b)
    var binding = estimator_binding_device(device, args[last - 1], OPT_BINDING, context, True)
    return neural_descriptor_connect_once(binding, "optimize_native_api_v1", OPTIMIZE_NATIVE_ABI_NAME,
                                          OPT_OPERATIONS)


def _run(provider: PythonObject, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises:
    """One operation of the table with the GIL released; the kernel's own refusal propagates unchanged."""
    _ = neural_descriptor_execute(provider, op, addresses, ints, floats)


@always_inline
def _f32_at(addr: Int, i: Int) -> Float32:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)[i]


@always_inline
def _f64_at(addr: Int, i: Int) -> Float64:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=addr)[i]


def _mirror_answers(result: PythonObject) raises:
    """PACK, once per call: the digest fields of an OptimizeResult (lane cov-nf-b, GPU-gap round, 2026-12-01).
    Its values are dict ITEMS (scipy's type), and `digest_` (bindings/fitted_digest_door.mojo rule 2) reads instance
    fields: so the same objects are also named, without a copy, in two plain dicts of the instance's own fields:
    `_answers` (x, fun, slack, con, status, success, jac, and ineqlin / eqlin as {residual, marginals}: what the
    solve answered) and `_records` (nit, nfev, message: how it ran, for `training_digest_`), plus the fitted flag.
    The walk hashes a dict's entries by sorted key, so the order is fixed. python/mojolearn/_digest_rows_optimize.py
    names the two fields. Nothing here runs in a loop of the solve."""
    var b = native_loaded_module("builtins")
    var fields = py_call(b.vars, result)
    var answers = Python.dict()
    var records = Python.dict()
    var answer_keys: List[String] = ["x", "fun", "slack", "con", "status", "success", "jac"]
    var record_keys: List[String] = ["nit", "nfev", "message"]
    var nested_keys: List[String] = ["ineqlin", "eqlin"]
    var member_keys: List[String] = ["residual", "marginals"]
    for k in answer_keys:  # driver-loop: over the result's fixed answer names (PACK)
        var key = PythonObject(k)
        if py_contains(result, key):
            py_setitem(answers, key, py_item(result, key))
    for k in nested_keys:  # driver-loop: over the two nested results (PACK)
        var key = PythonObject(k)
        if py_contains(result, key):
            var sub = py_item(result, key)
            var mirror = Python.dict()
            for m in member_keys:  # driver-loop: over the nested result's two names (PACK)
                var mk = PythonObject(m)
                if py_contains(sub, mk):
                    py_setitem(mirror, mk, py_item(sub, mk))
            py_setitem(answers, key, mirror)
    for k in record_keys:  # driver-loop: over the result's fixed record names (PACK)
        var key = PythonObject(k)
        if py_contains(result, key):
            py_setitem(records, key, py_item(result, key))
    py_setitem(fields, PythonObject("_answers"), answers)
    py_setitem(fields, PythonObject("_records"), records)
    py_setitem(fields, PythonObject("_mojolearn_fitted"), PythonObject(True))


# ---------------------------------------------------------------------------------------------------- solve_qp


def _qp_status_text(code: Int) -> String:
    """osqp's status strings."""
    if code == QP_SOLVED:
        return "solved"
    if code == QP_MAX_ITER:
        return "maximum iterations reached"
    if code == QP_PRIMAL_INFEASIBLE:
        return "primal infeasible"
    if code == QP_DUAL_INFEASIBLE:
        return "dual infeasible"
    if code == QP_NON_CONVEX:
        return "problem non convex"
    return "unsolved"


def _opt_qp(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: result, P, q, A, l, u, rho, sigma, alpha, eps_abs, eps_rel, eps_prim_inf, eps_dual_inf, max_iter,
    scaling, adaptive_rho, adaptive_rho_interval, adaptive_rho_tolerance, check_termination, polish, verbose,
    numeric_mode, device."""
    var where = _where("solve_qp")
    # the settings first (osqp validates its settings in setup), then the data
    var rho = _opt_real(args[6], "rho", where, context)
    var sigma = _opt_real(args[7], "sigma", where, context)
    var alpha = _opt_real(args[8], "alpha", where, context)
    var eps_abs = _opt_real(args[9], "eps_abs", where, context)
    var eps_rel = _opt_real(args[10], "eps_rel", where, context)
    var eps_pinf = _opt_real(args[11], "eps_prim_inf", where, context)
    var eps_dinf = _opt_real(args[12], "eps_dual_inf", where, context)
    var max_iter = _opt_int(args[13], "max_iter", where, context)
    var scaling = _opt_int(args[14], "scaling", where, context)
    var adaptive = _opt_flag(args[15], "adaptive_rho", where, context)
    var interval = _opt_int(args[16], "adaptive_rho_interval", where, context)
    var tol = _opt_real(args[17], "adaptive_rho_tolerance", where, context)
    var check = _opt_int(args[18], "check_termination", where, context)
    var polish = _opt_flag(args[19], "polish", where, context)
    var verbose = _opt_flag(args[20], "verbose", where, context)
    _positive(rho, "rho", where)
    _positive(sigma, "sigma", where)
    if not (alpha > Float64(0) and alpha < Float64(2)):
        raise Error("ValueError: " + where + ": alpha must be in (0, 2), got " + String(alpha))
    _nonneg(eps_abs, "eps_abs", where)
    _nonneg(eps_rel, "eps_rel", where)
    if eps_abs == Float64(0) and eps_rel == Float64(0):
        raise Error("ValueError: " + where + ": eps_abs and eps_rel cannot both be zero")
    _nonneg(eps_pinf, "eps_prim_inf", where)
    _nonneg(eps_dinf, "eps_dual_inf", where)
    if max_iter < 1 or max_iter > 16777216:
        raise Error("ValueError: " + where + ": max_iter must be in [1, 16777216], got " + String(max_iter))
    if scaling < 0 or scaling > 100:
        raise Error("ValueError: " + where + ": scaling must be in [0, 100], got " + String(scaling))
    if interval < 1:
        raise Error("ValueError: " + where + ": adaptive_rho_interval must be a positive count of iterations, got "
                    + String(interval) + " (OSQP's 0 chooses it from the setup time; here the schedule never reads"
                    + " a clock: give a count, default 25)")
    if not (tol >= Float64(1)):
        raise Error("ValueError: " + where + ": adaptive_rho_tolerance must be at least 1, got " + String(tol))
    if check < 0:
        raise Error("ValueError: " + where + ": check_termination must be nonnegative, got " + String(check))
    if polish:
        raise Error("NotImplementedError: " + where + ": polish=True is not available; the ADMM solution is "
                    + "returned unpolished (osqp's default polish=False)")
    if verbose:
        raise Error("NotImplementedError: " + where + ": verbose=True is not available; the result's info "
                    + "attribute holds what osqp prints")
    var batch = OptBatch()
    var P = _opt_admit(args[1], "<f4", "P", where, context)
    var q = _opt_admit(args[2], "<f4", "q", where, context)
    var bP = _batched(P.shape, 2, batch, "P", where)
    var bq = _batched(q.shape, 1, batch, "q", where)
    var n = _tail(q.shape, 0, bq)
    _check_dim(_tail(P.shape, 0, bP), n, "P's rows", where)
    _check_dim(_tail(P.shape, 1, bP), n, "P's columns", where)
    var has_a = args[3] is not None
    if not has_a and (args[4] is not None or args[5] is not None):
        raise Error("ValueError: " + where + ": l and u need A")
    # A absent: no constraints; its row inputs are stand-ins never read (m = 0)
    var A = _opt_admit_or_stub(args[3], "<f4", "A", where, context)
    var l = _opt_admit_or_stub(args[4], "<f4", "l", where, context)
    var u = _opt_admit_or_stub(args[5], "<f4", "u", where, context)
    var m = 0
    var bA = False
    var bl = False
    var bu = False
    var l_addr = l.addr
    var u_addr = u.addr
    var fill_lo = List[Float32]()
    var fill_hi = List[Float32]()
    if has_a:
        bA = _batched(A.shape, 2, batch, "A", where)
        m = _tail(A.shape, 0, bA)
        _check_dim(_tail(A.shape, 1, bA), n, "A's columns", where)
        if args[4] is None:
            fill_lo = List[Float32](length=m, fill=-_inf32())
            l_addr = Int(fill_lo.unsafe_ptr())
        else:
            bl = _batched(l.shape, 1, batch, "l", where)
            _check_dim(_tail(l.shape, 0, bl), m, "l", where)
        if args[5] is None:
            fill_hi = List[Float32](length=m, fill=_inf32())
            u_addr = Int(fill_hi.unsafe_ptr())
        else:
            bu = _batched(u.shape, 1, batch, "u", where)
            _check_dim(_tail(u.shape, 0, bu), m, "u", where)
    var A_addr = A.addr
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    # osqp's data check: l <= u, row by row (a NaN bound is refused with it)
    if m > 0:
        var sl = m if bl else 0
        var su = m if bu else 0
        for t in range(B):  # driver-loop: over the problems of the batch (admission of the bounds)
            for i in range(m):  # driver-loop: over the rows of one problem (admission of the bounds)
                var lo = _f32_at(l_addr, t * sl + i)
                var hi = _f32_at(u_addr, t * su + i)
                if not (lo <= hi):
                    raise Error("ValueError: " + where + ": lower bound must be lower than or equal to upper "
                                + "bound (row " + String(i) + " of problem " + String(t) + ")")
    var ints = List[Int]()
    ints.append(n)
    ints.append(m)
    ints.append(B)
    ints.append(max_iter)
    ints.append(check)
    ints.append(scaling)
    ints.append(1 if adaptive else 0)
    ints.append(interval)
    ints.append(n * n if bP else 0)
    ints.append(n if bq else 0)
    ints.append(m * n if bA else 0)
    ints.append(m if bl else 0)
    ints.append(m if bu else 0)
    if B * max(n * n, m * n) > OPT_MAX_WORD and (bP or bA):
        raise Error("ValueError: " + where + ": the batch's matrices hold more than " + String(OPT_MAX_WORD)
                    + " words; split the batch")
    var floats = List[Float64]()
    floats.append(rho)
    floats.append(sigma)
    floats.append(alpha)
    floats.append(eps_abs)
    floats.append(eps_rel)
    floats.append(eps_pinf)
    floats.append(eps_dinf)
    floats.append(tol)
    var x = admitted_unfilled(_out_shape(is_batch, B, n), "<f4", context)
    var y = admitted_unfilled(_out_shape(is_batch, B, m), "<f4", context)
    var info = admitted_unfilled([B, QI_LEN], "<f4", context)
    var y_addr = y.addr if m > 0 else x.addr
    var provider = _provider(args, where, context)
    _run(provider, OPT_OP_QP, [P.addr, q.addr, A_addr, l_addr, u_addr, x.addr, y_addr, info.addr], ints, floats)
    # PACK: osqp's results object (x, y, info)
    var result = args[0]
    py_setattr(result, "x", x.keep)
    py_setattr(result, "y", y.keep)
    var details = result.info
    if not is_batch:
        var code = Int(_f32_at(info.addr, QI_STATUS))
        py_setattr(details, "status", PythonObject(_qp_status_text(code)))
        py_setattr(details, "status_val", PythonObject(code))
        py_setattr(details, "iter", PythonObject(Int(_f32_at(info.addr, QI_ITER))))
        py_setattr(details, "obj_val", PythonObject(Float64(_f32_at(info.addr, QI_OBJ))))
        py_setattr(details, "pri_res", PythonObject(Float64(_f32_at(info.addr, QI_PRI))))
        py_setattr(details, "dua_res", PythonObject(Float64(_f32_at(info.addr, QI_DUA))))
        py_setattr(details, "rho_estimate", PythonObject(Float64(_f32_at(info.addr, QI_RHO))))
    else:
        var texts = Python.list()
        var codes = admitted_unfilled([B], "<i4", context)
        var iters = admitted_unfilled([B], "<i4", context)
        var objs = admitted_unfilled([B], "<f4", context)
        var pris = admitted_unfilled([B], "<f4", context)
        var duas = admitted_unfilled([B], "<f4", context)
        var rhos = admitted_unfilled([B], "<f4", context)
        var ci = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes.addr)
        var ii = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=iters.addr)
        var oo = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=objs.addr)
        var pp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=pris.addr)
        var dd = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=duas.addr)
        var rr = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=rhos.addr)
        for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
            var row = t * QI_LEN
            var code = Int(_f32_at(info.addr, row + QI_STATUS))
            ci[t] = Int32(code)
            ii[t] = Int32(Int(_f32_at(info.addr, row + QI_ITER)))
            oo[t] = _f32_at(info.addr, row + QI_OBJ)
            pp[t] = _f32_at(info.addr, row + QI_PRI)
            dd[t] = _f32_at(info.addr, row + QI_DUA)
            rr[t] = _f32_at(info.addr, row + QI_RHO)
            _ = py_call(texts.append, PythonObject(_qp_status_text(code)))
        py_setattr(details, "status", texts)
        py_setattr(details, "status_val", codes.keep)
        py_setattr(details, "iter", iters.keep)
        py_setattr(details, "obj_val", objs.keep)
        py_setattr(details, "pri_res", pris.keep)
        py_setattr(details, "dua_res", duas.keep)
        py_setattr(details, "rho_estimate", rhos.keep)
    _ = P^
    _ = q^
    _ = A^
    _ = l^
    _ = u^
    _ = fill_lo^
    _ = fill_hi^
    _ = info^
    return result


# ---------------------------------------------------------------------------------------------------- linprog


def _lp_message(code: Int) -> String:
    """scipy.optimize.linprog's messages, in its words."""
    if code == LP_SUCCESS:
        return "Optimization terminated successfully."
    if code == LP_ITERATION_LIMIT:
        return "The iteration limit was reached before the algorithm converged."
    if code == LP_INFEASIBLE:
        return "The algorithm terminated successfully and determined that the problem is infeasible."
    if code == LP_UNBOUNDED:
        return "The algorithm terminated successfully and determined that the problem is unbounded."
    return "Numerical difficulties were encountered."


def _bound_value(v: PythonObject, lower: Bool, where: String, context: PythonObject) raises -> Float64:
    """One bound of a pair: None is no bound (-inf below, +inf above), else a real number."""
    if v is None:
        return -_inf64() if lower else _inf64()
    return _opt_real(v, "a bound", where, context)


def _is_pair_seq(v: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    return py_type(v) is b.tuple or py_type(v) is b.list


def _lp_bounds(v: PythonObject, n: Int, mut lo: List[Float64], mut hi: List[Float64], where: String,
               context: PythonObject) raises:
    """scipy's `bounds`: None (every variable (0, None)), one (min, max) pair for every variable, or a sequence of
    n pairs; None in a pair is no bound. lb <= ub for each variable, and lb < +inf, ub > -inf."""
    lo = List[Float64](length=n, fill=Float64(0))
    hi = List[Float64](length=n, fill=_inf64())
    if v is None:
        return
    if not _is_pair_seq(v):
        raise Error("TypeError: " + where + ": bounds must be a (min, max) pair or a sequence of pairs, got "
                    + family_type_name(v))
    var k = len(v)
    var single = k == 2 and not _is_pair_seq(v[0]) and not _is_pair_seq(v[1])
    if single:
        var a = _bound_value(v[0], True, where, context)
        var b = _bound_value(v[1], False, where, context)
        for j in range(n):  # driver-loop: over the variables (one pair for each)
            lo[j] = a
            hi[j] = b
    else:
        if k != n:
            raise Error("ValueError: " + where + ": bounds has " + String(k) + " pairs for " + String(n)
                        + " variables")
        for j in range(n):  # driver-loop: over the variables' pairs (admission)
            var pair = v[j]
            if not _is_pair_seq(pair) or len(pair) != 2:
                raise Error("ValueError: " + where + ": bounds[" + String(j) + "] must be a (min, max) pair")
            lo[j] = _bound_value(pair[0], True, where, context)
            hi[j] = _bound_value(pair[1], False, where, context)
    for j in range(n):  # driver-loop: over the variables (admission)
        if not (lo[j] <= hi[j]) or lo[j] == _inf64() or hi[j] == -_inf64():
            raise Error("ValueError: " + where + ": invalid bounds for variable " + String(j) + ": ("
                        + String(lo[j]) + ", " + String(hi[j]) + ")")


struct LpOptions(Movable):
    var maxiter: Int
    var tol: Float64
    var eps_abs: Float64
    var eps_rel: Float64
    var scaling: Int
    var check: Int
    var step: Float64
    var suff: Float64
    var nec: Float64
    var art: Float64
    var smooth: Float64

    def __init__(out self, simplex: Bool):
        self.maxiter = 5000 if simplex else 20000
        self.tol = Float64(1e-9)
        self.eps_abs = Float64(1e-4)
        self.eps_rel = Float64(1e-4)
        self.scaling = 10
        self.check = 64
        self.step = Float64(0.9)
        self.suff = Float64(0.2)
        self.nec = Float64(0.8)
        self.art = Float64(0.36)
        self.smooth = Float64(0.5)


def _opt_key(options: PythonObject, key: String, mut seen: Int) raises -> PythonObject:
    """options[key] when present (counted in `seen`), else None."""
    var k = PythonObject(key)
    if py_contains(options, k):
        seen += 1
        return py_get(options, k)
    return PythonObject(None)


def _lp_options(v: PythonObject, simplex: Bool, where: String, context: PythonObject) raises -> LpOptions:
    """scipy's `options` dict. simplex: maxiter, tol, disp (False), presolve (False), bland (True). pdlp (the names of
    OR-tools' PDLP): maxiter, eps_optimal_absolute, eps_optimal_relative, l_inf_ruiz_iterations,
    major_iteration_frequency, step_size_factor, sufficient_reduction_for_restart, necessary_reduction_for_restart,
    artificial_restart_threshold, primal_weight_update_smoothing, disp (False). An unknown key is refused."""
    var o = LpOptions(simplex)
    if v is None:
        return o^
    var b = native_loaded_module("builtins")
    if py_type(v) is not b.dict:
        raise Error("TypeError: " + where + ": options must be a dict, got " + family_type_name(v))
    var seen = 0
    var x = _opt_key(v, "maxiter", seen)
    if x is not None:
        o.maxiter = _opt_int(x, "options['maxiter']", where, context)
    x = _opt_key(v, "disp", seen)
    if x is not None and _opt_flag(x, "options['disp']", where, context):
        raise Error("NotImplementedError: " + where + ": options['disp']=True is not available")
    if simplex:
        x = _opt_key(v, "tol", seen)
        if x is not None:
            o.tol = _opt_real(x, "options['tol']", where, context)
        x = _opt_key(v, "presolve", seen)
        if x is not None and _opt_flag(x, "options['presolve']", where, context):
            raise Error("NotImplementedError: " + where + ": options['presolve']=True is not available; the "
                        + "simplex method solves the problem as given")
        x = _opt_key(v, "bland", seen)
        if x is not None and not _opt_flag(x, "options['bland']", where, context):
            raise Error("NotImplementedError: " + where + ": options['bland']=False is not available; the pivot "
                        + "rule is Bland's (the rule that makes the vertex the same on every machine)")
    else:
        x = _opt_key(v, "eps_optimal_absolute", seen)
        if x is not None:
            o.eps_abs = _opt_real(x, "options['eps_optimal_absolute']", where, context)
        x = _opt_key(v, "eps_optimal_relative", seen)
        if x is not None:
            o.eps_rel = _opt_real(x, "options['eps_optimal_relative']", where, context)
        x = _opt_key(v, "l_inf_ruiz_iterations", seen)
        if x is not None:
            o.scaling = _opt_int(x, "options['l_inf_ruiz_iterations']", where, context)
        x = _opt_key(v, "major_iteration_frequency", seen)
        if x is not None:
            o.check = _opt_int(x, "options['major_iteration_frequency']", where, context)
        x = _opt_key(v, "step_size_factor", seen)
        if x is not None:
            o.step = _opt_real(x, "options['step_size_factor']", where, context)
        x = _opt_key(v, "sufficient_reduction_for_restart", seen)
        if x is not None:
            o.suff = _opt_real(x, "options['sufficient_reduction_for_restart']", where, context)
        x = _opt_key(v, "necessary_reduction_for_restart", seen)
        if x is not None:
            o.nec = _opt_real(x, "options['necessary_reduction_for_restart']", where, context)
        x = _opt_key(v, "artificial_restart_threshold", seen)
        if x is not None:
            o.art = _opt_real(x, "options['artificial_restart_threshold']", where, context)
        x = _opt_key(v, "primal_weight_update_smoothing", seen)
        if x is not None:
            o.smooth = _opt_real(x, "options['primal_weight_update_smoothing']", where, context)
    if seen != len(v):
        raise Error("ValueError: " + where + ": unknown key in options " + family_repr(v) + " for method '"
                    + (String("simplex") if simplex else String("pdlp")) + "'")
    if o.maxiter < 0 or o.maxiter > 16777216:
        raise Error("ValueError: " + where + ": options['maxiter'] must be in [0, 16777216], got "
                    + String(o.maxiter))
    _positive(o.tol, "options['tol']", where)
    _nonneg(o.eps_abs, "options['eps_optimal_absolute']", where)
    _nonneg(o.eps_rel, "options['eps_optimal_relative']", where)
    if o.scaling < 0 or o.scaling > 100:
        raise Error("ValueError: " + where + ": options['l_inf_ruiz_iterations'] must be in [0, 100]")
    if o.check < 1:
        raise Error("ValueError: " + where + ": options['major_iteration_frequency'] must be at least 1")
    if not (o.step > Float64(0) and o.step < Float64(1)):
        raise Error("ValueError: " + where + ": options['step_size_factor'] must be in (0, 1), got "
                    + String(o.step))
    if not (o.suff > Float64(0) and o.suff <= o.nec and o.nec < Float64(1)):
        raise Error("ValueError: " + where + ": the restart reductions need 0 < sufficient <= necessary < 1")
    if not (o.art > Float64(0) and o.art <= Float64(1)):
        raise Error("ValueError: " + where + ": options['artificial_restart_threshold'] must be in (0, 1]")
    if not (o.smooth >= Float64(0) and o.smooth <= Float64(1)):
        raise Error("ValueError: " + where + ": options['primal_weight_update_smoothing'] must be in [0, 1]")
    return o^


def _opt_linprog(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: result, c, A_ub, b_ub, A_eq, b_eq, bounds, method, callback, options, x0, integrality, numeric_mode,
    device."""
    var where = _where("linprog")
    var method = _opt_str(args[7], "method", where)
    var simplex = method == "simplex" or method == "revised simplex"
    if not simplex and method != "pdlp":
        raise Error("ValueError: " + where + ": method " + family_repr(args[7]) + " is not available: use 'simplex'"
                    + " (Bland's rule, exact vertices, batched on the GPU) or 'pdlp' (first-order, batched on the GPU)")
    if args[8] is not None:
        raise Error("TypeError: " + where + ": callback must be None: a Python function is never called during the"
                    + " solve")
    if args[10] is not None:
        raise Error("NotImplementedError: " + where + ": x0 is not available; the methods start from their own "
                    + "first iterate")
    if args[11] is not None:
        var b = native_loaded_module("builtins")
        if py_type(args[11]) is b.bool or py_type(args[11]) is not b.int or Int(py=args[11]) != 0:
            raise Error("NotImplementedError: " + where + ": integrality must be None or 0: integer programming"
                        + " is not available")
    var opts = _lp_options(args[9], simplex, where, context)
    var ts = String("<f8") if simplex else String("<f4")
    var batch = OptBatch()
    var c = _opt_admit(args[1], ts, "c", where, context)
    var bc = _batched(c.shape, 1, batch, "c", where)
    var n = _tail(c.shape, 0, bc)
    var mub = 0
    var meq = 0
    var b_aub = False
    var b_bub = False
    var b_aeq = False
    var b_beq = False
    if (args[2] is None) != (args[3] is None):
        raise Error("ValueError: " + where + ": A_ub and b_ub must be given together")
    if (args[4] is None) != (args[5] is None):
        raise Error("ValueError: " + where + ": A_eq and b_eq must be given together")
    # an absent pair is two stand-ins never read (its rows are zero)
    var aub = _opt_admit_or_stub(args[2], ts, "A_ub", where, context)
    var bub = _opt_admit_or_stub(args[3], ts, "b_ub", where, context)
    var aeq = _opt_admit_or_stub(args[4], ts, "A_eq", where, context)
    var beq = _opt_admit_or_stub(args[5], ts, "b_eq", where, context)
    if args[2] is not None:
        b_aub = _batched(aub.shape, 2, batch, "A_ub", where)
        b_bub = _batched(bub.shape, 1, batch, "b_ub", where)
        mub = _tail(aub.shape, 0, b_aub)
        _check_dim(_tail(aub.shape, 1, b_aub), n, "A_ub's columns", where)
        _check_dim(_tail(bub.shape, 0, b_bub), mub, "b_ub", where)
    if args[4] is not None:
        b_aeq = _batched(aeq.shape, 2, batch, "A_eq", where)
        b_beq = _batched(beq.shape, 1, batch, "b_eq", where)
        meq = _tail(aeq.shape, 0, b_aeq)
        _check_dim(_tail(aeq.shape, 1, b_aeq), n, "A_eq's columns", where)
        _check_dim(_tail(beq.shape, 0, b_beq), meq, "b_eq", where)
    var aub_addr = aub.addr
    var bub_addr = bub.addr
    var aeq_addr = aeq.addr
    var beq_addr = beq.addr
    var lo = List[Float64]()
    var hi = List[Float64]()
    _lp_bounds(args[6], n, lo, hi, where, context)
    # the bounds as the operation's words (shared by every problem: stride 0)
    var lo32 = List[Float32]()
    var hi32 = List[Float32]()
    var lb_addr = Int(lo.unsafe_ptr())
    var ub_addr = Int(hi.unsafe_ptr())
    if not simplex:
        for j in range(n):  # driver-loop: over the variables (the bounds' words)
            lo32.append(Float32(lo[j]))
            hi32.append(Float32(hi[j]))
        lb_addr = Int(lo32.unsafe_ptr())
        ub_addr = Int(hi32.unsafe_ptr())
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    var m = mub + meq
    var ints = List[Int]()
    ints.append(n)
    ints.append(mub)
    ints.append(meq)
    ints.append(B)
    ints.append(opts.maxiter)
    if not simplex:
        ints.append(opts.check)
        ints.append(opts.scaling)
    ints.append(n if bc else 0)
    ints.append(mub * n if b_aub else 0)
    ints.append(mub if b_bub else 0)
    ints.append(meq * n if b_aeq else 0)
    ints.append(meq if b_beq else 0)
    ints.append(0)
    ints.append(0)
    var floats = List[Float64]()
    if simplex:
        floats.append(opts.tol)
    else:
        floats.append(opts.eps_abs)
        floats.append(opts.eps_rel)
        floats.append(opts.step)
        floats.append(opts.suff)
        floats.append(opts.nec)
        floats.append(opts.art)
        floats.append(opts.smooth)
    var x = admitted_unfilled(_out_shape(is_batch, B, n), ts, context)
    var dual = admitted_unfilled([B, 2 * max(m, 1)], ts, context)
    var info = admitted_unfilled([B, LI_LEN], ts, context)
    var provider = _provider(args, where, context)
    _run(provider, OPT_OP_SIMPLEX if simplex else OPT_OP_PDLP,
         [c.addr, aub_addr, bub_addr, aeq_addr, beq_addr, lb_addr, ub_addr, x.addr, dual.addr, info.addr], ints,
         floats)
    # PACK: scipy's OptimizeResult (a dict with attribute access) and its ineqlin / eqlin members
    var result = args[0]
    var cls = py_type(result)
    var ineq = py_call(cls)
    var eq = py_call(cls)
    var slack = admitted_unfilled(_out_shape(is_batch, B, mub), ts, context)
    var con = admitted_unfilled(_out_shape(is_batch, B, meq), ts, context)
    var m_ub = admitted_unfilled(_out_shape(is_batch, B, mub), ts, context)
    var m_eq = admitted_unfilled(_out_shape(is_batch, B, meq), ts, context)
    var width = 2 * max(m, 1)
    for t in range(B):  # driver-loop: over the problems of the batch (PACK: the dual rows into scipy's four arrays)
        for i in range(m):  # driver-loop: over the rows of one problem (PACK)
            var src = t * width
            if simplex:
                var mk = _f64_at(dual.addr, src + i)
                var rs = _f64_at(dual.addr, src + m + i)
                if i < mub:
                    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=m_ub.addr)[t * mub + i] = mk
                    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=slack.addr)[t * mub + i] = rs
                else:
                    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=m_eq.addr)[t * meq + i - mub] = mk
                    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=con.addr)[t * meq + i - mub] = rs
            else:
                var mk = _f32_at(dual.addr, src + i)
                var rs = _f32_at(dual.addr, src + m + i)
                if i < mub:
                    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=m_ub.addr)[t * mub + i] = mk
                    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=slack.addr)[t * mub + i] = rs
                else:
                    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=m_eq.addr)[t * meq + i - mub] = mk
                    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=con.addr)[t * meq + i - mub] = rs
    py_setitem(ineq, PythonObject("residual"), slack.keep)
    py_setitem(ineq, PythonObject("marginals"), m_ub.keep)
    py_setitem(eq, PythonObject("residual"), con.keep)
    py_setitem(eq, PythonObject("marginals"), m_eq.keep)
    py_setitem(result, PythonObject("x"), x.keep)
    py_setitem(result, PythonObject("slack"), slack.keep)
    py_setitem(result, PythonObject("con"), con.keep)
    py_setitem(result, PythonObject("ineqlin"), ineq)
    py_setitem(result, PythonObject("eqlin"), eq)
    if not is_batch:
        var code = Int(_f64_at(info.addr, LI_STATUS)) if simplex else Int(_f32_at(info.addr, LI_STATUS))
        var nit = Int(_f64_at(info.addr, LI_ITER)) if simplex else Int(_f32_at(info.addr, LI_ITER))
        var fun = _f64_at(info.addr, LI_FUN) if simplex else Float64(_f32_at(info.addr, LI_FUN))
        py_setitem(result, PythonObject("fun"), PythonObject(fun))
        py_setitem(result, PythonObject("status"), PythonObject(code))
        py_setitem(result, PythonObject("success"), PythonObject(code == LP_SUCCESS))
        py_setitem(result, PythonObject("message"), PythonObject(_lp_message(code)))
        py_setitem(result, PythonObject("nit"), PythonObject(nit))
    else:
        var funs = admitted_unfilled([B], ts, context)
        var codes = admitted_unfilled([B], "<i4", context)
        var nits = admitted_unfilled([B], "<i4", context)
        var oks = Python.list()
        var texts = Python.list()
        var ci = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes.addr)
        var ni = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=nits.addr)
        for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
            var row = t * LI_LEN
            var code = 0
            if simplex:
                code = Int(_f64_at(info.addr, row + LI_STATUS))
                ni[t] = Int32(Int(_f64_at(info.addr, row + LI_ITER)))
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=funs.addr)[t] = _f64_at(
                    info.addr, row + LI_FUN)
            else:
                code = Int(_f32_at(info.addr, row + LI_STATUS))
                ni[t] = Int32(Int(_f32_at(info.addr, row + LI_ITER)))
                MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=funs.addr)[t] = _f32_at(
                    info.addr, row + LI_FUN)
            ci[t] = Int32(code)
            _ = py_call(oks.append, PythonObject(code == LP_SUCCESS))
            _ = py_call(texts.append, PythonObject(_lp_message(code)))
        py_setitem(result, PythonObject("fun"), funs.keep)
        py_setitem(result, PythonObject("status"), codes.keep)
        py_setitem(result, PythonObject("success"), oks)
        py_setitem(result, PythonObject("message"), texts)
        py_setitem(result, PythonObject("nit"), nits.keep)
    _ = c^
    _ = aub^
    _ = bub^
    _ = aeq^
    _ = beq^
    _ = lo^
    _ = hi^
    _ = lo32^
    _ = hi32^
    _ = dual^
    _ = info^
    _mirror_answers(result)
    return result


# ---------------------------------------------------------------------------------------------------- minimize


def _min_objective(v: PythonObject, where: String) raises -> Int:
    """`fun` names a built-in objective family; a Python callable is refused (it is never called during a solve)."""
    if optimize_usermodel_is(v):  # lane nf-usermodels: a UserObjective over a saved mojolearn.ops program
        return OBJ_USER
    if not family_is_str(v):
        raise Error("TypeError: " + where + ": fun must name a built-in objective ('rosenbrock', 'quadratic', "
                    + "'least_squares', 'logistic') or be a mojolearn.optimize.UserObjective over a saved "
                    + "mojolearn.ops program, got " + family_type_name(v) + ": a Python function is never "
                    + "called during the solve")
    var name = String(py=v)
    if name == "rosenbrock":
        return OBJ_ROSENBROCK
    if name == "quadratic":
        return OBJ_QUADRATIC
    if name == "least_squares":
        return OBJ_LEAST_SQUARES
    if name == "logistic":
        return OBJ_LOGISTIC
    raise Error("ValueError: " + where + ": unknown objective " + family_repr(v) + " ('rosenbrock', 'quadratic', "
                + "'least_squares', 'logistic')")


struct MinOptions(Movable):
    var maxiter: Int
    var maxfev: Int
    var maxcor: Int
    var maxls: Int
    var gtol: Float64
    var ftol: Float64
    var xatol: Float64
    var fatol: Float64

    def __init__(out self, lbfgs: Bool, n: Int):
        self.maxiter = 15000 if lbfgs else 200 * n
        self.maxfev = 15000 if lbfgs else 200 * n
        self.maxcor = 10
        self.maxls = 20
        self.gtol = Float64(1e-5)
        self.ftol = Float64(2.220446049250313e-09)
        self.xatol = Float64(1e-4)
        self.fatol = Float64(1e-4)


def _min_options(v: PythonObject, lbfgs: Bool, n: Int, tol: PythonObject, where: String,
                 context: PythonObject) raises -> MinOptions:
    """scipy's `tol` and `options`. L-BFGS-B: maxcor, ftol, gtol, maxiter, maxls, disp (False); Nelder-Mead:
    maxiter, maxfev, xatol, fatol, adaptive (False), initial_simplex (None), disp (False). An unknown key is
    refused. `tol` sets ftol and gtol (L-BFGS-B) or xatol and fatol (Nelder-Mead), as scipy's minimize does;
    an option given by name wins over it."""
    var o = MinOptions(lbfgs, n)
    if tol is not None:
        var t = _opt_real(tol, "tol", where, context)
        _nonneg(t, "tol", where)
        if lbfgs:
            o.ftol = t
            o.gtol = t
        else:
            o.xatol = t
            o.fatol = t
    if v is None:
        return o^
    var b = native_loaded_module("builtins")
    if py_type(v) is not b.dict:
        raise Error("TypeError: " + where + ": options must be a dict, got " + family_type_name(v))
    var seen = 0
    var x = _opt_key(v, "maxiter", seen)
    if x is not None:
        o.maxiter = _opt_int(x, "options['maxiter']", where, context)
    x = _opt_key(v, "disp", seen)
    if x is not None and _opt_flag(x, "options['disp']", where, context):
        raise Error("NotImplementedError: " + where + ": options['disp']=True is not available")
    if lbfgs:
        x = _opt_key(v, "maxcor", seen)
        if x is not None:
            o.maxcor = _opt_int(x, "options['maxcor']", where, context)
        x = _opt_key(v, "maxls", seen)
        if x is not None:
            o.maxls = _opt_int(x, "options['maxls']", where, context)
        x = _opt_key(v, "ftol", seen)
        if x is not None:
            o.ftol = _opt_real(x, "options['ftol']", where, context)
        x = _opt_key(v, "gtol", seen)
        if x is not None:
            o.gtol = _opt_real(x, "options['gtol']", where, context)
    else:
        x = _opt_key(v, "maxfev", seen)
        if x is not None:
            o.maxfev = _opt_int(x, "options['maxfev']", where, context)
        x = _opt_key(v, "xatol", seen)
        if x is not None:
            o.xatol = _opt_real(x, "options['xatol']", where, context)
        x = _opt_key(v, "fatol", seen)
        if x is not None:
            o.fatol = _opt_real(x, "options['fatol']", where, context)
        x = _opt_key(v, "adaptive", seen)
        if x is not None and _opt_flag(x, "options['adaptive']", where, context):
            raise Error("NotImplementedError: " + where + ": options['adaptive']=True is not available")
        x = _opt_key(v, "initial_simplex", seen)
        if x is not None:
            raise Error("NotImplementedError: " + where + ": options['initial_simplex'] is not available")
    if seen != len(v):
        raise Error("ValueError: " + where + ": unknown key in options " + family_repr(v))
    if o.maxiter < 0 or o.maxiter > 16777216 or o.maxfev < 1 or o.maxfev > 16777216:
        raise Error("ValueError: " + where + ": maxiter and maxfev must be in [0, 16777216] (maxfev at least 1)")
    if o.maxcor < 1 or o.maxcor > 100:
        raise Error("ValueError: " + where + ": options['maxcor'] must be in [1, 100]")
    if o.maxls < 1 or o.maxls > 100:
        raise Error("ValueError: " + where + ": options['maxls'] must be in [1, 100]")
    _nonneg(o.gtol, "options['gtol']", where)
    _nonneg(o.ftol, "options['ftol']", where)
    _nonneg(o.xatol, "options['xatol']", where)
    _nonneg(o.fatol, "options['fatol']", where)
    return o^


def _min_message(code: Int, lbfgs: Bool) -> String:
    if code == MIN_SUCCESS:
        return "Optimization terminated successfully."
    if code == MIN_LINE_SEARCH:
        return "ABNORMAL_TERMINATION_IN_LNSRCH"
    if code == MIN_MAXFEV:
        return "Maximum number of function evaluations has been exceeded."
    if lbfgs:
        return "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"
    return "Maximum number of iterations has been exceeded."


def _sqp_status(code: Int) -> Int:
    """lane nf-leftovers-2: scipy's SLSQP status words: 0 success, 4 constraints incompatible (here: violated at the
    stop), 8 a non-descent direction for the line search, 9 the iteration limit."""
    if code == MIN_SUCCESS:
        return 0
    if code == MIN_INFEASIBLE:
        return 4
    if code == MIN_LINE_SEARCH:
        return 8
    return 9


def _sqp_message(code: Int) -> String:
    if code == MIN_SUCCESS:
        return "Optimization terminated successfully"
    if code == MIN_INFEASIBLE:
        return "Inequality constraints incompatible"
    if code == MIN_LINE_SEARCH:
        return "Positive directional derivative for linesearch"
    return "Iteration limit reached"


def _sqp_block(cons: PythonObject, bounds: PythonObject, n: Int, where: String,
               context: PythonObject) raises -> Tuple[List[Float32], Int, Int]:
    """lane nf-leftovers-2: SLSQP's constraint block (optimize/slsqp_body.mojo): `constraints` a dict or a sequence of
    dicts {"type": "eq" or "ineq", "A": (k, n) or (n,), "b": (k,) or scalar} stating fun(x) = A x - b (= 0, >= 0:
    scipy's dict convention, linear functions only: a Python function is never called during the solve), and
    `bounds` None or n (lo, hi) pairs (None: no bound). Rows [a | b] of the equalities, then of the inequalities,
    then lb (n), then ub (n); returns (block, meq, mineq)."""
    var bt = native_loaded_module("builtins")
    var items = Python.list()
    if cons is not None:
        if py_type(cons) is bt.dict:
            _ = py_call(items.append, cons)
        else:
            for c in cons:  # admission: over the caller's constraint dicts
                _ = py_call(items.append, c)
    var eq = List[Float32]()
    var ineq = List[Float32]()
    var meq = 0
    var mineq = 0
    for c in items:  # admission: over the caller's constraint dicts
        if py_type(c) is not bt.dict:
            raise Error("TypeError: " + where + ": each constraint must be a dict {'type', 'A', 'b'}")
        for key in c:  # admission: the dict's keys
            var k = String(py=key)
            if k != "type" and k != "A" and k != "b":
                raise Error("ValueError: " + where + ": constraint key " + family_repr(key) + " is not available: "
                            + "the constraints are linear, {'type', 'A', 'b'} (fun(x) = A x - b); a Python function "
                            + "is never called during the solve")
        var kind = _opt_str(py_item(c, PythonObject("type")), "constraint type", where)
        if kind != "eq" and kind != "ineq":
            raise Error("ValueError: " + where + ": constraint type must be 'eq' or 'ineq', got '" + kind + "'")
        var A = _opt_admit(py_item(c, PythonObject("A")), "<f4", "constraint A", where, context)
        var rows = 1 if len(A.shape) == 1 else A.shape[0]
        if (len(A.shape) != 1 and len(A.shape) != 2) or A.shape[len(A.shape) - 1] != n:
            raise Error("ValueError: " + where + ": constraint A must have shape (k, " + String(n) + ") or ("
                        + String(n) + ",)")
        # lane verify-fix (2026-12-04): b may be a scalar (a Python or NumPy number, or a 0-d array) for a one-row A,
        # as this docstring and scipy's dict convention state; `_opt_admit` takes ranks 1 to 3 only, so a scalar b
        # was refused ("constraint b must have 1 to 3 dimensions, got 0": lane fn-optimize-minimize-slsqp)
        var bsrc = py_item(c, PythonObject("b"))
        var b_ndim = family_raw_get_or(bsrc, "ndim", PythonObject(None))
        var b_scalar = py_type(bsrc) is bt.float or py_type(bsrc) is bt.int
        if b_ndim is not None and not b_scalar:
            b_scalar = Int(py=b_ndim) == 0
        var bvals = List[Float32]()
        if b_scalar:
            if rows != 1:
                raise Error("ValueError: " + where + ": constraint b must have " + String(rows) + " entries")
            bvals.append(Float32(_opt_real(bsrc, "constraint b", where, context)))
        else:
            var bv = _opt_admit(bsrc, "<f4", "constraint b", where, context)
            var bcount = 1
            for t in range(len(bv.shape)):  # admission: the axes of b
                bcount *= bv.shape[t]
            if bcount != rows:
                raise Error("ValueError: " + where + ": constraint b must have " + String(rows) + " entries")
            var bvp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=bv.addr)
            for r in range(rows):  # admission: one constraint's right-hand sides
                bvals.append(bvp[r])
            _ = bv^
        var ap = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=A.addr)
        for r in range(rows):  # admission: copy one constraint's rows into the block
            for j in range(n):  # admission: one row's coefficients
                if kind == "eq":
                    eq.append(ap[r * n + j])
                else:
                    ineq.append(ap[r * n + j])
            if kind == "eq":
                eq.append(bvals[r])
                meq += 1
            else:
                ineq.append(bvals[r])
                mineq += 1
        _ = A^
    var block = eq^
    block.extend(ineq^)
    var lb = List[Float32](length=n, fill=Float32(-1.0e30))
    var ub = List[Float32](length=n, fill=Float32(1.0e30))
    if bounds is not None:
        if len(bounds) != n:
            raise Error("ValueError: " + where + ": bounds must hold " + String(n) + " (lo, hi) pairs")
        var j = 0
        for pair in bounds:  # admission: over the variables' bounds
            if len(pair) != 2:
                raise Error("ValueError: " + where + ": each bound must be a (lo, hi) pair")
            if pair[0] is not None:
                lb[j] = Float32(_opt_real(pair[0], "bounds lo", where, context))
            if pair[1] is not None:
                ub[j] = Float32(_opt_real(pair[1], "bounds hi", where, context))
            if lb[j] > ub[j]:
                raise Error("ValueError: " + where + ": a bound's lo is above its hi")
            j += 1
    block.extend(lb^)
    block.extend(ub^)
    return (block^, meq, mineq)


def _min_status(code: Int, lbfgs: Bool) -> Int:
    """scipy's status: 0 success; L-BFGS-B 1 for its iteration limit and 2 for an abnormal line search;
    Nelder-Mead 1 for its evaluation limit and 2 for its iteration limit."""
    if code == MIN_SUCCESS:
        return 0
    if lbfgs:
        return 2 if code == MIN_LINE_SEARCH else 1
    return 1 if code == MIN_MAXFEV else 2


def _opt_minimize(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: result, fun, x0, args, method, jac, bounds, tol, options, constraints, numeric_mode, device."""
    var where = _where("minimize")
    var kind = _min_objective(args[1], where)
    var method = _opt_str(args[4], "method", where)
    # lane nf-leftovers-2: SLSQP, the constrained method (optimize/slsqp_body.mojo); it reads the gradient as L-BFGS-B
    var slsqp = method == "SLSQP" or method == "slsqp"
    var lbfgs = method == "L-BFGS-B" or method == "l-bfgs-b" or slsqp
    if not lbfgs and method != "Nelder-Mead" and method != "nelder-mead":
        raise Error("ValueError: " + where + ": method " + family_repr(args[4]) + " is not available: use "
                    + "'L-BFGS-B', 'Nelder-Mead' or 'SLSQP'")
    var jac = args[5]
    if jac is not None:
        var b = native_loaded_module("builtins")
        if py_type(jac) is not b.bool or not Bool(py=jac) or not lbfgs:
            raise Error("TypeError: " + where + ": jac must be None or True (L-BFGS-B, SLSQP): the objectives' "
                        + "analytic gradients are used; a Python function is never called during the solve")
    # lane verify-fix (2026-12-04): `constraints` sits before numeric_mode and device, which `_provider` reads as the
    # last two items; it was appended after them (nf-leftovers-2), so every minimize read `device` as the
    # constraints' () and refused ("device must be 'gpu', 'cpu' or None, got ()")
    var cons = args[9]
    if not slsqp and args[6] is not None:
        raise Error("NotImplementedError: " + where + ": bounds are available with method='SLSQP'; without them "
                    + "L-BFGS-B is L-BFGS")
    if not slsqp and cons is not None and len(cons) > 0:
        raise Error("ValueError: " + where + ": constraints need method='SLSQP'")
    var batch = OptBatch()
    var x0 = _opt_admit(args[2], "<f4", "x0", where, context)
    var bx = _batched(x0.shape, 1, batch, "x0", where)
    var n = _tail(x0.shape, 0, bx)
    # the objective's data: () for rosenbrock, (A, b) for quadratic and least_squares, (X, y[, alpha]) for logistic
    var data = args[3]
    var bt = native_loaded_module("builtins")
    if py_type(data) is not bt.tuple:
        raise Error("TypeError: " + where + ": args must be a tuple, got " + family_type_name(data))
    var k = len(data)
    var want = 0 if (kind == OBJ_ROSENBROCK or kind == OBJ_USER) else 2
    var alpha = Float64(0)
    if kind == OBJ_LOGISTIC and k == 3:
        alpha = _opt_real(data[2], "args[2] (alpha)", where, context)
        _nonneg(alpha, "args[2] (alpha)", where)
        k = 2
    if k != want:
        raise Error("ValueError: " + where + ": the objective takes " + String(want) + " data arrays in args, got "
                    + String(len(data)))
    if kind == OBJ_ROSENBROCK and n < 2:
        raise Error("ValueError: " + where + ": rosenbrock needs at least 2 variables")
    var A = _opt_admit_or_stub(data[0] if want == 2 else PythonObject(None), "<f4", "args[0]", where, context)
    var rhs = _opt_admit_or_stub(data[1] if want == 2 else PythonObject(None), "<f4", "args[1]", where, context)
    var m = 0
    var bA = False
    var bb = False
    if kind == OBJ_USER:  # lane nf-usermodels: A is the program's plan (shared by every start), m its scratch words
        A = optimize_usermodel_buf(args[1], n, where, context)
        m = optimize_usermodel_scratch(A.addr)
    if want == 2:
        bA = _batched(A.shape, 2, batch, "args[0]", where)
        bb = _batched(rhs.shape, 1, batch, "args[1]", where)
        var rows = _tail(A.shape, 0, bA)
        _check_dim(_tail(A.shape, 1, bA), n, "args[0]'s columns", where)
        _check_dim(_tail(rhs.shape, 0, bb), rows if kind != OBJ_QUADRATIC else n, "args[1]", where)
        if kind == OBJ_QUADRATIC:
            _check_dim(rows, n, "args[0]'s rows", where)
        else:
            m = rows
    var opts = _min_options(args[8], lbfgs, n, args[7], where, context)
    if slsqp:
        # scipy's SLSQP defaults where the caller set none: maxiter 100, ftol (its acc) 1e-6
        var given = args[8]
        if given is None or not py_contains(given, PythonObject("maxiter")):
            opts.maxiter = 100
        if args[7] is None and (given is None or not py_contains(given, PythonObject("ftol"))):
            opts.ftol = 1.0e-6
    var sqp_block = List[Float32](length=1, fill=Float32(0))  # one word, never read, without SLSQP
    var sqp_meq = 0
    var sqp_mineq = 0
    if slsqp:
        var made = _sqp_block(cons, args[6], n, where, context)
        sqp_block = made[0].copy()
        sqp_meq = made[1]
        sqp_mineq = made[2]
    var is_batch = batch.size >= 0
    var B = batch.size if is_batch else 1
    if B < 1:
        raise Error("ValueError: " + where + ": the batch is empty")
    var a_words = n * n if kind == OBJ_QUADRATIC else m * n
    var b_words = n if kind == OBJ_QUADRATIC else m
    var ints = List[Int]()
    ints.append(n)
    ints.append(m)
    ints.append(B)
    ints.append(MIN_SLSQP if slsqp else (MIN_LBFGS if lbfgs else MIN_NELDER_MEAD))
    ints.append(kind)
    ints.append(opts.maxiter)
    ints.append(opts.maxfev)
    ints.append(opts.maxcor)
    ints.append(opts.maxls)
    ints.append(n if bx else 0)
    ints.append(a_words if bA else 0)
    ints.append(b_words if bb else 0)
    ints.append(sqp_meq)  # lane nf-leftovers-2: MW_MEQ
    ints.append(sqp_mineq)  # MW_MINEQ
    var floats = List[Float64]()
    floats.append(opts.gtol)
    floats.append(opts.ftol)
    floats.append(opts.xatol)
    floats.append(opts.fatol)
    floats.append(alpha)
    var x = admitted_unfilled(_out_shape(is_batch, B, n), "<f4", context)
    var g = admitted_unfilled(_out_shape(is_batch, B, n), "<f4", context)
    var info = admitted_unfilled([B, MI_LEN], "<f4", context)
    var provider = _provider(args, where, context)
    _run(provider, OPT_OP_MINIMIZE, [x0.addr, A.addr, rhs.addr, x.addr, g.addr, info.addr,
                                      Int(sqp_block.unsafe_ptr())], ints, floats)
    _ = len(sqp_block)  # lane nf-leftovers-2: the constraint block, read by the native call above
    # PACK: scipy's OptimizeResult
    var result = args[0]
    py_setitem(result, PythonObject("x"), x.keep)
    if lbfgs:
        py_setitem(result, PythonObject("jac"), g.keep)
    if not is_batch:
        var code = Int(_f32_at(info.addr, MI_STATUS))
        var st = _sqp_status(code) if slsqp else _min_status(code, lbfgs)
        py_setitem(result, PythonObject("fun"), PythonObject(Float64(_f32_at(info.addr, MI_FUN))))
        py_setitem(result, PythonObject("status"), PythonObject(st))
        py_setitem(result, PythonObject("success"), PythonObject(st == 0))
        py_setitem(result, PythonObject("message"), PythonObject(_sqp_message(code) if slsqp else _min_message(code, lbfgs)))
        py_setitem(result, PythonObject("nit"), PythonObject(Int(_f32_at(info.addr, MI_ITER))))
        py_setitem(result, PythonObject("nfev"), PythonObject(Int(_f32_at(info.addr, MI_NFEV))))
    else:
        var funs = admitted_unfilled([B], "<f4", context)
        var codes = admitted_unfilled([B], "<i4", context)
        var nits = admitted_unfilled([B], "<i4", context)
        var nfevs = admitted_unfilled([B], "<i4", context)
        var oks = Python.list()
        var texts = Python.list()
        var fp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=funs.addr)
        var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes.addr)
        var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=nits.addr)
        var ep = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=nfevs.addr)
        for t in range(B):  # driver-loop: over the problems of the batch (PACK of the info rows)
            var row = t * MI_LEN
            var code = Int(_f32_at(info.addr, row + MI_STATUS))
            var st = _sqp_status(code) if slsqp else _min_status(code, lbfgs)
            fp[t] = _f32_at(info.addr, row + MI_FUN)
            cp[t] = Int32(st)
            ip[t] = Int32(Int(_f32_at(info.addr, row + MI_ITER)))
            ep[t] = Int32(Int(_f32_at(info.addr, row + MI_NFEV)))
            _ = py_call(oks.append, PythonObject(st == 0))
            _ = py_call(texts.append, PythonObject(_sqp_message(code) if slsqp else _min_message(code, lbfgs)))
        py_setitem(result, PythonObject("fun"), funs.keep)
        py_setitem(result, PythonObject("status"), codes.keep)
        py_setitem(result, PythonObject("success"), oks)
        py_setitem(result, PythonObject("message"), texts)
        py_setitem(result, PythonObject("nit"), nits.keep)
        py_setitem(result, PythonObject("nfev"), nfevs.keep)
    _mirror_answers(result)
    _ = x0^
    _ = A^
    _ = rhs^
    _ = info^
    return result


# ---------------------------------------------------------------------------------------------------- dispatch


def x_optimize_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`operation` is an `OPT_DOOR_*` code; `args` the public function's arguments in its signature's order, after
    the result object in slot 0, its last two items `numeric_mode` and `device`."""
    classical_connect_numpy(context)
    if operation == OPT_DOOR_QP:
        return _opt_qp(args, context)
    if operation == OPT_DOOR_LINPROG:
        return _opt_linprog(args, context)
    if operation == OPT_DOOR_MINIMIZE:
        return _opt_minimize(args, context)
    raise Error("RuntimeError: mojolearn.optimize: unknown operation " + String(operation))


def _python_error(error: Error) -> PyObjectPtr:
    """The Python exception of a refusal: its class from the message's prefix (bindings/x_image_door.mojo's
    mapping), ValueError when it names none."""
    var message = String(error)
    if message.startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if message.startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if message.startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if message.startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"),
                                      ExceptionType("PyExc_NotImplementedError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def x_optimize_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_optimize_call(op, args, context)`: the public functions' one native call."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        if len(call) != 3:
            raise Error("TypeError: x_optimize_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_optimize_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        return _python_error(error)
