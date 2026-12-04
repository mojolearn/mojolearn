# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE DOOR OF python/mojolearn/portfolio.py (lane nf-portfolio-rsf, 2026-12-01): min_variance, mean_variance,
# max_sharpe and risk_parity, ONE native call each: `x_portfolio_call(op, args, context)`, compiled into both
# portfolio bindings (`_mojolearn_x_portfolio`, `_mojolearn_x_portfolio_host`). portfolio.py connects the entry once,
# at import, and passes an operation code (`PF_DOOR_*` below, literals there). The codes belong to this door alone.
#
# UNPACK / RUN / PACK. Each function admits its Python arguments (every array through the one admission path, the
# optimize door's `_opt_admit` over bindings/admitted_input_unpack.mojo, as C-order float32 words; every setting
# through exact scalar admission), makes the refusals, works out the batch, the shapes and the strides, and hands them
# to the binding's typed table "mojolearn.portfolio.v1" (portfolio/words.mojo) with the GIL released (RUN holds no
# Python object). The results are new `mojolearn.Array`s the kernels fill in full, set on the result object the call
# passed in slot 0 (PACK). No Python callback, no Python arithmetic on data. A scalar bound or an absent risk budget
# becomes one n-word block shared by the batch (stride 0), filled here word by word (admission, not arithmetic).
#
# THE BATCH. Every array argument has its single-portfolio rank (mu, a bound, a risk budget: 1; cov: 2; target: 0)
# or one more, a leading batch axis; every batched argument must have the same leading length B, and an unbatched one
# is shared by all B portfolios. With no batched argument the call is one portfolio and the results carry no batch
# axis.
#
# Reference semantics (PyPortfolioOpt's EfficientFrontier for the three quadratic programs: min_volatility,
# max_quadratic_utility / efficient_return, max_sharpe, with `weight_bounds`, `risk_aversion`, `target_return`,
# `risk_free_rate`; riskParityPortfolio's vanilla risk budgeting for risk_parity). Results: weights,
# risk_contributions, expected_return, variance, volatility, sharpe_ratio, status, status_val, iterations. Every
# result is float32 (the references compute in float64): FIXED.
# Defines read here: none.
from std.python import Python, PythonObject
from bindings.py_c_entry import c_entry_args
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_get, py_type, py_call, py_setattr
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_is_array
from bindings.admitted_input_unpack import AdmittedBuf, admitted_unfilled
from bindings.native_loaded_module_door import native_loaded_module
from bindings.family_common_unpack import family_type_name
from bindings.linalg_keys_unpack import linalg_keys
from bindings.optimize_door import (
    _opt_int, _opt_real, _opt_admit, OptBatch, _batched, _tail, _check_dim, _out_shape, _inf32,
    _is_pair_seq, _python_error, _positive,
)
from core.function_device import function_device_default
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from portfolio.words import (
    PF_OPERATIONS, PF_OP_QP, PF_OP_RISK_PARITY, PORTFOLIO_NATIVE_ABI_NAME, PM_MIN_VARIANCE, PM_MEAN_VARIANCE,
    PM_MAX_SHARPE, PI_RETURN, PI_VARIANCE, PI_VOLATILITY, PI_SHARPE, PI_LEN,
)
from portfolio.door_run import (
    pf_check_eps, pf_check_iters, pf_check_tolerances, pf_needs_mu, pf_vec_stride, pf_cov_stride, pf_f32, pf_fill,
    pf_target_batch, pf_batch_count, pf_check_words, pf_qp_ints, pf_qp_floats, pf_rp_ints, pf_rp_floats,
    pf_status_text, pf_info_code, pf_info_iters, pf_info_word, pf_info_columns,
)

# The operation codes python/mojolearn/portfolio.py passes (literals there, in this order).
comptime PF_DOOR_MIN_VARIANCE = 1
comptime PF_DOOR_MEAN_VARIANCE = 2
comptime PF_DOOR_MAX_SHARPE = 3
comptime PF_DOOR_RISK_PARITY = 4

#: The portfolio binding (bindings/portfolio_binding_door.mojo, renamed _mojolearn_x_portfolio.mojo at registration).
comptime PF_BINDING = "_mojolearn_x_portfolio"
#: The 32-bit plan-word cap and the iteration cap: portfolio/door_run.mojo PF_MAX_WORD, PF_MAX_ITER.


def _where(name: String) -> String:
    return "mojolearn.portfolio." + name


def _provider(args: PythonObject, where: String, context: PythonObject) raises -> PythonObject:
    """The table of the binding this call runs on: the last argument is `device`, the one before it
    `numeric_mode` (read once, after every refusal of the call's own arguments)."""
    var last = len(args) - 1
    var b = native_loaded_module("builtins")
    var device = function_device_default()
    if args[last] is not None:
        device = function_device_admit(args[last], where, True, True, context, b)
    var binding = estimator_binding_device(device, args[last - 1], PF_BINDING, context, True)
    return neural_descriptor_connect_once(binding, "portfolio_native_api_v1", PORTFOLIO_NATIVE_ABI_NAME,
                                          PF_OPERATIONS)


def _run(provider: PythonObject, op: Int, addresses: List[Int], ints: List[Int], floats: List[Float64]) raises:
    """One operation of the table with the GIL released; the kernel's own refusal propagates unchanged."""
    _ = neural_descriptor_execute(provider, op, addresses, ints, floats)


def _array_like(v: PythonObject, context: PythonObject) raises -> Bool:
    """A mojolearn Array, a NumPy array, a list or a tuple (an array argument); anything else is a scalar."""
    var nk = linalg_keys()
    return classical_is_array(v, context) or py_type(v) is py_get(context, nk[].k_ndarray) or _is_pair_seq(v)


struct PfVec(Movable):
    """An n-word input of the call (a bound, a risk budget) and its stride: an admitted array, or one block the door
    filled (a scalar or an absent argument, shared by the batch)."""
    var buf: AdmittedBuf
    var stride: Int

    def __init__(out self, var buf: AdmittedBuf, stride: Int):
        self.buf = buf^
        self.stride = stride


def _filled(n: Int, value: Float32, context: PythonObject) raises -> PfVec:
    var buf = admitted_unfilled([n], "<f4", context)
    pf_fill(buf.addr, n, value)  # RUN: one shared word for each asset
    return PfVec(buf^, 0)


def _pf_vec(v: PythonObject, n: Int, absent: Float32, mut batch: OptBatch, what: String, where: String,
            context: PythonObject) raises -> PfVec:
    """An n-vector argument: None is `absent` for every asset, a real number is that number for every asset, an
    array is (n,) (shared) or (B, n)."""
    if v is None:
        return _filled(n, absent, context)
    if not _array_like(v, context):
        return _filled(n, pf_f32(_opt_real(v, what, where, context)), context)
    var a = _opt_admit(v, "<f4", what, where, context)
    var bt = _batched(a.shape, 1, batch, what, where)
    _check_dim(_tail(a.shape, 0, bt), n, what, where)
    return PfVec(a^, pf_vec_stride(n, bt))


struct PfCore(Movable):
    """The covariance and the expected returns of a call, admitted, with the batch they name."""
    var cov: AdmittedBuf
    var mu: AdmittedBuf
    var has_mu: Bool
    var n: Int
    var scov: Int
    var smu: Int

    def __init__(out self, var cov: AdmittedBuf, var mu: AdmittedBuf, has_mu: Bool, n: Int, scov: Int, smu: Int):
        self.cov = cov^
        self.mu = mu^
        self.has_mu = has_mu
        self.n = n
        self.scov = scov
        self.smu = smu


def _pf_core(cov_v: PythonObject, mu_v: PythonObject, need_mu: Bool, mut batch: OptBatch, where: String,
             context: PythonObject) raises -> PfCore:
    """cov (n, n) or (B, n, n); mu (n,) or (B, n), required when `need_mu`."""
    if cov_v is None:
        raise Error("TypeError: " + where + ": cov is required")
    if need_mu and mu_v is None:
        raise Error("TypeError: " + where + ": mu (the expected returns) is required")
    var cov = _opt_admit(cov_v, "<f4", "cov", where, context)
    var bc = _batched(cov.shape, 2, batch, "cov", where)
    var n = _tail(cov.shape, 0, bc)
    _check_dim(_tail(cov.shape, 1, bc), n, "cov's columns", where)
    var has_mu = mu_v is not None
    var smu = 0
    var mu: AdmittedBuf
    if has_mu:
        mu = _opt_admit(mu_v, "<f4", "mu", where, context)
        var bm = _batched(mu.shape, 1, batch, "mu", where)
        _check_dim(_tail(mu.shape, 0, bm), n, "mu", where)
        smu = pf_vec_stride(n, bm)
    else:
        mu = admitted_unfilled([1], "<f4", context)
    return PfCore(cov^, mu^, has_mu, n, pf_cov_stride(n, bc), smu)


def _eps(v: PythonObject, what: String, where: String, context: PythonObject) raises -> Float64:
    return pf_check_eps(_opt_real(v, what, where, context), what, where)


def _iters(v: PythonObject, where: String, context: PythonObject) raises -> Int:
    return pf_check_iters(_opt_int(v, "max_iter", where, context), where)


def _pack(result: PythonObject, w: AdmittedBuf, rc: AdmittedBuf, info: AdmittedBuf, is_batch: Bool, B: Int,
          context: PythonObject) raises -> PythonObject:
    """PACK: the weights, the risk shares and the info rows on the result object."""
    py_setattr(result, "weights", w.keep)
    py_setattr(result, "risk_contributions", rc.keep)
    if not is_batch:
        var code = pf_info_code(info.addr, 0)
        py_setattr(result, "status", PythonObject(pf_status_text(code)))
        py_setattr(result, "status_val", PythonObject(code))
        py_setattr(result, "iterations", PythonObject(pf_info_iters(info.addr, 0)))
        py_setattr(result, "expected_return", PythonObject(Float64(pf_info_word(info.addr, 0, PI_RETURN))))
        py_setattr(result, "variance", PythonObject(Float64(pf_info_word(info.addr, 0, PI_VARIANCE))))
        py_setattr(result, "volatility", PythonObject(Float64(pf_info_word(info.addr, 0, PI_VOLATILITY))))
        py_setattr(result, "sharpe_ratio", PythonObject(Float64(pf_info_word(info.addr, 0, PI_SHARPE))))
        return result
    var texts = Python.list()
    var codes = admitted_unfilled([B], "<i4", context)
    var iters = admitted_unfilled([B], "<i4", context)
    var rets = admitted_unfilled([B], "<f4", context)
    var vrs = admitted_unfilled([B], "<f4", context)
    var vols = admitted_unfilled([B], "<f4", context)
    var shs = admitted_unfilled([B], "<f4", context)
    # RUN: the info rows as columns; PACK wraps them and lists the status words
    pf_info_columns(info.addr, B, codes.addr, iters.addr, rets.addr, vrs.addr, vols.addr, shs.addr)
    for t in range(B):  # driver-loop: over the portfolios of the batch (the status words as Python strings)
        _ = py_call(texts.append, PythonObject(pf_status_text(pf_info_code(info.addr, t))))
    py_setattr(result, "status", texts)
    py_setattr(result, "status_val", codes.keep)
    py_setattr(result, "iterations", iters.keep)
    py_setattr(result, "expected_return", rets.keep)
    py_setattr(result, "variance", vrs.keep)
    py_setattr(result, "volatility", vols.keep)
    py_setattr(result, "sharpe_ratio", shs.keep)
    return result


# ---------------------------------------------------------------------------------------------------- qp methods


struct QpSlots(ImplicitlyCopyable, Movable):
    """Where each argument of a quadratic-program method sits in its `args` (-1: the method has none)."""
    var cov: Int
    var mu: Int
    var aversion: Int
    var target: Int
    var bounds: Int
    var budget: Int
    var rf: Int
    var eps_abs: Int

    def __init__(out self, cov: Int, mu: Int, aversion: Int, target: Int, bounds: Int, budget: Int, rf: Int,
                 eps_abs: Int):
        self.cov = cov
        self.mu = mu
        self.aversion = aversion
        self.target = target
        self.bounds = bounds
        self.budget = budget
        self.rf = rf
        self.eps_abs = eps_abs


def _pf_qp(args: PythonObject, context: PythonObject, method: Int, name: String, s: QpSlots) raises -> PythonObject:
    """min_variance (result, cov, mu, weight_bounds, budget, risk_free_rate, eps_abs, eps_rel, max_iter, ...),
    mean_variance (result, mu, cov, risk_aversion, target_return, weight_bounds, budget, risk_free_rate, eps_abs,
    eps_rel, max_iter, ...), max_sharpe (result, mu, cov, risk_free_rate, weight_bounds, budget, eps_abs, eps_rel,
    max_iter, ...); each ends with numeric_mode, device. eps_rel and max_iter follow eps_abs."""
    var where = _where(name)
    # the settings first, then the data
    var budget = _opt_real(args[s.budget], "budget", where, context)
    var rf = _opt_real(args[s.rf], "risk_free_rate", where, context)
    var eps_abs = _eps(args[s.eps_abs], "eps_abs", where, context)
    var eps_rel = _eps(args[s.eps_abs + 1], "eps_rel", where, context)
    var max_iter = _iters(args[s.eps_abs + 2], where, context)
    pf_check_tolerances(eps_abs, eps_rel, where)
    var aversion = Float64(1)
    if s.aversion >= 0:
        aversion = _opt_real(args[s.aversion], "risk_aversion", where, context)
        _positive(aversion, "risk_aversion", where)
    if method == PM_MAX_SHARPE:
        _positive(budget, "budget", where)
    var bounds = args[s.bounds]
    if not _is_pair_seq(bounds) or len(bounds) != 2:
        raise Error("TypeError: " + where + ": weight_bounds must be a (lower, upper) pair, got "
                    + family_type_name(bounds))
    var batch = OptBatch()
    var core = _pf_core(args[s.cov], args[s.mu] if s.mu >= 0 else PythonObject(None),
                        pf_needs_mu(method), batch, where, context)
    var n = core.n
    var lo = _pf_vec(bounds[0], n, -_inf32(), batch, "weight_bounds[0]", where, context)
    var hi = _pf_vec(bounds[1], n, _inf32(), batch, "weight_bounds[1]", where, context)
    var has_t = s.target >= 0 and args[s.target] is not None
    var stgt = 0
    var tgt: AdmittedBuf
    if has_t:
        var tv = args[s.target]
        if _array_like(tv, context):
            tgt = _opt_admit(tv, "<f4", "target_return", where, context)
            batch.size = pf_target_batch(tgt.shape, batch.size, where)
            stgt = 1
        else:
            tgt = admitted_unfilled([1], "<f4", context)
            pf_fill(tgt.addr, 1, pf_f32(_opt_real(tv, "target_return", where, context)))
    else:
        tgt = admitted_unfilled([1], "<f4", context)
    var is_batch = batch.size >= 0
    var B = pf_batch_count(batch.size, where)
    pf_check_words(B, n, core.scov, where)
    var ints = pf_qp_ints(n, B, method, core.has_mu, has_t, core.smu, core.scov, lo.stride, hi.stride, stgt,
                          max_iter)
    var floats = pf_qp_floats(budget, aversion, rf, eps_abs, eps_rel)
    var w = admitted_unfilled(_out_shape(is_batch, B, n), "<f4", context)
    var rc = admitted_unfilled(_out_shape(is_batch, B, n), "<f4", context)
    var info = admitted_unfilled([B, PI_LEN], "<f4", context)
    var provider = _provider(args, where, context)
    _run(provider, PF_OP_QP, [core.mu.addr, core.cov.addr, lo.buf.addr, hi.buf.addr, tgt.addr, w.addr, rc.addr,
                              info.addr], ints, floats)
    var result = _pack(args[0], w, rc, info, is_batch, B, context)
    _ = core^
    _ = lo^
    _ = hi^
    _ = tgt^
    _ = info^
    return result


# ---------------------------------------------------------------------------------------------------- risk parity


def _pf_rp(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: result, cov, risk_budget, mu, risk_free_rate, tol, max_iter, numeric_mode, device."""
    var where = _where("risk_parity")
    var rf = _opt_real(args[4], "risk_free_rate", where, context)
    var tol = _eps(args[5], "tol", where, context)
    var max_iter = _iters(args[6], where, context)
    var batch = OptBatch()
    var core = _pf_core(args[1], args[3], False, batch, where, context)
    var n = core.n
    # None: equal budgets (any positive constant: the body normalizes them to sum 1)
    var bud = _pf_vec(args[2], n, Float32(1), batch, "risk_budget", where, context)
    var is_batch = batch.size >= 0
    var B = pf_batch_count(batch.size, where)
    pf_check_words(B, n, core.scov, where)
    var ints = pf_rp_ints(n, B, core.has_mu, core.scov, core.smu, bud.stride, max_iter)
    var floats = pf_rp_floats(tol, rf)
    var w = admitted_unfilled(_out_shape(is_batch, B, n), "<f4", context)
    var rc = admitted_unfilled(_out_shape(is_batch, B, n), "<f4", context)
    var info = admitted_unfilled([B, PI_LEN], "<f4", context)
    var provider = _provider(args, where, context)
    _run(provider, PF_OP_RISK_PARITY, [core.cov.addr, core.mu.addr, bud.buf.addr, w.addr, rc.addr, info.addr], ints,
         floats)
    var result = _pack(args[0], w, rc, info, is_batch, B, context)
    _ = core^
    _ = bud^
    _ = info^
    return result


# ---------------------------------------------------------------------------------------------------- dispatch


def x_portfolio_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`operation` is a `PF_DOOR_*` code; `args` the public function's arguments in its signature's order, after
    the result object in slot 0, its last two items `numeric_mode` and `device`."""
    classical_connect_numpy(context)
    if operation == PF_DOOR_MIN_VARIANCE:
        return _pf_qp(args, context, PM_MIN_VARIANCE, "min_variance", QpSlots(1, 2, -1, -1, 3, 4, 5, 6))
    if operation == PF_DOOR_MEAN_VARIANCE:
        return _pf_qp(args, context, PM_MEAN_VARIANCE, "mean_variance", QpSlots(2, 1, 3, 4, 5, 6, 7, 8))
    if operation == PF_DOOR_MAX_SHARPE:
        return _pf_qp(args, context, PM_MAX_SHARPE, "max_sharpe", QpSlots(2, 1, -1, -1, 4, 5, 3, 6))
    if operation == PF_DOOR_RISK_PARITY:
        return _pf_rp(args, context)
    raise Error("RuntimeError: mojolearn.portfolio: unknown operation " + String(operation))


def x_portfolio_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_portfolio_call(op, args, context)`: the public functions' one native call."""
    try:
        var call = c_entry_args(args_ptr, 3, "TypeError: x_portfolio_call takes (op, args, context)")
        var op = Int(py=call[0])
        var result = x_portfolio_operation(op, call[1], call[2])
        return result.steal_data()
    except error:
        return _python_error(error)
