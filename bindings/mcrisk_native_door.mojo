# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.mcrisk` (lane nf-montecarlo, 2026-12-01), reached from the family's entry `x_mcrisk_call`
(bindings/mcrisk_family_door.mojo, `_mojolearn_mcrisk_host`; operation words bindings/mcrisk_opnames.mojo).

UNPACK: every argument admitted and refused by name here (shapes, names, ranges, the broadcast of scalar inputs,
the option flags read into +1 / -1 words, the `random_state` split into its two 32-bit words), the binding chosen once
from `numeric_mode` and `device` (`estimator_binding_device`). RUN: mcrisk/api.mojo `McDriver` on the binding's
`mcrisk_native_api_v1` table, the GIL released (the launches on a GPU image, every host core on the CPU image).
PACK: the result arrays, a Python float for an all-scalar call, or a SimpleNamespace of named results."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.family_int_float_pack import family_index
from bindings.native_loaded_module_door import NativeModules, native_loaded_module
from bindings.py_balanced import py_call, py_type
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed, admitted_zeros
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.mcrisk_opnames import (
    MCRISK_OPN_BS, MCRISK_OPN_IV, MCRISK_OPN_SDE, MCRISK_OPN_PRICE, MCRISK_OPN_AMERICAN, MCRISK_OPN_VAR,
    MCRISK_OPN_MCVAR, MCRISK_OPN_STRESS, MCRISK_OPN_COPULA,
)
from bindings.estimator_binding_pyapi_door import estimator_binding_device
from bindings.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice, function_device_default
from bindings.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from mcrisk.api import MC_ABI, MC_COUNT, McDriver
from mcrisk.bs import BS_WHAT_MAX
from mcrisk.risk import mc_tail_count
from mcrisk.mcrisk_run import (
    McBroadcast, MCRISK_RISK_VAR, MCRISK_RISK_ES, MCRISK_FIT_THETA, MCRISK_FIT_CORR,
    mcrisk_flag_word, mcrisk_check_flag_count, mcrisk_check_finite_pos, mcrisk_check_all_finite, mcrisk_check_paths,
    mcrisk_check_paths_min, mcrisk_check_steps, mcrisk_check_mode, mcrisk_bs_check_what, mcrisk_iv_check_tol,
    mcrisk_iv_check_maxiter, mcrisk_sde_where, mcrisk_sde_method, mcrisk_sde_check, mcrisk_sde_shape,
    mcrisk_check_option, mcrisk_price_where, mcrisk_price_kind, mcrisk_barrier_kind, mcrisk_american_check_steps,
    mcrisk_var_where, mcrisk_var_check_rank, mcrisk_var_columns, mcrisk_risk_result, mcrisk_mcvar_check_weights,
    mcrisk_mcvar_check_mean, mcrisk_mcvar_check_cov, mcrisk_mcvar_check_scenarios, mcrisk_mcvar_dist,
    mcrisk_check_positive_definite, mcrisk_stress_check_positions, mcrisk_stress_check_scenarios,
    mcrisk_copula_elliptical, mcrisk_copula_where, mcrisk_copula_check_dims, mcrisk_copula_identity,
    mcrisk_copula_check_scalar_corr, mcrisk_copula_scalar_corr, mcrisk_copula_check_corr_shape,
    mcrisk_copula_corr_words, mcrisk_copula_df_word, mcrisk_copula_theta_word, mcrisk_copula_check_nobs,
    mcrisk_copula_rows, mcrisk_copula_out, mcrisk_copula_fit_result,
)

comptime _BINDING = "_mojolearn_mcrisk"


@fieldwise_init
struct McConnection(Movable):
    var provider: PythonObject
    var driver: McDriver


def _connection(numeric_mode: PythonObject, device_word: PythonObject, name: String, context: PythonObject,
                b: PythonObject) raises -> McConnection:
    """The binding of this call (its `numeric_mode` and `device`), its table connected once."""
    var device: FunctionDevice
    if device_word is None:
        device = function_device_default()
    else:
        device = function_device_admit(device_word, name, True, True, context, b)
    var binding = estimator_binding_device(device, numeric_mode, _BINDING, context, False)
    var factory = neural_descriptor_entry(binding, "mcrisk_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(MC_ABI), MC_COUNT)
    var driver = McDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    mcrisk_check_mode(driver.mode())
    return McConnection(provider, driver^)


# ---------------------------------------------------------------- UNPACK helpers
def _f32(source: PythonObject, name: String, context: PythonObject) raises -> AdmittedBuf:
    return admit_typed(source, "<f4", -1, name, context)


def _flags(flag: PythonObject, where: String, b: PythonObject, mut words: List[Float32]) raises -> List[Int]:
    """The option flags as +1 / -1 words; answers the flags' shape ([] for one str)."""
    if py_type(flag) is b.str:
        words.append(mcrisk_flag_word(String(py=flag), where))
        return List[Int]()
    var count = len(flag)
    mcrisk_check_flag_count(count, where)
    for i in range(count):  # small-loop(the caller's flags: UNPACK of a sequence of strings)
        var item = flag[i]
        words.append(mcrisk_flag_word(String(py=py_call(b.str, item)), where))
    return List[Int](length=1, fill=count)


def _float(v: PythonObject, b: PythonObject) raises -> Float64:
    return Float64(py=py_call(b.float, v))


def _int(v: PythonObject, b: PythonObject) raises -> Int:
    return Int(py=py_call(b.int, v))


def _seed(v: PythonObject, where: String, b: PythonObject) raises -> Int:
    """`random_state`: None (seed 0) or an int in [0, 2^64), as one 64-bit word (low 32 bits | high 32 bits << 32)."""
    if v is None:
        return 0
    if py_type(v) is b.bool:
        raise Error("TypeError: " + where + ": random_state must be None or a non-negative int")
    var exact = v
    if not (py_type(v) is b.int):
        # A NumPy integer seed (np.int64(7), np.uint64(2**64 - 1)), as scikit-learn's check_random_state takes any
        # numbers.Integral: turned into its exact int once by `operator.index` (lane tfix2-misc, the conformal
        # seed's sibling; lane audit-t2misc: as the exact int, so a np.uint64 above 2^63 gets the int's range and
        # words, not a 64-bit read's overflow); anything else is refused in the same words.
        try:
            exact = family_index(v)
        except:
            raise Error("TypeError: " + where + ": random_state must be None or a non-negative int")
    if Int(py=py_call(exact.bit_length)) > 64:
        raise Error("ValueError: " + where + ": random_state must be below 2**64")
    # the two 32-bit words through Python's exact integers (divmod: no dunder attribute, an int above 2^63 is fine)
    var two32 = PythonObject(4294967296)
    var lo_split = py_call(b.divmod, exact, two32)
    var hi_split = py_call(b.divmod, lo_split[0], two32)
    if Int(py=hi_split[0]) != 0:
        raise Error("ValueError: " + where + ": random_state must be a non-negative int")
    return Int(py=lo_split[1]) | (Int(py=hi_split[1]) << 32)


# ---------------------------------------------------------------- black_scholes and the Greeks
def _mc_bs(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: flag, S, K, t, r, sigma, q, what, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("black_scholes")
    var what = _int(args[7], b)
    mcrisk_bs_check_what(what, BS_WHAT_MAX, where)
    var cp = List[Float32]()
    var shape = McBroadcast()
    var scp = shape.add(_flags(args[0], where, b, cp), "flag", where)
    var s = _f32(args[1], "S", context)
    var ss = shape.add(s.shape, "S", where)
    var k = _f32(args[2], "K", context)
    var sk = shape.add(k.shape, "K", where)
    var t = _f32(args[3], "t", context)
    var st = shape.add(t.shape, "t", where)
    var r = _f32(args[4], "r", context)
    var sr = shape.add(r.shape, "r", where)
    var sig = _f32(args[5], "sigma", context)
    var ssig = shape.add(sig.shape, "sigma", where)
    var q = _f32(args[6], "q", context)
    var sq = shape.add(q.shape, "q", where)
    var n = shape.n
    var scalar = shape.scalar(len(cp))
    var dst = admitted_zeros(shape.out_shape(), "<f4", context)
    var connection = _connection(args[8], args[9], where, context, b)
    # RUN
    var a: Array[Int, 8] = [s.addr, k.addr, t.addr, r.addr, sig.addr, q.addr, Int(cp.unsafe_ptr()), dst.addr]
    var p: Array[Int, 9] = [n, what, ss, sk, st, sr, ssig, sq, scp]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.bs(a, p)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = k
        _ = q
        _ = r
        _ = s
        _ = t
        _ = sig
        _ = dst
        _ = connection
        raise released_error^
    _ = connection
    _ = s^
    _ = k^
    _ = t^
    _ = r^
    _ = sig^
    _ = q^
    _ = cp^
    # PACK
    mods.released()
    _ = failed
    if scalar:
        # THE LAST-USE RULE (lane tfix2-misc): load the word, then name `dst` (the Array's only owner); with
        # `dst.addr` as its last use the Array was released before the load (test_mcrisk_bs: 1.1e26).
        var word = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst.addr)[0])
        _ = dst^
        return PythonObject(word)
    return dst.keep


# ---------------------------------------------------------------- implied_volatility
def _mc_iv(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: price, S, K, t, r, flag, q, tol, maxiter, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("implied_volatility")
    var tol = _float(args[7], b)
    mcrisk_iv_check_tol(tol, where)
    var maxiter = _int(args[8], b)
    mcrisk_iv_check_maxiter(maxiter, where)
    var cp = List[Float32]()
    var shape = McBroadcast()
    var price = _f32(args[0], "price", context)
    var sp = shape.add(price.shape, "price", where)
    var s = _f32(args[1], "S", context)
    var ss = shape.add(s.shape, "S", where)
    var k = _f32(args[2], "K", context)
    var sk = shape.add(k.shape, "K", where)
    var t = _f32(args[3], "t", context)
    var st = shape.add(t.shape, "t", where)
    var r = _f32(args[4], "r", context)
    var sr = shape.add(r.shape, "r", where)
    var scp = shape.add(_flags(args[5], where, b, cp), "flag", where)
    var q = _f32(args[6], "q", context)
    var sq = shape.add(q.shape, "q", where)
    var n = shape.n
    var scalar = shape.scalar(len(cp))
    var dst = admitted_zeros(shape.out_shape(), "<f4", context)
    var status = List[Int32](length=n, fill=Int32(0))
    var connection = _connection(args[9], args[10], where, context, b)
    # RUN
    var a: Array[Int, 9] = [price.addr, s.addr, k.addr, t.addr, r.addr, q.addr, Int(cp.unsafe_ptr()), dst.addr,
                            Int(status.unsafe_ptr())]
    var p: Array[Int, 9] = [n, maxiter, sp, ss, sk, st, sr, sq, scp]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.iv(a, p, tol)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = price
        _ = mods
        _ = k
        _ = q
        _ = r
        _ = s
        _ = t
        _ = dst
        _ = connection
        raise released_error^
    _ = connection
    _ = price^
    _ = s^
    _ = k^
    _ = t^
    _ = r^
    _ = q^
    _ = cp^
    _ = status^
    # PACK: an option without a solution reads NaN (its status word says why; the public function documents NaN)
    mods.released()
    _ = failed
    if scalar:
        # THE LAST-USE RULE (lane tfix2-misc): load the word, then name `dst` (the Array's only owner); with
        # `dst.addr` as its last use the Array was released before the load (test_mcrisk_bs: 1.1e26).
        var word = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst.addr)[0])
        _ = dst^
        return PythonObject(word)
    return dst.keep


# ---------------------------------------------------------------- SDE paths
def _str(v: PythonObject, name: String, where: String, b: PythonObject) raises -> String:
    if py_type(v) is not b.str:
        raise Error("TypeError: " + where + ": " + name + " must be a string")
    return String(py=v)


def _paths_count(v: PythonObject, where: String, b: PythonObject, even: Bool) raises -> Int:
    return mcrisk_check_paths(_int(v, b), where, even)


def _steps_count(v: PythonObject, where: String, b: PythonObject) raises -> Int:
    return mcrisk_check_steps(_int(v, b), where)


def _mc_sde(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: model, method, x0, v0, mu, sigma, kappa, theta, xi, rho, T, n_steps, n_paths, random_state,
    numeric_mode, device (model 0 GBM, 1 OU, 2 Heston: mcrisk/paths.mojo SDE_*)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = _int(args[0], b)
    var where = mcrisk_sde_where(model)
    var method_name = _str(args[1], "method", where, b)
    var method = mcrisk_sde_method(model, method_name, where)
    var x0 = _float(args[2], b)
    var v0 = _float(args[3], b)
    var mu = _float(args[4], b)
    var sigma = _float(args[5], b)
    var kappa = _float(args[6], b)
    var theta = _float(args[7], b)
    var xi = _float(args[8], b)
    var rho = _float(args[9], b)
    var t = _float(args[10], b)
    mcrisk_sde_check(model, method, x0, v0, mu, sigma, kappa, theta, xi, rho, t, where)
    var n_steps = _steps_count(args[11], where, b)
    var n_paths = _paths_count(args[12], where, b, False)
    var seed = _seed(args[13], where, b)
    var dst = admitted_zeros(mcrisk_sde_shape(model, n_paths, n_steps), "<f4", context)
    var connection = _connection(args[14], args[15], where, context, b)
    # RUN
    var a: Array[Int, 1] = [dst.addr]
    var p: Array[Int, 6] = [model, method, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF]
    var f: Array[Float64, 9] = [x0, v0, mu, sigma, kappa, theta, xi, rho, t / Float64(n_steps)]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.sde(a, p, f)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = dst
        _ = connection
        raise released_error^
    _ = connection
    # PACK
    mods.released()
    _ = failed
    return dst.keep


# ---------------------------------------------------------------- Monte Carlo prices
def _price_result(ns: PythonObject, words: List[Float32], n_paths: Int) raises -> PythonObject:
    return py_call(ns, price=PythonObject(Float64(words[0])), stderr=PythonObject(Float64(words[1])),
                   n_paths=PythonObject(n_paths))


def _option_scalars(args: PythonObject, at: Int, where: String, b: PythonObject) raises -> List[Float64]:
    """cp, S, K, T, r, sigma, q from args[at .. at + 6] (flag first), each refused by name."""
    if py_type(args[at]) is not b.str:
        raise Error("TypeError: " + where + ": flag must be 'c' or 'p'")
    var cp = Float64(mcrisk_flag_word(String(py=args[at]), where))
    var s = _float(args[at + 1], b)
    var k = _float(args[at + 2], b)
    var t = _float(args[at + 3], b)
    var r = _float(args[at + 4], b)
    var sigma = _float(args[at + 5], b)
    var q = _float(args[at + 6], b)
    mcrisk_check_option(s, k, t, r, sigma, q, where)
    var words: List[Float64] = [cp, s, k, t, r, sigma, q]
    return words^


def _mc_price(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: kind, flag, S, K, T, r, sigma, q, barrier, barrier_type, rebate, n_steps, n_paths, antithetic,
    random_state, namespace, numeric_mode, device (kind: mcrisk/pricing.mojo PR_*)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var kind = _int(args[0], b)
    var where = mcrisk_price_where(kind)
    var o = _option_scalars(args, 1, where, b)
    # mc_asian passes its `average` in the barrier_type slot; it is read for kind 1 only
    var average = String("")
    if kind == 1:
        average = _str(args[9], "average", where, b)
    kind = mcrisk_price_kind(kind, average, where)
    var barrier = 0.0
    var rebate = 0.0
    var barrier_kind = 0
    if kind == 3:
        barrier = _float(args[8], b)
        mcrisk_check_finite_pos(barrier, "barrier", where, False)
        barrier_kind = mcrisk_barrier_kind(_str(args[9], "barrier_type", where, b), where)
        rebate = _float(args[10], b)
        mcrisk_check_finite_pos(rebate, "rebate", where, True)
    var n_steps = 1 if kind == 0 else _steps_count(args[11], where, b)
    var antithetic = Bool(py=py_call(b.bool, args[13]))
    var n_paths = _paths_count(args[12], where, b, antithetic)
    mcrisk_check_paths_min(n_paths, antithetic, where)
    var seed = _seed(args[14], where, b)
    var words = List[Float32](length=4, fill=Float32(0))
    var connection = _connection(args[16], args[17], where, context, b)
    # RUN
    var a: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var p: Array[Int, 7] = [kind, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
                            1 if antithetic else 0, barrier_kind]
    var f: Array[Float64, 9] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6], barrier, rebate]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.price(a, p, f)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = connection
        raise released_error^
    _ = connection
    # PACK
    mods.released()
    _ = failed
    return _price_result(args[15], words, n_paths)


def _mc_american(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: flag, S, K, T, r, sigma, q, n_steps, n_paths, antithetic, random_state, namespace, numeric_mode,
    device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("mc_american")
    var o = _option_scalars(args, 0, where, b)
    var n_steps = _steps_count(args[7], where, b)
    mcrisk_american_check_steps(n_steps, where)
    var antithetic = Bool(py=py_call(b.bool, args[9]))
    var n_paths = _paths_count(args[8], where, b, antithetic)
    mcrisk_check_paths_min(n_paths, antithetic, where)
    var seed = _seed(args[10], where, b)
    var words = List[Float32](length=4, fill=Float32(0))
    var connection = _connection(args[12], args[13], where, context, b)
    # RUN
    var a: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var p: Array[Int, 5] = [n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, 1 if antithetic else 0]
    var f: Array[Float64, 7] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6]]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.american(a, p, f)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = connection
        raise released_error^
    _ = connection
    # PACK
    mods.released()
    _ = failed
    return _price_result(args[11], words, n_paths)


# ---------------------------------------------------------------- value at risk, expected shortfall, stress
def _risk_result(which: Int, ns: PythonObject, var_v: PythonObject, es_v: PythonObject, k: Int) raises -> PythonObject:
    var result = mcrisk_risk_result(which)
    if result == MCRISK_RISK_VAR:
        return var_v
    if result == MCRISK_RISK_ES:
        return es_v
    return py_call(ns, value_at_risk=var_v, expected_shortfall=es_v, k=PythonObject(k))


def _mc_var(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: pnl, confidence, which (0 both, 1 VaR, 2 ES), namespace, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var which = _int(args[2], b)
    var where = mcrisk_var_where(which)
    var x = _f32(args[0], "pnl", context)
    var rank = len(x.shape)
    mcrisk_var_check_rank(rank, where)
    var n = x.shape[0]
    var m = mcrisk_var_columns(x.shape, where)
    mcrisk_check_all_finite(x.addr, n * m, "pnl", where)
    var k = mc_tail_count(n, _float(args[1], b), where)
    var out_shape = List[Int](length=1, fill=m)
    var var_buf = admitted_zeros(out_shape, "<f4", context)
    var es_buf = admitted_zeros(out_shape, "<f4", context)
    var connection = _connection(args[4], args[5], where, context, b)
    # RUN
    var a: Array[Int, 3] = [x.addr, var_buf.addr, es_buf.addr]
    var p: Array[Int, 3] = [n, m, k]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.value_at_risk(a, p)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = var_buf
        _ = mods
        _ = es_buf
        _ = x
        _ = connection
        raise released_error^
    _ = connection
    _ = x^
    # PACK: a 1-D pnl answers floats
    mods.released()
    _ = failed
    if rank == 1:
        # THE LAST-USE RULE (lane tfix2-misc): `var_buf.addr` must not be the buffers' last named use, or Mojo
        # releases each Array (its only owner) before the word is loaded and the float is a freed word
        # (test_mcrisk_risk: 7.47e20 for 3.0); both are named after the loads.
        var vw = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=var_buf.addr)[0]
        var ew = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=es_buf.addr)[0]
        _ = var_buf^
        _ = es_buf^
        return _risk_result(which, args[3], PythonObject(Float64(vw)), PythonObject(Float64(ew)), k)
    return _risk_result(which, args[3], var_buf.keep, es_buf.keep, k)


def _mc_mcvar(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: weights, mean, cov, confidence, n_scenarios, distribution, df, random_state, return_pnl, namespace,
    numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("monte_carlo_var")
    var w = _f32(args[0], "weights", context)
    var m = mcrisk_mcvar_check_weights(w.shape, where)
    var mu = _f32(args[1], "mean", context)
    mcrisk_mcvar_check_mean(mu.shape, m, where)
    var cov = _f32(args[2], "cov", context)
    mcrisk_mcvar_check_cov(cov.shape, m, where)
    mcrisk_check_all_finite(w.addr, m, "weights", where)
    mcrisk_check_all_finite(mu.addr, m, "mean", where)
    mcrisk_check_all_finite(cov.addr, m * m, "cov", where)
    var n = _int(args[4], b)
    mcrisk_mcvar_check_scenarios(n, where)
    var k = mc_tail_count(n, _float(args[3], b), where)
    var dname = _str(args[5], "distribution", where, b)
    var dist = mcrisk_mcvar_dist(dname, where)
    var df = 0.0
    if dist == 1:
        if args[6] is None:
            raise Error("ValueError: " + where + ": distribution='t' needs df")
        df = _float(args[6], b)
        mcrisk_check_finite_pos(df, "df", where, False)
    var seed = _seed(args[7], where, b)
    var want_pnl = Bool(py=py_call(b.bool, args[8]))
    var res = List[Float32](length=2, fill=Float32(0))
    var pnl_shape = List[Int](length=1, fill=n if want_pnl else 1)
    var pnl = admitted_zeros(pnl_shape, "<f4", context)
    var connection = _connection(args[10], args[11], where, context, b)
    # RUN
    var res_addr = Int(res.unsafe_ptr())
    var a: Array[Int, 6] = [w.addr, mu.addr, cov.addr, res_addr, res_addr + 4, pnl.addr if want_pnl else 0]
    var p: Array[Int, 6] = [n, m, k, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, dist]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.mcvar(a, p, df)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = pnl
        _ = mods
        _ = w
        _ = mu
        _ = cov
        _ = connection
        raise released_error^
    _ = connection
    _ = w^
    _ = mu^
    _ = cov^
    # PACK
    mods.released()
    mcrisk_check_positive_definite(failed, "cov", where)
    var ns = args[9]
    if want_pnl:
        return py_call(ns, value_at_risk=PythonObject(Float64(res[0])), expected_shortfall=PythonObject(Float64(res[1])),
                       k=PythonObject(k), pnl=pnl.keep)
    return py_call(ns, value_at_risk=PythonObject(Float64(res[0])), expected_shortfall=PythonObject(Float64(res[1])),
                   k=PythonObject(k))


def _mc_stress(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: positions, scenarios, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("stress_test")
    var pos = _f32(args[0], "positions", context)
    var m = mcrisk_stress_check_positions(pos.shape, where)
    var sh = _f32(args[1], "scenarios", context)
    var s = mcrisk_stress_check_scenarios(sh.shape, m, where)
    var dst = admitted_zeros(List[Int](length=1, fill=s), "<f4", context)
    var connection = _connection(args[2], args[3], where, context, b)
    # RUN
    var a: Array[Int, 3] = [pos.addr, sh.addr, dst.addr]
    var p: Array[Int, 2] = [s, m]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.stress(a, p)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = sh
        _ = dst
        _ = pos
        _ = connection
        raise released_error^
    _ = connection
    _ = pos^
    _ = sh^
    # PACK
    mods.released()
    _ = failed
    return dst.keep


# ---------------------------------------------------------------- copulas
def _mc_copula(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: family (mcrisk/copula.mojo COP_*), task (COP_RVS, COP_LOGPDF, COP_PDF, COP_CDF, COP_FIT), k_dim, corr,
    theta, df, data, nobs, random_state, numeric_mode, device, override (statsmodels' `args`: () or (corr[, df]) for
    an elliptical family, (theta,) for an Archimedean one)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var corr_in = args[3]
    var theta_in = args[4]
    var df_in = args[5]
    var override = args[11]
    if override is not None:
        var count = len(override)
        if count > 0:
            if _int(args[0], b) <= 1:
                corr_in = override[0]
                if count > 1:
                    df_in = override[1]
            else:
                theta_in = override[0]
    var family = _int(args[0], b)
    var task = _int(args[1], b)
    var where = mcrisk_copula_where(family, task)
    var elliptical = mcrisk_copula_elliptical(family)
    var d = _int(args[2], b)
    mcrisk_copula_check_dims(family, task, d, where)
    # the raw parameter words (mcrisk/api.mojo MC_COPULA): corr (d x d) [, df] or theta
    var raw = List[Float32]()
    if task != 4:
        if elliptical:
            var corr = corr_in
            if corr is None:
                mcrisk_copula_identity(raw, d)
            elif py_type(corr) is b.float or py_type(corr) is b.int:
                mcrisk_copula_check_scalar_corr(d, where)
                mcrisk_copula_scalar_corr(raw, _float(corr, b), where)
            else:
                var cm = _f32(corr, "corr", context)
                mcrisk_copula_check_corr_shape(cm.shape, d, where)
                mcrisk_check_all_finite(cm.addr, d * d, "corr", where)
                mcrisk_copula_corr_words(raw, cm.addr, d)
                _ = cm^
            if family == 1:
                if df_in is None:
                    raise Error("ValueError: " + where + ": df is required")
                mcrisk_copula_df_word(raw, _float(df_in, b), where)
        else:
            if theta_in is None:
                raise Error("ValueError: " + where + ": theta is required")
            mcrisk_copula_theta_word(raw, family, task, _float(theta_in, b), where)
    else:
        raw.append(Float32(0))
    var n = 0
    var data_addr = 0
    var single = False
    var data = AdmittedBuf(PythonObject(None), 0, List[Int]())
    if task == 0:
        n = _int(args[7], b)
        mcrisk_copula_check_nobs(n, where)
    else:
        data = _f32(args[6], "u" if task != 4 else "data", context)
        var rows = mcrisk_copula_rows(data.shape, d, task, where)
        n = rows.n
        single = rows.single
        data_addr = data.addr
    var seed = _seed(args[8], where, b)
    var out = mcrisk_copula_out(task, elliptical, n, d)
    var out_shape = List[Int]()
    out_shape.append(out.rows)
    if out.cols > 0:
        out_shape.append(out.cols)
    var dst = admitted_zeros(out_shape, String("<f8") if out.f64 else String("<f4"), context)
    var connection = _connection(args[9], args[10], where, context, b)
    # RUN
    var status = List[Int32](length=1, fill=Int32(0))
    var a: Array[Int, 4] = [Int(raw.unsafe_ptr()), data_addr, dst.addr, Int(status.unsafe_ptr())]
    var p: Array[Int, 7] = [family, task, n, d, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, len(raw)]
    var failed = -1
    try:
        with GILReleased(Python()):
            failed = connection.driver.copula(a, p)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mods
        _ = data
        _ = dst
        _ = connection
        raise released_error^
    _ = connection
    _ = data^
    _ = raw^
    _ = status^
    # PACK
    mods.released()
    mcrisk_check_positive_definite(failed, "corr", where)
    if task == 4:
        # THE LAST-USE RULE (lane tfix2-misc): the words are loaded while `dst` (the Array's only owner) is still
        # named; a pointer kept past its last use read freed words (test_mcrisk_copula fit_recovers: theta 0).
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst.addr)
        var fit = mcrisk_copula_fit_result(elliptical, d)
        if fit == MCRISK_FIT_THETA:
            var theta = w[0]
            _ = dst^
            return PythonObject(theta)
        if fit == MCRISK_FIT_CORR:
            var corr = w[1]
            _ = dst^
            return PythonObject(corr)
        return dst.keep
    if single:
        var word = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst.addr)[0])
        _ = dst^
        return PythonObject(word)
    return dst.keep


def mcrisk_operation(leaf: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """One mcrisk call by its MCRISK_OPN_* word (bindings/mcrisk_opnames.mojo)."""
    classical_connect_numpy(context)
    if leaf == MCRISK_OPN_BS:
        return _mc_bs(args, context)
    if leaf == MCRISK_OPN_IV:
        return _mc_iv(args, context)
    if leaf == MCRISK_OPN_SDE:
        return _mc_sde(args, context)
    if leaf == MCRISK_OPN_PRICE:
        return _mc_price(args, context)
    if leaf == MCRISK_OPN_AMERICAN:
        return _mc_american(args, context)
    if leaf == MCRISK_OPN_VAR:
        return _mc_var(args, context)
    if leaf == MCRISK_OPN_MCVAR:
        return _mc_mcvar(args, context)
    if leaf == MCRISK_OPN_STRESS:
        return _mc_stress(args, context)
    if leaf == MCRISK_OPN_COPULA:
        return _mc_copula(args, context)
    raise Error("RuntimeError: unknown mcrisk operation " + String(leaf))
