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
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed, admitted_zeros
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.mcrisk_opnames import (
    MCRISK_OPN_BS, MCRISK_OPN_IV, MCRISK_OPN_SDE, MCRISK_OPN_PRICE, MCRISK_OPN_AMERICAN, MCRISK_OPN_VAR,
    MCRISK_OPN_MCVAR, MCRISK_OPN_STRESS, MCRISK_OPN_COPULA,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice, function_device_default
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from mcrisk.api import MC_ABI, MC_COUNT, McDriver
from mcrisk.bs import BS_WHAT_MAX
from mcrisk.risk import mc_tail_count
from core.host_finite_scan import host_all_finite_f32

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
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("mcrisk native provider: unsupported compiled numeric mode")
    return McConnection(provider, driver^)


# ---------------------------------------------------------------- UNPACK helpers
def _f32(source: PythonObject, name: String, context: PythonObject) raises -> AdmittedBuf:
    return admit_typed(source, "<f4", -1, name, context)


def _count(shape: List[Int]) -> Int:
    var c = 1
    for i in range(len(shape)):  # small-loop(the shape's dimensions)
        c *= shape[i]
    return c


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(the shape's dimensions)
        if a[i] != b[i]:
            return False
    return True


def _shape_text(shape: List[Int]) -> String:
    var s = String("(")
    for i in range(len(shape)):  # small-loop(the shape's dimensions)
        if i > 0:
            s += ", "
        s += String(shape[i])
    if len(shape) == 1:
        s += ","
    return s + ")"


struct _Broadcast(Movable):
    """The common shape of a call's per-option inputs: a one-word input is broadcast (stride 0); every other input
    must have the one shape of the first (stride 1)."""
    var n: Int
    var shape: List[Int]
    var any_array: Bool

    def __init__(out self):
        self.n = 1
        self.shape = List[Int]()
        self.any_array = False

    def add(mut self, shape: List[Int], name: String, where: String) raises -> Int:
        """Merge one input's shape; answers its stride."""
        var c = _count(shape)
        if len(shape) > 0:
            self.any_array = True
        if c == 1:
            if self.n == 1 and len(self.shape) == 0 and len(shape) > 0:
                self.shape = shape.copy()
            return 0
        if self.n == 1:
            self.n = c
            self.shape = shape.copy()
            return 1
        if c != self.n or not _same(shape, self.shape):
            raise Error("ValueError: " + where + ": " + name + " has shape " + _shape_text(shape)
                        + ", which does not match " + _shape_text(self.shape))
        return 1


def _flag_word(text: String, where: String) raises -> Float32:
    if text == "c" or text == "call":
        return Float32(1)
    if text == "p" or text == "put":
        return Float32(-1)
    raise Error("ValueError: " + where + ": flag must be 'c' (call) or 'p' (put), got '" + text + "'")


def _flags(flag: PythonObject, where: String, b: PythonObject, mut words: List[Float32]) raises -> List[Int]:
    """The option flags as +1 / -1 words; answers the flags' shape ([] for one str)."""
    if py_type(flag) is b.str:
        words.append(_flag_word(String(py=flag), where))
        return List[Int]()
    var count = len(flag)
    if count < 1:
        raise Error("ValueError: " + where + ": flag must be 'c', 'p' or a non-empty sequence of them")
    for i in range(count):  # small-loop(the caller's flags: UNPACK of a sequence of strings)
        var item = flag[i]
        words.append(_flag_word(String(py=py_call(b.str, item)), where))
    return List[Int](length=1, fill=count)


def _float(v: PythonObject, b: PythonObject) raises -> Float64:
    return Float64(py=py_call(b.float, v))


def _int(v: PythonObject, b: PythonObject) raises -> Int:
    return Int(py=py_call(b.int, v))


def _seed(v: PythonObject, where: String, b: PythonObject) raises -> Int:
    """`random_state`: None (seed 0) or an int in [0, 2^64), as one 64-bit word (low 32 bits | high 32 bits << 32)."""
    if v is None:
        return 0
    if py_type(v) is b.bool or not (py_type(v) is b.int):
        raise Error("TypeError: " + where + ": random_state must be None or a non-negative int")
    if Int(py=py_call(v.bit_length)) > 64:
        raise Error("ValueError: " + where + ": random_state must be below 2**64")
    # the two 32-bit words through Python's exact integers (divmod: no dunder attribute, an int above 2^63 is fine)
    var two32 = PythonObject(4294967296)
    var lo_split = py_call(b.divmod, v, two32)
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
    if what < 0 or what > BS_WHAT_MAX:
        raise Error("ValueError: " + where + ": unknown output")
    var cp = List[Float32]()
    var shape = _Broadcast()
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
    var scalar = not shape.any_array and len(cp) == 1
    var out_shape = shape.shape.copy()
    if len(out_shape) == 0:
        out_shape.append(1)
    var dst = admitted_zeros(out_shape, "<f4", context)
    var connection = _connection(args[8], args[9], where, context, b)
    # RUN
    var a: Array[Int, 8] = [s.addr, k.addr, t.addr, r.addr, sig.addr, q.addr, Int(cp.unsafe_ptr()), dst.addr]
    var p: Array[Int, 9] = [n, what, ss, sk, st, sr, ssig, sq, scp]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.bs(a, p)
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
        return PythonObject(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst.addr)[0]))
    return dst.keep


# ---------------------------------------------------------------- implied_volatility
def _mc_iv(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: price, S, K, t, r, flag, q, tol, maxiter, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("implied_volatility")
    var tol = _float(args[7], b)
    if not (tol > 0.0) or tol - tol != 0.0:
        raise Error("ValueError: " + where + ": tol must be a positive finite number")
    var maxiter = _int(args[8], b)
    if maxiter < 1:
        raise Error("ValueError: " + where + ": maxiter must be at least 1")
    var cp = List[Float32]()
    var shape = _Broadcast()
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
    var scalar = not shape.any_array and len(cp) == 1
    var out_shape = shape.shape.copy()
    if len(out_shape) == 0:
        out_shape.append(1)
    var dst = admitted_zeros(out_shape, "<f4", context)
    var status = List[Int32](length=n, fill=Int32(0))
    var connection = _connection(args[9], args[10], where, context, b)
    # RUN
    var a: Array[Int, 9] = [price.addr, s.addr, k.addr, t.addr, r.addr, q.addr, Int(cp.unsafe_ptr()), dst.addr,
                            Int(status.unsafe_ptr())]
    var p: Array[Int, 9] = [n, maxiter, sp, ss, sk, st, sr, sq, scp]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.iv(a, p, tol)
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
        return PythonObject(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst.addr)[0]))
    return dst.keep


# ---------------------------------------------------------------- SDE paths
def _finite_pos(v: Float64, name: String, where: String, allow_zero: Bool) raises:
    if not (v - v == 0.0) or v < 0.0 or (v == 0.0 and not allow_zero):
        var want = String("non-negative") if allow_zero else String("positive")
        raise Error("ValueError: " + where + ": " + name + " must be a " + want + " finite number")


def _finite(v: Float64, name: String, where: String) raises:
    if not (v - v == 0.0):
        raise Error("ValueError: " + where + ": " + name + " must be a finite number")


def _str(v: PythonObject, name: String, where: String, b: PythonObject) raises -> String:
    if py_type(v) is not b.str:
        raise Error("TypeError: " + where + ": " + name + " must be a string")
    return String(py=v)


def _paths_count(v: PythonObject, where: String, b: PythonObject, even: Bool) raises -> Int:
    var n = _int(v, b)
    if n < 1 or n > 0xFFFFFFFF:
        raise Error("ValueError: " + where + ": n_paths must be between 1 and 2**32 - 1")
    if even and n % 2 != 0:
        raise Error("ValueError: " + where + ": antithetic sampling needs an even n_paths")
    return n


def _steps_count(v: PythonObject, where: String, b: PythonObject) raises -> Int:
    var n = _int(v, b)
    if n < 1:
        raise Error("ValueError: " + where + ": n_steps must be at least 1")
    return n


def _mc_sde(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: model, method, x0, v0, mu, sigma, kappa, theta, xi, rho, T, n_steps, n_paths, random_state,
    numeric_mode, device (model 0 GBM, 1 OU, 2 Heston: mcrisk/paths.mojo SDE_*)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var model = _int(args[0], b)
    var where = String("simulate_gbm") if model == 0 else (String("simulate_ou") if model == 1 else String("simulate_heston"))
    var method_name = _str(args[1], "method", where, b)
    var method: Int
    if method_name == "euler":
        method = 0
    elif method_name == "milstein":
        method = 1
    elif method_name == "exact" and model != 2:
        method = 2
    else:
        var allowed = String("'euler' or 'milstein'") if model == 2 else String("'euler', 'milstein' or 'exact'")
        raise Error("ValueError: " + where + ": method must be " + allowed + ", got '" + method_name + "'")
    var x0 = _float(args[2], b)
    var v0 = _float(args[3], b)
    var mu = _float(args[4], b)
    var sigma = _float(args[5], b)
    var kappa = _float(args[6], b)
    var theta = _float(args[7], b)
    var xi = _float(args[8], b)
    var rho = _float(args[9], b)
    var t = _float(args[10], b)
    _finite(x0, "the initial value", where)
    _finite(mu, "mu", where)
    _finite_pos(t, "T", where, False)
    if model == 2:
        _finite_pos(v0, "v0", where, True)
        _finite_pos(kappa, "kappa", where, True)
        _finite_pos(theta, "theta", where, True)
        _finite_pos(xi, "xi", where, True)
        if not (rho >= -1.0 and rho <= 1.0):
            raise Error("ValueError: " + where + ": rho must be in [-1, 1]")
    else:
        _finite_pos(sigma, "sigma", where, True)
    if model == 1:
        _finite_pos(kappa, "kappa", where, method != 2)
        _finite(theta, "theta", where)
    var n_steps = _steps_count(args[11], where, b)
    var n_paths = _paths_count(args[12], where, b, False)
    var seed = _seed(args[13], where, b)
    var dims = 2 if model == 2 else 1
    var shape = List[Int]()
    shape.append(n_paths)
    shape.append(n_steps + 1)
    if dims == 2:
        shape.append(2)
    var dst = admitted_zeros(shape, "<f4", context)
    var connection = _connection(args[14], args[15], where, context, b)
    # RUN
    var a: Array[Int, 1] = [dst.addr]
    var p: Array[Int, 6] = [model, method, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF]
    var f: Array[Float64, 9] = [x0, v0, mu, sigma, kappa, theta, xi, rho, t / Float64(n_steps)]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.sde(a, p, f)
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
    var cp = Float64(_flag_word(String(py=args[at]), where))
    var s = _float(args[at + 1], b)
    var k = _float(args[at + 2], b)
    var t = _float(args[at + 3], b)
    var r = _float(args[at + 4], b)
    var sigma = _float(args[at + 5], b)
    var q = _float(args[at + 6], b)
    _finite_pos(s, "S", where, False)
    _finite_pos(k, "K", where, False)
    _finite_pos(t, "T", where, False)
    _finite(r, "r", where)
    _finite_pos(sigma, "sigma", where, True)
    _finite(q, "q", where)
    var words: List[Float64] = [cp, s, k, t, r, sigma, q]
    return words^


def _mc_price(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: kind, flag, S, K, T, r, sigma, q, barrier, barrier_type, rebate, n_steps, n_paths, antithetic,
    random_state, namespace, numeric_mode, device (kind: mcrisk/pricing.mojo PR_*)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var kind = _int(args[0], b)
    var where = String("mc_european")
    if kind == 1 or kind == 2:
        where = String("mc_asian")
    elif kind == 3:
        where = String("mc_barrier")
    var o = _option_scalars(args, 1, where, b)
    if kind == 1:
        # mc_asian passes its `average` in the barrier_type slot
        var average = _str(args[9], "average", where, b)
        if average == "geometric":
            kind = 2
        elif average != "arithmetic":
            raise Error("ValueError: " + where + ": average must be 'arithmetic' or 'geometric', got '" + average + "'")
    elif kind != 0 and kind != 3:
        raise Error("RuntimeError: " + where + ": unknown price kind " + String(kind))
    var barrier = 0.0
    var rebate = 0.0
    var barrier_kind = 0
    if kind == 3:
        barrier = _float(args[8], b)
        _finite_pos(barrier, "barrier", where, False)
        var bt = _str(args[9], "barrier_type", where, b)
        if bt == "up-and-out":
            barrier_kind = 0
        elif bt == "up-and-in":
            barrier_kind = 1
        elif bt == "down-and-out":
            barrier_kind = 2
        elif bt == "down-and-in":
            barrier_kind = 3
        else:
            raise Error("ValueError: " + where + ": barrier_type must be 'up-and-out', 'up-and-in', 'down-and-out' "
                        + "or 'down-and-in', got '" + bt + "'")
        rebate = _float(args[10], b)
        _finite_pos(rebate, "rebate", where, True)
    var n_steps = 1 if kind == 0 else _steps_count(args[11], where, b)
    var antithetic = Bool(py=py_call(b.bool, args[13]))
    var n_paths = _paths_count(args[12], where, b, antithetic)
    if n_paths < (4 if antithetic else 2):
        raise Error("ValueError: " + where + ": n_paths must be at least 2 (4 with antithetic sampling)")
    var seed = _seed(args[14], where, b)
    var words = List[Float32](length=4, fill=Float32(0))
    var connection = _connection(args[16], args[17], where, context, b)
    # RUN
    var a: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var p: Array[Int, 7] = [kind, n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
                            1 if antithetic else 0, barrier_kind]
    var f: Array[Float64, 9] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6], barrier, rebate]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.price(a, p, f)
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
    if n_steps < 2:
        raise Error("ValueError: " + where + ": n_steps must be at least 2 (one exercise date before expiry)")
    var antithetic = Bool(py=py_call(b.bool, args[9]))
    var n_paths = _paths_count(args[8], where, b, antithetic)
    if n_paths < (4 if antithetic else 2):
        raise Error("ValueError: " + where + ": n_paths must be at least 2 (4 with antithetic sampling)")
    var seed = _seed(args[10], where, b)
    var words = List[Float32](length=4, fill=Float32(0))
    var connection = _connection(args[12], args[13], where, context, b)
    # RUN
    var a: Array[Int, 1] = [Int(words.unsafe_ptr())]
    var p: Array[Int, 5] = [n_paths, n_steps, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, 1 if antithetic else 0]
    var f: Array[Float64, 7] = [o[0], o[1], o[2], o[3], o[4], o[5], o[6]]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.american(a, p, f)
    # PACK
    mods.released()
    _ = failed
    return _price_result(args[11], words, n_paths)


# ---------------------------------------------------------------- value at risk, expected shortfall, stress
def _all_finite(buf: AdmittedBuf, count: Int, name: String, where: String) raises:
    """Refuse a NaN or an infinity by name (a parallel host scan of the admitted words)."""
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf.addr), count):
        raise Error("ValueError: " + where + ": " + name + " must be finite (no NaN or infinity)")


def _risk_result(which: Int, ns: PythonObject, var_v: PythonObject, es_v: PythonObject, k: Int) raises -> PythonObject:
    if which == 1:
        return var_v
    if which == 2:
        return es_v
    return py_call(ns, value_at_risk=var_v, expected_shortfall=es_v, k=PythonObject(k))


def _mc_var(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: pnl, confidence, which (0 both, 1 VaR, 2 ES), namespace, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var which = _int(args[2], b)
    var where = String("value_at_risk") if which == 1 else (String("expected_shortfall") if which == 2 else String("var_es"))
    var x = _f32(args[0], "pnl", context)
    var rank = len(x.shape)
    if rank != 1 and rank != 2:
        raise Error("ValueError: " + where + ": pnl must be 1-D (scenarios) or 2-D (scenarios, portfolios)")
    var n = x.shape[0]
    var m = 1 if rank == 1 else x.shape[1]
    if m < 1:
        raise Error("ValueError: " + where + ": pnl has no portfolio column")
    _all_finite(x, n * m, "pnl", where)
    var k = mc_tail_count(n, _float(args[1], b), where)
    var out_shape = List[Int](length=1, fill=m)
    var var_buf = admitted_zeros(out_shape, "<f4", context)
    var es_buf = admitted_zeros(out_shape, "<f4", context)
    var connection = _connection(args[4], args[5], where, context, b)
    # RUN
    var a: Array[Int, 3] = [x.addr, var_buf.addr, es_buf.addr]
    var p: Array[Int, 3] = [n, m, k]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.value_at_risk(a, p)
    _ = x^
    # PACK: a 1-D pnl answers floats
    mods.released()
    _ = failed
    if rank == 1:
        var vw = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=var_buf.addr)[0]
        var ew = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=es_buf.addr)[0]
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
    if len(w.shape) != 1:
        raise Error("ValueError: " + where + ": weights must be 1-D (risk factors)")
    var m = w.shape[0]
    var mu = _f32(args[1], "mean", context)
    if len(mu.shape) != 1 or mu.shape[0] != m:
        raise Error("ValueError: " + where + ": mean must have the shape of weights")
    var cov = _f32(args[2], "cov", context)
    if len(cov.shape) != 2 or cov.shape[0] != m or cov.shape[1] != m:
        raise Error("ValueError: " + where + ": cov must be (m, m) for m weights")
    _all_finite(w, m, "weights", where)
    _all_finite(mu, m, "mean", where)
    _all_finite(cov, m * m, "cov", where)
    var n = _int(args[4], b)
    if n < 1 or n > 0xFFFFFFFF:
        raise Error("ValueError: " + where + ": n_scenarios must be between 1 and 2**32 - 1")
    var k = mc_tail_count(n, _float(args[3], b), where)
    var dname = _str(args[5], "distribution", where, b)
    var dist = 0
    var df = 0.0
    if dname == "t":
        dist = 1
        if args[6] is None:
            raise Error("ValueError: " + where + ": distribution='t' needs df")
        df = _float(args[6], b)
        _finite_pos(df, "df", where, False)
    elif dname != "normal":
        raise Error("ValueError: " + where + ": distribution must be 'normal' or 't', got '" + dname + "'")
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
    with GILReleased(Python()):
        failed = connection.driver.mcvar(a, p, df)
    _ = w^
    _ = mu^
    _ = cov^
    # PACK
    mods.released()
    if failed == 1:
        raise Error("ValueError: " + where + ": cov is not positive definite")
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
    if len(pos.shape) != 1:
        raise Error("ValueError: " + where + ": positions must be 1-D (risk factors)")
    var m = pos.shape[0]
    var sh = _f32(args[1], "scenarios", context)
    if len(sh.shape) != 2 or sh.shape[1] != m:
        raise Error("ValueError: " + where + ": scenarios must be (n_scenarios, m) for m positions")
    var s = sh.shape[0]
    var dst = admitted_zeros(List[Int](length=1, fill=s), "<f4", context)
    var connection = _connection(args[2], args[3], where, context, b)
    # RUN
    var a: Array[Int, 3] = [pos.addr, sh.addr, dst.addr]
    var p: Array[Int, 2] = [s, m]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.stress(a, p)
    _ = pos^
    _ = sh^
    # PACK
    mods.released()
    _ = failed
    return dst.keep


# ---------------------------------------------------------------- copulas
def _cop_name(family: Int) -> String:
    if family == 0:
        return String("GaussianCopula")
    if family == 1:
        return String("StudentTCopula")
    if family == 2:
        return String("ClaytonCopula")
    if family == 3:
        return String("GumbelCopula")
    return String("FrankCopula")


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
    if family < 0 or family > 4 or task < 0 or task > 4:
        raise Error("RuntimeError: unknown copula family or task")
    var elliptical = family <= 1
    var names: List[String] = ["rvs", "logpdf", "pdf", "cdf", "fit_corr_param"]
    var where = _cop_name(family) + "." + names[task]
    var d = _int(args[2], b)
    if d < 2:
        raise Error("ValueError: " + where + ": k_dim must be at least 2")
    if task == 3 and elliptical:
        raise Error("ValueError: " + where + ": the distribution function is available for the Archimedean copulas")
    if (family == 3 or family == 4) and d != 2 and task != 0:
        raise Error("ValueError: " + where + ": the Gumbel and Frank density, distribution function and fit are "
                    + "bivariate (k_dim=2)")
    if not elliptical and task == 4 and d != 2:
        raise Error("ValueError: " + where + ": an Archimedean fit is bivariate (k_dim=2)")
    # the raw parameter words (mcrisk/api.mojo MC_COPULA): corr (d x d) [, df] or theta
    var raw = List[Float32]()
    if task != 4:
        if elliptical:
            var corr = corr_in
            if corr is None:
                for i in range(d * d):  # small-loop(the identity: d x d words)
                    raw.append(Float32(1) if i % (d + 1) == 0 else Float32(0))
            elif py_type(corr) is b.float or py_type(corr) is b.int:
                if d != 2:
                    raise Error("ValueError: " + where + ": a scalar corr needs k_dim=2")
                var r = _float(corr, b)
                if not (r > -1.0 and r < 1.0):
                    raise Error("ValueError: " + where + ": corr must be in (-1, 1)")
                raw.append(Float32(1))
                raw.append(Float32(r))
                raw.append(Float32(r))
                raw.append(Float32(1))
            else:
                var cm = _f32(corr, "corr", context)
                if len(cm.shape) != 2 or cm.shape[0] != d or cm.shape[1] != d:
                    raise Error("ValueError: " + where + ": corr must be (k_dim, k_dim)")
                _all_finite(cm, d * d, "corr", where)
                for i in range(d * d):  # small-loop(the correlation words: UNPACK of d x d)
                    raw.append(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=cm.addr)[i])
                _ = cm^
            if family == 1:
                if df_in is None:
                    raise Error("ValueError: " + where + ": df is required")
                var df = _float(df_in, b)
                _finite_pos(df, "df", where, False)
                raw.append(Float32(df))
        else:
            if theta_in is None:
                raise Error("ValueError: " + where + ": theta is required")
            var theta = _float(theta_in, b)
            _finite(theta, "theta", where)
            if family == 3 and not (theta >= 1.0):
                raise Error("ValueError: " + where + ": theta must be at least 1")
            if family == 2 and not (theta > 0.0):
                raise Error("ValueError: " + where + ": theta must be positive")
            # Frank: any nonzero theta for the density, the distribution function (statsmodels' FrankCopula; a
            # negative theta is negative dependence, and fit_corr_param answers one for a negative tau); sampling
            # (Marshall and Olkin's logarithmic mixing) needs theta > 0 (lane oracle-G7, 2026-12-04)
            if family == 4 and not (theta != 0.0):
                raise Error("ValueError: " + where + ": theta must be nonzero")
            if family == 4 and task == 0 and not (theta > 0.0):
                raise Error("ValueError: " + where + ": sampling needs theta > 0")
            raw.append(Float32(theta))
    else:
        raw.append(Float32(0))
    var n = 0
    var data_addr = 0
    var single = False
    var data = AdmittedBuf(PythonObject(None), 0, List[Int]())
    if task == 0:
        n = _int(args[7], b)
        if n < 1 or n > 0xFFFFFFFF:
            raise Error("ValueError: " + where + ": nobs must be between 1 and 2**32 - 1")
    else:
        data = _f32(args[6], "u" if task != 4 else "data", context)
        if len(data.shape) == 1 and data.shape[0] == d and task != 4:
            n = 1
            single = True
        elif len(data.shape) == 2 and data.shape[1] == d:
            n = data.shape[0]
        else:
            raise Error("ValueError: " + where + ": the observations must be (n, k_dim)")
        if task == 4 and n < 2:
            raise Error("ValueError: " + where + ": the fit needs at least 2 observations")
        data_addr = data.addr
    var seed = _seed(args[8], where, b)
    var out_shape = List[Int]()
    var dtype = String("<f4")
    if task == 0:
        out_shape.append(n)
        out_shape.append(d)
    elif task == 4:
        dtype = String("<f8")
        if elliptical:
            out_shape.append(d)
            out_shape.append(d)
        else:
            out_shape.append(1)
    else:
        out_shape.append(n)
    var dst = admitted_zeros(out_shape, dtype, context)
    var connection = _connection(args[9], args[10], where, context, b)
    # RUN
    var status = List[Int32](length=1, fill=Int32(0))
    var a: Array[Int, 4] = [Int(raw.unsafe_ptr()), data_addr, dst.addr, Int(status.unsafe_ptr())]
    var p: Array[Int, 7] = [family, task, n, d, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, len(raw)]
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.copula(a, p)
    _ = data^
    _ = raw^
    _ = status^
    # PACK
    mods.released()
    if failed == 1:
        raise Error("ValueError: " + where + ": corr is not positive definite")
    if task == 4:
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst.addr)
        if not elliptical:
            return PythonObject(w[0])
        if d == 2:
            return PythonObject(w[1])
        return dst.keep
    if single:
        return PythonObject(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst.addr)[0]))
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
