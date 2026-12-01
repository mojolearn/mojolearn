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
    """`random_state`: None (seed 0) or an int in [0, 2^64)."""
    if v is None:
        return 0
    if py_type(v) is b.bool or not (py_type(v) is b.int):
        raise Error("TypeError: " + where + ": random_state must be None or a non-negative int")
    var big = py_call(b.int, v)
    if Bool(py=py_call(b.int.__lt__, big, PythonObject(0))):
        raise Error("ValueError: " + where + ": random_state must be a non-negative int")
    # the two 32-bit words, read through Python's exact integers (an int above 2^63 does not fit an Int)
    var lo = Int(py=py_call(b.int.__and__, big, PythonObject(0xFFFFFFFF)))
    var hi = Int(py=py_call(b.int.__and__, py_call(b.int.__rshift__, big, PythonObject(32)), PythonObject(0xFFFFFFFF)))
    var top = Int(py=py_call(b.int.__rshift__, big, PythonObject(64)))
    if top != 0:
        raise Error("ValueError: " + where + ": random_state must be below 2**64")
    return lo | (hi << 32)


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
    raise Error("RuntimeError: mcrisk operation " + String(leaf) + " is not built")
