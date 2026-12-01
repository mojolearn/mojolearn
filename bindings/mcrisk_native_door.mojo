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


def mcrisk_operation(leaf: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """One mcrisk call by its MCRISK_OPN_* word (bindings/mcrisk_opnames.mojo)."""
    classical_connect_numpy(context)
    if leaf == MCRISK_OPN_BS:
        return _mc_bs(args, context)
    if leaf == MCRISK_OPN_IV:
        return _mc_iv(args, context)
    raise Error("RuntimeError: mcrisk operation " + String(leaf) + " is not built")
