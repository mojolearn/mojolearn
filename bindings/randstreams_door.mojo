# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random-streams family's entry (lane nf-randstreams, 2026-12-01): `randstreams_call(op, args, context)`,
registered by bindings/_mojolearn_x_randstreams_host.mojo. Every public method of python/mojolearn/randstreams.py
(`RandomStream`, `Sobol`, `Halton`) is ONE call here.

UNPACK: the object's state (its attributes, read once), the scalar parameters (refused when not finite or out of
range, in the reference's words), `size` (None, an int or a tuple of ints), the `device` and from it the image of
the call. The door writes ONE request (randstreams/run.mojo `RsRequest`) whose output is the unfilled store of the
returned Array (written whole by RUN), and RUN is that request on the host cores or the device
(randstreams/device.mojo, through the GPU image's typed table `randstreams_native_api_v1`). PACK: the Array, or a Python float / int for
`size=None`; the object's next counter / position as its attribute. Python here is admission and packing only; no
loop over values. No module state.

Each call k of a `RandomStream` draws from stream id `(stream << 32) | k` (INTERFACE.md), so calls never share a
block; the counter is the object's `_counter` attribute, advanced by PACK.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from bindings.py_error_raise import native_error_raise, ERR_IMPORT, ERR_PENDING, ERR_RUNTIME, ERR_TYPE
from std.math import isfinite
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setattr, py_get, py_setitem
from bindings.py_attr import py_attr
from bindings.classical_arrays_door import classical_address, classical_wrap_array
from bindings.native_array_storage_door import native_array_unfilled
from providers.python.x_cluster_out_pyapi_pack import _py_array
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from randstreams.native_abi import RANDSTREAMS_NATIVE_ABI, RANDSTREAMS_NATIVE_COUNT, RANDSTREAMS_OP_RUN_WORDS
from randstreams.fill import RS_UNIFORM, RS_NORMAL, RS_EXPONENTIAL, RS_GAMMA
from randstreams.stream import RS_MAX_RANGE, RS_MAX_PERMUTATION
from randstreams.run import RsRequest, RS_RUN_DRAW, RS_RUN_INT, RS_RUN_PERM, RS_RUN_QMC, rs_run_host
from randstreams.qmc import QmcTable, sobol_table, halton_table, QMC_SOBOL, QMC_HALTON

#: The operation words of `randstreams_call(op, args, context)`; python/mojolearn/_randstreams_door.py spells the
#: same numbers.
comptime RS_OP_STREAM_INIT = 0
comptime RS_OP_DRAW = 1
comptime RS_OP_INTEGERS = 2
comptime RS_OP_PERMUTATION = 3
comptime RS_OP_STATE = 4
comptime RS_OP_LOAD_STATE = 5
comptime RS_OP_QMC_INIT = 6
comptime RS_OP_QMC_RANDOM = 7
comptime RS_OP_QMC_BASE2 = 8
comptime RS_OP_QMC_RESET = 9
comptime RS_OP_QMC_FORWARD = 10
comptime RS_OP_LAST = 10

#: both columns exist for every operation
comptime _RS_HAS_GPU = True
comptime _RS_HAS_CPU = True

comptime _TWO_POW_32 = 4294967296


def randstreams_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of an error: the class its text names (ValueError when it names none)."""
    return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_IMPORT | ERR_RUNTIME)


# ---------------------------------------------------------------- UNPACK helpers


def _u64(value: PythonObject, who: String, name: String, b: PythonObject) raises -> UInt64:
    """A Python integer in [0, 2^64) as its 64-bit word (split by divmod: it does not fit a signed word). An object
    with `__index__` (a NumPy integer) is accepted; a bool, a float or anything else is refused."""
    var index = py_call(b.getattr, value, PythonObject("__index__"), PythonObject(None))
    if py_type(value) is b.bool or index is None:
        raise Error("TypeError: " + who + ": " + name + " must be an integer")
    var v = py_call(b.int, value)
    if Bool(py=v < 0) or Bool(py=v >= py_call(b.int, "18446744073709551616")):
        raise Error("ValueError: " + who + ": " + name + " must be in [0, 2**64)")
    var parts = py_call(b.divmod, v, PythonObject(_TWO_POW_32))
    var hi = Int(py=parts[0])
    var lo = Int(py=parts[1])
    return (UInt64(hi) << 32) | UInt64(lo)


def _f32(value: PythonObject, who: String, name: String, b: PythonObject) raises -> Float32:
    """A real parameter as float32 (the family's data path), refused when it is not finite there."""
    var v = Float64(py=py_call(b.float, value))
    var f = Float32(v)
    if not isfinite(v) or not isfinite(f):
        raise Error("ValueError: " + who + ": " + name + " must be finite in float32")
    return f


def _shape(size: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """`size` as a shape tuple (None stays None: one draw, returned as a Python scalar)."""
    if size is None:
        return size
    var shape = PythonObject(None)
    var index = py_call(b.getattr, size, PythonObject("__index__"), PythonObject(None))
    if index is not None and py_type(size) is not b.bool:
        shape = Python.tuple(py_call(b.int, size))
    else:
        shape = py_call(b.tuple, size)
    for k in range(len(shape)):  # driver-loop: over the shape's rank
        if Int(py=py_call(b.int, shape[k])) < 0:
            raise Error("ValueError: " + who + ": negative dimensions are not allowed")
    return shape


def _count(shape: PythonObject) raises -> Int:
    if shape is None:
        return 1
    var count = 1
    for k in range(len(shape)):  # driver-loop: over the shape's rank
        count *= Int(py=shape[k])
    return count


def rs_image(device: FunctionDevice, context: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The image that runs the call, decided once from the admitted device: None for the host column (an explicit
    device="cpu" beside a GPU set, or a CPU-only installation), else the GPU image `_mojolearn_x_randstreams`
    connected at import (python/mojolearn/_randstreams_door.py). A GPU installation whose image did not load
    refuses in words; the call never runs the host column in its place."""
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("randstreams_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_x_randstreams: " + String(image))
    return image


def rs_run(image: PythonObject, q: RsRequest) raises:
    """RUN of the request on the host cores (GIL released) or through operation 0 of the GPU image's typed table
    `randstreams_native_api_v1` (randstreams/native_entry.mojo: `rs_run_device`; the by-name `randstreams_run`
    export of the same body, a build-gate probe only, was deleted by lane FW-FN1, wave 6), connected once per
    process (a hit is one entry read and one identity compare), with the GIL released; its refusal propagates in its
    own words. Lane typed-core-L9 (wave 6): the GPU route was a by-name `randstreams_run` attribute read and a Python
    call with two boxed integers whose returned error text was raised here (the same text)."""
    var words = q.write()
    if image is None:
        var failure = String("")
        with GILReleased(Python()):
            try:
                rs_run_host(Int(words.unsafe_ptr()), len(words))
            except error:
                failure = String(error)
        _ = len(words)
        if failure != "":
            raise Error(failure)
        return
    var provider = neural_descriptor_connect_once(image, "randstreams_native_api_v1", String(RANDSTREAMS_NATIVE_ABI),
                                                  RANDSTREAMS_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, RANDSTREAMS_OP_RUN_WORDS, [Int(words.unsafe_ptr())], [len(words)],
                                  List[Float64]())
    _ = len(words)


struct _Out(Movable):
    """An output Array whose store is unfilled (RUN writes every item) and its data address."""
    var array: PythonObject
    var address: Int

    def __init__(out self, array: PythonObject, address: Int):
        self.array = array
        self.address = address


def _out(shape: PythonObject, count: Int, typestr: String, code: String, context: PythonObject) raises -> _Out:
    var store = native_array_unfilled(code, count)
    var array = classical_wrap_array(store, shape, typestr, "C", context)
    var address = Int(py=classical_address(array)) if count > 0 else 0
    return _Out(array, address)


# ---------------------------------------------------------------- RandomStream


def _stream_state(owner: PythonObject, who: String, b: PythonObject) raises -> Tuple[UInt64, UInt64, UInt64]:
    """(seed, stream, counter) of a RandomStream, read once."""
    var seed = _u64(py_attr(owner, "_seed"), who, "seed", b)
    var stream = _u64(py_attr(owner, "_stream"), who, "stream", b)
    var counter = _u64(py_attr(owner, "_counter"), who, "counter", b)
    if stream >= UInt64(_TWO_POW_32):
        raise Error("ValueError: " + who + ": stream must be in [0, 2**32)")
    if counter >= UInt64(_TWO_POW_32):
        raise Error("ValueError: " + who + ": this stream has made 2**32 calls; make a RandomStream with another "
                    + "stream id")
    return (seed, stream, counter)


def _advance(owner: PythonObject, counter: UInt64) raises:
    py_setattr(owner, "_counter", PythonObject(Int(counter + 1)))


def rs_stream_init(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """RandomStream(seed, stream, *, device): args = (self, seed, stream, device)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("RandomStream")
    var seed = PythonObject(0) if args[1] is None else args[1]
    _ = _u64(seed, who, "seed", b)
    var stream = _u64(args[2], who, "stream", b)
    if stream >= UInt64(_TWO_POW_32):
        raise Error("ValueError: RandomStream: stream must be in [0, 2**32)")
    _ = function_device_admit(args[3], "mojolearn.RandomStream", _RS_HAS_GPU, _RS_HAS_CPU, context, b)
    var owner = args[0]
    py_setattr(owner, "_seed", py_call(b.int, seed))
    py_setattr(owner, "_stream", py_call(b.int, args[2]))
    py_setattr(owner, "_counter", PythonObject(0))
    py_setattr(owner, "_device", args[3])
    return PythonObject(None)


def rs_draw(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """uniform / normal / exponential / gamma: args = (self, kind, size, a, b) with (a, b) = (low, high),
    (loc, scale), (scale, None), (shape, scale)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var kind = Int(py=py_call(b.int, args[1]))
    var who = String("RandomStream.uniform")
    if kind == RS_NORMAL:
        who = "RandomStream.normal"
    elif kind == RS_EXPONENTIAL:
        who = "RandomStream.exponential"
    elif kind == RS_GAMMA:
        who = "RandomStream.gamma"
    elif kind != RS_UNIFORM:
        raise Error("RuntimeError: randstreams: unknown draw kind " + String(kind))
    var st = _stream_state(owner, who, b)
    var device = function_device_admit(py_attr(owner, "_device"), "mojolearn." + who, _RS_HAS_GPU, _RS_HAS_CPU,
                                       context, b)
    var shape = _shape(args[2], who, b)
    var n = _count(shape)
    var pa = Float32(0.0)
    var pb = Float32(0.0)
    if kind == RS_UNIFORM:
        var low = _f32(args[3], who, "low", b)
        var high = _f32(args[4], who, "high", b)
        pa = low
        pb = high - low  # the span, once per call (randstreams/stream.mojo rs_uniform_word)
        if not isfinite(pb):
            raise Error("ValueError: " + who + ": high - low must be finite in float32")
    elif kind == RS_NORMAL:
        pa = _f32(args[3], who, "loc", b)
        pb = _f32(args[4], who, "scale", b)
        if pb < Float32(0.0):
            raise Error("ValueError: " + who + ": scale < 0")
    elif kind == RS_EXPONENTIAL:
        pa = _f32(args[3], who, "scale", b)
        if pa < Float32(0.0):
            raise Error("ValueError: " + who + ": scale < 0")
    else:
        pa = _f32(args[3], who, "shape", b)
        pb = _f32(args[4], who, "scale", b)
        if pa < Float32(0.0):
            raise Error("ValueError: " + who + ": shape < 0")
        if pb < Float32(0.0):
            raise Error("ValueError: " + who + ": scale < 0")
    var image = rs_image(device, context, "mojolearn." + who, b)
    var q = RsRequest(RS_RUN_DRAW)
    q.n = n
    q.seed = st[0]
    q.stream = (st[1] << 32) | st[2]
    q.kind = kind
    q.a = pa
    q.b = pb
    if shape is None:
        var one = List[Float32](length=1, fill=Float32(0.0))
        q.out = Int(one.unsafe_ptr())
        rs_run(image, q)
        mods.released()
        _advance(owner, st[2])
        var value = Float64(one[0])
        return PythonObject(value)
    var o = _out(shape, n, "<f4", "f", context)
    q.out = o.address
    if n > 0:
        rs_run(image, q)
    mods.released()
    _advance(owner, st[2])
    var result = o.array
    return result


def _int64_dtype(dtype: PythonObject, b: PythonObject) raises:
    """`dtype`: int64 only (None, `int`, 'int64', numpy.int64 or its dtype)."""
    if dtype is None or dtype is b.int:
        return
    var name = String(py=py_call(b.str, dtype))
    var named = py_call(b.getattr, dtype, PythonObject("__name__"), PythonObject(None))
    if name == "int64" or (named is not None and String(py=named) == "int64"):
        return
    raise Error("TypeError: RandomStream.integers: dtype must be int64; draw int64 and convert with astype")


def rs_integers(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """integers: args = (self, low, high, size, dtype, endpoint)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var who = String("RandomStream.integers")
    var st = _stream_state(owner, who, b)
    var device = function_device_admit(py_attr(owner, "_device"), "mojolearn." + who, _RS_HAS_GPU, _RS_HAS_CPU,
                                       context, b)
    _int64_dtype(args[4], b)
    var low_obj = py_call(b.int, args[1])
    var high_obj = PythonObject(None)
    if args[2] is None:
        high_obj = low_obj
        low_obj = PythonObject(0)
    else:
        high_obj = py_call(b.int, args[2])
    if Bool(py=py_call(b.bool, args[5])):
        high_obj = high_obj + PythonObject(1)
    var width_obj = high_obj - low_obj
    if Bool(py=width_obj < 1):
        raise Error("ValueError: " + who + ": low >= high")
    if Bool(py=width_obj > PythonObject(_TWO_POW_32)):
        raise Error("ValueError: " + who + ": high - low must be at most 2**32")
    if Bool(py=low_obj < py_call(b.int, "-9223372036854775808")) or Bool(
        py=high_obj > py_call(b.int, "9223372036854775808")
    ):
        raise Error("ValueError: " + who + ": low and high must fit int64")
    var shape = _shape(args[3], who, b)
    var n = _count(shape)
    var image = rs_image(device, context, "mojolearn." + who, b)
    var q = RsRequest(RS_RUN_INT)
    q.n = n
    q.seed = st[0]
    q.stream = (st[1] << 32) | st[2]
    q.low = Int64(Int(py=low_obj))
    q.width = UInt64(Int(py=width_obj))
    if shape is None:
        var one = List[Int64](length=1, fill=Int64(0))
        q.out = Int(one.unsafe_ptr())
        rs_run(image, q)
        mods.released()
        _advance(owner, st[2])
        var value = Int(one[0])
        return PythonObject(value)
    var o = _out(shape, n, "<i8", "q", context)
    q.out = o.address
    if n > 0:
        rs_run(image, q)
    mods.released()
    _advance(owner, st[2])
    var result = o.array
    return result


def rs_permutation(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """permutation(x): args = (self, x). An integer n: a permutation of arange(n)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var who = String("RandomStream.permutation")
    var x = args[1]
    if not Bool(py=py_call(b.isinstance, x, b.int)) or py_type(x) is b.bool:
        raise Error("TypeError: " + who + ": x must be an integer n here; to shuffle an array a, index it: "
                    + "a[stream.permutation(len(a))]")
    var st = _stream_state(owner, who, b)
    var device = function_device_admit(py_attr(owner, "_device"), "mojolearn." + who, _RS_HAS_GPU, _RS_HAS_CPU,
                                       context, b)
    var n_obj = py_call(b.int, x)
    if Bool(py=n_obj < 0) or Bool(py=n_obj > PythonObject(_TWO_POW_32)):
        raise Error("ValueError: " + who + ": n must be in [0, 2**32]")
    var n = Int(py=n_obj)
    var image = rs_image(device, context, "mojolearn." + who, b)
    var o = _out(Python.tuple(n), n, "<i8", "q", context)
    if n > 0:
        var q = RsRequest(RS_RUN_PERM)
        q.n = n
        q.seed = st[0]
        q.stream = (st[1] << 32) | st[2]
        q.out = o.address
        rs_run(image, q)
    mods.released()
    _advance(owner, st[2])
    var result = o.array
    return result


def rs_state(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """state_dict(): args = (self,) -> {'seed', 'stream', 'counter'}."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var st = _stream_state(owner, "RandomStream.state_dict", b)
    var result = Python.dict()
    py_setitem(result, PythonObject("seed"), py_attr(owner, "_seed"))
    py_setitem(result, PythonObject("stream"), PythonObject(Int(st[1])))
    py_setitem(result, PythonObject("counter"), PythonObject(Int(st[2])))
    return result


def rs_load_state(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """load_state_dict(state): args = (self, state)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var state = args[1]
    var who = String("RandomStream.load_state_dict")
    var seed = py_get(state, PythonObject("seed"), PythonObject(None))
    var stream = py_get(state, PythonObject("stream"), PythonObject(None))
    var counter = py_get(state, PythonObject("counter"), PythonObject(None))
    if seed is None or stream is None or counter is None:
        raise Error("ValueError: " + who + ": state must hold 'seed', 'stream' and 'counter'")
    _ = _u64(seed, who, "seed", b)
    var s = _u64(stream, who, "stream", b)
    var c = _u64(counter, who, "counter", b)
    if s >= UInt64(_TWO_POW_32) or c > UInt64(_TWO_POW_32):
        raise Error("ValueError: " + who + ": stream must be below 2**32 and counter at most 2**32")
    py_setattr(owner, "_seed", py_call(b.int, seed))
    py_setattr(owner, "_stream", py_call(b.int, stream))
    py_setattr(owner, "_counter", py_call(b.int, counter))
    return PythonObject(None)


# ---------------------------------------------------------------- Sobol and Halton


def rs_qmc_init(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """Sobol / Halton(d, *, scramble, seed, device, bits, optimization): args = (self, kind, d, scramble, seed,
    device, bits, optimization). The table is built once here and kept as the object's `_table` (an array of uint32
    words). `bits` is 32 (None means 32); `optimization` is None (scipy's 'random-cd' and 'lloyd' reorder or move
    the points after drawing them; they are not offered)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var kind = Int(py=py_call(b.int, args[1]))
    var who = String("Sobol") if kind == QMC_SOBOL else String("Halton")
    if kind != QMC_SOBOL and kind != QMC_HALTON:
        raise Error("RuntimeError: randstreams: unknown sequence kind " + String(kind))
    if not Bool(py=py_call(b.isinstance, args[2], b.int)) or py_type(args[2]) is b.bool:
        raise Error("TypeError: " + who + ": d must be an integer")
    var d = Int(py=py_call(b.int, args[2]))
    var scramble = Bool(py=py_call(b.bool, args[3]))
    var seed_obj = PythonObject(0) if args[4] is None else args[4]
    var seed = _u64(seed_obj, who, "seed", b)
    _ = function_device_admit(args[5], "mojolearn." + who, _RS_HAS_GPU, _RS_HAS_CPU, context, b)
    if args[6] is not None and Int(py=py_call(b.int, args[6])) != 32:
        raise Error("ValueError: " + who + ": bits must be 32 (or None); the points are 32-bit words, returned as "
                    + "float32")
    if args[7] is not None:
        raise Error("ValueError: " + who + ": optimization must be None; 'random-cd' and 'lloyd' are not offered")
    var table = sobol_table(d, scramble, seed) if kind == QMC_SOBOL else halton_table(d, scramble, seed)
    var am = mods.module("array")
    var words = _py_array(am, "I", table.words.unsafe_ptr().bitcast[UInt8](), len(table.words) * 4)
    _ = len(table.words)
    py_setattr(owner, "d", PythonObject(d))
    py_setattr(owner, "_kind", PythonObject(kind))
    py_setattr(owner, "_scramble", PythonObject(scramble))
    py_setattr(owner, "_seed", py_call(b.int, seed_obj))
    py_setattr(owner, "_table", words)
    py_setattr(owner, "_limit", PythonObject(Int(table.limit)))
    py_setattr(owner, "_device", args[5])
    py_setattr(owner, "num_generated", PythonObject(0))
    return PythonObject(None)


def _qmc_draw(owner: PythonObject, n: Int, who: String, context: PythonObject, mut mods: NativeModules,
              b: PythonObject) raises -> PythonObject:
    """Points num_generated .. num_generated + n - 1 as an (n, d) float32 Array; advances num_generated."""
    var kind = Int(py=py_attr(owner, "_kind"))
    var d = Int(py=py_attr(owner, "d"))
    var first = Int(py=py_attr(owner, "num_generated"))
    var limit = Int(py=py_attr(owner, "_limit"))
    var table = py_attr(owner, "_table")
    var device = function_device_admit(py_attr(owner, "_device"), "mojolearn." + who, _RS_HAS_GPU, _RS_HAS_CPU,
                                       context, b)
    if n < 0:
        raise Error("ValueError: " + who + ": n must be >= 0")
    if first + n > limit:
        raise Error("ValueError: " + who + ": the sequence has " + String(limit) + " points; " + String(first)
                    + " were generated and " + String(n) + " more were asked for")
    var image = rs_image(device, context, "mojolearn." + who, b)
    var o = _out(Python.tuple(n, d), n * d, "<f4", "f", context)
    if n > 0:
        var q = RsRequest(RS_RUN_QMC)
        q.n = n
        q.first = UInt64(first)
        q.kind = kind
        q.d = d
        q.limit = UInt64(limit)
        q.table = Int(py=table.buffer_info()[0])
        q.table_words = Int(py=py_call(b.len, table))
        q.out = o.address
        rs_run(image, q)
    mods.released()
    py_setattr(owner, "num_generated", PythonObject(first + n))
    _ = table
    var result = o.array
    return result


def rs_qmc_random(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """random(n): args = (self, n)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var who = String("Sobol.random") if Int(py=py_attr(owner, "_kind")) == QMC_SOBOL else String("Halton.random")
    var n = Int(py=py_call(b.int, args[1]))
    var result = _qmc_draw(owner, n, who, context, mods, b)
    return result


def rs_qmc_base2(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """Sobol.random_base2(m): args = (self, m). Refused unless num_generated + 2**m is a power of two (scipy's
    balance rule)."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var who = String("Sobol.random_base2")
    var m = Int(py=py_call(b.int, args[1]))
    if m < 0 or m > 32:
        raise Error("ValueError: " + who + ": m must be in [0, 32]")
    var n = 1 << m
    var first = Int(py=py_attr(owner, "num_generated"))
    var total = first + n
    if (total & (total - 1)) != 0:
        raise Error("ValueError: The balance properties of Sobol' points require n to be a power of 2. "
                    + String(first) + " points have been previously generated, then: n=" + String(first) + "+2**"
                    + String(m) + "=" + String(total) + ". If you still want to do this, the function "
                    + "'Sobol.random()' can be used.")
    var result = _qmc_draw(owner, n, who, context, mods, b)
    return result


def rs_qmc_reset(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """reset(): args = (self,). Returns self (scipy's chaining)."""
    var owner = args[0]
    py_setattr(owner, "num_generated", PythonObject(0))
    return owner


def rs_qmc_forward(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """fast_forward(n): args = (self, n). Returns self."""
    var mods = NativeModules()
    var b = mods.module("builtins")
    var owner = args[0]
    var n = Int(py=py_call(b.int, args[1]))
    if n < 0:
        raise Error("ValueError: fast_forward: n must be >= 0")
    var first = Int(py=py_attr(owner, "num_generated"))
    var limit = Int(py=py_attr(owner, "_limit"))
    if first + n > limit:
        raise Error("ValueError: fast_forward: the sequence has " + String(limit) + " points")
    py_setattr(owner, "num_generated", PythonObject(first + n))
    return owner


# ---------------------------------------------------------------- the entry


def randstreams_call(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word."""
    if op == RS_OP_DRAW:
        return rs_draw(args, context)
    if op == RS_OP_INTEGERS:
        return rs_integers(args, context)
    if op == RS_OP_PERMUTATION:
        return rs_permutation(args, context)
    if op == RS_OP_QMC_RANDOM:
        return rs_qmc_random(args, context)
    if op == RS_OP_STREAM_INIT:
        return rs_stream_init(args, context)
    if op == RS_OP_STATE:
        return rs_state(args, context)
    if op == RS_OP_LOAD_STATE:
        return rs_load_state(args, context)
    if op == RS_OP_QMC_INIT:
        return rs_qmc_init(args, context)
    if op == RS_OP_QMC_BASE2:
        return rs_qmc_base2(args, context)
    if op == RS_OP_QMC_RESET:
        return rs_qmc_reset(args, context)
    if op == RS_OP_QMC_FORWARD:
        return rs_qmc_forward(args, context)
    raise Error("RuntimeError: unknown randstreams operation " + String(op))


def x_randstreams_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`randstreams_call(op, args, context)`: one public operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = randstreams_call(op, args, context)
        return result.steal_data()
    except error:
        return randstreams_python_error(error^)
