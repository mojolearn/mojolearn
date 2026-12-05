# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNPACK and PACK helpers every sequential-models door shares (lane nf-particle-hmm, 2026-12-01): admitted float32
observations (refused when not finite), float64 parameters, int32 symbols, the sequence lengths, float64 and int64
Array results, the `device` rule and the image that runs a request. No module state.

The admission is the shared path's: `classical_input`, then the input itself when it is already C-order float32
(scanned once for finiteness on the host cores), else ONE parallel typed cast (core/admitted_input.mojo
`admitted_cast_f32`, whose verdict is the finiteness test), the construction of bindings/admitted_family_door.mojo
`admit_family_f64` for float32 words.
"""
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from bindings.py_balanced import py_call, py_get, py_type
from bindings.native_loaded_module_door import native_loaded_module
from seqmc.native_abi import SEQMC_NATIVE_ABI, SEQMC_NATIVE_COUNT, SEQMC_OP_DEVICE_RUN
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from bindings.classical_arrays_door import (
    classical_address, classical_input, classical_is_array, classical_cast_kind, classical_dtype_str,
    classical_c_order,
)
from bindings.admitted_family_door import admit_family_f64, admitted_array
from bindings.family_common_array_pack import _xc_array
from providers.python.x_cluster_out_pyapi_pack import _py_array
from providers.python.function_device_boundary_door import function_device_admit
from core.admitted_input import admitted_cast_f32
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.function_device import FunctionDevice
from seqmc.words import Words
from seqmc.run import run_host
from seqmc.hmm_run import tasks_for

comptime SEQ_F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime SEQ_F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime SEQ_I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime SEQ_IP = MutPointer[Int, MutUntrackedOrigin]

#: the largest symbol, row count and particle count the family takes: every index is exact in float32 and int32
comptime SEQ_INDEX_LIMIT = 16777216


struct SeqIn(Movable):
    """One admitted input: the array whose words are read (kept alive by the caller through the run), its address
    and its shape (rows, columns; ndim as given)."""
    var array: PythonObject
    var address: Int
    var rows: Int
    var cols: Int
    var nd: Int

    def __init__(out self, array: PythonObject, address: Int, rows: Int, cols: Int, nd: Int):
        self.array = array
        self.address = address
        self.rows = rows
        self.cols = cols
        self.nd = nd

    def f32(self) -> SEQ_F32P:
        return SEQ_F32P(unsafe_from_address=self.address)

    def f64(self) -> SEQ_F64P:
        return SEQ_F64P(unsafe_from_address=self.address)


def _shape(view: PythonObject, who: String, name: String, max_nd: Int) raises -> Tuple[Int, Int, Int]:
    var nd = Int(py=view.ndim)
    if nd > max_nd:
        raise Error("ValueError: " + who + ": " + name + " must be at most " + String(max_nd) + "-D, got "
                    + String(nd) + "-D")
    var shape = view.shape
    var rows = 1
    var cols = 1
    for i in range(nd):  # driver-loop: over array rank metadata
        if i == 0:
            rows = Int(py=shape[0])
        else:
            cols *= Int(py=shape[i])
    return (nd, rows, cols)


def seq_f32(source: PythonObject, who: String, name: String, context: PythonObject, max_nd: Int = 2) raises -> SeqIn:
    """`source` as C-order float32 words, refused when any word is NaN or infinite or a float64 word is outside
    float32's range. Rows are the first axis; the other axes are folded into columns."""
    var view = classical_input(source, context, name)
    var shp = _shape(view, who, name, max_nd)
    var nd = shp[0]
    var rows = shp[1]
    var cols = shp[2]
    if not classical_is_array(view, context) and not Bool(py=view.dtype.isnative):
        raise Error("TypeError: " + who + ": " + name + " must be in native byte order")
    var count = rows * cols
    if classical_dtype_str(view, context) == "<f4" and classical_c_order(view, context):
        var address = Int(py=classical_address(view))
        if not host_all_finite_f32(SEQ_F32P(unsafe_from_address=address), count):
            raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
        return SeqIn(view, address, rows, cols, nd)
    if nd > 2:
        raise Error("ValueError: " + who + ": " + name + " must be C-order float32 when it has more than two axes")
    var b = builtin_types()
    var item = Int(py=view.itemsize)
    var kind = classical_cast_kind(view, item, name, context)
    var strides = view.strides if nd > 0 else PythonObject(None)
    var s0 = 0 if nd == 0 else Int(py=strides[0])
    var s1 = 0 if nd < 2 else Int(py=strides[1])
    var result = admitted_array(py_call(b[].t_tuple, view.shape), "<f4", context)
    var address = Int(py=classical_address(result))
    var finite = admitted_cast_f32(Int(py=classical_address(view)), s0, s1, rows, cols, item, kind,
                                   MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address))
    _ = view^  # the cast reads view's words through its address: keep it alive past the call
    if not finite:
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return SeqIn(result, address, rows, cols, nd)


def seq_f64(source: PythonObject, who: String, name: String, context: PythonObject, max_nd: Int = 2) raises -> SeqIn:
    """A parameter as C-order float64 words (at most 2-D unless it is already C-order float64), refused when not
    finite."""
    var view = classical_input(source, context, name)
    var shp = _shape(view, who, name, max_nd)
    var arr = view
    if not (classical_dtype_str(view, context) == "<f8" and classical_c_order(view, context)):
        if shp[0] > 2:
            raise Error("ValueError: " + who + ": " + name + " must be C-order float64 when it has three axes")
        arr = admit_family_f64(view, name, context)
    var address = Int(py=classical_address(arr))
    if not host_all_finite_f64(SEQ_F64P(unsafe_from_address=address), shp[1] * shp[2]):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")
    return SeqIn(arr, address, shp[1], shp[2], shp[0])


def seq_f64_to_f32(src: SeqIn, count: Int) -> List[Float32]:
    """The first `count` float64 words of a parameter rounded once to float32 (the family's data path)."""
    var out = List[Float32](length=max(count, 1), fill=Float32(0.0))
    var p = src.f64()
    for i in range(count):  # small-loop(a K-sized parameter block)
        out[i] = Float32(p[i])
    return out^


def seq_symbols(source: PythonObject, who: String, context: PythonObject, mut dst: List[Int32]) raises -> Int:
    """Categorical observations (shape (n,) or (n, 1)) as int32 symbols into `dst`; the largest symbol. Refused
    when a value is negative, not an integer or not below SEQ_INDEX_LIMIT (one parallel pass)."""
    var arr = seq_f64(source, who, "X", context)
    if arr.cols != 1:
        raise Error("ValueError: " + who + ": X must have one column of symbols, got " + String(arr.cols))
    var n = arr.rows
    dst = List[Int32](length=max(n, 1), fill=Int32(0))
    var src = arr.f64()
    var dstp = SEQ_I32P(unsafe_from_address=Int(dst.unsafe_ptr()))
    var tasks = tasks_for(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var best = List[Int](length=tasks, fill=0)
    var bp = SEQ_IP(unsafe_from_address=Int(best.unsafe_ptr()))

    def scan(task: Int) {imm src, imm dstp, imm bp, imm n, imm chunk}:
        var hi = -1
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # this task's rows
            var v = src[i]
            var iv = Int(v)
            if v < 0.0 or Float64(iv) != v or iv >= SEQ_INDEX_LIMIT:
                hi = -2
                break
            dstp[i] = Int32(iv)
            hi = max(hi, iv)
        bp[task] = hi

    host_parallelize(scan, tasks)
    var top = -1
    for t in range(tasks):  # small-loop(the scan's tasks)
        if best[t] == -2:
            raise Error("ValueError: " + who + ": symbols must be non-negative integers below "
                        + String(SEQ_INDEX_LIMIT))
        top = max(top, best[t])
    _ = arr^
    return top


def seq_lengths(source: PythonObject, n: Int, who: String, context: PythonObject, mut off: List[Int32],
                mut lens: List[Int32]) raises:
    """hmmlearn's `lengths`: None is one sequence of all n rows; else positive integers summing to n."""
    off = List[Int32]()
    lens = List[Int32]()
    if n >= SEQ_INDEX_LIMIT:
        raise Error("ValueError: " + who + ": at most " + String(SEQ_INDEX_LIMIT - 1) + " rows, got " + String(n))
    if source is None:
        off.append(Int32(0))
        lens.append(Int32(n))
        return
    var arr = seq_f64(source, who, "lengths", context, 1)
    var p = arr.f64()
    var at = 0
    for q in range(arr.rows):  # driver-loop: over the sequences (integer bounds)
        var v = p[q]
        var iv = Int(v)
        if v < 1.0 or Float64(iv) != v:
            raise Error("ValueError: " + who + ": lengths must be positive integers")
        off.append(Int32(at))
        lens.append(Int32(iv))
        at += iv
        if at > n:
            break
    if at != n:
        raise Error("ValueError: " + who + ": lengths array doesn't sum to " + String(n) + " samples")
    _ = arr^


def seq_f64_out(values: List[Float64], shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A float64 Array of `shape` holding `values` (one memcpy into an `array.array`, which becomes its store)."""
    var module = native_loaded_module("array")
    var flat = _py_array(module, "d", values.unsafe_ptr().bitcast[UInt8](), len(values) * 8)
    return _xc_array(flat, shape, "<f8", "d", context)


def seq_f32_wide(values: List[Float32], count: Int, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """The first `count` float32 words widened to a float64 Array of `shape` (exact)."""
    var wide = List[Float64](length=count, fill=0.0)
    for i in range(count):  # small-loop(a parameter block; a result row block widened once)
        wide[i] = Float64(values[i])
    return seq_f64_out(wide, shape, context)


def seq_i64_out(values: List[Int32], count: Int, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """The first `count` int32 words as an int64 Array of `shape` (numpy.argmax's integer type)."""
    var wide = List[Int64](length=max(count, 0), fill=Int64(0))
    var src = values.unsafe_ptr()
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(wide.unsafe_ptr()))
    var tasks = tasks_for(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var sp = SEQ_I32P(unsafe_from_address=Int(src))

    def widen(task: Int) {imm sp, imm dst, imm count, imm chunk}:
        for i in range(task * chunk, min((task + 1) * chunk, count)):  # this task's rows
            dst[i] = Int64(sp[i])

    host_parallelize(widen, tasks)
    var module = native_loaded_module("array")
    var flat = _py_array(module, "q", wide.unsafe_ptr().bitcast[UInt8](), count * 8)
    _ = len(values)
    return _xc_array(flat, shape, "<i8", "q", context)


def seq_device(word: PythonObject, who: String, context: PythonObject, b: PythonObject) raises -> FunctionDevice:
    """The `device` of a call, admitted once before any work: every operation of the family has both columns."""
    return function_device_admit(word, who, True, True, context, b)


def seq_image(device: FunctionDevice, context: PythonObject, who: String, b: PythonObject) raises -> PythonObject:
    """The image that runs a request, decided once per call: None for the host column (an explicit device="cpu"
    beside a GPU set, or a CPU-only installation, whose context holds no GPU image), else the GPU image
    `_mojolearn_x_seqmc` connected at import (python/mojolearn/_seqmc_door.py). A GPU installation whose GPU image
    did not load refuses in words; the call never runs the host column in its place."""
    if device.host_beside:
        return PythonObject(None)
    var image = py_get(context, PythonObject("seqmc_gpu_image"), PythonObject(None))
    if image is None:
        return image
    if py_type(image) is b.str:
        raise Error("ImportError: " + who + " needs the compiled GPU binding _mojolearn_x_seqmc: " + String(image))
    return image


def seq_run(image: PythonObject, words: Words) raises:
    """RUN of a request: on the host cores with the GIL released, or the GPU image's typed table
    (`x_seqmc_native_api_v1`, operation 0, seqmc/native_entry.mojo) with the GIL released, connected once per process
    (a hit is one entry read and one identity compare); its refusal propagates in its own words. Lane typed-core-L8
    wave 5: was the by-name `x_seqmc_run` export called with two boxed integers, which returned its error text."""
    if image is None:
        var failure = String("")
        with GILReleased(Python()):
            try:
                run_host(words.address(), words.count())
            except error:
                failure = String(error)
        if failure != "":
            raise Error(failure)
        return
    var provider = neural_descriptor_connect_once(image, "x_seqmc_native_api_v1", String(SEQMC_NATIVE_ABI),
                                                  SEQMC_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, SEQMC_OP_DEVICE_RUN, [words.address()], [words.count()],
                                  List[Float64]())
    _ = words.count()  # the words were read in place by the entry above


def seq_float(value: PythonObject, who: String, name: String, b: PythonObject) raises -> Float64:
    """A scalar parameter as float64; anything else (an array, None) is refused in words."""
    try:
        return Float64(py=py_call(b.float, value))
    except:
        raise Error("ValueError: " + who + ": " + name + " must be a number")


def seq_int(value: PythonObject, who: String, name: String, b: PythonObject) raises -> Int:
    var v = seq_float(value, who, name, b)
    var iv = Int(v)
    if Float64(iv) != v:
        raise Error("ValueError: " + who + ": " + name + " must be an integer")
    return iv


def seq_seed(value: PythonObject, who: String, b: PythonObject) raises -> Int:
    """`random_state`: None is 0; a non-negative integer is the stream's seed. A NumPy RandomState or Generator is
    refused: the draws are a counter-based stream keyed by an integer (the same words on every device)."""
    if value is None:
        return 0
    if py_type(value) is not b.int and py_type(value) is not b.bool:
        var name = String(py_type(value).__name__)
        if name == "RandomState" or name == "Generator":
            raise Error("ValueError: " + who + ": random_state must be None or an integer; the draws come from a "
                        + "counter-based stream keyed by that integer, not from a NumPy generator")
    var seed = seq_int(value, who, "random_state", b)
    if seed < 0:
        raise Error("ValueError: " + who + ": random_state must be non-negative")
    return seed
