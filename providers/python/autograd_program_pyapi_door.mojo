# SPDX-License-Identifier: Apache-2.0
# Array ownership at the native Python binding boundary. NumPy is used only
# to allocate returned ABI buffers; conversion and every computed value use
# the executor. No user callbacks drive execution, epochs or batches.
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_setitem, py_type, py_contains
from bindings.cpython_borrowed_unpack import borrowed_type_word as p3_type_word
from bindings.cpython_borrowed_pack import borrowed_item as p3_item
from bindings.py_cpython_table import cpython_table
from std.python._cpython import PyObjectPtr
from std.memory import unsafe_memcpy
from std.time import perf_counter_ns
from sequence.exec_trait import Exec
from providers.python.autograd_execution_profile_pyapi_pack import execution_profile_object
from sequence.ops import FP
from core.cast_in import CastIn, cast_in_kind, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_BOOL
from providers.python.borrowed_buffer_pyapi_unpack import AdmittedBorrowedBuffer
from autograd.rankn import ShapeN
from providers.python.autograd_program_arrays_pyapi_door import output_array, output_array_dims, is_ndarray, is_integer_input, uint64_input, program_native_input, program_admit_value, program_numeric_scalar, program_builtin_types
from autograd.program_io import ProgramInput, HostArray
from autograd.program_entries import program_execute_prepare, program_execute_run, program_fit_parameters, program_fit_native, program_fit_source
from autograd.program_entries import program_fit_extras  # scvi-2
from autograd.program_runtime import FitExtras  # scvi-2
from providers.python.batch_source_pyapi_door import batch_source_spec, batch_source_position_out, batch_source_held
from providers.python.autograd_program_arrays_pyapi_door import host_arrays_py, output_array_unfilled
from autograd.ops_api import ops_session
from autograd.program import OpsProgram, PROGRAM_IN_IDS, same_shape, shape_text
from autograd.program_tools import ProgramTrace, program_op_name
from autograd.program_optimize import ProgramOptimization, program_optimize
from providers.python.autograd_pyapi_door import _dims_out
from providers.python.autograd_import_metadata_pyapi_door import imported_program_snapshot
from providers.python.autograd_host_provider_pyapi_unpack import imported_host_provider_request
from autograd.program_host_request import NativeProgramHostRun
# wave 8 run split: the typed halves of this file's input readers and fit
# options live in autograd/autograd_program_run.mojo.
from autograd.autograd_program_run import (
    _buffer_kind, _SequenceWords, _imported_session_dims, array_input_layout, program_sequence_input,
    imported_sequence_input, program_fit_loss_kind,
)


def _array_input_buffer(a: PythonObject, what: String, mut out_src: CastIn, mut out_shape: ShapeN) raises -> Bool:
    """`array_input` from ONE PyObject_GetBuffer (row N143: about a dozen
    attribute reads and an `__array_interface__` dict per input). False
    leaves the outputs untouched: the caller takes the attribute path."""
    var address = 0
    var itemsize = 0
    var kind = -1
    var dims_in = List[Int]()
    var steps = List[Int]()
    try:
        var pin = AdmittedBorrowedBuffer(a)
        kind = _buffer_kind(pin.format, pin.layout.value().itemsize)
        address = pin.layout.value().address
        itemsize = pin.layout.value().itemsize
        dims_in = pin.layout.value().shape.copy()
        steps = pin.layout.value().strides.copy()
        # An ndarray's storage lives as long as the array (the caller holds
        # it through the synchronous upload), as with the former address read.
        pin.release()
    except:
        return False
    return array_input_layout(kind, address, itemsize, dims_in, steps, what, out_src, out_shape)


def array_input(a: PythonObject, what: String) raises -> Tuple[CastIn, ShapeN]:
    var fast_src = CastIn(0, CAST_KIND_FLOAT, 4, 1, 1, 4, 4)
    var fast_shape = ShapeN.of([1, 1])
    if _array_input_buffer(a, what, fast_src, fast_shape):
        return (fast_src, fast_shape)
    var nd = Int(py=a.ndim)
    if nd > 8:
        raise Error("ValueError: tensor rank must be at most 8")
    if Int(py=a.size) == 0:
        raise Error("ValueError: input must not be empty")
    var shape = a.shape
    var strides = a.strides
    var dtype = a.dtype
    var dims = List[Int]()
    if nd == 0:
        dims.append(1)
        dims.append(1)
    elif nd == 1:
        dims.append(Int(py=shape[0]))
        dims.append(1)
    else:
        for k in range(nd):  # driver-loop: over rank metadata (at most eight axes); small-loop(nd: input tensor rank): shape metadata, not array elements
            dims.append(Int(py=shape[k]))
    var sh = ShapeN.of(dims)
    var size = Int(py=a.itemsize)
    if not Bool(py=dtype.isnative):
        raise Error("TypeError: " + what + " must be in native byte order")
    var kind: Int
    try:
        kind = cast_in_kind(Int(py=dtype.num), size, what)
    except error:
        raise Error("TypeError: " + String(error))
    var s0 = sh.cols() * size
    var s1 = size
    if nd == 1:
        s0 = Int(py=strides[0])
    elif nd == 2:
        s0 = Int(py=strides[0])
        s1 = Int(py=strides[1])
    elif nd > 2 and not Bool(py=a.flags.c_contiguous):
        raise Error("ValueError: " + what + ": tensors above rank two must be C-contiguous")
    var src = CastIn(Int(py=a.__array_interface__["data"][0]), kind, size, sh.rows(), sh.cols(), s0, s1)
    src.check(what)
    return (src, sh)


def _sequence_words() raises -> _SequenceWords:
    var b = native_loaded_module("builtins")
    return _SequenceWords(Int(b.list._obj_ptr), Int(b.tuple._obj_ptr), Int(b.int._obj_ptr),
                          Int(b.float._obj_ptr), Int(b.bool._obj_ptr))


def _leaf_f64(raw: PyObjectPtr, words: _SequenceWords) raises -> Float64:
    """One leaf as float64: an exact int, float or bool by its C slot
    (PyFloat_AsDouble), any other admitted scalar as before."""
    var word = p3_type_word(raw)
    if word == words.float_word or word == words.int_word or word == words.bool_word:
        var v = cpython_table()[].PyFloat_AsDouble(raw)
        if v == -1.0:
            if cpython_table()[].PyErr_Occurred():
                ref cpy = Python().cpython()
                raise cpy.unsafe_get_error()
        return v
    if word == words.list_word or word == words.tuple_word:
        raise Error("ValueError: program input sequences must be rectangular")
    var a = PythonObject(from_borrowed=raw)
    if not program_numeric_scalar(a):
        raise Error("TypeError: program inputs require native numeric scalars without conversion hooks")
    return Float64(py=a)


def _leaf_i64(raw: PyObjectPtr, words: _SequenceWords) raises -> Int64:
    """One leaf as an int64 id: an exact int by its C slot
    (PyLong_AsLongLong), any other admitted integer scalar as before."""
    var word = p3_type_word(raw)
    if word == words.int_word:
        var v = cpython_table()[].PyLong_AsLongLong(raw)
        if v == -1:
            if cpython_table()[].PyErr_Occurred():
                ref cpy = Python().cpython()
                raise cpy.unsafe_get_error()
        return v
    if word == words.list_word or word == words.tuple_word:
        raise Error("ValueError: program input sequences must be rectangular")
    var a = PythonObject(from_borrowed=raw)
    if not program_numeric_scalar(a):
        raise Error("TypeError: program inputs require native numeric scalars without conversion hooks")
    if not is_integer_input(a):
        raise Error("TypeError: program ids must be integers")
    return Int64(py=a)


def _leaf_into(raw: PyObjectPtr, slot: Int, integer: Bool, mut values: List[Float64], mut ids: List[Int64],
               words: _SequenceWords) raises:
    """One leaf into its slot of the typed buffer."""
    if integer:
        ids[slot] = _leaf_i64(raw, words)
    else:
        values[slot] = _leaf_f64(raw, words)


def _sequence_fill(c: PythonObject, level: Int, dims: List[Int], integer: Bool, mut pos: Int,
                   mut values: List[Float64], mut ids: List[Int64], words: _SequenceWords) raises:
    """Fill the leaves under the container `c` at `level`, in C order, into
    their slots from `pos`."""
    var word = p3_type_word(c._obj_ptr)
    if word != words.list_word and word != words.tuple_word:
        raise Error("ValueError: program input sequences must be rectangular")
    var is_tuple = word == words.tuple_word
    var n = len(c)
    if n != dims[level]:
        raise Error("ValueError: program input sequences must be rectangular")
    # The user's Python list input is read on the host once (Python objects
    # never reach a device, and a kernel file cannot read them): one borrowed
    # C read per nested container, and one borrowed C read and one C
    # conversion per leaf, straight into the typed buffer. Main's recorded
    # input-step debt (tools/hooks/compute_in_shells_baseline.txt).
    var inner = level + 1 < len(dims)
    for k in range(n):  # cpu-route: Python objects marshaled one element at a time before the runtime
        if inner:
            _sequence_fill(PythonObject(from_borrowed=p3_item(c, k, is_tuple)), level + 1, dims, integer, pos,
                           values, ids, words)
        else:
            _leaf_into(p3_item(c, k, is_tuple), pos + k, integer, values, ids, words)
    if not inner:
        pos += n
    _ = c  # keep the container alive through the borrowed reads above


def _sequence_values(a: PythonObject, depth: Int, mut dims: List[Int],
                     mut values: List[Float64], mut ids: List[Int64], integer: Bool, mut leaf_depth: Int) raises:
    """A nested list / tuple of Python scalars (or one scalar) as ONE typed
    flat buffer: the shape is read down the first element of each level, the
    float64 or int64 output is sized once (uninitialised), and every leaf is
    read borrowed from the exact containers' C storage and converted by its C
    slot straight into its slot (lane p2-labels-lists-arrays; the former walk
    recursed once per element through a boxed subscript and grew its list by
    append). Serial by nature: each read is a CPython C call made under the
    GIL; the data then moves as one buffer."""
    if depth != 0 or len(dims) != 0:
        raise Error("ValueError: program input sequences are read from the top level")
    var words = _sequence_words()
    var total = 1
    var probe = a
    while True:  # driver-loop: down the first element of each level (the input's rank, at most eight)
        var word = p3_type_word(probe._obj_ptr)
        if word != words.list_word and word != words.tuple_word:
            break
        var n = len(probe)
        if len(dims) >= 8 or n == 0:
            raise Error("ValueError: program input sequences must be nonempty and have rank at most eight")
        dims.append(n)
        total *= n
        probe = PythonObject(from_borrowed=p3_item(probe, 0, word == words.tuple_word))
    leaf_depth = len(dims)
    if integer:
        ids = List[Int64](unsafe_uninit_length=total)
    else:
        values = List[Float64](unsafe_uninit_length=total)
    if len(dims) == 0:
        if integer:
            ids[0] = _leaf_i64(a._obj_ptr, words)
        else:
            values[0] = _leaf_f64(a._obj_ptr, words)
        return
    var pos = 0
    _sequence_fill(a, 0, dims, integer, pos, values, ids, words)


def program_input(value: PythonObject, integer: Bool) raises -> ProgramInput:
    """A typed ProgramInput from an array (its descriptor) or a nested
    sequence of Python scalars (converted once, owned by the result)."""
    var a = program_native_input(value)
    var values = List[Float64]()
    var ids = List[Int64]()
    if is_ndarray(a):
        var parsed = array_input(a, "numeric program input")
        if integer and parsed[0].kind != CAST_KIND_SIGNED and parsed[0].kind != CAST_KIND_UNSIGNED:
            raise Error("TypeError: program input holds ids and must be integers (an integer array)")
        return ProgramInput(parsed[0], parsed[1], values^, ids^)
    var dims = List[Int]()
    var leaf_depth = -1
    _sequence_values(a, 0, dims, values, ids, integer, leaf_depth)
    return program_sequence_input(dims^, values^, ids^, integer)


def program_inputs(p: OpsProgram, arrays: PythonObject, dynamic: Bool, variable_rank: Bool = False) raises -> List[ProgramInput]:
    # The public varargs arrive as an exact tuple; raw packed callers must
    # also use an ordinary container, before length/index protocols are read.
    var cls = py_type(arrays)
    var types = program_builtin_types()  # lane fix-wave2-leftovers: no throwaway tuple/list per call
    if cls is not types[].tuple_type and cls is not types[].list_type:
        raise Error("TypeError: program inputs require a native tuple or list")
    var count = len(arrays)
    if count != p.n_in:
        raise Error("ValueError: this program takes " + String(p.n_in) + " input arrays, got " + String(count))
    var out = List[ProgramInput]()
    for k in range(p.n_in):  # driver-loop: over input descriptors, owners retained through replay
        var item = program_input(arrays[k], p.in_kinds[k] == PROGRAM_IN_IDS)
        if (dynamic and not variable_rank and item.shape.ndim != p.in_shapes[k].ndim) or (not dynamic and not same_shape(item.shape, p.in_shapes[k])):
            raise Error("ValueError: input " + String(k) + " must keep its captured "
                        + ("rank" if dynamic else "shape") + " " + shape_text(p.in_shapes[k])
                        + "; got " + shape_text(item.shape))
        out.append(item^)
    return out^


def _dict() raises -> PythonObject:
    return native_loaded_module("builtins").dict()


def _result(arrays: PythonObject) raises -> PythonObject:
    if len(arrays) == 1:
        return arrays[0]
    return py_call(native_loaded_module("builtins").tuple, arrays)


def _optimization_object(plan: ProgramOptimization) raises -> PythonObject:
    var out = _dict()
    py_setitem(out, "schema", "mojolearn-graph-passes/1")
    py_setitem(out, "scope", "inference only; original graph and derivative order unchanged")
    py_setitem(out, "storage_reuse", False)
    py_setitem(out, "rewritten_relu_elements_before", plan.relu_elements_before)
    py_setitem(out, "rewritten_relu_elements_after", plan.relu_elements_after)
    py_setitem(out, "liveness_scope", "logical values only; tape owns aliases and storage")
    var passes = Python.list()
    for k in range(len(plan.pass_names)):  # driver-loop: over graph transformation report
        var row = _dict()
        py_setitem(row, "name", plan.pass_names[k])
        py_setitem(row, "nodes_before", plan.before[k])
        py_setitem(row, "nodes_after", plan.after[k])
        py_setitem(row, "rewrites", plan.rewrites[k])
        _ = py_call(passes.append, row)
    py_setitem(out, "passes", passes)
    var origins = Python.list()
    for k in range(len(plan.source_nodes)):  # driver-loop: over source node provenance
        _ = py_call(origins.append, PythonObject(plan.source_nodes[k]))
    py_setitem(out, "source_nodes", origins)
    var liveness = Python.list()
    for k in range(len(plan.last_use)):  # driver-loop: over logical reference use metadata
        var row = _dict()
        py_setitem(row, "value", k)
        py_setitem(row, "last_use", plan.last_use[k])
        py_setitem(row, "uses", plan.uses[k])
        _ = py_call(liveness.append, row)
    py_setitem(out, "liveness", liveness)
    return out


# Lane restore-executor-fast-run (2026-11-13): the fixed-shape Program.run
# (and Session.run) route is again the 0.8.55 one, `OpsSession.run_program`
# (autograd/ops_api.mojo): inputs uploaded into the session's retained
# scratch tape (capacity kept per program and shape, no zero fill, no
# alloc/free per run), the PreparedInferenceReplay cached on the program's
# slot, no OpsProgram copy, and each output downloaded straight into the
# caller's array. fb75472a87 (2026-10-20) had folded this run onto
# `program_execute_run` (autograd/program_entries.mojo: zero-filled input
# alloc + free per run, two OpsProgram copies, a fresh PreparedProgramReplay
# and a host staging copy per output) with no A/B. Board cell program-run NV
# 1.04 ms (0.8.55) -> 1.19 (0.8.66) -> 1.70 (candidate 4c2340386abc, 1.63x;
# Program.run itself 0.761 ms on the L40S, nv-profile-program2.log); AMD
# MI300X 1.25 (0.8.55), MI325X 0.60 (candidate). Same `_program_op` replay
# and kernels on both routes: no bit change. dynamic_shapes, optimize and
# profile keep program_execute_run. The B arm (every Program.run on
# program_execute_run, the whole former chain) lost A/B abn9 and is deleted
# (second tombstone below).
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (unmeasured B arm: the former program_execute_run chain; EXP:2394 RESTORED the run_program route as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at a435c824c4.
# Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (B arm loses: every fixed-shape Program.run on program_execute_run; A/B abn9 NVIDIA L40S, program-run 0.551 -> 0.603 ms, 1.10 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
# Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.fx-verdicts7.patch; record in docs/TOMBSTONES.md.


def _program_run_fixed[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, owner_sid: Int, arrays: PythonObject,
) raises -> PythonObject:
    # The same admission, in the same order, as program_execute_prepare.
    if owner_sid != sid:
        raise Error("program must be a Program of this session")
    var s = ops_session[E, KIND](sid)
    var pi = s[]._program_index(pid)
    if s[].tape.is_recording():
        raise Error("program execution requires an inference session")
    # Exact captured shapes (program_inputs, as the entry route), read from
    # the session's program in place: no OpsProgram copy.
    var inputs = program_inputs(s[].programs[pi], arrays, False)
    var srcs = List[CastIn]()
    for k in range(len(inputs)):  # driver-loop: over program input descriptors
        srcs.append(inputs[k].src)
    var outs = Python.list()
    var dsts = List[FP]()
    var n_out = len(s[].programs[pi].out_shapes)
    for k in range(n_out):  # driver-loop: over program outputs, one result array each
        var made = output_array_unfilled(s[].programs[pi].out_shapes[k])
        var array = made[0]
        dsts.append(FP(unsafe_from_address=made[1]))
        _ = py_call(outs.append, array)
    s[].run_program(pid, srcs, dsts)
    _ = inputs^  # scalar-sequence owners stay alive through the upload
    _ = arrays  # retain original external buffer owners until native replay returns
    _ = outs  # destinations stay pinned until every download completed
    return _result(outs)


def ops_program_execute_py[E: Exec & Movable & Deinitable, KIND: Int](
    sid: PythonObject, pid: PythonObject, owner_sid: PythonObject, arrays: PythonObject,
    dynamic_shapes: PythonObject, optimize: PythonObject, profile: PythonObject,
) raises -> PythonObject:
    var sid_i = Int(py=sid)
    var profiled = Bool(py=profile)
    # TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (unmeasured B arm: the former program_execute_run chain; EXP:2394 RESTORED the run_program route as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at a435c824c4.
    # Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.patch; record in docs/TOMBSTONES.md.
    # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
    # TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (B arm loses: every fixed-shape Program.run on program_execute_run; A/B abn9 NVIDIA L40S, program-run 0.551 -> 0.603 ms, 1.10 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
    if not profiled and not Bool(py=optimize) and not Bool(py=dynamic_shapes):
        return _program_run_fixed[E, KIND](sid_i, Int(py=pid), Int(py=owner_sid), arrays)
    var plan = program_execute_prepare[E, KIND](sid_i, Int(py=pid), Int(py=owner_sid), Bool(py=optimize), profiled)
    # Native ABI shape policy: bool preserves the existing fixed-rank
    # dynamic contract; integer 2 selects compatibility checked at each node.
    # Every operation still validates its own rank/axes/parameter constraints.
    var variable_rank = is_integer_input(dynamic_shapes) and Int(py=dynamic_shapes) == 2
    var inputs = program_inputs(plan.program, arrays, Bool(py=dynamic_shapes), variable_rank)
    var r = program_execute_run[E, KIND](sid_i, plan, inputs^, profiled)
    _ = arrays  # retain original external buffer owners until native replay returns
    var result = host_arrays_py(r.outputs)
    if not profiled:
        return _result(result)
    var s = ops_session[E, KIND](sid_i)
    var report = _dict()
    py_setitem(report, "executor", execution_profile_object(r.executor))
    py_setitem(report, "optimization", _optimization_object(plan.optimization))
    py_setitem(report, "timing", "host enqueue and synchronized wait; profiling serializes the queue")
    py_setitem(report, "original_nodes", plan.original_nodes)
    py_setitem(report, "executed_nodes", plan.program.n_nodes())
    py_setitem(report, "input_logical_bytes", r.upload_bytes)
    py_setitem(report, "input_device_bytes", r.input_bytes)
    py_setitem(report, "output_bytes", r.download_bytes)
    py_setitem(report, "parameter_bytes", r.parameter_bytes)
    py_setitem(report, "peak_tape_reserved_bytes", s[].program_trace.peak_tape_bytes)
    py_setitem(report, "upload_and_cast_ns", r.upload_ns)
    py_setitem(report, "download_and_allocate_ns", r.download_ns)
    py_setitem(report, "node_sync_count", s[].program_trace.sync_count)
    py_setitem(report, "node_sync_ns", s[].program_trace.sync_ns)
    var rows = Python.list()
    for j in range(len(s[].program_trace.nodes)):  # driver-loop: over diagnostic rows
        var row = _dict()
        py_setitem(row, "node", s[].program_trace.nodes[j])
        py_setitem(row, "source_node", plan.optimization.source_nodes[s[].program_trace.nodes[j]])
        py_setitem(row, "op", program_op_name(s[].program_trace.codes[j]))
        py_setitem(row, "shape", s[].program_trace.shapes[j])
        py_setitem(row, "output_bytes", s[].program_trace.output_bytes[j])
        py_setitem(row, "enqueue_ns", s[].program_trace.enqueue_ns[j])
        py_setitem(row, "wait_ns", s[].program_trace.wait_ns[j])
        _ = py_call(rows.append, row)
    py_setitem(report, "nodes", rows)
    var out = _dict()
    py_setitem(out, "outputs", _result(result))
    py_setitem(out, "profile", report)
    return out


# TOMBSTONE: the ops_* per-op session doors and lamb_step_py (dead native entries: reached only through their deleted exports) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch


def ops_program_inspect_py[E: Exec & Movable & Deinitable, KIND: Int](
    sid: PythonObject, pid: PythonObject, optimize: PythonObject,
) raises -> PythonObject:
    var s = ops_session[E, KIND](Int(py=sid))
    var p = s[].program(Int(py=pid))
    var original_nodes = p.n_nodes()
    var optimization = program_optimize(p, Bool(py=optimize))
    p = optimization.program.copy()
    var report = _dict()
    py_setitem(report, "original_nodes", original_nodes)
    py_setitem(report, "nodes_removed", original_nodes - p.n_nodes())
    py_setitem(report, "input_shapes", _dims_out(p.in_shapes))
    py_setitem(report, "output_shapes", _dims_out(p.out_shapes))
    py_setitem(report, "parameter_shapes", _dims_out(p.param_shapes))
    py_setitem(report, "optimization", "structural_pass_pipeline" if Bool(py=optimize) else "none")
    py_setitem(report, "pass_report", _optimization_object(optimization))
    var rows = Python.list()
    for k in range(p.n_nodes()):  # driver-loop: over graph node metadata
        var row = _dict()
        py_setitem(row, "node", k)
        py_setitem(row, "source_node", optimization.source_nodes[k])
        py_setitem(row, "value", p.n_in + k)
        py_setitem(row, "op", program_op_name(p.code[k]))
        py_setitem(row, "code", p.code[k])
        var args = Python.list()
        var ints = Python.list()
        var floats = Python.list()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over input refs
            _ = py_call(args.append, PythonObject(p.args[j]))
        for j in range(p.i_at[k], p.i_at[k + 1]):  # driver-loop: over integer attributes
            _ = py_call(ints.append, PythonObject(p.ints[j]))
        for j in range(p.f_at[k], p.f_at[k + 1]):  # driver-loop: over float attributes
            _ = py_call(floats.append, PythonObject(p.fs[j]))
        py_setitem(row, "inputs", args)
        py_setitem(row, "integers", ints)
        py_setitem(row, "floats", floats)
        _ = py_call(rows.append, row)
    py_setitem(report, "nodes", rows)
    var outputs = Python.list()
    for k in range(len(p.outs)):  # driver-loop: over output refs
        _ = py_call(outputs.append, PythonObject(p.outs[k]))
    py_setitem(report, "outputs", outputs)
    return report


def _integer(v: PythonObject, what: String, low: Int) raises -> Int:
    if not is_integer_input(v):
        raise Error("TypeError: " + what + " must be an integer")
    var value = Int(py=v)
    if value < low:
        raise Error("ValueError: " + what + " must be >= " + String(low))
    return value


def fit_stop_options(options: PythonObject) raises -> Tuple[Float32, Int]:
    """Program.fit's stopping options (lane x1b), options[8] `tol` and
    options[9] `n_iter_no_change` when the tuple carries them: tol None is
    no criterion (n_iter_no_change 0, every epoch runs)."""
    if len(options) < 10 or options[8] is None:
        return (Float32(0.0), 0)
    return (Float32(py=options[8]), _integer(options[9], "n_iter_no_change", 1))


def ops_program_fit_native_py[E: Exec & Movable & Deinitable, KIND: Int](
    sid: PythonObject, pid: PythonObject, arrays: PythonObject, targets: PythonObject,
    optimizer: PythonObject, parameters: PythonObject, loss: PythonObject,
    epochs: PythonObject, batch_size: PythonObject, shuffle: PythonObject,
    seed: PythonObject, delta: PythonObject,
    condition_id: Int = 0, otherwise_id: Int = 0,
    tol: Float32 = Float32(0.0), n_iter_no_change: Int = 0,
) raises -> PythonObject:
    # One public binding call owns option parsing as well as the entire
    # upload/shuffle/batch/backward/update path. Old packed ABI stays usable.
    var s = ops_session[E, KIND](Int(py=sid))
    var p = s[].program(Int(py=pid))
    var kind = program_fit_loss_kind(String(py=loss))
    var b = native_loaded_module("builtins")
    var no_target = targets is None
    if (kind == 0) != no_target:
        raise Error("ValueError: omit targets only when loss='output'")
    var count = _integer(epochs, "epochs", 1)
    var batch = _integer(batch_size, "batch_size", 1)
    var opt = _integer(optimizer, "optimizer", 1)
    var seed_word = uint64_input(seed, "seed")
    var explicit = parameters is not None
    var selected = List[Int]()
    if explicit:
        if is_integer_input(parameters):
            selected.append(_integer(parameters, "parameter", 1))
        else:
            # Exact native sequences/arrays only; an Array is unwrapped before
            # len/index so its Python convenience methods never run here.
            var selected_values = program_native_input(parameters)
            for k in range(len(selected_values)):  # driver-loop: over selected model parameters; small-loop(selected_values: selected parameter handles): argument parsing, no data
                selected.append(_integer(selected_values[k], "parameter", 1))
    var params = program_fit_parameters[E, KIND](Int(py=sid), Int(py=pid), otherwise_id, explicit, selected)
    var owners = program_inputs(p, arrays, True)
    var target_owners = List[ProgramInput]()
    if kind != 0:
        target_owners.append(program_input(targets, False))
    var curve = output_array(ShapeN.of([count]))
    var branches = program_fit_native[E, KIND](
        Int(py=sid), Int(py=pid), owners^, target_owners^, kind, Float32(py=delta), opt, params, count, batch,
        Bool(py=shuffle), seed_word, FP(unsafe_from_address=Int(py=curve.__array_interface__["data"][0])),
        condition_id, otherwise_id, tol, n_iter_no_change,
    )
    _ = arrays  # descriptors borrow external inputs through the whole native fit
    _ = targets
    var ran = branches[2]
    var out = Python.list()
    if ran < count:
        # an early stop: the curve of the epochs that ran (a view, no copy)
        _ = py_call(out.append, curve[py_call(b.slice, PythonObject(0), PythonObject(ran))])
    else:
        _ = py_call(out.append, curve)
    _ = curve
    _ = py_call(out.append, PythonObject(ran))
    if condition_id > 0:
        var counts = b.dict()
        py_setitem(counts, "true", branches[0])
        py_setitem(counts, "false", branches[1])
        _ = py_call(out.append, counts)
    return out


def ops_program_fit_extras_py[E: Exec & Movable & Deinitable, KIND: Int](
    sid: PythonObject, pid: PythonObject, arrays: PythonObject, targets: PythonObject,
    optimizer: PythonObject, parameters: PythonObject, loss: PythonObject,
    epochs: PythonObject, batch_size: PythonObject, shuffle: PythonObject,
    seed: PythonObject, delta: PythonObject, tol: Float32, n_iter_no_change: Int,
    extra: PythonObject, val_pid: Int,
) raises -> PythonObject:
    """Program.fit with schedule= and / or validation= (lane scvi-2): UNPACK `extra` = (schedule, validation,
    validation_targets, validation_program, check_val_every_n_epoch) (python/mojolearn/ops.py Program.fit) into a
    FitExtras, RUN `program_fit_extras`, PACK [curve, epochs run, validation curve or None]. `schedule` is
    (parameter, start, end, warmup, 'epoch' | 'step'); `validation` one held-out array per program input."""
    var s = ops_session[E, KIND](Int(py=sid))
    var p = s[].program(Int(py=pid))
    var kind = program_fit_loss_kind(String(py=loss))
    var b = native_loaded_module("builtins")
    if (kind == 0) != (targets is None):
        raise Error("ValueError: omit targets only when loss='output'")
    var count = _integer(epochs, "epochs", 1)
    var batch = _integer(batch_size, "batch_size", 1)
    var opt = _integer(optimizer, "optimizer", 1)
    var seed_word = uint64_input(seed, "seed")
    var explicit = parameters is not None
    var selected = List[Int]()
    if explicit:
        if is_integer_input(parameters):
            selected.append(_integer(parameters, "parameter", 1))
        else:
            var selected_values = program_native_input(parameters)
            for k in range(len(selected_values)):  # small-loop(selected_values: selected parameter handles): argument parsing, no data
                selected.append(_integer(selected_values[k], "parameter", 1))
    var params = program_fit_parameters[E, KIND](Int(py=sid), Int(py=pid), 0, explicit, selected)
    var extras = FitExtras()
    var schedule = extra[0]
    if schedule is not None:
        # lane audit-python: admitted by exact type before any read, so a callable or a custom sequence is refused
        # by name and never invoked (no Python runs inside the native call)
        if py_type(schedule) is not b.tuple and py_type(schedule) is not b.list:
            raise Error("TypeError: Program.fit schedule takes the tuple (parameter, start, end, warmup, 'epoch' or "
                        "'step'); a Python callable or object schedule is not run")
        if len(schedule) != 5:
            raise Error("ValueError: Program.fit schedule must be (parameter, start, end, warmup, 'epoch' or 'step')")
        extras.schedule_param = _integer(schedule[0], "schedule parameter", 1)
        extras.schedule_start = Float64(py=schedule[1])
        extras.schedule_end = Float64(py=schedule[2])
        extras.schedule_warmup = _integer(schedule[3], "schedule warmup", 0)
        var unit = String(py=schedule[4])
        if unit != "epoch" and unit != "step":
            raise Error("ValueError: Program.fit schedule unit must be 'epoch' or 'step'")
        extras.schedule_steps = unit == "step"
        # a scheduled tensor is never trained: drop it from the default parameter list (an explicit list that
        # names it is refused by the loop)
        if not explicit:
            var kept = List[Int]()
            for k in range(len(params)):  # small-loop(params: the program's parameter handles): admission, no data
                if params[k] != extras.schedule_param:
                    kept.append(params[k])
            params = kept^
    var owners = program_inputs(p, arrays, True)
    var target_owners = List[ProgramInput]()
    if kind != 0:
        target_owners.append(program_input(targets, False))
    var val_owners = List[ProgramInput]()
    var val_target_owners = List[ProgramInput]()
    var validation = extra[1]
    var curve = output_array(ShapeN.of([count]))
    var val_curve = PythonObject(None)
    if validation is not None:
        val_owners = program_inputs(p, validation, True)
        if kind != 0:
            if extra[2] is None:
                raise Error("ValueError: Program.fit validation with a named loss needs validation_targets")
            val_target_owners.append(program_input(extra[2], False))
        extras.val_program = val_pid
        extras.val_every = _integer(extra[4], "check_val_every_n_epoch", 1)
        val_curve = output_array(ShapeN.of([count]))
        extras.val_curve = Int(py=val_curve.__array_interface__["data"][0])
    var ran = program_fit_extras[E, KIND](
        Int(py=sid), Int(py=pid), owners^, target_owners^, val_owners^, val_target_owners^, kind, Float32(py=delta),
        opt, params, count, batch, Bool(py=shuffle), seed_word,
        FP(unsafe_from_address=Int(py=curve.__array_interface__["data"][0])), tol, n_iter_no_change, extras,
    )
    _ = arrays  # descriptors borrow external inputs through the whole native fit
    _ = targets
    _ = extra
    var done = ran[2]
    var sl = py_call(b.slice, PythonObject(0), PythonObject(done))
    var out = Python.list()
    _ = py_call(out.append, curve[sl] if done < count else curve)
    _ = py_call(out.append, PythonObject(done))
    if val_curve is None:
        _ = py_call(out.append, PythonObject(None))
    else:
        _ = py_call(out.append, val_curve[sl] if done < count else val_curve)
    return out


def ops_program_fit_source_py[E: Exec & Movable & Deinitable, KIND: Int](
    sid: PythonObject, pid: PythonObject, source: PythonObject, steps: PythonObject, targets: PythonObject,
    optimizer: PythonObject, parameters: PythonObject, loss: PythonObject, epochs: PythonObject,
    delta: PythonObject, condition_id: Int, otherwise_id: Int, tol_given: Bool, batch_size: PythonObject,
    shuffle: PythonObject, seed: PythonObject,
) raises -> PythonObject:
    """Program.fit(source=) (lane batch-source): UNPACK the source handle and the options, RUN
    `program_fit_source` on the handle's opened source (kept on its native owner across calls, lane fr2-followups),
    PACK the curve, the epochs run and the source's consumed position (written back to the
    handle). The batches, their size, order and padding are the source's: arrays and targets must be omitted, and
    a batch_size, shuffle or seed that is neither the fit's default (not given) nor the source's own value is
    refused by name (lane fable-review-2: they were read by nobody, so `fit(source=src, batch_size=64)` trained
    the source's batches without a word)."""
    if targets is not None:
        raise Error("ValueError: Program.fit(source=) takes its targets from the source (target='targets'); omit targets")
    if tol_given:
        raise Error("ValueError: Program.fit(source=) does not take tol: pass tol=None")
    var kind = program_fit_loss_kind(String(py=loss))
    var count = _integer(epochs, "epochs", 1)
    var opt = _integer(optimizer, "optimizer", 1)
    var max_steps = 0 if steps is None else _integer(steps, "steps", 1)
    var explicit = parameters is not None
    var selected = List[Int]()
    if explicit:
        if is_integer_input(parameters):
            selected.append(_integer(parameters, "parameter", 1))
        else:
            var selected_values = program_native_input(parameters)
            for k in range(len(selected_values)):  # small-loop(selected_values: selected parameter handles): argument parsing, no data
                selected.append(_integer(selected_values[k], "parameter", 1))
    var params = program_fit_parameters[E, KIND](Int(py=sid), Int(py=pid), otherwise_id, explicit, selected)
    var spec = batch_source_spec(source)
    # Program.fit's defaults (python/mojolearn/ops.py: batch_size=32, shuffle=True, seed=0) mean "not given"
    var fit_batch = _integer(batch_size, "batch_size", 1)
    if fit_batch != 32 and fit_batch != spec.batch:
        raise Error("ValueError: Program.fit(source=) trains the source's batches (BatchSource(batch_size="
                    + String(spec.batch) + ")); omit batch_size or open the source with batch_size="
                    + String(fit_batch))
    if not Bool(py=shuffle) and spec.shuffle:
        raise Error("ValueError: Program.fit(source=) trains in the source's order (BatchSource(shuffle=True)); "
                    + "omit shuffle or open the source with shuffle=False")
    var fit_seed = uint64_input(seed, "seed")
    if fit_seed != 0 and fit_seed != spec.seed:
        raise Error("ValueError: Program.fit(source=) draws its order from the source's seed (BatchSource(seed="
                    + String(spec.seed) + ")); omit seed or open the source with that seed")
    var curve = output_array(ShapeN.of([count]))
    # the handle's opened source, built once and kept across calls (batch_source_pyapi_door.mojo THE OWNER)
    var src = batch_source_held[E.IS_DEVICE](source, spec^)
    var result = program_fit_source[E, KIND](
        Int(py=sid), Int(py=pid), src[], kind, Float32(py=delta), opt, params, count, max_steps,
        FP(unsafe_from_address=Int(py=curve.__array_interface__["data"][0])), condition_id, otherwise_id)
    batch_source_position_out(source, result.epoch, result.consumed)
    var b = native_loaded_module("builtins")
    var ran = result.branches[2]
    var out = Python.list()
    if ran < count:
        _ = py_call(out.append, curve[py_call(b.slice, PythonObject(0), PythonObject(ran))])
    else:
        _ = py_call(out.append, curve)
    _ = curve
    _ = py_call(out.append, PythonObject(ran))
    return out


# ------------------------------------------------------------ ImportedProgram.run
# `mojolearn.importers.ImportedProgram.run` as one native call: the inputs by
# position or by name, each checked against the model's declared shape, a
# rank-0 or rank-1 model value held as the session's (1, 1) or (1, n) row
# (the same descriptor the former Python reshape view gave: no copy), the
# program run, and every output returned in its declared shape and dtype
# (an 'int32' output keeps the device's words as int32 items).

def _imported_repr(value: PythonObject) raises -> String:
    return String(py_call(native_loaded_module("builtins").repr, value))


def _imported_tuple(dims: List[Int]) raises -> PythonObject:
    var out = Python.list()
    for k in range(len(dims)):  # driver-loop: over rank metadata (at most eight axes); small-loop(dims: a value's rank, at most eight): shape metadata, never array elements
        _ = py_call(out.append, PythonObject(dims[k]))
    return py_call(native_loaded_module("builtins").tuple, out)


def _imported_capture_input(value: PythonObject, integer: Bool, mut dims: List[Int]) raises -> ProgramInput:
    # Exact admission precedes every protocol read. Capture ndarray shape,
    # strides, dtype and address once, then use only native descriptors.
    var a = program_native_input(value)
    var values = List[Float64]()
    var ids = List[Int64]()
    if is_ndarray(a):
        var shape = a.shape
        var strides = a.strides
        var dtype = a.dtype
        var rank = len(shape)
        if rank > 8:
            raise Error("ValueError: tensor rank must be at most 8")
        for k in range(rank):  # driver-loop: over rank metadata (at most eight axes); small-loop(rank: admitted ndarray axes): at most eight shape entries
            dims.append(Int(py=shape[k]))
        var sh = ShapeN.of(_imported_session_dims(dims))
        if sh.count() == 0:
            raise Error("ValueError: input must not be empty")
        var size = Int(py=dtype.itemsize)
        if not Bool(py=dtype.isnative):
            raise Error("TypeError: numeric program input must be in native byte order")
        var kind = cast_in_kind(Int(py=dtype.num), size, "numeric program input")
        if integer and kind != CAST_KIND_SIGNED and kind != CAST_KIND_UNSIGNED:
            raise Error("TypeError: program input holds ids and must be integers (an integer array)")
        var s0 = sh.cols() * size
        var s1 = size
        if rank == 1:
            s1 = Int(py=strides[0])
        elif rank == 2:
            s0 = Int(py=strides[0])
            s1 = Int(py=strides[1])
        elif rank > 2 and not Bool(py=a.flags.c_contiguous):
            raise Error("ValueError: tensors above rank two must be C-contiguous")
        var src = CastIn(Int(py=a.__array_interface__["data"][0]), kind, size, sh.rows(), sh.cols(), s0, s1)
        src.check("numeric program input")
        return ProgramInput(src, sh, values^, ids^)
    var leaf_depth = -1
    _sequence_values(a, 0, dims, values, ids, integer, leaf_depth)
    return imported_sequence_input(dims, values^, ids^, integer)


def ops_imported_run_py(
    program: PythonObject, arrays: PythonObject, named: PythonObject,
) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var metadata = imported_program_snapshot(program)
    var declared = metadata[2]
    var outputs = metadata[3]
    if (py_type(arrays) is not b.tuple and py_type(arrays) is not b.list) or py_type(named) is not b.dict:
        raise Error("TypeError: imported inputs require native positional and keyword containers")
    var keys = py_call(b.list, named)
    for k in range(len(keys)):  # driver-loop: over exact keyword names before hash/comparison
        if py_type(keys[k]) is not b.str:
            raise Error("TypeError: imported input names require exact strings")
    var given = arrays
    if len(named) > 0:
        if len(arrays) > 0:
            raise Error("ValueError: pass the inputs either in order or by name, not both")
        var names = Python.list()
        for k in range(len(declared)):  # driver-loop: over the model's declared inputs
            _ = py_call(names.append, declared[k][0])
        for k in range(len(keys)):  # driver-loop: over the keyword argument names
            if not py_contains(names, keys[k]):
                raise Error("ValueError: the model has no input " + _imported_repr(keys[k]) + " (inputs: "
                            + String(PythonObject(", ").join(names)) + ")")
        var ordered = Python.list()
        for k in range(len(names)):  # driver-loop: over the model's declared inputs
            if not py_contains(named, names[k]):
                raise Error("ValueError: input " + _imported_repr(names[k]) + " is missing")
            _ = py_call(ordered.append, named[names[k]])
        given = ordered
    if len(given) != len(declared):
        raise Error("ValueError: the model takes " + String(len(declared)) + " inputs, got " + String(len(given)))
    var request = NativeProgramHostRun()
    imported_host_provider_request(metadata, request, 0)
    ref plan = request.plan
    if len(declared) != plan.program.n_in:
        raise Error("ValueError: this program takes " + String(plan.program.n_in) + " input arrays, got " + String(len(declared)))
    var inputs = List[ProgramInput]()
    for k in range(len(declared)):  # driver-loop: over input descriptors captured once before replay
        var got = List[Int]()
        var item = _imported_capture_input(given[k], plan.program.in_kinds[k] == PROGRAM_IN_IDS, got)
        var want = declared[k][1]
        var same = len(got) == len(want)
        for j in range(min(len(got), len(want))):  # driver-loop: over rank metadata (at most eight axes); small-loop(want: declared input rank): at most eight shape entries
            same = same and got[j] == Int(py=want[j])
        if not same:
            raise Error("ValueError: input " + _imported_repr(declared[k][0]) + " must have the shape "
                        + _imported_repr(want) + ", got " + _imported_repr(_imported_tuple(got)))
        if not same_shape(item.shape, plan.program.in_shapes[k]):
            raise Error("ValueError: input " + String(k) + " must keep its captured shape "
                        + shape_text(plan.program.in_shapes[k]) + "; got " + shape_text(item.shape))
        inputs.append(item^)
    request.inputs = inputs^
    imported_host_provider_request(metadata, request, 1)
    ref r = request.result
    var out = Python.list()
    for k in range(len(r.outputs)):  # driver-loop: over the program's outputs (result packing, no data)
        var want = List[Int]()
        var shape = py_call(b.tuple, outputs[k][1])
        var count = 1
        for j in range(len(shape)):  # driver-loop: over rank metadata (at most eight axes); small-loop(shape: a declared output's rank): shape metadata, never array elements
            want.append(Int(py=shape[j]))
            count *= want[j]
        if count != r.outputs[k].shape.count():
            raise Error("ValueError: cannot reshape output " + String(k) + " of shape " + shape_text(r.outputs[k].shape)
                        + " into shape " + _imported_repr(shape))
        var dtype = String(outputs[k][2])
        var a = output_array_dims(want, "int32" if dtype == "int32" else "float32")
        if count > 0:
            # the downloaded words as they are (an 'int32' output's words are its int32 items)
            unsafe_memcpy(dest=FP(unsafe_from_address=Int(py=a.__array_interface__["data"][0])),
                   src=r.outputs[k].data.unsafe_ptr(), count=count)
        _ = py_call(out.append, a)
    return _result(out)
