# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.neuralops` (lane nf-neural-ops, 2026-12-01): ONE native call per public function.

`x_neuralops_call(op, args, context)` is the C entry of both bindings (`_mojolearn_x_neuralops`,
`_mojolearn_x_neuralops_host`, each `x_neuralops_c` there); python/mojolearn/neuralops.py connects the selected
tier's entry once, at import, and every public function is one call of it with an operation code (`NOP_*` below,
the Python module's literals) and its arguments as given. The entry is `x_neuralops_prepare` (UNPACK, this file),
RUN, then `x_neuralops_finish` (PACK, this file):

UNPACK (this file, the only place a Python object is read): the arguments (refused in words: a wrong rank or
shape, a bad index, a non-finite parameter, an unknown name), the float32 inputs (a float32 C-contiguous array is
read without a copy, any other real dtype converted once, natively; the parameters are always copied, they are
small), the edge index (int32 words, each index checked once; the views are built by the program's steps on the
running column: neuralops/no_plan.mojo `no_graph_steps`), the
`device` word and from it the image that runs the work, and the program (neuralops/no_plan.mojo `no_build_*`),
made once. RUN is typed Mojo only, the GIL released: in this image when the call's device and numeric mode select
it, else through the selected image's typed table `neuralops_native_api_v1` (operation 0 over the words). PACK
returns the new float32 Array(s).

The operation codes belong to this door alone: no existing dispatch chain reads them.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import native_error_raise, ERR_TYPE, ERR_RUNTIME, ERR_IMPORT
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_setitem
from bindings.py_attr import py_attr
from bindings.tensor_view import base_format, shape_text
from bindings.admitted_input_unpack import (
    AdmittedBuf, AdmittedTypedPin, admit_view, admitted_typed_c, admitted_unfilled,
)
from bindings.admitted_input_run import admitted_view_kind
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from providers.python.function_device_boundary_door import function_device_admit
from providers.python.estimator_binding_pyapi_door import estimator_binding_device, _selected_mode
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from neuralops.native_abi import NEURALOPS_NATIVE_ABI, NEURALOPS_NATIVE_COUNT, NEURALOPS_OP_RUN_WORDS
from chem.graph import elem_slot
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from neuralops.no_body import NO_ACT_RELU, NO_ACT_TANH
from neuralops.no_plan import (
    NoProgram, NoGraphIds, NoMolIds, NoMpnnShape, NO_MPNN_PARAMS, NO_NONE, NO_LOOPS_KEEP,
    no_graph_steps, no_build_gcn, no_build_gcn_backward, no_build_sage, no_build_sage_backward,
    no_build_gat, no_build_gat_backward, no_build_gin, no_build_gin_backward, no_build_mpnn, no_build_mpnn_backward,
    no_build_spectral, no_build_spectral_backward, no_build_spectral2d, no_build_spectral2d_backward,
    no_build_deeponet, no_build_deeponet_backward, no_gcn_loops, no_gcn_fill, no_gat_loops, no_gin_one_eps,
)

#: The binding name the image of a call is selected under (python/mojolearn/neuralops.py connects it at import).
comptime _NO_BINDING = "_mojolearn_x_neuralops"

comptime _OWN_MODE = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"

#: The largest word count of one buffer (every index is an Int32 kernel argument).
comptime _MAX_WORDS = 1 << 30

#: The longest channel dot a step folds (its words stay well inside the fold's 2**31 leaves; a bound on input
#: sizes, not on a board).
comptime _MAX_CHANNELS = 1 << 20

# audit-e-neural (2026-12-02): the admission's walks over the caller's int32 words (edge indices, atoms, bonds,
# molecule ranges) were serial host loops over elements; they are split across the host's cores here. Each task
# walks its own contiguous range in order and keeps its first refused word; the smallest refused index wins, so a
# refusal names the same word, with the same message, as the serial walk did.
comptime _CHECK_RANGE = 0  # every word in [lo, hi)
comptime _CHECK_ELEMENT = 1  # every word an atomic number the atom features name (chem/graph.mojo elem_slot)
comptime _CHECK_RISING = 2  # word k + 1 >= word k (the caller's array holds count + 1 words)


def _first_refused(addr: Int, count: Int, check: Int, lo: Int, hi: Int) -> Int:
    """The smallest k < count whose int32 word at `addr` the admission `check` refuses, or -1 (note above)."""
    if count <= 0:
        return -1
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var first = List[Int](length=tasks, fill=-1)
    var fa = Int(first.unsafe_ptr())

    def _walk(t: Int) {imm addr, imm count, imm check, imm lo, imm hi, imm chunk, imm fa}:
        var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)
        var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=fa)
        var b = t * chunk
        var e = min(b + chunk, count)
        for k in range(b, e):  # the task's words, in order
            var v = Int(ip[k])
            var bad = False
            if check == _CHECK_RANGE:
                bad = v < lo or v >= hi
            elif check == _CHECK_ELEMENT:
                bad = elem_slot(v) < 0
            else:
                bad = Int(ip[k + 1]) < v
            if bad:
                dst[t] = k
                return

    host_parallelize(_walk, tasks)
    var found = -1
    for t in range(tasks):  # small-loop(the tasks, at most the host's cores): the first refused word
        if first[t] >= 0:
            found = first[t]
            break
    _ = first^  # written through `fa` by the tasks: named again so it outlives them
    return found


comptime NOP_GCN = 1
comptime NOP_GCN_BACKWARD = 2
comptime NOP_SAGE = 3
comptime NOP_SAGE_BACKWARD = 4
comptime NOP_GAT = 5
comptime NOP_GAT_BACKWARD = 6
comptime NOP_GIN = 7
comptime NOP_GIN_BACKWARD = 8
comptime NOP_MPNN = 9
comptime NOP_MPNN_BACKWARD = 10
comptime NOP_SPECTRAL = 11
comptime NOP_SPECTRAL_BACKWARD = 12
comptime NOP_DEEPONET = 13
comptime NOP_DEEPONET_BACKWARD = 14
comptime NOP_SPECTRAL2D = 15
comptime NOP_SPECTRAL2D_BACKWARD = 16

#: The message-passing network's parameter names (PyTorch Geometric's QM9 example's state_dict keys), in the order of
#: neuralops/no_plan.mojo MP_*.
def _mpnn_key(k: Int) -> String:
    if k == 0:
        return "lin0.weight"
    if k == 1:
        return "lin0.bias"
    if k == 2:
        return "conv.nn.weight"
    if k == 3:
        return "conv.nn.bias"
    if k == 4:
        return "conv.lin.weight"
    if k == 5:
        return "conv.bias"
    if k == 6:
        return "gru.weight_ih_l0"
    if k == 7:
        return "gru.weight_hh_l0"
    if k == 8:
        return "gru.bias_ih_l0"
    if k == 9:
        return "gru.bias_hh_l0"
    if k == 10:
        return "set2set.lstm.weight_ih_l0"
    if k == 11:
        return "set2set.lstm.weight_hh_l0"
    if k == 12:
        return "set2set.lstm.bias_ih_l0"
    if k == 13:
        return "set2set.lstm.bias_hh_l0"
    if k == 14:
        return "lin1.weight"
    if k == 15:
        return "lin1.bias"
    if k == 16:
        return "lin2.weight"
    return "lin2.bias"


def _mpnn_shape(k: Int, h: Int, o: Int) -> List[Int]:
    """The shape parameter k must have for hidden width h and o outputs."""
    var r = List[Int]()
    if k == 0:
        r.append(h)
        r.append(16)
    elif k == 2:
        r.append(h * h)
        r.append(4)
    elif k == 3:
        r.append(h * h)
    elif k == 4:
        r.append(h)
        r.append(h)
    elif k == 6 or k == 7:
        r.append(3 * h)
        r.append(h)
    elif k == 8 or k == 9:
        r.append(3 * h)
    elif k == 10:
        r.append(4 * h)
        r.append(2 * h)
    elif k == 11:
        r.append(4 * h)
        r.append(h)
    elif k == 12 or k == 13:
        r.append(4 * h)
    elif k == 14:
        r.append(h)
        r.append(2 * h)
    elif k == 16:
        r.append(o)
        r.append(h)
    elif k == 17:
        r.append(o)
    else:  # lin0.bias, conv.bias, lin1.bias
        r.append(h)
    return r^


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _op_name(op: Int) -> String:
    if op == NOP_GCN:
        return "gcn_conv"
    if op == NOP_GCN_BACKWARD:
        return "gcn_conv_backward"
    if op == NOP_SAGE:
        return "sage_conv"
    if op == NOP_SAGE_BACKWARD:
        return "sage_conv_backward"
    if op == NOP_GAT:
        return "gat_conv"
    if op == NOP_GAT_BACKWARD:
        return "gat_conv_backward"
    if op == NOP_GIN:
        return "gin_conv"
    if op == NOP_GIN_BACKWARD:
        return "gin_conv_backward"
    if op == NOP_MPNN:
        return "mpnn"
    if op == NOP_MPNN_BACKWARD:
        return "mpnn_backward"
    if op == NOP_SPECTRAL:
        return "spectral_conv1d"
    if op == NOP_SPECTRAL_BACKWARD:
        return "spectral_conv1d_backward"
    if op == NOP_DEEPONET:
        return "deeponet"
    if op == NOP_DEEPONET_BACKWARD:
        return "deeponet_backward"
    if op == NOP_SPECTRAL2D:
        return "spectral_conv2d"
    if op == NOP_SPECTRAL2D_BACKWARD:
        return "spectral_conv2d_backward"
    return "unknown"


# ---------------------------------------------------------------- the argument words


def _where(fname: String) -> String:
    return "mojolearn.neuralops." + fname + ": "


def _float(value: PythonObject, name: String, fname: String) raises -> Float64:
    """`float(value)`, refused in words for a non-number or a non-finite value."""
    var b = _b()
    if py_type(value) is b.bool:
        raise Error("TypeError: " + _where(fname) + name + " must be a number, not bool")
    var v: Float64
    try:
        v = Float64(py=py_call(b.float, value))
    except:
        raise Error("TypeError: " + _where(fname) + name + " must be a number, got " + String(py_call(b.repr, value)))
    if not (v - v == 0.0):  # NaN and the infinities
        raise Error("ValueError: " + _where(fname) + name + " must be finite, got " + String(v))
    return v


def _count(value: PythonObject, name: String, fname: String, minimum: Int) raises -> Int:
    """`operator.index(value)` of at least `minimum`, refused in words (a bool is not a count)."""
    var b = _b()
    if py_type(value) is b.bool:
        raise Error("TypeError: " + _where(fname) + name + " must be an integer, not bool")
    var n: Int
    try:
        n = Int(py=py_call(native_loaded_module("operator").index, value))
    except:
        raise Error("TypeError: " + _where(fname) + name + " must be an integer, got "
                    + String(py_call(b.repr, value)))
    if n < minimum:
        raise Error("ValueError: " + _where(fname) + name + " must be >= " + String(minimum) + ", got " + String(n))
    return n


def _flag(value: PythonObject) raises -> Bool:
    """Python truth of `value` (a bool option)."""
    return Bool(py=py_call(_b().bool, value))


def _act(value: PythonObject, fname: String) raises -> Int:
    var b = _b()
    if py_type(value) is not b.str:
        raise Error("TypeError: " + _where(fname) + "activation must be a string, got "
                    + String(py_call(b.repr, value)))
    var s = String(py=value)
    if s == "relu":
        return NO_ACT_RELU
    if s == "tanh":
        return NO_ACT_TANH
    raise Error("ValueError: " + _where(fname) + "activation must be 'relu' or 'tanh', got '" + s + "'")


# ---------------------------------------------------------------- the arrays


def _admit(source: PythonObject, name: String, fname: String, context: PythonObject, rank: Int, typestr: String,
           copy: Bool) raises -> AdmittedBuf:
    """A real array of `rank` axes (-1: any) as C-order `typestr` words: borrowed when it already is (unless
    `copy`), else converted once."""
    var hold = AdmittedTypedPin()
    var view = admit_view(source, name, context, hold)
    if base_format(view.fmt).startswith("Z") or (view.is_array and view.dtype.startswith("<c")):
        raise Error("TypeError: " + _where(fname) + name + " is complex; pass real float32 words")
    if rank >= 0 and len(view.shape) != rank:
        raise Error("ValueError: " + _where(fname) + name + " must have " + String(rank) + " axes, got shape "
                    + shape_text(view.shape))
    var count = 1
    for i in range(len(view.shape)):  # driver-loop: over the array's axes
        count *= view.shape[i]
    if count > _MAX_WORDS:
        raise Error("ValueError: " + _where(fname) + name + " has more than 2**30 words")
    _ = admitted_view_kind(view, name)  # a numeric buffer, refused in words otherwise
    return admitted_typed_c(view, hold^, typestr, name, context, copy)


def _shape_is(buf: AdmittedBuf, a: Int, b: Int) -> Bool:
    return len(buf.shape) == 2 and buf.shape[0] == a and buf.shape[1] == b


def _need(ok: Bool, fname: String, text: String) raises:
    if not ok:
        raise Error("ValueError: " + _where(fname) + text)


# ---------------------------------------------------------------- the job (UNPACK's product, RUN's input)


struct NoJob(Movable):
    """One public call between UNPACK and PACK: the program words RUN reads, where RUN runs (`run_here`, else
    `image`'s `neuralops_native_api_v1`), the inputs read in place (two slots), the graph and molecule views the program
    names, the copied parameters and the new outputs (kept in `keeps`), and the outputs PACK returns, in order."""
    var op: Int
    var words: List[Int64]
    var run_here: Bool
    var image: PythonObject
    var in0: Optional[AdmittedBuf]
    var in1: Optional[AdmittedBuf]
    var pad: List[Int32]
    var keeps: PythonObject
    var outs: PythonObject
    # audit-e-neural: the two lists' bound `append`, resolved once a call (they were looked up per admitted buffer,
    # inside the parameter and layer loops)
    var keep: PythonObject
    var out_append: PythonObject
    var scalar_addr: Int
    var groups: List[Int]
    var none_at: Int

    def __init__(out self, op: Int) raises:
        self.op = op
        self.words = List[Int64]()
        self.run_here = True
        self.image = PythonObject(None)
        self.in0 = None
        self.in1 = None
        self.pad = List[Int32](length=4, fill=Int32(0))
        self.keeps = Python.list()
        self.outs = Python.list()
        self.keep = py_attr(self.keeps, "append")
        self.out_append = py_attr(self.outs, "append")
        self.scalar_addr = 0
        self.groups = List[Int]()
        self.none_at = -1

    def words_addr(self) -> Int:
        return Int(self.words.unsafe_ptr())


def _route(device_word: PythonObject, fname: String, context: PythonObject, mut job: NoJob) raises:
    """UNPACK of `device`, once per call: this image (no Python call) when the call's device is the installation's
    and its numeric mode is this image's; else the compiled image that runs it."""
    var b = _b()
    var device = function_device_admit(device_word, "mojolearn.neuralops." + fname, True, True, context, b)
    if not device.host_beside and _selected_mode(b, PythonObject(None), context) == _OWN_MODE:
        job.run_here = True
        return
    job.run_here = False
    job.image = estimator_binding_device(device, PythonObject(None), _NO_BINDING, context)


def x_neuralops_run_elsewhere(job: NoJob) raises:
    """RUN in another image: operation 0 of its typed table `neuralops_native_api_v1` (neuralops/native_entry.mojo,
    neuralops/host/native_entry.mojo: the body `x_neuralops_run` runs) over the program words, with the GIL released,
    connected once per process (a hit is one entry read and one identity compare); its refusal propagates in its own
    words. Audit lane A1 (wave 5): was a by-name `x_neuralops_run` attribute read and a Python call with two boxed
    integers whose returned error text was raised here (the same text). The words are read in place: `job` (the
    caller's) keeps them alive."""
    var provider = neural_descriptor_connect_once(job.image, "neuralops_native_api_v1", String(NEURALOPS_NATIVE_ABI),
                                                  NEURALOPS_NATIVE_COUNT)
    _ = neural_descriptor_execute(provider, NEURALOPS_OP_RUN_WORDS, [job.words_addr()], [len(job.words)],
                                  List[Float64]())


def _param(source: PythonObject, name: String, fname: String, context: PythonObject, mut job: NoJob) raises -> AdmittedBuf:
    """A parameter array (any rank), copied (small: its words are the program's own for the call)."""
    var buf = _admit(source, name, fname, context, -1, "<f4", True)
    _ = py_call(job.keep, buf.keep)
    return buf^


def _output(shape: List[Int], context: PythonObject, mut job: NoJob, mut p: NoProgram) raises -> Int:
    """A new float32 Array of `shape` the run fills in full (returned by PACK in creation order); its program id."""
    var buf = admitted_unfilled(shape, "<f4", context)
    var count = 1
    for i in range(len(shape)):  # driver-loop: over the output's axes
        count *= shape[i]
    _ = py_call(job.out_append, buf.keep)
    return p.output(count, buf.addr)


def _finish(var p: NoProgram, mut job: NoJob):
    job.words = p.words()


def _int_rows(source: PythonObject, name: String, fname: String, context: PythonObject, mut job: NoJob,
              mut p: NoProgram) raises -> Tuple[Int, Int, Int]:
    """An int array as int32 C-order words (converted once, natively, and kept by the job): its program id, its
    address and its word count (an empty array names the job's pad words, never read)."""
    var buf = _admit(source, name, fname, context, -1, "<i4", True)
    _ = py_call(job.keep, buf.keep)
    var count = buf.count()
    var addr = buf.addr
    if count == 0:
        addr = Int(job.pad.unsafe_ptr())
    return (p.ints(count, addr), addr, count)


def _graph(edge_index: PythonObject, n: Int, fname: String, context: PythonObject, loops: Int,
           edge_weight: PythonObject, fill: Float32, mut job: NoJob, mut p: NoProgram) raises -> NoGraphIds:
    """The graph of the call: edge_index (2, E) as int32 words, each index checked against the node count (the
    admission's one read of it), and the steps that build its views on the running column
    (neuralops/no_plan.mojo `no_graph_steps`); edge_weight (E,) float32 or None."""
    var view = _admit(edge_index, "edge_index", fname, context, 2, "<i4", True)
    _need(view.shape[0] == 2, fname, "edge_index must have shape (2, E), got " + view.text())
    var e = view.shape[1]
    _ = py_call(job.keep, view.keep)
    var addr = view.addr if e > 0 else Int(job.pad.unsafe_ptr())
    var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)
    # admission: every index checked once, split across the host's cores (_first_refused)
    var k = _first_refused(addr, 2 * e, _CHECK_RANGE, 0, n)
    if k >= 0:
        var v = Int(ip[k])
        raise Error("ValueError: " + _where(fname) + "edge " + String(k % e) + " names node " + String(v)
                    + "; the graph has " + String(n) + " nodes")
    var ei = p.ints(2 * e, addr)
    var w_in = NO_NONE
    if edge_weight is not None:
        var wb = _admit(edge_weight, "edge_weight", fname, context, 1, "<f4", True)
        _need(wb.shape[0] == e, fname, "edge_weight has " + String(wb.shape[0]) + " entries; edge_index has "
              + String(e) + " edges")
        _ = py_call(job.keep, wb.keep)
        w_in = p.input(e, wb.addr if e > 0 else Int(job.pad.unsafe_ptr()))
    return no_graph_steps(p, n, e, ei, loops, w_in, fill)


def _node_input(source: PythonObject, name: String, fname: String, context: PythonObject) raises -> AdmittedBuf:
    var x = _admit(source, name, fname, context, 2, "<f4", False)
    _need(x.shape[0] >= 1 and x.shape[1] >= 1 and x.shape[1] <= _MAX_CHANNELS, fname,
          name + " must be (nodes, channels) with at least one of each, got " + x.text())
    return x^


def _weight(source: PythonObject, name: String, fname: String, context: PythonObject, mut job: NoJob, rows: Int,
            cols: Int) raises -> AdmittedBuf:
    var w = _param(source, name, fname, context, job)
    _need(_shape_is(w, rows, cols), fname, name + " must have shape (" + String(rows) + ", " + String(cols)
          + "), got " + w.text())
    return w^


def _vector(source: PythonObject, name: String, fname: String, context: PythonObject, mut job: NoJob,
            length: Int) raises -> AdmittedBuf:
    var v = _param(source, name, fname, context, job)
    _need(v.count() == length, fname, name + " must have " + String(length) + " entries, got " + v.text())
    return v^


# ---------------------------------------------------------------- the graph convolutions


def _gcn(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """gcn_conv: (x, edge_index, weight, bias, edge_weight, improved, add_self_loops, normalize, device);
    gcn_conv_backward: (grad_out, x, edge_index, weight, bias, edge_weight, improved, add_self_loops, normalize,
    device), bias a bool."""
    var fname = _op_name(op)
    var back = op == NOP_GCN_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 9 + k, fname, "takes " + String(9 + k) + " arguments")
    var job = NoJob(op)
    _route(args[8 + k], fname, context, job)
    var x = _node_input(args[k], "x", fname, context)
    var n = x.shape[0]
    var fin = x.shape[1]
    var wsrc = args[2 + k]
    var w0 = _param(wsrc, "weight", fname, context, job)
    _need(len(w0.shape) == 2 and w0.shape[1] == fin and w0.shape[0] >= 1, fname,
          "weight must have shape (out_channels, " + String(fin) + "), got " + w0.text())
    var fout = w0.shape[0]
    var improved = _flag(args[5 + k])
    var normalize = _flag(args[7 + k])
    # PyG GCNConv adds the self loops inside gcn_norm only (normalize=True); x_cnn's GCNConv the same
    var loops = no_gcn_loops(_flag(args[6 + k]), normalize)
    var p = NoProgram()
    var g = _graph(args[1 + k], n, fname, context, loops, args[4 + k], no_gcn_fill(improved), job, p)
    var xi = p.input(n * fin, x.addr)
    var wi = p.input(fout * fin, w0.addr)
    if not back:
        var bi = NO_NONE
        if args[3] is not None:
            var bv = _vector(args[3], "bias", fname, context, job, fout)
            bi = p.input(fout, bv.addr)
        var shape: List[Int] = [n, fout]
        var y = _output(shape, context, job, p)
        no_build_gcn(p, g, n, xi, wi, bi, y, fin, fout, normalize)
    else:
        var go = _node_input(args[0], "grad_out", fname, context)
        _need(_shape_is(go, n, fout), fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
              + "), got " + go.text())
        var gi = p.input(n * fout, go.addr)
        var sx: List[Int] = [n, fin]
        var sw: List[Int] = [fout, fin]
        var dx = _output(sx, context, job, p)
        var dw = _output(sw, context, job, p)
        var db = NO_NONE
        if _flag(args[4]):
            var sb: List[Int] = [fout]
            db = _output(sb, context, job, p)
        else:
            job.none_at = 2
        no_build_gcn_backward(p, g, n, gi, xi, wi, dx, dw, db, fin, fout, normalize)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    _finish(p^, job)
    return job^


def _sage(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """sage_conv: (x, edge_index, lin_l_weight, lin_l_bias, lin_r_weight, device);
    sage_conv_backward: (grad_out, x, edge_index, lin_l_weight, lin_r_weight, bias, device), bias a bool."""
    var fname = _op_name(op)
    var back = op == NOP_SAGE_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 6 + k, fname, "takes " + String(6 + k) + " arguments")
    var job = NoJob(op)
    _route(args[5 + k], fname, context, job)
    var x = _node_input(args[k], "x", fname, context)
    var n = x.shape[0]
    var fin = x.shape[1]
    var wl0 = _param(args[2 + k], "lin_l_weight", fname, context, job)
    _need(len(wl0.shape) == 2 and wl0.shape[1] == fin and wl0.shape[0] >= 1, fname,
          "lin_l_weight must have shape (out_channels, " + String(fin) + "), got " + wl0.text())
    var fout = wl0.shape[0]
    var p = NoProgram()
    var g = _graph(args[1 + k], n, fname, context, NO_LOOPS_KEEP, PythonObject(None), Float32(1), job, p)
    var xi = p.input(n * fin, x.addr)
    var wli = p.input(fout * fin, wl0.addr)
    if not back:
        var wr = _weight(args[4], "lin_r_weight", fname, context, job, fout, fin)
        var wri = p.input(fout * fin, wr.addr)
        var bi = NO_NONE
        if args[3] is not None:
            var bv = _vector(args[3], "lin_l_bias", fname, context, job, fout)
            bi = p.input(fout, bv.addr)
        var shape: List[Int] = [n, fout]
        var y = _output(shape, context, job, p)
        no_build_sage(p, g, n, xi, wli, bi, wri, y, fin, fout)
    else:
        var wr = _weight(args[4], "lin_r_weight", fname, context, job, fout, fin)
        var wri = p.input(fout * fin, wr.addr)
        var go = _node_input(args[0], "grad_out", fname, context)
        _need(_shape_is(go, n, fout), fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
              + "), got " + go.text())
        var gi = p.input(n * fout, go.addr)
        var sx: List[Int] = [n, fin]
        var sw: List[Int] = [fout, fin]
        var dx = _output(sx, context, job, p)
        var dwl = _output(sw, context, job, p)
        var dbl = NO_NONE
        if _flag(args[5]):
            var sb: List[Int] = [fout]
            dbl = _output(sb, context, job, p)
        else:
            job.none_at = 2
        var dwr = _output(sw, context, job, p)
        no_build_sage_backward(p, g, n, gi, xi, wli, wri, dx, dwl, dbl, dwr, fin, fout)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    _finish(p^, job)
    return job^


def _gat(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """gat_conv: (x, edge_index, weight, att_src, att_dst, bias, heads, concat, negative_slope, add_self_loops,
    device); gat_conv_backward: (grad_out, x, edge_index, weight, att_src, att_dst, bias, heads, concat,
    negative_slope, add_self_loops, device), bias a bool."""
    var fname = _op_name(op)
    var back = op == NOP_GAT_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 11 + k, fname, "takes " + String(11 + k) + " arguments")
    var job = NoJob(op)
    _route(args[10 + k], fname, context, job)
    var x = _node_input(args[k], "x", fname, context)
    var n = x.shape[0]
    var fin = x.shape[1]
    var heads = _count(args[6 + k], "heads", fname, 1)
    var concat = _flag(args[7 + k])
    var slope = _float(args[8 + k], "negative_slope", fname)
    _need(slope >= 0.0, fname, "negative_slope must be >= 0, got " + String(slope))
    var loops = no_gat_loops(_flag(args[9 + k]))
    var w0 = _param(args[2 + k], "weight", fname, context, job)
    _need(len(w0.shape) == 2 and w0.shape[1] == fin and w0.shape[0] >= heads and w0.shape[0] % heads == 0, fname,
          "weight must have shape (heads * out_channels, " + String(fin) + "), got " + w0.text())
    var hw = w0.shape[0]
    var width = hw // heads
    var att_s = _vector(args[3 + k], "att_src", fname, context, job, hw)
    var att_d = _vector(args[4 + k], "att_dst", fname, context, job, hw)
    var p = NoProgram()
    var g = _graph(args[1 + k], n, fname, context, loops, PythonObject(None), Float32(1), job, p)
    var xi = p.input(n * fin, x.addr)
    var wi = p.input(hw * fin, w0.addr)
    var asi = p.input(hw, att_s.addr)
    var adi = p.input(hw, att_d.addr)
    var out_w = hw if concat else width
    var slope32 = Float32(slope)
    if not back:
        var bi = NO_NONE
        if args[5] is not None:
            var bv = _vector(args[5], "bias", fname, context, job, out_w)
            bi = p.input(out_w, bv.addr)
        var shape: List[Int] = [n, out_w]
        var y = _output(shape, context, job, p)
        no_build_gat(p, g, n, xi, wi, asi, adi, bi, y, fin, heads, width, concat, slope32)
    else:
        var go = _node_input(args[0], "grad_out", fname, context)
        _need(_shape_is(go, n, out_w), fname, "grad_out must have shape (" + String(n) + ", " + String(out_w)
              + "), got " + go.text())
        var gi = p.input(n * out_w, go.addr)
        var sx: List[Int] = [n, fin]
        var sw: List[Int] = [hw, fin]
        var sa: List[Int] = [1, heads, width]
        var dx = _output(sx, context, job, p)
        var dw = _output(sw, context, job, p)
        var das = _output(sa, context, job, p)
        var dad = _output(sa, context, job, p)
        var db = NO_NONE
        if _flag(args[6]):
            var sb: List[Int] = [out_w]
            db = _output(sb, context, job, p)
        else:
            job.none_at = 4
        no_build_gat_backward(p, g, n, gi, xi, wi, asi, adi, dx, dw, das, dad, db, fin, heads, width, concat, slope32)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    _finish(p^, job)
    return job^


def _gin(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """gin_conv: (x, edge_index, weight1, bias1, weight2, bias2, eps, device);
    gin_conv_backward: (grad_out, x, edge_index, weight1, bias1, weight2, eps, device)."""
    var fname = _op_name(op)
    var back = op == NOP_GIN_BACKWARD
    _need(len(args) == 8, fname, "takes 8 arguments")
    var job = NoJob(op)
    _route(args[7], fname, context, job)
    var k = 1 if back else 0
    var x = _node_input(args[k], "x", fname, context)
    var n = x.shape[0]
    var fin = x.shape[1]
    var w1 = _param(args[2 + k], "weight1", fname, context, job)
    _need(len(w1.shape) == 2 and w1.shape[1] == fin and w1.shape[0] >= 1, fname,
          "weight1 must have shape (hidden, " + String(fin) + "), got " + w1.text())
    var hidden = w1.shape[0]
    var b1 = _vector(args[3 + k], "bias1", fname, context, job, hidden)
    var w2 = _param(args[4 + k], "weight2", fname, context, job)
    _need(len(w2.shape) == 2 and w2.shape[1] == hidden and w2.shape[0] >= 1, fname,
          "weight2 must have shape (out_channels, " + String(hidden) + "), got " + w2.text())
    var fout = w2.shape[0]
    var eps = _float(args[6], "eps", fname)
    # 1 + eps: one rounding of the float64 sum to float32 (the coefficient word both columns read)
    var one_eps = no_gin_one_eps(eps)
    var p = NoProgram()
    var g = _graph(args[1 + k], n, fname, context, NO_LOOPS_KEEP, PythonObject(None), Float32(1), job, p)
    var xi = p.input(n * fin, x.addr)
    var w1i = p.input(hidden * fin, w1.addr)
    var b1i = p.input(hidden, b1.addr)
    var w2i = p.input(fout * hidden, w2.addr)
    if not back:
        var b2 = _vector(args[5], "bias2", fname, context, job, fout)
        var b2i = p.input(fout, b2.addr)
        var shape: List[Int] = [n, fout]
        var y = _output(shape, context, job, p)
        no_build_gin(p, g, n, xi, w1i, b1i, w2i, b2i, y, fin, hidden, fout, one_eps)
    else:
        var go = _node_input(args[0], "grad_out", fname, context)
        _need(_shape_is(go, n, fout), fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
              + "), got " + go.text())
        var gi = p.input(n * fout, go.addr)
        var sx: List[Int] = [n, fin]
        var s1: List[Int] = [hidden, fin]
        var sb1: List[Int] = [hidden]
        var s2: List[Int] = [fout, hidden]
        var sb2: List[Int] = [fout]
        var dx = _output(sx, context, job, p)
        var dw1 = _output(s1, context, job, p)
        var db1 = _output(sb1, context, job, p)
        var dw2 = _output(s2, context, job, p)
        var db2 = _output(sb2, context, job, p)
        no_build_gin_backward(p, g, n, gi, xi, w1i, b1i, w2i, dx, dw1, db1, dw2, db2, fin, hidden, fout, one_eps)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    _finish(p^, job)
    return job^


# ---------------------------------------------------------------- the message-passing network


def _int_field(graph: PythonObject, name: String, fname: String, context: PythonObject, length: Int,
               mut job: NoJob) raises -> AdmittedBuf:
    """One int32 column of the chem family's graph record (mojolearn.chem.read_smiles), checked for length, copied
    (kept by the job: RUN reads it in place)."""
    var b = _b()
    var value = py_call(b.getattr, graph, PythonObject(name), PythonObject(None))
    if value is None:
        raise Error("TypeError: " + _where(fname) + "graph must be a molecular graph record "
                    + "(mojolearn.chem.read_smiles); it has no " + name)
    var buf = _admit(value, name, fname, context, 1, "<i4", True)
    if length >= 0:
        _need(buf.shape[0] == length, fname, "graph." + name + " has " + String(buf.shape[0])
              + " entries, expected " + String(length))
    _ = py_call(job.keep, buf.keep)
    return buf^


def _int_addr(buf: AdmittedBuf, job: NoJob) -> Int:
    """The address RUN reads (the job's pad words for an empty column, never read)."""
    if buf.count() == 0:
        return Int(job.pad.unsafe_ptr())
    return buf.addr


def _mpnn(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """mpnn: (graph, params, steps, processing_steps, aggr, device);
    mpnn_backward: (grad_out, graph, params, steps, processing_steps, aggr, device)."""
    var fname = _op_name(op)
    var back = op == NOP_MPNN_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 6 + k, fname, "takes " + String(6 + k) + " arguments")
    var job = NoJob(op)
    _route(args[5 + k], fname, context, job)
    var graph = args[k]
    var params = args[1 + k]
    var steps = _count(args[2 + k], "steps", fname, 0)
    var s2s = _count(args[3 + k], "processing_steps", fname, 0)
    var aggr_word = args[4 + k]
    if py_type(aggr_word) is not _b().str:
        raise Error("TypeError: " + _where(fname) + "aggr must be 'add' or 'mean'")
    var aggr = String(py=aggr_word)
    _need(aggr == "add" or aggr == "mean", fname, "aggr must be 'add' or 'mean', got '" + aggr + "'")
    var ap = _int_field(graph, "atom_ptr", fname, context, -1, job)
    var m = ap.shape[0] - 1
    _need(m >= 1, fname, "the graph has no molecules")
    var z = _int_field(graph, "atomic_num", fname, context, -1, job)
    var a = z.shape[0]
    _need(a >= 1, fname, "the graph has no atoms")
    var chg = _int_field(graph, "formal_charge", fname, context, a, job)
    var arom = _int_field(graph, "is_aromatic", fname, context, a, job)
    var hs = _int_field(graph, "num_hs", fname, context, a, job)
    var begin = _int_field(graph, "bond_begin", fname, context, -1, job)
    var nb = begin.shape[0]
    var ends = _int_field(graph, "bond_end", fname, context, nb, job)
    var bt = _int_field(graph, "bond_type", fname, context, nb, job)
    # admission: the record's integers checked once (RUN trusts them)
    var app = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ap.addr)
    _need(Int(app[0]) == 0 and Int(app[m]) == a, fname, "atom_ptr must run from 0 to the atom count")
    # admission: the molecules' atom ranges, every element, every bond, split across the host's cores
    var bad_mol = _first_refused(ap.addr, m, _CHECK_RISING, 0, 0)
    if bad_mol >= 0:
        _need(False, fname, "atom_ptr must not decrease (molecule " + String(bad_mol) + ")")
    var zp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=z.addr)
    var bad_atom = _first_refused(z.addr, a, _CHECK_ELEMENT, 0, 0)
    if bad_atom >= 0:
        raise Error("ValueError: " + _where(fname) + "atom " + String(bad_atom) + " has atomic number "
                    + String(Int(zp[bad_atom])) + ", which the atom features do not name")
    if nb > 0:
        var bad_u = _first_refused(begin.addr, nb, _CHECK_RANGE, 0, a)
        var bad_v = _first_refused(ends.addr, nb, _CHECK_RANGE, 0, a)
        var bad_bond = bad_u if bad_v < 0 or (bad_u >= 0 and bad_u < bad_v) else bad_v
        if bad_bond >= 0:
            _need(False, fname, "bond " + String(bad_bond) + " names an atom outside the batch")
    if py_type(params) is not py_type(Python.dict()):
        raise Error("TypeError: " + _where(fname) + "params must be a dict of the network's arrays (its "
                    + "state_dict names: lin0.weight, ...)")
    var p = NoProgram()
    var ids = List[Int]()
    var shapes = List[List[Int]]()
    for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters
        var name = _mpnn_key(key)
        var value = py_get(params, PythonObject(name), PythonObject(None))
        if value is None:
            raise Error("ValueError: " + _where(fname) + "params has no '" + name + "'")
        var w = _param(value, name, fname, context, job)
        ids.append(p.input(w.count(), w.addr))
        shapes.append(w.shape.copy())
    _need(len(shapes[0]) == 2 and shapes[0][1] == 16 and shapes[0][0] >= 1, fname,
          "lin0.weight must have shape (hidden, 16), got " + shape_text(shapes[0]))
    var hidden = shapes[0][0]
    _need(len(shapes[16]) == 2 and shapes[16][1] == hidden and shapes[16][0] >= 1, fname,
          "lin2.weight must have shape (out_features, " + String(hidden) + "), got " + shape_text(shapes[16]))
    var out_f = shapes[16][0]
    for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters
        var want = _mpnn_shape(key, hidden, out_f)
        var same = len(want) == len(shapes[key])
        if same:
            for d in range(len(want)):  # driver-loop: over the axes
                if want[d] != shapes[key][d]:
                    same = False
        _need(same, fname, _mpnn_key(key) + " must have shape " + shape_text(want) + ", got "
              + shape_text(shapes[key]))
    var mol = NoMolIds(p.ints(m + 1, ap.addr), p.ints(a, z.addr), p.ints(a, chg.addr), p.ints(a, arom.addr),
                       p.ints(a, hs.addr), p.ints(nb, _int_addr(begin, job)), p.ints(nb, _int_addr(ends, job)),
                       p.ints(nb, _int_addr(bt, job)), m, a, nb)
    var sh = NoMpnnShape(hidden, out_f, steps, s2s, aggr == "mean")
    if not back:
        var shape: List[Int] = [m, out_f]
        var y = _output(shape, context, job, p)
        no_build_mpnn(p, mol, ids, sh, y)
    else:
        var go = _admit(args[0], "grad_out", fname, context, 2, "<f4", False)
        _need(_shape_is(go, m, out_f), fname, "grad_out must have shape (" + String(m) + ", " + String(out_f)
              + "), got " + go.text())
        var gi = p.input(m * out_f, go.addr)
        var gids = List[Int]()
        for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters (their gradients)
            gids.append(_output(_mpnn_shape(key, hidden, out_f), context, job, p))
        no_build_mpnn_backward(p, mol, ids, gids, sh, gi)
        job.in1 = Optional[AdmittedBuf](go^)
    _finish(p^, job)
    return job^


# ---------------------------------------------------------------- the spectral convolution and DeepONet


def _spectral(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """spectral_conv1d: (x, weight, device); spectral_conv1d_backward: (grad_out, x, weight, device)."""
    var fname = _op_name(op)
    var back = op == NOP_SPECTRAL_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 3 + k, fname, "takes " + String(3 + k) + " arguments")
    var job = NoJob(op)
    _route(args[2 + k], fname, context, job)
    var x = _admit(args[k], "x", fname, context, 3, "<f4", False)
    var batch = x.shape[0]
    var cin = x.shape[1]
    var n = x.shape[2]
    _need(batch >= 1 and cin >= 1 and n >= 2, fname, "x must be (batch, in_channels, points) with at least 2 points, "
          + "got " + x.text())
    var w = _param(args[1 + k], "weight", fname, context, job)
    _need(len(w.shape) == 4 and w.shape[0] == cin and w.shape[3] == 2 and w.shape[1] >= 1 and w.shape[2] >= 1, fname,
          "weight must have shape (" + String(cin) + ", out_channels, modes, 2), got " + w.text())
    var cout = w.shape[1]
    var modes = w.shape[2]
    _need(modes <= n // 2, fname, "modes (" + String(modes) + ") must be at most points // 2 (" + String(n // 2)
          + ")")
    var p = NoProgram()
    var xi = p.input(batch * cin * n, x.addr)
    var wi = p.input(cin * cout * modes * 2, w.addr)
    if not back:
        var shape: List[Int] = [batch, cout, n]
        var y = _output(shape, context, job, p)
        no_build_spectral(p, xi, wi, y, batch, cin, cout, n, modes)
    else:
        var go = _admit(args[0], "grad_out", fname, context, 3, "<f4", False)
        _need(len(go.shape) == 3 and go.shape[0] == batch and go.shape[1] == cout and go.shape[2] == n, fname,
              "grad_out must have shape (" + String(batch) + ", " + String(cout) + ", " + String(n) + "), got "
              + go.text())
        var gi = p.input(batch * cout * n, go.addr)
        var sx: List[Int] = [batch, cin, n]
        var sw: List[Int] = [cin, cout, modes, 2]
        var dx = _output(sx, context, job, p)
        var dw = _output(sw, context, job, p)
        no_build_spectral_backward(p, gi, xi, wi, dx, dw, batch, cin, cout, n, modes)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    _finish(p^, job)
    return job^


def _spectral2d(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """spectral_conv2d: (x, weight, device); spectral_conv2d_backward: (grad_out, x, weight, device)."""
    var fname = _op_name(op)
    var back = op == NOP_SPECTRAL2D_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 3 + k, fname, "takes " + String(3 + k) + " arguments")
    var job = NoJob(op)
    _route(args[2 + k], fname, context, job)
    var x = _admit(args[k], "x", fname, context, 4, "<f4", False)
    var batch = x.shape[0]
    var cin = x.shape[1]
    var hh = x.shape[2]
    var ww = x.shape[3]
    _need(batch >= 1 and cin >= 1 and hh >= 2 and ww >= 2, fname, "x must be (batch, in_channels, height, width) "
          + "with at least 2 points on each axis, got " + x.text())
    var w = _param(args[1 + k], "weight", fname, context, job)
    _need(len(w.shape) == 5 and w.shape[0] == cin and w.shape[4] == 2 and w.shape[1] >= 1 and w.shape[2] >= 2
          and w.shape[2] % 2 == 0 and w.shape[3] >= 1, fname, "weight must have shape (" + String(cin)
          + ", out_channels, 2 * modes1, modes2, 2), got " + w.text())
    var cout = w.shape[1]
    var m1 = w.shape[2] // 2
    var m2 = w.shape[3]
    _need(2 * m1 <= hh, fname, "2 * modes1 (" + String(2 * m1) + ") must be at most the height (" + String(hh) + ")")
    _need(m2 <= ww // 2, fname, "modes2 (" + String(m2) + ") must be at most width // 2 (" + String(ww // 2) + ")")
    var p = NoProgram()
    var xi = p.input(x.count(), x.addr)
    var wi = p.input(w.count(), w.addr)
    if not back:
        var shape: List[Int] = [batch, cout, hh, ww]
        var y = _output(shape, context, job, p)
        no_build_spectral2d(p, xi, wi, y, batch, cin, cout, hh, ww, m1, m2)
    else:
        var go = _admit(args[0], "grad_out", fname, context, 4, "<f4", False)
        _need(go.shape[0] == batch and go.shape[1] == cout and go.shape[2] == hh and go.shape[3] == ww, fname,
              "grad_out must have shape (" + String(batch) + ", " + String(cout) + ", " + String(hh) + ", "
              + String(ww) + "), got " + go.text())
        var gi = p.input(go.count(), go.addr)
        var sx: List[Int] = [batch, cin, hh, ww]
        var sw: List[Int] = [cin, cout, 2 * m1, m2, 2]
        var dx = _output(sx, context, job, p)
        var dw = _output(sw, context, job, p)
        no_build_spectral2d_backward(p, gi, xi, wi, dx, dw, batch, cin, cout, hh, ww, m1, m2)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    _finish(p^, job)
    return job^


def _layers(source: PythonObject, name: String, fname: String, context: PythonObject, mut job: NoJob,
            mut p: NoProgram, mut ids: List[Int], mut dims: List[Int], weights: Bool) raises:
    """A list or tuple of a net's weights ((out, in) each, chained: layer l's in is layer l - 1's out) or biases
    ((out,) each), copied; their program ids appended to `ids`, the widths to `dims` (weights only: the input
    width first)."""
    var b = _b()
    var cls = py_type(source)
    if not (cls is b.list or cls is b.tuple):
        raise Error("TypeError: " + _where(fname) + name + " must be a list or tuple of arrays")
    var count = len(source)
    _need(count >= 1, fname, name + " must hold at least one array")
    for l in range(count):  # driver-loop: over the net's layers
        var item = source[l]
        var label = name + "[" + String(l) + "]"
        var w = _param(item, label, fname, context, job)
        if weights:
            _need(len(w.shape) == 2 and w.shape[0] >= 1 and w.shape[1] >= 1, fname,
                  label + " must have shape (out_features, in_features), got " + w.text())
            if l == 0:
                dims.append(w.shape[1])
            else:
                _need(w.shape[1] == dims[l], fname, label + " takes " + String(w.shape[1]) + " inputs; layer "
                      + String(l - 1) + " gives " + String(dims[l]))
            dims.append(w.shape[0])
        else:
            _need(len(w.shape) == 1 and w.shape[0] == dims[l + 1], fname, label + " must have shape ("
                  + String(dims[l + 1]) + ",), got " + w.text())
        ids.append(p.input(w.count(), w.addr))


def _deeponet(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """deeponet: (u, y, branch_weights, branch_biases, trunk_weights, trunk_biases, bias, activation, device);
    deeponet_backward: (grad_out, u, y, ..the same.., device)."""
    var fname = _op_name(op)
    var back = op == NOP_DEEPONET_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 9 + k, fname, "takes " + String(9 + k) + " arguments")
    var job = NoJob(op)
    _route(args[8 + k], fname, context, job)
    var u = _admit(args[k], "u", fname, context, 2, "<f4", False)
    var yq = _admit(args[1 + k], "y", fname, context, 2, "<f4", False)
    var batch = u.shape[0]
    var points = yq.shape[0]
    _need(batch >= 1 and points >= 1, fname, "u and y must hold at least one row each")
    var act = _act(args[7 + k], fname)
    var p = NoProgram()
    var ui = p.input(u.count(), u.addr)
    var yi = p.input(yq.count(), yq.addr)
    var bw = List[Int]()
    var bb = List[Int]()
    var tw = List[Int]()
    var tb = List[Int]()
    var bdims = List[Int]()
    var tdims = List[Int]()
    _layers(args[2 + k], "branch_weights", fname, context, job, p, bw, bdims, True)
    _layers(args[3 + k], "branch_biases", fname, context, job, p, bb, bdims, False)
    _layers(args[4 + k], "trunk_weights", fname, context, job, p, tw, tdims, True)
    _layers(args[5 + k], "trunk_biases", fname, context, job, p, tb, tdims, False)
    _need(len(bb) == len(bw) and len(tb) == len(tw), fname, "each net needs one bias per weight")
    _need(bdims[0] == u.shape[1], fname, "branch_weights[0] takes " + String(bdims[0]) + " inputs; u has "
          + String(u.shape[1]) + " sensors")
    _need(tdims[0] == yq.shape[1], fname, "trunk_weights[0] takes " + String(tdims[0]) + " inputs; y has "
          + String(yq.shape[1]) + " coordinates")
    _need(bdims[len(bw)] == tdims[len(tw)], fname, "the branch net gives " + String(bdims[len(bw)])
          + " features and the trunk net " + String(tdims[len(tw)]) + "; they must agree")
    # the scalar bias as a one-word copy (its one rounding to float32 made here)
    var one: List[Int] = [1]
    var bias_buf = admitted_unfilled(one, "<f4", context)
    var bias_ptr = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=bias_buf.addr)
    bias_ptr[0] = Float32(_float(args[6 + k], "bias", fname))
    _ = py_call(job.keep, bias_buf.keep)
    var bi = p.input(1, bias_buf.addr)
    if not back:
        var shape: List[Int] = [batch, points]
        var out = _output(shape, context, job, p)
        _ = no_build_deeponet(p, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, out, batch, points, act)
    else:
        var go = _admit(args[0], "grad_out", fname, context, 2, "<f4", False)
        _need(_shape_is(go, batch, points), fname, "grad_out must have shape (" + String(batch) + ", "
              + String(points) + "), got " + go.text())
        var gi = p.input(batch * points, go.addr)
        var dbw = List[Int]()
        var dbb = List[Int]()
        var dtw = List[Int]()
        var dtb = List[Int]()
        for l in range(len(bw)):  # driver-loop: over the branch layers (their gradients, weights)
            var s: List[Int] = [bdims[l + 1], bdims[l]]
            dbw.append(_output(s, context, job, p))
        for l in range(len(bw)):  # driver-loop: biases
            var s: List[Int] = [bdims[l + 1]]
            dbb.append(_output(s, context, job, p))
        for l in range(len(tw)):  # driver-loop: over the trunk layers
            var s: List[Int] = [tdims[l + 1], tdims[l]]
            dtw.append(_output(s, context, job, p))
        for l in range(len(tw)):  # driver-loop: biases
            var s: List[Int] = [tdims[l + 1]]
            dtb.append(_output(s, context, job, p))
        # the bias gradient: one word PACK returns as a float (not one of the listed outputs)
        var gbuf = admitted_unfilled(one, "<f4", context)
        _ = py_call(job.keep, gbuf.keep)
        job.scalar_addr = gbuf.addr
        var dbias = p.output(1, gbuf.addr)
        no_build_deeponet_backward(p, gi, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, dbw, dbb, dtw, dtb, dbias, batch,
                                   points, act)
        job.groups.append(len(bw))
        job.groups.append(len(bw))
        job.groups.append(len(tw))
        job.groups.append(len(tw))
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](u^)
    _ = py_call(job.keep, yq.keep)
    _ = yq^
    _finish(p^, job)
    return job^


def x_neuralops_prepare(call: PythonObject) raises -> NoJob:
    """UNPACK of `x_neuralops_call(op, args, context)`: the job of one public call."""
    if len(call) != 3:
        raise Error("TypeError: x_neuralops_call takes (op, args, context)")
    var op = Int(py=call[0])
    var args = call[1]
    var context = call[2]
    # NumPy's types join the shared context's admission tuples on the first call after NumPy is loaded (the same
    # call the FFT and PDE doors make)
    classical_connect_numpy(context)
    if op == NOP_GCN or op == NOP_GCN_BACKWARD:
        return _gcn(op, args, context)
    if op == NOP_SAGE or op == NOP_SAGE_BACKWARD:
        return _sage(op, args, context)
    if op == NOP_GAT or op == NOP_GAT_BACKWARD:
        return _gat(op, args, context)
    if op == NOP_GIN or op == NOP_GIN_BACKWARD:
        return _gin(op, args, context)
    if op == NOP_MPNN or op == NOP_MPNN_BACKWARD:
        return _mpnn(op, args, context)
    if op == NOP_SPECTRAL or op == NOP_SPECTRAL_BACKWARD:
        return _spectral(op, args, context)
    if op == NOP_DEEPONET or op == NOP_DEEPONET_BACKWARD:
        return _deeponet(op, args, context)
    if op == NOP_SPECTRAL2D or op == NOP_SPECTRAL2D_BACKWARD:
        return _spectral2d(op, args, context)
    raise Error("RuntimeError: mojolearn.neuralops: unknown operation " + String(op))


def x_neuralops_finish(var job: NoJob) raises -> PythonObject:
    """PACK: the call's result (the outputs in creation order: one Array, a tuple, the network's gradients by
    name, or DeepONet's four lists and its bias gradient); the buffers RUN read are released here, after it."""
    var b = _b()
    var outs = job.outs
    var count = len(outs)
    var result: PythonObject
    if job.op == NOP_MPNN_BACKWARD:
        result = Python.dict()
        for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters
            py_setitem(result, PythonObject(_mpnn_key(key)), outs[key])
    elif job.op == NOP_DEEPONET_BACKWARD:
        var parts = Python.list()
        var at = 0
        var parts_append = py_attr(parts, "append")  # lane loop-calls: resolved once before the loop (was one lookup per iteration)
        for gi in range(4):  # driver-loop: the four lists
            var group = Python.list()
            var group_append = py_attr(group, "append")  # once per list, not per layer
            for _ in range(job.groups[gi]):  # driver-loop: over the net's layers
                _ = py_call(group_append, outs[at])
                at += 1
            _ = py_call(parts_append, group)
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=job.scalar_addr)
        _ = py_call(parts_append, PythonObject(Float64(sp[0])))
        result = py_call(b.tuple, parts)
    elif count == 1 and job.none_at < 0:
        result = outs[0]
    else:
        if job.none_at >= 0:
            # a backward asked without a bias: None in the bias gradient's place
            _ = py_call(py_attr(outs, "insert"), PythonObject(job.none_at), PythonObject(None))
        result = py_call(b.tuple, outs)
    _ = job^
    return result


#: The classes this family's errors raise (its ladder before the typed-core conversion: these, else ValueError with
#: the text; lane typed-core-L5, bindings/py_error_raise.mojo B3).
comptime _NEURALOPS_ERRORS = ERR_TYPE | ERR_RUNTIME | ERR_IMPORT


def x_neuralops_python_error(error: Error) -> PyObjectPtr:
    """The Python exception of a family error (the entry bindings call it by this name)."""
    return native_error_raise(error, _NEURALOPS_ERRORS)