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
small), the edge index (int64, read once into the graph views: neuralops/no_plan.mojo `no_graph_build`), the
`device` word and from it the image that runs the work, and the program (neuralops/no_plan.mojo `no_build_*`),
made once. RUN is typed Mojo only, the GIL released: in this image when the call's device and numeric mode select
it, else through the selected image's `x_neuralops_run(words, count)`. PACK returns the new float32 Array(s).

The operation codes belong to this door alone: no existing dispatch chain reads them.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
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
from chem.graph import elem_slot
from neuralops.no_body import NO_ACT_RELU, NO_ACT_TANH
from neuralops.no_plan import (
    NoProgram, NoGraph, NoMolecules, NoMpnnIds, NoMpnnGrads, NO_NONE, NO_LOOPS_KEEP, NO_LOOPS_REMAINING,
    NO_LOOPS_REPLACE, no_graph_build, no_molecules_build, no_build_gcn, no_build_gcn_backward, no_build_sage,
    no_build_sage_backward, no_build_gat, no_build_gat_backward, no_build_gin, no_build_gin_backward, no_build_mpnn,
    no_build_mpnn_backward, no_build_spectral, no_build_spectral_backward, no_build_deeponet,
    no_build_deeponet_backward,
)

#: The binding name the image of a call is selected under (python/mojolearn/neuralops.py connects it at import).
comptime _NO_BINDING = "_mojolearn_x_neuralops"

comptime _OWN_MODE = "identical" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "fast"

#: The largest word count of one buffer (every index is an Int32 kernel argument).
comptime _MAX_WORDS = 1 << 30

#: The longest channel dot a step folds (its words stay well inside the fold's 2**31 leaves; a bound on input
#: sizes, not on a board).
comptime _MAX_CHANNELS = 1 << 20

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

#: The message-passing network's parameter names (PyTorch state_dict keys), in NoMpnnIds order.
comptime _MPNN_KEYS = 10


def _mpnn_key(k: Int) -> String:
    if k == 0:
        return "lin_in.weight"
    if k == 1:
        return "lin_in.bias"
    if k == 2:
        return "msg_node.weight"
    if k == 3:
        return "msg_edge.weight"
    if k == 4:
        return "msg_edge.bias"
    if k == 5:
        return "upd_node.weight"
    if k == 6:
        return "upd_msg.weight"
    if k == 7:
        return "upd_msg.bias"
    if k == 8:
        return "lin_out.weight"
    return "lin_out.bias"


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
    `image`'s `x_neuralops_run`), the inputs read in place (two slots), the graph and molecule views the program
    names, the copied parameters and the new outputs (kept in `keeps`), and the outputs PACK returns, in order."""
    var op: Int
    var words: List[Int64]
    var run_here: Bool
    var image: PythonObject
    var in0: Optional[AdmittedBuf]
    var in1: Optional[AdmittedBuf]
    var graph: Optional[NoGraph]
    var mol: Optional[NoMolecules]
    var keeps: PythonObject
    var outs: PythonObject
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
        self.graph = None
        self.mol = None
        self.keeps = Python.list()
        self.outs = Python.list()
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
    """RUN in another image: its typed entry over the program words (it releases the GIL)."""
    var failure = py_call(py_attr(job.image, "x_neuralops_run"), PythonObject(job.words_addr()),
                          PythonObject(len(job.words)))
    if failure is not None:
        raise Error(String(py=failure))


def _param(source: PythonObject, name: String, fname: String, context: PythonObject, mut job: NoJob) raises -> AdmittedBuf:
    """A parameter array (any rank), copied (small: its words are the program's own for the call)."""
    var buf = _admit(source, name, fname, context, -1, "<f4", True)
    _ = py_call(py_attr(job.keeps, "append"), buf.keep)
    return buf^


def _output(shape: List[Int], context: PythonObject, mut job: NoJob, mut p: NoProgram) raises -> Int:
    """A new float32 Array of `shape` the run fills in full (returned by PACK in creation order); its program id."""
    var buf = admitted_unfilled(shape, "<f4", context)
    var count = 1
    for i in range(len(shape)):  # driver-loop: over the output's axes
        count *= shape[i]
    _ = py_call(py_attr(job.outs, "append"), buf.keep)
    return p.output(count, buf.addr)


def _finish(var p: NoProgram, mut job: NoJob):
    job.words = p.words()


def _graph(edge_index: PythonObject, n: Int, fname: String, context: PythonObject, loops: Int,
           edge_weight: PythonObject, fill: Float32) raises -> NoGraph:
    """The graph views of the call (neuralops/no_plan.mojo `no_graph_build`): edge_index (2, E) as int64, read
    once; edge_weight (E,) float32 or None."""
    var ei = _admit(edge_index, "edge_index", fname, context, 2, "<i8", False)
    _need(ei.shape[0] == 2, fname, "edge_index must have shape (2, E), got " + ei.text())
    var e = ei.shape[1]
    var w_addr = 0
    var wbuf = Optional[AdmittedBuf](None)
    if edge_weight is not None:
        var wb = _admit(edge_weight, "edge_weight", fname, context, 1, "<f4", False)
        _need(wb.shape[0] == e, fname, "edge_weight has " + String(wb.shape[0]) + " entries; edge_index has "
              + String(e) + " edges")
        w_addr = wb.addr
        wbuf = Optional[AdmittedBuf](wb^)
    var g = no_graph_build(ei.addr, ei.addr + 8 * e, e, n, loops, w_addr, fill)
    _ = ei^
    _ = wbuf^
    return g^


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
    var loops = NO_LOOPS_REMAINING if _flag(args[6 + k]) else NO_LOOPS_KEEP
    var normalize = _flag(args[7 + k])
    var g = _graph(args[1 + k], n, fname, context, loops, args[4 + k], Float32(2) if improved else Float32(1))
    var p = NoProgram()
    var xi = p.input(n * fin, x.addr)
    var wi = p.input(fout * fin, w0.addr)
    if not back:
        var bi = NO_NONE
        if args[3] is not None:
            var bv = _vector(args[3], "bias", fname, context, job, fout)
            bi = p.input(fout, bv.addr)
        var shape: List[Int] = [n, fout]
        var y = _output(shape, context, job, p)
        no_build_gcn(p, g, xi, wi, bi, y, fin, fout, normalize)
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
        no_build_gcn_backward(p, g, gi, xi, wi, dx, dw, db, fin, fout, normalize)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    job.graph = Optional[NoGraph](g^)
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
    var g = _graph(args[1 + k], n, fname, context, NO_LOOPS_KEEP, PythonObject(None), Float32(1))
    var p = NoProgram()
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
        no_build_sage(p, g, xi, wli, bi, wri, y, fin, fout)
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
        no_build_sage_backward(p, g, gi, xi, wli, wri, dx, dwl, dbl, dwr, fin, fout)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    job.graph = Optional[NoGraph](g^)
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
    var loops = NO_LOOPS_REPLACE if _flag(args[9 + k]) else NO_LOOPS_KEEP
    var w0 = _param(args[2 + k], "weight", fname, context, job)
    _need(len(w0.shape) == 2 and w0.shape[1] == fin and w0.shape[0] >= heads and w0.shape[0] % heads == 0, fname,
          "weight must have shape (heads * out_channels, " + String(fin) + "), got " + w0.text())
    var hw = w0.shape[0]
    var width = hw // heads
    var att_s = _vector(args[3 + k], "att_src", fname, context, job, hw)
    var att_d = _vector(args[4 + k], "att_dst", fname, context, job, hw)
    var g = _graph(args[1 + k], n, fname, context, loops, PythonObject(None), Float32(1))
    var p = NoProgram()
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
        no_build_gat(p, g, xi, wi, asi, adi, bi, y, fin, heads, width, concat, slope32)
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
        no_build_gat_backward(p, g, gi, xi, wi, asi, adi, dx, dw, das, dad, db, fin, heads, width, concat, slope32)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    job.graph = Optional[NoGraph](g^)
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
    var one_eps = Float32(1.0 + eps)
    var g = _graph(args[1 + k], n, fname, context, NO_LOOPS_KEEP, PythonObject(None), Float32(1))
    var p = NoProgram()
    var xi = p.input(n * fin, x.addr)
    var w1i = p.input(hidden * fin, w1.addr)
    var b1i = p.input(hidden, b1.addr)
    var w2i = p.input(fout * hidden, w2.addr)
    if not back:
        var b2 = _vector(args[5], "bias2", fname, context, job, fout)
        var b2i = p.input(fout, b2.addr)
        var shape: List[Int] = [n, fout]
        var y = _output(shape, context, job, p)
        no_build_gin(p, g, xi, w1i, b1i, w2i, b2i, y, fin, hidden, fout, one_eps)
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
        no_build_gin_backward(p, g, gi, xi, w1i, b1i, w2i, dx, dw1, db1, dw2, db2, fin, hidden, fout, one_eps)
        job.in1 = Optional[AdmittedBuf](go^)
    job.in0 = Optional[AdmittedBuf](x^)
    job.graph = Optional[NoGraph](g^)
    _finish(p^, job)
    return job^


# ---------------------------------------------------------------- the message-passing network


def _int_field(graph: PythonObject, name: String, fname: String, context: PythonObject,
               length: Int) raises -> AdmittedBuf:
    """One int32 column of the chem family's graph record (mojolearn.chem.read_smiles), checked for length."""
    var b = _b()
    var value = py_call(b.getattr, graph, PythonObject(name), PythonObject(None))
    if value is None:
        raise Error("TypeError: " + _where(fname) + "graph must be a molecular graph record "
                    + "(mojolearn.chem.read_smiles); it has no " + name)
    var buf = _admit(value, name, fname, context, 1, "<i4", False)
    if length >= 0:
        _need(buf.shape[0] == length, fname, "graph." + name + " has " + String(buf.shape[0])
              + " entries, expected " + String(length))
    return buf^


def _mpnn(op: Int, args: PythonObject, context: PythonObject) raises -> NoJob:
    """mpnn: (graph, params, steps, device); mpnn_backward: (grad_out, graph, params, steps, device)."""
    var fname = _op_name(op)
    var back = op == NOP_MPNN_BACKWARD
    var k = 1 if back else 0
    _need(len(args) == 4 + k, fname, "takes " + String(4 + k) + " arguments")
    var job = NoJob(op)
    _route(args[3 + k], fname, context, job)
    var graph = args[k]
    var params = args[1 + k]
    var steps = _count(args[2 + k], "steps", fname, 0)
    var ap = _int_field(graph, "atom_ptr", fname, context, -1)
    var m = ap.shape[0] - 1
    _need(m >= 1, fname, "the graph has no molecules")
    var bp = _int_field(graph, "bond_ptr", fname, context, m + 1)
    var z = _int_field(graph, "atomic_num", fname, context, -1)
    var a = z.shape[0]
    var chg = _int_field(graph, "formal_charge", fname, context, a)
    var arom = _int_field(graph, "is_aromatic", fname, context, a)
    var hs = _int_field(graph, "num_hs", fname, context, a)
    var begin = _int_field(graph, "bond_begin", fname, context, -1)
    var nb = begin.shape[0]
    var ends = _int_field(graph, "bond_end", fname, context, nb)
    var bt = _int_field(graph, "bond_type", fname, context, nb)
    _need(a >= 1, fname, "the graph has no atoms")
    var zp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=z.addr)
    for i in range(a):  # admission: every element is one the features name
        if elem_slot(Int(zp[i])) < 0:
            raise Error("ValueError: " + _where(fname) + "atom " + String(i) + " has atomic number "
                        + String(Int(zp[i])) + ", which the atom features do not name")
    var mol = no_molecules_build(ap.addr, m, z.addr, chg.addr, arom.addr, hs.addr, a, bt.addr, nb)
    # the directed edge list: [begin | end] then [end | begin] (forward edges first), as int64 rows
    var bpp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=begin.addr)
    var epp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ends.addr)
    var src64 = List[Int64]()
    var dst64 = List[Int64]()
    for i in range(nb):  # admission: the forward edges
        src64.append(Int64(Int(bpp[i])))
        dst64.append(Int64(Int(epp[i])))
    for i in range(nb):  # admission: the reverse edges
        src64.append(Int64(Int(epp[i])))
        dst64.append(Int64(Int(bpp[i])))
    if len(src64) == 0:
        src64.append(Int64(0))
        dst64.append(Int64(0))
    var g = no_graph_build(Int(src64.unsafe_ptr()), Int(dst64.unsafe_ptr()), 2 * nb, a, NO_LOOPS_KEEP, 0,
                           Float32(1))
    _ = src64^
    _ = dst64^
    _ = bp^
    var b = _b()
    if py_type(params) is not py_type(Python.dict()):
        raise Error("TypeError: " + _where(fname) + "params must be a dict of the network's arrays (its "
                    + "state_dict names: lin_in.weight, ...)")
    var p = NoProgram()
    var ids = List[Int]()
    var shapes = List[List[Int]]()
    for key in range(_MPNN_KEYS):  # driver-loop: over the network's parameters
        var name = _mpnn_key(key)
        var value = py_get(params, PythonObject(name), PythonObject(None))
        if value is None:
            raise Error("ValueError: " + _where(fname) + "params has no '" + name + "'")
        var w = _param(value, name, fname, context, job)
        ids.append(p.input(w.count(), w.addr))
        shapes.append(w.shape.copy())
    _ = b
    _need(len(shapes[0]) == 2 and shapes[0][1] == 16 and shapes[0][0] >= 1, fname,
          "lin_in.weight must have shape (hidden, 16), got " + shape_text(shapes[0]))
    var hidden = shapes[0][0]
    _need(len(shapes[8]) == 2 and shapes[8][1] == hidden and shapes[8][0] >= 1, fname,
          "lin_out.weight must have shape (out_features, " + String(hidden) + "), got " + shape_text(shapes[8]))
    var out_f = shapes[8][0]
    var want = List[List[Int]]()
    want.append([hidden, 16])
    want.append([hidden])
    want.append([hidden, hidden])
    want.append([hidden, 4])
    want.append([hidden])
    want.append([hidden, hidden])
    want.append([hidden, hidden])
    want.append([hidden])
    want.append([out_f, hidden])
    want.append([out_f])
    for key in range(_MPNN_KEYS):  # driver-loop: over the network's parameters
        var same = len(want[key]) == len(shapes[key])
        if same:
            for d in range(len(want[key])):  # driver-loop: over the axes
                if want[key][d] != shapes[key][d]:
                    same = False
        _need(same, fname, _mpnn_key(key) + " must have shape " + shape_text(want[key]) + ", got "
              + shape_text(shapes[key]))
    var w = NoMpnnIds(ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], ids[8], ids[9])
    if not back:
        var shape: List[Int] = [m, out_f]
        var y = _output(shape, context, job, p)
        no_build_mpnn(p, g, mol, w, hidden, steps, out_f, y)
    else:
        var go = _admit(args[0], "grad_out", fname, context, 2, "<f4", False)
        _need(_shape_is(go, m, out_f), fname, "grad_out must have shape (" + String(m) + ", " + String(out_f)
              + "), got " + go.text())
        var gi = p.input(m * out_f, go.addr)
        var gids = List[Int]()
        for key in range(_MPNN_KEYS):  # driver-loop: over the network's parameters (their gradients)
            gids.append(_output(want[key], context, job, p))
        var d = NoMpnnGrads(gids[0], gids[1], gids[2], gids[3], gids[4], gids[5], gids[6], gids[7], gids[8],
                            gids[9])
        no_build_mpnn_backward(p, g, mol, w, d, gi, hidden, steps, out_f)
        job.in1 = Optional[AdmittedBuf](go^)
    job.graph = Optional[NoGraph](g^)
    job.mol = Optional[NoMolecules](mol^)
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
    _ = py_call(py_attr(job.keeps, "append"), bias_buf.keep)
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
        _ = py_call(py_attr(job.keeps, "append"), gbuf.keep)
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
    _ = py_call(py_attr(job.keeps, "append"), yq.keep)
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
        for key in range(_MPNN_KEYS):  # driver-loop: over the network's parameters
            py_setitem(result, PythonObject(_mpnn_key(key)), outs[key])
    elif job.op == NOP_DEEPONET_BACKWARD:
        var parts = Python.list()
        var at = 0
        for gi in range(4):  # driver-loop: the four lists
            var group = Python.list()
            for _ in range(job.groups[gi]):  # driver-loop: over the net's layers
                _ = py_call(py_attr(group, "append"), outs[at])
                at += 1
            _ = py_call(py_attr(parts, "append"), group)
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=job.scalar_addr)
        _ = py_call(py_attr(parts, "append"), PythonObject(Float64(sp[0])))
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


def x_neuralops_python_error(error: Error) -> PyObjectPtr:
    var message = String(error)
    if message.startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if message.startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if message.startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
