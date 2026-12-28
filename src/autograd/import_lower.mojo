# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The lowering of an import graph onto session operations, in Mojo
(plan MODEL_IMPORT (git history) section 7, step 2 of the native import boundary).

`onnx_import(handle, session, names, flat, addrs, source)` takes a graph read
by autograd/import_reader.mojo and an
inference `OpsSession` and does what importers/_lower.py and _program.py did
in Python, in the same order with the same arguments, so the captured
program's words are the Python lowering's word for word:

* resolve: the shapes (autograd/import_resolve.mojo `_resolve`) with the
  caller's input shapes (`names`, and `flat` as (rank, dims...) runs);
* the refusal pass: every node the outputs need matched against the table
  and its supported subset, with the shape resolution's problems, all
  listed, in graph order, before anything is uploaded (the same texts);
* the lowering: initializers uploaded through the cast path (float16,
  float64 and integers cast on the executor; a bfloat16 tensor or a `Gemm`
  `transB` weight through the weight import's records), the parameter-only
  subgraphs run once as session operations and persisted (read back and
  uploaded unchanged: a byte copy), the graph inputs as placeholders (an
  integer input read only as `Gather` indices an ids tensor), one or a few
  session operations per remaining node;
* the capture, then the reset and the release of every upload the program
  does not read.

`addrs` holds the address of each buffer of the graph (the model file and
external data files the caller maps, the reader's own bytes): the reader
keeps byte ranges only. Returns [status, ...]:
  0: [0, program_info, inputs [(name, dims, dtype name)], outputs [(name,
     dims, 1 for int32 words else 0)]]
  4: [4, message] (a fatal resolve error)
  5: [5, problems [(name, op or None, reason)]]

`onnx_import_bytes(model, path, session, names, flat, source)` is the one call
for a model file's bytes: the reader (import_reader.mojo onnx_read_lent) checks
them in place, `onnx_import` lowers the graph on them, the graph is released.
`onnx_import_file(path, session, names, flat, source)` reads the file and
calls it. The
reader's problems come back as status 5 like the lowering's; a file the
reader refuses outright as
  6: [6, reader status (1-4), message, 1 when the file does not exist].

The Python doors (`onnx_import_py`, `onnx_import_file_py`: argument and
result conversion only) are in import_lower_pyapi.mojo.

Description only on the host: names, shapes, axes and attribute numbers.
Element values are never computed here; every value computation, one-element
constants included, is a session operation on the executor."""
# cpu-route: model graph lowered on the host. The lowering is the import step
# before the runtime: it walks nodes, axes and integer shape constants
# (description) and emits one session call per operation; the only element
# bytes it touches are handed to the executor's upload unchanged.
from std.memory import bitcast

from autograd.import_reader import (
    AK_FLOAT, AK_FLOATS, AK_INT, AK_INTS, AK_STRING, AK_STRINGS, AK_TENSOR, AK_TENSORS, AttrVal,
    DT_BF16, DT_BOOL, DT_F16, DT_F32, DT_F64, DT_I32, DT_I64, GNode, GValue, ONNX_OK, OnnxGraph,
    OnnxPtr, S_EMPTY, TRec, _ONNX_GRAPHS, _last_attr, dtype_name, fatal_text, fmt_tuple, is_fatal,
    is_int_dtype, itemsize, onnx_graph, py_repr, ONNX_PROBLEMS, ONNX_CANNOT_OPEN, onnx_buffers, onnx_close,
    onnx_file_bytes, onnx_read_lent,
)
from autograd.import_resolve import (
    MaybeInts, RCtx, _RProblem, _ail, _as, _fatal, _in, _numel, _resolve, _slice, _slice_range,
    bernoulli_constant, range_float_bounds, resize_plan,
)
from autograd.ops_api import (
    OPS_ABS, OPS_ADD, OPS_ARGMAX, OPS_AVGPOOL2D, OPS_CEIL, OPS_COMPARE, OPS_CONCAT, OPS_CONV2D,
    OPS_COS, OPS_DIV, OPS_ELU, OPS_EMBEDDING, OPS_ERF, OPS_EXP, OPS_EXPAND, OPS_FLOOR, OPS_FULL,
    OPS_GELU, OPS_HARD_SIGMOID, OPS_HARD_SWISH, OPS_LAYER_NORM, OPS_LEAKY_RELU, OPS_LINEAR, OPS_LOG,
    OPS_LOGICAL, OPS_LOG_SOFTMAX, OPS_LOG_SOFTMAX_N, OPS_MATMUL, OPS_MAX, OPS_MAXIMUM, OPS_MAXPOOL2D,
    OPS_MEAN_N, OPS_MINIMUM, OPS_MUL, OPS_NARROW, OPS_PAD, OPS_PERMUTE, OPS_POW, OPS_RECIPROCAL,
    OPS_RELU, OPS_RESHAPE, OPS_RESHAPE_N, OPS_ROUND, OPS_SCALE, OPS_SIGMOID, OPS_SIGN, OPS_SIN,
    OPS_SOFTMAX, OPS_SOFTMAX_N, OPS_SOFTPLUS, OPS_SQRT, OPS_SUB, OPS_SUM_N, OPS_TAKE, OPS_TANH,
    OPS_TRANSPOSE, OPS_WHERE, OPS_ANY_ALL, OPS_CUMSUM, OPS_INDEX, OpsSession, ops_session,
)
# lane onnx-ops-2: the Sequential layer ops the wider Conv / pool / ConvTranspose / TopK entries record
# (codes 130..148 and 181..182, on the op chain's no-match path; no existing lowering reaches them)
from autograd.session_ops_conv import (
    OPS_CONV1D, OPS_CONV2D_ND, OPS_CONV3D, OPS_CONV_TRANSPOSE1D, OPS_CONV_TRANSPOSE2D, OPS_CONV_TRANSPOSE3D,
)
from autograd.session_ops_pool import (
    OPS_POOL_MAX1D, OPS_POOL_AVG1D, OPS_POOL_MAX2D, OPS_POOL_AVG2D, OPS_POOL_MAX3D, OPS_POOL_AVG3D,
)
from autograd.session_ops_extra import OPS_TOPK_INDICES, OPS_GATHER_AXIS
# lane onnx-ops-3: Resize / Upsample (code 150, and 154 for 3-D) with the upsampling's source scales
from autograd.session_ops_resize import OPS_INTERPOLATE, OPS_INTERPOLATE3D
from autograd.nn_conv import up_scale
# lane onnx-ops-3: Einsum's grammar and shapes
from autograd.import_einsum import EinsumSpec, einsum_spec
# lane onnx-ops-3: the boolean-mask idiom (NonZero -> GatherND -> ScatterND as a select)
from autograd.import_masked import MaskedRewrite, masked_problems, masked_restore, masked_rewrite
# lane onnx-ops-4: the general ScatterND (session code 117) and NonMaxSuppression in our fixed-shape form (250)
from autograd.nn_scatter import OPS_SCATTER_ND, scatter_nd_kind
from autograd.nms import OPS_NMS
from autograd.import_resolve import nms_plan
# lane onnx-ops-5: the readers of a NonMaxSuppression output (autograd/import_padded.mojo); a seeded Bernoulli
from autograd.import_padded import PadInfo, pad_analyse
from autograd.special_session import OPS_SPF_BERNOULLI
from autograd.program import OpsProgram
from autograd.rankn_api import rn_dims, rn_shape
from autograd.weight_import import session_load_check, wi_record_words, wi_source
from core.cast_in import CAST_KIND_BOOL, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CastIn
from sequence.exec_trait import Exec
from sequence.ops import FP

comptime IMPORT_OK = 0
comptime IMPORT_BAD_VALUE = 4
comptime IMPORT_PROBLEMS = 5
comptime IMPORT_READ_FAILED = 6  # onnx_import_file: the reader refused the file (read_status, message, missing)

# the largest tensor rank of a session (autograd/rankn.mojo RN_MAX_RANK)
comptime MAX_RANK = 8
# autograd/weight_import.mojo: the layouts, the C-order stride code (a record takes the tensor's own rank)
comptime _WI_LAYOUT_AS_IS = 2
comptime _WI_LAYOUT_TRANSPOSE = 3
comptime _WI_STRIDE_C = 0
# NumPy's dtype number of int64 (NPY_LONG on the 64-bit platforms mojolearn builds for):
# the constant Gather's index array, as importers/_lower.py handed it to Session.take
comptime _NPY_INT64 = 7

comptime _NO_HANDLE = -1

# lane onnx-ops-4 (Andrew, 2026-11-29: imported): True imports NonMaxSuppression as autograd/nms.mojo's fixed-shape
# result (the selected rows first, then [-1, -1, -1] rows); False refuses the node by name, pointing at
# Session.non_max_suppression (_check's not-in-table branch). The one line that switches the decision.
comptime IMPORT_NMS_PADDED = True


# ------------------------------------------------------------ small helpers --

def _contains(v: List[Int], x: Int) -> Bool:
    for i in range(len(v)):  # cpu-route: model graph lowered on the host (a short list)
        if v[i] == x:
            return True
    return False


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # cpu-route: model graph lowered on the host (one per axis)
        if a[i] != b[i]:
            return False
    return True


def _all_equal(v: List[Int]) -> Bool:
    """`len(set(v)) == 1`."""
    if len(v) == 0:
        return False
    for i in range(1, len(v)):  # cpu-route: model graph lowered on the host (one per axis)
        if v[i] != v[0]:
            return False
    return True


def _at(v: List[Int], i: Int) raises -> Int:
    """v[i] with Python's negative index; a fatal error out of range."""
    var j = i + len(v) if i < 0 else i
    if j < 0 or j >= len(v):
        raise _fatal("index " + String(i) + " out of range for " + fmt_tuple(v))
    return v[j]


def _range(a: Int, b: Int) -> List[Int]:
    var out = List[Int]()
    for i in range(a, b):  # cpu-route: model graph lowered on the host (one per axis)
        out.append(i)
    return out^


def _cat1(head: Int, v: List[Int]) -> List[Int]:
    """[head] + v."""
    var out = List[Int](capacity=len(v) + 1)
    out.append(head)
    for i in range(len(v)):  # cpu-route: model graph lowered on the host (one per axis)
        out.append(v[i])
    return out^


def _session_shape(shape: List[Int]) -> List[Int]:
    """The shape a session holds for a model value: at least two axes, a
    scalar (1, 1) and a [n] vector (1, n)."""
    if len(shape) >= 2:
        return shape.copy()
    var out = List[Int]()
    for _ in range(2 - len(shape)):  # cpu-route: model graph lowered on the host (padding axes)
        out.append(1)
    for i in range(len(shape)):  # cpu-route: model graph lowered on the host (one per axis)
        out.append(shape[i])
    return out^


def _norm(axis: Int, rank: Int) raises -> Int:
    """importers/_lower.py _norm: a refusal (not fatal) when out of range."""
    var hi = rank if rank > 1 else 1
    if not (-hi <= axis and axis < hi):
        raise Error("axis " + String(axis) + " is out of range for rank " + String(rank))
    return axis + rank if axis < 0 else axis


def _sax(axis: Int, rank: Int) raises -> Int:
    """The session axis of model axis `axis` of a rank-`rank` value."""
    return _norm(axis, rank) + (2 - rank if rank < 2 else 0)


def _af(g: OnnxGraph, n: GNode, name: String, default: Float64) raises -> Float64:
    """A number attribute (n.attrs.get(name, default)) as a Python float."""
    var k = _last_attr(g.st, n.attrs, name)
    if k < 0:
        return default
    if n.attrs[k].kind == AK_FLOAT:
        return n.attrs[k].f
    if n.attrs[k].kind == AK_INT:
        return Float64(n.attrs[k].i)
    raise _fatal("attribute '" + name + "' of " + g.st.text(n.name) + " is not a number")


def _ai(g: OnnxGraph, n: GNode, name: String, default: Int) raises -> Int:
    """An int attribute (n.attrs.get(name, default))."""
    var k = _last_attr(g.st, n.attrs, name)
    if k < 0:
        return default
    if n.attrs[k].kind != AK_INT:
        raise _fatal("attribute '" + name + "' of " + g.st.text(n.name) + " is not an int")
    return n.attrs[k].i


def _has_in(n: GNode, i: Int) -> Bool:
    """`len(n.inputs) > i and n.inputs[i]`."""
    return len(n.inputs) > i and n.inputs[i] != S_EMPTY


def _ints(c: RCtx, g: OnnxGraph, name: Int) -> MaybeInts:
    """importers/_lower.py _Graph.ints: the folded integers of `name` or an
    integer initializer's, else none (nothing recorded)."""
    if name == S_EMPTY:
        return MaybeInts(False, List[Int]())
    var got = c.f_slot.get(name)
    if got:
        return MaybeInts(True, c.f_vals[got.value()].copy())
    var k = g.init_of(name)
    if k >= 0 and is_int_dtype(g.inits[k].dtype):
        return MaybeInts(True, g.inits[k].ints.copy())
    return MaybeInts(False, List[Int]())


def _is_float(dt: Int) -> Bool:
    return dt == DT_F32 or dt == DT_F16 or dt == DT_BF16 or dt == DT_F64


def _desc_inputs(op: String, c: RCtx, n: GNode) -> List[Int]:
    """The inputs of an op that are description (static integers folded at import), not data. `c` and `n` are read
    only by the Bernoulli branch (lane onnx-ops-5: a seeded Bernoulli's probabilities are data)."""
    var d = List[Int]()
    if (op == "Reshape" or op == "Expand" or op == "Squeeze" or op == "Unsqueeze" or op == "Split"
            or op == "ReduceSum" or op == "ReduceMean" or op == "ReduceMax" or op == "ReduceMin"
            or op == "ReduceL2" or op == "Trilu" or op == "CumSum"):
        d.append(1)
    # Gather's indices are data (smoke-fix-neural, 2026-11-30): lane onnx-ops-5 lowers computed indices as one
    # gather on the executor (_Low._gather), so the node computing them must be needed. With Gather listed here the
    # walk in _analyse never lowered that node and _gather's `get` raised "the lowering reached value 'bidx' before
    # the node that computes it" (lane sequence-onnx-import-readers, L40S smoke of 1a2b017793). Folded indices still
    # need no node (_analyse skips a node whose outputs are folded), and an initializer has no node, so a constant
    # or ids-input Gather lowers exactly as before. autograd/import_padded.mojo `_is_desc` already omits Gather.
    elif op == "Slice":
        d.append(1)
        d.append(2)
        d.append(3)
        d.append(4)
    elif op == "Pad":
        d.append(1)
        d.append(3)
    elif op == "ConstantOfShape" or op == "Shape" or op == "Size":
        d.append(0)
    elif op == "Dropout":
        d.append(1)
        d.append(2)
    elif op == "Range":
        d.append(0)
        d.append(1)
        d.append(2)
    elif op == "Tile" or op == "TopK":
        # lane onnx-ops-2: the repeats and K, folded at import
        d.append(1)
    elif op == "Bernoulli":
        # lane onnx-ops-3: the probabilities are read statically (all zeros or all ones), never computed; lane
        # onnx-ops-5: unless the node samples (a seed attribute, probabilities not static), when they are data
        if len(n.outputs) == 0 or n.outputs[0] not in c.bern_sampled:
            d.append(0)
    elif op == "Resize":
        # lane onnx-ops-3: roi, scales and sizes, read statically
        d.append(1)
        d.append(2)
        d.append(3)
    elif op == "Upsample":
        d.append(1)
    elif op == "NonMaxSuppression":
        # lane onnx-ops-4: max_output_boxes_per_class, iou_threshold and score_threshold, read statically
        d.append(2)
        d.append(3)
        d.append(4)
    return d^


# --------------------------------------------------------- the op table --

def _unary_code(op: String) -> Int:
    """The session operation of a one-input elementwise op, 0 when none
    (Not is OPS_LOGICAL kind 0, below)."""
    if op == "Relu":
        return OPS_RELU
    if op == "Sigmoid":
        return OPS_SIGMOID
    if op == "Tanh":
        return OPS_TANH
    if op == "Exp":
        return OPS_EXP
    if op == "Log":
        return OPS_LOG
    if op == "Sqrt":
        return OPS_SQRT
    if op == "Reciprocal":
        return OPS_RECIPROCAL
    if op == "Erf":
        return OPS_ERF
    if op == "Softplus":
        return OPS_SOFTPLUS
    if op == "Abs":
        return OPS_ABS
    if op == "Floor":
        return OPS_FLOOR
    if op == "Ceil":
        return OPS_CEIL
    if op == "Round":
        return OPS_ROUND
    if op == "Sin":
        return OPS_SIN
    if op == "Cos":
        return OPS_COS
    if op == "Sign":
        return OPS_SIGN
    if op == "HardSwish":
        return OPS_HARD_SWISH
    return 0


def _is_unary(op: String) -> Bool:
    return _unary_code(op) != 0 or op == "Not"


def _is_binary(op: String) -> Bool:
    return (op == "Add" or op == "Sub" or op == "Mul" or op == "Div" or op == "Equal" or op == "Greater"
        or op == "Less" or op == "GreaterOrEqual" or op == "LessOrEqual" or op == "And" or op == "Or")


def _is_reduce(op: String) -> Bool:
    return op == "ReduceSum" or op == "ReduceMean" or op == "ReduceMax" or op == "ReduceMin" or op == "ReduceL2"


def _in_table(op: String) -> Bool:
    """The ops importers/_lower.py's _TABLE lowers."""
    if _is_unary(op) or _is_binary(op) or _is_reduce(op):
        return True
    return (op == "Reshape" or op == "Flatten" or op == "Squeeze" or op == "Unsqueeze" or op == "Shape"
        or op == "Size" or op == "Identity" or op == "Dropout" or op == "Cast" or op == "CastLike" or op == "Neg"
        or op == "LeakyRelu" or op == "Elu" or op == "HardSigmoid" or op == "Gelu" or op == "Pow"
        or op == "Max" or op == "Min" or op == "Where" or op == "Clip" or op == "MatMul" or op == "Gemm"
        or op == "Softmax" or op == "LogSoftmax" or op == "LayerNormalization" or op == "RMSNormalization"
        or op == "BatchNormalization" or op == "InstanceNormalization" or op == "GroupNormalization"
        or op == "Transpose" or op == "Expand" or op == "Concat" or op == "Split" or op == "Slice"
        or op == "Gather" or op == "ArgMax" or op == "GlobalAveragePool" or op == "GlobalMaxPool"
        or op == "Conv" or op == "MaxPool" or op == "AveragePool" or op == "Pad" or op == "Trilu"
        or op == "ConstantOfShape" or op == "Constant" or op == "CumSum" or op == "GatherND"
        # lane onnx-ops-2 (tested last: an op of the older table returns before these compares)
        or op == "ConvTranspose" or op == "Tile" or op == "TopK"
        # lane onnx-ops-3 (after lane onnx-ops-2's): a float Range (an integer Range is folded and never reaches
        # the table) and IsNaN
        or op == "Range" or op == "IsNaN" or op == "Bernoulli" or op == "Resize" or op == "Upsample"
        or op == "Einsum"
        # lane onnx-ops-4 (after lane onnx-ops-3's): the general ScatterND; NonMaxSuppression behind its switch
        or op == "ScatterND" or (IMPORT_NMS_PADDED and op == "NonMaxSuppression")
        # lane w527 (after lane onnx-ops-4's): GatherElements, one gather on the executor (_Low._gather_elements)
        or op == "GatherElements")


# ------------------------------------------------------------ the analysis --

struct _An(Movable):
    """importers/_lower.py _Graph: which values are constant, which nodes
    the outputs need, who reads each value, the ids inputs."""
    var inputs: List[Int]            # g.inputs slots that are not initializers
    var const: Dict[Int, Bool]
    var needed: List[Int]            # node slots, graph order
    var want: Dict[Int, Bool]
    var consumers: Dict[Int, Int]    # value -> number of needed-node reads
    var outs: Dict[Int, Bool]        # graph output names
    var index_inputs: Dict[Int, Bool]
    # lane onnx-ops-5: the values that follow a NonMaxSuppression selection (empty unless the graph has one)
    var pad: PadInfo

    def __init__(out self):
        self.inputs = List[Int]()
        self.const = Dict[Int, Bool]()
        self.needed = List[Int]()
        self.want = Dict[Int, Bool]()
        self.consumers = Dict[Int, Int]()
        self.outs = Dict[Int, Bool]()
        self.index_inputs = Dict[Int, Bool]()
        self.pad = PadInfo()

    def used(self, name: Int) -> Bool:
        """A needed node or a graph output reads value `name`."""
        return name != S_EMPTY and (name in self.consumers or name in self.outs)


def _analyse(g: OnnxGraph, c: RCtx) raises -> _An:
    var a = _An()
    for i in range(len(g.inputs)):  # cpu-route: model graph lowered on the host (graph inputs)
        if g.init_of(g.inputs[i].name) < 0:
            a.inputs.append(i)
    for i in range(len(g.inits)):  # cpu-route: model graph lowered on the host (initializers)
        a.const[g.inits[i].name] = True
    for i in range(len(c.f_name)):  # cpu-route: model graph lowered on the host (folded values)
        a.const[c.f_name[i]] = True
    for k in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (graph nodes)
        var all_c = True
        for j in range(len(g.nodes[k].inputs)):  # cpu-route: model graph lowered on the host (node inputs)
            var x = g.nodes[k].inputs[j]
            if x != S_EMPTY and x not in a.const:
                all_c = False
        if all_c:
            for j in range(len(g.nodes[k].outputs)):  # cpu-route: model graph lowered on the host (node outputs)
                if g.nodes[k].outputs[j] != S_EMPTY:
                    a.const[g.nodes[k].outputs[j]] = True
    # the nodes the outputs need, back from the outputs; a folded value needs no node
    for i in range(len(g.outputs)):  # cpu-route: model graph lowered on the host (graph outputs)
        a.want[g.outputs[i].name] = True
        a.outs[g.outputs[i].name] = True
    var rev = List[Int]()
    var k = len(g.nodes) - 1
    while k >= 0:  # cpu-route: model graph lowered on the host (graph nodes, last to first)
        var hit = False
        for j in range(len(g.nodes[k].outputs)):  # cpu-route: model graph lowered on the host (node outputs)
            var o = g.nodes[k].outputs[j]
            if o != S_EMPTY and o in a.want and o not in c.f_slot:
                hit = True
        if hit:
            rev.append(k)
            var desc = _desc_inputs(g.st.text(g.nodes[k].op), c, g.nodes[k])
            for j in range(len(g.nodes[k].inputs)):  # cpu-route: model graph lowered on the host (node inputs)
                if g.nodes[k].inputs[j] != S_EMPTY and not _contains(desc, j):
                    a.want[g.nodes[k].inputs[j]] = True
        k -= 1
    var r = len(rev) - 1
    while r >= 0:  # cpu-route: model graph lowered on the host (needed nodes)
        a.needed.append(rev[r])
        r -= 1
    for q in range(len(a.needed)):  # cpu-route: model graph lowered on the host (needed nodes)
        ref n = g.nodes[a.needed[q]]
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node inputs)
            var x = n.inputs[j]
            if x != S_EMPTY:
                a.consumers[x] = a.consumers.get(x, 0) + 1
    # integer model inputs that needed nodes read only as Gather indices: ids tensors
    for q in range(len(a.inputs)):  # cpu-route: model graph lowered on the host (graph inputs)
        ref v = g.inputs[a.inputs[q]]
        var name = v.name
        if not (v.dtype == DT_I64 or v.dtype == DT_I32) or name not in a.consumers or name in a.outs:
            continue
        var only = True
        for t in range(len(a.needed)):  # cpu-route: model graph lowered on the host (the input's readers)
            ref n = g.nodes[a.needed[t]]
            if not _contains(n.inputs, name):
                continue
            if not (g.st.text(n.op) == "Gather" and len(n.inputs) > 1 and n.inputs[1] == name and n.inputs[0] != name):
                only = False
        if only:
            a.index_inputs[name] = True
    return a^


def _pad_unconst(g: OnnxGraph, c: RCtx, mut a: _An) raises:
    """lane onnx-ops-5: a folded value holding a NonMaxSuppression count is computed on the executor at every run,
    so it and every value computed from it are not constants (a constant would be computed once at import and
    kept). A folded value that does not hold the count (a static shape integer) stays a constant."""
    var bad = Dict[Int, Bool]()
    for e in a.pad.dyn.items():  # cpu-route: model graph lowered on the host (count values)
        bad[e.key] = True
    for k in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (graph nodes)
        var hit = False
        for j in range(len(g.nodes[k].inputs)):  # cpu-route: model graph lowered on the host (node inputs)
            if g.nodes[k].inputs[j] in bad:
                hit = True
        if not hit:
            continue
        for j in range(len(g.nodes[k].outputs)):  # cpu-route: model graph lowered on the host (node outputs)
            var o = g.nodes[k].outputs[j]
            if o == S_EMPTY or (o in c.f_slot and not a.pad.is_dyn(o)):
                continue
            bad[o] = True
    for e in bad.items():  # cpu-route: model graph lowered on the host (count values)
        if e.key in a.const:
            _ = a.const.pop(e.key)


# ------------------------------------------------------------ subset checks --

@fieldwise_init
struct _Win(Copyable, Movable):
    """(kernel, strides, pads, dilations) of a Conv or pool node, the pads explicit."""
    var k: List[Int]
    var st: List[Int]
    var pads: List[Int]
    var dil: List[Int]


def _window(g: OnnxGraph, c: RCtx, n: GNode) raises -> _Win:
    """importers/_lower.py _window: auto_pad resolved from the static shapes
    (VALID no padding; SAME_UPPER / SAME_LOWER to ceil(size / stride)
    outputs, the odd count at the end or at the start)."""
    var s = c.shape(_in(n, 0))
    var spatial = len(s) - 2 if len(s) > 2 else 0
    var k = List[Int]()
    if not _ail(g, n, "kernel_shape", k):
        var kop = g.st.text(n.op)
        # lane onnx-ops-2: ConvTranspose's kernel from its weight too (a pool always names kernel_shape, and a
        # Conv returns on the first compare)
        if kop == "Conv" or kop == "ConvTranspose":
            var ws = c.shape(_in(n, 1))
            k = _slice(ws, 2, len(ws))
    var st = List[Int]()
    if not _ail(g, n, "strides", st):
        st = List[Int](length=spatial, fill=1)
    var pads = List[Int]()
    if not _ail(g, n, "pads", pads):
        pads = List[Int](length=2 * spatial, fill=0)
    var dil = List[Int]()
    if not _ail(g, n, "dilations", dil):
        dil = List[Int](length=spatial, fill=1)
    var auto = _as(g, n, "auto_pad", "NOTSET")
    if auto == "VALID":
        pads = List[Int](length=2 * spatial, fill=0)
    elif (auto == "SAME_UPPER" or auto == "SAME_LOWER") and len(k) == spatial and len(st) == spatial:
        var before = List[Int]()
        var after = List[Int]()
        for i in range(spatial):  # cpu-route: model graph lowered on the host (one per spatial axis)
            var d = s[2 + i]
            if st[i] == 0:
                raise _fatal("strides of " + g.st.text(n.name) + " hold 0")
            var di = _at(dil, i)
            var total = (-(-d // st[i]) - 1) * st[i] + (k[i] - 1) * di + 1 - d
            if total < 0:
                total = 0
            var first = total // 2 if auto == "SAME_UPPER" else total - total // 2
            before.append(first)
            after.append(total - first)
        pads = before^
        for i in range(len(after)):  # cpu-route: model graph lowered on the host (one per spatial axis)
            pads.append(after[i])
    return _Win(k^, st^, pads^, dil^)


def _pad_counts(pads: List[Int]) raises -> List[Int]:
    """Session.pad counts of a rank-4 (N, C, H, W) value from 2-D ONNX
    window pads (top, left, bottom, right)."""
    var out = List[Int](length=8, fill=0)
    out[2] = _at(pads, 0)
    out[3] = _at(pads, 1)
    out[6] = _at(pads, 2)
    out[7] = _at(pads, 3)
    return out^


# ------------------------------------------- lane onnx-ops-2: wider windows --

def _conv_t_output_padding(g: OnnxGraph, n: GNode, sp: Int) raises -> List[Int]:
    """ConvTranspose's output_padding (zeros when absent), one per spatial axis."""
    var op = List[Int]()
    if not _ail(g, n, "output_padding", op):
        op = List[Int](length=sp, fill=0)
    if len(op) != sp:
        raise Error("output_padding=" + fmt_tuple(op) + " does not match " + String(sp) + " spatial axes")
    return op^


def _window_t(g: OnnxGraph, c: RCtx, n: GNode) raises -> _Win:
    """The window of a ConvTranspose node, its pads explicit (ONNX's rule): output_shape, or auto_pad SAME_UPPER /
    SAME_LOWER (output = input * stride), sets total = stride * (in - 1) + output_padding + (k - 1) * dilation + 1
    - output, split total // 2 first for SAME_UPPER and total - total // 2 first otherwise; VALID no padding."""
    var w = _window(g, c, n)
    var s = c.shape(_in(n, 0))
    var sp = len(s) - 2
    var auto = _as(g, n, "auto_pad", "NOTSET")
    var osh = List[Int]()
    var has_os = _ail(g, n, "output_shape", osh)
    if auto == "VALID" and not has_os:
        w.pads = List[Int](length=2 * sp, fill=0)
        return w^
    if not has_os and auto != "SAME_UPPER" and auto != "SAME_LOWER":
        return w^
    if len(w.k) != sp or len(w.st) != sp or len(w.dil) != sp:
        raise Error("kernel_shape, strides or dilations do not match " + String(sp) + " spatial axes")
    var opad = _conv_t_output_padding(g, n, sp)
    if has_os and len(osh) == sp + 2:
        osh = _slice(osh, 2, len(osh))
    if has_os and len(osh) != sp:
        raise Error("output_shape=" + fmt_tuple(osh) + " does not match " + String(sp) + " spatial axes")
    var before = List[Int]()
    var after = List[Int]()
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        var want = osh[i] if has_os else s[2 + i] * w.st[i]
        var total = w.st[i] * (s[2 + i] - 1) + opad[i] + (w.k[i] - 1) * w.dil[i] + 1 - want
        var first = total // 2 if auto == "SAME_UPPER" else total - total // 2
        before.append(first)
        after.append(total - first)
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        before.append(after[i])
    w.pads = before^
    return w^


def _pool_native_out(w: _Win, s: List[Int], ceil: Bool) raises -> List[Int]:
    """The output sizes the native pool gives for window w over s (N, C, spatial...): the symmetric pads in its
    words, or pads that differ at the two ends placed first and none in the words (PyTorch's rule: ceil keeps a last
    window that starts inside the padded input)."""
    var sp = len(s) - 2
    var sym = _pool_sym(w, sp)
    var out = List[Int]()
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        var size = s[2 + i]
        var p = w.pads[i]
        if not sym:
            size += w.pads[i] + w.pads[sp + i]
            p = 0
        var span = size + 2 * p - (w.k[i] - 1) * w.dil[i] - 1
        if w.st[i] < 1:
            raise _fatal("strides hold " + String(w.st[i]))
        var o = (-(-span // w.st[i]) if ceil else span // w.st[i]) + 1
        if ceil and (o - 1) * w.st[i] >= size + p:
            o -= 1
        out.append(o)
    return out^


def _pool_sym(w: _Win, sp: Int) -> Bool:
    """Each axis pads the same at both ends, at most half the kernel (the native pool's padding words)."""
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        if w.pads[i] != w.pads[sp + i] or 2 * w.pads[i] > w.k[i]:
            return False
    return True


def _pads_sym(pads: List[Int], sp: Int) -> Bool:
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        if pads[i] != pads[sp + i]:
            return False
    return True


def _pad_counts_nd(pads: List[Int], sp: Int) -> List[Int]:
    """Session.pad counts of a rank-(sp + 2) (N, C, spatial...) value from ONNX window pads (begins, then ends)."""
    var r = sp + 2
    var out = List[Int](length=2 * r, fill=0)
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        out[2 + i] = pads[i]
        out[r + 2 + i] = pads[sp + i]
    return out^


def _conv_old_route(w: _Win, rank: Int) -> Bool:
    """The Conv nodes the lowering took before lane onnx-ops-2 (1-D, or 2-D with equal strides, dilations 1): they
    keep OPS_CONV2D and its padding steps; every other Conv takes _conv_nd."""
    if rank != 3 and not (rank == 4 and _all_equal(w.st)):
        return False
    for j in range(len(w.dil)):  # cpu-route: model graph lowered on the host (one per spatial axis)
        if w.dil[j] != 1:
            return False
    return True


def _pool_old_route(w: _Win, s: List[Int], o: List[Int]) raises -> Bool:
    """The pool nodes the lowering took before lane onnx-ops-2 (2-D, a square kernel, equal strides, dilations 1,
    no partial ceil_mode window): they keep OPS_MAXPOOL2D / OPS_AVGPOOL2D and their padding steps."""
    if len(s) != 4 or not _all_equal(w.k) or not _all_equal(w.st) or len(w.pads) != 4:
        return False
    for j in range(len(w.dil)):  # cpu-route: model graph lowered on the host (one per spatial axis)
        if w.dil[j] != 1:
            return False
    for i in range(2):  # cpu-route: model graph lowered on the host (two spatial axes)
        var sti = _at(w.st, i)
        if sti < 1:
            raise _fatal("strides hold " + String(sti))
        if (s[2 + i] + w.pads[i] + w.pads[2 + i] - w.k[i]) // sti + 1 != o[2 + i]:
            return False
    return True


def _pool_words(sp: Int, is_max: Bool, w: _Win, p: List[Int], ceil: Int, cip: Int) -> List[Int]:
    """The integer words of pool code 140..145 (autograd/session_ops_pool.mojo pool_int_count)."""
    var out = List[Int]()
    if sp == 1:
        out = [w.k[0], w.st[0], p[0]]
        if is_max:
            out.append(w.dil[0])
            out.append(ceil)
        else:
            out.append(ceil)
            out.append(cip)
        return out^
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        out.append(w.k[i])
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        out.append(w.st[i])
    for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
        out.append(p[i])
    if is_max:
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            out.append(w.dil[i])
        out.append(ceil)
    else:
        out.append(ceil)
        out.append(cip)
        out.append(0)  # divisor_override: none
    return out^


def _q(g: OnnxGraph, name: Int) -> String:
    """'name' as the messages quote a value."""
    return "'" + g.st.text(name) + "'"


def _extra_outputs(g: OnnxGraph, a: _An, n: GNode, what: String) -> List[String]:
    var out = List[String]()
    for j in range(1, len(n.outputs)):  # cpu-route: model graph lowered on the host (node outputs)
        if a.used(n.outputs[j]):
            out.append("the " + what + " output is not supported")
            return out^
    return out^


def _subset(g: OnnxGraph, c: RCtx, a: _An, n: GNode, op: String) raises -> List[String]:
    """The subset check of node n (importers/_lower.py _c_*): its problems.
    A plain Error is a refusal that replaces them (Python's _Refuse)."""
    var out = List[String]()
    if _is_binary(op):
        if op == "Div":
            var dt = c.dtype(n.outputs[0]) if c.has(n.outputs[0]) else -1
            if dt == DT_I64 or dt == DT_I32:
                out.append("integer division of tensor values is not supported")
        return out^
    if _is_reduce(op):
        var axes = n.inputs[1] if len(n.inputs) > 1 else S_EMPTY
        if axes != S_EMPTY and not _ints(c, g, axes).ok:
            out.append("the axes are computed from the model's inputs (static axes are supported)")
        return out^
    if op == "Cast" or op == "CastLike":
        # lane w526: CastLike is the Cast to its second input's type (autograd/import_resolve.mojo `_r_cast_like`)
        # lane onnx-ops-5: floating-point values to an integer type (truncated toward zero) or to bool (x != 0)
        # lower on the executor (_Low._cast_from_float). Lane w526 (2026-12-21): integer values to bool too (x != 0 on
        # the float values every importer integer is held as: exact for every integer), which a Hugging Face model's
        # attention mask takes (`attention_mask.to(torch.bool)`); was refused here
        return out^
    if op == "Gelu":
        var ap = _as(g, n, "approximate", "none")
        if ap != "none" and ap != "tanh":
            out.append("approximate=" + py_repr(ap) + " (only 'none' and 'tanh' are supported)")
        return out^
    if op == "LayerNormalization":
        out = _extra_outputs(g, a, n, "Mean or InvStdDev")
        var s = c.shape(_in(n, 0))
        var r = len(s)
        var ax = _ai(g, n, "axis", -1)
        if r == 0 or _norm(ax, r) != r - 1:
            out.append("axis=" + String(ax) + " normalizes more than the last axis of " + fmt_tuple(s)
                       + " (only the last axis is supported)")
            return out^
        for j in range(1, min(3, len(n.inputs))):  # cpu-route: model graph lowered on the host (scale and bias)
            var i = n.inputs[j]
            if i != S_EMPTY and _numel(c.shape(i)) != s[r - 1]:
                out.append(_q(g, i) + " of shape " + fmt_tuple(c.shape(i)) + " is not one value per feature ("
                           + String(s[r - 1]) + ")")
        if not _af(g, n, "epsilon", 1e-5) > 0:
            out.append("epsilon must be positive")
        return out^
    if op == "RMSNormalization":
        out = _extra_outputs(g, a, n, "InvStdDev")
        var s = c.shape(_in(n, 0))
        var r = len(s)
        var ax = _ai(g, n, "axis", -1)
        if r == 0 or _norm(ax, r) != r - 1:
            out.append("axis=" + String(ax) + " normalizes more than the last axis of " + fmt_tuple(s)
                       + " (only the last axis is supported)")
        elif _numel(c.shape(_in(n, 1))) != s[r - 1]:
            out.append("scale of shape " + fmt_tuple(c.shape(_in(n, 1))) + " is not one value per feature ("
                       + String(s[r - 1]) + ")")
        return out^
    if op == "BatchNormalization":
        out = _extra_outputs(g, a, n, "running statistics")
        if _ai(g, n, "training_mode", 0) != 0:
            out.append("training_mode=1 (only inference is supported)")
        var s = c.shape(_in(n, 0))
        if len(s) < 2:
            out.append("input " + fmt_tuple(s) + " has no channel axis")
            return out^
        for j in range(1, min(5, len(n.inputs))):  # cpu-route: model graph lowered on the host (the four statistics)
            var i = n.inputs[j]
            if i == S_EMPTY or i not in a.const:
                out.append(_q(g, i) + " is computed from the model's inputs (constant statistics are supported)")
            elif _numel(c.shape(i)) != s[1]:
                out.append(_q(g, i) + " of shape " + fmt_tuple(c.shape(i)) + " is not one value per channel ("
                           + String(s[1]) + ")")
        return out^
    if op == "InstanceNormalization":
        var s = c.shape(_in(n, 0))
        if len(s) < 3:
            out.append("input " + fmt_tuple(s) + " needs rank 3 or more")
            return out^
        for j in range(1, min(3, len(n.inputs))):  # cpu-route: model graph lowered on the host (scale and bias)
            var i = n.inputs[j]
            if i != S_EMPTY and _numel(c.shape(i)) != s[1]:
                out.append(_q(g, i) + " of shape " + fmt_tuple(c.shape(i)) + " is not one value per channel ("
                           + String(s[1]) + ")")
        return out^
    if op == "GroupNormalization":
        var s = c.shape(_in(n, 0))
        if len(s) < 3:
            out.append("input " + fmt_tuple(s) + " needs rank 3 or more")
            return out^
        var gk = _last_attr(g.st, n.attrs, "num_groups")
        var gtext = String("None")
        var gr = 0
        var ok = False
        if gk >= 0:
            if n.attrs[gk].kind == AK_INT:
                gr = n.attrs[gk].i
                gtext = String(gr)
                ok = True
            elif n.attrs[gk].kind == AK_FLOAT:
                gtext = String(n.attrs[gk].f)
            else:
                raise _fatal("attribute 'num_groups' of " + g.st.text(n.name) + " is not an int")
        if not ok or gr < 1 or s[1] % gr != 0:
            out.append("num_groups=" + gtext + " does not divide " + String(s[1]) + " channels")
            return out^
        for j in range(1, min(3, len(n.inputs))):  # cpu-route: model graph lowered on the host (scale and bias)
            var i = n.inputs[j]
            if i != S_EMPTY:
                var p = _numel(c.shape(i))
                if p != s[1] and p != gr:
                    out.append(_q(g, i) + " of shape " + fmt_tuple(c.shape(i)) + " is neither per channel ("
                               + String(s[1]) + ") nor per group (" + String(gr) + ")")
        return out^
    if op == "Split":
        var s = c.shape(_in(n, 0))
        var ax = _norm(_ai(g, n, "axis", 0), len(s))
        for j in range(len(n.outputs)):  # cpu-route: model graph lowered on the host (node outputs)
            var o = n.outputs[j]
            if o != S_EMPTY and c.has(o) and c.shape(o)[ax] == 0:
                out.append("an empty piece is not supported")
                return out^
        return out^
    if op == "Slice":
        # lane onnx-ops-2: any static steps (a step other than 1 is one gather of the kept positions)
        if len(n.inputs) > 4 and n.inputs[4] != S_EMPTY and not _ints(c, g, n.inputs[4]).ok:
            out.append("the steps are computed from the model's inputs (static steps are supported)")
        if _contains(c.shape(n.outputs[0]), 0):
            out.append("an empty slice is not supported")
        return out^
    if op == "Gather":
        # lane onnx-ops-5: indices computed from the model's inputs are one gather on the executor (_Low._gather),
        # so constant indices, an ids input and computed indices are all supported
        return out^
    if op == "ArgMax":
        if _ai(g, n, "select_last_index", 0) != 0:
            out.append("select_last_index=1 is not supported")
        return out^
    if op == "CumSum":
        var axis = _ints(c, g, _in(n, 1))
        if not axis.ok:
            out.append("the axis is computed from the model's inputs (a static axis is supported)")
        elif len(axis.v) != 1:
            out.append("the axis must be one integer")
        return out^
    if op == "Conv" or op == "ConvTranspose":
        # lane onnx-ops-2: 1-D, 2-D and 3-D, any group, any dilation, per-axis strides, any pads or auto_pad
        var s = c.shape(_in(n, 0))
        var tr = op == "ConvTranspose"
        if len(s) != 3 and len(s) != 4 and len(s) != 5:
            out.append("input " + fmt_tuple(s) + ": only 1-D, 2-D and 3-D convolutions are supported")
            return out^
        var w: _Win
        if tr:
            w = _window_t(g, c, n)
        else:
            w = _window(g, c, n)
        var group = _ai(g, n, "group", 1)
        var ws = c.shape(_in(n, 1))
        var ic = s[1]
        var oc = ws[1] * group if tr else ws[0]
        if group < 1 or ic % group != 0 or oc % group != 0:
            out.append("group=" + String(group) + " does not divide " + String(ic) + " input and "
                       + String(oc) + " output channels")
        var bad = False
        for j in range(len(w.dil)):  # cpu-route: model graph lowered on the host (one per spatial axis)
            if w.dil[j] < 1:
                bad = True
        if bad:
            out.append("dilations=" + fmt_tuple(w.dil) + " (each must be at least 1)")
        bad = False
        for j in range(len(w.st)):  # cpu-route: model graph lowered on the host (one per spatial axis)
            if w.st[j] < 1:
                bad = True
        if bad:
            out.append("strides=" + fmt_tuple(w.st) + " (each must be at least 1)")
        var pbad = False
        for j in range(len(w.pads)):  # cpu-route: model graph lowered on the host (one per side)
            if w.pads[j] < 0:
                pbad = True
        if pbad:
            out.append("pads=" + fmt_tuple(w.pads) + " (negative pads are not supported)")
        if tr and not pbad:
            var sp = len(s) - 2
            var opad = _conv_t_output_padding(g, n, sp)
            for j in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
                if _at(w.pads, j) != _at(w.pads, sp + j):
                    out.append("pads=" + fmt_tuple(w.pads) + " (a transposed convolution takes the same pad at "
                               + "both ends of an axis)")
                    return out^
                if opad[j] < 0 or opad[j] >= _at(w.st, j):
                    out.append("output_padding=" + fmt_tuple(opad) + " (each must be between 0 and stride - 1)")
                    return out^
        return out^
    if op == "MaxPool" or op == "AveragePool":
        # lane onnx-ops-2: 1-D, 2-D and 3-D, any kernel_shape, strides and pads below the kernel, max pool
        # dilations, ceil_mode and count_include_pad
        out = _extra_outputs(g, a, n, "Indices")
        var s = c.shape(_in(n, 0))
        if len(s) != 3 and len(s) != 4 and len(s) != 5:
            out.append("input " + fmt_tuple(s) + ": only 1-D, 2-D and 3-D pooling is supported")
            return out^
        var w = _window(g, c, n)
        var sp = len(s) - 2
        if len(w.k) > 0:
            var pbad = False
            for j in range(len(w.pads)):  # cpu-route: model graph lowered on the host (one per side)
                if w.pads[j] < 0 or w.pads[j] >= w.k[j % len(w.k)]:
                    pbad = True
            if pbad:
                # a pad of the kernel's size or more makes windows of padding only
                out.append("pads=" + fmt_tuple(w.pads) + " (each pad must be between 0 and kernel_shape - 1)")
        # lane onnx-ops-5: an average pool's dilations lower natively (_Low._avg_pool_dilated)
        var dbad = False
        for j in range(len(w.dil)):  # cpu-route: model graph lowered on the host (one per spatial axis)
            if w.dil[j] < 1:
                dbad = True
        if dbad:
            out.append("dilations=" + fmt_tuple(w.dil) + " (each must be at least 1)")
        if _ai(g, n, "storage_order", 0) != 0:
            out.append("storage_order=1 is not supported")
        if len(w.k) == sp and len(w.st) == sp and len(w.pads) == 2 * sp and len(w.dil) == sp:
            var o = c.shape(n.outputs[0])
            if _pool_old_route(w, s, o):
                return out^  # the square 2-D route the lowering took before lane onnx-ops-2
            var native = _pool_native_out(w, s, _ai(g, n, "ceil_mode", 0) != 0)
            for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
                # lane onnx-ops-5: pads that differ at the two ends are placed first, so the native pool may keep a
                # last window that starts in the end padding, which ONNX drops: _Low._pool_nd narrows it away. A
                # native output SHORTER than ONNX's cannot happen (ONNX's drop rule is the stricter one); it stays
                # refused should a shape ever reach it
                if native[i] < o[2 + i]:
                    out.append("ceil_mode=1 with a last window that starts in the end padding is not supported")
                    break
        return out^
    if op == "Pad":
        var mode = _as(g, n, "mode", "constant")
        if mode != "constant":
            out.append("mode=" + py_repr(mode) + " (only 'constant' is supported)")
        if _has_in(n, 1) and not _ints(c, g, n.inputs[1]).ok:
            out.append("the pads are computed from the model's inputs (static pads are supported)")
        return out^
    if op == "Trilu":
        var s = c.shape(_in(n, 0))
        if len(s) < 2:
            out.append("input " + fmt_tuple(s) + " needs rank 2 or more")
            return out^
        if _has_in(n, 1) and not _ints(c, g, n.inputs[1]).ok:
            out.append("k is computed from the model's inputs (a static k is supported)")
        return out^
    if op == "Dropout":
        out = _extra_outputs(g, a, n, "mask")
        if len(n.inputs) > 2 and n.inputs[2] != S_EMPTY:
            var tm = _ints(c, g, n.inputs[2])
            var on = not tm.ok
            for j in range(len(tm.v)):  # cpu-route: model graph lowered on the host (one flag)
                if tm.v[j] != 0:
                    on = True
            if on:
                out.append("training_mode is not false (only inference is supported)")
        return out^
    # lane onnx-ops-2 (tested after every older op's check)
    if op == "TopK":
        var s = c.shape(_in(n, 0))
        var kv = _ints(c, g, _in(n, 1))
        if len(s) == 0:
            out.append("TopK of a scalar is not supported")
            return out^
        var ax = _norm(_ai(g, n, "axis", -1), len(s))
        if not kv.ok or len(kv.v) != 1:
            out.append("K is computed from the model's inputs (a static K is supported)")
        elif kv.v[0] < 1 or kv.v[0] > s[ax]:
            out.append("K=" + String(kv.v[0]) + " (between 1 and " + String(s[ax]) + " is supported)")
        if len(n.outputs) > 1 and n.outputs[1] in a.consumers:
            out.append("the Indices output read by another node is not supported (a graph output is)")
        return out^
    if op == "Tile":
        var s = c.shape(_in(n, 0))
        var rv = _ints(c, g, _in(n, 1))
        if not rv.ok:
            out.append("the repeats are computed from the model's inputs (static repeats are supported)")
            return out^
        var wide = len(s)
        for j in range(len(rv.v)):  # cpu-route: model graph lowered on the host (one per axis)
            if rv.v[j] != 1:
                wide += 1
        if wide > MAX_RANK:
            out.append("repeats " + fmt_tuple(rv.v) + " on a rank-" + String(len(s)) + " input need rank "
                       + String(wide) + " (at most " + String(MAX_RANK) + " is supported)")
        return out^
    # lane onnx-ops-4 (tested after every older op's check)
    if op == "ScatterND":
        var red = _as(g, n, "reduction", "none")
        if red != "none" and red != "add" and red != "mul" and red != "min" and red != "max":
            out.append("reduction='" + red + "' ('none', 'add', 'mul', 'min' and 'max' are supported)")
        return out^
    # lane onnx-ops-5: NonMaxSuppression's readers are checked by autograd/import_padded.mojo (its refusals are
    # listed with the resolve's), so the node has no subset check of its own
    return out^


# ------------------------------------------------------------ the refusal pass --

@fieldwise_init
struct _Found(Copyable, Movable):
    var key: Int
    var name: String
    var has_op: Bool
    var op: String
    var why: String


def _check(g: OnnxGraph, c: RCtx, a: _An, rprobs: List[_RProblem], source: String,
           masked_reason: String) raises -> List[_Found]:
    """importers/_lower.py check: every problem, in graph order (a stable
    sort on the node position; value problems first)."""
    var order = Dict[Int, Int]()
    for k in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (graph nodes)
        order[g.nodes[k].name] = k
    var n_nodes = len(order)
    var input_names = Dict[Int, Bool]()
    for i in range(len(g.inputs)):  # cpu-route: model graph lowered on the host (graph inputs)
        input_names[g.inputs[i].name] = True
    var found = List[_Found]()
    var flagged = Dict[Int, Bool]()
    for i in range(len(rprobs)):  # cpu-route: model graph lowered on the host (shape problems)
        ref p = rprobs[i]
        var key: Int
        if p.op >= 0:
            key = order.get(p.name, n_nodes)
            flagged[p.name] = True
        else:
            key = -1 if (p.name in input_names or p.name not in a.outs) else n_nodes
        found.append(_Found(key, g.st.text(p.name), p.op >= 0, g.st.text(p.op) if p.op >= 0 else String(""),
                            p.reason))
    if len(a.inputs) == 0:
        found.append(_Found(-1, source, False, String(""), String("the model has no inputs")))
    for q in range(len(a.inputs)):  # cpu-route: model graph lowered on the host (graph inputs)
        ref v = g.inputs[a.inputs[q]]
        if v.dtype == DT_BF16:
            found.append(_Found(-1, g.st.text(v.name), False, String(""),
                                String("bfloat16 inputs are not supported (pass the input as float32)")))
        if len(v.dims) > MAX_RANK:
            found.append(_Found(-1, g.st.text(v.name), False, String(""),
                                "rank " + String(len(v.dims)) + " (at most " + String(MAX_RANK) + " is supported)"))
    for q in range(len(a.needed)):  # cpu-route: model graph lowered on the host (needed nodes)
        ref n = g.nodes[a.needed[q]]
        var k = order[n.name]
        if n.name in flagged:
            continue
        var op = g.st.text(n.op)
        var dom = g.st.text(n.domain)
        var nm = g.st.text(n.name)
        var default_dom = dom.byte_length() == 0 or dom == "ai.onnx"
        if not default_dom:
            found.append(_Found(k, nm, True, op, "operations of domain '" + dom + "' are not supported"))
            continue
        if not _in_table(op):
            if op == "NonZero":
                # lane onnx-ops-3 (only a node outside the table pays these compares); lane onnx-ops-4: ScatterND
                # is in the table now (the general op), so only NonZero is refused here
                var nz_why = String("a data-dependent output length (a captured program holds static shapes)")
                if masked_reason.byte_length() > 0:
                    nz_why += ": " + masked_reason
                found.append(_Found(k, nm, True, op, nz_why))
                continue
            if op == "NonMaxSuppression":
                # lane onnx-ops-4: reached only when IMPORT_NMS_PADDED is False
                found.append(_Found(k, nm, True, op, String("a data-dependent output length (a captured program "
                    + "holds static shapes); Session.non_max_suppression computes it in a fixed-shape form")))
                continue
            found.append(_Found(k, nm, True, op, String("no kernel; see mojolearn.importers.supported_ops()")))
            continue
        var missing = False
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node values)
            if n.inputs[j] != S_EMPTY and not c.has(n.inputs[j]):
                missing = True
        for j in range(len(n.outputs)):  # cpu-route: model graph lowered on the host (node values)
            if n.outputs[j] != S_EMPTY and not c.has(n.outputs[j]):
                missing = True
        if missing:
            continue  # an upstream problem is already listed
        var why = List[String]()
        for j in range(len(n.outputs)):  # cpu-route: model graph lowered on the host (node outputs)
            var o = n.outputs[j]
            if o != S_EMPTY and a.used(o):
                var os = c.shape(o)
                if len(os) > MAX_RANK:
                    why.append(_q(g, o) + " has rank " + String(len(os)) + " (at most " + String(MAX_RANK)
                               + " is supported)")
                elif _contains(os, 0):
                    why.append(_q(g, o) + " is empty")
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node inputs)
            var i = n.inputs[j]
            var t = g.init_of(i)
            if t < 0:
                continue
            if g.inits[t].numel() == 0 and i in a.want:
                why.append(_q(g, i) + " is an empty tensor")
        try:
            var more = _subset(g, c, a, n, op)
            for j in range(len(more)):  # cpu-route: model graph lowered on the host (one per problem)
                why.append(more[j])
        except e:
            var msg = String(e)
            if is_fatal(msg):
                raise Error(msg)
            why.append(msg)
        for j in range(len(why)):  # cpu-route: model graph lowered on the host (one per problem)
            found.append(_Found(k, nm, True, op, why[j]))
    # stable insertion sort on the key (Python's list.sort)
    for i in range(1, len(found)):  # cpu-route: model graph lowered on the host (one per problem)
        var j = i
        while j > 0 and found[j - 1].key > found[j].key:  # cpu-route: model graph lowered on the host (one per problem)
            var tmp = found[j - 1].copy()
            found[j - 1] = found[j].copy()
            found[j] = tmp^
            j -= 1
    return found^


# ------------------------------------------------------------ the lowering --

struct _Low[E: Exec & Movable & Deinitable](Movable):
    """One pass over the needed nodes, in order, through session `p`
    (importers/_lower.py _Lowerer: the same calls in the same order)."""
    var p: Pointer[OpsSession[Self.E], MutUntrackedOrigin]
    var g: OnnxPtr
    var c: RCtx
    var a: _An
    var addrs: List[Int]
    var h: Dict[Int, Int]        # value name -> session handle
    var ht: Dict[Int, Int]       # Gemm transB weight name -> its transposed upload
    var owned: List[Int]         # handles made with an upload (uploads and persisted constants)
    var owned_set: Dict[Int, Bool]
    var cur_const: Bool
    var int32_out: Dict[Int, Bool]
    # lane onnx-ops-5: per NonMaxSuppression output another node reads, its (R, 1) mask of selected rows (1.0 for a
    # selected row, 0.0 for padding), made by _nms
    var pmask: Dict[Int, Int]

    def __init__(out self, p: Pointer[OpsSession[Self.E], MutUntrackedOrigin], g: OnnxPtr,
                 var c: RCtx, var a: _An, var addrs: List[Int]):
        self.p = p
        self.g = g
        self.c = c^
        self.a = a^
        self.addrs = addrs^
        self.h = Dict[Int, Int]()
        self.ht = Dict[Int, Int]()
        self.owned = List[Int]()
        self.owned_set = Dict[Int, Bool]()
        self.cur_const = False
        self.int32_out = Dict[Int, Bool]()
        self.pmask = Dict[Int, Int]()

    # ---------------------------------------------------------- session calls
    def op(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32]) raises -> Int:
        return self.p[].op(code, hs, ints, fs)

    def op1(mut self, code: Int, x: Int) raises -> Int:
        return self.op(code, [x], List[Int](), List[Float32]())

    def op2(mut self, code: Int, x: Int, y: Int) raises -> Int:
        return self.op(code, [x, y], List[Int](), List[Float32]())

    def opk(mut self, code: Int, x: Int, ints: List[Int]) raises -> Int:
        return self.op(code, [x], ints, List[Float32]())

    def opf(mut self, code: Int, x: Int, f: Float64) raises -> Int:
        return self.op(code, [x], List[Int](), [Float32(f)])

    def shape_h(self, h: Int) raises -> List[Int]:
        """Session.shape."""
        return rn_dims(self.p[].shape_nd(h))

    def reshape(mut self, x: Int, dims: List[Int]) raises -> Int:
        """Session.reshape (no -1 in the dims)."""
        if len(dims) == 2:
            return self.opk(OPS_RESHAPE, x, [dims[0], dims[1]])
        return self.opk(OPS_RESHAPE_N, x, _cat1(0, dims))

    def full(mut self, dims: List[Int], v: Float64) raises -> Int:
        return self.op(OPS_FULL, List[Int](), dims, [Float32(v)])

    def scale(mut self, x: Int, f: Float64) raises -> Int:
        return self.opf(OPS_SCALE, x, f)

    def split(mut self, x: Int, sizes: List[Int], axis: Int) raises -> List[Int]:
        """Session.split by sizes: one narrow per piece, every piece made."""
        var out = List[Int]()
        for k in range(len(sizes)):  # driver-loop: over the pieces of one split
            var ints: List[Int] = [axis, k, 0]
            for j in range(len(sizes)):  # cpu-route: model graph lowered on the host (piece lengths)
                ints.append(sizes[j])
            out.append(self.opk(OPS_NARROW, x, ints))
        return out^

    def concat(mut self, hs: List[Int], axis: Int) raises -> Int:
        return self.op(OPS_CONCAT, hs, [axis], List[Float32]())

    def reduce(mut self, code: Int, x: Int, axes: List[Int]) raises -> Int:
        """Session.sum / mean / max with keepdims=True."""
        return self.opk(code, x, _cat1(1, axes))

    def pad(mut self, x: Int, counts: List[Int], v: Float64) raises -> Int:
        return self.op(OPS_PAD, [x], counts, [Float32(v)])

    def conv2d(mut self, x: Int, w: Int, b: Int, stride: Int, padding: Int, groups: Int) raises -> Int:
        var hs: List[Int] = [x, w]
        if b != _NO_HANDLE:
            hs.append(b)
        var conv_ints: List[Int] = [stride, padding, groups]
        return self.op(OPS_CONV2D, hs, conv_ints, List[Float32]())

    def where(mut self, cond: Int, x: Int, y: Int) raises -> Int:
        return self.op(OPS_WHERE, [cond, x, y], List[Int](), List[Float32]())

    def _upload_any(mut self, addr: Int, kind: Int, size: Int, dims: List[Int]) raises -> Int:
        """Session.tensor of a C-order array of `dims` at `addr` (cast on the executor)."""
        if len(dims) <= 2:
            var rows = 1
            var cols = 1
            if len(dims) == 2:
                rows = dims[0]
                cols = dims[1]
            elif len(dims) == 1:
                rows = dims[0]
            return self.p[].upload(CastIn(addr, kind, size, rows, cols, cols * size, size), False)
        var last = dims[len(dims) - 1]
        var src = CastIn(addr, kind, size, _numel(dims) // last, last, last * size, size)
        return self.p[].upload_nd(src, rn_shape(dims, "ops: tensor"), False)

    def _upload_f32_zeros(mut self, dims: List[Int]) raises -> Int:
        var buf = List[Float32](length=_numel(dims), fill=Float32(0))
        var h = self._upload_any(Int(buf.unsafe_ptr()), CAST_KIND_FLOAT, 4, dims)
        _ = buf^
        return h

    # ---------------------------------------------------------- values
    def own(mut self, h: Int) -> Int:
        self.owned.append(h)
        self.owned_set[h] = True
        return h

    def persist(mut self, h: Int) raises -> Int:
        """Constant h as an uploaded tensor: its words read back and uploaded
        unchanged (a byte copy at import), so the program reads it as a
        parameter instead of computing it at every run."""
        if h in self.owned_set:
            return h
        var dims = self.shape_h(h)
        var buf = List[Float32](length=_numel(dims), fill=Float32(0))
        self.p[].download(h, FP(unsafe_from_address=Int(buf.unsafe_ptr())))
        var nh = self._upload_any(Int(buf.unsafe_ptr()), CAST_KIND_FLOAT, 4, dims)
        _ = buf^
        return self.own(nh)

    def k(mut self, h: Int) raises -> Int:
        return self.persist(h)

    def is_const(self, name: Int) -> Bool:
        return name in self.a.const

    def kc(mut self, h: Int, name: Int) raises -> Int:
        """`L.k(h) if name in G.const and not L.cur_const else h`."""
        if self.is_const(name) and not self.cur_const:
            return self.k(h)
        return h

    def get(mut self, name: Int) raises -> Int:
        """The handle of value `name`; a constant read by a node that depends
        on the inputs is a parameter (persisted when it was computed)."""
        var got = self.h.get(name)
        var h: Int
        if got:
            h = got.value()
        else:
            h = self._upload_value(name)
            self.h[name] = h
        if not self.cur_const and name in self.a.const and h not in self.owned_set:
            h = self.persist(h)
            self.h[name] = h
        return h

    def _upload_value(mut self, name: Int) raises -> Int:
        var t = self.g[].init_of(name)
        if t >= 0:
            return self.upload(self.g[].inits[t].copy(), False)
        var v = _ints(self.c, self.g[], name)
        if v.ok:
            if len(self.a.pad.dyn) > 0 and self.a.pad.is_dyn(name):
                # lane onnx-ops-5: folded integers holding a NonMaxSuppression count, read as data
                return self._dyn_value(name, v.v)
            return self.upload_ints(v.v, self.c.shape(name))
        raise Error("the lowering reached value '" + self.g[].st.text(name) + "' before the node that computes it")

    def upload(mut self, t: TRec, transpose: Bool) raises -> Int:
        """Initializer t as a session tensor of its session shape, cast on the
        executor; transpose loads a 2-D (a, b) initializer as (b, a) through
        the weight import's layout code (a bfloat16 tensor goes that way too)."""
        var shape = _session_shape(t.dims)
        if t.buf < 0 or t.buf >= len(self.addrs):
            raise _fatal("tensor '" + self.g[].st.text(t.name) + "' names buffer " + String(t.buf))
        var base = self.addrs[t.buf] + t.off
        if t.dtype == DT_BF16 or transpose:
            var target: List[Int]
            if transpose:
                target = [t.dims[1], t.dims[0]]
            else:
                target = shape.copy()
            var h = self.own(self._upload_f32_zeros(target))
            var src = t.dims.copy()
            if len(src) == 0:
                src.append(1)
            var code: Int
            var size: Int
            if t.dtype == DT_F32:
                code = 11
                size = 4
            elif t.dtype == DT_F16:
                code = 23
                size = 2
            elif t.dtype == DT_F64:
                code = 12
                size = 8
            elif t.dtype == DT_BF16:
                code = 4096
                size = 2
            else:
                raise _fatal("tensor '" + self.g[].st.text(t.name) + "' is not a float tensor")
            var rec: List[Int] = [h, 0, _WI_LAYOUT_TRANSPOSE if transpose else _WI_LAYOUT_AS_IS, base, 0, code, size, len(src)]
            for j in range(len(src)):  # cpu-route: model graph lowered on the host (one per source axis)
                rec.append(src[j])
            rec.append(_WI_STRIDE_C)
            for _ in range(len(src)):  # cpu-route: model graph lowered on the host (stride words)
                rec.append(0)
            if len(rec) != wi_record_words(len(src)):
                raise _fatal("the weight import record holds " + String(len(rec)) + " words")
            var ws = wi_source(rec, 0, self.g[].st.text(t.name))
            var view = session_load_check(ws, rec[2], rn_dims(self.p[].shape_nd(h)))
            self.p[].load_into(h, view)
            return h
        # a view of the raw bytes, cast to float32 on the executor by the upload
        var kind: Int
        if t.dtype == DT_F32 or t.dtype == DT_F16 or t.dtype == DT_F64:
            kind = CAST_KIND_FLOAT
        elif t.dtype == DT_BOOL:
            kind = CAST_KIND_BOOL
        else:
            kind = CAST_KIND_SIGNED
        return self.own(self._upload_any(base, kind, itemsize(t.dtype), shape))

    def upload_ints(mut self, values: List[Int], shape: List[Int]) raises -> Int:
        """Folded description integers (a shape read as data) as a tensor."""
        var buf = values.copy()
        var h = self._upload_any(Int(buf.unsafe_ptr()), CAST_KIND_SIGNED, 8, _session_shape(shape))
        _ = buf^
        return self.own(h)

    def const_scalar(mut self, value: Float64) raises -> Int:
        """A (1, 1) constant of an attribute number (epsilon, a fill), as a parameter."""
        return self.persist(self.full([1, 1], value))

    def fit(mut self, h: Int, name: Int) raises -> Int:
        """h reshaped to value name's session shape when the call left it in
        another shape of the same size."""
        var want = _session_shape(self.c.shape(name))
        var have = self.shape_h(h)
        if _same(have, want):
            return h
        if _numel(have) != _numel(want):
            raise Error("the lowering made " + fmt_tuple(have) + " for '" + self.g[].st.text(name)
                        + "', the graph says " + fmt_tuple(want))
        return self.reshape(h, want)

    def rank(self, name: Int) raises -> Int:
        return len(self.c.shape(name))

    def x(mut self, n: GNode, k: Int) raises -> Int:
        return self.get(_in(n, k))

    # ---------------------------------------------------------- the pass
    def run(mut self, mut inputs: List[Int], mut outputs: List[Int]) raises:
        for q in range(len(self.a.inputs)):  # driver-loop: over graph inputs
            var name = self.g[].inputs[self.a.inputs[q]].name
            var shp = _session_shape(self.c.shape(name))
            var h: Int
            if name in self.a.index_inputs:
                # an ids placeholder (id 0 is in range of every table); capture names it an
                # ids input, and it is freed after the capture with the other unread uploads
                var z = List[Int32](length=_numel(shp), fill=Int32(0))
                var rows = shp[0]
                var cols = shp[1]
                if len(shp) > 2:
                    cols = shp[len(shp) - 1]
                    rows = _numel(shp) // cols
                var src = CastIn(Int(z.unsafe_ptr()), CAST_KIND_SIGNED, 4, rows, cols, cols * 4, 4)
                var d = shp.copy()
                if len(shp) == 2:
                    d = [src.rows, src.cols]
                h = self.own(self.p[].upload_ids(src, rn_shape(d, "ops: ids")))
                _ = z^
            else:
                h = self.full(shp, 0.0)  # a placeholder; capture names it an input
            self.h[name] = h
            inputs.append(h)
        for q in range(len(self.a.needed)):  # driver-loop: over graph nodes
            var slot = self.a.needed[q]
            var all_c = True
            for j in range(len(self.g[].nodes[slot].inputs)):  # cpu-route: model graph lowered on the host (node inputs)
                var i = self.g[].nodes[slot].inputs[j]
                if i != S_EMPTY and i not in self.a.const:
                    all_c = False
            self.cur_const = all_c
            var outs = self.lower(slot)
            ref n = self.g[].nodes[slot]
            var m = len(outs) if len(outs) < len(n.outputs) else len(n.outputs)
            for j in range(m):  # cpu-route: model graph lowered on the host (node outputs)
                if n.outputs[j] != S_EMPTY and outs[j] != _NO_HANDLE:
                    self.h[n.outputs[j]] = outs[j]
        self.cur_const = False
        var padded_outs = len(self.a.pad.axis) > 0
        for i in range(len(self.g[].outputs)):  # driver-loop: over graph outputs
            var oname = self.g[].outputs[i].name
            var oh = self.get(oname)
            if padded_outs and self.a.pad.padded(oname):
                # lane onnx-ops-5: rows past a NonMaxSuppression count replaced (autograd/import_padded.mojo)
                oh = self._pad_out(oname, oh)
            outputs.append(oh)

    def lower(mut self, slot: Int) raises -> List[Int]:
        """The session calls of node `slot` (importers/_lower.py _l_*):
        one handle per output, _NO_HANDLE for an output it leaves unset."""
        var n = self.g[].nodes[slot].copy()
        var op = self.g[].st.text(n.op)
        var res = List[Int]()
        var rest = len(n.outputs) - 1
        var uc = _unary_code(op)
        if uc != 0:
            res.append(self.op1(uc, self.x(n, 0)))
            return res^
        if op == "Not":
            res.append(self.opk(OPS_LOGICAL, self.x(n, 0), [0]))
            return res^
        if _is_binary(op):
            var ha = self.x(n, 0)
            var hb = self.x(n, 1)
            if op == "Add":
                res.append(self.op2(OPS_ADD, ha, hb))
            elif op == "Sub":
                res.append(self.op2(OPS_SUB, ha, hb))
            elif op == "Mul":
                res.append(self.op2(OPS_MUL, ha, hb))
            elif op == "Div":
                res.append(self.op2(OPS_DIV, ha, hb))
            elif op == "And" or op == "Or":
                res.append(self.op(OPS_LOGICAL, [ha, hb], [1 if op == "And" else 2], List[Float32]()))
            else:
                var kind = 0
                if op == "Greater":
                    kind = 1
                elif op == "Less":
                    kind = 2
                elif op == "GreaterOrEqual":
                    kind = 3
                elif op == "LessOrEqual":
                    kind = 4
                res.append(self.op(OPS_COMPARE, [ha, hb], [kind], List[Float32]()))
            return res^
        if _is_reduce(op):
            res.append(self._reduce(n, op))
            return res^
        if op == "Reshape" or op == "Flatten" or op == "Squeeze" or op == "Unsqueeze":
            # the resolved shape, row-major
            res.append(self.fit(self.x(n, 0), n.outputs[0]))
            return res^
        if op == "Shape" or op == "Size":
            # every output is folded at import
            for _ in range(len(n.outputs)):  # cpu-route: model graph lowered on the host (node outputs)
                res.append(_NO_HANDLE)
            return res^
        if op == "Identity" or op == "Dropout" or op == "Cast" or op == "CastLike":
            # lane w526: CastLike lowers as the Cast to its resolved output type (input 1 gives only that type)
            var cast_src = self.c.dtype(_in(n, 0))
            var cast_to = self.c.dtype(n.outputs[0])
            if ((op == "Cast" or op == "CastLike") and not _is_float(cast_to)
                    and (_is_float(cast_src) or (cast_to == DT_BOOL and cast_src != DT_BOOL))):
                # lane onnx-ops-5: floating-point values to an integer or bool type (an integer stays float values);
                # lane w526: integer values to bool as well (x != 0)
                res.append(self._cast_from_float(n))
                return res^
            res.append(self.x(n, 0))
            for _ in range(rest):  # cpu-route: model graph lowered on the host (node outputs)
                res.append(_NO_HANDLE)
            return res^
        if op == "Neg":
            res.append(self.scale(self.x(n, 0), -1.0))
            return res^
        if op == "LeakyRelu":
            res.append(self.opf(OPS_LEAKY_RELU, self.x(n, 0), _af(self.g[], n, "alpha", 0.01)))
            return res^
        if op == "Elu":
            res.append(self.opf(OPS_ELU, self.x(n, 0), _af(self.g[], n, "alpha", 1.0)))
            return res^
        if op == "HardSigmoid":
            var hx = self.x(n, 0)
            var al = _af(self.g[], n, "alpha", 0.2)
            var be = _af(self.g[], n, "beta", 0.5)
            res.append(self.op(OPS_HARD_SIGMOID, [hx], List[Int](), [Float32(al), Float32(be)]))
            return res^
        if op == "Gelu":
            var hx = self.x(n, 0)
            var ap = _as(self.g[], n, "approximate", "none")
            if ap != "none" and ap != "tanh":
                raise Error("approximate must be 'none' or 'tanh'")
            res.append(self.opk(OPS_GELU, hx, [0 if ap == "none" else 1]))
            return res^
        if op == "Pow":
            var e = _ints(self.c, self.g[], _in(n, 1))
            if e.ok and len(e.v) == 1 and self.rank(n.inputs[1]) <= self.rank(n.inputs[0]):
                # an integer exponent is description: the number goes in the call
                res.append(self.opf(OPS_POW, self.x(n, 0), Float64(e.v[0])))
            else:
                var hx = self.x(n, 0)
                var he = self.x(n, 1)
                res.append(self.op2(OPS_POW, hx, he))
            return res^
        if op == "Max" or op == "Min":
            var code = OPS_MAXIMUM if op == "Max" else OPS_MINIMUM
            var ins = List[Int]()
            for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
                if n.inputs[j] != S_EMPTY:
                    ins.append(n.inputs[j])
            var h = self.get(ins[0])
            for j in range(1, len(ins)):  # driver-loop: over the operands of one node
                var hj = self.get(ins[j])
                h = self.op2(code, h, hj)
            res.append(self.fit(h, n.outputs[0]))
            return res^
        if op == "Where":
            var hc = self.x(n, 0)
            var ha = self.x(n, 1)
            var hb = self.x(n, 2)
            res.append(self.where(hc, ha, hb))
            return res^
        if op == "Clip":
            var h = self.x(n, 0)
            if _has_in(n, 1):
                var lo = self.x(n, 1)
                h = self.op2(OPS_MAXIMUM, h, lo)
            if _has_in(n, 2):
                var hi = self.x(n, 2)
                h = self.op2(OPS_MINIMUM, h, hi)
            res.append(self.fit(h, n.outputs[0]))
            return res^
        if op == "MatMul":
            var a_ = _in(n, 0)
            var b_ = _in(n, 1)
            var ha = self.get(a_)
            var hb = self.get(b_)
            if self.rank(b_) == 1:
                # a [k] right operand is a (k, 1) column (its session row is (1, k))
                var col = self.reshape(hb, [self.c.shape(b_)[0], 1])
                hb = self.kc(col, b_)
            res.append(self.fit(self.op2(OPS_MATMUL, ha, hb), n.outputs[0]))
            return res^
        if op == "Gemm":
            res.append(self._gemm(n))
            return res^
        if op == "Softmax" or op == "LogSoftmax":
            var xn = _in(n, 0)
            var r = self.rank(xn)
            var ax = _sax(_ai(self.g[], n, "axis", -1), r)
            var srank = len(_session_shape(self.c.shape(xn)))
            var hx = self.get(xn)
            if ax == srank - 1:
                res.append(self.op1(OPS_SOFTMAX if op == "Softmax" else OPS_LOG_SOFTMAX, hx))
            else:
                res.append(self.opk(OPS_SOFTMAX_N if op == "Softmax" else OPS_LOG_SOFTMAX_N, hx, [ax]))
            return res^
        if op == "LayerNormalization":
            var xn = _in(n, 0)
            var xs = self.c.shape(xn)
            var d = xs[len(xs) - 1]
            var w = self._row_param(_in(n, 1), d)
            var b: Int
            if _has_in(n, 2):
                b = self._row_param(n.inputs[2], d)
            else:
                b = self.persist(self.full([1, d], 0.0))
            var hx = self.get(xn)
            var eps = _af(self.g[], n, "epsilon", 1e-5)
            if not eps > 0:
                raise Error("eps must be positive")
            res.append(self.op(OPS_LAYER_NORM, [hx, w, b], List[Int](), [Float32(eps)]))
            for _ in range(rest):  # cpu-route: model graph lowered on the host (node outputs)
                res.append(_NO_HANDLE)
            return res^
        if op == "RMSNormalization":
            var xn = _in(n, 0)
            var sh = _session_shape(self.c.shape(xn))
            var hx = self.get(xn)
            var sq = self.op2(OPS_MUL, hx, hx)
            var ms = self.reduce(OPS_MEAN_N, sq, [len(sh) - 1])  # a mean on the executor through the session
            var ep = self.const_scalar(_af(self.g[], n, "epsilon", 1e-5))
            var den = self.op1(OPS_SQRT, self.op2(OPS_ADD, ms, ep))
            var q_ = self.op2(OPS_DIV, hx, den)
            var w = self._row_param(_in(n, 1), sh[len(sh) - 1])
            res.append(self.op2(OPS_MUL, q_, w))
            for _ in range(rest):  # cpu-route: model graph lowered on the host (node outputs)
                res.append(_NO_HANDLE)
            return res^
        if op == "BatchNormalization":
            var sh = self.c.shape(_in(n, 0))
            var ch = sh[1]
            var r = len(sh)
            var sc = self.x(n, 1)
            var bias = self.x(n, 2)
            var mean = self.x(n, 3)
            var var_ = self.x(n, 4)
            # the prologue: scale / sqrt(var + eps) and bias - mean * that, once at import
            var ep = self.const_scalar(_af(self.g[], n, "epsilon", 1e-5))
            var fs = self.op2(OPS_DIV, sc, self.op1(OPS_SQRT, self.op2(OPS_ADD, var_, ep)))
            var ft = self.op2(OPS_SUB, bias, self.op2(OPS_MUL, mean, fs))
            fs = self.k(self._channel_param(fs, ch, r))
            ft = self.k(self._channel_param(ft, ch, r))
            var hx = self.x(n, 0)
            res.append(self.op2(OPS_ADD, self.op2(OPS_MUL, hx, fs), ft))
            for _ in range(rest):  # cpu-route: model graph lowered on the host (node outputs)
                res.append(_NO_HANDLE)
            return res^
        if op == "InstanceNormalization":
            var sh = self.c.shape(_in(n, 0))
            var ch = sh[1]
            var r = len(sh)
            var y = self._normalize_last(self.x(n, 0), _range(2, r), _af(self.g[], n, "epsilon", 1e-5))
            y = self.op2(OPS_MUL, y, self._const_channel(_in(n, 1), ch, r))
            res.append(self.op2(OPS_ADD, y, self._const_channel(_in(n, 2), ch, r)))
            return res^
        if op == "GroupNormalization":
            var sh = self.c.shape(_in(n, 0))
            var nb = sh[0]
            var ch = sh[1]
            var r = len(sh)
            var gr = _ai(self.g[], n, "num_groups", 0)
            var xr = self.reshape(self.x(n, 0), [nb, gr, _numel(sh) // (nb * gr)])
            var y = self._normalize_last(xr, [2], _af(self.g[], n, "epsilon", 1e-5))
            var per_group = _numel(self.c.shape(_in(n, 1))) == gr and gr != ch
            if per_group:
                y = self.op2(OPS_MUL, y, self._const_channel(_in(n, 1), gr, 3))
                y = self.op2(OPS_ADD, y, self._const_channel(_in(n, 2), gr, 3))
                res.append(self.reshape(y, sh))
                return res^
            y = self.reshape(y, sh)
            y = self.op2(OPS_MUL, y, self._const_channel(_in(n, 1), ch, r))
            res.append(self.op2(OPS_ADD, y, self._const_channel(_in(n, 2), ch, r)))
            return res^
        if op == "Transpose":
            var xn = _in(n, 0)
            var r = self.rank(xn)
            if r < 2:
                res.append(self.get(xn))
                return res^
            var perm = List[Int]()
            var given = List[Int]()
            if _ail(self.g[], n, "perm", given):
                for j in range(len(given)):  # cpu-route: model graph lowered on the host (one per axis)
                    perm.append(_norm(given[j], r))
            else:
                var j = r - 1
                while j >= 0:  # cpu-route: model graph lowered on the host (one per axis)
                    perm.append(j)
                    j -= 1
            if _same(perm, _range(0, r)):
                res.append(self.get(xn))
                return res^
            res.append(self.opk(OPS_PERMUTE, self.get(xn), _cat1(0, perm)))
            return res^
        if op == "Expand":
            var h = self.x(n, 0)
            var want = _session_shape(self.c.shape(n.outputs[0]))
            if _same(self.shape_h(h), want):
                res.append(h)
            else:
                res.append(self.opk(OPS_EXPAND, h, want))
            return res^
        if op == "Concat":
            var ins = List[Int]()
            for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
                if n.inputs[j] != S_EMPTY:
                    ins.append(n.inputs[j])
            if len(ins) == 1:
                res.append(self.get(ins[0]))
                return res^
            var r = self.rank(ins[0])
            var hs = List[Int]()
            for j in range(len(ins)):  # driver-loop: over the operands of one node
                hs.append(self.get(ins[j]))
            res.append(self.concat(hs, _sax(_ai(self.g[], n, "axis", 0), r)))
            return res^
        if op == "Split":
            var xn = _in(n, 0)
            var sh = self.c.shape(xn)
            var r = len(sh)
            var ax = _norm(_ai(self.g[], n, "axis", 0), r)
            var sizes = List[Int]()
            for j in range(len(n.outputs)):  # cpu-route: model graph lowered on the host (one per piece)
                sizes.append(self.c.shape(n.outputs[j])[ax])
            if len(sizes) == 1:
                res.append(self.get(xn))
                return res^
            var hx = self.get(xn)
            return self.split(hx, sizes, _sax(ax, r))
        if op == "Slice":
            var sh = self.c.shape(_in(n, 0))
            var r = len(sh)
            var starts = _ints(self.c, self.g[], _in(n, 1))
            var ends = _ints(self.c, self.g[], _in(n, 2))
            if not starts.ok or not ends.ok:
                raise _fatal("the starts or ends of " + self.g[].st.text(n.name) + " are not static")
            var axes: List[Int]
            if _has_in(n, 3):
                var av = _ints(self.c, self.g[], n.inputs[3])
                if not av.ok:
                    raise _fatal("the axes of " + self.g[].st.text(n.name) + " are not static")
                axes = av.v.copy()
            else:
                axes = _range(0, len(starts.v))
            var steps = List[Int]()
            if _has_in(n, 4):
                # lane onnx-ops-2: steps other than 1 (negative included)
                var sv = _ints(self.c, self.g[], n.inputs[4])
                if not sv.ok:
                    raise _fatal("the steps of " + self.g[].st.text(n.name) + " are not static")
                steps = sv.v.copy()
            var h = self.x(n, 0)
            var m = min(len(starts.v), min(len(ends.v), len(axes)))
            for j in range(m):  # driver-loop: over the sliced axes of one node
                var a_ = _norm(axes[j], r)
                var ln = 0
                var step = steps[j] if j < len(steps) else 1
                var b = _slice_range(starts.v[j], ends.v[j], step, sh[a_], ln)
                if step == 1:
                    h = self._narrow(h, b, ln, sh[a_], _sax(a_, r))
                    sh[a_] = ln
                else:
                    # positions b, b + step, ... (a description of positions) as an index tensor, one gather
                    # along the axis on the executor, then the value's own shape again
                    var pos = List[Int](capacity=ln)
                    for i in range(ln):  # cpu-route: model graph lowered on the host (the kept positions of one axis)
                        pos.append(b + i * step)
                    var hi = self.upload_ints(pos, [ln])
                    h = self.op(OPS_INDEX, [h, hi], [_sax(a_, r)], List[Float32]())
                    sh[a_] = ln
                    h = self.reshape(h, _session_shape(sh))
            res.append(self.fit(h, n.outputs[0]))
            return res^
        if op == "Gather":
            res.append(self._gather(n))
            return res^
        if op == "CumSum":
            var xn = _in(n, 0)
            var r = self.rank(xn)
            var axis = _ints(self.c, self.g[], _in(n, 1))
            if not axis.ok or len(axis.v) != 1:
                raise _fatal("the axis of " + self.g[].st.text(n.name) + " is not static")
            var ints: List[Int] = [_sax(axis.v[0], r), _ai(self.g[], n, "exclusive", 0),
                                   _ai(self.g[], n, "reverse", 0)]
            res.append(self.fit(self.opk(OPS_CUMSUM, self.x(n, 0), ints), n.outputs[0]))  # the blocked scan on the executor
            return res^
        if op == "GatherND":
            res.append(self._gather_nd(n))
            return res^
        if op == "ArgMax":
            var xn = _in(n, 0)
            var o = n.outputs[0]
            # positions a later node reads stay float values; a returned output is int32 words
            var as_int = o in self.a.outs and o not in self.a.consumers
            if as_int:
                self.int32_out[o] = True
            var hx = self.get(xn)
            var ax = _sax(_ai(self.g[], n, "axis", 0), self.rank(xn))
            var y = self.opk(OPS_ARGMAX, hx, [ax, 1, 0 if as_int else 1])  # argmax on the executor through the session
            res.append(self.fit(y, o))
            return res^
        if op == "GlobalAveragePool" or op == "GlobalMaxPool":
            var r = self.rank(_in(n, 0))
            var hx = self.x(n, 0)
            res.append(self.reduce(OPS_MEAN_N if op == "GlobalAveragePool" else OPS_MAX, hx, _range(2, r)))
            return res^
        if op == "Conv":
            res.append(self._conv(n))
            return res^
        if op == "MaxPool" or op == "AveragePool":
            res.append(self._pool(n, op))
            for _ in range(rest):  # cpu-route: model graph lowered on the host (node outputs)
                res.append(_NO_HANDLE)
            return res^
        if op == "Pad":
            res.append(self._pad(n))
            return res^
        if op == "Trilu":
            res.append(self._trilu(n))
            return res^
        if op == "ConstantOfShape":
            var want = _session_shape(self.c.shape(n.outputs[0]))
            var vk = _last_attr(self.g[].st, n.attrs, "value")
            if vk < 0:
                res.append(self.full(want, 0.0))
                return res^
            if n.attrs[vk].kind != AK_TENSOR:
                raise _fatal("attribute 'value' of " + self.g[].st.text(n.name) + " is not a tensor")
            var ht = self.upload(n.attrs[vk].tensors[0].copy(), False)
            res.append(self.opk(OPS_EXPAND, ht, want))
            return res^
        if op == "Constant":
            var vk = _last_attr(self.g[].st, n.attrs, "value")
            if vk < 0 or n.attrs[vk].kind != AK_TENSOR:
                raise _fatal("Constant " + self.g[].st.text(n.name) + " has no tensor 'value'")
            res.append(self.upload(n.attrs[vk].tensors[0].copy(), False))
            return res^
        # lane onnx-ops-2: the ops below are tested after every older op's branch
        if op == "ConvTranspose":
            res.append(self._conv_t(n))
            return res^
        if op == "TopK":
            # the positions of the K largest (smallest) values along the axis in rank order, ties to the lowest
            # position (the sorted order also serves sorted=0), then the values one gather along the axis
            var xn = _in(n, 0)
            var r = self.rank(xn)
            var ax = _sax(_ai(self.g[], n, "axis", -1), r)
            var kv = _ints(self.c, self.g[], _in(n, 1))
            if not kv.ok or len(kv.v) != 1:
                raise _fatal("K of " + self.g[].st.text(n.name) + " is not static")
            var largest = 1 if _ai(self.g[], n, "largest", 1) != 0 else 0
            var hx = self.get(xn)
            var idx = self.opk(OPS_TOPK_INDICES, hx, [kv.v[0], ax, largest])
            res.append(self.fit(self.op(OPS_GATHER_AXIS, [hx, idx], [ax], List[Float32]()), n.outputs[0]))
            if len(n.outputs) > 1 and n.outputs[1] != S_EMPTY:
                # a returned Indices output is int32 words (the subset check refuses another node reading it)
                self.int32_out[n.outputs[1]] = True
                res.append(self.fit(idx, n.outputs[1]))
            return res^
        if op == "Tile":
            # x[i mod d] along every axis: x viewed with a length-1 axis before each repeated axis, broadcast to
            # (repeats, size) there, then read as (repeats * size), repeat-major
            var xn = _in(n, 0)
            var sh = self.c.shape(xn)
            var rv = _ints(self.c, self.g[], _in(n, 1))
            if not rv.ok or len(rv.v) != len(sh):
                raise _fatal("the repeats of " + self.g[].st.text(n.name) + " are not static")
            var mid = List[Int]()
            var big = List[Int]()
            for j in range(len(sh)):  # cpu-route: model graph lowered on the host (one per axis)
                if rv.v[j] != 1:
                    mid.append(1)
                    big.append(rv.v[j])
                mid.append(sh[j])
                big.append(sh[j])
            var h = self.x(n, 0)
            if len(mid) == len(sh):
                res.append(h)
                return res^
            h = self.reshape(h, _session_shape(mid))
            h = self.opk(OPS_EXPAND, h, _session_shape(big))
            res.append(self.fit(h, n.outputs[0]))
            return res^
        # lane onnx-ops-3: the ops below are tested after every older op's branch
        if op == "IsNaN":
            # x != x is true exactly at a NaN (IEEE comparison, the same on every executor)
            var hx = self.x(n, 0)
            res.append(self.op(OPS_COMPARE, [hx, hx], [5], List[Float32]()))
            return res^
        if op == "Range":
            # a float Range (an integer one is folded at resolve): output[i] = start + i * delta (ONNX), the
            # positions 0 .. count - 1 a description uploaded as words, then one multiply and one add on the
            # executor, each rounded to float32
            var fb = range_float_bounds(self.c, self.g[], n)
            if not fb.ok:
                raise _fatal("the bounds of " + self.g[].st.text(n.name) + " are not static")
            var cnt = fb.count
            var iota = self.upload_ints(_range(0, cnt), [cnt])
            var y = self.op2(OPS_MUL, iota, self.const_scalar(fb.delta))
            y = self.op2(OPS_ADD, y, self.const_scalar(fb.start))
            res.append(self.fit(y, n.outputs[0]))
            return res^
        if op == "Resize" or op == "Upsample":
            res.append(self._resize(n))
            return res^
        if op == "Einsum":
            res.append(self._einsum(n))
            return res^
        if op == "Bernoulli":
            # probabilities statically all zeros or all ones (the resolve refuses any other): that constant
            var bv = bernoulli_constant(self.c, self.g[], n)
            if bv < 0:
                if n.outputs[0] in self.c.bern_sampled:
                    # lane onnx-ops-5: a seeded Bernoulli, a draw from the counter-based stream
                    res.append(self._bernoulli_sampled(n))
                    return res^
                raise _fatal("the probabilities of " + self.g[].st.text(n.name) + " are not constant")
            res.append(self.full(_session_shape(self.c.shape(n.outputs[0])), Float64(bv)))
            return res^
        # lane onnx-ops-4: the ops below are tested after every older op's branch
        if op == "ScatterND":
            res.append(self._scatter_nd(n))
            return res^
        if op == "NonMaxSuppression":
            res.append(self._nms(n))
            return res^
        # lane w527: tested after every older op's branch
        if op == "GatherElements":
            res.append(self._gather_elements(n))
            return res^
        raise Error("no lowering for " + op)

    # ---------------------------------------------------------- op helpers
    def _row_param(mut self, name: Int, d: Int) raises -> Int:
        """A per-feature constant as a (1, d) row."""
        var h = self.get(name)
        if not _same(self.shape_h(h), [1, d]):
            h = self.reshape(h, [1, d])
            h = self.kc(h, name)
        return h

    def _channel_param(mut self, h: Int, ch: Int, rank: Int) raises -> Int:
        """A per-channel constant h as (1, c, 1, ...) for a rank-`rank` input."""
        var want: List[Int] = [1, ch]
        for _ in range(rank - 2):  # cpu-route: model graph lowered on the host (one per axis)
            want.append(1)
        if not _same(self.shape_h(h), want):
            return self.reshape(h, want)
        return h

    def _const_channel(mut self, name: Int, ch: Int, rank: Int) raises -> Int:
        var h = self._channel_param(self.get(name), ch, rank)
        return self.kc(h, name)

    def _normalize_last(mut self, h: Int, axes: List[Int], eps: Float64) raises -> Int:
        """(h - mean) / sqrt(var + eps) over `axes` (session axes), the
        statistics kept with length-1 axes."""
        var m = self.reduce(OPS_MEAN_N, h, axes)  # a mean on the executor through the session
        var d = self.op2(OPS_SUB, h, m)
        var v = self.reduce(OPS_MEAN_N, self.op2(OPS_MUL, d, d), axes)  # a mean on the executor through the session
        var ep = self.const_scalar(eps)
        return self.op2(OPS_DIV, d, self.op1(OPS_SQRT, self.op2(OPS_ADD, v, ep)))

    def _narrow(mut self, h: Int, start: Int, length: Int, dim: Int, axis: Int) raises -> Int:
        """Positions start .. start + length of session axis `axis` (a view)."""
        if start == 0 and length == dim:
            return h
        var sizes = List[Int]()
        if start != 0:
            sizes.append(start)
        if length != 0:
            sizes.append(length)
        if dim - start - length != 0:
            sizes.append(dim - start - length)
        var pieces = self.split(h, sizes, axis)
        return pieces[1 if start != 0 else 0]

    def _gather_nd(mut self, n: GNode) raises -> Int:
        """GatherND (batch_dims 0): the indices' last axis split into its k
        components (views), one session index over the data's first k axes.
        The pieces keep a trailing axis of 1, so the result holds the
        output's words with an extra axis of 1; fit gives the graph shape."""
        var dn = _in(n, 0)
        var r = self.rank(dn)
        var si = self.c.shape(_in(n, 1))
        var k = si[len(si) - 1]
        var hx = self.x(n, 0)
        var hi = self.x(n, 1)
        if self.a.pad.padded(n.inputs[1]):
            # lane onnx-ops-5: index rows past a NonMaxSuppression count name position 0 (always valid)
            hi = self._pad_zero(n.inputs[1], hi)
        var last = len(_session_shape(si)) - 1
        var hs: List[Int] = [hx]
        if k == 1:
            hs.append(hi)
        else:
            var ones = List[Int]()
            for _ in range(k):  # cpu-route: model graph lowered on the host (index components)
                ones.append(1)
            var pieces = self.split(hi, ones, last)
            for j in range(k):  # cpu-route: model graph lowered on the host (index components)
                hs.append(pieces[j])
        var axes = List[Int]()
        for j in range(k):  # cpu-route: model graph lowered on the host (indexed axes)
            axes.append(_sax(j, r))
        var y = self.op(OPS_INDEX, hs, axes, List[Float32]())  # flat ids and one gather on the executor
        return self.fit(y, n.outputs[0])

    def _gather_elements(mut self, n: GNode) raises -> Int:
        """GatherElements (lane w527, 2026-12-20): output position p reads the data at p with its `axis` coordinate
        replaced by indices[p]. One session index over every axis of the data (OPS_INDEX: GatherND's flat ids, one
        launch per index tensor, then the embedding's gather; the same bodies on the device and the host column):
        the indices on `axis`, and on every other axis j the positions 0 .. si[j] - 1 laid along axis j (a
        description uploaded once at import as a parameter and broadcast by strides, never expanded). A negative
        index counts from the end; one outside its axis is refused (constant indices by the resolve, computed ones by
        the gather when the program runs). With every input constant the node runs once at import (`cur_const`) and
        the program reads its result as a parameter; integer data and indices are folded by the resolve and need no
        node at all."""
        var dn = _in(n, 0)
        var ids = _in(n, 1)
        var r = self.rank(dn)
        var ax = _norm(_ai(self.g[], n, "axis", 0), r)
        var si = self.c.shape(ids)
        var hx = self.get(dn)
        var hi = self.get(ids)
        if self.a.pad.padded(ids):
            # index rows past a NonMaxSuppression count name position 0, always valid (autograd/import_padded.mojo)
            hi = self._pad_zero(ids, hi)
        var hs: List[Int] = [hx]
        var axes = List[Int]()
        for j in range(r):  # driver-loop: over the axes of one node
            if j == ax:
                hs.append(hi)
            else:
                var along = List[Int](length=r, fill=1)
                along[j] = si[j]
                hs.append(self.upload_ints(_range(0, si[j]), along))
            axes.append(_sax(j, r))
        var y = self.op(OPS_INDEX, hs, axes, List[Float32]())  # flat ids and one gather on the executor
        return self.fit(y, n.outputs[0])

    def _reduce(mut self, n: GNode, op: String) raises -> Int:
        var xn = _in(n, 0)
        var r = self.rank(xn)
        var axes = List[Int]()
        var have = False
        if len(n.inputs) > 1 and n.inputs[1] != S_EMPTY:
            var v = _ints(self.c, self.g[], n.inputs[1])
            if not v.ok:
                raise _fatal("the axes of " + self.g[].st.text(n.name) + " are not static")
            axes = v.v.copy()
            have = True
        else:
            have = _ail(self.g[], n, "axes", axes)
        var none = False
        if not have or len(axes) == 0:
            if _ai(self.g[], n, "noop_with_empty_axes", 0) != 0:
                none = True
            else:
                axes = _range(0, r)
        if r == 0:
            none = True
        var h = self.x(n, 0)
        if none:
            return self.fit(h, n.outputs[0])
        var sx = List[Int]()
        for j in range(len(axes)):  # cpu-route: model graph lowered on the host (one per axis)
            sx.append(_sax(axes[j], r))
        var y: Int
        if op == "ReduceSum":
            y = self.reduce(OPS_SUM_N, h, sx)  # a sum on the executor through the session
        elif op == "ReduceMean":
            y = self.reduce(OPS_MEAN_N, h, sx)  # a mean on the executor through the session
        elif (op == "ReduceMax" or op == "ReduceMin") and self.c.dtype(xn) == DT_BOOL:
            # a boolean reduction (torch's any / all): the session's any / all,
            # 0 or 1 words, order-free
            y = self.opk(OPS_ANY_ALL, h, _cat1(0 if op == "ReduceMax" else 1, _cat1(1, sx)))
        elif op == "ReduceMax":
            y = self.reduce(OPS_MAX, h, sx)
        elif op == "ReduceMin":
            y = self.scale(self.reduce(OPS_MAX, self.scale(h, -1.0), sx), -1.0)
        else:  # ReduceL2
            y = self.op1(OPS_SQRT, self.reduce(OPS_SUM_N, self.op2(OPS_MUL, h, h), sx))  # a sum on the executor
        return self.fit(y, n.outputs[0])

    def _gemm(mut self, n: GNode) raises -> Int:
        var a_ = _in(n, 0)
        var b_ = _in(n, 1)
        var c_ = n.inputs[2] if len(n.inputs) > 2 else S_EMPTY
        var alpha = _af(self.g[], n, "alpha", 1.0)
        var beta = _af(self.g[], n, "beta", 1.0)
        var ha = self.get(a_)
        if _ai(self.g[], n, "transA", 0) != 0:
            ha = self.op1(OPS_TRANSPOSE, ha)
        var b_const = self.is_const(b_) and not self.cur_const
        var hb: Int
        if _ai(self.g[], n, "transB", 0) != 0:
            var t = self.g[].init_of(b_)
            if t >= 0 and len(self.g[].inits[t].dims) == 2 and _is_float(self.g[].inits[t].dtype):
                # torch's [out, in] linear weight, transposed once on the executor by the weight import
                var got = self.ht.get(b_)
                if got:
                    hb = got.value()
                else:
                    hb = self.upload(self.g[].inits[t].copy(), True)
                    self.ht[b_] = hb
            else:
                hb = self.op1(OPS_TRANSPOSE, self.get(b_))
                if b_const:
                    hb = self.k(hb)
        else:
            hb = self.get(b_)
        if alpha != 1.0:
            if b_const:
                hb = self.k(self.scale(hb, alpha))
            else:
                ha = self.scale(ha, alpha)
        var hc = _NO_HANDLE
        if c_ != S_EMPTY:
            hc = self.get(c_)
            if beta != 1.0:
                hc = self.scale(hc, beta)
                hc = self.kc(hc, c_)
        var nn = self.c.shape(n.outputs[0])[1]
        if hc != _NO_HANDLE:
            var cs = self.c.shape(c_)
            if _numel(cs) == nn and len(cs) <= 2 and (len(cs) < 2 or cs[0] == 1):
                if not _same(self.shape_h(hc), [1, nn]):
                    hc = self.reshape(hc, [1, nn])
                    hc = self.kc(hc, c_)
                return self.op(OPS_LINEAR, [ha, hb, hc], [0], List[Float32]())
        var y = self.op2(OPS_MATMUL, ha, hb)
        if hc != _NO_HANDLE:
            y = self.op2(OPS_ADD, y, hc)
        return y

    def _gather(mut self, n: GNode) raises -> Int:
        var xn = _in(n, 0)
        var ids = _in(n, 1)
        var sh = self.c.shape(xn)
        var r = len(sh)
        var ax = _norm(_ai(self.g[], n, "axis", 0), r)
        var dim = sh[ax]
        if ids in self.a.index_inputs:
            # ids from a model input: an embedding row lookup for a 2-D table on axis 0, else a take
            var hx = self.get(xn)
            var hi = self.get(ids)
            var y: Int
            if r == 2 and ax == 0:
                y = self.op(OPS_EMBEDDING, [hx, hi], [-1], List[Float32]())
            else:
                y = self.op(OPS_TAKE, [hx, hi], [_sax(ax, r)], List[Float32]())
            return self.fit(y, n.outputs[0])
        var iv = _ints(self.c, self.g[], ids)
        if not iv.ok:
            # lane onnx-ops-5: indices computed from the model's inputs (float values holding integers; a negative
            # one counts from the end, one outside the axis is refused when the program runs): one gather along the
            # axis on the executor (OPS_INDEX, GatherND's flat ids and the embedding's gather). Index rows that
            # follow a NonMaxSuppression selection past its count are replaced by 0 first (autograd/import_padded)
            var hx = self.get(xn)
            var hi = self.get(ids)
            if self.a.pad.padded(ids):
                hi = self._pad_zero(ids, hi)
            var y = self.op(OPS_INDEX, [hx, hi], [_sax(ax, r)], List[Float32]())
            return self.fit(y, n.outputs[0])
        var idx = List[Int]()
        for j in range(len(iv.v)):  # cpu-route: model graph lowered on the host (constant index integers)
            idx.append(iv.v[j] + dim if iv.v[j] < 0 else iv.v[j])
        if self.cur_const:
            # a constant table: one take at import (the program reads the result as a parameter)
            var hx = self.get(xn)
            var cnt = len(idx)
            # Session.take with an int64 index array: its 7-word input descriptor, then the axis
            var ints: List[Int] = [Int(idx.unsafe_ptr()), _NPY_INT64, 8, cnt, 1, 8, 8, _sax(ax, r)]
            var y = self.opk(OPS_TAKE, hx, ints)
            _ = idx^
            return self.fit(y, n.outputs[0])
        # runs of consecutive positions, each one view of the input, joined in order
        var rb = List[Int]()
        var rl = List[Int]()
        for j in range(len(idx)):  # cpu-route: model graph lowered on the host (constant index integers)
            var last = len(rb) - 1
            if last >= 0 and rb[last] + rl[last] == idx[j]:
                rl[last] += 1
            else:
                rb.append(idx[j])
                rl.append(1)
        var h = self.get(xn)
        var pieces = List[Int]()
        for j in range(len(rb)):  # driver-loop: over the index runs of one node
            pieces.append(self._narrow(h, rb[j], rl[j], dim, _sax(ax, r)))
        var out: Int
        if len(pieces) == 1:
            out = pieces[0]
        else:
            out = self.concat(pieces, _sax(ax, r))
        return self.fit(out, n.outputs[0])

    def _conv(mut self, n: GNode) raises -> Int:
        var xn = _in(n, 0)
        var wn = _in(n, 1)
        var bn = n.inputs[2] if _has_in(n, 2) else S_EMPTY
        var sh = self.c.shape(xn)
        var w = _window(self.g[], self.c, n)
        var stride = _at(w.st, 0)
        var group = _ai(self.g[], n, "group", 1)
        var hb = _NO_HANDLE
        if bn != S_EMPTY:
            hb = self._row_param(bn, self.c.shape(wn)[0])
        if not _conv_old_route(w, len(sh)):
            # lane onnx-ops-2: dilations, per-axis strides or a 3-D convolution (the routes below are unchanged)
            return self._conv_nd(n, w, hb, group)
        if len(sh) == 4:
            if _all_equal(w.pads):
                var hx = self.get(xn)
                var hw = self.get(wn)
                return self.conv2d(hx, hw, hb, stride, w.pads[0], group)
            # unequal pads (explicit, or SAME with an odd total): the zeros
            # placed first, then the unpadded convolution reads the same words
            var hx = self.pad(self.get(xn), _pad_counts(w.pads), 0.0)
            var hw = self.get(wn)
            return self.conv2d(hx, hw, hb, stride, 0, group)
        # 1-D: (N, C, L) as (N, C, 1, L), padded on the length axis only
        var nb = sh[0]
        var ch = sh[1]
        var ln = sh[2]
        var ws = self.c.shape(wn)
        var hx = self.reshape(self.get(xn), [nb, ch, 1, ln])
        var p0 = _at(w.pads, 0)
        var p1 = _at(w.pads, 1)
        if p0 != 0 or p1 != 0:
            hx = self.pad(hx, [0, 0, 0, p0, 0, 0, 0, p1], 0.0)
        var hw = self.reshape(self.get(wn), [ws[0], ws[1], 1, ws[2]])
        hw = self.kc(hw, wn)
        return self.fit(self.conv2d(hx, hw, hb, stride, 0, group), n.outputs[0])

    def _conv_nd(mut self, n: GNode, w: _Win, hb: Int, group: Int) raises -> Int:
        """lane onnx-ops-2: Conv as the Sequential convolution op of its rank (codes 130..132, words [strides,
        pads, dilations, group]); pads that differ at the two ends of an axis are zeros placed first."""
        var sh = self.c.shape(_in(n, 0))
        var sp = len(sh) - 2
        var hx = self.get(_in(n, 0))
        var p: List[Int]
        if _pads_sym(w.pads, sp):
            p = _slice(w.pads, 0, sp)
        else:
            hx = self.pad(hx, _pad_counts_nd(w.pads, sp), 0.0)
            p = List[Int](length=sp, fill=0)
        var hw = self.get(_in(n, 1))
        var ints = _slice(w.st, 0, sp)
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            ints.append(p[i])
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            ints.append(w.dil[i])
        ints.append(group)
        var hs: List[Int] = [hx, hw]
        if hb != _NO_HANDLE:
            hs.append(hb)
        var code = OPS_CONV1D if sp == 1 else (OPS_CONV2D_ND if sp == 2 else OPS_CONV3D)
        return self.fit(self.op(code, hs, ints, List[Float32]()), n.outputs[0])

    def _conv_t(mut self, n: GNode) raises -> Int:
        """lane onnx-ops-2: ConvTranspose (1-D, 2-D) as the Sequential transposed convolution (codes 133, 134,
        words [strides, pads, output_padding, dilations, group]); the weight is (C, M / group, k...), PyTorch's."""
        var sh = self.c.shape(_in(n, 0))
        var sp = len(sh) - 2
        var w = _window_t(self.g[], self.c, n)
        var group = _ai(self.g[], n, "group", 1)
        var opad = _conv_t_output_padding(self.g[], n, sp)
        var hb = _NO_HANDLE
        if _has_in(n, 2):
            hb = self._row_param(n.inputs[2], self.c.shape(_in(n, 1))[1] * group)
        var hx = self.get(_in(n, 0))
        var hw = self.get(_in(n, 1))
        var ints = _slice(w.st, 0, sp)
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            ints.append(w.pads[i])
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            ints.append(opad[i])
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            ints.append(w.dil[i])
        ints.append(group)
        var hs: List[Int] = [hx, hw]
        if hb != _NO_HANDLE:
            hs.append(hb)
        # lane onnx-ops-3: 3-D as session code 135 (nn_conv_transpose3d)
        var code = OPS_CONV_TRANSPOSE1D if sp == 1 else (OPS_CONV_TRANSPOSE2D if sp == 2 else OPS_CONV_TRANSPOSE3D)
        return self.fit(self.op(code, hs, ints, List[Float32]()), n.outputs[0])

    def _pool_nd(mut self, n: GNode, op: String, w: _Win) raises -> Int:
        """lane onnx-ops-2: MaxPool / AveragePool as the Sequential pool op of its rank (codes 140..145) with
        per-axis kernel, strides, dilations (max), ceil_mode and count_include_pad. Pads that differ at the two ends
        (or exceed half the kernel) are placed first (-inf for a max pool, zeros for an average); an average that
        excludes them divides by the same pool over a ones image padded with zeros (built once, a parameter)."""
        var s = self.c.shape(_in(n, 0))
        var sp = len(s) - 2
        var is_max = op == "MaxPool"
        if not is_max:
            for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
                if w.dil[i] != 1:
                    # lane onnx-ops-5: a dilated average pool (no native avg pool reads dilations)
                    return self._avg_pool_dilated(n, w)
        var ceil = 1 if _ai(self.g[], n, "ceil_mode", 0) != 0 else 0
        var cip = 1 if _ai(self.g[], n, "count_include_pad", 0) != 0 else 0
        var sym = _pool_sym(w, sp)
        var hx = self.x(n, 0)
        var p: List[Int]
        var counts = _pad_counts_nd(w.pads, sp)
        if sym:
            p = _slice(w.pads, 0, sp)
        else:
            var fill: Float64 = 0.0
            if is_max:
                fill = Float64(bitcast[DType.float32](UInt32(0xFF800000)))
            hx = self.pad(hx, counts, fill)
            p = List[Int](length=sp, fill=0)
        # every placed pad is now input, so a pool over the padded value counts it (cip 1)
        var words = _pool_words(sp, is_max, w, p, ceil, cip if sym else 1)
        var code: Int
        if sp == 1:
            code = OPS_POOL_MAX1D if is_max else OPS_POOL_AVG1D
        elif sp == 2:
            code = OPS_POOL_MAX2D if is_max else OPS_POOL_AVG2D
        else:
            code = OPS_POOL_MAX3D if is_max else OPS_POOL_AVG3D
        var y = self.opk(code, hx, words)
        if not is_max and not sym and cip == 0:
            var img: List[Int] = [1, 1]
            for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
                img.append(s[2 + i])
            var count = self.opk(code, self.pad(self.full(img, 1.0), counts, 0.0), words)
            if not self.cur_const:
                count = self.persist(count)
            y = self.op2(OPS_DIV, y, count)
        if not sym and ceil == 1:
            # lane onnx-ops-5: with the pads placed first the native pool keeps a last window that starts in the end
            # padding, which ONNX drops: the leading windows are the same, the extra one goes (a view; nothing when
            # the sizes already agree, so every pool that imported before keeps its program)
            y = self._pool_trim(y, n.outputs[0], sp)
        return self.fit(y, n.outputs[0])

    def _pool_trim(mut self, h: Int, name: Int, sp: Int) raises -> Int:
        """lane onnx-ops-5: pool result h (N, C, spatial...) cut to value name's spatial sizes, its leading windows
        kept (a view along each longer axis)."""
        var want = self.c.shape(name)
        var have = self.shape_h(h)
        var y = h
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            if have[2 + i] > want[2 + i]:
                y = self._narrow(y, 0, want[2 + i], have[2 + i], 2 + i)
        return y

    def _avg_pool_dilated(mut self, n: GNode, w: _Win) raises -> Int:
        """lane onnx-ops-5: an AveragePool with dilations (any rank, ceil_mode, count_include_pad, any pads) as two
        depthwise convolutions with a kernel of ones and the pool's strides and dilations (codes 130..132): the
        window sums of x padded with zeros, divided by the window counts, the same convolution over an image of
        ones (1 inside the input, and inside the pads when count_include_pad=1; 0 elsewhere), built once (a
        parameter). Every tap ONNX counts is a tap the count image holds; a window that ceil_mode adds past the end
        padding reads zeros there and does not count them (the zeros added for it). The window sums take the
        convolution's fixed fold order: the same words on the host and every vendor."""
        var xn = _in(n, 0)
        var s = self.c.shape(xn)
        var sp = len(s) - 2
        var ch = s[1]
        var o = self.c.shape(n.outputs[0])
        var cip = _ai(self.g[], n, "count_include_pad", 0) != 0
        var tail = List[Int](length=2 * sp, fill=0)  # the zeros a ceil_mode window past the end padding reads
        var kdims: List[Int] = [ch, 1]
        var kone: List[Int] = [1, 1]
        var img: List[Int] = [1, 1]
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            var need = (o[2 + i] - 1) * w.st[i] + (w.k[i] - 1) * w.dil[i] + 1
            var have = s[2 + i] + w.pads[i] + w.pads[sp + i]
            tail[sp + i] = need - have if need > have else 0
            kdims.append(w.k[i])
            kone.append(w.k[i])
            img.append(s[2 + i])
        var ints = _slice(w.st, 0, sp)
        for _ in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            ints.append(0)
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            ints.append(w.dil[i])
        var code = OPS_CONV1D if sp == 1 else (OPS_CONV2D_ND if sp == 2 else OPS_CONV3D)
        var ones_w = self.full(kdims, 1.0)
        if not self.cur_const:
            ones_w = self.persist(ones_w)
        var any_tail = False
        var any_pad = False
        for i in range(sp):  # cpu-route: model graph lowered on the host (one per spatial axis)
            if tail[sp + i] != 0:
                any_tail = True
            if w.pads[i] != 0 or w.pads[sp + i] != 0:
                any_pad = True
        var hx = self.x(n, 0)
        if any_pad:
            hx = self.pad(hx, _pad_counts_nd(w.pads, sp), 0.0)
        if any_tail:
            hx = self.pad(hx, _pad_counts_nd(tail, sp), 0.0)
        var dw = ints.copy()
        dw.append(ch)
        var total = self.op(code, [hx, ones_w], dw, List[Float32]())
        var image = self.full(img, 1.0)
        if any_pad:
            image = self.pad(image, _pad_counts_nd(w.pads, sp), 1.0 if cip else 0.0)
        if any_tail:
            image = self.pad(image, _pad_counts_nd(tail, sp), 0.0)
        var cw = ints.copy()
        cw.append(1)
        var count = self.op(code, [image, self.full(kone, 1.0)], cw, List[Float32]())
        if not self.cur_const:
            count = self.persist(count)
        var y = self.op2(OPS_DIV, total, count)
        return self.fit(self._pool_trim(y, n.outputs[0], sp), n.outputs[0])

    def _pool(mut self, n: GNode, op: String) raises -> Int:
        var w = _window(self.g[], self.c, n)
        if not _pool_old_route(w, self.c.shape(_in(n, 0)), self.c.shape(n.outputs[0])):
            # lane onnx-ops-2: a 1-D or 3-D pool, a rectangular window, per-axis strides, dilations or a partial
            # ceil_mode window (square 2-D windows keep the routes below)
            return self._pool_nd(n, op, w)
        var kk = _at(w.k, 0)
        var stride = _at(w.st, 0)
        var any_pad = False
        for j in range(len(w.pads)):  # cpu-route: model graph lowered on the host (four pads)
            if w.pads[j] != 0:
                any_pad = True
        var code = OPS_MAXPOOL2D if op == "MaxPool" else OPS_AVGPOOL2D
        if not any_pad:
            return self.opk(code, self.x(n, 0), [kk, stride])
        var counts = _pad_counts(w.pads)
        if op == "MaxPool":
            # ONNX pads a max pool with values that never win: -inf, and every
            # window holds an input value (each pad below the kernel size)
            var ninf = Float64(bitcast[DType.float32](UInt32(0xFF800000)))
            return self.opk(OPS_MAXPOOL2D, self.pad(self.x(n, 0), counts, ninf), [kk, stride])
        if _ai(self.g[], n, "count_include_pad", 0) != 0:
            # the padding counts in every window: zeros placed, then the mean of kernel_shape^2 values
            return self.opk(OPS_AVGPOOL2D, self.pad(self.x(n, 0), counts, 0.0), [kk, stride])
        # count_include_pad=0: each window's sum over the zero-padded input (a
        # depthwise convolution with ones) divided by the window's number of
        # input values, a count map from the same convolution over a ones
        # image padded with zeros (built on the executor once, a parameter)
        var sh = self.c.shape(_in(n, 0))
        var ch = sh[1]
        var hh = sh[2]
        var ww = sh[3]
        var ones_w = self.full([ch, 1, kk, kk], 1.0)
        if not self.cur_const:
            ones_w = self.persist(ones_w)
        var xp = self.pad(self.x(n, 0), counts, 0.0)
        var total = self.conv2d(xp, ones_w, _NO_HANDLE, stride, 0, ch)
        var image = self.pad(self.full([1, 1, hh, ww], 1.0), counts, 0.0)
        var ones_k = self.full([1, 1, kk, kk], 1.0)
        var count = self.conv2d(image, ones_k, _NO_HANDLE, stride, 0, 1)
        if not self.cur_const:
            count = self.persist(count)
        return self.op2(OPS_DIV, total, count)

    # ------------------------------------------------ lane onnx-ops-3: Einsum on existing session operations
    def _ein_to(mut self, h: Int, dims: List[Int]) raises -> Int:
        """h viewed as a value of model shape `dims` (a view; nothing when it already is)."""
        var want = _session_shape(dims)
        if _same(self.shape_h(h), want):
            return h
        return self.reshape(h, want)

    def _ein_permute(mut self, h: Int, mut labs: List[Int], mut dims: List[Int], order: List[Int]) raises -> Int:
        """Axes reordered to the labels `order` (a permutation of labs)."""
        var perm = List[Int]()
        for j in range(len(order)):  # cpu-route: model graph lowered on the host (one per axis)
            for q in range(len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
                if labs[q] == order[j]:
                    perm.append(q)
                    break
        if len(perm) != len(labs):
            raise _fatal("Einsum: the labels do not permute")
        var nd = List[Int]()
        for j in range(len(perm)):  # cpu-route: model graph lowered on the host (one per axis)
            nd.append(dims[perm[j]])
        labs = order.copy()
        dims = nd^
        if len(perm) < 2 or _same(perm, _range(0, len(perm))):
            return h
        return self.opk(OPS_PERMUTE, h, _cat1(0, perm))

    def _ein_diag(mut self, h0: Int, mut labs: List[Int], mut dims: List[Int]) raises -> Int:
        """Each label repeated within the operand (a diagonal): the two axes moved last, merged, and positions
        k * (d + 1) gathered on the executor (a description of positions), until every label is single."""
        var h = h0
        while True:  # cpu-route: model graph lowered on the host (one pass per repeated label)
            var p = -1
            var q = -1
            for j in range(len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
                for k in range(j + 1, len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
                    if p < 0 and labs[j] == labs[k]:
                        p = j
                        q = k
            if p < 0:
                return h
            var lab = labs[p]
            var d = dims[p]
            var order = List[Int]()
            var keep = List[Int]()
            for j in range(len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
                if j != p and j != q:
                    order.append(j)
                    keep.append(labs[j])
            order.append(p)
            order.append(q)
            var nd = List[Int]()
            for j in range(len(order)):  # cpu-route: model graph lowered on the host (one per axis)
                nd.append(dims[order[j]])
            if not _same(order, _range(0, len(order))):
                h = self.opk(OPS_PERMUTE, h, _cat1(0, order))
            var merged = _slice(nd, 0, len(nd) - 2)
            merged.append(d * d)
            h = self._ein_to(h, merged)
            var pos = List[Int](capacity=d)
            for k in range(d):  # cpu-route: model graph lowered on the host (the positions of one diagonal)
                pos.append(k * (d + 1))
            var hi = self.upload_ints(pos, [d])
            h = self.op(OPS_INDEX, [h, hi], [_sax(len(merged) - 1, len(merged))], List[Float32]())
            var out = _slice(nd, 0, len(nd) - 2)
            out.append(d)
            keep.append(lab)
            h = self._ein_to(h, out)
            labs = keep^
            dims = out^
        return h

    def _ein_sum(mut self, h: Int, mut labs: List[Int], mut dims: List[Int], keep: List[Int]) raises -> Int:
        """The axes whose labels are not in `keep` summed on the executor (OPS_SUM_N), the rest kept in order."""
        var axes = List[Int]()
        var nl = List[Int]()
        var nd = List[Int]()
        var r = len(labs)
        for j in range(r):  # cpu-route: model graph lowered on the host (one per axis)
            if _contains(keep, labs[j]):
                nl.append(labs[j])
                nd.append(dims[j])
            else:
                axes.append(_sax(j, r))
        if len(axes) == 0:
            return h
        var y = self.reduce(OPS_SUM_N, h, axes)  # a sum on the executor through the session
        labs = nl^
        dims = nd^
        return self._ein_to(y, dims)

    def _einsum(mut self, n: GNode) raises -> Int:
        """ONNX Einsum (autograd/import_einsum.mojo's grammar) on existing session operations: each operand's
        diagonals gathered, its broadcast axes expanded and the labels nothing later reads summed; then the
        operands contracted left to right, one (batched) matmul per pair over [shared labels kept, own labels,
        contracted labels]; the result's other labels summed and its axes put in the output's order. One fixed
        order of contractions and sums, the same on every executor."""
        var shapes = List[List[Int]]()
        for i in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
            shapes.append(self.c.shape(n.inputs[i]))
        var spec = einsum_spec(_as(self.g[], n, "equation", ""), shapes)
        var m = len(spec.terms)
        # later[i]: the labels the output and operands after i read
        var later = List[List[Int]]()
        for i in range(m):  # cpu-route: model graph lowered on the host (the operands)
            var l = spec.out.copy()
            for t in range(i + 1, m):  # cpu-route: model graph lowered on the host (the operands)
                for j in range(len(spec.terms[t])):  # cpu-route: model graph lowered on the host (a term's labels)
                    l.append(spec.terms[t][j])
            later.append(l^)
        var labs = List[Int]()
        var dims = List[Int]()
        var h = self._ein_load(n, 0, spec, labs, dims)
        for i in range(1, m):  # driver-loop: over the operands of one node, left to right
            var bl = List[Int]()
            var bd = List[Int]()
            var hb = self._ein_load(n, i, spec, bl, bd)
            # labels only one side holds and nothing later reads are summed first
            var keep_a = later[i].copy()
            for j in range(len(bl)):  # cpu-route: model graph lowered on the host (one per axis)
                keep_a.append(bl[j])
            h = self._ein_sum(h, labs, dims, keep_a)
            var keep_b = later[i].copy()
            for j in range(len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
                keep_b.append(labs[j])
            hb = self._ein_sum(hb, bl, bd, keep_b)
            var batch = List[Int]()
            var con = List[Int]()
            var a_only = List[Int]()
            var b_only = List[Int]()
            for j in range(len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
                if _contains(bl, labs[j]):
                    if _contains(later[i], labs[j]):
                        batch.append(labs[j])
                    else:
                        con.append(labs[j])
                else:
                    a_only.append(labs[j])
            for j in range(len(bl)):  # cpu-route: model graph lowered on the host (one per axis)
                if not _contains(labs, bl[j]):
                    b_only.append(bl[j])
            var oa = batch.copy()
            for j in range(len(a_only)):  # cpu-route: model graph lowered on the host (one per axis)
                oa.append(a_only[j])
            for j in range(len(con)):  # cpu-route: model graph lowered on the host (one per axis)
                oa.append(con[j])
            var ob = batch.copy()
            for j in range(len(con)):  # cpu-route: model graph lowered on the host (one per axis)
                ob.append(con[j])
            for j in range(len(b_only)):  # cpu-route: model graph lowered on the host (one per axis)
                ob.append(b_only[j])
            h = self._ein_permute(h, labs, dims, oa)
            hb = self._ein_permute(hb, bl, bd, ob)
            var bt = 1
            var ma = 1
            var kk = 1
            var nb = 1
            var rd = List[Int]()
            for j in range(len(batch)):  # cpu-route: model graph lowered on the host (one per axis)
                bt *= dims[j]
                rd.append(dims[j])
            for j in range(len(a_only)):  # cpu-route: model graph lowered on the host (one per axis)
                ma *= dims[len(batch) + j]
                rd.append(dims[len(batch) + j])
            for j in range(len(con)):  # cpu-route: model graph lowered on the host (one per axis)
                kk *= dims[len(batch) + len(a_only) + j]
            for j in range(len(b_only)):  # cpu-route: model graph lowered on the host (one per axis)
                nb *= bd[len(batch) + len(con) + j]
                rd.append(bd[len(batch) + len(con) + j])
            var y: Int
            if bt == 1:
                y = self.op2(OPS_MATMUL, self._ein_to(h, [ma, kk]), self._ein_to(hb, [kk, nb]))
            else:
                y = self.op2(OPS_MATMUL, self._ein_to(h, [bt, ma, kk]), self._ein_to(hb, [bt, kk, nb]))
            var rl = batch.copy()
            for j in range(len(a_only)):  # cpu-route: model graph lowered on the host (one per axis)
                rl.append(a_only[j])
            for j in range(len(b_only)):  # cpu-route: model graph lowered on the host (one per axis)
                rl.append(b_only[j])
            labs = rl^
            dims = rd^
            h = self._ein_to(y, dims)
        h = self._ein_sum(h, labs, dims, spec.out)
        h = self._ein_permute(h, labs, dims, spec.out)
        return self.fit(h, n.outputs[0])

    def _ein_load(mut self, n: GNode, i: Int, spec: EinsumSpec, mut labs: List[Int], mut dims: List[Int]) raises -> Int:
        """Operand i with its diagonals taken and its size-1 axes expanded to the labels' broadcast sizes."""
        labs = spec.terms[i].copy()
        dims = self.c.shape(n.inputs[i])
        var h = self._ein_diag(self.get(n.inputs[i]), labs, dims)
        var target = List[Int]()
        var differ = False
        for j in range(len(labs)):  # cpu-route: model graph lowered on the host (one per axis)
            var s = spec.size_of(labs[j])
            target.append(s)
            if s != dims[j]:
                differ = True
        if differ:
            h = self.opk(OPS_EXPAND, h, _session_shape(target))
            dims = target^
        return h

    def _resize(mut self, n: GNode) raises -> Int:
        """lane onnx-ops-3: Resize / Upsample (import_resolve.mojo resize_plan's subset) as the native upsampling:
        1-D and 2-D through session code 150 (interpolate: the sizes, or the scales as scale_factor), 3-D through
        code 154 (nn_upsample3d) with the per-axis source scales of nn_conv.mojo up_scale."""
        var p = resize_plan(self.c, self.g[], n)
        var s = self.c.shape(_in(n, 0))
        var sp = len(s) - 2
        var hx = self.x(n, 0)
        if sp == 3:
            var fsc = List[Float32]()
            for i in range(3):  # cpu-route: model graph lowered on the host (one per spatial axis)
                var sf = p.scales[i] if not p.by_sizes else 0.0
                fsc.append(up_scale(s[2 + i], p.out[2 + i], sf, p.align, not p.linear))
            var w3: List[Int] = [1 if p.linear else 0, 1 if p.align else 0, p.out[2], p.out[3], p.out[4]]
            return self.fit(self.op(OPS_INTERPOLATE3D, [hx], w3, fsc), n.outputs[0])
        var mode = 0 if not p.linear else (1 if sp == 1 else 2)
        var words: List[Int] = [mode, 1 if p.align else 0, 0]
        var fl = List[Float32]()
        if p.by_sizes:
            words.append(sp)
            words.append(p.out[2])
            words.append(p.out[3] if sp == 2 else 0)
            words.append(0)
            fl = [Float32(0), Float32(0)]
        else:
            words.append(0)
            words.append(0)
            words.append(0)
            words.append(sp)
            fl = [Float32(p.scales[0]), Float32(p.scales[1] if sp == 2 else 0.0)]
        return self.fit(self.op(OPS_INTERPOLATE, [hx], words, fl), n.outputs[0])

    def _pad(mut self, n: GNode) raises -> Int:
        var xn = _in(n, 0)
        var sh = self.c.shape(xn)
        var r = len(sh)
        var pads: List[Int]
        if _has_in(n, 1):
            var pv = _ints(self.c, self.g[], n.inputs[1])
            if not pv.ok:
                raise _fatal("the pads of " + self.g[].st.text(n.name) + " are not static")
            pads = pv.v.copy()
        else:
            pads = List[Int]()
            _ = _ail(self.g[], n, "pads", pads)
        var axes: List[Int]
        if _has_in(n, 3):
            var av = _ints(self.c, self.g[], n.inputs[3])
            if not av.ok:
                raise _fatal("the axes of " + self.g[].st.text(n.name) + " are not static")
            axes = av.v.copy()
        else:
            axes = _range(0, r)
        var sshape = _session_shape(sh)
        var sr = len(sshape)
        var before = List[Int](length=sr, fill=0)
        var after = List[Int](length=sr, fill=0)
        for j in range(len(axes)):  # cpu-route: model graph lowered on the host (one per padded axis)
            var sa = _sax(axes[j], r)
            before[sa] = _at(pads, j)
            after[sa] = _at(pads, len(axes) + j)
        var counts = before^
        for j in range(sr):  # cpu-route: model graph lowered on the host (one per axis)
            counts.append(after[j])
        var y = self.pad(self.x(n, 0), counts, 0.0)
        if _has_in(n, 2):
            # a fill value from the model: 1.0 marks the padded positions, where() puts the value there
            var mark = self.pad(self.full(sshape, 0.0), counts, 1.0)
            if not self.cur_const:
                mark = self.persist(mark)
            var fill = self.x(n, 2)
            y = self.where(mark, fill, y)
        return self.fit(y, n.outputs[0])

    def _trilu(mut self, n: GNode) raises -> Int:
        var sh = self.c.shape(_in(n, 0))
        var rows = sh[len(sh) - 2]
        var cols = sh[len(sh) - 1]
        var kd = 0
        if _has_in(n, 1):
            var kv = _ints(self.c, self.g[], n.inputs[1])
            if not kv.ok:
                raise _fatal("k of " + self.g[].st.text(n.name) + " is not static")
            kd = _at(kv.v, 0)
        var upper = _ai(self.g[], n, "upper", 1) != 0
        # the kept positions (column - row >= k above the diagonal, <= k below), a
        # description of positions, never of element values
        var keep = List[UInt8](length=rows * cols, fill=UInt8(0))
        for i in range(rows):  # cpu-route: model graph lowered on the host (matrix positions)
            for j in range(cols):  # cpu-route: model graph lowered on the host (matrix positions)
                var on = (j - i >= kd) if upper else (j - i <= kd)
                if on:
                    keep[i * cols + j] = UInt8(1)
        var mask = self.own(self._upload_any(Int(keep.unsafe_ptr()), CAST_KIND_UNSIGNED, 1, [rows, cols]))
        _ = keep^
        var zero = self.const_scalar(0.0)
        var hx = self.x(n, 0)
        return self.where(mask, hx, zero)

    # lane onnx-ops-4 ------------------------------------------------------------------------------------------
    def _scatter_nd(mut self, n: GNode) raises -> Int:
        """ONNX ScatterND (any indices; the boolean-mask idiom's ScatterND was rewritten to a select before this
        pass): one session scatter_nd (code 117, autograd/nn_scatter.mojo) on data at its graph rank (a rank-1
        data is held as (1, d) by the session), the indices' positions as float values, the updates."""
        var dn = _in(n, 0)
        var ds = self.c.shape(dn)
        var hd = self.x(n, 0)
        if len(ds) < 2:
            hd = self.reshape(hd, ds)
        var hi = self.x(n, 1)
        var hu = self.x(n, 2)
        var kind = scatter_nd_kind(_as(self.g[], n, "reduction", "none"))
        var hs: List[Int] = [hd, hi, hu]
        var ints: List[Int] = [kind]
        var y = self.op(OPS_SCATTER_ND, hs, ints, List[Float32]())
        return self.fit(y, n.outputs[0])

    def _nms(mut self, n: GNode) raises -> Int:
        """ONNX NonMaxSuppression in our fixed-shape form (autograd/nms.mojo, code 250): selected_indices with
        rows = B C min(max_output_boxes_per_class, N) (one when that is 0), the selected rows first in ONNX's
        order, then [-1, -1, -1]; a returned output, int32 words (the subset check refuses another reader)."""
        var p = nms_plan(self.c, self.g[], n)
        if p.why.byte_length() > 0:
            raise _fatal(p.why)
        var bs = self.c.shape(_in(n, 0))
        var per = p.max_output if p.max_output < bs[1] else bs[1]
        var hb = self.x(n, 0)
        var hsc = self.x(n, 1)
        var hs: List[Int] = [hb, hsc]
        var ints: List[Int] = [per, p.center, 1 if p.has_score else 0]
        var fs: List[Float32] = [Float32(p.iou), Float32(p.score)]
        var o = n.outputs[0]
        if o not in self.a.pad.float_nms:
            # a graph output only: int32 words, as before lane onnx-ops-5
            var y = self.op(OPS_NMS, hs, ints, fs)
            self.int32_out[o] = True
            return self.fit(y, o)
        # lane onnx-ops-5: another node reads it (autograd/import_padded.mojo): the same rows as float values (the
        # form word 1; -1.0 padding), and the mask of the selected rows, sel[:, 0] >= 0, for the readers
        ints.append(1)
        var y = self.fit(self.op(OPS_NMS, hs, ints, fs), o)
        var col = self._narrow(y, 0, 1, 3, 1)
        self.pmask[o] = self.op(OPS_COMPARE, [col, self.const_scalar(0.0)], [3], List[Float32]())
        return y

    # lane onnx-ops-5 ------------------------------------------------------------------------------------------
    def _cast_from_float(mut self, n: GNode) raises -> Int:
        """ONNX Cast of floating-point values to an integer type: truncated toward zero, sign(x) * floor(|x|) + 0.0
        on the executor (the + 0.0 makes a -0.0 product the integer 0's word; a NaN, or a value outside the
        target type's range, keeps a float value: ONNX leaves both undefined). To bool: x != 0 (a NaN is true, as
        in ONNX), from floating-point or (lane w526) integer values. The result holds integers as float values, as
        every importer integer does."""
        var hx = self.x(n, 0)
        if self.c.dtype(n.outputs[0]) == DT_BOOL:
            return self.op(OPS_COMPARE, [hx, self.const_scalar(0.0)], [5], List[Float32]())
        var mag = self.op1(OPS_FLOOR, self.op1(OPS_ABS, hx))
        var t = self.op2(OPS_MUL, self.op1(OPS_SIGN, hx), mag)
        return self.op2(OPS_ADD, t, self.const_scalar(0.0))

    def _bernoulli_sampled(mut self, n: GNode) raises -> Int:
        """ONNX Bernoulli with a `seed` attribute: one draw from Mojolearn's counter-based stream (session code 248,
        autograd/special_api.mojo spf_bernoulli: 1 where the element's uniform word is below its probability), at
        counter 0. An integral seed in [0, 2^53) is the stream's 64-bit seed as written; any other seed value uses
        the bits of its float64 value. Not ONNX Runtime's stream: the same draw on every device and every run."""
        var sv = _af(self.g[], n, "seed", 0.0)
        var seed: UInt64
        if sv >= 0.0 and sv < 9007199254740992.0 and Float64(Int(sv)) == sv:
            seed = UInt64(Int(sv))
        else:
            seed = bitcast[DType.uint64](sv)
        var ints: List[Int] = [Int(seed & UInt64(0xFFFFFFFF)), Int(seed >> UInt64(32)), 0]
        var y = self.op(OPS_SPF_BERNOULLI, [self.x(n, 0)], ints, List[Float32]())
        return self.fit(y, n.outputs[0])

    def _pad_rows(mut self, name: Int) raises -> Int:
        """The (L, 1) mask (1.0 valid, 0.0 past the count) of the rows padded value `name` follows: rows off ..
        off + L of its NonMaxSuppression block's mask."""
        var src = self.a.pad.src[name]
        var off = self.a.pad.off[name]
        var length = self.c.shape(name)[self.a.pad.ax(name)]
        var m = self.pmask.get(src)
        if not m:
            raise _fatal("the mask of a NonMaxSuppression output was not made before its readers")
        var total = self.c.shape(src)[0]
        return self._narrow(m.value(), off, length, total, 0)

    def _pad_mask(mut self, name: Int) raises -> Int:
        """_pad_rows shaped to broadcast against `name` (length 1 on every other axis)."""
        var dims = List[Int](length=self.rank(name), fill=1)
        var ax = self.a.pad.ax(name)
        dims[ax] = self.c.shape(name)[ax]
        return self.reshape(self._pad_rows(name), _session_shape(dims))

    def _pad_zero(mut self, name: Int, h: Int) raises -> Int:
        """Index value h of padded value `name` with every row past the count replaced by 0 (a valid position)."""
        return self.where(self._pad_mask(name), h, self.const_scalar(0.0))

    def _pad_out(mut self, name: Int, h: Int) raises -> Int:
        """Graph output h of padded value `name` with every row past the count replaced: -1 for an integer output,
        0 otherwise. A NonMaxSuppression block keeps its own [-1, -1, -1] rows."""
        if self.a.pad.src[name] == name:
            return h
        var dt = self.c.dtype(name)
        var fill = -1.0 if (dt == DT_I64 or dt == DT_I32) else 0.0
        return self.where(self._pad_mask(name), h, self.const_scalar(fill))

    def _dyn_value(mut self, name: Int, vals: List[Int]) raises -> Int:
        """Folded integers `vals` of value `name` whose dyn positions hold a selected count (the fixed row count at
        import): those positions take the count computed on the executor, the number of valid rows of the padded
        value it counts (a sum of its 0 / 1 mask, exact), the others their folded value."""
        var shape = self.c.shape(name)
        var pos = self.a.pad.positions(name)
        var of = self.a.pad.count_of(name)
        var base = vals.copy()
        var hot = List[Int](length=len(vals), fill=0)
        for t in range(len(pos)):  # cpu-route: model graph lowered on the host (count positions)
            base[pos[t]] = 0
            hot[pos[t]] = 1
        var count = self.reduce(OPS_SUM_N, self._pad_rows(of), [0])  # (1, 1): the sum on the executor
        var hb = self.upload_ints(base, shape)
        var hh = self.upload_ints(hot, shape)
        return self.op2(OPS_ADD, hb, self.op2(OPS_MUL, hh, count))


# ------------------------------------------------------------ the entry --

struct OnnxImport(Movable):
    """The result of onnx_import (this module's docstring): `status`, then
    the message (IMPORT_BAD_VALUE), the problems (IMPORT_PROBLEMS) or the
    captured program and its input and output metadata (IMPORT_OK)."""
    var status: Int
    var message: String
    var read_status: Int  # IMPORT_READ_FAILED: the reader's status
    var missing: Bool  # IMPORT_READ_FAILED: the file does not exist
    var problems: List[_Found]
    var pid: Int
    var prog: OpsProgram
    var in_names: List[String]
    var in_dims: List[List[Int]]
    var in_dtypes: List[String]
    var out_names: List[String]
    var out_dims: List[List[Int]]
    var out_int32: List[Int]

    def __init__(out self):
        self.status = IMPORT_OK
        self.message = String("")
        self.read_status = 0
        self.missing = False
        self.problems = List[_Found]()
        self.pid = 0
        self.prog = OpsProgram()
        self.in_names = List[String]()
        self.in_dims = List[List[Int]]()
        self.in_dtypes = List[String]()
        self.out_names = List[String]()
        self.out_dims = List[List[Int]]()
        self.out_int32 = List[Int]()


def onnx_import[E: Exec & Movable & Deinitable, KIND: Int](
    h: Int, sid: Int, names: List[String], flat: List[Int], var bufs: List[Int], src: String,
) raises -> OnnxImport:
    """Import graph `h` into inference session `sid` (this module's
    docstring): resolve, refuse, lower, capture. `flat` holds, per name in
    `names`, its rank then its dims; `bufs` the address of each buffer."""
    var gp = onnx_graph(h)
    if gp[].status != ONNX_OK:
        raise Error("onnx_import: model graph " + String(h) + " was not read")
    # lane onnx-ops-3: a boolean-mask idiom rewrite (autograd/import_masked.mojo) changes the reader's nodes for
    # this import only; they are put back on every way out
    var mk = MaskedRewrite()
    try:
        var res = _onnx_import_graph[E, KIND](gp, sid, names, flat, bufs^, src, mk)
        masked_restore(gp[], mk)
        return res^
    except e:
        var msg = String(e)
        masked_restore(gp[], mk)
        raise Error(msg)


def _onnx_import_graph[E: Exec & Movable & Deinitable, KIND: Int](
    gp: OnnxPtr, sid: Int, names: List[String], flat: List[Int], var bufs: List[Int], src: String,
    mut mk: MaskedRewrite,
) raises -> OnnxImport:
    """onnx_import's body (resolve, refuse, lower, capture) on graph gp."""
    var gnames = List[Int]()
    var gdims = List[List[Int]]()
    var pos = 0
    for i in range(len(names)):  # cpu-route: model graph lowered on the host (the shapes argument)
        gnames.append(gp[].st.intern(names[i]))
        if pos >= len(flat):
            raise Error("onnx_import: the shapes argument is shorter than its ranks")
        var rank = flat[pos]
        pos += 1
        if rank < 0 or rank > len(flat) - pos:  # lane w464a: pos + rank could wrap
            raise Error("onnx_import: the shapes argument is shorter than its ranks")
        var dims = List[Int]()
        for _ in range(rank):  # cpu-route: model graph lowered on the host (one per axis)
            dims.append(flat[pos])
            pos += 1
        gdims.append(dims^)
    var res = OnnxImport()
    var c = RCtx()
    var no_rule = List[Int]()
    var rprobs = List[_RProblem]()
    try:
        _resolve(gp[], gnames, gdims, c, no_rule, rprobs)
        if len(no_rule) > 0:
            # lane onnx-ops-3: only a graph with a node no rule resolves (a NonZero among them) pays this test
            mk = masked_rewrite(gp[], c)
            if mk.found:
                c = RCtx()
                no_rule = List[Int]()
                rprobs = List[_RProblem]()
                _resolve(gp[], gnames, gdims, c, no_rule, rprobs)
    except e:
        var msg = String(e)
        res.status = IMPORT_BAD_VALUE
        res.message = fatal_text(msg) if is_fatal(msg) else msg
        return res^
    var a = _analyse(gp[], c)
    if c.has_nms:
        # lane onnx-ops-5: only a graph with a NonMaxSuppression node (its resolve rule sets the flag) pays this: the
        # readers of its output (autograd/import_padded.mojo), their refusals listed with the resolve's
        try:
            a.pad = pad_analyse(gp[], c)
        except e:
            var msg = String(e)
            res.status = IMPORT_BAD_VALUE
            res.message = fatal_text(msg) if is_fatal(msg) else msg
            return res^
        for i in range(len(a.pad.p_node)):  # cpu-route: model graph lowered on the host (one per refusal)
            ref nd = gp[].nodes[a.pad.p_node[i]]
            rprobs.append(_RProblem(nd.name, nd.op, a.pad.p_why[i]))
        _pad_unconst(gp[], c, a)
    var found = _check(gp[], c, a, rprobs, src, mk.reason)
    if mk.found:
        var mp = masked_problems(gp[], c, mk)
        for i in range(len(mp)):  # cpu-route: model graph lowered on the host (one per idiom problem)
            var k = mp[i].node
            if k >= 0 and k < len(mk.saved):
                found.append(_Found(k, gp[].st.text(mk.saved[k].name), True, gp[].st.text(mk.saved[k].op), mp[i].why))
        if len(mp) > 0:
            # stable insertion sort on the key, as _check's
            for i in range(1, len(found)):  # cpu-route: model graph lowered on the host (one per problem)
                var j = i
                while j > 0 and found[j - 1].key > found[j].key:  # cpu-route: model graph lowered on the host (one per problem)
                    var tmp = found[j - 1].copy()
                    found[j - 1] = found[j].copy()
                    found[j] = tmp^
                    j -= 1
    if len(found) > 0:
        res.status = IMPORT_PROBLEMS
        res.problems = found^
        return res^
    # every problem was listed before anything reached the executor; now the session
    for q in range(len(a.inputs)):  # cpu-route: model graph lowered on the host (graph inputs)
        ref v = gp[].inputs[a.inputs[q]]
        res.in_names.append(gp[].st.text(v.name))
        res.in_dims.append(c.shape(v.name))
        res.in_dtypes.append(dtype_name(v.dtype))
    var out_names = List[Int]()
    var out_shapes = List[List[Int]]()
    for i in range(len(gp[].outputs)):  # cpu-route: model graph lowered on the host (graph outputs)
        out_names.append(gp[].outputs[i].name)
        out_shapes.append(c.shape(gp[].outputs[i].name))
    var p = ops_session[E, KIND](sid)
    var low = _Low[E](p, gp, c^, a^, bufs^)
    var ins = List[Int]()
    var outs = List[Int]()
    var pid = 0
    try:
        low.run(ins, outs)
        # Session.capture's call, kept as the imported program
        pid = p[].capture(ins, outs)
    except error:
        # the session may be the caller's (import_model's `session`): a refused import leaves no tensor of its own in it
        try:
            p[].reset()
            for j in range(len(low.owned)):  # driver-loop: over the import's uploaded tensors (refusal path)
                p[].free(low.owned[j])
        except:
            pass  # the first refusal is raised
        raise error^
    res.pid = pid
    res.prog = p[].program(pid)
    # the computed tensors (placeholders, prologue intermediates) go; the
    # uploads the program does not read go too
    var keep = Dict[Int, Bool]()
    for j in range(len(res.prog.params)):  # cpu-route: model graph lowered on the host (program parameters)
        keep[res.prog.params[j]] = True
    p[].reset()
    for j in range(len(low.owned)):  # driver-loop: over the import's uploaded tensors
        if low.owned[j] not in keep:
            p[].free(low.owned[j])
    for i in range(len(out_names)):  # cpu-route: model graph lowered on the host (graph outputs)
        res.out_names.append(gp[].st.text(out_names[i]))
        res.out_dims.append(out_shapes[i].copy())
        res.out_int32.append(1 if out_names[i] in low.int32_out else 0)
    res.status = IMPORT_OK
    return res^


def _import_read[E: Exec & Movable & Deinitable, KIND: Int](
    h: Int, sid: Int, names: List[String], flat: List[Int], src: String,
) raises -> OnnxImport:
    """onnx_import of a graph onnx_read holds, on its own bytes; the reader's
    status when it refused the file."""
    var gp = onnx_graph(h)
    var res = OnnxImport()
    if gp[].status == ONNX_PROBLEMS:
        res.status = IMPORT_PROBLEMS
        for i in range(len(gp[].problems)):  # cpu-route: model file parsing (the problems found)
            ref q = gp[].problems[i]
            res.problems.append(_Found(i, gp[].st.text(q.name), q.op >= 0,
                                       gp[].st.text(q.op) if q.op >= 0 else String(""), gp[].st.text(q.reason)))
        return res^
    if gp[].status != ONNX_OK:
        res.status = IMPORT_READ_FAILED
        res.read_status = gp[].status
        res.message = gp[].message
        res.missing = gp[].missing
        return res^
    return onnx_import[E, KIND](h, sid, names, flat, onnx_buffers(h), src)


def onnx_import_file[E: Exec & Movable & Deinitable, KIND: Int](
    path: String, sid: Int, names: List[String], flat: List[Int], src: String,
) raises -> OnnxImport:
    """Read the ONNX model at `path`, then `onnx_import_bytes` on its bytes;
    they are released before it returns."""
    var body = List[UInt8]()
    var message = String("")
    var missing = False
    if not onnx_file_bytes(path, body, message, missing):
        var refused = OnnxImport()
        refused.status = IMPORT_READ_FAILED
        refused.read_status = ONNX_CANNOT_OPEN
        refused.message = message^
        refused.missing = missing
        return refused^
    return onnx_import_bytes[E, KIND](Span(body), path, sid, names, flat, src)


def onnx_import_bytes[E: Exec & Movable & Deinitable, KIND: Int](
    model: Span[UInt8, _], path: String, sid: Int, names: List[String], flat: List[Int], src: String,
) raises -> OnnxImport:
    """Import the ONNX model whose whole file is `model` into inference
    session `sid` in one call (this module's docstring): THE ONE BODY of an
    import from a file (`path` names it, for its external data files) and
    from bytes the caller holds (`path` ""). The bytes are read in place,
    borrowed for the call; the graph is released before it returns."""
    var h = onnx_read_lent(model, path)
    try:
        var res = _import_read[E, KIND](h, sid, names, flat, src)
        onnx_close(h)
        _ = model  # the graph under `h` read the caller's bytes until here
        return res^
    except e:
        var msg = String(e)
        onnx_close(h)  # a handle already closed is a no-op
        raise Error(msg)

# TOMBSTONE: onnx_from_words (the torch.export GraphIR to a graph handle) deleted 2026-10-22 by lane
# purge-user-objects with the torch.export reader; import a torch model as an ONNX file instead.
