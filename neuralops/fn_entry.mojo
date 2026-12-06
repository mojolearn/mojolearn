# SPDX-License-Identifier: Apache-2.0
"""THE NEURALOPS FUNCTIONS' TYPED ENTRY (lane P3-F4 FN-SIGNAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
RUN the door sequences"): the work bindings/neuralops_door.mojo `x_neuralops_prepare` / `x_neuralops_finish` do
around RUN, moved into core, Python-free, for the 16 public functions of `mojolearn.neuralops`: the refusals in the
door's words and order, the edge and molecule admission (every index checked once, split over the host's cores, as
the door's `_first_refused`), the program (neuralops/no_plan.mojo `no_build_*`, the door's own builders: called, never
copied), RUN on the column's table "mojolearn.neuralops.v1" (operation 0 over the program words:
neuralops/host/native_entry.mojo, neuralops/native_entry.mojo), the outputs in the door's creation order. The generic
C function call reaches it through core/function_rows_f4.mojo; the Python door keeps its own sequence until the
Python pass, which switches `_gcn` .. `_deeponet` to this entry (with an allocator that makes the new Arrays) and
deletes them.

  0 gcn_conv  1 gcn_conv_backward  2 sage_conv  3 sage_conv_backward  4 gat_conv  5 gat_conv_backward  6 gin_conv
  7 gin_conv_backward  8 mpnn  9 mpnn_backward  10 spectral_conv1d  11 spectral_conv1d_backward  12 spectral_conv2d
  13 spectral_conv2d_backward  14 deeponet  15 deeponet_backward

C FORMS OF PYTHON VALUES (core/schema/functions/neuralops.json says the same; SHARED NEED X6):
  - mpnn's `graph` (mojolearn.chem.read_smiles's record) is its eight int columns as arrays (atom_ptr, atomic_num,
    formal_charge, is_aromatic, num_hs, bond_begin, bond_end, bond_type); its `params` dict is the 18 arrays named
    after the state_dict keys with '.' as '_' (lin0_weight, ..., lin2_bias); mpnn_backward's gradients are 18 results
    of those names;
  - deeponet's four lists of arrays are four float32 blocks (each layer's C-order words one after another) with
    `branch_dims` / `trunk_dims` (the layer widths, the input's first); deeponet_backward's four lists come back the
    same way, its bias gradient as a rank-0 result;
  - a backward's absent bias gradient (bias=False) is an output not allocated (Python's None).

THE REQUEST (descriptor; borrowed until return):
  addresses (NEURALOPS_FN_ADDRESSES): 0 grad_out, 1 x / u / (mpnn: unused), 2 edge_index (int32) / y (deeponet),
    3 the column's neuralops table (the route row's companion), 4 the output allocator, 5 .. 9 the layer's parameters
    (gcn: weight, bias, edge_weight; sage: lin_l_weight, lin_l_bias, lin_r_weight; gat: weight, att_src, att_dst,
    bias; gin: weight1, bias1, weight2, bias2; spectral: weight; deeponet: branch_weights, branch_biases,
    trunk_weights, trunk_biases), 5 .. 22 mpnn's 18 parameters in state_dict order, 23 .. 30 mpnn's eight graph
    columns (int32); deeponet's branch_dims and trunk_dims at 23 and 24 (float64 words)
  ints (NEURALOPS_FN_INTS): 9 s .. 9 s + 8 the shape pack of address slot s (s = 0 .. 30); then 279 bias (a
    backward's bool), 280 improved, 281 add_self_loops, 282 normalize, 283 heads, 284 concat, 285 steps, 286
    processing_steps, 287 aggr (0 add, 1 mean), 288 activation (NO_ACT_RELU / NO_ACT_TANH), 289 branch_dims' count,
    290 trunk_dims' count
  floats (NEURALOPS_FN_FLOATS): 0 negative_slope, 1 eps, 2 deeponet's bias
THE RESULT: 0. The outputs are sized (core/function_output_alloc.mojo), in each function's schema order.

CARE: per call, as the door: the casts the call makes, the index checks over the host's cores, the program built once,
ONE RUN, the outputs allocated once. State: none.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.fn_entry_kit import FnArray, fn_array, fn_numbers, fn_table_call, fn_shape_text, FnIntPtr, FnF64Ptr
from core.function_output_alloc import fn_output_alloc
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from chem.graph import elem_slot
from neuralops.native_abi import NEURALOPS_OP_RUN_WORDS
from neuralops.no_body import NO_ACT_RELU, NO_ACT_TANH
from neuralops.no_plan import (
    NoProgram, NoGraphIds, NoMolIds, NoMpnnShape, NO_MPNN_PARAMS, NO_NONE, NO_LOOPS_KEEP,
    no_graph_steps, no_build_gcn, no_build_gcn_backward, no_build_sage, no_build_sage_backward,
    no_build_gat, no_build_gat_backward, no_build_gin, no_build_gin_backward, no_build_mpnn, no_build_mpnn_backward,
    no_build_spectral, no_build_spectral_backward, no_build_spectral2d, no_build_spectral2d_backward,
    no_build_deeponet, no_build_deeponet_backward, no_gcn_loops, no_gcn_fill, no_gat_loops, no_gin_one_eps,
)

comptime NEURALOPS_FN_ABI = "mojolearn.neuralops.functions.v1"
comptime NEURALOPS_FN_OPERATION_COUNT = 16
comptime NEURALOPS_FN_OPERATIONS = "0 gcn_conv -;1 gcn_conv_backward -;2 sage_conv -;3 sage_conv_backward -;4 gat_conv -;5 gat_conv_backward -;6 gin_conv -;7 gin_conv_backward -;8 mpnn -;9 mpnn_backward -;10 spectral_conv1d -;11 spectral_conv1d_backward -;12 spectral_conv2d -;13 spectral_conv2d_backward -;14 deeponet -;15 deeponet_backward -"
comptime NEURALOPS_FN_ADDRESSES = 31
comptime NEURALOPS_FN_INTS = 291
comptime NEURALOPS_FN_FLOATS = 3

comptime _OP_GCN = 0
comptime _OP_GCN_BACKWARD = 1
comptime _OP_SAGE = 2
comptime _OP_SAGE_BACKWARD = 3
comptime _OP_GAT = 4
comptime _OP_GAT_BACKWARD = 5
comptime _OP_GIN = 6
comptime _OP_GIN_BACKWARD = 7
comptime _OP_MPNN = 8
comptime _OP_MPNN_BACKWARD = 9
comptime _OP_SPECTRAL = 10
comptime _OP_SPECTRAL_BACKWARD = 11
comptime _OP_SPECTRAL2D = 12
comptime _OP_SPECTRAL2D_BACKWARD = 13
comptime _OP_DEEPONET = 14
comptime _OP_DEEPONET_BACKWARD = 15

comptime _A_GRAD = 0
comptime _A_X = 1
comptime _A_EDGES = 2
comptime _A_TABLE = 3
comptime _A_ALLOC = 4
comptime _A_P0 = 5
comptime _A_GRAPH = 23
comptime _A_BDIMS = 23
comptime _A_TDIMS = 24
comptime _Q_BIAS = 279
comptime _Q_IMPROVED = 280
comptime _Q_LOOPS = 281
comptime _Q_NORMALIZE = 282
comptime _Q_HEADS = 283
comptime _Q_CONCAT = 284
comptime _Q_STEPS = 285
comptime _Q_S2S = 286
comptime _Q_AGGR = 287
comptime _Q_ACT = 288
comptime _Q_NB = 289
comptime _Q_NT = 290
comptime _F_SLOPE = 0
comptime _F_EPS = 1
comptime _F_BIAS = 2

#: The largest word count of one buffer (every index is an Int32 kernel argument; the door's _MAX_WORDS).
comptime _MAX_WORDS = 1 << 30
#: The longest channel dot a step folds (the door's _MAX_CHANNELS).
comptime _MAX_CHANNELS = 1 << 20
comptime _CHECK_RANGE = 0
comptime _CHECK_ELEMENT = 1
comptime _CHECK_RISING = 2

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _name(op: Int) -> String:
    if op == _OP_GCN:
        return "gcn_conv"
    if op == _OP_GCN_BACKWARD:
        return "gcn_conv_backward"
    if op == _OP_SAGE:
        return "sage_conv"
    if op == _OP_SAGE_BACKWARD:
        return "sage_conv_backward"
    if op == _OP_GAT:
        return "gat_conv"
    if op == _OP_GAT_BACKWARD:
        return "gat_conv_backward"
    if op == _OP_GIN:
        return "gin_conv"
    if op == _OP_GIN_BACKWARD:
        return "gin_conv_backward"
    if op == _OP_MPNN:
        return "mpnn"
    if op == _OP_MPNN_BACKWARD:
        return "mpnn_backward"
    if op == _OP_SPECTRAL:
        return "spectral_conv1d"
    if op == _OP_SPECTRAL_BACKWARD:
        return "spectral_conv1d_backward"
    if op == _OP_SPECTRAL2D:
        return "spectral_conv2d"
    if op == _OP_SPECTRAL2D_BACKWARD:
        return "spectral_conv2d_backward"
    if op == _OP_DEEPONET:
        return "deeponet"
    return "deeponet_backward"


def _where(fname: String) -> String:
    return "mojolearn.neuralops." + fname + ": "


def _need(ok: Bool, fname: String, text: String) raises:
    if not ok:
        raise Error("ValueError: " + _where(fname) + text)


def _arr(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String, rank: Int) raises -> FnArray:
    """`_admit`: the array at address `slot` (shape pack 9 slot), of `rank` axes (-1: any), at most 2**30 words."""
    var x = fn_array(a, q, slot, 9 * slot, -1)
    if rank >= 0 and x.rank() != rank:
        raise Error("ValueError: " + _where(fname) + name + " must have " + String(rank) + " axes, got shape "
                    + fn_shape_text(x.dims))
    if x.count() > _MAX_WORDS:
        raise Error("ValueError: " + _where(fname) + name + " has more than 2**30 words")
    return x^


def _shape_is(x: FnArray, r: Int, c: Int) -> Bool:
    return x.rank() == 2 and x.dims[0] == r and x.dims[1] == c


def _node_input(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String) raises -> FnArray:
    var x = _arr(a, q, slot, name, fname, 2)
    _need(x.dims[0] >= 1 and x.dims[1] >= 1 and x.dims[1] <= _MAX_CHANNELS, fname,
          name + " must be (nodes, channels) with at least one of each, got " + fn_shape_text(x.dims))
    return x^


def _weight(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String, rows: Int, cols: Int) raises -> FnArray:
    var w = _arr(a, q, slot, name, fname, -1)
    _need(_shape_is(w, rows, cols), fname, name + " must have shape (" + String(rows) + ", " + String(cols)
          + "), got " + fn_shape_text(w.dims))
    return w^


def _vector(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String, length: Int) raises -> FnArray:
    var v = _arr(a, q, slot, name, fname, -1)
    _need(v.count() == length, fname, name + " must have " + String(length) + " entries, got "
          + fn_shape_text(v.dims))
    return v^


def _first_refused(addr: Int, count: Int, check: Int, lo: Int, hi: Int) -> Int:
    """The door's `_first_refused`: the smallest k < count whose int32 word the check refuses, or -1; each task walks
    its own contiguous range in order, the smallest refused index wins (the serial walk's answer)."""
    if count <= 0:
        return -1
    var tasks = host_predict_task_count_work(count, count)
    var chunk = host_predict_chunk(count, tasks)
    var first = List[Int](length=tasks, fill=-1)
    var fa = Int(first.unsafe_ptr())

    def _walk(t: Int) {imm addr, imm count, imm check, imm lo, imm hi, imm chunk, imm fa}:
        var ip = _I32P(unsafe_from_address=addr)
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
    _ = len(first)  # written through `fa` by the tasks
    return found


struct _Call(Movable):
    """One call's program, its pad words (an empty int array's address, never read) and the output count."""
    var p: NoProgram
    var pad: List[Int32]

    def __init__(out self):
        self.p = NoProgram()
        self.pad = List[Int32](length=4, fill=Int32(0))


def _output(a: FnIntPtr, mut c: _Call, which: Int, var shape: List[Int]) raises -> Int:
    """`_output`: sized output `which` of `shape`, the program's output id."""
    var count = 1
    for k in range(len(shape)):  # small-loop(the output's axes)
        count *= shape[k]
    var address = fn_output_alloc(a[_A_ALLOC], which, shape)
    return c.p.output(count, address)


def _run(a: FnIntPtr, c: _Call) raises:
    """RUN: operation 0 of the column's neuralops table over the program words."""
    var words = c.p.words()
    _ = fn_table_call(a[_A_TABLE], NEURALOPS_OP_RUN_WORDS, [Int(words.unsafe_ptr())], [len(words)], List[Float64]())
    _ = len(words)  # read through its address above
    _ = len(c.pad)


def _graph(a: FnIntPtr, q: FnIntPtr, n: Int, fname: String, loops: Int, weight_slot: Int, fill: Float32,
           mut c: _Call) raises -> NoGraphIds:
    """`_graph`: edge_index (2, E) int32, each index checked against the node count; edge_weight (E,) float32 at
    address `weight_slot` (-1: the function has none) or None."""
    var view = _arr(a, q, _A_EDGES, "edge_index", fname, 2)
    _need(view.dims[0] == 2, fname, "edge_index must have shape (2, E), got " + fn_shape_text(view.dims))
    var e = view.dims[1]
    var addr = view.address if e > 0 else Int(c.pad.unsafe_ptr())
    var k = _first_refused(addr, 2 * e, _CHECK_RANGE, 0, n)
    if k >= 0:
        var v = Int(_I32P(unsafe_from_address=addr)[k])
        raise Error("ValueError: " + _where(fname) + "edge " + String(k % e) + " names node " + String(v)
                    + "; the graph has " + String(n) + " nodes")
    var ei = c.p.ints(2 * e, addr)
    var w_in = NO_NONE
    if weight_slot >= 0 and a[weight_slot] != 0:
        var wb = _arr(a, q, weight_slot, "edge_weight", fname, 1)
        _need(wb.dims[0] == e, fname, "edge_weight has " + String(wb.dims[0]) + " entries; edge_index has "
              + String(e) + " edges")
        w_in = c.p.input(e, wb.address if e > 0 else Int(c.pad.unsafe_ptr()))
    return no_graph_steps(c.p, n, e, ei, loops, w_in, fill)


def _float_ok(v: Float64, name: String, fname: String) raises -> Float64:
    """`_float`'s finiteness refusal (the schema refuses a bool or a non-number in the door's words)."""
    if not (v - v == 0.0):
        raise Error("ValueError: " + _where(fname) + name + " must be finite, got " + String(v))
    return v


# ---------------------------------------------------------------- the graph convolutions


def _gcn(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_gcn`: forward y (sized 0); backward dx (0), dweight (1), dbias (2, only with bias=True)."""
    var fname = _name(_OP_GCN_BACKWARD if back else _OP_GCN)
    var x = _node_input(a, q, _A_X, "x", fname)
    var n = x.dims[0]
    var fin = x.dims[1]
    var w0 = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w0.rank() == 2 and w0.dims[1] == fin and w0.dims[0] >= 1, fname,
          "weight must have shape (out_channels, " + String(fin) + "), got " + fn_shape_text(w0.dims))
    var fout = w0.dims[0]
    var improved = q[_Q_IMPROVED] != 0
    var normalize = q[_Q_NORMALIZE] != 0
    var loops = no_gcn_loops(q[_Q_LOOPS] != 0, normalize)
    var c = _Call()
    var g = _graph(a, q, n, fname, loops, _A_P0 + 2, no_gcn_fill(improved), c)
    var xi = c.p.input(n * fin, x.address)
    var wi = c.p.input(fout * fin, w0.address)
    if not back:
        var bi = NO_NONE
        if a[_A_P0 + 1] != 0:
            var bv = _vector(a, q, _A_P0 + 1, "bias", fname, fout)
            bi = c.p.input(fout, bv.address)
        var y = _output(a, c, 0, [n, fout])
        no_build_gcn(c.p, g, n, xi, wi, bi, y, fin, fout, normalize)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        _need(_shape_is(go, n, fout), fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
              + "), got " + fn_shape_text(go.dims))
        var gi = c.p.input(n * fout, go.address)
        var dx = _output(a, c, 0, [n, fin])
        var dw = _output(a, c, 1, [fout, fin])
        var db = NO_NONE
        if q[_Q_BIAS] != 0:
            db = _output(a, c, 2, [fout])
        no_build_gcn_backward(c.p, g, n, gi, xi, wi, dx, dw, db, fin, fout, normalize)
    _run(a, c)


def _sage(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_sage`: forward y (0); backward dx (0), dlin_l_weight (1), dlin_l_bias (2, with bias=True), dlin_r_weight (3)."""
    var fname = _name(_OP_SAGE_BACKWARD if back else _OP_SAGE)
    var x = _node_input(a, q, _A_X, "x", fname)
    var n = x.dims[0]
    var fin = x.dims[1]
    var wl0 = _arr(a, q, _A_P0, "lin_l_weight", fname, -1)
    _need(wl0.rank() == 2 and wl0.dims[1] == fin and wl0.dims[0] >= 1, fname,
          "lin_l_weight must have shape (out_channels, " + String(fin) + "), got " + fn_shape_text(wl0.dims))
    var fout = wl0.dims[0]
    var c = _Call()
    var g = _graph(a, q, n, fname, NO_LOOPS_KEEP, -1, Float32(1), c)
    var xi = c.p.input(n * fin, x.address)
    var wli = c.p.input(fout * fin, wl0.address)
    var wr = _weight(a, q, _A_P0 + 2, "lin_r_weight", fname, fout, fin)
    var wri = c.p.input(fout * fin, wr.address)
    if not back:
        var bi = NO_NONE
        if a[_A_P0 + 1] != 0:
            var bv = _vector(a, q, _A_P0 + 1, "lin_l_bias", fname, fout)
            bi = c.p.input(fout, bv.address)
        var y = _output(a, c, 0, [n, fout])
        no_build_sage(c.p, g, n, xi, wli, bi, wri, y, fin, fout)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        _need(_shape_is(go, n, fout), fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
              + "), got " + fn_shape_text(go.dims))
        var gi = c.p.input(n * fout, go.address)
        var dx = _output(a, c, 0, [n, fin])
        var dwl = _output(a, c, 1, [fout, fin])
        var dbl = NO_NONE
        if q[_Q_BIAS] != 0:
            dbl = _output(a, c, 2, [fout])
        var dwr = _output(a, c, 3, [fout, fin])
        no_build_sage_backward(c.p, g, n, gi, xi, wli, wri, dx, dwl, dbl, dwr, fin, fout)
    _run(a, c)


def _gat(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, back: Bool) raises:
    """`_gat`: forward y (0); backward dx (0), dweight (1), datt_src (2), datt_dst (3), dbias (4, with bias=True).
    Parameters at 5 weight, 6 att_src, 7 att_dst, 8 bias (forward)."""
    var fname = _name(_OP_GAT_BACKWARD if back else _OP_GAT)
    var x = _node_input(a, q, _A_X, "x", fname)
    var n = x.dims[0]
    var fin = x.dims[1]
    var heads = q[_Q_HEADS]
    if heads < 1:
        raise Error("ValueError: " + _where(fname) + "heads must be >= 1, got " + String(heads))
    var concat = q[_Q_CONCAT] != 0
    var slope = _float_ok(f[_F_SLOPE], "negative_slope", fname)
    _need(slope >= 0.0, fname, "negative_slope must be >= 0, got " + String(slope))
    var loops = no_gat_loops(q[_Q_LOOPS] != 0)
    var w0 = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w0.rank() == 2 and w0.dims[1] == fin and w0.dims[0] >= heads and w0.dims[0] % heads == 0, fname,
          "weight must have shape (heads * out_channels, " + String(fin) + "), got " + fn_shape_text(w0.dims))
    var hw = w0.dims[0]
    var width = hw // heads
    var att_s = _vector(a, q, _A_P0 + 1, "att_src", fname, hw)
    var att_d = _vector(a, q, _A_P0 + 2, "att_dst", fname, hw)
    var c = _Call()
    var g = _graph(a, q, n, fname, loops, -1, Float32(1), c)
    var xi = c.p.input(n * fin, x.address)
    var wi = c.p.input(hw * fin, w0.address)
    var asi = c.p.input(hw, att_s.address)
    var adi = c.p.input(hw, att_d.address)
    var out_w = hw if concat else width
    var slope32 = Float32(slope)
    if not back:
        var bi = NO_NONE
        if a[_A_P0 + 3] != 0:
            var bv = _vector(a, q, _A_P0 + 3, "bias", fname, out_w)
            bi = c.p.input(out_w, bv.address)
        var y = _output(a, c, 0, [n, out_w])
        no_build_gat(c.p, g, n, xi, wi, asi, adi, bi, y, fin, heads, width, concat, slope32)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        _need(_shape_is(go, n, out_w), fname, "grad_out must have shape (" + String(n) + ", " + String(out_w)
              + "), got " + fn_shape_text(go.dims))
        var gi = c.p.input(n * out_w, go.address)
        var dx = _output(a, c, 0, [n, fin])
        var dw = _output(a, c, 1, [hw, fin])
        var das = _output(a, c, 2, [1, heads, width])
        var dad = _output(a, c, 3, [1, heads, width])
        var db = NO_NONE
        if q[_Q_BIAS] != 0:
            db = _output(a, c, 4, [out_w])
        no_build_gat_backward(c.p, g, n, gi, xi, wi, asi, adi, dx, dw, das, dad, db, fin, heads, width, concat, slope32)
    _run(a, c)


def _gin(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, back: Bool) raises:
    """`_gin`: forward y (0); backward dx (0), dweight1 (1), dbias1 (2), dweight2 (3), dbias2 (4). Parameters at 5
    weight1, 6 bias1, 7 weight2, 8 bias2 (forward)."""
    var fname = _name(_OP_GIN_BACKWARD if back else _OP_GIN)
    var x = _node_input(a, q, _A_X, "x", fname)
    var n = x.dims[0]
    var fin = x.dims[1]
    var w1 = _arr(a, q, _A_P0, "weight1", fname, -1)
    _need(w1.rank() == 2 and w1.dims[1] == fin and w1.dims[0] >= 1, fname,
          "weight1 must have shape (hidden, " + String(fin) + "), got " + fn_shape_text(w1.dims))
    var hidden = w1.dims[0]
    var b1 = _vector(a, q, _A_P0 + 1, "bias1", fname, hidden)
    var w2 = _arr(a, q, _A_P0 + 2, "weight2", fname, -1)
    _need(w2.rank() == 2 and w2.dims[1] == hidden and w2.dims[0] >= 1, fname,
          "weight2 must have shape (out_channels, " + String(hidden) + "), got " + fn_shape_text(w2.dims))
    var fout = w2.dims[0]
    var eps = _float_ok(f[_F_EPS], "eps", fname)
    var one_eps = no_gin_one_eps(eps)
    var c = _Call()
    var g = _graph(a, q, n, fname, NO_LOOPS_KEEP, -1, Float32(1), c)
    var xi = c.p.input(n * fin, x.address)
    var w1i = c.p.input(hidden * fin, w1.address)
    var b1i = c.p.input(hidden, b1.address)
    var w2i = c.p.input(fout * hidden, w2.address)
    if not back:
        var b2 = _vector(a, q, _A_P0 + 3, "bias2", fname, fout)
        var b2i = c.p.input(fout, b2.address)
        var y = _output(a, c, 0, [n, fout])
        no_build_gin(c.p, g, n, xi, w1i, b1i, w2i, b2i, y, fin, hidden, fout, one_eps)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        _need(_shape_is(go, n, fout), fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
              + "), got " + fn_shape_text(go.dims))
        var gi = c.p.input(n * fout, go.address)
        var dx = _output(a, c, 0, [n, fin])
        var dw1 = _output(a, c, 1, [hidden, fin])
        var db1 = _output(a, c, 2, [hidden])
        var dw2 = _output(a, c, 3, [fout, hidden])
        var db2 = _output(a, c, 4, [fout])
        no_build_gin_backward(c.p, g, n, gi, xi, w1i, b1i, w2i, dx, dw1, db1, dw2, db2, fin, hidden, fout, one_eps)
    _run(a, c)


# ---------------------------------------------------------------- the message-passing network


def _mpnn_key(k: Int) -> String:
    """The parameter names (PyTorch Geometric's state_dict keys), in the order of neuralops/no_plan.mojo MP_*."""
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
    """The shape parameter k must have for hidden width h and o outputs (the door's `_mpnn_shape`)."""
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


def _graph_column(a: FnIntPtr, q: FnIntPtr, k: Int, name: String, fname: String, length: Int,
                  mut c: _Call) raises -> FnArray:
    """`_int_field`: graph column k (address _A_GRAPH + k, int32), one-dimensional, of `length` entries (-1: any)."""
    var col = _arr(a, q, _A_GRAPH + k, name, fname, 1)
    if length >= 0:
        _need(col.dims[0] == length, fname, "graph." + name + " has " + String(col.dims[0]) + " entries, expected "
              + String(length))
    if col.dims[0] == 0:
        col.address = Int(c.pad.unsafe_ptr())  # an empty column names the pad words (never read)
    return col^


def _mpnn(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_mpnn`: forward y (0, (molecules, out_features)); backward the 18 parameters' gradients (0 .. 17, the
    state_dict order)."""
    var fname = _name(_OP_MPNN_BACKWARD if back else _OP_MPNN)
    var steps = q[_Q_STEPS]
    if steps < 0:
        raise Error("ValueError: " + _where(fname) + "steps must be >= 0, got " + String(steps))
    var s2s = q[_Q_S2S]
    if s2s < 0:
        raise Error("ValueError: " + _where(fname) + "processing_steps must be >= 0, got " + String(s2s))
    var c = _Call()
    var ap = _graph_column(a, q, 0, "atom_ptr", fname, -1, c)
    var m = ap.dims[0] - 1
    _need(m >= 1, fname, "the graph has no molecules")
    var z = _graph_column(a, q, 1, "atomic_num", fname, -1, c)
    var atoms = z.dims[0]
    _need(atoms >= 1, fname, "the graph has no atoms")
    var chg = _graph_column(a, q, 2, "formal_charge", fname, atoms, c)
    var arom = _graph_column(a, q, 3, "is_aromatic", fname, atoms, c)
    var hs = _graph_column(a, q, 4, "num_hs", fname, atoms, c)
    var begin = _graph_column(a, q, 5, "bond_begin", fname, -1, c)
    var nb = begin.dims[0]
    var ends = _graph_column(a, q, 6, "bond_end", fname, nb, c)
    var bt = _graph_column(a, q, 7, "bond_type", fname, nb, c)
    var app = _I32P(unsafe_from_address=ap.address)
    _need(Int(app[0]) == 0 and Int(app[m]) == atoms, fname, "atom_ptr must run from 0 to the atom count")
    var bad_mol = _first_refused(ap.address, m, _CHECK_RISING, 0, 0)
    if bad_mol >= 0:
        _need(False, fname, "atom_ptr must not decrease (molecule " + String(bad_mol) + ")")
    var bad_atom = _first_refused(z.address, atoms, _CHECK_ELEMENT, 0, 0)
    if bad_atom >= 0:
        raise Error("ValueError: " + _where(fname) + "atom " + String(bad_atom) + " has atomic number "
                    + String(Int(_I32P(unsafe_from_address=z.address)[bad_atom])) + ", which the atom features do not "
                    + "name")
    if nb > 0:
        var bad_u = _first_refused(begin.address, nb, _CHECK_RANGE, 0, atoms)
        var bad_v = _first_refused(ends.address, nb, _CHECK_RANGE, 0, atoms)
        var bad_bond = bad_u if bad_v < 0 or (bad_u >= 0 and bad_u < bad_v) else bad_v
        if bad_bond >= 0:
            _need(False, fname, "bond " + String(bad_bond) + " names an atom outside the batch")
    var ids = List[Int]()
    var shapes = List[List[Int]]()
    for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters
        var w = _arr(a, q, _A_P0 + key, _mpnn_key(key), fname, -1)
        ids.append(c.p.input(w.count(), w.address))
        shapes.append(w.dims.copy())
    _need(len(shapes[0]) == 2 and shapes[0][1] == 16 and shapes[0][0] >= 1, fname,
          "lin0.weight must have shape (hidden, 16), got " + fn_shape_text(shapes[0]))
    var hidden = shapes[0][0]
    _need(len(shapes[16]) == 2 and shapes[16][1] == hidden and shapes[16][0] >= 1, fname,
          "lin2.weight must have shape (out_features, " + String(hidden) + "), got " + fn_shape_text(shapes[16]))
    var out_f = shapes[16][0]
    for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters
        var want = _mpnn_shape(key, hidden, out_f)
        var same = len(want) == len(shapes[key])
        if same:
            for d in range(len(want)):  # small-loop(the axes)
                if want[d] != shapes[key][d]:
                    same = False
        _need(same, fname, _mpnn_key(key) + " must have shape " + fn_shape_text(want) + ", got "
              + fn_shape_text(shapes[key]))
    var mol = NoMolIds(c.p.ints(m + 1, ap.address), c.p.ints(atoms, z.address), c.p.ints(atoms, chg.address),
                       c.p.ints(atoms, arom.address), c.p.ints(atoms, hs.address), c.p.ints(nb, begin.address),
                       c.p.ints(nb, ends.address), c.p.ints(nb, bt.address), m, atoms, nb)
    var sh = NoMpnnShape(hidden, out_f, steps, s2s, q[_Q_AGGR] == 1)
    if not back:
        var y = _output(a, c, 0, [m, out_f])
        no_build_mpnn(c.p, mol, ids, sh, y)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 2)
        _need(_shape_is(go, m, out_f), fname, "grad_out must have shape (" + String(m) + ", " + String(out_f)
              + "), got " + fn_shape_text(go.dims))
        var gi = c.p.input(m * out_f, go.address)
        var gids = List[Int]()
        for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters (their gradients)
            gids.append(_output(a, c, key, _mpnn_shape(key, hidden, out_f)))
        no_build_mpnn_backward(c.p, mol, ids, gids, sh, gi)
    _run(a, c)


# ---------------------------------------------------------------- the spectral convolutions and DeepONet


def _spectral(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_spectral`: forward y (0); backward dx (0), dweight (1)."""
    var fname = _name(_OP_SPECTRAL_BACKWARD if back else _OP_SPECTRAL)
    var x = _arr(a, q, _A_X, "x", fname, 3)
    var batch = x.dims[0]
    var cin = x.dims[1]
    var n = x.dims[2]
    _need(batch >= 1 and cin >= 1 and n >= 2, fname, "x must be (batch, in_channels, points) with at least 2 points, "
          + "got " + fn_shape_text(x.dims))
    var w = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w.rank() == 4 and w.dims[0] == cin and w.dims[3] == 2 and w.dims[1] >= 1 and w.dims[2] >= 1, fname,
          "weight must have shape (" + String(cin) + ", out_channels, modes, 2), got " + fn_shape_text(w.dims))
    var cout = w.dims[1]
    var modes = w.dims[2]
    _need(modes <= n // 2, fname, "modes (" + String(modes) + ") must be at most points // 2 (" + String(n // 2)
          + ")")
    var c = _Call()
    var xi = c.p.input(batch * cin * n, x.address)
    var wi = c.p.input(cin * cout * modes * 2, w.address)
    if not back:
        var y = _output(a, c, 0, [batch, cout, n])
        no_build_spectral(c.p, xi, wi, y, batch, cin, cout, n, modes)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 3)
        _need(go.dims[0] == batch and go.dims[1] == cout and go.dims[2] == n, fname,
              "grad_out must have shape (" + String(batch) + ", " + String(cout) + ", " + String(n) + "), got "
              + fn_shape_text(go.dims))
        var gi = c.p.input(batch * cout * n, go.address)
        var dx = _output(a, c, 0, [batch, cin, n])
        var dw = _output(a, c, 1, [cin, cout, modes, 2])
        no_build_spectral_backward(c.p, gi, xi, wi, dx, dw, batch, cin, cout, n, modes)
    _run(a, c)


def _spectral2d(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_spectral2d`: forward y (0); backward dx (0), dweight (1)."""
    var fname = _name(_OP_SPECTRAL2D_BACKWARD if back else _OP_SPECTRAL2D)
    var x = _arr(a, q, _A_X, "x", fname, 4)
    var batch = x.dims[0]
    var cin = x.dims[1]
    var hh = x.dims[2]
    var ww = x.dims[3]
    _need(batch >= 1 and cin >= 1 and hh >= 2 and ww >= 2, fname, "x must be (batch, in_channels, height, width) "
          + "with at least 2 points on each axis, got " + fn_shape_text(x.dims))
    var w = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w.rank() == 5 and w.dims[0] == cin and w.dims[4] == 2 and w.dims[1] >= 1 and w.dims[2] >= 2
          and w.dims[2] % 2 == 0 and w.dims[3] >= 1, fname, "weight must have shape (" + String(cin)
          + ", out_channels, 2 * modes1, modes2, 2), got " + fn_shape_text(w.dims))
    var cout = w.dims[1]
    var m1 = w.dims[2] // 2
    var m2 = w.dims[3]
    _need(2 * m1 <= hh, fname, "2 * modes1 (" + String(2 * m1) + ") must be at most the height (" + String(hh) + ")")
    _need(m2 <= ww // 2, fname, "modes2 (" + String(m2) + ") must be at most width // 2 (" + String(ww // 2) + ")")
    var c = _Call()
    var xi = c.p.input(x.count(), x.address)
    var wi = c.p.input(w.count(), w.address)
    if not back:
        var y = _output(a, c, 0, [batch, cout, hh, ww])
        no_build_spectral2d(c.p, xi, wi, y, batch, cin, cout, hh, ww, m1, m2)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 4)
        _need(go.dims[0] == batch and go.dims[1] == cout and go.dims[2] == hh and go.dims[3] == ww, fname,
              "grad_out must have shape (" + String(batch) + ", " + String(cout) + ", " + String(hh) + ", "
              + String(ww) + "), got " + fn_shape_text(go.dims))
        var gi = c.p.input(go.count(), go.address)
        var dx = _output(a, c, 0, [batch, cin, hh, ww])
        var dw = _output(a, c, 1, [cin, cout, 2 * m1, m2, 2])
        no_build_spectral2d_backward(c.p, gi, xi, wi, dx, dw, batch, cin, cout, hh, ww, m1, m2)
    _run(a, c)


def _dims(a: FnIntPtr, q: FnIntPtr, slot: Int, count_slot: Int, name: String, fname: String) raises -> List[Int]:
    """A net's layer widths (`branch_dims` / `trunk_dims`: the input's first), at least two, each at least 1."""
    var words = fn_numbers(a[slot], q[count_slot])
    _need(len(words) >= 2, fname, name + " must hold the input width and at least one layer width")
    var out = List[Int]()
    for k in range(len(words)):  # small-loop(the net's layers)
        var d = Int(words[k])
        _need(d >= 1, fname, name + "[" + String(k) + "] must be at least 1, got " + String(d))
        out.append(d)
    return out^


def _layers(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String, dims: List[Int], weights: Bool,
            mut c: _Call, mut ids: List[Int]) raises:
    """`_layers` over the C form: the block at `slot` holds the net's weights ((dims[l + 1], dims[l]) each) or
    biases ((dims[l + 1],) each), one after another; each layer an input of the program."""
    var blk = _arr(a, q, slot, name, fname, -1)
    var want = 0
    for l in range(len(dims) - 1):  # small-loop(the net's layers)
        want += dims[l + 1] * (dims[l] if weights else 1)
    _need(blk.count() == want, fname, name + " holds " + String(blk.count()) + " words; the layer widths "
          + "give " + String(want))
    var at = blk.address
    for l in range(len(dims) - 1):  # driver-loop: over the net's layers
        var words = dims[l + 1] * (dims[l] if weights else 1)
        ids.append(c.p.input(words, at))
        at += 4 * words


def _deeponet(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, back: Bool) raises:
    """`_deeponet`: forward y (0, (batch, points)); backward d_branch_weights (0), d_branch_biases (1),
    d_trunk_weights (2), d_trunk_biases (3) (blocks in the layer order) and d_bias (4, rank 0). Blocks at 5 .. 8,
    the widths at 23 / 24 (C forms: module note)."""
    var fname = _name(_OP_DEEPONET_BACKWARD if back else _OP_DEEPONET)
    var u = _arr(a, q, _A_X, "u", fname, 2)
    var yq = _arr(a, q, _A_EDGES, "y", fname, 2)
    var batch = u.dims[0]
    var points = yq.dims[0]
    _need(batch >= 1 and points >= 1, fname, "u and y must hold at least one row each")
    var act = q[_Q_ACT]
    var c = _Call()
    var ui = c.p.input(u.count(), u.address)
    var yi = c.p.input(yq.count(), yq.address)
    var bdims = _dims(a, q, _A_BDIMS, _Q_NB, "branch_dims", fname)
    var tdims = _dims(a, q, _A_TDIMS, _Q_NT, "trunk_dims", fname)
    var bw = List[Int]()
    var bb = List[Int]()
    var tw = List[Int]()
    var tb = List[Int]()
    _layers(a, q, _A_P0, "branch_weights", fname, bdims, True, c, bw)
    _layers(a, q, _A_P0 + 1, "branch_biases", fname, bdims, False, c, bb)
    _layers(a, q, _A_P0 + 2, "trunk_weights", fname, tdims, True, c, tw)
    _layers(a, q, _A_P0 + 3, "trunk_biases", fname, tdims, False, c, tb)
    _need(bdims[0] == u.dims[1], fname, "branch_weights[0] takes " + String(bdims[0]) + " inputs; u has "
          + String(u.dims[1]) + " sensors")
    _need(tdims[0] == yq.dims[1], fname, "trunk_weights[0] takes " + String(tdims[0]) + " inputs; y has "
          + String(yq.dims[1]) + " coordinates")
    _need(bdims[len(bw)] == tdims[len(tw)], fname, "the branch net gives " + String(bdims[len(bw)])
          + " features and the trunk net " + String(tdims[len(tw)]) + "; they must agree")
    # the scalar bias as a one-word copy (its one rounding to float32 made here, as the door's)
    var bias_word = List[Float32](length=1, fill=Float32(_float_ok(f[_F_BIAS], "bias", fname)))
    var bi = c.p.input(1, Int(bias_word.unsafe_ptr()))
    if not back:
        var out = _output(a, c, 0, [batch, points])
        _ = no_build_deeponet(c.p, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, out, batch, points, act)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 2)
        _need(_shape_is(go, batch, points), fname, "grad_out must have shape (" + String(batch) + ", "
              + String(points) + "), got " + fn_shape_text(go.dims))
        var gi = c.p.input(batch * points, go.address)
        var dbw = _grad_blocks(a, c, 0, bdims, True)
        var dbb = _grad_blocks(a, c, 1, bdims, False)
        var dtw = _grad_blocks(a, c, 2, tdims, True)
        var dtb = _grad_blocks(a, c, 3, tdims, False)
        var dbias = _output(a, c, 4, List[Int]())
        no_build_deeponet_backward(c.p, gi, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, dbw, dbb, dtw, dtb, dbias, batch,
                                   points, act)
    _run(a, c)
    _ = len(bias_word)  # read through its address by the run above


def _grad_blocks(a: FnIntPtr, mut c: _Call, which: Int, dims: List[Int], weights: Bool) raises -> List[Int]:
    """One gradient block (sized `which`): every layer's gradient one after another, each an output of the
    program at its offset (the door's per-layer Arrays, in their order)."""
    var total = 0
    for l in range(len(dims) - 1):  # small-loop(the net's layers)
        total += dims[l + 1] * (dims[l] if weights else 1)
    var base = fn_output_alloc(a[_A_ALLOC], which, [total])
    var ids = List[Int]()
    var at = base
    for l in range(len(dims) - 1):  # driver-loop: over the net's layers (their gradients)
        var words = dims[l + 1] * (dims[l] if weights else 1)
        ids.append(c.p.output(words, at))
        at += 4 * words
    return ids^


def neuralops_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The neuralops functions' typed entry (module note)."""
    try:
        if (na != NEURALOPS_FN_ADDRESSES or np != NEURALOPS_FN_INTS or nf != NEURALOPS_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: neuralops function entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        if operation == _OP_GCN or operation == _OP_GCN_BACKWARD:
            _gcn(a, q, operation == _OP_GCN_BACKWARD)
        elif operation == _OP_SAGE or operation == _OP_SAGE_BACKWARD:
            _sage(a, q, operation == _OP_SAGE_BACKWARD)
        elif operation == _OP_GAT or operation == _OP_GAT_BACKWARD:
            _gat(a, q, f, operation == _OP_GAT_BACKWARD)
        elif operation == _OP_GIN or operation == _OP_GIN_BACKWARD:
            _gin(a, q, f, operation == _OP_GIN_BACKWARD)
        elif operation == _OP_MPNN or operation == _OP_MPNN_BACKWARD:
            _mpnn(a, q, operation == _OP_MPNN_BACKWARD)
        elif operation == _OP_SPECTRAL or operation == _OP_SPECTRAL_BACKWARD:
            _spectral(a, q, operation == _OP_SPECTRAL_BACKWARD)
        elif operation == _OP_SPECTRAL2D or operation == _OP_SPECTRAL2D_BACKWARD:
            _spectral2d(a, q, operation == _OP_SPECTRAL2D_BACKWARD)
        elif operation == _OP_DEEPONET or operation == _OP_DEEPONET_BACKWARD:
            _deeponet(a, q, f, operation == _OP_DEEPONET_BACKWARD)
        else:
            raise Error("RuntimeError: unknown neuralops function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
