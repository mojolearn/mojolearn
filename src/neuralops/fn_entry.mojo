# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEURALOPS FUNCTIONS' TYPED ENTRY (lane P3-F4 FN-SIGNAL, 2026-12-06; rewritten by audit P3-F4 onto the function
surface's settled mechanisms; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN the door sequences"): the work
bindings/neuralops_door.mojo `x_neuralops_prepare` / `x_neuralops_finish` do around RUN, moved into core, Python-free,
for the 16 public functions of `mojolearn.neuralops`: the refusals in the door's words and order, the edge and molecule
admission (every index checked once, split over the host's cores, as the door's `_first_refused`), the program
(neuralops/no_plan.mojo `no_build_*`, the door's own builders: called, never copied), RUN on the column's table
"mojolearn.neuralops.v1" (operation 0 over the program words: neuralops/host/native_entry.mojo,
neuralops/native_entry.mojo), the outputs in the door's creation order. The generic C function call reaches it through
image/function_rows_image.mojo; the Python door keeps its own sequence until the Python pass, which switches `_gcn` ..
`_deeponet` to this entry and deletes them (with the door's private `_first_refused`, of which `_first_refused` below
is the core copy).

  0 gcn_conv  1 gcn_conv_backward  2 sage_conv  3 sage_conv_backward  4 gat_conv  5 gat_conv_backward  6 gin_conv
  7 gin_conv_backward  8 mpnn  9 mpnn_backward  10 spectral_conv1d  11 spectral_conv1d_backward  12 spectral_conv2d
  13 spectral_conv2d_backward  14 deeponet  15 deeponet_backward  16 spectral_conv3d  17 spectral_conv3d_backward

PYTHON VALUES IN C: THE ARRAY LIST (audit-p3-f3a L1 = audit-p3-f8 R2-F8e', one form). mpnn's `graph` (the record of
mojolearn.chem.read_smiles) and `params` (a dict keyed by the state_dict names) are NAMED lists: the caller gives each
column / array under the key "graph.<name>" / "params.<name>" (e.g. "params.lin0.weight"); deeponet's four lists of
layer arrays are UNNAMED lists (the plain key, once per layer, in layer order). Every list is "any_rank": each item's
rank and extents come with it, so the door's per-item shape refusals are made in its words. mpnn_backward's RESULT
fields are named by the state_dict names (Python's dict keys); deeponet_backward's by the list and the layer
("branch_weights_0", ...) plus "grad_bias" (rank 0, Python's float); a backward's bias gradient with bias=False is no
field (Python's None).

THE REQUEST (descriptor; borrowed until return):
  addresses (NEURALOPS_FN_ADDRESSES): 0 grad_out, 1 x / u, 2 edge_index (int32) / y (deeponet), 3 the column's
    neuralops table (the route row's companion), 4 THIS ENTRY'S OWN FnResult (written into the entry's own copy of the
    address words; the call lends 0 there), 5 .. 8 the layer's parameters (gcn: weight, bias, edge_weight; sage:
    lin_l_weight, lin_l_bias, lin_r_weight; gat: weight, att_src, att_dst, bias; gin: weight1, bias1, weight2,
    bias2; spectral: weight), mpnn: 5 the `params` list's table, 6 the `graph` list's table; deeponet: 5 .. 8 the
    tables of branch_weights, branch_biases, trunk_weights, trunk_biases (each: word 0 the item count, then per item
    its address, cols, MOJOLEARN dtype, [named: its name's address and byte count], the address of its shape block
    [rank, extents])
  ints (NEURALOPS_FN_INTS): 9 s the rank (rank_pack) and 9 s + 1 .. 9 s + 8 the extents (extents_pack) of the array at
    address slot s (s = 0, 1, 2, 5 .. 8); 81 bias (a backward's bool), 82 improved, 83 add_self_loops
    (gcn_conv's None: -1, neuralops/gcn_loops_rule.mojo), 84 normalize,
    85 heads, 86 concat, 87 steps, 88 processing_steps, 89 aggr (0 add, 1 mean), 90 activation (NO_ACT_RELU /
    NO_ACT_TANH), 91 + s the dtype word of the float array at address slot s: read only for DEVICE_ARRAY_BIT
    (core/device_write.mojo; a list item's is in its table), an array lent on the device, whose call answers its arrays
    there (lane w913). edge_index and the graph record are checked and grouped on the host and lent none.
  floats (NEURALOPS_FN_FLOATS): 0 negative_slope, 1 eps, 2 deeponet's bias
THE RESULT WORD: the RESULT this entry mints (`entry_result`, core/fn_entry_kit.mojo FnResult): its fields are the
function's outputs in Python's shapes, float32.

CARE: per call, as the door: the casts the call makes (a list item not float32 / int32: converted once over the host's
cores; the door copies every parameter, C borrows the float32 ones), the index checks over the host's cores, one name
index per named list (a Dict, once per call), the program built once, ONE RUN, each output allocated once and moved
into the RESULT. State: none.
"""
from std.collections import Dict
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.member_convert import member_convert
from core.fn_entry_kit import (
    FnArray, FnResult, fn_array, fn_as_f32, fn_table_call, fn_shape_text, fn_text, fn_result_alloc,
    fn_own_addresses, FnIntPtr, FnF64Ptr, FN_F32, FN_I32, FN_I64,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from chem.graph import elem_slot
from neuralops.gcn_loops_rule import gcn_adds_loops
from neuralops.native_abi import NEURALOPS_OP_RUN_WORDS
from neuralops.no_plan import (
    NoProgram, NoGraphIds, NoMolIds, NoMpnnShape, NO_MPNN_PARAMS, NO_NONE, NO_LOOPS_KEEP,
    no_graph_steps, no_build_gcn, no_build_gcn_backward, no_build_sage, no_build_sage_backward,
    no_build_gat, no_build_gat_backward, no_build_gin, no_build_gin_backward, no_build_mpnn, no_build_mpnn_backward,
    no_build_spectral, no_build_spectral_backward, no_build_spectral2d, no_build_spectral2d_backward,
    no_build_spectral3d, no_build_spectral3d_backward,
    no_build_deeponet, no_build_deeponet_backward, no_gcn_loops, no_gcn_fill, no_gat_loops, no_gin_one_eps,
)

comptime NEURALOPS_FN_ABI = "mojolearn.neuralops.functions.v1"
comptime NEURALOPS_FN_OPERATION_COUNT = 18
comptime NEURALOPS_FN_OPERATIONS = "0 gcn_conv -;1 gcn_conv_backward -;2 sage_conv -;3 sage_conv_backward -;4 gat_conv -;5 gat_conv_backward -;6 gin_conv -;7 gin_conv_backward -;8 mpnn -;9 mpnn_backward -;10 spectral_conv1d -;11 spectral_conv1d_backward -;12 spectral_conv2d -;13 spectral_conv2d_backward -;14 deeponet -;15 deeponet_backward -;16 spectral_conv3d -;17 spectral_conv3d_backward -"
comptime NEURALOPS_FN_ADDRESSES = 9
comptime NEURALOPS_FN_INTS = 100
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
comptime _OP_SPECTRAL3D = 16
comptime _OP_SPECTRAL3D_BACKWARD = 17

comptime _A_GRAD = 0
comptime _A_X = 1
comptime _A_EDGES = 2
comptime _A_TABLE = 3
comptime _A_ALLOC = 4
comptime _A_P0 = 5
comptime _A_PARAMS = 5
comptime _A_GRAPH = 6
comptime _Q_BIAS = 81
comptime _Q_IMPROVED = 82
comptime _Q_LOOPS = 83
comptime _Q_NORMALIZE = 84
comptime _Q_HEADS = 85
comptime _Q_CONCAT = 86
comptime _Q_STEPS = 87
comptime _Q_S2S = 88
comptime _Q_AGGR = 89
comptime _Q_ACT = 90
comptime _Q_DTYPE = 91  # + s: the dtype word of the array at address slot s
comptime _F_SLOPE = 0
comptime _F_EPS = 1
comptime _F_BIAS = 2

#: The words of one ARRAY LIST item (audit-p3-f3a L1): address, cols, dtype, [name address, name bytes], shape block.
comptime _LIST_WORDS_UNNAMED = 4
comptime _LIST_WORDS_NAMED = 6
#: The largest rank of an item's shape block (core/function_call.mojo FUNCTION_RANK_MAX).
comptime _RANK_MAX = 8

#: The largest word count of one buffer (every index is an Int32 kernel argument; the door's _MAX_WORDS).
comptime _MAX_WORDS = 1 << 30
#: The longest channel dot a step folds (the door's _MAX_CHANNELS).
comptime _MAX_CHANNELS = 1 << 20
comptime _CHECK_RANGE = 0
comptime _CHECK_ELEMENT = 1
comptime _CHECK_RISING = 2

#: The eight columns of the chem family's graph record mpnn reads (bindings/neuralops_door.mojo `_mpnn` order).
comptime _GRAPH_COLUMNS = 8

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _FnResultP = MutPointer[FnResult, MutUntrackedOrigin]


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
    if op == _OP_SPECTRAL3D:
        return "spectral_conv3d"
    if op == _OP_SPECTRAL3D_BACKWARD:
        return "spectral_conv3d_backward"
    return "deeponet_backward"


def _where(fname: String) -> String:
    return "mojolearn.neuralops." + fname + ": "


def _need(ok: Bool, fname: String, text: String) raises:
    if not ok:
        raise Error("ValueError: " + _where(fname) + text)


def _arr(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String, rank: Int) raises -> FnArray:
    """`_admit`: the array at address `slot` (its rank_pack at int 9 slot, extents after it), of `rank` axes (-1:
    any), at most 2**30 words."""
    var x = fn_array(a, q, slot, 9 * slot, _Q_DTYPE + slot)
    _check_rank(x.dims, rank, name, fname)
    if x.count() > _MAX_WORDS:
        raise Error("ValueError: " + _where(fname) + name + " has more than 2**30 words")
    return x^


def _check_rank(dims: List[Int], rank: Int, name: String, fname: String) raises:
    if rank >= 0 and len(dims) != rank:
        raise Error("ValueError: " + _where(fname) + name + " must have " + String(rank) + " axes, got shape "
                    + fn_shape_text(dims))


def _shape_is(x: FnArray, r: Int, c: Int) -> Bool:
    return x.rank() == 2 and x.dims[0] == r and x.dims[1] == c


def _count_of(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the array's axes: at most 8)
        n *= dims[k]
    return n


def _node_input(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String) raises -> FnArray:
    var x = _arr(a, q, slot, name, fname, 2)
    _need(x.dims[0] >= 1 and x.dims[1] >= 1 and x.dims[1] <= _MAX_CHANNELS, fname,
          name + " must be (nodes, channels) with at least one of each, got " + fn_shape_text(x.dims))
    return x^


def _weight(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String, rows: Int, cols: Int) raises -> FnArray:
    var w = _arr(a, q, slot, name, fname, -1)
    if not (_shape_is(w, rows, cols)):  # the refusal words built only when it refuses
        _need(False, fname, name + " must have shape (" + String(rows) + ", " + String(cols)
              + "), got " + fn_shape_text(w.dims))
    return w^


def _vector(a: FnIntPtr, q: FnIntPtr, slot: Int, name: String, fname: String, length: Int) raises -> FnArray:
    var v = _arr(a, q, slot, name, fname, -1)
    if not (v.count() == length):  # the refusal words built only when it refuses
        _need(False, fname, name + " must have " + String(length) + " entries, got "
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
            var v = Int(ip[unsafe_offset=k])
            var bad = False
            if check == _CHECK_RANGE:
                bad = v < lo or v >= hi
            elif check == _CHECK_ELEMENT:
                bad = elem_slot(v) < 0
            else:
                bad = Int(ip[unsafe_offset=k + 1]) < v
            if bad:
                dst[unsafe_offset=t] = k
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
    """One call's program, its pad words (an empty int array's address, never read) and the words it converted (a
    list item not already float32 / int32), named again after RUN."""
    var p: NoProgram
    var pad: List[Int32]
    var held: List[List[Float32]]
    var held_ints: List[List[Int32]]
    #: (lane w913) the answers' device words once an input was lent on the device: every input of a function is put
    #: before its first output (core/device_lent.mojo)
    var answers: LentAnswers

    def __init__(out self):
        self.p = NoProgram()
        self.pad = List[Int32](length=4, fill=Int32(0))
        self.held = List[List[Float32]]()
        self.held_ints = List[List[Int32]]()
        self.answers = LentAnswers(False)

    def lend(mut self, count: Int, address: Int) -> Int:
        """An input of `count` words that lie on the device: the program reads them there."""
        self.answers.there = True
        return self.p.input(count, address, True)

    def put(mut self, x: FnArray) -> Int:
        """The array as an input of the program, read where it lies."""
        if on_device(x.dtype):
            return self.lend(x.count(), x.address)
        return self.p.input(x.count(), x.address)


def _output(a: FnIntPtr, mut c: _Call, which: Int, shape: List[Int]) raises -> Int:
    """Field `which` of the entry's RESULT, of `shape` (float32): the program's output id over its words. With an input
    lent on the device an array answer stays there; one number (rank 0) is a host value."""
    if c.answers.there and len(shape) > 0:
        var there = c.answers.alloc(_FnResultP(unsafe_from_address=a[unsafe_offset=_A_ALLOC])[], which, shape)
        return c.p.output(_count_of(shape), there, True)
    var address = fn_result_alloc(a[unsafe_offset=_A_ALLOC], which, shape)
    return c.p.output(_count_of(shape), address)


def _run(a: FnIntPtr, mut c: _Call) raises:
    """RUN: operation 0 of the column's neuralops table over the program words; the device answers, if any, handed to the
    RESULT."""
    var words = c.p.words()
    _ = fn_table_call(a[unsafe_offset=_A_TABLE], NEURALOPS_OP_RUN_WORDS, [Int(words.unsafe_ptr())], [len(words)], List[Float64]())
    _ = len(words)  # read through its address above
    c.answers.give(_FnResultP(unsafe_from_address=a[unsafe_offset=_A_ALLOC])[])
    _ = len(c.pad)
    _ = len(c.held)
    _ = len(c.held_ints)


# ---------------------------------------------------------------- the ARRAY LIST (audit-p3-f3a L1)


struct _Item(Copyable, Movable):
    """One item of an ARRAY LIST as the call lends it: its address, MOJOLEARN dtype, name (named lists; `named`
    False for an item given under the plain key) and shape (its any_rank shape block)."""
    var address: Int
    var dtype: Int
    var name: String
    var named: Bool
    var dims: List[Int]

    def __init__(out self, address: Int, dtype: Int, var name: String, named: Bool, var dims: List[Int]):
        self.address = address
        self.dtype = dtype
        self.name = name^
        self.named = named
        self.dims = dims^


def _list(a: FnIntPtr, slot: Int, named: Bool) raises -> List[_Item]:
    """The ARRAY LIST whose table the call lends at address `slot` (module note), in the caller's order. Not given:
    no items."""
    var items = List[_Item]()
    var at = a[unsafe_offset=slot]
    if at == 0:
        return items^
    var t = FnIntPtr(unsafe_from_address=at)
    var count = t[unsafe_offset=0]
    var words = _LIST_WORDS_NAMED if named else _LIST_WORDS_UNNAMED
    for i in range(count):  # driver-loop: over the list's items (once per call)
        var w = 1 + i * words
        var name = String("")
        var has_name = False
        var shape_at = t[unsafe_offset=w + 3]
        if named:
            has_name = t[unsafe_offset=w + 3] != 0
            name = fn_text(t[unsafe_offset=w + 3], t[unsafe_offset=w + 4])
            shape_at = t[unsafe_offset=w + 5]
        var dims = List[Int]()
        if shape_at != 0:
            var sb = FnIntPtr(unsafe_from_address=shape_at)
            var rank = sb[unsafe_offset=0]
            if rank < 0 or rank > _RANK_MAX:
                raise Error("RuntimeError: mojolearn core: a function entry's list item has rank " + String(rank))
            for k in range(rank):  # small-loop(the item's axes: at most 8)
                dims.append(sb[unsafe_offset=1 + k])
        items.append(_Item(t[unsafe_offset=w], t[unsafe_offset=w + 2], name^, has_name, dims^))
    return items^


def _item_f32(it: _Item, mut c: _Call) raises -> Int:
    """A list item's words as C-order float32: the caller's when they are float32, else converted once over the
    host's cores (the door converts every parameter to float32), kept by the call until RUN."""
    var f = fn_as_f32(FnArray(it.address, it.dtype, it.dims.copy()))
    var address = f.address
    if len(f.held) > 0:
        var held = List[Float32]()
        swap(held, f.held)  # moved out, not copied
        c.held.append(held^)
    return address


def _item_input(it: _Item, count: Int, mut c: _Call) raises -> Int:
    """A list item of `count` words as an input of the program: read where it lies when it was lent on the device."""
    if on_device(it.dtype):
        return c.lend(count, it.address)
    return c.p.input(count, _item_f32(it, c))


def _item_i32(it: _Item, label: String, fname: String, mut c: _Call) raises -> Int:
    """A graph column's words as int32 (the door's "<i4" read): the caller's when int32, an int64 column converted
    once over the host's cores (a value int32 cannot hold refused, never wrapped); an empty column names the pad."""
    var n = _count_of(it.dims)
    if n == 0:
        return Int(c.pad.unsafe_ptr())
    if it.dtype == FN_I32:
        return it.address
    if it.dtype != FN_I64:
        raise Error("TypeError: " + _where(fname) + label + " must hold integers (int32 or int64), got dtype code "
                    + String(it.dtype))
    var held = List[Int32](unsafe_uninit_length=n)
    member_convert(it.address, MEMBER_I64, 1, Int(held.unsafe_ptr()), MEMBER_I32, n, 1, False)
    var address = Int(held.unsafe_ptr())
    c.held_ints.append(held^)
    return address


def _name_index(items: List[_Item]) -> Dict[String, Int]:
    """The named items by name, built once per call (each name looked up once, never a scan per item)."""
    var index = Dict[String, Int]()
    for i in range(len(items)):  # driver-loop: over the list's items (once per call)
        if items[i].named:
            index[items[i].name] = i
    return index^


# ---------------------------------------------------------------- the graph convolutions


def _graph(a: FnIntPtr, q: FnIntPtr, n: Int, fname: String, loops: Int, weight_slot: Int, fill: Float32,
           mut c: _Call) raises -> NoGraphIds:
    """`_graph`: edge_index (2, E) int32, each index checked against the node count; edge_weight (E,) float32 at
    address `weight_slot` (-1: the function has none) or None."""
    var view = _arr(a, q, _A_EDGES, "edge_index", fname, 2)
    if not (view.dims[0] == 2):  # the refusal words built only when it refuses
        _need(False, fname, "edge_index must have shape (2, E), got " + fn_shape_text(view.dims))
    var e = view.dims[1]
    var addr = view.address if e > 0 else Int(c.pad.unsafe_ptr())
    var k = _first_refused(addr, 2 * e, _CHECK_RANGE, 0, n)
    if k >= 0:
        var v = Int(_I32P(unsafe_from_address=addr)[unsafe_offset=k])
        raise Error("ValueError: " + _where(fname) + "edge " + String(k % e) + " names node " + String(v)
                    + "; the graph has " + String(n) + " nodes")
    var ei = c.p.ints(2 * e, addr)
    var w_in = NO_NONE
    if weight_slot >= 0 and a[unsafe_offset=weight_slot] != 0:
        var wb = _arr(a, q, weight_slot, "edge_weight", fname, 1)
        if not (wb.dims[0] == e):  # the refusal words built only when it refuses
            _need(False, fname, "edge_weight has " + String(wb.dims[0]) + " entries; edge_index has "
                  + String(e) + " edges")
        w_in = c.put(wb) if e > 0 else c.p.input(e, Int(c.pad.unsafe_ptr()))
    return no_graph_steps(c.p, n, e, ei, loops, w_in, fill)


def _float_ok(v: Float64, name: String, fname: String) raises -> Float64:
    """`_float`'s finiteness refusal (the schema refuses a bool or a non-number in the door's words)."""
    if not (v - v == 0.0):
        raise Error("ValueError: " + _where(fname) + name + " must be finite, got " + String(v))
    return v


def _gcn(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_gcn`: forward y (field 0); backward grad_x (0), grad_weight (1), grad_bias (2, only with bias=True)."""
    var fname = _name(_OP_GCN_BACKWARD if back else _OP_GCN)
    var x = _node_input(a, q, _A_X, "x", fname)
    var n = x.dims[0]
    var fin = x.dims[1]
    var w0 = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w0.rank() == 2 and w0.dims[1] == fin and w0.dims[0] >= 1, fname,
          "weight must have shape (out_channels, " + String(fin) + "), got " + fn_shape_text(w0.dims))
    var fout = w0.dims[0]
    var improved = q[unsafe_offset=_Q_IMPROVED] != 0
    var normalize = q[unsafe_offset=_Q_NORMALIZE] != 0
    var loops = no_gcn_loops(gcn_adds_loops(Int(q[unsafe_offset=_Q_LOOPS]), normalize), normalize)
    var c = _Call()
    var g = _graph(a, q, n, fname, loops, _A_P0 + 2, no_gcn_fill(improved), c)
    var xi = c.put(x)
    var wi = c.put(w0)
    if not back:
        var bi = NO_NONE
        if a[unsafe_offset=_A_P0 + 1] != 0:
            var bv = _vector(a, q, _A_P0 + 1, "bias", fname, fout)
            bi = c.put(bv)
        var y = _output(a, c, 0, [n, fout])
        no_build_gcn(c.p, g, n, xi, wi, bi, y, fin, fout, normalize)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        if not (_shape_is(go, n, fout)):  # the refusal words built only when it refuses
            _need(False, fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
                  + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
        var dx = _output(a, c, 0, [n, fin])
        var dw = _output(a, c, 1, [fout, fin])
        var db = NO_NONE
        if q[unsafe_offset=_Q_BIAS] != 0:
            db = _output(a, c, 2, [fout])
        no_build_gcn_backward(c.p, g, n, gi, xi, wi, dx, dw, db, fin, fout, normalize)
    _run(a, c)


def _sage(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_sage`: forward y (0); backward grad_x (0), grad_lin_l_weight (1), grad_lin_l_bias (2, with bias=True),
    grad_lin_r_weight (3)."""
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
    var xi = c.put(x)
    var wli = c.put(wl0)
    var wr = _weight(a, q, _A_P0 + 2, "lin_r_weight", fname, fout, fin)
    var wri = c.put(wr)
    if not back:
        var bi = NO_NONE
        if a[unsafe_offset=_A_P0 + 1] != 0:
            var bv = _vector(a, q, _A_P0 + 1, "lin_l_bias", fname, fout)
            bi = c.put(bv)
        var y = _output(a, c, 0, [n, fout])
        no_build_sage(c.p, g, n, xi, wli, bi, wri, y, fin, fout)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        if not (_shape_is(go, n, fout)):  # the refusal words built only when it refuses
            _need(False, fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
                  + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
        var dx = _output(a, c, 0, [n, fin])
        var dwl = _output(a, c, 1, [fout, fin])
        var dbl = NO_NONE
        if q[unsafe_offset=_Q_BIAS] != 0:
            dbl = _output(a, c, 2, [fout])
        var dwr = _output(a, c, 3, [fout, fin])
        no_build_sage_backward(c.p, g, n, gi, xi, wli, wri, dx, dwl, dbl, dwr, fin, fout)
    _run(a, c)


def _gat(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, back: Bool) raises:
    """`_gat`: forward y (0); backward grad_x (0), grad_weight (1), grad_att_src (2), grad_att_dst (3), grad_bias (4,
    with bias=True). Parameters at 5 weight, 6 att_src, 7 att_dst, 8 bias (forward)."""
    var fname = _name(_OP_GAT_BACKWARD if back else _OP_GAT)
    var x = _node_input(a, q, _A_X, "x", fname)
    var n = x.dims[0]
    var fin = x.dims[1]
    var heads = q[unsafe_offset=_Q_HEADS]
    if heads < 1:
        raise Error("ValueError: " + _where(fname) + "heads must be >= 1, got " + String(heads))
    var concat = q[unsafe_offset=_Q_CONCAT] != 0
    var slope = _float_ok(f[unsafe_offset=_F_SLOPE], "negative_slope", fname)
    if not (slope >= 0.0):  # the refusal words built only when it refuses
        _need(False, fname, "negative_slope must be >= 0, got " + String(slope))
    var loops = no_gat_loops(q[unsafe_offset=_Q_LOOPS] != 0)
    var w0 = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w0.rank() == 2 and w0.dims[1] == fin and w0.dims[0] >= heads and w0.dims[0] % heads == 0, fname,
          "weight must have shape (heads * out_channels, " + String(fin) + "), got " + fn_shape_text(w0.dims))
    var hw = w0.dims[0]
    var width = hw // heads
    var att_s = _vector(a, q, _A_P0 + 1, "att_src", fname, hw)
    var att_d = _vector(a, q, _A_P0 + 2, "att_dst", fname, hw)
    var c = _Call()
    var g = _graph(a, q, n, fname, loops, -1, Float32(1), c)
    var xi = c.put(x)
    var wi = c.put(w0)
    var asi = c.put(att_s)
    var adi = c.put(att_d)
    var out_w = hw if concat else width
    var slope32 = Float32(slope)
    if not back:
        var bi = NO_NONE
        if a[unsafe_offset=_A_P0 + 3] != 0:
            var bv = _vector(a, q, _A_P0 + 3, "bias", fname, out_w)
            bi = c.put(bv)
        var y = _output(a, c, 0, [n, out_w])
        no_build_gat(c.p, g, n, xi, wi, asi, adi, bi, y, fin, heads, width, concat, slope32)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        if not (_shape_is(go, n, out_w)):  # the refusal words built only when it refuses
            _need(False, fname, "grad_out must have shape (" + String(n) + ", " + String(out_w)
                  + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
        var dx = _output(a, c, 0, [n, fin])
        var dw = _output(a, c, 1, [hw, fin])
        var das = _output(a, c, 2, [1, heads, width])
        var dad = _output(a, c, 3, [1, heads, width])
        var db = NO_NONE
        if q[unsafe_offset=_Q_BIAS] != 0:
            db = _output(a, c, 4, [out_w])
        no_build_gat_backward(c.p, g, n, gi, xi, wi, asi, adi, dx, dw, das, dad, db, fin, heads, width, concat, slope32)
    _run(a, c)


def _gin(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, back: Bool) raises:
    """`_gin`: forward y (0); backward grad_x (0), grad_weight1 (1), grad_bias1 (2), grad_weight2 (3), grad_bias2 (4).
    Parameters at 5 weight1, 6 bias1, 7 weight2, 8 bias2 (forward)."""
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
    var eps = _float_ok(f[unsafe_offset=_F_EPS], "eps", fname)
    var one_eps = no_gin_one_eps(eps)
    var c = _Call()
    var g = _graph(a, q, n, fname, NO_LOOPS_KEEP, -1, Float32(1), c)
    var xi = c.put(x)
    var w1i = c.put(w1)
    var b1i = c.put(b1)
    var w2i = c.put(w2)
    if not back:
        var b2 = _vector(a, q, _A_P0 + 3, "bias2", fname, fout)
        var b2i = c.put(b2)
        var y = _output(a, c, 0, [n, fout])
        no_build_gin(c.p, g, n, xi, w1i, b1i, w2i, b2i, y, fin, hidden, fout, one_eps)
    else:
        var go = _node_input(a, q, _A_GRAD, "grad_out", fname)
        if not (_shape_is(go, n, fout)):  # the refusal words built only when it refuses
            _need(False, fname, "grad_out must have shape (" + String(n) + ", " + String(fout)
                  + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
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


def _graph_key(k: Int) -> String:
    """The graph record's columns mpnn reads, in the door's order (bindings/neuralops_door.mojo `_mpnn`)."""
    if k == 0:
        return "atom_ptr"
    if k == 1:
        return "atomic_num"
    if k == 2:
        return "formal_charge"
    if k == 3:
        return "is_aromatic"
    if k == 4:
        return "num_hs"
    if k == 5:
        return "bond_begin"
    if k == 6:
        return "bond_end"
    return "bond_type"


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


struct _Column(Movable):
    """One graph column as RUN reads it: its int32 words' address and its length."""
    var address: Int
    var length: Int

    def __init__(out self, address: Int, length: Int):
        self.address = address
        self.length = length


def _graph_column(graph: List[_Item], index: Dict[String, Int], k: Int, fname: String, length: Int,
                  mut c: _Call) raises -> _Column:
    """`_int_field`: graph column k by its name ("graph.<name>"), one-dimensional, of `length` entries (-1: any),
    as int32 words (the door's "<i4" read)."""
    var name = _graph_key(k)
    var at = index.find(name)
    if not at:
        raise Error("TypeError: " + _where(fname) + "graph must be a molecular graph record "
                    + "(mojolearn.chem.read_smiles); it has no " + name)
    ref it = graph[at.value()]
    _check_rank(it.dims, 1, name, fname)
    if it.dims[0] > _MAX_WORDS:
        raise Error("ValueError: " + _where(fname) + name + " has more than 2**30 words")
    if length >= 0:
        if not (it.dims[0] == length):  # the refusal words built only when it refuses
            _need(False, fname, "graph." + name + " has " + String(it.dims[0]) + " entries, expected "
                  + String(length))
    return _Column(_item_i32(it, "graph." + name, fname, c), it.dims[0])


def _mpnn(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_mpnn`: forward y (0, (molecules, out_features)); backward the 18 parameters' gradients (fields named by the
    state_dict keys, the dict Python returns)."""
    var fname = _name(_OP_MPNN_BACKWARD if back else _OP_MPNN)
    var steps = q[unsafe_offset=_Q_STEPS]
    if steps < 0:
        raise Error("ValueError: " + _where(fname) + "steps must be >= 0, got " + String(steps))
    var s2s = q[unsafe_offset=_Q_S2S]
    if s2s < 0:
        raise Error("ValueError: " + _where(fname) + "processing_steps must be >= 0, got " + String(s2s))
    var c = _Call()
    var graph = _list(a, _A_GRAPH, True)
    var gindex = _name_index(graph)
    var ap = _graph_column(graph, gindex, 0, fname, -1, c)
    var m = ap.length - 1
    if not (m >= 1):  # the refusal words built only when it refuses
        _need(False, fname, "the graph has no molecules")
    var z = _graph_column(graph, gindex, 1, fname, -1, c)
    var atoms = z.length
    if not (atoms >= 1):  # the refusal words built only when it refuses
        _need(False, fname, "the graph has no atoms")
    var chg = _graph_column(graph, gindex, 2, fname, atoms, c)
    var arom = _graph_column(graph, gindex, 3, fname, atoms, c)
    var hs = _graph_column(graph, gindex, 4, fname, atoms, c)
    var begin = _graph_column(graph, gindex, 5, fname, -1, c)
    var nb = begin.length
    var ends = _graph_column(graph, gindex, 6, fname, nb, c)
    var bt = _graph_column(graph, gindex, 7, fname, nb, c)
    var app = _I32P(unsafe_from_address=ap.address)
    if not (Int(app[unsafe_offset=0]) == 0 and Int(app[unsafe_offset=m]) == atoms):  # the refusal words built only when it refuses
        _need(False, fname, "atom_ptr must run from 0 to the atom count")
    var bad_mol = _first_refused(ap.address, m, _CHECK_RISING, 0, 0)
    if bad_mol >= 0:
        _need(False, fname, "atom_ptr must not decrease (molecule " + String(bad_mol) + ")")
    var bad_atom = _first_refused(z.address, atoms, _CHECK_ELEMENT, 0, 0)
    if bad_atom >= 0:
        raise Error("ValueError: " + _where(fname) + "atom " + String(bad_atom) + " has atomic number "
                    + String(Int(_I32P(unsafe_from_address=z.address)[unsafe_offset=bad_atom])) + ", which the atom features do not "
                    + "name")
    if nb > 0:
        var bad_u = _first_refused(begin.address, nb, _CHECK_RANGE, 0, atoms)
        var bad_v = _first_refused(ends.address, nb, _CHECK_RANGE, 0, atoms)
        var bad_bond = bad_u if bad_v < 0 or (bad_u >= 0 and bad_u < bad_v) else bad_v
        if bad_bond >= 0:
            _need(False, fname, "bond " + String(bad_bond) + " names an atom outside the batch")
    # params: Python's dict (every item named "params.<state_dict key>"); an item under the plain key is not a dict.
    # An extra name is ignored, as the door reads only the 18 keys (bindings/neuralops_door.mojo:808-815).
    var params = _list(a, _A_PARAMS, True)
    for i in range(len(params)):  # driver-loop: over the given items (once per call)
        if not params[i].named:
            raise Error("TypeError: " + _where(fname) + "params must be a dict of the network's arrays (its "
                        + "state_dict names: lin0.weight, ...)")
    var pindex = _name_index(params)
    var ids = List[Int]()
    var shapes = List[List[Int]]()
    for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters
        var name = _mpnn_key(key)
        var at = pindex.find(name)
        if not at:
            raise Error("ValueError: " + _where(fname) + "params has no '" + name + "'")
        ref it = params[at.value()]
        var count = _count_of(it.dims)
        if count > _MAX_WORDS:
            raise Error("ValueError: " + _where(fname) + name + " has more than 2**30 words")
        ids.append(_item_input(it, count, c))
        shapes.append(it.dims.copy())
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
        if not same:  # care-functions: the refusal's words built only when it refuses (not per parameter per call)
            _need(False, fname, _mpnn_key(key) + " must have shape " + fn_shape_text(want) + ", got "
                  + fn_shape_text(shapes[key]))
    var mol = NoMolIds(c.p.ints(m + 1, ap.address), c.p.ints(atoms, z.address), c.p.ints(atoms, chg.address),
                       c.p.ints(atoms, arom.address), c.p.ints(atoms, hs.address), c.p.ints(nb, begin.address),
                       c.p.ints(nb, ends.address), c.p.ints(nb, bt.address), m, atoms, nb)
    var sh = NoMpnnShape(hidden, out_f, steps, s2s, q[unsafe_offset=_Q_AGGR] == 1)
    if not back:
        var y = _output(a, c, 0, [m, out_f])
        no_build_mpnn(c.p, mol, ids, sh, y)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 2)
        if not (_shape_is(go, m, out_f)):  # the refusal words built only when it refuses
            _need(False, fname, "grad_out must have shape (" + String(m) + ", " + String(out_f)
                  + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
        var gids = List[Int]()
        for key in range(NO_MPNN_PARAMS):  # driver-loop: over the network's parameters (their gradients)
            gids.append(_output(a, c, key, _mpnn_shape(key, hidden, out_f)))
        no_build_mpnn_backward(c.p, mol, ids, gids, sh, gi)
    _run(a, c)
    _ = len(params)
    _ = len(graph)


# ---------------------------------------------------------------- the spectral convolutions and DeepONet


def _spectral(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_spectral`: forward y (0); backward grad_x (0), grad_weight (1)."""
    var fname = _name(_OP_SPECTRAL_BACKWARD if back else _OP_SPECTRAL)
    var x = _arr(a, q, _A_X, "x", fname, 3)
    var batch = x.dims[0]
    var cin = x.dims[1]
    var n = x.dims[2]
    if not (batch >= 1 and cin >= 1 and n >= 2):  # the refusal words built only when it refuses
        _need(False, fname, "x must be (batch, in_channels, points) with at least 2 points, "
              + "got " + fn_shape_text(x.dims))
    var w = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w.rank() == 4 and w.dims[0] == cin and w.dims[3] == 2 and w.dims[1] >= 1 and w.dims[2] >= 1, fname,
          "weight must have shape (" + String(cin) + ", out_channels, modes, 2), got " + fn_shape_text(w.dims))
    var cout = w.dims[1]
    var modes = w.dims[2]
    if not (modes <= n // 2):  # the refusal words built only when it refuses
        _need(False, fname, "modes (" + String(modes) + ") must be at most points // 2 (" + String(n // 2)
              + ")")
    var c = _Call()
    var xi = c.put(x)
    var wi = c.put(w)
    if not back:
        var y = _output(a, c, 0, [batch, cout, n])
        no_build_spectral(c.p, xi, wi, y, batch, cin, cout, n, modes)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 3)
        _need(go.dims[0] == batch and go.dims[1] == cout and go.dims[2] == n, fname,
              "grad_out must have shape (" + String(batch) + ", " + String(cout) + ", " + String(n) + "), got "
              + fn_shape_text(go.dims))
        var gi = c.put(go)
        var dx = _output(a, c, 0, [batch, cin, n])
        var dw = _output(a, c, 1, [cin, cout, modes, 2])
        no_build_spectral_backward(c.p, gi, xi, wi, dx, dw, batch, cin, cout, n, modes)
    _run(a, c)


def _spectral2d(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """`_spectral2d`: forward y (0); backward grad_x (0), grad_weight (1)."""
    var fname = _name(_OP_SPECTRAL2D_BACKWARD if back else _OP_SPECTRAL2D)
    var x = _arr(a, q, _A_X, "x", fname, 4)
    var batch = x.dims[0]
    var cin = x.dims[1]
    var hh = x.dims[2]
    var ww = x.dims[3]
    if not (batch >= 1 and cin >= 1 and hh >= 2 and ww >= 2):  # the refusal words built only when it refuses
        _need(False, fname, "x must be (batch, in_channels, height, width) "
              + "with at least 2 points on each axis, got " + fn_shape_text(x.dims))
    var w = _arr(a, q, _A_P0, "weight", fname, -1)
    _need(w.rank() == 5 and w.dims[0] == cin and w.dims[4] == 2 and w.dims[1] >= 1 and w.dims[2] >= 2
          and w.dims[2] % 2 == 0 and w.dims[3] >= 1, fname, "weight must have shape (" + String(cin)
          + ", out_channels, 2 * modes1, modes2, 2), got " + fn_shape_text(w.dims))
    var cout = w.dims[1]
    var m1 = w.dims[2] // 2
    var m2 = w.dims[3]
    if not (2 * m1 <= hh):  # the refusal words built only when it refuses
        _need(False, fname, "2 * modes1 (" + String(2 * m1) + ") must be at most the height (" + String(hh) + ")")
    if not (m2 <= ww // 2):  # the refusal words built only when it refuses
        _need(False, fname, "modes2 (" + String(m2) + ") must be at most width // 2 (" + String(ww // 2) + ")")
    var c = _Call()
    var xi = c.put(x)
    var wi = c.put(w)
    if not back:
        var y = _output(a, c, 0, [batch, cout, hh, ww])
        no_build_spectral2d(c.p, xi, wi, y, batch, cin, cout, hh, ww, m1, m2)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 4)
        _need(go.dims[0] == batch and go.dims[1] == cout and go.dims[2] == hh and go.dims[3] == ww, fname,
              "grad_out must have shape (" + String(batch) + ", " + String(cout) + ", " + String(hh) + ", "
              + String(ww) + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
        var dx = _output(a, c, 0, [batch, cin, hh, ww])
        var dw = _output(a, c, 1, [cin, cout, 2 * m1, m2, 2])
        no_build_spectral2d_backward(c.p, gi, xi, wi, dx, dw, batch, cin, cout, hh, ww, m1, m2)
    _run(a, c)


def _spectral3d(a: FnIntPtr, q: FnIntPtr, back: Bool) raises:
    """Forward y (0); backward grad_x (0), grad_weight (1)."""
    var fname = _name(_OP_SPECTRAL3D_BACKWARD if back else _OP_SPECTRAL3D)
    var x = _arr(a, q, _A_X, "x", fname, 5)
    var batch = x.dims[0]
    var cin = x.dims[1]
    var dd = x.dims[2]
    var hh = x.dims[3]
    var ww = x.dims[4]
    if not (batch >= 1 and cin >= 1 and dd >= 2 and hh >= 2 and ww >= 2):  # the refusal words built only when it refuses
        _need(False, fname, "x must be (batch, in_channels, depth, height, width) with at least 2 points on each axis, got "
              + fn_shape_text(x.dims))
    if hh > 32767:  # (pde/neuralops_spectral.mojo `spec3_sides` holds the height in 15 bits)
        _need(False, fname, "the height must be at most 32767, got " + String(hh))
    var w = _arr(a, q, _A_P0, "weight", fname, -1)
    if not (w.rank() == 6 and w.dims[0] == cin and w.dims[5] == 2 and w.dims[1] >= 1 and w.dims[2] >= 2
            and w.dims[2] % 2 == 0 and w.dims[3] >= 2 and w.dims[3] % 2 == 0 and w.dims[4] >= 1):
        _need(False, fname, "weight must have shape (" + String(cin) + ", out_channels, 2 * modes1, 2 * modes2, modes3, 2), got "
              + fn_shape_text(w.dims))
    var cout = w.dims[1]
    var m0 = w.dims[2] // 2
    var m1 = w.dims[3] // 2
    var m2 = w.dims[4]
    if not (2 * m0 <= dd and 2 * m1 <= hh and m2 <= ww // 2):  # the refusal words built only when it refuses
        _need(False, fname, "the modes (" + String(m0) + ", " + String(m1) + ", " + String(m2)
              + ") must be at most half the points of their axes, x has " + fn_shape_text(x.dims))
    var c = _Call()
    var xi = c.put(x)
    var wi = c.put(w)
    if not back:
        var y = _output(a, c, 0, [batch, cout, dd, hh, ww])
        no_build_spectral3d(c.p, xi, wi, y, batch, cin, cout, dd, hh, ww, m0, m1, m2)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 5)
        if not (go.dims[0] == batch and go.dims[1] == cout and go.dims[2] == dd and go.dims[3] == hh and go.dims[4] == ww):
            _need(False, fname, "grad_out must have shape (" + String(batch) + ", " + String(cout) + ", " + String(dd) + ", "
                  + String(hh) + ", " + String(ww) + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
        var dx = _output(a, c, 0, [batch, cin, dd, hh, ww])
        var dw = _output(a, c, 1, [cin, cout, 2 * m0, 2 * m1, m2, 2])
        no_build_spectral3d_backward(c.p, gi, xi, wi, dx, dw, batch, cin, cout, dd, hh, ww, m0, m1, m2)
    _run(a, c)


def _layers(a: FnIntPtr, slot: Int, name: String, fname: String, mut dims: List[Int], weights: Bool,
            mut c: _Call, mut ids: List[Int]) raises:
    """The door's `_layers` over the ARRAY LIST at address `slot` (Python's list or tuple of arrays: unnamed items,
    in layer order): weights (out, in) each, chained (layer l's in is layer l - 1's out), the widths into `dims`
    (the input's first); biases (out,) each against those widths. Each layer an input of the program."""
    var items = _list(a, slot, False)
    for i in range(len(items)):  # driver-loop: over the given items (once per call)
        if items[i].named:
            raise Error("TypeError: " + _where(fname) + name + " must be a list or tuple of arrays")
    if not (len(items) >= 1):  # the refusal words built only when it refuses
        _need(False, fname, name + " must hold at least one array")
    for l in range(len(items)):  # driver-loop: over the net's layers
        ref it = items[l]
        # care-functions: the layer's label and the refusals' words are built only when a check refuses (the lane's
        # body built three to four strings per layer per call on the accepting path)
        var count = _count_of(it.dims)
        if count > _MAX_WORDS:
            raise Error("ValueError: " + _where(fname) + name + "[" + String(l) + "] has more than 2**30 words")
        if weights:
            if not (len(it.dims) == 2 and it.dims[0] >= 1 and it.dims[1] >= 1):
                _need(False, fname, name + "[" + String(l) + "] must have shape (out_features, in_features), got "
                      + fn_shape_text(it.dims))
            if l == 0:
                dims.append(it.dims[1])
            elif it.dims[1] != dims[l]:
                _need(False, fname, name + "[" + String(l) + "] takes " + String(it.dims[1]) + " inputs; layer "
                      + String(l - 1) + " gives " + String(dims[l]))
            dims.append(it.dims[0])
        else:
            # audit P3-F4: a bias beyond the weights is refused in the words the door gives after both lists (the
            # door indexes its widths past their end here, bindings/neuralops_door.mojo:974: a defect of the door)
            if not (l + 1 < len(dims)):  # the refusal words built only when it refuses
                _need(False, fname, "each net needs one bias per weight")
            if not (len(it.dims) == 1 and it.dims[0] == dims[l + 1]):
                _need(False, fname, name + "[" + String(l) + "] must have shape (" + String(dims[l + 1]) + ",), got "
                      + fn_shape_text(it.dims))
        ids.append(_item_input(it, count, c))


def _grad_list(a: FnIntPtr, mut c: _Call, name: String, dims: List[Int], weights: Bool) raises -> List[Int]:
    """One list's gradients, a field per layer named "<list>_<l>" (Python's list of Arrays, in layer order; the
    unnamed-list field names of audit-p3-f3a L1), each an output of the program (the door's per-layer Arrays)."""
    var fields = _FnResultP(unsafe_from_address=a[unsafe_offset=_A_ALLOC])
    var ids = List[Int]()
    for l in range(len(dims) - 1):  # driver-loop: over the net's layers (their gradients)
        var which = fields[].named(name + "_" + String(l), FN_F32)
        var shape = List[Int]()
        shape.append(dims[l + 1])
        if weights:
            shape.append(dims[l])
        ids.append(_output(a, c, which, shape))
    return ids^


def _deeponet(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, back: Bool) raises:
    """`_deeponet`: forward out (0, (batch, points)); backward the fields "branch_weights_<l>", "branch_biases_<l>",
    "trunk_weights_<l>", "trunk_biases_<l>" (the four lists Python returns, per layer) and "grad_bias" (rank 0,
    Python's float). The lists are ARRAY LISTs at 5 .. 8."""
    var fname = _name(_OP_DEEPONET_BACKWARD if back else _OP_DEEPONET)
    var u = _arr(a, q, _A_X, "u", fname, 2)
    var yq = _arr(a, q, _A_EDGES, "y", fname, 2)
    var batch = u.dims[0]
    var points = yq.dims[0]
    if not (batch >= 1 and points >= 1):  # the refusal words built only when it refuses
        _need(False, fname, "u and y must hold at least one row each")
    var act = q[unsafe_offset=_Q_ACT]
    var c = _Call()
    var ui = c.put(u)
    var yi = c.put(yq)
    var bw = List[Int]()
    var bb = List[Int]()
    var tw = List[Int]()
    var tb = List[Int]()
    var bdims = List[Int]()
    var tdims = List[Int]()
    _layers(a, _A_P0, "branch_weights", fname, bdims, True, c, bw)
    _layers(a, _A_P0 + 1, "branch_biases", fname, bdims, False, c, bb)
    _layers(a, _A_P0 + 2, "trunk_weights", fname, tdims, True, c, tw)
    _layers(a, _A_P0 + 3, "trunk_biases", fname, tdims, False, c, tb)
    if not (len(bb) == len(bw) and len(tb) == len(tw)):  # the refusal words built only when it refuses
        _need(False, fname, "each net needs one bias per weight")
    if not (bdims[0] == u.dims[1]):  # the refusal words built only when it refuses
        _need(False, fname, "branch_weights[0] takes " + String(bdims[0]) + " inputs; u has "
              + String(u.dims[1]) + " sensors")
    if not (tdims[0] == yq.dims[1]):  # the refusal words built only when it refuses
        _need(False, fname, "trunk_weights[0] takes " + String(tdims[0]) + " inputs; y has "
              + String(yq.dims[1]) + " coordinates")
    if not (bdims[len(bw)] == tdims[len(tw)]):  # the refusal words built only when it refuses
        _need(False, fname, "the branch net gives " + String(bdims[len(bw)])
              + " features and the trunk net " + String(tdims[len(tw)]) + "; they must agree")
    # the scalar bias as a one-word copy (its one rounding to float32 made here, as the door's)
    var bias_word = List[Float32](length=1, fill=Float32(_float_ok(f[unsafe_offset=_F_BIAS], "bias", fname)))
    var bi = c.p.input(1, Int(bias_word.unsafe_ptr()))
    if not back:
        var y = _output(a, c, 0, [batch, points])
        _ = no_build_deeponet(c.p, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, y, batch, points, act)
    else:
        var go = _arr(a, q, _A_GRAD, "grad_out", fname, 2)
        if not (_shape_is(go, batch, points)):  # the refusal words built only when it refuses
            _need(False, fname, "grad_out must have shape (" + String(batch) + ", "
                  + String(points) + "), got " + fn_shape_text(go.dims))
        var gi = c.put(go)
        var dbw = _grad_list(a, c, "branch_weights", bdims, True)
        var dbb = _grad_list(a, c, "branch_biases", bdims, False)
        var dtw = _grad_list(a, c, "trunk_weights", tdims, True)
        var dtb = _grad_list(a, c, "trunk_biases", tdims, False)
        var dbias = _output(a, c, 0, List[Int]())  # "grad_bias", field 0 of the dispatch's names (rank 0)
        no_build_deeponet_backward(c.p, gi, ui, yi, bw, bb, bdims, tw, tb, tdims, bi, dbw, dbb, dtw, dtb, dbias, batch,
                                   points, act)
    _run(a, c)
    _ = len(bias_word)  # read through its address by the run above


def _fields(op: Int) -> FnResult:
    """The RESULT fields of operation `op` (the schema's `"entry": true` outputs, in its order; Python's return
    names). deeponet_backward's per-layer fields are named by `_grad_list` once the layer count is known."""
    var names = List[String]()
    if op == _OP_GCN_BACKWARD:
        names = [String("grad_x"), String("grad_weight"), String("grad_bias")]
    elif op == _OP_SAGE_BACKWARD:
        names = [String("grad_x"), String("grad_lin_l_weight"), String("grad_lin_l_bias"), String("grad_lin_r_weight")]
    elif op == _OP_GAT_BACKWARD:
        names = [String("grad_x"), String("grad_weight"), String("grad_att_src"), String("grad_att_dst"),
                 String("grad_bias")]
    elif op == _OP_GIN_BACKWARD:
        names = [String("grad_x"), String("grad_weight1"), String("grad_bias1"), String("grad_weight2"),
                 String("grad_bias2")]
    elif op == _OP_MPNN_BACKWARD:
        for k in range(NO_MPNN_PARAMS):  # small-loop(the network's 18 parameter names)
            names.append(_mpnn_key(k))
    elif op == _OP_SPECTRAL_BACKWARD or op == _OP_SPECTRAL2D_BACKWARD or op == _OP_SPECTRAL3D_BACKWARD:
        names = [String("grad_x"), String("grad_weight")]
    elif op == _OP_DEEPONET:
        names = [String("out")]
    elif op == _OP_DEEPONET_BACKWARD:
        names = [String("grad_bias")]
    else:
        names = [String("y")]
    var dtypes = List[Int](length=len(names), fill=FN_F32)
    return FnResult(names^, dtypes^)


def neuralops_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The neuralops functions' typed entry (module note)."""
    try:
        if (na != NEURALOPS_FN_ADDRESSES or np != NEURALOPS_FN_INTS or nf != NEURALOPS_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: neuralops function entry: the request layout differs")
        var fields = _fields(operation)
        var own = fn_own_addresses(aa, na, _A_ALLOC, Int(MutPointer(to=fields)))
        var a = FnIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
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
        elif operation == _OP_SPECTRAL3D or operation == _OP_SPECTRAL3D_BACKWARD:
            _spectral3d(a, q, operation == _OP_SPECTRAL3D_BACKWARD)
        else:
            raise Error("RuntimeError: unknown neuralops function " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        _ = len(own)  # read through `a` above
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
