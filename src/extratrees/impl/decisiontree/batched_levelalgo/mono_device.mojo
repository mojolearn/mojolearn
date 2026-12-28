# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scikit-learn's `monotonic_cst` in the ExtraTrees device builder (lane w707): the state one constrained fit holds and
its launches. The builder (builder.mojo) makes one `EtMonoDevice` per constrained fit (`DeviceDataset.mono`) and calls
the launches below between its own; an unconstrained fit holds none, launches none of them, and pays one length test
per search batch and per group.

THE RULE (sklearn/tree/_splitter.pyx, _tree.pyx, _criterion.pyx; ensemble/monotonic_cst.mojo is the trees' one body):
- a candidate of a constrained feature whose children's values leave the node's bounds or go against the constraint is
  no candidate (`et_mono_filter_kernel`, between the scored cells and the reduction, which is unchanged);
- the winner's middle value (`et_mono_middle_kernel`) becomes the bound its two children get from the split;
- each leaf's value is clipped into its node's bounds (`et_mono_clip_kernel`), after the leaf pass.
The draws are the unconstrained fit's: a rejected candidate is not drawn again, as scikit-learn's random splitter does
not, and a node whose sampled columns are all constant is still rescued.

WHERE THE BOUNDS LIVE. Depth-wise growth keeps its trees on the host queues, and with them each node's bounds
(`node_bounds`, tree structure: two words a node, pushed as the nodes are): the batch's bounds go up with the batch and
its middles come back with its splits. Best-first growth is the device loop: the bounds and the middle of a node are
three words beside its arena record (`EtDeviceLoop.bounds`), moved by kernels, and nothing comes back."""
from ensemble.monotonic_cst import mono_child_bounds, mono_clip, mono_highest, mono_lowest
from extratrees.impl.decisiontree.batched_levelalgo.kernels.et_loop_kernels import ETL_H_NSUB, ETL_META_INTS
from extratrees.impl.decisiontree.batched_levelalgo.mono_cell import et_mono_middle, et_mono_ok, et_mono_values
from extratrees.impl.decisiontree.batched_levelalgo.split import Split
from extratrees.impl.decisiontree.flatnode import SparseTreeNode
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.math import ceildiv

comptime ET_MONO_TPB = 64
#: the words of a node in the device loop's arena: [lower, upper, the middle of its split]
comptime ET_MONO_WORDS = 3


def et_mono_filter_kernel(
    c_q: MutPointer[Float32, MutAnyOrigin],
    c_c: MutPointer[Int32, MutAnyOrigin],
    c_m: MutPointer[Float32, MutAnyOrigin],
    c_l: MutPointer[Int32, MutAnyOrigin],
    c_nu: MutPointer[Int64, MutAnyOrigin],
    c_de: MutPointer[Int64, MutAnyOrigin],
    c_v: MutPointer[Int32, MutAnyOrigin],
    acc_left: MutPointer[Int32, MutAnyOrigin],
    acc_total: MutPointer[Int32, MutAnyOrigin],
    n_left: MutPointer[Int32, MutAnyOrigin],
    n_total: MutPointer[Int32, MutAnyOrigin],
    cst: MutPointer[Int32, MutAnyOrigin],
    bounds: MutPointer[Float32, MutAnyOrigin],
    n_cells: Int32,
    k_in: Int32,
    n_acc: Int32,
    classifier: Int32,
    inv_scale: Float32,
):
    """The candidates the constraints reject become `_score_to_candidate_body`'s absent candidate, one cell a thread,
    grid-stride. Cell i is node i // k's; `bounds` holds two words a batch item."""
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while idx < Int(n_cells):
        if c_v[unsafe_offset=idx] != Int32(0):
            var c = cst[unsafe_offset=Int(c_c[unsafe_offset=idx])]
            if c != Int32(0):
                var node = idx // Int(k_in)
                var values = et_mono_values(
                    acc_left, acc_total, idx * Int(n_acc), Int(n_acc), classifier != Int32(0), n_left[unsafe_offset=idx],
                    n_total[unsafe_offset=idx], inv_scale,
                )
                if not et_mono_ok(c, bounds[unsafe_offset=2 * node], bounds[unsafe_offset=2 * node + 1], values):
                    c_q[unsafe_offset=idx] = Float32.MIN_FINITE
                    c_c[unsafe_offset=idx] = Int32(-1)
                    c_m[unsafe_offset=idx] = Float32.MIN_FINITE
                    c_l[unsafe_offset=idx] = Int32(0)
                    c_nu[unsafe_offset=idx] = Int64(0)
                    c_de[unsafe_offset=idx] = Int64(0)
                    c_v[unsafe_offset=idx] = Int32(0)
        idx += stride


def et_mono_middle_kernel(
    mid: MutPointer[Float32, MutAnyOrigin],
    r_c: MutPointer[Int32, MutAnyOrigin],
    r_v: MutPointer[Int32, MutAnyOrigin],
    c_c: MutPointer[Int32, MutAnyOrigin],
    c_v: MutPointer[Int32, MutAnyOrigin],
    acc_left: MutPointer[Int32, MutAnyOrigin],
    acc_total: MutPointer[Int32, MutAnyOrigin],
    n_left: MutPointer[Int32, MutAnyOrigin],
    n_total: MutPointer[Int32, MutAnyOrigin],
    n_cells: Int32,
    k_in: Int32,
    n_acc: Int32,
    classifier: Int32,
    inv_scale: Float32,
):
    """`mid[node]`: the middle value of the node's winning candidate, one cell a thread, grid-stride. A node samples
    each column once, so at most one of its cells is the winner's (one writer a node)."""
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while idx < Int(n_cells):
        var node = idx // Int(k_in)
        if c_v[unsafe_offset=idx] != Int32(0) and r_v[unsafe_offset=node] != Int32(0) and c_c[unsafe_offset=idx] == r_c[unsafe_offset=node]:
            mid[unsafe_offset=node] = et_mono_middle(
                et_mono_values(
                    acc_left, acc_total, idx * Int(n_acc), Int(n_acc), classifier != Int32(0), n_left[unsafe_offset=idx],
                    n_total[unsafe_offset=idx], inv_scale,
                )
            )
        idx += stride


def et_mono_roots_kernel(arena: MutPointer[Float32, MutAnyOrigin], g: Int32):
    """The group's roots (the arena's first `g` records): no bound. The largest word written is 3 g - 1."""
    var s = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if s >= Int(g):
        return
    arena[unsafe_offset=ET_MONO_WORDS * s] = mono_lowest()
    arena[unsafe_offset=ET_MONO_WORDS * s + 1] = mono_highest()
    arena[unsafe_offset=ET_MONO_WORDS * s + 2] = Float32(0.0)


def et_mono_stage_kernel(
    hdr: MutPointer[Int32, MutAnyOrigin],
    b_gpos: MutPointer[Int32, MutAnyOrigin],
    s_idx: MutPointer[Int32, MutAnyOrigin],
    arena: MutPointer[Float32, MutAnyOrigin],
    bounds: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
    sub: Int32,
):
    """The bounds of a staged batch from the arena, one item a thread: item j is the cycle's batch slot j, or with
    `sub` the rescue's sub-batch entry j (slot `s_idx[j]`). A dummy item (no record) has none."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(n):
        return
    var p = Int32(-1)
    if sub == Int32(0):
        p = b_gpos[unsafe_offset=j]
    elif j < Int(hdr[unsafe_offset=ETL_H_NSUB]):
        p = b_gpos[unsafe_offset=Int(s_idx[unsafe_offset=j])]
    if p < Int32(0):
        bounds[unsafe_offset=2 * j] = mono_lowest()
        bounds[unsafe_offset=2 * j + 1] = mono_highest()
        return
    bounds[unsafe_offset=2 * j] = arena[unsafe_offset=ET_MONO_WORDS * Int(p)]
    bounds[unsafe_offset=2 * j + 1] = arena[unsafe_offset=ET_MONO_WORDS * Int(p) + 1]


def et_mono_save_kernel(
    hdr: MutPointer[Int32, MutAnyOrigin],
    b_gpos: MutPointer[Int32, MutAnyOrigin],
    s_idx: MutPointer[Int32, MutAnyOrigin],
    pick: MutPointer[Int32, MutAnyOrigin],
    mid: MutPointer[Float32, MutAnyOrigin],
    arena: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
    sub: Int32,
):
    """The middles of a searched batch beside the arena records, one item a thread; with `sub` those of the rescued
    nodes only (`pick[j]` a column, the entries `etl_merge_kernel` takes the rescued split of)."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(n):
        return
    var p = Int32(-1)
    if sub == Int32(0):
        p = b_gpos[unsafe_offset=j]
    elif j < Int(hdr[unsafe_offset=ETL_H_NSUB]) and pick[unsafe_offset=j] >= Int32(0):
        p = b_gpos[unsafe_offset=Int(s_idx[unsafe_offset=j])]
    if p >= Int32(0):
        arena[unsafe_offset=ET_MONO_WORDS * Int(p) + 2] = mid[unsafe_offset=j]


@always_inline
def et_mono_expand(
    arena: MutPointer[Float32, MutAnyOrigin], cst: MutPointer[Int32, MutAnyOrigin], parent: Int, left: Int,
    split: Split,
):
    """The two children's bounds (records `left`, `left + 1`) of the split of record `parent`."""
    var at = ET_MONO_WORDS * parent
    var b = mono_child_bounds(cst[unsafe_offset=Int(split.colid)], arena[unsafe_offset=at], arena[unsafe_offset=at + 1], arena[unsafe_offset=at + 2])
    var to = ET_MONO_WORDS * left
    arena[unsafe_offset=to] = b[0]
    arena[unsafe_offset=to + 1] = b[1]
    arena[unsafe_offset=to + 2] = Float32(0.0)
    arena[unsafe_offset=to + 3] = b[2]
    arena[unsafe_offset=to + 4] = b[3]
    arena[unsafe_offset=to + 5] = Float32(0.0)


def et_mono_scatter_kernel(
    g_meta: MutPointer[Int32, MutAnyOrigin],
    tree_base: MutPointer[Int32, MutAnyOrigin],
    arena: MutPointer[Float32, MutAnyOrigin],
    node_bounds: MutPointer[Float32, MutAnyOrigin],
    n_total: Int32,
):
    """`etl_scatter_kernel`'s order for the bounds: record p's two words beside the concatenated trees' node."""
    var p = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if p >= Int(n_total):
        return
    var s = Int(g_meta[unsafe_offset=p * ETL_META_INTS])
    var t = Int(tree_base[unsafe_offset=s]) + Int(g_meta[unsafe_offset=p * ETL_META_INTS + 1])
    node_bounds[unsafe_offset=2 * t] = arena[unsafe_offset=ET_MONO_WORDS * p]
    node_bounds[unsafe_offset=2 * t + 1] = arena[unsafe_offset=ET_MONO_WORDS * p + 1]


def et_mono_clip_kernel(
    nodes: MutPointer[SparseTreeNode[DType.float32], MutAnyOrigin],
    leaves: MutPointer[Float32, MutAnyOrigin],
    node_bounds: MutPointer[Float32, MutAnyOrigin],
    n_nodes: Int32,
    k_out: Int32,
    classifier: Int32,
):
    """scikit-learn's `clip_node_value` on every leaf of the group's trees, one node a thread, after the leaf pass; a
    binary classifier's second word is then its unclipped class-0 probability (ensemble's `mono_clip_leaves_kernel`, on
    this builder's nodes; lane w707a: the forest member turns it into 1 - p0 after the export)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_nodes):
        return
    if nodes[unsafe_offset=i].left_child_id != Int32(-1):
        return
    var at = i * Int(k_out)
    var raw = leaves[unsafe_offset=at]
    leaves[unsafe_offset=at] = mono_clip(raw, node_bounds[unsafe_offset=2 * i], node_bounds[unsafe_offset=2 * i + 1])
    if classifier != Int32(0) and k_out > Int32(1):  # a fit of one class has one word a leaf
        leaves[unsafe_offset=at + 1] = raw


struct EtMonoDevice(Movable):
    """One constrained fit's state. `cap` is the widest search batch: `bounds` two words and `mid` one word an item (the
    largest indices written are 2 cap - 1 and cap - 1); `cst` one word a column of X."""

    var classifier: Bool
    var inv_scale: Float32
    var cap: Int
    var cst_host: List[Int32]
    var cst: DeviceBuffer[DType.int32]
    var bounds: DeviceBuffer[DType.float32]
    var mid: DeviceBuffer[DType.float32]
    var h_bounds: HostBuffer[DType.float32]
    var h_mid: HostBuffer[DType.float32]
    #: depth-wise growth: each tree slot's node bounds, two words a node in local-id order
    var node_bounds: List[List[Float32]]

    def __init__(
        out self, ctx: DeviceContext, words: Int, n_cols: Int, cap: Int, classifier: Bool, inv_scale: Float32,
    ) raises:
        """`words`: the address of the fit's `n_cols` Int32 constraints (XF_W_MONOTONIC), read here once."""
        self.classifier = classifier
        self.inv_scale = inv_scale
        self.cap = max(cap, 1)
        self.cst_host = List[Int32](length=n_cols, fill=Int32(0))
        var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=words)
        var h_cst = ctx.enqueue_create_host_buffer[DType.int32](n_cols)
        ctx.synchronize()
        for c in range(n_cols):  # small-loop(the features' constraints, once per fit)
            self.cst_host[c] = src[unsafe_offset=c]
            h_cst.unsafe_ptr().unsafe_store(c, src[unsafe_offset=c])
        self.cst = ctx.enqueue_create_buffer[DType.int32](n_cols)
        self.bounds = ctx.enqueue_create_buffer[DType.float32](2 * self.cap)
        self.mid = ctx.enqueue_create_buffer[DType.float32](self.cap)
        self.h_bounds = ctx.enqueue_create_host_buffer[DType.float32](2 * self.cap)
        self.h_mid = ctx.enqueue_create_host_buffer[DType.float32](self.cap)
        self.node_bounds = List[List[Float32]]()
        ctx.enqueue_copy(dst_buf=self.cst, src_ptr=h_cst.unsafe_ptr())
        ctx.synchronize()
        _ = h_cst^

    def open_group(mut self, slots: Int):
        """The host queues' roots: one unbounded node a tree slot."""
        self.node_bounds = List[List[Float32]](capacity=slots)
        for _ in range(slots):  # driver-loop: over the group's tree slots
            var root: List[Float32] = [mono_lowest(), mono_highest()]
            self.node_bounds.append(root^)

    def set_item(mut self, j: Int, slot: Int, node: Int):
        """Batch item j's bounds into the staging words."""
        self.h_bounds.unsafe_ptr().unsafe_store(2 * j, self.node_bounds[slot][2 * node])
        self.h_bounds.unsafe_ptr().unsafe_store(2 * j + 1, self.node_bounds[slot][2 * node + 1])

    def upload_items(mut self, ctx: DeviceContext) raises:
        """The staged batch's bounds to the device. The caller's last drain has read the words before."""
        ctx.enqueue_copy(dst_buf=self.bounds, src_ptr=self.h_bounds.unsafe_ptr())

    def middles(mut self, ctx: DeviceContext, n: Int) raises -> List[Float32]:
        """The searched batch's middles, one drain."""
        ctx.enqueue_copy(dst_ptr=self.h_mid.unsafe_ptr(), src_buf=self.mid)
        ctx.synchronize()
        var out = List[Float32](capacity=n)
        for j in range(n):  # driver-loop: over the batch's tree nodes
            out.append(self.h_mid.unsafe_ptr().unsafe_load(j))
        return out^

    def push(mut self, slot: Int, node: Int, left: Int, colid: Int32, middle: Float32):
        """The bounds of a pushed split's two children (local ids `left`, `left + 1`, the queue's next two)."""
        var b = mono_child_bounds(
            self.cst_host[Int(colid)], self.node_bounds[slot][2 * node], self.node_bounds[slot][2 * node + 1], middle,
        )
        while len(self.node_bounds[slot]) < 2 * (left + 2):  # small-loop(the four new words)
            self.node_bounds[slot].append(Float32(0.0))
        for w in range(4):  # small-loop(two children, two bounds)
            self.node_bounds[slot][2 * left + w] = b[w]

    def enqueue_clip(
        mut self,
        ctx: DeviceContext,
        mut nodes: DeviceBuffer[DType.uint8],
        mut leaves: DeviceBuffer[DType.float32],
        mut node_bounds: DeviceBuffer[DType.float32],
        n_nodes: Int,
        k_out: Int,
    ) raises:
        """The leaf clip over the group's concatenated trees."""
        if n_nodes == 0:
            return
        ctx.enqueue_function[et_mono_clip_kernel](
            nodes.unsafe_ptr().unsafe_bitcast[SparseTreeNode[DType.float32]](),
            leaves.unsafe_ptr(),
            node_bounds.unsafe_ptr(),
            Int32(n_nodes),
            Int32(k_out),
            Int32(1) if self.classifier else Int32(0),
            grid_dim=ceildiv(n_nodes, ET_MONO_TPB),
            block_dim=ET_MONO_TPB,
        )

    def host_node_bounds(self, ctx: DeviceContext, n_nodes: Int) raises -> DeviceBuffer[DType.float32]:
        """The host queues' node bounds, tree by tree in local-id order (`_et_host_upload_nodes`' order), on the
        device: two words a node."""
        var words = max(2 * n_nodes, 1)
        var h = ctx.enqueue_create_host_buffer[DType.float32](words)
        var d = ctx.enqueue_create_buffer[DType.float32](words)
        ctx.synchronize()
        var at = 0
        for s in range(len(self.node_bounds)):  # driver-loop: over the group's tree slots
            for w in range(len(self.node_bounds[s])):  # driver-loop: over one tree's nodes
                h.unsafe_ptr().unsafe_store(at, self.node_bounds[s][w])
                at += 1
        if at != 2 * n_nodes:
            raise Error("ExtraTrees monotonic_cst: " + String(at) + " bound words for " + String(n_nodes)
                + " nodes -- a builder bug")
        ctx.enqueue_copy(dst_buf=d, src_ptr=h.unsafe_ptr())
        ctx.synchronize()
        _ = h^
        return d^
