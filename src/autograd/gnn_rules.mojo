# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE EDGE GATHER AND THE EDGE AGGREGATION ON THE TAPE (lane gnn-edge-1, 2026-11-29).
#
# The two graph nodes every message-passing operation of autograd/gnn_edge.mojo records (Session.nn_conv,
# Session.dmpnn, Session.mesh_block): a row gather by edge endpoint and a segment reduction of edge rows into their
# target nodes. NO NEW KERNEL: both run the bodies of the embedding op and of the segment reductions
# (autograd/embedding_ops.mojo OP_EMB_GATHER, OP_EMB_FOLD; autograd/nn_scatter_ops.mojo OP_SCT_MEAN, OP_SCT_MAX,
# OP_SCT_MEAN_VJP, OP_SCT_MAX_VJP), so the words are Session.take's and Session.segment_sum / _mean / _max's, the
# same on the host column and on every vendor (no float atomics; one thread per output cell folds its rows in
# ASCENDING edge position).
#
# WHAT IS NEW is that the runs (for each node, its edges in ascending position: embedding_runs_into, a counting
# scan or a bitonic sort chosen by work) and the id check (one two-word read-back) are made ONCE per index and
# operation call (`gnn_index`), then read by every gather and every aggregation of that call: a D-MPNN of depth T or
# a mesh processor of L steps aggregates over the same edges T or L times and pays one check and one run build per
# edge index, where composing Session.take and Session.segment_sum would check and rebuild them at every step (and
# again in each backward).
#
#   gnn_gather(h, by)        y (n, w) = h[by.ids]                (OP_EMB_GATHER); dh = the fold of dy over by's runs
#                                                                   (OP_EMB_FOLD from +0.0: Session.take's VJP words)
#   gnn_segment(m, by, kind) y (rows, w) = sum / mean / max of the rows of m by by.ids (OP_EMB_FOLD, then OP_SCT_MEAN;
#                                                                   or OP_SCT_MAX with its first argmax); the VJP is
#                                                                   OP_EMB_GATHER / OP_SCT_MEAN_VJP / OP_SCT_MAX_VJP
#   Empty nodes: sum 0, mean 0, max 0 (torch_scatter's and PyG's choice), no gradient.
#
# TAGS 300 (gather) and 301 (segment). They are reached through NeuralRules (autograd/layers.mojo) on the path
# where it used to refuse an unknown tag: every rule set a session, a captured program, Program.fit or Sequential
# differentiates with (ImportRules -> RankNRules -> NeuralRules, ModelRules, LayerRules) ends there, and a node of
# any older tag returns before the test (NeuralRules tests LAYER_NORM first). NeuralRules zero-fills every custom
# destination (its zeroed_destination answers True for every tag); these rules write every destination word, so the
# fill is redundant for these two tags only, paid only by graphs that hold them.
#
# No device import here: the CPU binding compiles this file. No module state: comptime constants only.
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, dummy_ptr
from autograd.tape import Tape, Tensor, READS_KEPT_IDS, READS_KEPT_INDEX
from autograd.rankn import ShapeN
from autograd.embedding_ops import (
    OP_EMB_GATHER, OP_EMB_FOLD, AG_EMB_PLAN_AUTO, AG_EMB_PLAN_SCAN, AG_EMB_PLAN_SORT, embedding_plan,
    embedding_perm_words, embedding_check_words, embedding_refuse_ids, embedding_runs_into,
)
from autograd.nn_scatter_ops import OP_SCT_MEAN, OP_SCT_MAX, OP_SCT_MAX_VJP, OP_SCT_MEAN_VJP
from embedding.checks.embedding_oracle import EMB_MAX_POSITIONS

#: Custom tags of the two nodes (GnnRules). 300..303 belong to this lane; 302 and 303 are unused.
comptime GNN_TAG_GATHER = 300
comptime GNN_TAG_SEGMENT = 301
comptime GNN_TAG_FIRST = 300
comptime GNN_TAG_LAST = 303

#: Aggregation kinds (the segment reductions' kinds, autograd/nn_scatter.mojo SEGMENT_*).
comptime GNN_AGG_SUM = 0
comptime GNN_AGG_MEAN = 1
comptime GNN_AGG_MAX = 2

# Every launch count and Args integer stays inside the device executor's Int32 range.
comptime _GNN_I32_MAX = 2147483647


@fieldwise_init
struct GnnIndex(ImplicitlyCopyable, Movable):
    """One edge index of an operation call: `n` int32 ids (executor words), each refused outside [0, rows), and,
    when `built`, its runs: for each of the `rows` nodes, its edge positions in ascending order at
    perm[run_begin[v] .. run_begin[v + 1]). The scratch is tape storage, alive until the tape's reset."""

    var ids: FP
    var n: Int
    var rows: Int
    var plan: Int
    var run_begin: FP
    var perm: FP
    var built: Bool


struct GnnIndexCache(Movable):
    """The edge indices a session has already checked and laid out (lane devices-gaps-b, 2026-11-29), so a training
    loop over a fixed graph checks each index (one two-word read-back, a drain) and builds its runs ONCE, not at
    every step: the entries are keyed by the address of a session-owned upload (`OpsSession._gnn_op` passes a key
    only for an OPS_BUFFER_UPLOAD ids buffer, whose words change only through load_into / load_block /
    declare_state, which drop its entries, and whose free drops them too), its id count and its node count. The
    run buffers are the executor's own `alloc` buffers, owned by the session: a dropped entry's buffers go to the
    session's retired list (freed at its next reset, after the graph that may still read them), every entry's at
    close. An entry made without runs (`build` False) gains them the first time a call asks.

    A session that never runs an edge operation pays seven empty lists at construction and nothing per call."""

    var addrs: List[Int]
    var ns: List[Int]
    var node_rows: List[Int]
    var plans: List[Int]
    var run_begins: List[Int]
    var perms: List[Int]
    var built: List[Bool]

    def __init__(out self):
        self.addrs = List[Int]()
        self.ns = List[Int]()
        self.node_rows = List[Int]()
        self.plans = List[Int]()
        self.run_begins = List[Int]()
        self.perms = List[Int]()
        self.built = List[Bool]()

    def find(self, addr: Int, n: Int, rows: Int) -> Int:
        """The entry of (addr, n, rows), or -1."""
        for i in range(len(self.addrs)):  # small-loop(addrs: the session's edge indices, a handful): key lookup, no data
            if self.addrs[i] == addr and self.ns[i] == n and self.node_rows[i] == rows:
                return i
        return -1

    def add(mut self, addr: Int, n: Int, rows: Int, plan: Int, run_begin: Int, perm: Int, built: Bool) -> Int:
        self.addrs.append(addr)
        self.ns.append(n)
        self.node_rows.append(rows)
        self.plans.append(plan)
        self.run_begins.append(run_begin)
        self.perms.append(perm)
        self.built.append(built)
        return len(self.addrs) - 1

    def forget(mut self, addr: Int, mut retired: List[Int]):
        """Drop every entry over the buffer at `addr` (its words changed or it was freed); its run buffers go to
        `retired`."""
        var i = 0
        while i < len(self.addrs):  # small-loop(addrs: the session's edge indices, a handful): key scan, no data
            if self.addrs[i] != addr:
                i += 1
                continue
            if self.built[i]:
                retired.append(self.run_begins[i])
                retired.append(self.perms[i])
            _ = self.addrs.pop(i)
            _ = self.ns.pop(i)
            _ = self.node_rows.pop(i)
            _ = self.plans.pop(i)
            _ = self.run_begins.pop(i)
            _ = self.perms.pop(i)
            _ = self.built.pop(i)

    def drain(mut self, mut retired: List[Int]):
        """Every entry's run buffers into `retired` (the session's close), the cache empty."""
        for i in range(len(self.addrs)):  # small-loop(addrs: the session's edge indices, a handful): close, no data
            if self.built[i]:
                retired.append(self.run_begins[i])
                retired.append(self.perms[i])
        self.addrs.clear()
        self.ns.clear()
        self.node_rows.clear()
        self.plans.clear()
        self.run_begins.clear()
        self.perms.clear()
        self.built.clear()


def gnn_index[E: Exec](
    mut tape: Tape, mut ex: E, ids: FP, n: Int, rows: Int, build: Bool, what: String, word: String,
    mut cache: GnnIndexCache, key: Int,
) raises -> GnnIndex:
    """Check `n` ids against [0, rows) (one two-word read-back, the embedding's first-bad search) and, with `build`,
    make their runs once (embedding_runs_into, the plan chosen by work). `what` names the operation and `word` the
    index in a refusal. `key` != 0 (a session-owned upload's address, `GnnIndexCache`): an index already checked
    (and laid out, when `build`) is taken from `cache` with no launch and no read-back; a new one is checked once and
    its runs kept in executor buffers the cache owns. `key` 0: the check and the runs of this call only, on tape
    storage, as before."""
    if n < 1 or n > EMB_MAX_POSITIONS:
        raise Error("ValueError: " + what + ": an edge index must hold between 1 and " + String(EMB_MAX_POSITIONS)
                    + " ids, got " + String(n))
    if rows < 1 or rows >= _GNN_I32_MAX:
        raise Error("ValueError: " + what + ": the node count must be positive and below 2^31, got " + String(rows))
    var at = -1
    if key != 0:
        at = cache.find(key, n, rows)
        if at >= 0 and (cache.built[at] or not build):
            return GnnIndex(
                ids, n, rows, cache.plans[at], FP(unsafe_from_address=cache.run_begins[at]),
                FP(unsafe_from_address=cache.perms[at]), cache.built[at],
            )
    if at < 0:
        var cw = embedding_check_words(n)
        var scratch_a = tape.reserve(ex, cw)
        var scratch_b = tape.reserve(ex, cw)
        try:
            embedding_refuse_ids(ex, ids, n, rows, scratch_a, scratch_b)
        except e:
            var message = String(e)
            if "embedding: id " in message:
                raise Error("ValueError: " + what + ": " + message.replace("embedding: id", word))
            raise Error(message)
    if not build:
        if key != 0:
            _ = cache.add(key, n, rows, AG_EMB_PLAN_SCAN, 0, 0, False)
        return GnnIndex(ids, n, rows, AG_EMB_PLAN_SCAN, dummy_ptr(), dummy_ptr(), False)
    var plan = embedding_plan(AG_EMB_PLAN_AUTO, rows, n)
    var pw = embedding_perm_words(plan, n)
    var run_begin: FP
    var perm: FP
    if key != 0:
        # kept for the session (`GnnIndexCache`); the sort keys are scratch of this build only
        run_begin = ex.alloc(rows + 1)
        perm = ex.alloc(pw)
    else:
        run_begin = tape.reserve(ex, rows + 1)
        perm = tape.reserve(ex, pw)
    var keys = tape.reserve(ex, pw) if plan == AG_EMB_PLAN_SORT else dummy_ptr()
    embedding_runs_into(ex, ids, n, rows, -1, plan, run_begin, perm, keys)
    if key != 0:
        if at >= 0:
            cache.plans[at] = plan
            cache.run_begins[at] = Int(run_begin)
            cache.perms[at] = Int(perm)
            cache.built[at] = True
        else:
            _ = cache.add(key, n, rows, plan, Int(run_begin), Int(perm), True)
    return GnnIndex(ids, n, rows, plan, run_begin, perm, True)


def gnn_gather[E: Exec](mut tape: Tape, mut ex: E, h: Tensor, by: GnnIndex) raises -> Tensor:
    """The rows of h (by.rows, w) at by's ids: an (by.n, w) tensor, Session.take's words. Its gradient folds each
    node's edge gradients in ascending edge position over by's runs, which must be built when h takes a gradient."""
    var hs = tape.shape_of(h)
    if hs.ndim != 2 or hs.d[0] != by.rows:
        raise Error("ValueError: edge gather: the node table must be (" + String(by.rows) + ", width)")
    var width = hs.d[1]
    if by.n > _GNN_I32_MAX // width:
        raise Error("ValueError: edge gather: the result must hold fewer than 2^31 values")
    var table = tape.value_of(ex, h)
    var out = tape.reserve(ex, by.n * width)
    var a = Args()
    a.p0 = table
    a.p1 = by.ids
    a.p2 = out
    a.i0 = width
    ex.launch[OP_EMB_GATHER](a, by.n * width)
    var shape = ShapeN.matrix(by.n, width)
    if not (tape.is_recording() and tape.requires_grad(h)):
        return tape.variable_nd(ex, out, shape, False)
    if not by.built:
        raise Error("edge gather: the index's runs were not built for a gradient (internal)")
    var saved = Args()
    saved.p0 = by.perm
    saved.p1 = by.run_begin
    saved.i0 = width
    saved.i1 = by.rows
    saved.p9 = by.ids  # (READS_KEPT_INDEX: the backward reads the runs; the ids are saved for their version)
    var inputs = List[Tensor]()
    inputs.append(h)
    return tape.custom_nd(ex, inputs, out, shape, GNN_TAG_GATHER, saved)


def gnn_segment[E: Exec](mut tape: Tape, mut ex: E, m: Tensor, by: GnnIndex, kind: Int) raises -> Tensor:
    """The rows of m (by.n, w) reduced into by.rows nodes by by's ids (kind GNN_AGG_*): Session.segment_sum /
    segment_mean / segment_max's words, over the runs made once by gnn_index."""
    if kind != GNN_AGG_SUM and kind != GNN_AGG_MEAN and kind != GNN_AGG_MAX:
        raise Error("ValueError: the aggregation must be 0 (sum), 1 (mean) or 2 (max)")
    if not by.built:
        raise Error("edge aggregation: the index's runs were not built (internal)")
    var ms = tape.shape_of(m)
    if ms.ndim != 2 or ms.d[0] != by.n:
        raise Error("ValueError: edge aggregation: the messages must be (" + String(by.n) + ", width)")
    var width = ms.d[1]
    var S = by.rows
    if S > _GNN_I32_MAX // width or by.n > _GNN_I32_MAX // width:
        raise Error("ValueError: edge aggregation: the messages and the result must each hold fewer than 2^31 values")
    var cells = S * width
    var dp = tape.value_of(ex, m)
    var out = tape.reserve(ex, cells)
    var arg = dummy_ptr()
    if kind == GNN_AGG_MAX:
        arg = tape.reserve(ex, cells)
        var x = Args()
        x.p0 = dp
        x.p1 = by.perm
        x.p2 = by.run_begin
        x.p3 = out
        x.p4 = arg
        x.i0 = width
        ex.launch[OP_SCT_MAX](x, cells)
    else:
        var f = Args()
        f.p0 = dp
        f.p1 = by.perm
        f.p2 = by.run_begin
        f.p3 = out
        f.i0 = width
        f.i1 = -1
        f.i2 = 0
        ex.launch[OP_EMB_FOLD](f, cells)
        if kind == GNN_AGG_MEAN:
            var d = Args()
            d.p0 = out
            d.p1 = by.run_begin
            d.i0 = width
            ex.launch[OP_SCT_MEAN](d, cells)
    var shape = ShapeN.matrix(S, width)
    if not (tape.is_recording() and tape.requires_grad(m)):
        return tape.variable_nd(ex, out, shape, False)
    var saved = Args()
    saved.p0 = by.ids
    saved.p1 = by.run_begin
    saved.p2 = arg
    saved.i0 = by.n
    saved.i1 = S
    saved.i2 = width
    saved.i3 = kind
    var inputs = List[Tensor]()
    inputs.append(m)
    return tape.custom_nd(ex, inputs, out, shape, GNN_TAG_SEGMENT, saved)


@fieldwise_init
struct GnnRules(ImplicitlyCopyable, Movable):
    """The VJPs of the edge gather (tag 300) and the edge aggregation (tag 301). Each writes every word of its one
    destination; the tape adds the destination into the input's gradient, so an input used along several paths (a
    node table gathered by source and by target, a hidden state gathered and aggregated) gets every contribution."""

    @staticmethod
    def owns(tag: Int) -> Bool:
        return tag >= GNN_TAG_FIRST and tag <= GNN_TAG_LAST

    def supports(self, tag: Int) -> Bool:
        return tag == GNN_TAG_GATHER or tag == GNN_TAG_SEGMENT

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # `BackwardRules.reads` (the version counter; lane w1040), from `apply` below: the upstream is moved, summed or
        # divided along the edge index (the ids and their runs, and the maximum's winners, are saved words): neither
        # node reads its input's values or its result's. Lane w1051: the aggregation reads the ids where they lie
        # (saved.p0); the gather reads the runs alone, made from the ids at saved.p9
        return k == (READS_KEPT_IDS if tag == GNN_TAG_SEGMENT else READS_KEPT_INDEX)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == GNN_TAG_GATHER:
            # saved: p0 perm, p1 run_begin; i0 width, i1 the table's rows. Each table cell folds the upstream rows
            # of its edges in ascending edge position from +0.0 (an unnamed node stores +0.0).
            var f = Args()
            f.p0 = upstream
            f.p1 = saved.p0
            f.p2 = saved.p1
            f.p3 = gradients[0]
            f.i0 = saved.i0
            f.i1 = -1
            f.i2 = 0
            ex.launch[OP_EMB_FOLD](f, saved.i1 * saved.i0)
            return
        if tag != GNN_TAG_SEGMENT:
            raise Error("gnn rules: unknown tag")
        # saved: p0 the ids (n words), p1 run_begin (rows + 1), p2 the max's argmax words; i0 n, i1 rows,
        # i2 width, i3 the kind
        var a = Args()
        a.i0 = saved.i2
        if saved.i3 == GNN_AGG_SUM:
            a.p0 = upstream
            a.p1 = saved.p0
            a.p2 = gradients[0]
            ex.launch[OP_EMB_GATHER](a, saved.i0 * saved.i2)
        elif saved.i3 == GNN_AGG_MEAN:
            a.p0 = saved.p0
            a.p1 = saved.p1
            a.p2 = upstream
            a.p3 = gradients[0]
            ex.launch[OP_SCT_MEAN_VJP](a, saved.i0 * saved.i2)
        else:
            a.p0 = saved.p0
            a.p1 = saved.p2
            a.p2 = upstream
            a.p3 = gradients[0]
            ex.launch[OP_SCT_MAX_VJP](a, saved.i0 * saved.i2)
