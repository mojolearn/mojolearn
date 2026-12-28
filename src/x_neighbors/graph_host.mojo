# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of x_neighbors/graph_par.mojo (lane hr-graph): every
stage's items in ascending t, the same driver, so its bits are the device's
by construction. CPU-only installs and the verification digests only."""
from std.memory import bitcast
from x_neighbors.items import FP, IP
from x_neighbors.host_ops import X_NEIGHBORS_HOST_SABOTAGE
from x_neighbors.graph_par import (
    GA, GExec, Lay, LP, FPU, IPU, LPU, GP_NST, gp_item, pr_drive, lv_drive, pr_drive_csr, lv_drive_csr,
    ld_drive, ld_drive_csr, sn_drive, pg_drive, sr_drive, ph_drive, sr_cut_drive,
    GP_SCAN_PART, GP_SCAN_FIN, GP_SCAN_BLOCK, GP_FPART, GP_FOLD_BLOCK, GP_SORT_RUN_ST, GP_SORT_RUN, PR_DPART, PR_APART,
    PR_ADPART, PR_ROWSUM, PR_COLCNT, PR_COLFILL, LV_ROWCNT, LV_FILL, LV_MOVE, LD_REFINE, SN_ROW,
    LDD_MOVE, LDD_REFINE, LDD_SROW, PH_ROW_DJ, PH_ROW_G,
)
from core.host_parallel import host_parallelize

comptime GP_HOST_CHUNK_WORK = 1 << 18
"""Scalar operations (core/host_predict_threads.mojo's unit) in one chunk of
a launch: several chunks a thread, taken as threads fall free, because a
graph's rows are uneven; the grain rule decides how many threads take them
from the launch's whole work. A cost rule, not a dataset shape."""

comptime GP_ITEM_WORK = 64
"""An item's work where it is a node, a cell or an edge: some tens of loads
and steps (a sparse row of ordinary degree among them)."""


@always_inline
def gp_item_work[S: Int](g: GA) -> Int:
    """The scalar operations of one item of stage S (read once a launch): a
    block of a scan or a fold, a run of the sort, a dense row (`g.n0` cells),
    a node's look over its neighbours' communities, else GP_ITEM_WORK."""
    comptime if S == GP_SCAN_PART or S == GP_SCAN_FIN:
        return 2 * GP_SCAN_BLOCK
    elif S == GP_FPART or S == PR_DPART or S == PR_APART:
        return 2 * GP_FOLD_BLOCK
    elif S == PR_ADPART:
        return 4 * GP_FOLD_BLOCK
    elif S == GP_SORT_RUN_ST:
        return GP_SORT_RUN * GP_SORT_RUN
    elif S == PR_ROWSUM or S == PR_COLCNT or S == PR_COLFILL or S == LV_ROWCNT or S == LV_FILL:
        return max(2 * g.n0, GP_ITEM_WORK)
    elif S == LV_MOVE or S == LD_REFINE or S == SN_ROW:
        return 8 * GP_ITEM_WORK
    elif S == LDD_MOVE or S == LDD_REFINE or S == LDD_SROW or S == PH_ROW_DJ or S == PH_ROW_G:
        # the directed twins of the items above and the row merges of a directed graph: the same cost class
        return 8 * GP_ITEM_WORK
    else:
        return GP_ITEM_WORK


@always_inline
def gp_host_grain(item_work: Int) -> Int:
    """Items a chunk of a launch whose items are `item_work` operations."""
    return max(1, GP_HOST_CHUNK_WORK // item_work)


def gp_host_run[S: Int](count: Int, g: GA):
    """Stage S's items 0 .. count - 1 on the host. Lane sc-graph-1
    (2026-11-28): the items of one launch run across the host's cores in
    `gp_host_grain` chunks. graph_par's contract (no item reads what another
    item of the same launch writes; shared counters are integer atomics) is
    what lets the device run them at once, so the bits are the ascending
    loop's. A launch of one chunk stays on the calling thread (no pool hop
    for a scalar stage)."""
    var work = gp_item_work[S](g)
    var grain = gp_host_grain(work)
    var tasks = (count + grain - 1) // grain
    if tasks <= 1:
        for t in range(count):  # one chunk: the items in ascending order on this thread
            gp_item[S](t, g)
        return

    def chunk(k: Int) {imm g, imm count, imm grain}:
        var lo = k * grain
        var hi = min(lo + grain, count)
        for t in range(lo, hi):  # the chunk's items in ascending order
            gp_item[S](t, g)

    host_parallelize(chunk, tasks, count * work)


struct GraphCpu(GExec):
    """The arenas as host lists; `a` is the caller's array."""
    var lf: List[Float32]
    var li: List[Int32]
    var ll: List[Int64]
    var llay: List[Int64]
    var a: Int

    def __init__(out self, a: Int):
        self.lf = List[Float32](length=1, fill=Float32(0))
        self.li = List[Int32](length=1, fill=Int32(0))
        self.ll = List[Int64](length=1, fill=Int64(0))
        self.llay = List[Int64](length=1, fill=Int64(0))
        self.a = a

    def alloc(mut self, lay: Lay) raises -> GA:
        self.lf = List[Float32](length=max(lay.nf, 1), fill=Float32(0))
        self.li = List[Int32](length=max(lay.ni, 1), fill=Int32(0))
        self.ll = List[Int64](length=max(lay.nl, 1), fill=Int64(0))
        self.llay = lay.off.copy()
        return GA(
            FPU(unsafe_from_address=Int(self.lf.unsafe_ptr())),
            IPU(unsafe_from_address=Int(self.li.unsafe_ptr())),
            LPU(unsafe_from_address=Int(self.ll.unsafe_ptr())),
            LPU(unsafe_from_address=Int(self.llay.unsafe_ptr())),
            FPU(unsafe_from_address=self.a if self.a != 0 else Int(self.lf.unsafe_ptr())),
            0, 0, 0, 0, 0, 0, 0, 0, Float32(0), Float32(0),
        )

    def run(mut self, stage: Int, count: Int, g: GA) raises:
        # the chain leaves at its match (x_neighbors/graph_dev.mojo `run`,
        # lane sc-hotpath-fix-1): stage s costs s + 1 compares, so the 50
        # PageRank and Louvain stages never pay the ids added after them
        comptime for s in range(GP_NST):
            if stage == s:
                gp_host_run[s](count, g)
                return

    def get_i(mut self, slot: Int, idx: Int) raises -> Int:
        return Int(self.li[Int(self.llay[slot]) + idx])

    def get_f(mut self, slot: Int, idx: Int) raises -> Float32:
        return self.lf[Int(self.llay[slot]) + idx]

    def get_is(mut self, slot: Int, count: Int) raises -> List[Int32]:
        var h = List[Int32](length=max(count, 1), fill=Int32(0))
        var o = Int(self.llay[slot])
        for k in range(count):
            h[k] = self.li[o + k]
        return h^

    def get_fs(mut self, slot: Int, count: Int) raises -> List[Float32]:
        var h = List[Float32](length=max(count, 1), fill=Float32(0))
        var o = Int(self.llay[slot])
        for k in range(count):
            h[k] = self.lf[o + k]
        return h^

    def up_f(mut self, slot: Int, addr: Int, count: Int) raises:
        var src = FP(unsafe_from_address=addr)
        var o = Int(self.llay[slot])
        for k in range(count):
            self.lf[o + k] = src.unsafe_load(k)

    def up_i(mut self, slot: Int, addr: Int, count: Int) raises:
        var src = IP(unsafe_from_address=addr)
        var o = Int(self.llay[slot])
        for k in range(count):
            self.li[o + k] = src.unsafe_load(k)

    def down_f(mut self, slot: Int, addr: Int, count: Int) raises:
        var dst = FP(unsafe_from_address=addr)
        var o = Int(self.llay[slot])
        for k in range(count):
            dst.unsafe_store(k, self.lf[o + k])

    def down_i(mut self, slot: Int, addr: Int, count: Int) raises:
        var dst = IP(unsafe_from_address=addr)
        var o = Int(self.llay[slot])
        for k in range(count):
            dst.unsafe_store(k, self.li[o + k])


def pr_iterate_cpu(
    a: Int, x: Int, p: Int, dw: Int, info: Int,
    n: Int, max_iter: Int, thr: Float64, binary: Int, alpha: Float32, history: Int = 0,
) raises:
    """The host column of `graph_dev.pr_iterate_gpu` (`history`: store_history's FitHistory, lane w530-t11b)."""
    var ex = GraphCpu(a)
    pr_drive(ex, n, max_iter, thr, binary, alpha, x, p, dw, info, history)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        if n > 0:
            var px = FP(unsafe_from_address=x)
            px.unsafe_store(0, px.unsafe_load(0) + Float32(1e-3))


def op_louvain(a: Int, labels: Int, info: Int, n: Int, max_level: Int, resolution: Float32,
               threshold: Float32, history: Int = 0) raises:
    """The host column of `graph_dev.op_louvain` (`history`: store_history's FitHistory, lane w530-t11b)."""
    var ex = GraphCpu(a)
    lv_drive(ex, n, max_level, resolution, threshold, labels, info, history)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        var pi = FP(unsafe_from_address=info)
        pi.unsafe_store(0, pi.unsafe_load(0) + Float32(1e-3))


def op_pr_csr(
    indptr: Int, indices: Int, vals: Int, x: Int, p: Int, dw: Int, info: Int,
    n: Int, nnz: Int, has_vals: Int, max_iter: Int, thr_hi: Int, thr_lo: Int, binary: Int,
    x_uniform: Int, p_uniform: Int, dw_uniform: Int, alpha: Float32, history: Int = 0,
) raises:
    """The host column of `graph_dev.op_pr_csr` (lane gap-graph; `history`: lane w530-t11b)."""
    var ex = GraphCpu(0)
    pr_drive_csr(ex, n, nnz, indptr, indices, vals, has_vals, max_iter,
                 bitcast[DType.float64]((UInt64(thr_hi) << UInt64(32)) | UInt64(thr_lo)), binary, alpha,
                 x, p, dw, x_uniform, p_uniform, dw_uniform, info, history)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        if n > 0:
            var px = FP(unsafe_from_address=x)
            px.unsafe_store(0, px.unsafe_load(0) + Float32(1e-3))


def op_louvain_csr(
    indptr: Int, indices: Int, vals: Int, labels: Int, info: Int,
    n: Int, nnz: Int, has_vals: Int, max_level: Int, resolution: Float32, threshold: Float32, history: Int = 0,
    asym: Int = 0,
) raises:
    """The host column of `graph_dev.op_louvain_csr` (lane gap-graph; `history`: lane w530-t11b; `asym`: the word
    for an asymmetric adjacency, graph_par.LD_ASYM_*)."""
    var ex = GraphCpu(0)
    lv_drive_csr(ex, n, nnz, indptr, indices, vals, has_vals, max_level, resolution, threshold, labels, info,
                 history, asym)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        var pi = FP(unsafe_from_address=info)
        pi.unsafe_store(0, pi.unsafe_load(0) + Float32(1e-3))


def op_leiden(a: Int, labels: Int, info: Int, n: Int, n_iterations: Int, quality: Int, seed: Int,
              resolution: Float32, history: Int = 0, asym: Int = 0) raises:
    """The host column of `graph_dev.op_leiden` (`history`: store_history's FitHistory, lane w530-t11b; `asym`:
    graph_par.LD_ASYM_*)."""
    var ex = GraphCpu(a)
    ld_drive(ex, n, n_iterations, quality, seed, resolution, labels, info, history, asym)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        var pi = FP(unsafe_from_address=info)
        pi.unsafe_store(0, pi.unsafe_load(0) + Float32(1e-3))


def op_leiden_csr(
    indptr: Int, indices: Int, vals: Int, labels: Int, info: Int,
    n: Int, nnz: Int, has_vals: Int, n_iterations: Int, quality: Int, seed: Int, resolution: Float32,
    history: Int = 0, asym: Int = 0,
) raises:
    """The host column of `graph_dev.op_leiden_csr` (`history`: lane w530-t11b; `asym`: graph_par.LD_ASYM_*)."""
    var ex = GraphCpu(0)
    ld_drive_csr(ex, n, nnz, indptr, indices, vals, has_vals, n_iterations, quality, seed, resolution, labels, info,
                 history, asym)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        var pi = FP(unsafe_from_address=info)
        pi.unsafe_store(0, pi.unsafe_load(0) + Float32(1e-3))


def op_snn(
    indptr: Int, indices: Int, out_indptr: Int, out_indices: Int, out_data: Int, info: Int,
    n: Int, nnz: Int, k_uniform: Int, cap: Int, prune: Float32,
) raises:
    """The host column of `graph_dev.op_snn`."""
    var ex = GraphCpu(0)
    sn_drive(ex, n, nnz, indptr, indices, k_uniform, prune, cap, out_indptr, out_indices, out_data, info)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        var pi = IP(unsafe_from_address=info)
        if Int(pi.unsafe_load(1)) == 0 and Int(pi.unsafe_load(0)) > 0:
            var pd = FP(unsafe_from_address=out_data)
            pd.unsafe_store(0, pd.unsafe_load(0) + Float32(1e-3))


def op_paga(a: Int, labels: Int, conn: Int, tree: Int, sizes: Int, info: Int, n: Int, cap: Int) raises:
    """The host column of `graph_dev.op_paga`."""
    var ex = GraphCpu(a)
    pg_drive(ex, n, 0, False, 0, 0, labels, cap, conn, tree, sizes, info)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        _pg_host_sabotage(conn, info)


def op_paga_csr(
    indptr: Int, indices: Int, labels: Int, conn: Int, tree: Int, sizes: Int, info: Int,
    n: Int, nnz: Int, cap: Int,
) raises:
    """The host column of `graph_dev.op_paga_csr`."""
    var ex = GraphCpu(0)
    pg_drive(ex, n, nnz, True, indptr, indices, labels, cap, conn, tree, sizes, info)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        _pg_host_sabotage(conn, info)


def _pg_host_sabotage(conn: Int, info: Int):
    """The family's host negative control on PAGA: the first connectivity
    word moved when the result was written."""
    var pi = IP(unsafe_from_address=info)
    if Int(pi.unsafe_load(1)) == 0 and Int(pi.unsafe_load(0)) > 0:
        var pc = FP(unsafe_from_address=conn)
        pc.unsafe_store(0, pc.unsafe_load(0) + Float32(1e-3))


def op_size_relabel(labels: Int, n: Int, c: Int) raises:
    """Community labels renumbered by size in place (graph_par.sr_drive), on this column."""
    var ex = GraphCpu(0)
    sr_drive(ex, n, c, labels)
    _ = ex^


def op_phenograph_graph(
    indptr: Int, indices: Int, out_indptr: Int, out_indices: Int, out_data: Int, info: Int,
    n: Int, nnz: Int, k_uniform: Int, form: Int, dist: Int = 0, squared: Int = 0,
) raises:
    """The host column of `graph_dev.op_phenograph_graph` (lane sc-cyto-2; `form`, `dist` and `squared` are
    graph_par.ph_drive's)."""
    var ex = GraphCpu(0)
    ph_drive(ex, n, nnz, indptr, indices, k_uniform, form, out_indptr, out_indices, out_data, info, dist, squared)
    _ = ex^
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        if Int(IP(unsafe_from_address=info).unsafe_load(0)) > 0:
            var pd = FP(unsafe_from_address=out_data)
            pd.unsafe_store(0, pd.unsafe_load(0) + Float32(1e-3))


def op_size_relabel_cut(labels: Int, info: Int, n: Int, c: Int, min_size: Int) raises:
    """The host column of `graph_dev.op_size_relabel_cut` (lane sc-cyto-2)."""
    var ex = GraphCpu(0)
    sr_cut_drive(ex, n, c, labels, min_size, info)
    _ = ex^
