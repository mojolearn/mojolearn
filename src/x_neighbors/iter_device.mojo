"""Resident GPU drivers of the lane's iterations (lane neighbors-apple2).

`op_lp_iterate`: LabelPropagation / LabelSpreading's fit loop
(`_LabelPropagationBase.fit` in python/mojolearn/_expansion_neighbors.py) on
the device with the graph uploaded ONCE. The Python loop called three ops per
iteration, and each op uploaded its inputs: the n x n graph crossed to the
device on every iteration. Here the same kernels (`absdiff_sum_k0` / `_k1`,
`matmul_kernel`, `lp_clamp_kernel` / `ls_clamp_kernel`, the generated
one-item-per-thread drivers of the same items) run in the same order on the
same values; only the stopping sum crosses back, one float per iteration,
compared in double exactly as Python compared it. The CPU column runs the
same loop over the items (`x_neighbors/iter_host.mojo`).
"""
from core.classical_fast_nvamd import CF_XN_KNN_IDN, CF_LP_IDN_RESIDENT, CF_SVGP_GATE_ON, CF_SVGP_FAST_RBFTILE, CF_SVGP_FAST_BLKCHOL, CF_XN_NC_CHUNKED
from x_neighbors.items import matmul_item
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from checks.kernel_matrix import lib_smem_page_fits_for, TARGET_COLUMN
from x_neighbors.svgp_ff import (
    matmul_tn_acc_ff_item,
    svgp_ff_init_item,
    svgp_ff_chol_item,
    svgp_ff_chol_s_item,
    svgp_ff_column_item,
    svgp_ff_x_item,
    svgp_ff_qmu_item,
    svgp_ff_qsqrt_item,
    svgp_ff_part_item,
    svgp_ff_nbn,
    svgp_ff_nbm,
    svgp_ff_ws_size,
    matmul_tn_sym_ff_tile_item,
    svgp_sym_nb,
    svgp_ff_col_solve_item,
    svgp_ff_col_fin_item,
    svgp_ff_mat,
)
from x_neighbors.svgp_ff import (
    SVGP_TREE,
    SV8,
    svgp_ff_tree_comb,
    svgp_ff_tree_slot,
    svgp_ff_bound,
    svgp_ff_failed,
)
from x_decomp.ff import FF
from x_neighbors.svgp_b32_gate import (
    IDN_SVGP_B_FP32_GATED, svgp_b32_sigma_item, svgp_b32_chol_item, svgp_b32_trusted, svgp_b32_select_item,
)
from gemm.checks.gemm_identical import (
    identical_gemm_into as _svgp_gemm_into, identical_gemm_workspace_max_floats as _svgp_gemm_ws,
)
from gemm.contract import OP_TN as _SVGP_OP_TN
from x_decomp.ff import ff_of, ff_add, ff_sub, ff_mul, ff_div, ff_sqrt, ff_ld, ff_st
from std.memory import bitcast, unsafe_memcpy
from std.atomic import Atomic
from x_neighbors.cc_label_bodies import cc_hook_edge, cc_jump_node
from std.math import sqrt
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.numerics import ftz, identical_mul_add
from neighbors.impl.distance.detail.distance_cells import l2_sq_fold, l2_unexp_core  # the one distance body (audit w530-t3a)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU

from x_neighbors.nan_cells_device import (
    nan_cells_device, nan_group_sum_kernel, nan_top_scan_kernel, nan_down_scan_kernel,
    NC_TPB, NC_PER, NC_CHUNK, NC_SMEM_FITS, nan_colmiss_kernel, NC_RB,
)
from x_neighbors.graph_dev import pr_iterate_gpu
from x_neighbors.items import FP, IP, absdiff_sum_item, xn_fold_blocks, _sub, _add, knn_sq_item, knn_impute_finish
from x_neighbors.items import knn_impute_tie_mean_item, knn_impute_tie_mean_listed
from x_neighbors.items import XN_TREE, xn_tree_slot
from core.fold_x_device import fold_x_fill, fold_x_store_into
from core.scope_store_slot import scope_input_block
from x_neighbors.xn_store import xn_scope_buffer
from checks.numerics import identical_mul, identical_div, identical_sqrt
from std.memory import bitcast as _bc
from x_neighbors.device_ops import (
    xn_ctx, _buf, _buf_i, _down, _down_i, _grid, _tid, BLOCK, xn_finite_behind,
    absdiff_sum_k0, matmul_kernel, lp_clamp_kernel, ls_clamp_kernel,
    pcs_sketch_kernel, pcs_conv_kernel, pcs_copy0_kernel, op_knn_sq, op_knn_impute_cells,
    kernel_kernel, rowsum_kernel, scale_div_kernel, kpca_center_kernel, unary_kernel, svgp_var_kernel,
    p2m_sign_label_kernel,
)
from x_neighbors.items import U_IDENTITY
from kernel_methods.kernel_cells import PK_RBF, exp_kernel_cell  # lane w530-t4: the one pairwise kernel body
from x_neighbors.lp_spmm import lp_ell_fill_kernel, lp_ell_spmm_enqueue, lp_rowcount_kernel
from core.bounded_loop import LoopTimers
from core.bounded_loop_device import LoopRegisters, LoopStep, bounded_device_loop, loop_criterion_below, loop_lap
from core.step_gate import STEP_DONE, STEP_ITER, STEP_STOP_ITER, step_gate_open_word
from core.device_zero import enqueue_fill
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from x_neighbors.fit_loop_words import xn_loop_words_store
from core.pinned_reduce import pinned_block_sum
from core.scratch_pool import take_host_i32, give_host_i32
from checks.numerics import NUMERIC_IDENTICAL
from checks.numerics import identical_exp
from x_neighbors.items import lp_clamp_item, ls_clamp_item
from x_neighbors.items import absdiff_part_item, absdiff_fin_item


def _absdiff_launch(ctx: DeviceContext, a: FP, b: FP, s: FP, part: FP, count: Int) raises:
    """The `absdiff_sum` op's two stages on resident buffers: one thread per
    XN_FOLD_BLOCK block into `part`, then the partials folded into s[0]
    (the bits of `absdiff_sum_item`, the host column's fold)."""
    var nb = xn_fold_blocks(count)
    ctx.enqueue_function[absdiff_sum_k0](
        a, b, s, part, Int64(count), grid_dim=_grid(nb), block_dim=(BLOCK if nb > 1 else 1),
    )
    # lane apple-fast-purity: the partials folded by one block of XN_TREE
    # threads (`xn_tree_fold`'s steps), not by one thread
    # TOMBSTONE: MOJOLEARN_PURITY_4_OFF (old path: the ascending one-thread fold of the absolute-difference partials; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 91c9ed48ff.
    # Restore: git apply experiments/removed/MOJOLEARN_PURITY_4_OFF.patch; record in docs/TOMBSTONES.md.
    ctx.enqueue_function[xn_tree_fold_kernel](part, s, Int64(nb), grid_dim=1, block_dim=XN_TREE)


comptime _XN_TREE_SMEM_FITS = lib_smem_page_fits_for[TARGET_COLUMN, XN_TREE * 4]()


def xn_tree_fold_kernel(part: FP, res: FP, nb_: Int64):
    """ONE block of XN_TREE threads: `xn_tree_fold` (items.mojo) with thread
    s on slot s, then the halving steps in threadgroup memory; res[0]."""
    comptime assert _XN_TREE_SMEM_FITS, "xn_tree_fold_kernel: a 1 KB threadgroup page must fit"
    var s = Int(thread_idx.x)
    var sh = stack_allocation[XN_TREE, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=s] = xn_tree_slot(part, s, Int(nb_))
    barrier()
    var h = XN_TREE // 2
    while h > 0:
        if s < h:
            sh[unsafe_offset=s] = _add(sh[unsafe_offset=s], sh[unsafe_offset=s + h])
        barrier()
        h //= 2
    if s == 0:
        res.unsafe_store(0, sh[unsafe_offset=0])


# TOMBSTONE: MOJOLEARN_C33_FROZEN_CHUNKS in op_lp_iterate (REFACTORED: the frozen-chunk body is the only path, on autograd/program_loop_device.mojo) deleted 2026-11-09 by lane/n4-mds-labelprop-nmf-loops; code recoverable at f59d913b0b.
# Restore: git apply -3 experiments/removed/N4_MDS_LABELPROP_NMF_HOST_LOOPS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
# Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
def lp_dense_product_gated(gate: IP, graph: FP, cur: FP, nxt: FP, n: Int32, c: Int32):
    """The dense graph product (`matmul_item`) while the bounded loop runs (gate[0] == 0)."""
    var t = Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x)
    if gate[unsafe_offset=0] == 0 and t < Int(n)*Int(c):
        matmul_item(t,graph,cur,nxt,Int(n),Int(n),Int(c))


def lp_clamp_gated(gate: IP, nxt: FP, ys: FP, unl: IP, output: FP, n: Int32, c: Int32, variant: Int32, alpha: Float32):
    """`lp_clamp_item` per row (variant 0) or `ls_clamp_item` per cell while
    the bounded loop runs."""
    var t = Int(block_idx.x)*Int(block_dim.x)+Int(thread_idx.x)
    if gate[unsafe_offset=0] != 0:
        return
    if variant == 0:
        if t < Int(n):
            lp_clamp_item(t,nxt,ys,unl,output,Int(n),Int(c))
    elif t < Int(n)*Int(c):
        ls_clamp_item(t,nxt,ys,output,Int(n)*Int(c),alpha)


# The step keeps its device addresses untracked (a struct field cannot expose
# AnyOrigin); enqueue_step hands the kernels MutAnyOrigin views of them.
comptime _LpF = MutPointer[Float32, MutUntrackedOrigin]
comptime _LpI = MutPointer[Int32, MutUntrackedOrigin]


struct _LpDenseStep(LoopStep, Movable):
    """One iteration of `_LabelPropagationBase.fit` over the dense graph as a step of the bounded device loop: the stopping sum
    (`absdiff_sum`'s blocked fold) and its criterion first, then the gated
    product (the ELL SpMM op over G's nonzeros when sparse) and the gated
    clamp into the buffer the old prev held. The ping-pong pair is chosen by
    the iteration's parity, so a stop at iteration `it` leaves the last
    distributions in a when (it - 1) is even."""
    var graph: _LpF
    var a: _LpF
    var b: _LpF
    var nxt: _LpF
    var ys: _LpF
    var unl: _LpI
    var part: _LpF
    var cnt: _LpI
    var cols: _LpI
    var vals: _LpF
    var s: DeviceBuffer[DType.float32]
    var flag: DeviceBuffer[DType.int32]
    var n: Int
    var c: Int
    var maxk: Int
    var use_sparse: Bool
    var variant: Int
    var alpha: Float32
    var threshold: Float32

    def __init__(
        out self, graph: FP, a: FP, b: FP, nxt: FP, ys: FP, unl: IP, part: FP, cnt: IP, cols: IP,
        vals: FP, s: DeviceBuffer[DType.float32], flag: DeviceBuffer[DType.int32], n: Int, c: Int, maxk: Int,
        use_sparse: Bool, variant: Int, alpha: Float32, threshold: Float32,
    ):
        self.graph = graph.unsafe_origin_cast[MutUntrackedOrigin]()
        self.a = a.unsafe_origin_cast[MutUntrackedOrigin]()
        self.b = b.unsafe_origin_cast[MutUntrackedOrigin]()
        self.nxt = nxt.unsafe_origin_cast[MutUntrackedOrigin]()
        self.ys = ys.unsafe_origin_cast[MutUntrackedOrigin]()
        self.unl = unl.unsafe_origin_cast[MutUntrackedOrigin]()
        self.part = part.unsafe_origin_cast[MutUntrackedOrigin]()
        self.cnt = cnt.unsafe_origin_cast[MutUntrackedOrigin]()
        self.cols = cols.unsafe_origin_cast[MutUntrackedOrigin]()
        self.vals = vals.unsafe_origin_cast[MutUntrackedOrigin]()
        self.s = s.copy()
        self.flag = flag.copy()
        self.n = n
        self.c = c
        self.maxk = maxk
        self.use_sparse = use_sparse
        self.variant = variant
        self.alpha = alpha
        self.threshold = threshold

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        var nc = self.n * self.c
        var graph: FP = self.graph.unsafe_origin_cast[MutAnyOrigin]()
        var a: FP = self.a.unsafe_origin_cast[MutAnyOrigin]()
        var b: FP = self.b.unsafe_origin_cast[MutAnyOrigin]()
        var nxt: FP = self.nxt.unsafe_origin_cast[MutAnyOrigin]()
        var ys: FP = self.ys.unsafe_origin_cast[MutAnyOrigin]()
        var part: FP = self.part.unsafe_origin_cast[MutAnyOrigin]()
        var vals: FP = self.vals.unsafe_origin_cast[MutAnyOrigin]()
        var unl: IP = self.unl.unsafe_origin_cast[MutAnyOrigin]()
        var cnt: IP = self.cnt.unsafe_origin_cast[MutAnyOrigin]()
        var cols: IP = self.cols.unsafe_origin_cast[MutAnyOrigin]()
        var even = (it - 1) % 2 == 0
        var cur = a if even else b
        var prev = b if even else a
        var sp: FP = self.s.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        _absdiff_launch(ctx, cur, prev, sp, part, nc)
        loop_criterion_below(ctx, registers, self.s, self.threshold, it)
        loop_lap(ctx, timers, "stopping_sum")
        var gate: IP = registers.words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if self.use_sparse:
            lp_ell_spmm_enqueue(ctx, gate, self.flag, cnt, cols, vals, self.maxk, graph, cur, nxt, self.n, self.c, BLOCK)
        else:
            ctx.enqueue_function[lp_dense_product_gated](
                gate, graph, cur, nxt, Int32(self.n), Int32(self.c), grid_dim=_grid(nc), block_dim=BLOCK,
            )
        loop_lap(ctx, timers, "product")
        # prev = ld; ld = clamp(nxt): the clamp writes over the buffer the old
        # prev held; the next iteration's parity swaps the two names.
        ctx.enqueue_function[lp_clamp_gated](
            gate, nxt, ys, unl, prev, Int32(self.n), Int32(self.c), Int32(self.variant), self.alpha,
            grid_dim=_grid(nc), block_dim=BLOCK,
        )
        loop_lap(ctx, timers, "clamp")


def op_lp_iterate(
    g: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int,
    n: Int, c: Int, max_iter: Int, variant: Int, tol_hi: Int, tol_lo: Int,
    alpha: Float32,
) raises:
    """variant 0 propagation, 1 spreading (variant % 2 is used).
    `ld` in:
    the initial label distributions, out: the last. info (int32 x 2): the
    fit's n_iter_ and converged.

    Everything on the device: the stopping sum is the blocked `absdiff_sum`
    fold (`absdiff_sum_item`'s bits), compared against the float32 ceiling of
    tol on the device (the same decision as Python's float64 compare of the
    float32 sum); G's nonzeros are found on the device, once, and the product
    runs over them while the distributions are finite (the ELL SpMM op, the
    dense product's bits). Lane n4-mds-labelprop-nmf-loops (2026-11-09): the
    iterations run as the executor's bounded device loop, one register read
    per LPK_BATCH iterations; before, the default path read the stopping sum
    home every iteration and the frozen-chunk body
    (`-D MOJOLEARN_C33_FROZEN_CHUNKS`) was a second, dense-only copy."""
    var tol = bitcast[DType.float64]((UInt64(tol_hi) << UInt64(32)) | UInt64(tol_lo))
    # TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    var clamp_variant = variant % 2
    var nc = n * c
    var ctx = xn_ctx()
    var d_g = _buf(ctx, g, n * n, True)
    var d_a = _buf(ctx, ld, nc, True)
    var d_b = _buf(ctx, 0, nc, False)
    ctx.enqueue_memset(d_b, Float32(0))
    var d_nxt = _buf(ctx, 0, nc, False)
    var d_ys = _buf(ctx, ystatic, nc, True)
    var d_unl = _buf_i(ctx, unlabeled, n, True)
    var d_s = _buf(ctx, 0, 1, False)
    var d_part = ctx.enqueue_create_buffer[DType.float32](max(xn_fold_blocks(nc), 1))
    # G's nonzeros per row (sparse only when it pays: under an eighth
    # nonzero), counted and laid out on the device; two integers come back
    var d_cnt = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var d_stats = ctx.enqueue_create_buffer[DType.int32](2)
    var d_flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(d_stats, Int32(0))
    if n > 0:
        ctx.enqueue_function[lp_rowcount_kernel](
            d_g.unsafe_ptr(), Int64(n), d_cnt.unsafe_ptr(), d_stats.unsafe_ptr(),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
    var hst = List[Int32](unsafe_uninit_length=2)
    ctx.enqueue_copy(dst_ptr=hst.unsafe_ptr(), src_buf=d_stats)
    ctx.synchronize()
    var nnz = Int(hst[0])
    var maxk = Int(hst[1])
    var use_sparse = nnz > 0 and nnz * 8 < n * n
    var ell = n * maxk if use_sparse else 1
    var d_cols = ctx.enqueue_create_buffer[DType.int32](max(ell, 1))
    var d_vals = ctx.enqueue_create_buffer[DType.float32](max(ell, 1))
    if use_sparse:
        ctx.enqueue_function[lp_ell_fill_kernel](
            d_g.unsafe_ptr(), Int64(n), Int64(maxk), d_cols.unsafe_ptr(), d_vals.unsafe_ptr(),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
    var step = _LpDenseStep(
        _p(d_g), _p(d_a), _p(d_b), _p(d_nxt), _p(d_ys),
        d_unl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), d_part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        d_cnt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), d_cols.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        d_vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), d_s, d_flag, n, c, maxk, use_sparse,
        clamp_variant, alpha, _lpki_tol_ceil(tol),
    )
    var registers = LoopRegisters(ctx)
    var timers = LoopTimers("label_propagation.dense")
    # the fit loop clock (`fit_loop_`): around the bounded loop, whose last
    # register read drains the stream (no synchronization added)
    # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
    # clock, outside the loop, so the loop region holds loop work only
    ctx.synchronize()
    var loop_start = fit_loop_start()
    var outcome = bounded_device_loop(ctx, step, registers, 1, max_iter, LPK_BATCH, timers)
    var loop_end = fit_loop_stop(loop_start, 0)
    timers.report()
    var converged = outcome.converged
    var n_iter: Int
    var cur_is_a: Bool
    if converged:
        # the stop at 1-based iteration s: s - 1 steps taken, the current
        # distributions where the parity left them
        n_iter = outcome.stop_iteration - 1
        cur_is_a = n_iter % 2 == 0
    else:
        # every step ran (n_iter_ = max_iter; the loop over nothing reports 1)
        n_iter = max_iter if max_iter > 0 else 1
        cur_is_a = max_iter <= 0 or max_iter % 2 == 0
    if cur_is_a:
        _down(ctx, d_a, ld, nc)
    else:
        _down(ctx, d_b, ld, nc)
    ctx.synchronize()
    var inf = IP(unsafe_from_address=info)
    inf.unsafe_store(0, Int32(n_iter))
    inf.unsafe_store(1, Int32(1 if converged else 0))
    loop_end.iterations = n_iter
    xn_loop_words_store(info, loop_end)
    _ = step^
    _ = hst^
    _ = d_cnt^
    _ = d_stats^
    _ = d_flag^
    _ = d_cols^
    _ = d_vals^
    _ = d_g^
    _ = d_a^
    _ = d_b^
    _ = d_nxt^
    _ = d_ys^
    _ = d_unl^
    _ = d_s^
    _ = d_part^
    _ = ctx^



def op_pr_iterate_sparse(
    a: Int, x: Int, p: Int, dw: Int, info: Int,
    n: Int, max_iter: Int, thr_hi: Int, thr_lo: Int, binary: Int, alpha: Float32, history: Int = 0,
) raises:
    """`history`: store_history's FitHistory (lane w530-t11b).
    `op_pr_iterate` over the column lists of the dense adjacency `a`, all
    on the device (lane hr-graph, x_neighbors/graph_par.mojo `pr_drive`):
    the row sums, column lists and offsets built from `a`, the step one
    thread per node over its column ascending, the dangling mass and
    |x' - x| blocked folds. `x` in: the start, out: the last iterate. info
    (int32 x 2): iterations run, converged."""
    pr_iterate_gpu(a, x, p, dw, info, n, max_iter,
                   bitcast[DType.float64]((UInt64(thr_hi) << UInt64(32)) | UInt64(thr_lo)), binary, alpha, history)

def op_nan_cells(x: Int, cells: Int, colmiss: Int, info: Int, n: Int, d: Int, colmiss_only: Int = 0) raises:
    """lane/neural-pass71: the NaN cells of x (n x d): flat indices
    ascending into `cells`, the NaN count per column, the total in info[0].
    lane hr-small-passes (2026-10-02): a device NaN mask and a deterministic
    prefix-sum compaction (x_neighbors/nan_cells_device.mojo), the same
    integers in the same order as the CPU column's pass
    (x_neighbors/nan_cells.mojo)."""
    nan_cells_device(x, cells, colmiss, info, n, d, colmiss_only)


def op_cc_iterate_csr(indptr: Int, indices: Int, lab: Int, info: Int, n: Int, nnz: Int) raises:
    """lane/neural-pass69: `op_cc_iterate` from a CSR adjacency (indptr n + 1,
    indices nnz), no dense matrix: hooking and pointer jumping on the device.
    Lane gap-graph (2026-10-08, plan gaps-2026-10-08 (git history) 5.3): the
    batched rounds with the relabel on the device (`_cc_csr_batched`, the
    Apple FAST path of lane/apple-fast-graph) on every vendor and tier.
    info is int32 x 2: the round count and n_components + 1."""
    _cc_csr_batched(indptr, indices, lab, info, n, nnz)


# lane/neural-pass95 (2026-10-01): weak connected components of a CSR graph
# on the device. The output is the min-label fixed point the host rounds
# reach (every node labelled by the lowest node of its component, which
# Python numbers in order of appearance), and that fixed point does not
# depend on how it is reached, so the device reaches it the fast way:
# hooking (each edge lowers the larger of its two labels' entries to the
# smaller, an atomic min; labels only fall, each to a node of the same
# component no larger than itself) and pointer jumping (every node to the
# root of its label chain), rounds until an edge changes nothing. The
# labels are integers: the same words on every column. The step count in
# info is the device's round count (Python reads only the labels).
# The opt-in host rounds (`-D MOJOLEARN_XN_CC_HOST`) were removed (hr-optin-flags).
def cc_hook_kernel(indptr: IP, indices: IP, lab: IP, n: Int32, changed: IP):
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u < Int(n):
        for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):
            # the one hook body (core/cc_label_bodies.mojo); a racing read only
            # costs a spare round: the flag is set whenever this edge could
            # still lower an entry
            if cc_hook_edge(lab, u, Int(indices.unsafe_load(e))):
                changed.unsafe_store(0, Int32(1))


def cc_jump_kernel(lab: IP, n: Int32):
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v < Int(n):
        cc_jump_node(lab, v)
# TOMBSTONE: MOJOLEARN_CC_FAST_OFF (removed) deleted 2026-10-08 by 2851a6627; code recoverable at 2851a6627^.
# Restore: git apply experiments/removed/MOJOLEARN_CC_FAST_OFF.patch; record in docs/TOMBSTONES.md.


# lane/apple-fast-graph (2026-10-02), FAST on Apple since 2026-10-04 and on
# EVERY vendor and tier since lane gap-graph (2026-10-08, plan 5.3; the
# per-round-wait `_cc_csr_device` and the never-compiled C33 CC chunking
# are deleted: this is the same idea finished). The same hooking and
# pointer jumping, with the host waits taken out of the loop. The board's
# race (20,000 nodes, 54,528 edges) spent its ~90 ms on overhead, not on
# the kernels: one host wait and one memset per round, a pinned staging
# buffer with its own wait, three uploads, and Python's relabel over the
# labels. Here the CSR and the start labels are staged through ONE pinned
# host buffer from the scratch pool (pinned: fork's copy-on-write unmaps
# pageable memory from the GPU's view, ~100 ms on the MI325X after any
# subprocess, lane/neural-pass95; pooled: `-D MOJOLEARN_IDN_SCRATCH_POOL`
# keeps it across calls), CC_BATCH rounds run between two reads of the
# change word, the change word is never cleared (every writer of a round
# stores the ROUND NUMBER, so after a batch the word equals the batch's last
# round iff that round still lowered a label; a round that changes nothing
# is the fixed point, so the spare rounds of a batch change nothing), and
# the relabel is a device flag-and-scan: a root (lab[v] == v) is numbered
# by the count of roots below it, which is the order of first appearance of
# the min-labels over the nodes (the component's minimum node is the first
# node that carries its label), the integers `_cc_relabel` builds; every
# node takes its root's number. One download of the labels and the count.
# BITS: the hook is an atomic min and the jump reads a chain of its own
# labels, so the min-label fixed point does not depend on the round order
# or on how many rounds a batch runs (a label only falls, to the lowest
# node of its component): the same integers as the per-round path on NVIDIA
# and AMD and as the host rounds + Python relabel. The round count in
# info[0] includes the batch's spare rounds (Python reads only the labels
# and the count).
#: Source lane/apple-fast-graph@1fa36a7ec (ported 2026-10-04, lane
#: apple-fast-rec-misc). OUTCOME on the M3 (afc_ab_def, full board size,
#: 1 run per arm, 2026-10-04, tag rab3-ccfast): connected-components taxi
#: 8.17 -> 3.60 ms (-56.0%); n_components 588 both arms, output digest
#: identical. KEEP. NVIDIA/AMD: the board race after the gap merge.
#: hook + jump rounds between two reads of the change word: a spare round
#: is one O(nnz) launch (microseconds), a read is a host wait (tens of
#: microseconds), so a batch of 4 pays at most 3 spare launches to skip 3
#: waits; a rule from the launch/wait cost ratio, not from any dataset.
comptime CC_BATCH = 4


def cc_hook_round_kernel(indptr: IP, indices: IP, lab: IP, n: Int32, changed: IP, rid: Int32):
    """`cc_hook_kernel` whose change word is the round number instead of 1
    (never cleared; see the lane note above)."""
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u < Int(n):
        for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):
            if cc_hook_edge(lab, u, Int(indices.unsafe_load(e))):
                changed.unsafe_store(0, rid)


def cc_root_count_kernel(lab: IP, bcount: IP, n_: Int64):
    """Per block of NC_CHUNK nodes, the number of roots (lab[v] == v): the
    first stage of the compaction scan, the shape of `nan_count_kernel`."""
    var n = Int(n_)
    var t = Int(thread_idx.x)
    var base = Int(block_idx.x) * NC_CHUNK
    var sh = stack_allocation[NC_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var c = Int32(0)
    for k in range(NC_PER):
        var j = base + k * NC_TPB + t
        if j < n and Int(lab.unsafe_load(j)) == j:
            c += 1
    sh[unsafe_offset=t] = c
    barrier()
    var s = NC_TPB // 2
    while s > 0:
        if t < s:
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + sh[unsafe_offset=t + s]
        barrier()
        s //= 2
    if t == 0:
        bcount.unsafe_store(Int(block_idx.x), sh[unsafe_offset=0])


def cc_root_rank_kernel(lab: IP, boff: IP, newid: IP, n_: Int64):
    """Root r gets newid[r] = the number of roots below r (the block's
    offset plus the block's exclusive scan): the shape of
    `nan_scatter_kernel`, writing the rank at the root instead of the root
    at the rank."""
    var n = Int(n_)
    var t = Int(thread_idx.x)
    var base = Int(block_idx.x) * NC_CHUNK
    var sh = stack_allocation[NC_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var running = boff.unsafe_load(Int(block_idx.x))
    for k in range(NC_PER):
        var j = base + k * NC_TPB + t
        var v = Int32(0)
        if j < n and Int(lab.unsafe_load(j)) == j:
            v = 1
        sh[unsafe_offset=t] = v
        barrier()
        var off = 1
        while off < NC_TPB:
            var add = Int32(0)
            if t >= off:
                add = sh[unsafe_offset=t - off]
            barrier()
            sh[unsafe_offset=t] = sh[unsafe_offset=t] + add
            barrier()
            off *= 2
        var incl = sh[unsafe_offset=t]
        var tot = sh[unsafe_offset=NC_TPB - 1]
        barrier()
        if v != 0:
            newid.unsafe_store(j, running + incl - v)
        running += tot


def cc_relabel_kernel(lab: IP, newid: IP, dst: IP, n: Int32):
    """dst[v] = newid[lab[v]]: every node takes its root's rank. (`dst`, not
    `out`: `out` is an argument convention and fails to parse as a name.)"""
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v < Int(n):
        dst.unsafe_store(v, newid.unsafe_load(Int(lab.unsafe_load(v))))


struct _CcRelabel(Movable):
    """The device relabel of connected components' min-label fixed point
    (root flags per block -> group sums -> top scan, the count into `cnt` ->
    block offsets -> root ranks -> every node its root's rank): the
    components numbered in order of first appearance over the nodes, scipy's
    numbering. One copy for the CSR and the dense operation (lane vdf-misc2,
    2026-11-24: the dense operation downloaded its min labels and the
    driver ran the separate p2m_relabel operation, a second upload and
    download of the n labels, before)."""
    var new: DeviceBuffer[DType.int32]
    var bc: DeviceBuffer[DType.int32]
    var bo: DeviceBuffer[DType.int32]
    var gs: DeviceBuffer[DType.int32]
    var go: DeviceBuffer[DType.int32]
    var cnt: DeviceBuffer[DType.int32]
    var nb: Int
    var ng: Int

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        self.nb = max((n + NC_CHUNK - 1) // NC_CHUNK, 1)
        self.ng = (self.nb + NC_CHUNK - 1) // NC_CHUNK
        self.new = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.bc = ctx.enqueue_create_buffer[DType.int32](self.nb)
        self.bo = ctx.enqueue_create_buffer[DType.int32](self.nb)
        self.gs = ctx.enqueue_create_buffer[DType.int32](self.ng)
        self.go = ctx.enqueue_create_buffer[DType.int32](self.ng)
        self.cnt = ctx.enqueue_create_buffer[DType.int32](1)

    def enqueue(self, ctx: DeviceContext, lp: IP, dst: IP, n: Int) raises:
        """The relabel of the labels at `lp` into `dst` (n words) and the
        component count into `cnt`, queued (no wait)."""
        var nb = self.nb
        var ng = self.ng
        ctx.enqueue_function[cc_root_count_kernel](lp, self.bc.unsafe_ptr(), Int64(n), grid_dim=nb, block_dim=NC_TPB)
        ctx.enqueue_function[nan_group_sum_kernel](self.bc.unsafe_ptr(), self.gs.unsafe_ptr(), Int64(nb), grid_dim=ng,
                                                   block_dim=NC_TPB)
        ctx.enqueue_function[nan_top_scan_kernel](self.gs.unsafe_ptr(), self.go.unsafe_ptr(), self.cnt.unsafe_ptr(),
                                                  Int64(ng), grid_dim=1, block_dim=NC_TPB)
        ctx.enqueue_function[nan_down_scan_kernel](self.bc.unsafe_ptr(), self.go.unsafe_ptr(), self.bo.unsafe_ptr(),
                                                   Int64(nb), grid_dim=ng, block_dim=NC_TPB)
        ctx.enqueue_function[cc_root_rank_kernel](lp, self.bo.unsafe_ptr(), self.new.unsafe_ptr(), Int64(n), grid_dim=nb,
                                                  block_dim=NC_TPB)
        if n > 0:
            ctx.enqueue_function[cc_relabel_kernel](lp, self.new.unsafe_ptr(), dst, Int32(n),
                                                    grid_dim=(n + 255) // 256, block_dim=256)


def _cc_csr_batched(indptr: Int, indices: Int, lab: Int, info: Int, n: Int, nnz: Int) raises:
    """`op_cc_iterate_csr`'s contract plus the relabel: out, `lab` holds the
    compacted labels (component k = the k-th component in order of first
    appearance over the nodes, scipy's numbering) and info[1] the number of
    components + 1 (0 would mean "not relabelled here"). The start labels
    are the identity, written on the device (lane vdf-misc2: `lab` is output
    only; the driver's separate p2m_iota operation and the labels' upload
    are gone)."""
    comptime assert NC_SMEM_FITS, "cc_csr_batched: a 1 KB threadgroup page must fit"
    var ctx = xn_ctx()
    # the CSR through one pinned staging buffer (the lane note above):
    # indptr | indices | labels (the download) | count
    var o_ix = n + 1
    var o_l = o_ix + max(nnz, 1)
    var o_c = o_l + max(n, 1)
    var hb = take_host_i32(ctx, o_c + 1)
    var hp = hb.unsafe_ptr()
    unsafe_memcpy(dest=hp, src=IP(unsafe_from_address=indptr), count=n + 1)
    if nnz > 0:
        unsafe_memcpy(dest=hp.unsafe_offset(o_ix), src=IP(unsafe_from_address=indices), count=nnz)
    var d_ip = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var d_ix = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1))
    var d_l = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    ctx.enqueue_copy(dst_buf=d_ip, src_ptr=hp)
    if nnz > 0:
        ctx.enqueue_copy(dst_buf=d_ix, src_ptr=hp.unsafe_offset(o_ix))
    var blocks = (n + 255) // 256
    if n > 0:
        ctx.enqueue_function[cc_label_init_kernel](d_l.unsafe_ptr(), Int32(n), grid_dim=blocks, block_dim=256)
    var d_out = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var relabel = _CcRelabel(ctx, n)
    var d_c = ctx.enqueue_create_buffer[DType.int32](1)
    # the change word starts below every round number (a kernel, not a memset)
    enqueue_fill(ctx, d_c, Int32(0))
    var rounds = 0
    while n > 0:
        for _ in range(CC_BATCH):
            rounds += 1
            ctx.enqueue_function[cc_hook_round_kernel](
                d_ip.unsafe_ptr(), d_ix.unsafe_ptr(), d_l.unsafe_ptr(), Int32(n), d_c.unsafe_ptr(), Int32(rounds),
                grid_dim=blocks, block_dim=256,
            )
            ctx.enqueue_function[cc_jump_kernel](d_l.unsafe_ptr(), Int32(n), grid_dim=blocks, block_dim=256)
        # one read per batch (into the pinned word): did the batch's last
        # round still lower a label?
        ctx.enqueue_copy(dst_ptr=hp.unsafe_offset(o_c), src_buf=d_c)
        ctx.synchronize()
        if Int(hp[unsafe_offset=o_c]) != rounds:
            break
    # the relabel (`_CcRelabel`), then the count and the labels through the
    # pinned buffer, one wait
    relabel.enqueue(ctx, d_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                    d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n)
    ctx.enqueue_copy(dst_ptr=hp.unsafe_offset(o_c), src_buf=relabel.cnt)
    if n > 0:
        ctx.enqueue_copy(dst_ptr=hp.unsafe_offset(o_l), src_buf=d_out)
    ctx.synchronize()
    if n > 0:
        unsafe_memcpy(dest=IP(unsafe_from_address=lab), src=hp.unsafe_offset(o_l), count=n)
    var ip = IP(unsafe_from_address=info)
    ip.unsafe_store(0, Int32(rounds))
    ip.unsafe_store(1, hp[unsafe_offset=o_c] + Int32(1))
    give_host_i32(ctx, hb^)
    _ = d_ip^
    _ = d_ix^
    _ = d_l^
    _ = d_out^
    _ = relabel^
    _ = d_c^


#: nodes up to which `op_cc_iterate` queues CC_BATCH rounds behind a wait: a round reads n cells a thread, a few
#: microseconds here, and a wait costs tens (CC_BATCH's own reasoning)
comptime CC_DENSE_BATCH_N = 512


def cc_hook_dense_kernel(a: FP, lab: IP, n: Int32, changed: IP, word: Int32):
    """`cc_hook_kernel` on the dense matrix (lane hr2-graph-embed): thread v
    walks COLUMN v (a warp reads one row's consecutive cells: coalesced), and
    every nonzero a[t, v] hooks t and v. Hooking is symmetric in its two
    ends, so the columns cover both directions of weak connectivity."""
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nn = Int(n)
    if v < nn:
        for t in range(nn):
            if a.unsafe_load(t * nn + v) != Float32(0):
                if cc_hook_edge(lab, t, v):
                    changed.unsafe_store(Int(word), Int32(1))


def cc_label_init_kernel(lab: IP, n: Int32):
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v < Int(n):
        lab.unsafe_store(v, Int32(v))


def op_cc_iterate(a: Int, lab: Int, info: Int, n: Int, scope_block: Int) raises:
    """connected_components on a dense adjacency, on the device (lane
    hr2-graph-embed, 2026-10-02; before, the default was the host's sparse
    walk, x_neighbors/cc_sparse.mojo): A uploaded once, then hooking
    (`cc_hook_dense_kernel`) and pointer jumping (`cc_jump_kernel`) rounds
    until no edge lowers a label, from the identity labels written on the
    device. The unique min-label fixed point (every node labelled by the
    lowest node of its weak component) is then relabelled on the device
    (`_CcRelabel`, lane vdf-misc2 2026-11-24: was a download of the min
    labels and the driver's p2m_relabel operation, a second upload and
    download): out, `lab` holds the components numbered in order of first
    appearance (the host column's words), info[0] the device's round count
    and info[1] the number of components + 1. `lab` is output only.
    `scope_block` (lane gd-resident-2): 0, or the address of the door's
    scope block (core/scope_store_slot.mojo); inside the caller's
    `resident()` scope A is then the image store's resident slot
    (x_neighbors/xn_store.mojo: found, or put once per scope), read in place
    by the hook kernel, which never writes A: no upload after the scope's
    first call."""
    var given = scope_input_block(scope_block, 0)
    var ctx = xn_ctx()
    var d_a: DeviceBuffer[DType.float32]
    if given.wanted() and a > 0 and n > 0:
        d_a = xn_scope_buffer(given, a, n * n)
    else:
        d_a = _buf(ctx, a, n * n, True)
    var d_l = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    # CC_BATCH rounds behind a wait where a round (n cells a thread) costs less than the wait; a round nobody needs, which
    # changes nothing, would cost more on a larger matrix. Each round has its own change word, so `rounds` counts the same
    var batch = CC_BATCH if n <= CC_DENSE_BATCH_N else 1
    var d_c = ctx.enqueue_create_buffer[DType.int32](batch)
    var hb = ctx.enqueue_create_host_buffer[DType.int32](max(n, batch))
    var blocks = (n + 255) // 256
    var rounds = 0
    var moving = n > 0
    if n > 0:
        ctx.enqueue_function[cc_label_init_kernel](d_l.unsafe_ptr(), Int32(n), grid_dim=blocks, block_dim=256)
    # (the C33 dense CC chunking, never compiled, was deleted with the CSR
    # path's by lane gap-graph, 2026-10-08; C33 stays in the LP iterate only)
    while moving:  # driver-loop: over the batches of rounds, to the fixed point (one wait each)
        d_c.enqueue_fill(Int32(0))
        for r in range(batch):  # driver-loop: over the batch's rounds
            ctx.enqueue_function[cc_hook_dense_kernel](d_a.unsafe_ptr(), d_l.unsafe_ptr(), Int32(n),
                                                       d_c.unsafe_ptr(), Int32(r), grid_dim=blocks, block_dim=256)
            ctx.enqueue_function[cc_jump_kernel](d_l.unsafe_ptr(), Int32(n), grid_dim=blocks, block_dim=256)
        ctx.enqueue_copy(dst_ptr=hb.unsafe_ptr(), src_buf=d_c)
        ctx.synchronize()
        for r in range(batch):  # small-loop(the batch's change words)
            rounds += 1
            if hb.unsafe_ptr()[unsafe_offset=r] == 0:
                moving = False
                break
    # the relabel on the device; the count and the relabelled words come
    # home together, one wait (hb: the n labels then the count)
    var d_out = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var relabel = _CcRelabel(ctx, n)
    relabel.enqueue(ctx, d_l.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                    d_out.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n)
    var hc = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=hc.unsafe_ptr(), src_buf=relabel.cnt)
    var stays = lab < 0 and n > 0  # (lane w911a: the hand-off word of labels that stay on the device)
    if n > 0 and not stays:
        ctx.enqueue_copy(dst_ptr=hb.unsafe_ptr(), src_buf=d_out)
    ctx.synchronize()
    if stays:
        fold_x_store_into(ctx, lab, d_out.create_sub_buffer[DType.float32](0, n), n)
    elif n > 0:
        unsafe_memcpy(dest=IP(unsafe_from_address=lab), src=hb.unsafe_ptr(), count=n)
    var ip = IP(unsafe_from_address=info)
    ip.unsafe_store(0, Int32(rounds))
    ip.unsafe_store(1, hc.unsafe_ptr()[unsafe_offset=0] + Int32(1))
    _ = hc^
    _ = hb^
    _ = d_a^
    _ = d_l^
    _ = d_c^
    _ = d_out^
    _ = relabel^
    _ = ctx^


comptime PCS_ROW_TPB = 256
comptime PCS_ROW_MAX_NC = 2048


def pcs_conv_row_kernel(acc: FP, sk: FP, res: FP, n_: Int64, nc_: Int64, degree_: Int64, p_: Int64):
    """`pcs_conv_item` for one ROW per block: the row's running product and
    its degree-p sketch staged in threadgroup memory (read-only after one
    barrier), then each thread folds its components' convolutions with the
    item's statements, a ascending. nc <= PCS_ROW_MAX_NC."""
    var nc = Int(nc_)
    var degree = Int(degree_)
    var p = Int(p_)
    var r = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var ar = stack_allocation[PCS_ROW_MAX_NC, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var sr = stack_allocation[PCS_ROW_MAX_NC, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var q = tid
    while q < nc:
        ar[unsafe_offset=q] = acc.unsafe_load(r * nc + q)
        sr[unsafe_offset=q] = sk.unsafe_load((r * degree + p) * nc + q)
        q += PCS_ROW_TPB
    barrier()
    # Four consecutive components per thread per pass: ar[a] is read once
    # for four independent chains; each chain is the item's, a ascending.
    var h0 = tid * 4
    while h0 < nc:
        var s0 = Float32(0)
        var s1 = Float32(0)
        var s2 = Float32(0)
        var s3 = Float32(0)
        for a in range(nc):
            var av = ar[unsafe_offset=a]
            var b = h0 - a
            if b < 0:
                b += nc
            s0 = ftz(identical_mul_add(av, sr[unsafe_offset=b], s0))
            b += 1
            if b == nc:
                b = 0
            s1 = ftz(identical_mul_add(av, sr[unsafe_offset=b], s1))
            b += 1
            if b == nc:
                b = 0
            s2 = ftz(identical_mul_add(av, sr[unsafe_offset=b], s2))
            b += 1
            if b == nc:
                b = 0
            s3 = ftz(identical_mul_add(av, sr[unsafe_offset=b], s3))
        res.unsafe_store(r * nc + h0, s0)
        if h0 + 1 < nc:
            res.unsafe_store(r * nc + h0 + 1, s1)
        if h0 + 2 < nc:
            res.unsafe_store(r * nc + h0 + 2, s2)
        if h0 + 3 < nc:
            res.unsafe_store(r * nc + h0 + 3, s3)
        h0 += PCS_ROW_TPB * 4
# TOMBSTONE: MOJOLEARN_XN_PCS_SPARSE (DROPPED-noise) deleted 2026-10-03 by 3d1c6bd73; code recoverable at 3d1c6bd73^.
# Restore: git apply experiments/removed/MOJOLEARN_XN_PCS_SPARSE.patch; record in docs/TOMBSTONES.md.



def op_pcs_resident(
    x: Int, hidx: Int, hbit: Int, res: Int,
    n: Int, d_in: Int, nf: Int, nc: Int, degree: Int, gamma: Float32, coef0: Float32,
) raises:
    """PolynomialCountSketch.transform: `pcs_item` (one thread per ROW, the
    convolution O(nc^2) per row) as three kernels over the same statements:
    one sketch per (row, degree), then per degree p >= 1 one thread per
    output cell folding the convolution in the same ascending order, the
    running product ping-ponging on the device."""
    # An empty query has no output work. In particular, the row convolution
    # cannot enqueue a zero-sized grid. Descriptor admission still runs first.
    if n == 0:
        return
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d_in, True)
    var d_hi = _buf_i(ctx, hidx, degree * nf, True)
    var d_hb = _buf_i(ctx, hbit, degree * nf, True)
    var d_sk = _buf(ctx, 0, n * degree * nc, False)
    var d_a = _buf(ctx, 0, n * nc, False)
    var d_b = _buf(ctx, 0, n * nc, False)
    var nd = n * degree
    var cells = n * nc
    ctx.enqueue_function[pcs_sketch_kernel](
        d_x.unsafe_ptr(), d_hi.unsafe_ptr(), d_hb.unsafe_ptr(), d_sk.unsafe_ptr(),
        Int64(n), Int64(d_in), Int64(nf), Int64(nc), Int64(degree), gamma, coef0,
        grid_dim=_grid(nd), block_dim=(BLOCK if nd > 1 else 1),
    )
    ctx.enqueue_function[pcs_copy0_kernel](
        d_sk.unsafe_ptr(), d_a.unsafe_ptr(), Int64(n), Int64(nc), Int64(degree),
        grid_dim=_grid(cells), block_dim=(BLOCK if cells > 1 else 1),
    )
    var cur: FP = d_a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var nxt: FP = d_b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cur_is_a = True
    for p in range(1, degree):
        # TOMBSTONE: MOJOLEARN_XN_PCS_CELL (unmeasured opt-in arm: forced the per-cell convolution) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 89867bbda4.
        # Restore: git apply experiments/removed/MOJOLEARN_XN_PCS_CELL.patch; record in docs/TOMBSTONES.md.
        var row_kernel = nc <= PCS_ROW_MAX_NC
        if row_kernel:
            ctx.enqueue_function[pcs_conv_row_kernel](
                cur, d_sk.unsafe_ptr(), nxt, Int64(n), Int64(nc), Int64(degree), Int64(p),
                grid_dim=n, block_dim=PCS_ROW_TPB,
            )
        else:
            ctx.enqueue_function[pcs_conv_kernel](
                cur, d_sk.unsafe_ptr(), nxt, Int64(n), Int64(nc), Int64(degree), Int64(p),
                grid_dim=_grid(cells), block_dim=(BLOCK if cells > 1 else 1),
            )
        var t = cur
        cur = nxt
        nxt = t
        cur_is_a = not cur_is_a
    if cur_is_a:
        _down(ctx, d_a, res, cells)
    else:
        _down(ctx, d_b, res, cells)
    ctx.synchronize()
    _ = d_x^
    _ = d_hi^
    _ = d_hb^
    _ = d_sk^
    _ = d_a^
    _ = d_b^
    _ = ctx^


comptime KNN_TILE_TPB = 128
comptime KNN_TILE_ROWS = 64
comptime KNN_TILE_MAX_D = 64

#: lane/fam2-neighbors (2026-10-04), IDENTICAL on every vendor, the fused
#: k-NN behind LocalOutlierFactor, LabelPropagation / LabelSpreading and
#: KNNImputer's neighbor search (`knn_sq_tiled_kernel`, `knn_sq_tiled2_kernel`).
#: Neither switch changes a bit, so the host column (`knn_sq_item`) is untouched.
#:
#: XN_KNN_LEAN (IDENTICAL): one ftz per
#: pair-feature, not four. `knn_sq_item`'s step is
#: acc = ftz(fma(df, df, acc)), df = ftz(ftz(x) - ftz(y)). The inputs are
#: flushed once when they are staged (ftz is idempotent). The flush of df is
#: dropped: a subnormal df has df * df < 2^-252, so fma(df, df, acc) is acc
#: itself (acc is +0 or a normal number after its own ftz, and a term that
#: far under half an ulp of either never moves the rounding), the value the
#: flushed df = +-0 gives; a device that reads a subnormal operand as zero
#: computes the same.
#:
#: XN_KNN_PRUNE (IDENTICAL): a pair's
#: chain stops once its partial sum is not below its row's current k-th
#: distance. The chain never decreases (every term is >= 0), so the full
#: value would fail the insertion's strict `<` too: the same lists. In the
#: 2-D kernel a thread skips a feature chunk once all 16 of its pairs are
#: out (the rows' k-th distances are published in threadgroup memory per y
#: tile); in the row kernel the check runs every 8 features.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 6837570bd9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_XN_KNN_IDN` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime _XN_KNN_IDN = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_XN_KNN_IDN
# TOMBSTONE: MOJOLEARN_IDN_XN_KNN_LEAN_OFF (old path: four ftz per pair-feature in the IDENTICAL fused k-NN; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 50df4c2ba5.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_KNN_LEAN_OFF.patch; record in docs/TOMBSTONES.md.
comptime XN_KNN_LEAN = _XN_KNN_IDN
# TOMBSTONE: MOJOLEARN_IDN_XN_KNN_PRUNE_OFF (old path: every pair's chain run to the end in the IDENTICAL fused k-NN; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 2511f69d69.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_KNN_PRUNE_OFF.patch; record in docs/TOMBSTONES.md.
comptime XN_KNN_PRUNE = _XN_KNN_IDN


@always_inline
def _knn_in(v: Float32) -> Float32:
    """A staged input: flushed once under XN_KNN_LEAN."""
    comptime if XN_KNN_LEAN:
        return ftz(v)
    return v


@always_inline
def _knn_step(xv: Float32, yv: Float32, acc: Float32) -> Float32:
    """One feature of `knn_sq_item`'s chain; xv and yv are `_knn_in` values."""
    comptime if XN_KNN_LEAN:
        # the fold of a difference left unflushed: a subnormal difference squares below every acc word, so its flush
        # cannot change the word (the lean form); the one distance body (audit w530-t3a)
        return l2_sq_fold(acc, xv - yv)
    return l2_unexp_core(acc, ftz(xv), ftz(yv))  # the one distance body (audit w530-t3a)


def knn_sq_tiled_kernel(
    x: FP, y: FP, dist: FP, idx: IP, n_: Int64, m_: Int64, d_: Int64, k_: Int64, ex_: Int64,
):
    """`knn_sq_item` for x row t = this thread, with the y rows staged
    KNN_TILE_ROWS at a time in threadgroup memory (read-only between two
    barriers) instead of read by every thread from device memory. Candidate
    columns are offered in the same ascending order to the same strict-<
    insertion, each value by the item's statements, so the lists are the
    item's. d <= KNN_TILE_MAX_D."""
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var ex = Int(ex_)
    var tid = Int(thread_idx.x)
    var t = Int(block_idx.x) * KNN_TILE_TPB + tid
    var ys = stack_allocation[KNN_TILE_ROWS * KNN_TILE_MAX_D, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var inf = _bc[DType.float32](UInt32(0x7F800000))
    var live = t < n
    if live:
        for s in range(k):
            dist.unsafe_store(t * k + s, inf)
            idx.unsafe_store(t * k + s, Int32(-1))
    var worst = inf
    var j0 = 0
    while j0 < m:
        var rows = min(KNN_TILE_ROWS, m - j0)
        var q = tid
        while q < rows * d:
            ys[unsafe_offset=q] = _knn_in(y.unsafe_load(j0 * d + q))
            q += KNN_TILE_TPB
        barrier()
        if live:
            for jj in range(rows):
                var j = j0 + jj
                if ex != 0 and j == t:
                    continue
                var acc = Float32(0)
                for f in range(d):
                    acc = _knn_step(_knn_in(x.unsafe_load(t * d + f)), ys[unsafe_offset=jj * d + f], acc)
                    comptime if XN_KNN_PRUNE:
                        if (f & 7) == 7 and not (acc < worst):
                            break
                var v = acc
                if not (v < worst):
                    continue
                var s = k - 1
                while s > 0 and v < dist.unsafe_load(t * k + s - 1):
                    dist.unsafe_store(t * k + s, dist.unsafe_load(t * k + s - 1))
                    idx.unsafe_store(t * k + s, idx.unsafe_load(t * k + s - 1))
                    s -= 1
                dist.unsafe_store(t * k + s, v)
                idx.unsafe_store(t * k + s, Int32(j))
                worst = dist.unsafe_load(t * k + k - 1)
        barrier()
        j0 += rows


# lane/neural-pass101 (2026-10-01): the fused k-NN for any d, tiled in two
# dimensions. A block owns KNN2_TX rows of x; per KNN2_TY rows of y it builds
# the KNN2_TX x KNN2_TY distance tile, every pair's chain over the features
# ascending (KNN2_FC features of both rows staged in threadgroup memory at a
# time, each thread KNN2_PT pairs in registers), with knn_sq_item's
# statements, then the x row's thread offers the tile's columns in ascending
# order to the item's strict-< insertion. The same values in the same order,
# so the same lists. The one-thread-per-row kernel this replaces for d above
# KNN_TILE_MAX_D read every y row from device memory in every thread
# (LabelPropagation on istella, 220 features: 23 s at 20,000 rows on the M4);
# it stays only where the tile's threadgroup page does not fit.
comptime KNN2_TX = 64
comptime KNN2_TY = 64
comptime KNN2_FC = 16
comptime KNN2_TPB = 256
#: a thread's register block: KNN2_R x rows by KNN2_R y rows (16 x 16 threads)
comptime KNN2_R = 4
comptime KNN2_XS = KNN2_FC + 1  # padded rows (bank spread)
comptime KNN2_SMEM_BYTES = 4 * (KNN2_TX * KNN2_XS + KNN2_TY * KNN2_XS + KNN2_TX * (KNN2_TY + 1) + KNN2_TX)


def knn_sq_tiled2_kernel(
    x: FP, y: FP, dist: FP, idx: IP, n_: Int64, m_: Int64, d_: Int64, k_: Int64, ex_: Int64,
):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var ex = Int(ex_)
    var tid = Int(thread_idx.x)
    var x0 = Int(block_idx.x) * KNN2_TX
    var xs = stack_allocation[KNN2_TX * KNN2_XS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var ys = stack_allocation[KNN2_TY * KNN2_XS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var dt = stack_allocation[KNN2_TX * (KNN2_TY + 1), Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    # XN_KNN_PRUNE: the block's rows' current k-th distances
    var ws = stack_allocation[KNN2_TX, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var inf = _bc[DType.float32](UInt32(0x7F800000))
    var t = x0 + tid
    var owner = tid < KNN2_TX and t < n
    var worst = inf
    if owner:
        for s in range(k):
            dist.unsafe_store(t * k + s, inf)
            idx.unsafe_store(t * k + s, Int32(-1))
    var ta = tid // 16
    var tb = tid - ta * 16
    comptime if XN_KNN_PRUNE:
        if tid < KNN2_TX:
            ws[unsafe_offset=tid] = worst
        barrier()
    var j0 = 0
    while j0 < m:
        var rows = min(KNN2_TY, m - j0)
        var acc = Array[Float32, KNN2_R * KNN2_R](fill=Float32(0))
        # XN_KNN_PRUNE: this thread's four rows' k-th distances for this y
        # tile (written before the barrier that ended the last tile), and
        # whether all 16 of its pairs are out
        var wv = Array[Float32, KNN2_R](fill=inf)
        var dead = False
        comptime if XN_KNN_PRUNE:
            comptime for i in range(KNN2_R):
                wv[i] = ws[unsafe_offset=ta + 16 * i]
        var f0 = 0
        while f0 < d:
            var fc = min(KNN2_FC, d - f0)
            var q = tid
            while q < KNN2_TX * KNN2_FC:
                var r = q // KNN2_FC
                var f = q - r * KNN2_FC
                xs[unsafe_offset=r * KNN2_XS + f] = _knn_in(x.unsafe_load((x0 + r) * d + f0 + f)) if (x0 + r < n and f < fc) else Float32(0)
                ys[unsafe_offset=r * KNN2_XS + f] = _knn_in(y.unsafe_load((j0 + r) * d + f0 + f)) if (r < rows and f < fc) else Float32(0)
                q += KNN2_TPB
            barrier()
            if not dead:
                for f in range(fc):
                    var xv = Array[Float32, KNN2_R](fill=Float32(0))
                    var yv = Array[Float32, KNN2_R](fill=Float32(0))
                    comptime for i in range(KNN2_R):
                        xv[i] = xs[unsafe_offset=(ta + 16 * i) * KNN2_XS + f]
                        yv[i] = ys[unsafe_offset=(tb + 16 * i) * KNN2_XS + f]
                    comptime for i in range(KNN2_R):
                        comptime for jj in range(KNN2_R):
                            acc[i * KNN2_R + jj] = _knn_step(xv[i], yv[jj], acc[i * KNN2_R + jj])
                comptime if XN_KNN_PRUNE:
                    var alive = False
                    comptime for i in range(KNN2_R):
                        comptime for jj in range(KNN2_R):
                            if acc[i * KNN2_R + jj] < wv[i]:
                                alive = True
                    dead = not alive
            barrier()
            f0 += KNN2_FC
        comptime for i in range(KNN2_R):
            comptime for jj in range(KNN2_R):
                dt[unsafe_offset=(ta + 16 * i) * (KNN2_TY + 1) + tb + 16 * jj] = acc[i * KNN2_R + jj]
        barrier()
        if owner:
            for bb in range(rows):
                var j = j0 + bb
                if ex != 0 and j == t:
                    continue
                var v = dt[unsafe_offset=tid * (KNN2_TY + 1) + bb]
                if not (v < worst):
                    continue
                var s = k - 1
                while s > 0 and v < dist.unsafe_load(t * k + s - 1):
                    dist.unsafe_store(t * k + s, dist.unsafe_load(t * k + s - 1))
                    idx.unsafe_store(t * k + s, idx.unsafe_load(t * k + s - 1))
                    s -= 1
                dist.unsafe_store(t * k + s, v)
                idx.unsafe_store(t * k + s, Int32(j))
                worst = dist.unsafe_load(t * k + k - 1)
            comptime if XN_KNN_PRUNE:
                ws[unsafe_offset=tid] = worst
        barrier()
        j0 += rows


def op_knn_sq_tiled(
    x: Int, y: Int, dist: Int, idx: Int, n: Int, m: Int, d: Int, k: Int, exclude_self: Int,
    status: Int = 0,
) raises:
    """The fused k-NN (`knn_sq`) with y staged per block; d above
    KNN_TILE_MAX_D takes the one-thread-per-row item kernel. `status` (lane
    a8b-device-x-neighbors-rest; 0: not asked): the host int32 word that
    receives the finite status of `x`, tested behind its upload
    (`xn_finite_behind`)."""
    if d > KNN_TILE_MAX_D:
        # the 2-D tiled kernel's threadgroup pages (25,344 bytes) under every
        # column's limit, or the row kernel (every shared page has a fits gate)
        # TOMBSTONE: MOJOLEARN_XN_KNN_ROWWISE (unmeasured opt-in arm: forced the row kernel above KNN_TILE_MAX_D) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 02e970ed32.
        # Restore: git apply experiments/removed/MOJOLEARN_XN_KNN_ROWWISE.patch; record in docs/TOMBSTONES.md.
        comptime if not lib_smem_page_fits_for[TARGET_COLUMN, KNN2_SMEM_BYTES]():
            op_knn_sq(x, y, dist, idx, n, m, d, k, exclude_self, status)
            return
        # direct device copies in and out (no host-thread staging)
        var ctx2 = xn_ctx()
        var d_x2 = ctx2.enqueue_create_buffer[DType.float32](max(n * d, 1))
        var d_y2 = ctx2.enqueue_create_buffer[DType.float32](max(m * d, 1))
        # THE FOLD X WORD (core/fold_x_device.mojo): a negative `x` / `y` names an x_prep store slot (a fold's
        # rows, or a fitted state's resident rows, lane vdf-scope-cluster5); one device-to-device copy then.
        if n * d > 0:
            fold_x_fill(ctx2, d_x2, x, n * d)
        var d_s2 = xn_finite_behind(ctx2, d_x2, n * d, status)
        if m * d > 0:
            fold_x_fill(ctx2, d_y2, y, m * d)
        var d_dist2 = ctx2.enqueue_create_buffer[DType.float32](max(n * k, 1))
        var d_idx2 = _buf_i(ctx2, 0, n * k, False)
        ctx2.enqueue_function[knn_sq_tiled2_kernel](
            d_x2.unsafe_ptr(), d_y2.unsafe_ptr(), d_dist2.unsafe_ptr(), d_idx2.unsafe_ptr(),
            Int64(n), Int64(m), Int64(d), Int64(k), Int64(exclude_self),
            grid_dim=(n + KNN2_TX - 1) // KNN2_TX, block_dim=KNN2_TPB,
        )
        _down(ctx2, d_dist2, dist, n * k)  # (host words, or a slot; lane w1144)
        _down_i(ctx2, d_idx2, idx, n * k)
        ctx2.synchronize()
        _ = d_s2^
        _ = d_x2^
        _ = d_y2^
        _ = d_dist2^
        _ = d_idx2^
        _ = ctx2^
        return
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_s = xn_finite_behind(ctx, d_x, n * d, status)
    var d_y = _buf(ctx, y, m * d, True)
    var d_dist = _buf(ctx, 0, n * k, False)
    var d_idx = _buf_i(ctx, 0, n * k, False)
    ctx.enqueue_function[knn_sq_tiled_kernel](
        d_x.unsafe_ptr(), d_y.unsafe_ptr(), d_dist.unsafe_ptr(), d_idx.unsafe_ptr(),
        Int64(n), Int64(m), Int64(d), Int64(k), Int64(exclude_self),
        grid_dim=(n + KNN_TILE_TPB - 1) // KNN_TILE_TPB, block_dim=KNN_TILE_TPB,
    )
    _down(ctx, d_dist, dist, n * k)
    _down_i(ctx, d_idx, idx, n * k)
    ctx.synchronize()
    _ = d_s^
    _ = d_x^
    _ = d_y^
    _ = d_dist^
    _ = d_idx^
    _ = ctx^


comptime IMP_TPB = 128
comptime IMP_ROWS = 64
comptime IMP_MAX_D = 64


def knn_impute_tiled_kernel(
    cells: IP, x: FP, fx: FP, best_d: FP, best_i: IP, res: FP,
    n_: Int64, m_: Int64, d_: Int64, k_: Int64, weights_: Int64, nc_: Int64,
):
    """`knn_impute_cell_item` for the missing cell of this thread, with the
    fit rows staged IMP_ROWS at a time in threadgroup memory. The donor scan
    is `knn_impute_item`'s statements with fx read from the stage, donors in
    the same ascending order; the tail is `knn_impute_finish`. d <= IMP_MAX_D."""
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var nc = Int(nc_)
    var tid = Int(thread_idx.x)
    var q0 = Int(block_idx.x) * IMP_TPB + tid
    var fs = stack_allocation[IMP_ROWS * IMP_MAX_D, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var live = q0 < nc
    var t = 0
    var r = 0
    var c = 0
    if live:
        t = Int(cells.unsafe_load(q0))
        r = t // d
        c = t - r * d
    var inf = _bc[DType.float32](UInt32(0x7F800000))
    var bd = best_d.unsafe_offset(t * k)
    var bi = best_i.unsafe_offset(t * k)
    if live:
        for s in range(k):
            bd.unsafe_store(s, inf)
            bi.unsafe_store(s, Int32(-1))
    var n_donors = 0
    var j0 = 0
    while j0 < m:
        var rows = min(IMP_ROWS, m - j0)
        var q = tid
        while q < rows * d:
            fs[unsafe_offset=q] = fx.unsafe_load(j0 * d + q)
            q += IMP_TPB
        barrier()
        if live:
            for jj in range(rows):
                var j = j0 + jj
                var dv = fs[unsafe_offset=jj * d + c]
                if dv != dv:
                    continue
                n_donors += 1
                var acc = Float32(0)
                var present = 0
                for f in range(d):
                    var a = x.unsafe_load(r * d + f)
                    var b = fs[unsafe_offset=jj * d + f]
                    if a != a or b != b:
                        continue
                    present += 1
                    acc = l2_unexp_core(acc, ftz(a), ftz(b))  # the one distance body (audit w530-t3a)
                if present == 0:
                    continue
                var sq = ftz(identical_mul(ftz(identical_div(acc, Float32(present))), Float32(d)))
                var dist = ftz(identical_sqrt(sq))
                if not (dist < bd.unsafe_load(k - 1)):
                    continue
                var s = k - 1
                while s > 0 and dist < bd.unsafe_load(s - 1):
                    bd.unsafe_store(s, bd.unsafe_load(s - 1))
                    bi.unsafe_store(s, bi.unsafe_load(s - 1))
                    s -= 1
                bd.unsafe_store(s, dist)
                bi.unsafe_store(s, Int32(j))
        barrier()
        j0 += rows
    if live:
        knn_impute_finish(t, fx, bd, bi, res, m, d, k, Int(weights_), n_donors)


def op_knn_impute_tiled(
    cells: Int, x: Int, fx: Int, res: Int,
    n: Int, m: Int, d: Int, k: Int, weights: Int, nc: Int,
) raises:
    """`knn_impute_cells` with the fit rows staged per block; d above
    IMP_MAX_D takes the per-cell item kernel. Default: the row pass
    `_op_knn_impute_rows` (one distance pass per query row, any d)."""
    comptime if IMR_ROWDIST:
        if nc > 0:
            _op_knn_impute_rows(cells, x, fx, res, n, m, d, k, weights, nc)
        return
    if d > IMP_MAX_D:
        op_knn_impute_cells(cells, x, fx, res, n, m, d, k, weights, nc)
        return
    var ctx = xn_ctx()
    var d_cells = _buf_i(ctx, cells, nc, True)
    var d_x = _buf(ctx, x, n * d, True)
    var d_fx = _buf(ctx, fx, m * d, True)
    var d_bd = _buf(ctx, 0, n * d * k, False)
    var d_bi = _buf_i(ctx, 0, n * d * k, False)
    # A present cell keeps x: res starts as a device copy of x (lane vdf-scope-cluster6).
    var d_res = _buf(ctx, 0, n * d, False)
    if n * d > 0:
        ctx.enqueue_copy(dst_buf=d_res, src_buf=d_x)
    # TOMBSTONE: MOJOLEARN_XN_IMPUTE_NO_SPLIT (unmeasured opt-in arm: forced the tiled KNNImputer kernel) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 2d1d60acad.
    # Restore: git apply experiments/removed/MOJOLEARN_XN_IMPUTE_NO_SPLIT.patch; record in docs/TOMBSTONES.md.
    var split = k <= IMPS_KMAX
    if split:
        ctx.enqueue_function[knn_impute_split_kernel](
            d_cells.unsafe_ptr(), d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_bd.unsafe_ptr(), d_bi.unsafe_ptr(),
            d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d), Int64(k), Int64(weights), Int64(nc),
            grid_dim=(nc + IMPS_CELLS - 1) // IMPS_CELLS, block_dim=IMPS_TPB,
        )
    else:
        ctx.enqueue_function[knn_impute_tiled_kernel](
            d_cells.unsafe_ptr(), d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_bd.unsafe_ptr(), d_bi.unsafe_ptr(),
            d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d), Int64(k), Int64(weights), Int64(nc),
            grid_dim=(nc + IMP_TPB - 1) // IMP_TPB, block_dim=IMP_TPB,
        )
    # TOMBSTONE: MOJOLEARN_XN_FAST_IMPUTE_TIE_MEAN_OFF (old path: the lower-index tie rule of KNNImputer; EXP:2125 A/B owed, never run) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at ac1f01c0f3.
    # Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_IMPUTE_TIE_MEAN_OFF.patch; record in docs/TOMBSTONES.md.
    # The tie-mean launch records no out_min on this route (listed 0). A one-word stand-in,
    # never read: the same buffer cannot be passed twice to one launch (mutable aliasing is
    # refused). Declared here so it outlives the queued launch (named again after the wait).
    var d_nomin = _buf(ctx, 0, 1, False)
    if weights == 0:
        ctx.enqueue_function[knn_impute_tie_mean_kernel](
            d_cells.unsafe_ptr(), d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_bd.unsafe_ptr(), d_bi.unsafe_ptr(),
            d_nomin.unsafe_ptr(), d_res.unsafe_ptr(), Int64(m), Int64(d), Int64(k), Int64(nc), Int64(0),
            grid_dim=(nc + IMP_TPB - 1) // IMP_TPB, block_dim=IMP_TPB,
        )
    _down(ctx, d_res, res, n * d)
    ctx.synchronize()
    _ = d_nomin^
    _ = d_cells^
    _ = d_x^
    _ = d_fx^
    _ = d_bd^
    _ = d_bi^
    _ = d_res^
    _ = ctx^


# KNNImputer's tie mean: the rule and its history are at
# `knn_impute_tie_mean_item` in x_neighbors/items.mojo (every mode and vendor and
# the host column since lane quality-fix-identical, 2026-10-15). This kernel
# runs `knn_impute_tie_mean_item`'s statements with the fit rows staged per
# block (d <= IMP_MAX_D); `knn_impute_tie_mean_cells_kernel` runs the item
# itself for any d.


def knn_impute_tie_mean_cells_kernel(
    cells: IP, x: FP, fx: FP, best_d: FP, best_i: IP, out_min: FP, res: FP,
    m_: Int64, d_: Int64, k_: Int64, nc_: Int64, listed_: Int64,
):
    """`knn_impute_tie_mean_item` for each missing cell of the compact list,
    one thread per cell (the row pass's d above IMP_MAX_D). `listed_` != 0
    (the row pass, which records `out_min`): a cell with no donor outside
    its list at D_k takes `knn_impute_tie_mean_listed` (the same words from
    the k listed donors) and skips the m x d rescan."""
    var q = Int(block_idx.x) * IMP_TPB + Int(thread_idx.x)
    if q >= Int(nc_):
        return
    var t = Int(cells.unsafe_load(q))
    if Int(listed_) != 0 and knn_impute_tie_mean_listed(t, fx, best_d, best_i, out_min, res, Int(d_), Int(k_)):
        return
    knn_impute_tie_mean_item(t, x, fx, best_d, best_i, res, Int(m_), Int(d_), Int(k_))


def knn_impute_tie_mean_kernel(
    cells: IP, x: FP, fx: FP, best_d: FP, best_i: IP, out_min: FP, res: FP,
    m_: Int64, d_: Int64, k_: Int64, nc_: Int64, listed_: Int64,
):
    """Rewrites the imputed value of each missing cell whose scan found k
    donors as the tie mean (above). Fewer than k donors: every donor is
    already used, the scan's value stays."""
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var nc = Int(nc_)
    var tid = Int(thread_idx.x)
    var q0 = Int(block_idx.x) * IMP_TPB + tid
    var fs = stack_allocation[IMP_ROWS * IMP_MAX_D, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var live = q0 < nc
    var t = 0
    var r = 0
    var c = 0
    var dk = Float32(0)
    if live:
        t = Int(cells.unsafe_load(q0))
        r = t // d
        c = t - r * d
        if Int(best_i.unsafe_load(t * k + k - 1)) < 0:
            live = False
        elif Int(listed_) != 0 and knn_impute_tie_mean_listed(t, fx, best_d, best_i, out_min, res, d, k):
            # no donor outside the list at D_k: done from the list (the
            # thread still stages its share of the fit rows below)
            live = False
        else:
            dk = best_d.unsafe_load(t * k + k - 1)
    var sum_lt = Float32(0)
    var sum_eq = Float32(0)
    var c_lt = 0
    var c_eq = 0
    var j0 = 0
    while j0 < m:
        var rows = min(IMP_ROWS, m - j0)
        var q = tid
        while q < rows * d:
            fs[unsafe_offset=q] = fx.unsafe_load(j0 * d + q)
            q += IMP_TPB
        barrier()
        if live:
            for jj in range(rows):
                var dv = fs[unsafe_offset=jj * d + c]
                if dv != dv:
                    continue
                var acc = Float32(0)
                var present = 0
                for f in range(d):
                    var a = x.unsafe_load(r * d + f)
                    var b = fs[unsafe_offset=jj * d + f]
                    if a != a or b != b:
                        continue
                    present += 1
                    acc = l2_unexp_core(acc, ftz(a), ftz(b))  # the one distance body (audit w530-t3a)
                if present == 0:
                    continue
                var sq = ftz(identical_mul(ftz(identical_div(acc, Float32(present))), Float32(d)))
                var dist = ftz(identical_sqrt(sq))
                if dist < dk:
                    sum_lt = _add(sum_lt, dv)
                    c_lt += 1
                elif dist == dk:
                    sum_eq = _add(sum_eq, dv)
                    c_eq += 1
        barrier()
        j0 += rows
    if live and c_eq > 0 and c_lt < k:
        var fill = ftz(identical_mul(ftz(identical_div(sum_eq, Float32(c_eq))), Float32(k - c_lt)))
        res.unsafe_store(t, ftz(identical_div(_add(sum_lt, fill), Float32(k))))


comptime IMPS_TPB = 128
comptime IMPS_SPLIT = 8
comptime IMPS_CELLS = IMPS_TPB // IMPS_SPLIT
comptime IMPS_ROWS = 32
comptime IMPS_KMAX = 16


def knn_impute_split_kernel(
    cells: IP, x: FP, fx: FP, best_d: FP, best_i: IP, res: FP,
    n_: Int64, m_: Int64, d_: Int64, k_: Int64, weights_: Int64, nc_: Int64,
):
    """`knn_impute_tiled_kernel` with each missing cell's donor scan split
    over IMPS_SPLIT threads (donor j to split j % IMPS_SPLIT, ascending
    within a split), then merged. The item's insertion (strict <, donors
    ascending) keeps exactly the k smallest donors by (distance, donor
    index), ties to the lower index; each split keeps that for its donors,
    and the merge takes the k smallest (distance, index) pairs of the
    splits' lists, which is the same list. Distances by the item's
    statements; n_donors is the sum of the splits' counts; the tail is
    `knn_impute_finish`. k <= IMPS_KMAX, d <= IMP_MAX_D."""
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var nc = Int(nc_)
    var tid = Int(thread_idx.x)
    var ci = tid // IMPS_SPLIT
    var sp = tid - ci * IMPS_SPLIT
    var q0 = Int(block_idx.x) * IMPS_CELLS + ci
    var fs = stack_allocation[IMPS_ROWS * IMP_MAX_D, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var pd = stack_allocation[IMPS_TPB * IMPS_KMAX, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var pi = stack_allocation[IMPS_TPB * IMPS_KMAX, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var pn = stack_allocation[IMPS_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var live = q0 < nc
    var t = 0
    var r = 0
    var c = 0
    if live:
        t = Int(cells.unsafe_load(q0))
        r = t // d
        c = t - r * d
    var inf = _bc[DType.float32](UInt32(0x7F800000))
    var lb = tid * IMPS_KMAX
    for s in range(k):
        pd[unsafe_offset=lb + s] = inf
        pi[unsafe_offset=lb + s] = Int32(-1)
    var n_donors = 0
    var j0 = 0
    while j0 < m:
        var rows = min(IMPS_ROWS, m - j0)
        var q = tid
        while q < rows * d:
            fs[unsafe_offset=q] = fx.unsafe_load(j0 * d + q)
            q += IMPS_TPB
        barrier()
        if live:
            var jj = sp
            while jj < rows:
                var j = j0 + jj
                var dv = fs[unsafe_offset=jj * d + c]
                if dv == dv:
                    n_donors += 1
                    var acc = Float32(0)
                    var present = 0
                    for f in range(d):
                        var a = x.unsafe_load(r * d + f)
                        var b = fs[unsafe_offset=jj * d + f]
                        if a != a or b != b:
                            continue
                        present += 1
                        acc = l2_unexp_core(acc, ftz(a), ftz(b))  # the one distance body (audit w530-t3a)
                    if present != 0:
                        var sq = ftz(identical_mul(ftz(identical_div(acc, Float32(present))), Float32(d)))
                        var dist = ftz(identical_sqrt(sq))
                        if dist < pd[unsafe_offset=lb + k - 1]:
                            var s = k - 1
                            while s > 0 and dist < pd[unsafe_offset=lb + s - 1]:
                                pd[unsafe_offset=lb + s] = pd[unsafe_offset=lb + s - 1]
                                pi[unsafe_offset=lb + s] = pi[unsafe_offset=lb + s - 1]
                                s -= 1
                            pd[unsafe_offset=lb + s] = dist
                            pi[unsafe_offset=lb + s] = Int32(j)
                jj += IMPS_SPLIT
        barrier()
        j0 += rows
    pn[unsafe_offset=tid] = Int32(n_donors)
    barrier()
    if live and sp == 0:
        var bd = best_d.unsafe_offset(t * k)
        var bi = best_i.unsafe_offset(t * k)
        var total = 0
        var head = Array[Int, IMPS_SPLIT](fill=0)
        for u in range(IMPS_SPLIT):
            total += Int(pn[unsafe_offset=tid + u])
        for s in range(k):
            var best_u = -1
            var best_d_v = inf
            var best_j = Int32(-1)
            for u in range(IMPS_SPLIT):
                var h = head[u]
                if h < k:
                    var ix = pi[unsafe_offset=(tid + u) * IMPS_KMAX + h]
                    if ix >= 0:
                        var dv2 = pd[unsafe_offset=(tid + u) * IMPS_KMAX + h]
                        if best_u < 0 or dv2 < best_d_v or (dv2 == best_d_v and ix < best_j):
                            best_u = u
                            best_d_v = dv2
                            best_j = ix
            if best_u < 0:
                bd.unsafe_store(s, inf)
                bi.unsafe_store(s, Int32(-1))
            else:
                bd.unsafe_store(s, best_d_v)
                bi.unsafe_store(s, best_j)
                head[best_u] = head[best_u] + 1
        knn_impute_finish(t, fx, bd, bi, res, m, d, k, Int(weights_), total)


# ============================================================================
# KNNImputer: ONE DISTANCE PASS PER QUERY ROW (lane gap-small-members,
# 2026-10-08, plan plan gaps-2026-10-08 (git history) section 11). The cell
# kernels above recompute the row-to-donor distance once per MISSING CELL:
# a row with three missing cells scans the m fit rows x d features three
# times, one thread at a time (one-thread-per-cell, 2,331 ms on the L40S
# board against 23 ms). Here a block takes IMR_G query rows that have a
# missing cell, computes the IMR_G x IMR_JT distance tile of those rows
# against IMR_JT fit rows in registers (the knn_sq_tiled2_kernel layout:
# features staged IMR_FC at a time, each thread IMR_R x IMR_R pairs), and
# then every missing cell of those rows offers the tile's donors to its
# list. Bits: each pair's distance is `knn_impute_item`'s statements (the
# masked squared differences folded over f ascending by identical_mul_add,
# the present count, the d / present scale, the sqrt) on the same values,
# and each cell takes the donors j ascending through the item's strict-<
# insertion, so the k smallest (distance, donor index) pairs, ties to the
# lower index: the same list and the same result as the item and the host
# column. The donor count of cell (r, c) is m minus the NaN count of fit
# column c (an exact integer count). No fold depends on the launch
# geometry, the SM count or the warp width. The row list is compacted by
# an atomic counter, so its ORDER varies run to run and vendor to vendor;
# each cell's output depends only on its own row and the fit data, never
# on its slot, so the output bits do not. No dimension rule: any d (the
# features are chunked), any k (the lists live in the cell's best_d /
# best_i scratch, as in knn_sq_tiled2_kernel). Tile sizes come from the
# threadgroup page (IMR_SMEM_BYTES under every column's limit; the fits gate
# keeps the cell kernels where it does not fit).
# ============================================================================
comptime IMR_G = 64
comptime IMR_JT = 64
comptime IMR_FC = 16
comptime IMR_TPB = 256
#: a thread's register block: IMR_R query rows by IMR_R fit rows (16 x 16 threads)
comptime IMR_R = 4
comptime IMR_XS = IMR_FC + 1  # padded rows (bank spread)
comptime IMR_SMEM_BYTES = 4 * (IMR_G * IMR_XS + IMR_JT * IMR_XS + IMR_G * (IMR_JT + 1) + 4 * IMR_G)
# TOMBSTONE: MOJOLEARN_XN_IMPUTE_ROWDIST_OFF (old path: the per-cell KNNImputer kernels where the row tile fits; EXP:1650 A/B owed, never run) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 5384f50cc6.
# Restore: git apply experiments/removed/MOJOLEARN_XN_IMPUTE_ROWDIST_OFF.patch; record in docs/TOMBSTONES.md.
comptime IMR_ROWDIST = lib_smem_page_fits_for[TARGET_COLUMN, IMR_SMEM_BYTES]()


def knn_impute_rows_head_kernel(cells: IP, rq: IP, rc: IP, counter: IP, d_: Int64, nc_: Int64):
    """Thread per missing cell (cell ids ascending, so a row's cells are one
    run): the first cell of each row takes a slot of the row list and
    stores its run (first cell, count). Slot order is the atomic's."""
    var d = Int(d_)
    var nc = Int(nc_)
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= nc:
        return
    var r = Int(cells.unsafe_load(q)) // d
    if q > 0 and Int(cells.unsafe_load(q - 1)) // d == r:
        return
    var u = q + 1
    while u < nc and Int(cells.unsafe_load(u)) // d == r:
        u += 1
    var slot = Int(Atomic[Int32].fetch_add(counter, Int32(1)))
    rq.unsafe_store(slot, Int32(q))
    rc.unsafe_store(slot, Int32(u - q))


def knn_impute_rows_kernel(
    cells: IP, rq: IP, rc: IP, counter: IP, colmiss: IP, x: FP, fx: FP, best_d: FP, best_i: IP, out_min: FP, res: FP,
    m_: Int64, d_: Int64, k_: Int64, weights_: Int64,
):
    """Block per IMR_G slots of the row list: the rows' distance tiles to
    the fit rows, IMR_JT at a time, then each missing cell of the rows
    (cell e of the block to thread e % IMR_TPB, fixed for the whole scan)
    offers the tile's donors ascending; the tail is `knn_impute_finish`."""
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var tid = Int(thread_idx.x)
    var s0 = Int(block_idx.x) * IMR_G
    var nrows = Int(counter.unsafe_load(0))
    if s0 >= nrows:
        return
    var G = min(IMR_G, nrows - s0)
    var xs = stack_allocation[IMR_G * IMR_XS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var fs = stack_allocation[IMR_JT * IMR_XS, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var dt = stack_allocation[IMR_G * (IMR_JT + 1), Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var rq_s = stack_allocation[IMR_G, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rc_s = stack_allocation[IMR_G, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var rr_s = stack_allocation[IMR_G, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var ro_s = stack_allocation[IMR_G, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    if tid < G:
        var q0 = Int(rq.unsafe_load(s0 + tid))
        rq_s[unsafe_offset=tid] = Int32(q0)
        rc_s[unsafe_offset=tid] = rc.unsafe_load(s0 + tid)
        rr_s[unsafe_offset=tid] = Int32(Int(cells.unsafe_load(q0)) // d)
    barrier()
    if tid < G:
        # the slot's first cell within the block: the counts of the slots before it
        var o = 0
        for u in range(tid):
            o += Int(rc_s[unsafe_offset=u])
        ro_s[unsafe_offset=tid] = Int32(o)
    barrier()
    var n_cells = Int(ro_s[unsafe_offset=G - 1]) + Int(rc_s[unsafe_offset=G - 1])
    var inf = _bc[DType.float32](UInt32(0x7F800000))
    var qnan = _bc[DType.float32](UInt32(0x7FC00000))
    # seed this thread's cells' lists
    var e = tid
    while e < n_cells:
        var lo = 0
        var hi = G - 1
        while lo < hi:
            var mid = (lo + hi + 1) // 2
            if Int(ro_s[unsafe_offset=mid]) <= e:
                lo = mid
            else:
                hi = mid - 1
        var t = Int(cells.unsafe_load(Int(rq_s[unsafe_offset=lo]) + e - Int(ro_s[unsafe_offset=lo])))
        for s in range(k):
            best_d.unsafe_store(t * k + s, inf)
            best_i.unsafe_store(t * k + s, Int32(-1))
        out_min.unsafe_store(t, inf)
        e += IMR_TPB
    var ta = tid // 16
    var tb = tid - ta * 16
    var j0 = 0
    while j0 < m:
        var rows = min(IMR_JT, m - j0)
        var acc = Array[Float32, IMR_R * IMR_R](fill=Float32(0))
        var pres = Array[Int, IMR_R * IMR_R](fill=0)
        var f0 = 0
        while f0 < d:
            var fc = min(IMR_FC, d - f0)
            var q = tid
            while q < IMR_G * IMR_FC:
                var g = q // IMR_FC
                var f = q - g * IMR_FC
                xs[unsafe_offset=g * IMR_XS + f] = x.unsafe_load(Int(rr_s[unsafe_offset=g]) * d + f0 + f) if (g < G and f < fc) else Float32(0)
                q += IMR_TPB
            q = tid
            while q < IMR_JT * IMR_FC:
                var jr = q // IMR_FC
                var f = q - jr * IMR_FC
                fs[unsafe_offset=jr * IMR_XS + f] = fx.unsafe_load((j0 + jr) * d + f0 + f) if (jr < rows and f < fc) else Float32(0)
                q += IMR_TPB
            barrier()
            for f in range(fc):
                var xv = Array[Float32, IMR_R](fill=Float32(0))
                var yv = Array[Float32, IMR_R](fill=Float32(0))
                comptime for i in range(IMR_R):
                    xv[i] = xs[unsafe_offset=(ta + 16 * i) * IMR_XS + f]
                    yv[i] = fs[unsafe_offset=(tb + 16 * i) * IMR_XS + f]
                comptime for i in range(IMR_R):
                    comptime for jj in range(IMR_R):
                        var a = xv[i]
                        var b = yv[jj]
                        # knn_impute_item: a NaN on either side skips the feature
                        if a == a and b == b:
                            pres[i * IMR_R + jj] += 1
                            acc[i * IMR_R + jj] = l2_unexp_core(acc[i * IMR_R + jj], ftz(a), ftz(b))  # the one distance body (audit w530-t3a)
            barrier()
            f0 += IMR_FC
        comptime for i in range(IMR_R):
            comptime for jj in range(IMR_R):
                var p = pres[i * IMR_R + jj]
                # no feature present on both sides: no finite distance, never
                # taken (NaN < worst is false), as the item's `continue`
                var v = qnan
                if p != 0:
                    var sq = ftz(identical_mul(ftz(identical_div(acc[i * IMR_R + jj], Float32(p))), Float32(d)))
                    v = ftz(identical_sqrt(sq))
                dt[unsafe_offset=(ta + 16 * i) * (IMR_JT + 1) + tb + 16 * jj] = v
        barrier()
        e = tid
        while e < n_cells:
            var lo = 0
            var hi = G - 1
            while lo < hi:
                var mid = (lo + hi + 1) // 2
                if Int(ro_s[unsafe_offset=mid]) <= e:
                    lo = mid
                else:
                    hi = mid - 1
            var t = Int(cells.unsafe_load(Int(rq_s[unsafe_offset=lo]) + e - Int(ro_s[unsafe_offset=lo])))
            var c = t - Int(rr_s[unsafe_offset=lo]) * d
            var bd = best_d.unsafe_offset(t * k)
            var bi = best_i.unsafe_offset(t * k)
            var worst = bd.unsafe_load(k - 1)
            # fb-infer/D: the smallest distance of a donor left out of the
            # list (rejected, or evicted from slot k - 1); the tie-mean pass
            # skips its m x d rescan when it is above D_k
            # (`knn_impute_tie_mean_listed`). A NaN distance (no shared
            # feature) is never a donor and never compares below.
            var omin = out_min.unsafe_load(t)
            for bb in range(rows):
                var j = j0 + bb
                var dv = fx.unsafe_load(j * d + c)
                if dv != dv:
                    continue
                var v = dt[unsafe_offset=lo * (IMR_JT + 1) + bb]
                if not (v < worst):
                    if v < omin:
                        omin = v
                    continue
                if Int(bi.unsafe_load(k - 1)) >= 0 and worst < omin:
                    omin = worst
                var s = k - 1
                while s > 0 and v < bd.unsafe_load(s - 1):
                    bd.unsafe_store(s, bd.unsafe_load(s - 1))
                    bi.unsafe_store(s, bi.unsafe_load(s - 1))
                    s -= 1
                bd.unsafe_store(s, v)
                bi.unsafe_store(s, Int32(j))
                worst = bd.unsafe_load(k - 1)
            out_min.unsafe_store(t, omin)
            e += IMR_TPB
        barrier()
        j0 += rows
    e = tid
    while e < n_cells:
        var lo = 0
        var hi = G - 1
        while lo < hi:
            var mid = (lo + hi + 1) // 2
            if Int(ro_s[unsafe_offset=mid]) <= e:
                lo = mid
            else:
                hi = mid - 1
        var t = Int(cells.unsafe_load(Int(rq_s[unsafe_offset=lo]) + e - Int(ro_s[unsafe_offset=lo])))
        var c = t - Int(rr_s[unsafe_offset=lo]) * d
        # the item's donor count: the fit rows with column c present
        var n_donors = m - Int(colmiss.unsafe_load(c))
        knn_impute_finish(t, fx, best_d.unsafe_offset(t * k), best_i.unsafe_offset(t * k), res, m, d, k, Int(weights_), n_donors)
        e += IMR_TPB


def _op_knn_impute_rows(
    cells: Int, x: Int, fx: Int, res: Int,
    n: Int, m: Int, d: Int, k: Int, weights: Int, nc: Int,
) raises:
    """`op_knn_impute_tiled` by the row pass above: x, the fit rows and the
    cell list uploaded once, five launches, one download, one sync."""
    var ctx = xn_ctx()
    var d_cells = _buf_i(ctx, cells, nc, True)
    var d_x = _buf(ctx, x, n * d, True)
    var d_fx = _buf(ctx, fx, m * d, True)
    var d_bd = _buf(ctx, 0, n * d * k, False)
    var d_bi = _buf_i(ctx, 0, n * d * k, False)
    # A present cell keeps x: res starts as a device copy of x (lane vdf-scope-cluster6).
    var d_res = _buf(ctx, 0, n * d, False)
    if n * d > 0:
        ctx.enqueue_copy(dst_buf=d_res, src_buf=d_x)
    var d_cm = _buf_i(ctx, 0, d, False)
    var d_rq = _buf_i(ctx, 0, nc, False)
    var d_rc = _buf_i(ctx, 0, nc, False)
    var d_cnt = _buf_i(ctx, 0, 1, False)
    # per cell: the smallest distance of a donor the scan left out (seeded
    # +inf by the row kernel); the tie-mean pass reads it
    var d_mo = _buf(ctx, 0, n * d, False)
    d_cm.enqueue_fill(Int32(0))
    d_cnt.enqueue_fill(Int32(0))
    if m > 0 and d > 0:
        var nrb = (m + NC_RB - 1) // NC_RB
        var threads = nrb * d
        ctx.enqueue_function[nan_colmiss_kernel](d_fx.unsafe_ptr(), d_cm.unsafe_ptr(), Int64(m), Int64(d),
                                                 grid_dim=(threads + NC_TPB - 1) // NC_TPB, block_dim=NC_TPB)
    ctx.enqueue_function[knn_impute_rows_head_kernel](
        d_cells.unsafe_ptr(), d_rq.unsafe_ptr(), d_rc.unsafe_ptr(), d_cnt.unsafe_ptr(), Int64(d), Int64(nc),
        grid_dim=(nc + IMR_TPB - 1) // IMR_TPB, block_dim=IMR_TPB,
    )
    # at most min(n, nc) rows have a missing cell; blocks past the list's
    # count (read on the device) return at once
    var max_rows = min(n, nc)
    ctx.enqueue_function[knn_impute_rows_kernel](
        d_cells.unsafe_ptr(), d_rq.unsafe_ptr(), d_rc.unsafe_ptr(), d_cnt.unsafe_ptr(), d_cm.unsafe_ptr(),
        d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_bd.unsafe_ptr(), d_bi.unsafe_ptr(), d_mo.unsafe_ptr(), d_res.unsafe_ptr(),
        Int64(m), Int64(d), Int64(k), Int64(weights),
        grid_dim=(max_rows + IMR_G - 1) // IMR_G, block_dim=IMR_TPB,
    )
    # TOMBSTONE: MOJOLEARN_XN_FAST_IMPUTE_TIE_MEAN_OFF (old path: the lower-index tie rule of KNNImputer; EXP:2125 A/B owed, never run) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at ac1f01c0f3.
    # Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_IMPUTE_TIE_MEAN_OFF.patch; record in docs/TOMBSTONES.md.
    if weights == 0 and d <= IMP_MAX_D:
        ctx.enqueue_function[knn_impute_tie_mean_kernel](
            d_cells.unsafe_ptr(), d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_bd.unsafe_ptr(), d_bi.unsafe_ptr(),
            d_mo.unsafe_ptr(), d_res.unsafe_ptr(), Int64(m), Int64(d), Int64(k), Int64(nc), Int64(1),
            grid_dim=(nc + IMP_TPB - 1) // IMP_TPB, block_dim=IMP_TPB,
        )
    elif weights == 0:
        ctx.enqueue_function[knn_impute_tie_mean_cells_kernel](
            d_cells.unsafe_ptr(), d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_bd.unsafe_ptr(), d_bi.unsafe_ptr(),
            d_mo.unsafe_ptr(), d_res.unsafe_ptr(), Int64(m), Int64(d), Int64(k), Int64(nc), Int64(1),
            grid_dim=(nc + IMP_TPB - 1) // IMP_TPB, block_dim=IMP_TPB,
        )
    _down(ctx, d_res, res, n * d)
    ctx.synchronize()
    _ = d_cells^
    _ = d_x^
    _ = d_fx^
    _ = d_bd^
    _ = d_bi^
    _ = d_res^
    _ = d_cm^
    _ = d_rq^
    _ = d_rc^
    _ = d_cnt^
    _ = d_mo^
    _ = ctx^


# ============================================================================
# FUSED KERNEL CHAINS (lane/py-dn-kern, 2026-09-28). KernelPCA.transform,
# OneClassSVM.score_samples and SVGP's fit statistics and prediction used to
# be chains of `xn_*` calls, each uploading its inputs and downloading its
# output, so the nq x n_fit kernel matrix crossed the bus about four times.
# These drivers launch the SAME item kernels in the SAME order over row tiles
# that stay on the device, and download only the final output. Every item
# computes its cells from its own row, so a row tile changes no statement.
# The one carried fold (SVGP's Kuf Kfu and Kuf y) continues each cell's
# float-float accumulator from tile to tile: `matmul_tn_acc_ff_item`.
# Their fault arm: x_neighbors/checks/sabotage/fused_chain_device.patch.
# ============================================================================

#: cells of the per-tile kernel matrix (a tile is at most this many floats)
comptime XN_FUSED_CELLS = 1 << 24
#: `kind` of `kpca_transform` when q IS the precomputed kernel (d == nf)
comptime XN_PRECOMPUTED_KIND = 100


@always_inline
def _p(mut b: DeviceBuffer[DType.float32]) -> FP:
    return b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _tile_rows(n: Int, width: Int) -> Int:
    var t = XN_FUSED_CELLS // max(width, 1)
    return max(1, min(n, t))


def _launch_kernel(
    ctx: DeviceContext, q: FP, y: FP, res: FP, rows: Int, m: Int, d: Int, kind: Int, degree: Int,
    gamma: Float32, coef0: Float32,
) raises:
    var cells = rows * m
    ctx.enqueue_function[kernel_kernel](
        q, y, res, Int64(rows), Int64(m), Int64(d), Int64(kind), gamma, coef0, Int64(degree),
        grid_dim=_grid(cells), block_dim=(BLOCK if cells > 1 else 1),
    )


def _launch_matmul(ctx: DeviceContext, a: FP, b: FP, res: FP, n: Int, k: Int, m: Int) raises:
    var cells = n * m
    ctx.enqueue_function[matmul_kernel](
        a, b, res, Int64(n), Int64(k), Int64(m),
        grid_dim=_grid(cells), block_dim=(BLOCK if cells > 1 else 1),
    )


def op_kpca_transform(
    q: Int, fitx: Int, fit_cols: Int, fit_all: Int, alphas: Int, res: Int,
    nq: Int, nf: Int, d: Int, c: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32, s: Float32,
) raises:
    """KernelPCA.transform: K = kernel(q, fitx) (kind
    XN_PRECOMPUTED_KIND: q IS the precomputed K, d == nf), pred = rowsum(K) / s, Kc = kpca_center(K,
    fit_cols, pred, fit_all), res = Kc alphas; per row tile on the device."""
    var ctx = xn_ctx()
    var pre = kind == XN_PRECOMPUTED_KIND
    var d_q = _buf(ctx, q, nq * d, True)
    var d_fx = _buf(ctx, fitx, 0 if pre else nf * d, not pre)
    var d_cols = _buf(ctx, fit_cols, nf, True)
    var d_all = _buf(ctx, fit_all, 1, True)
    var d_al = _buf(ctx, alphas, nf * c, True)
    var d_res = _buf(ctx, 0, nq * c, False)
    var tr = _tile_rows(nq, nf)
    var d_k = _buf(ctx, 0, 0 if pre else tr * nf, False)
    var d_kc = _buf(ctx, 0, tr * nf, False)
    var d_rs = _buf(ctx, 0, tr, False)
    var d_pr = _buf(ctx, 0, tr, False)
    var qp: FP = _p(d_q)
    var kp: FP = _p(d_k)
    var rp: FP = _p(d_res)
    var r0 = 0
    while r0 < nq:
        var rows = min(tr, nq - r0)
        var K = qp.unsafe_offset(r0 * d)
        if not pre:
            _launch_kernel(ctx, qp.unsafe_offset(r0 * d), _p(d_fx), kp, rows, nf, d, kind, degree, gamma, coef0)
            K = kp
        ctx.enqueue_function[rowsum_kernel](
            K, _p(d_rs), Int64(rows), Int64(nf),
            grid_dim=_grid(rows), block_dim=(BLOCK if rows > 1 else 1),
        )
        ctx.enqueue_function[scale_div_kernel](
            _p(d_rs), _p(d_pr), Int64(rows), s,
            grid_dim=_grid(rows), block_dim=(BLOCK if rows > 1 else 1),
        )
        var cells = rows * nf
        ctx.enqueue_function[kpca_center_kernel](
            K, _p(d_cols), _p(d_pr), _p(d_all), _p(d_kc), Int64(rows), Int64(nf),
            grid_dim=_grid(cells), block_dim=(BLOCK if cells > 1 else 1),
        )
        _launch_matmul(ctx, _p(d_kc), _p(d_al), rp.unsafe_offset(r0 * c), rows, nf, c)
        r0 += rows
    _down(ctx, d_res, res, nq * c)
    ctx.synchronize()
    _ = d_q^
    _ = d_fx^
    _ = d_cols^
    _ = d_all^
    _ = d_al^
    _ = d_res^
    _ = d_k^
    _ = d_kc^
    _ = d_rs^
    _ = d_pr^
    _ = ctx^


def op_kernel_matmul(
    q: Int, y: Int, w: Int, res: Int,
    n: Int, m: Int, d: Int, c: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32,
) raises:
    """res = kernel(q, y) w (n x c): OneClassSVM.score_samples' two ops per
    row tile on the device."""
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, n * d, True)
    var d_y = _buf(ctx, y, m * d, True)
    var d_w = _buf(ctx, w, m * c, True)
    var d_res = _buf(ctx, 0, n * c, False)
    var tr = _tile_rows(n, m)
    var d_k = _buf(ctx, 0, tr * m, False)
    var qp: FP = _p(d_q)
    var rp: FP = _p(d_res)
    var r0 = 0
    while r0 < n:
        var rows = min(tr, n - r0)
        _launch_kernel(ctx, qp.unsafe_offset(r0 * d), _p(d_y), _p(d_k), rows, m, d, kind, degree, gamma, coef0)
        _launch_matmul(ctx, _p(d_k), _p(d_w), rp.unsafe_offset(r0 * c), rows, m, c)
        r0 += rows
    _down(ctx, d_res, res, n * c)
    ctx.synchronize()
    _ = d_q^
    _ = d_y^
    _ = d_w^
    _ = d_res^
    _ = d_k^
    _ = ctx^


def op_ocsvm_labels(
    q: Int, y: Int, w: Int, lab: Int,
    n: Int, m: Int, d: Int, kind: Int, degree: Int, gamma: Float32, coef0: Float32,
    scale: Float32, shift: Float32, mode: Int, thr: Float32,
) raises:
    """OneClassSVM.predict in one device session (row N382/N369 of the
    native entry-point plan, lane ne3-g-svc-gp-neighbors): the
    `op_kernel_matmul` tiles (c = 1) into a device score vector, then
    `unary_kernel` (U_IDENTITY: scale * s + shift, the decision) and
    `p2m_sign_label_kernel` (mode, thr) over the same vector, and one int32
    label download. The launches, their order and their items are the
    three ops the caller ran one by one (kernel_matmul, unary,
    p2m_sign_label); only the two host round trips of the n scores are
    gone, so the labels are the same bits."""
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, n * d, True)
    var d_y = _buf(ctx, y, m * d, True)
    var d_w = _buf(ctx, w, m, True)
    var d_res = _buf(ctx, 0, n, False)
    var d_dec = _buf(ctx, 0, n, False)
    var d_lab = _buf_i(ctx, 0, n, False)
    var tr = _tile_rows(n, m)
    var d_k = _buf(ctx, 0, tr * m, False)
    var qp: FP = _p(d_q)
    var rp: FP = _p(d_res)
    var r0 = 0
    while r0 < n:  # driver-loop: over row tiles of the query
        var rows = min(tr, n - r0)
        _launch_kernel(ctx, qp.unsafe_offset(r0 * d), _p(d_y), _p(d_k), rows, m, d, kind, degree, gamma, coef0)
        _launch_matmul(ctx, _p(d_k), _p(d_w), rp.unsafe_offset(r0), rows, m, 1)
        r0 += rows
    if n > 0:
        ctx.enqueue_function[unary_kernel](
            rp, _p(d_dec), Int64(n), Int64(U_IDENTITY), scale, shift,
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
        ctx.enqueue_function[p2m_sign_label_kernel](
            _p(d_dec), d_lab.unsafe_ptr(), Int64(n), Int64(mode), thr,
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
        _down_i(ctx, d_lab, lab, n)
    ctx.synchronize()
    _ = d_q^
    _ = d_y^
    _ = d_w^
    _ = d_res^
    _ = d_dec^
    _ = d_lab^
    _ = d_k^
    _ = ctx^


#: SVGP_FAST_RBFTILE, DEFAULT in FAST + Apple (lane/apple-fast-w2-svgp):
#: SVGP's scaled rbf (Kuu, the Kfu tiles, Ksu in predict) as one tiled
#: launch, 64 rows x 64 inducing points per 256-thread block, 16 features
#: staged in threadgroup memory per step, 4 x 4 cells per thread, variance
#: scale fused. Each cell keeps `kernel_item`'s chain (_sub, mul_add,
#: features ascending) and `unary_item`'s identity step. M3, one run per
#: arm: istella 336.3 -> 299.1 ms, taxi 285.9 -> 283.9 ms; w2-svgp-rbftile-q
#: SVGP-FAST-PAIR PASS (r2/rmse/elbo gates; A r2 taxi -0.19498, istella
#: -0.10602). The per-cell kernel stays where neither tiled switch is on.
# TOMBSTONE: MOJOLEARN_SVGP_FAST_RBFTILE_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 9152d5f19c.
# Restore: git apply experiments/removed/MOJOLEARN_SVGP_FAST_RBFTILE_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_SVGP_FAST_RBFTILE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime SVGP_FAST_RBFTILE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_SVGP_FAST_RBFTILE
#: X6 (IDENTICAL, every vendor; lane ml-cluster-nbrs 2026-10-04): the same
#: tiled launch. Each cell is `kernel_item`'s PK_RBF chain (`_sub`, the pinned
#: `identical_mul_add`, features ascending from +0 over exactly d) and
#: `unary_item`'s identity step, so the words are the per-cell kernel's.
# TOMBSTONE: MOJOLEARN_IDN_SVGP_RBFTILE_OFF (old path: the IDENTICAL per-cell SVGP RBF kernel; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 49c0fc2b9e.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SVGP_RBFTILE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 6837570bd9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
comptime IDN_SVGP_RBFTILE = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime SVGP_RBFTILE = SVGP_FAST_RBFTILE or IDN_SVGP_RBFTILE
comptime SVGP_RBF_T = 64
comptime SVGP_RBF_TP = SVGP_RBF_T + 1
comptime SVGP_RBF_FK = 16
comptime SVGP_RBF_THREADS = 256
comptime _SVGP_RBF_SMEM_FITS = lib_smem_page_fits_for[TARGET_COLUMN, 2 * SVGP_RBF_FK * SVGP_RBF_TP * 4]()


def svgp_rbf_tile_kernel(q: FP, z: FP, dst: FP, rows_: Int64, m_: Int64, d_: Int64, gamma: Float32, variance: Float32):
    comptime assert _SVGP_RBF_SMEM_FITS, "svgp_rbf_tile_kernel: an 8.3 KB threadgroup page must fit"
    comptime T = SVGP_RBF_T
    comptime TP = SVGP_RBF_TP
    comptime FK = SVGP_RBF_FK
    comptime NT = SVGP_RBF_THREADS
    var rows = Int(rows_)
    var m = Int(m_)
    var d = Int(d_)
    var ncb = (m + T - 1) // T
    var b = Int(block_idx.x)
    var rb = b // ncb
    var cb = b - rb * ncb
    var r0 = rb * T
    var c0 = cb * T
    var tid = Int(thread_idx.x)
    var ty = tid // 16
    var tx = tid - ty * 16
    var xs = stack_allocation[FK * TP, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var zs = stack_allocation[FK * TP, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var acc = SIMD[DType.float32, 16](0)
    var f0 = 0
    while f0 < d:
        var fk = min(FK, d - f0)
        # stage: element e = row * FK + feature (a row's features are adjacent in memory)
        var e = tid
        while e < FK * T:
            var rr = e // FK
            var ff = e - rr * FK
            var xv = Float32(0)
            var zv = Float32(0)
            if ff < fk:
                if r0 + rr < rows:
                    xv = q.unsafe_load((r0 + rr) * d + f0 + ff)
                if c0 + rr < m:
                    zv = z.unsafe_load((c0 + rr) * d + f0 + ff)
            xs[unsafe_offset=ff * TP + rr] = xv
            zs[unsafe_offset=ff * TP + rr] = zv
            e += NT
        barrier()
        for ff in range(fk):
            comptime for u in range(4):
                var xv = xs[unsafe_offset=ff * TP + ty + 16 * u]
                comptime for v in range(4):
                    acc[u * 4 + v] = l2_unexp_core(acc[u * 4 + v], ftz(xv), ftz(zs[unsafe_offset=ff * TP + tx + 16 * v]))  # the one distance body (audit w530-t3a)
        barrier()
        f0 += FK
    comptime for u in range(4):
        comptime for v in range(4):
            var i = r0 + ty + 16 * u
            var j = c0 + tx + 16 * v
            if i < rows and j < m:
                var k = exp_kernel_cell(-gamma, acc[u * 4 + v])  # the one pairwise kernel body's epilogue (lane w530-t4)
                dst.unsafe_store(i * m + j, ftz(identical_mul_add(variance, ftz(k), Float32(0))))


# TOMBSTONE: MOJOLEARN_C54_PREDICT_TILES (unmeasured opt-in arm: four inducing-point outputs per SVGP predict thread; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 5fbe95dbc9.
# Restore: git apply experiments/removed/MOJOLEARN_C54_PREDICT_TILES.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.


def _launch_scaled_rbf(
    ctx: DeviceContext, q: FP, z: FP, kbuf: FP, dst: FP, rows: Int, m: Int, d: Int, gamma: Float32, variance: Float32,
) raises:
    """SVGP's `_k`: the rbf kernel (coef0 0, degree 0), then
    `unary(K, identity, variance, 0)`."""
    # TOMBSTONE: MOJOLEARN_C54_PREDICT_TILES (unmeasured opt-in arm: four inducing-point outputs per SVGP predict thread; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 5fbe95dbc9.
    # Restore: git apply experiments/removed/MOJOLEARN_C54_PREDICT_TILES.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    comptime if SVGP_RBFTILE:
        if rows * m > 0:
            var nblk = ((rows + SVGP_RBF_T - 1) // SVGP_RBF_T) * ((m + SVGP_RBF_T - 1) // SVGP_RBF_T)
            ctx.enqueue_function[svgp_rbf_tile_kernel](
                q, z, dst, Int64(rows), Int64(m), Int64(d), gamma, variance,
                grid_dim=nblk, block_dim=SVGP_RBF_THREADS,
            )
        return
    _launch_kernel(ctx, q, z, kbuf, rows, m, d, PK_RBF, 0, gamma, Float32(0))
    var cells = rows * m
    ctx.enqueue_function[unary_kernel](
        kbuf, dst, Int64(cells), Int64(U_IDENTITY), variance, Float32(0),
        grid_dim=_grid(cells), block_dim=(BLOCK if cells > 1 else 1),
    )


def matmul_tn_acc_ff_kernel(a: FP, b: FP, rh: FP, rl: FP, rows_: Int64, n_: Int64, m_: Int64):
    var t = _tid()
    if t < Int(n_) * Int(m_):
        matmul_tn_acc_ff_item(t, a, b, rh, rl, Int(rows_), Int(n_), Int(m_))


# MOJOLEARN_IDN_SVGP_B_FP32_GATED (x_neighbors/svgp_b32_gate.mojo): the gate's
# kernels. The float-float B tile accumulation reads the device flag and does
# nothing on a trusted fit, so the route is decided on the device (no host read).
def matmul_tn_acc_ff_gated_kernel(flag: FP, a: FP, rh: FP, rl: FP, rows_: Int64, n_: Int64):
    if flag.unsafe_load(0) == Float32(1):
        return
    var t = _tid()
    if t < Int(n_) * Int(n_):
        matmul_tn_acc_ff_item(t, a, a, rh, rl, Int(rows_), Int(n_), Int(n_))


def svgp_b32_sigma_kernel(kuu: FP, b32: FP, a: FP, adiag: FP, info: FP, m_: Int64, noise: Float32, jitter: Float32):
    var t = _tid()
    if t == 0:
        info.unsafe_store(0, Float32(0))
    if t < Int(m_) * Int(m_):
        svgp_b32_sigma_item(t, kuu, b32, a, adiag, Int(m_), noise, jitter)


def svgp_b32_chol_kernel(a: FP, adiag: FP, info: FP, m_: Int64, j_: Int64):
    var i = Int(j_) + _tid()
    if i < Int(m_):
        svgp_b32_chol_item(i, a, adiag, info, Int(j_), Int(m_))


def svgp_b32_trust_kernel(a: FP, adiag: FP, info: FP, flag: FP, m_: Int64):
    # one thread over the m pivots (the launch site carries the small-launch note)
    if block_idx.x != 0 or thread_idx.x != 0:
        return
    flag.unsafe_store(0, Float32(1) if svgp_b32_trusted(a, adiag, info, Int(m_)) else Float32(0))


def svgp_b32_select_kernel(flag: FP, b32: FP, bh: FP, bl: FP, mm_: Int64):
    var t = _tid()
    if t < Int(mm_):
        svgp_b32_select_item(t, flag, b32, bh, bl)


#: lane apple-fast-gap-kapprox2: the FAST + Apple default since the M3 A/B
#: kap2-svgp-symtile-taxi (svgp taxi 611 -> 463 ms, r2/rmse identical).
#: lane/idn-gates (2026-10-04): SYMTILE and COLSPLIT are also the IDENTICAL
#: default on every vendor (two_prod commutes bit for bit and every entry
#: keeps its p-ascending fold; the four solves are the column item's own).
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 6837570bd9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_GATES_OFF (old path umbrella; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 02653ea11e.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GATES_OFF.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_SVGP_GATE_ON` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime _SVGP_GATE_ON = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
) or CF_SVGP_GATE_ON
# TOMBSTONE: MOJOLEARN_SVGP_FAST_SYMTILE_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 614ccc0790.
# Restore: git apply experiments/removed/MOJOLEARN_SVGP_FAST_SYMTILE_OFF.patch; record in docs/TOMBSTONES.md.
comptime SVGP_FAST_SYMTILE = _SVGP_GATE_ON


#: lane apple-fast-gap-kapprox2: the FAST + Apple default since the M3 A/B
#: kap2-svgp-colsplit-taxi (svgp taxi 613 -> 438 ms, r2/rmse identical).
# TOMBSTONE: MOJOLEARN_SVGP_FAST_COLSPLIT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 2391fda738.
# Restore: git apply experiments/removed/MOJOLEARN_SVGP_FAST_COLSPLIT_OFF.patch; record in docs/TOMBSTONES.md.
comptime SVGP_FAST_COLSPLIT = _SVGP_GATE_ON


def svgp_ff_col_solve_kernel(kuu: FP, bh: FP, bl: FP, w: FP, xb: FP, m_: Int64, n_: Int64, jitter: Float32):
    var t = _tid()
    if t < 4 * Int(m_):
        svgp_ff_col_solve_item(t, kuu, bh, bl, w, xb, Int(m_), Int(n_), jitter)


def svgp_ff_col_fin_kernel(kuu: FP, cmat: FP, w: FP, m_: Int64, n_: Int64, jitter: Float32):
    var t = _tid()
    if t < Int(m_) * Int(m_):
        svgp_ff_col_fin_item(t, kuu, cmat, w, Int(m_), Int(n_), jitter)


def matmul_tn_sym_ff_kernel(a: FP, rh: FP, rl: FP, rows_: Int64, m_: Int64):
    var t = _tid()
    var nb = svgp_sym_nb(Int(m_))
    if t < nb * nb:
        matmul_tn_sym_ff_tile_item(t, a, rh, rl, Int(rows_), Int(m_))


def _up_direct(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """A device buffer with `count` floats copied straight from the host
    pointer by the device copy engine (no host-thread staging)."""
    var buf = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
    if count > 0:
        if addr < 0:
            fold_x_fill(ctx, buf, addr, count)  # THE FOLD X WORD (as device_ops `_buf`)
        else:
            ctx.enqueue_copy(dst_buf=buf, src_ptr=FP(unsafe_from_address=addr))
    return buf^


def svgp_ff_init_kernel(kuu: FP, bh: FP, bl: FP, w: FP, m_: Int64, n_: Int64, noise: Float32, jitter: Float32):
    var t = _tid()
    if t < Int(m_) * Int(m_):
        svgp_ff_init_item(t, kuu, bh, bl, w, Int(m_), Int(n_), noise, jitter)


def svgp_ff_chol_kernel(w: FP, m_: Int64, n_: Int64, j_: Int64):
    var t = _tid()
    if t < 2 * (Int(m_) - Int(j_)):
        svgp_ff_chol_item(t, w, Int(m_), Int(n_), Int(j_))


def svgp_ff_chol_s_kernel(w: FP, m_: Int64, n_: Int64, j_: Int64):
    var t = _tid()
    if t < Int(m_) - Int(j_):
        svgp_ff_chol_s_item(t, w, Int(m_), Int(n_), Int(j_))


def svgp_ff_column_kernel(kuu: FP, bh: FP, bl: FP, cmat: FP, w: FP, m_: Int64, n_: Int64, jitter: Float32):
    var t = _tid()
    if t < Int(m_):
        svgp_ff_column_item(t, kuu, bh, bl, cmat, w, Int(m_), Int(n_), jitter)


def svgp_ff_x_kernel(bvh: FP, bvl: FP, alpha: FP, w: FP, m_: Int64, n_: Int64, noise: Float32):
    var t = _tid()
    if t < Int(m_):
        svgp_ff_x_item(t, bvh, bvl, alpha, w, Int(m_), Int(n_), noise)


def svgp_ff_qmu_kernel(kuu: FP, qmu: FP, w: FP, m_: Int64, n_: Int64, jitter: Float32):
    var t = _tid()
    if t < Int(m_):
        svgp_ff_qmu_item(t, kuu, qmu, w, Int(m_), Int(n_), jitter)


def svgp_ff_qsqrt_kernel(qsqrt: FP, w: FP, m_: Int64, n_: Int64):
    var t = _tid()
    if t < Int(m_) * Int(m_):
        svgp_ff_qsqrt_item(t, qsqrt, w, Int(m_), Int(n_))


def svgp_ff_part_kernel(y: FP, bvh: FP, bvl: FP, w: FP, m_: Int64, n_: Int64):
    var t = _tid()
    if t < svgp_ff_nbn(Int(n_)) + svgp_ff_nbm(Int(m_)):
        svgp_ff_part_item(t, y, bvh, bvl, w, Int(m_), Int(n_))


comptime _SVGP_TREE_SMEM_FITS = lib_smem_page_fits_for[TARGET_COLUMN, SVGP_TREE * 8 * 4]()


def svgp_ff_fin_tree_kernel(w: FP, info: FP, nbn_: Int64, nbm_: Int64, nf: Float32, noise: Float32, kdiag: Float32):
    """ONE block of SVGP_TREE threads (lane apple-fast-purity): `svgp_ff_fin_item`'s
    tree fold with thread s on slot s, the halving steps in threadgroup
    memory, then thread 0 writes the bound."""
    comptime assert _SVGP_TREE_SMEM_FITS, "svgp_ff_fin_tree_kernel: an 8 KB threadgroup page must fit"
    var s = Int(thread_idx.x)
    var sh = stack_allocation[SVGP_TREE * 8, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var v = svgp_ff_tree_slot(w, s, Int(nbn_), Int(nbm_))
    comptime for L in range(8):
        sh[unsafe_offset=s * 8 + L] = v[L]
    barrier()
    var h = SVGP_TREE // 2
    while h > 0:
        if s < h:
            var a = SV8(0)
            var b = SV8(0)
            comptime for L in range(8):
                a[L] = sh[unsafe_offset=s * 8 + L]
                b[L] = sh[unsafe_offset=(s + h) * 8 + L]
            var c = svgp_ff_tree_comb(a, b)
            comptime for L in range(8):
                sh[unsafe_offset=s * 8 + L] = c[L]
        barrier()
        h //= 2
    if s == 0:
        if svgp_ff_failed(w, info):
            return
        svgp_ff_bound(w, info, FF(sh[unsafe_offset=0], sh[unsafe_offset=1]), FF(sh[unsafe_offset=2], sh[unsafe_offset=3]), FF(sh[unsafe_offset=4], sh[unsafe_offset=5]), sh[unsafe_offset=6], sh[unsafe_offset=7], nf, noise, kdiag)


# ---- lane apple-fast-w2-svgp (2026-10-04): FAST + Apple candidates for
# SVGP's fit (and predict). BLKCHOL and BSPLIT are default.

#: SVGP_FAST_BLKCHOL, DEFAULT in FAST + Apple (lane/apple-fast-w2-svgp).
#: M3, one run per arm (measured without RBFTILE; combined retime owed):
#: taxi 287.0 -> 212.5 ms, istella 336.6 -> 265.7 ms; w2-svgp-blkchol-q
#: SVGP-FAST-PAIR PASS. The one-column-per-launch factor stays where
#: neither panel switch is on.
#: The three m x m float-float Cholesky factors
#: (L_u, L_s, then Q) one panel of SVGP_CHOL_PB columns per launch instead of
#: one column per launch (m = 512: 1,024 dependent launches -> 64). Each block
#: forms the panel's diagonal block G = A - L L^T over the columns before the
#: panel (k ascending), factors it in threadgroup memory one column per
#: barrier, then each thread finishes its own row's panel columns. Every
#: entry is the same chain as `_chol_col`: the pivot A[c,c] - L[c,k]^2 and
#: the row A[i,c] - L[i,k] L[c,k], k ascending from 0, then sqrt / divide.
#: The words only move with FAST's free contraction.
# TOMBSTONE: MOJOLEARN_SVGP_FAST_BLKCHOL_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 4b8e9ee649.
# Restore: git apply experiments/removed/MOJOLEARN_SVGP_FAST_BLKCHOL_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_SVGP_FAST_BLKCHOL` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime SVGP_FAST_BLKCHOL = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_SVGP_FAST_BLKCHOL
#: X5 (IDENTICAL, every vendor; lane ml-cluster-nbrs 2026-10-04): the same
#: panel factor. Its chains are `_chol_col`'s through the shared ff helpers
#: (x_linear/ff.mojo: two_prod and ff_mul on the pinned `fmad`), k ascending,
#: so no contraction choice can move a word: the factor of the one-column
#: launches bit for bit.
# TOMBSTONE: MOJOLEARN_IDN_SVGP_BLKCHOL_OFF (old path: the IDENTICAL one-column-per-launch SVGP Cholesky; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at e68da202a3.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SVGP_BLKCHOL_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 6837570bd9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
comptime IDN_SVGP_BLKCHOL = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime SVGP_BLKCHOL = SVGP_FAST_BLKCHOL or IDN_SVGP_BLKCHOL
#: panel width (columns per launch)
comptime SVGP_CHOL_PB = 16
comptime _SVGP_CHOL_SMEM_FITS = lib_smem_page_fits_for[TARGET_COLUMN, 4 * SVGP_CHOL_PB * SVGP_CHOL_PB * 4]()


def svgp_ff_chol_panel_kernel(w: FP, m_: Int64, n_: Int64, j0_: Int64, nfac_: Int64):
    """Columns j0 .. j0 + tb - 1 of nfac factors (2: L_u then L_s, as
    `svgp_ff_chol_item`; 1: Q, as `svgp_ff_chol_s_item`). Block b: factor
    b // bpf, rows j0 + (b % bpf) * BLOCK + thread."""
    comptime assert _SVGP_CHOL_SMEM_FITS, "svgp_ff_chol_panel_kernel: a 4 KB threadgroup page must fit"
    comptime PB = SVGP_CHOL_PB
    var m = Int(m_)
    var n = Int(n_)
    var j0 = Int(j0_)
    var span = m - j0
    var tb = min(PB, span)
    var bpf = (span + BLOCK - 1) // BLOCK
    var b = Int(block_idx.x)
    var fac = b // bpf
    var rb = b - fac * bpf
    var tid = Int(thread_idx.x)
    var ah: FP
    var al: FP
    var lh: FP
    var ll: FP
    var ok: FP
    if Int(nfac_) == 1:
        ah = svgp_ff_mat(w, m, n, 8)
        al = svgp_ff_mat(w, m, n, 9)
        lh = svgp_ff_mat(w, m, n, 10)
        ll = svgp_ff_mat(w, m, n, 11)
        ok = w.unsafe_offset(2)
    elif fac == 0:
        ah = svgp_ff_mat(w, m, n, 0)
        al = svgp_ff_mat(w, m, n, 1)
        lh = svgp_ff_mat(w, m, n, 4)
        ll = svgp_ff_mat(w, m, n, 5)
        ok = w
    else:
        ah = svgp_ff_mat(w, m, n, 2)
        al = svgp_ff_mat(w, m, n, 3)
        lh = svgp_ff_mat(w, m, n, 6)
        ll = svgp_ff_mat(w, m, n, 7)
        ok = w.unsafe_offset(1)
    # G (the panel block continued over k < j0) and its factor D, PB x PB, row major
    var gh = stack_allocation[PB * PB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var gl = stack_allocation[PB * PB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var dh = stack_allocation[PB * PB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var dl = stack_allocation[PB * PB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tri = tb * (tb + 1) // 2
    var e = tid
    while e < tri:
        var r = 0
        var c = e
        while c > r:
            c -= r + 1
            r += 1
        var gi = j0 + r
        var gj = j0 + c
        var tv = ff_ld(ah, al, gi * m + gj)
        for k in range(j0):
            tv = ff_sub(tv, ff_mul(ff_ld(lh, ll, gi * m + k), ff_ld(lh, ll, gj * m + k)))
        gh[unsafe_offset=r * PB + c] = tv.hi
        gl[unsafe_offset=r * PB + c] = tv.lo
        e += BLOCK
    barrier()
    for c in range(tb):
        if tid >= c and tid < tb:
            # the pivot, every thread in the same order as `_chol_col`
            var s = FF(gh[unsafe_offset=c * PB + c], gl[unsafe_offset=c * PB + c])
            for k in range(c):
                var l = FF(dh[unsafe_offset=c * PB + k], dl[unsafe_offset=c * PB + k])
                s = ff_sub(s, ff_mul(l, l))
            var rt = ff_sqrt(s)
            if tid == c:
                if not (s.hi > 0) and rb == 0:
                    ok.unsafe_store(0, Float32(0))
                dh[unsafe_offset=c * PB + c] = rt.hi
                dl[unsafe_offset=c * PB + c] = rt.lo
            else:
                var tv = FF(gh[unsafe_offset=tid * PB + c], gl[unsafe_offset=tid * PB + c])
                for k in range(c):
                    tv = ff_sub(tv, ff_mul(FF(dh[unsafe_offset=tid * PB + k], dl[unsafe_offset=tid * PB + k]), FF(dh[unsafe_offset=c * PB + k], dl[unsafe_offset=c * PB + k])))
                var q = ff_div(tv, rt)
                dh[unsafe_offset=tid * PB + c] = q.hi
                dl[unsafe_offset=tid * PB + c] = q.lo
        barrier()
    var rr = rb * BLOCK + tid
    if fac >= Int(nfac_) or rr >= span:
        return
    var i = j0 + rr
    if rr < tb:
        for c in range(rr + 1):
            ff_st(lh, ll, i * m + j0 + c, FF(dh[unsafe_offset=rr * PB + c], dl[unsafe_offset=rr * PB + c]))
        return
    # row i below the panel: all panel columns' chains over k < j0 together
    # (k outer, each column's own order unchanged), then the panel columns
    var th = SIMD[DType.float32, PB](0)
    var tl = SIMD[DType.float32, PB](0)
    comptime for c in range(PB):
        if c < tb:
            var a = ff_ld(ah, al, i * m + j0 + c)
            th[c] = a.hi
            tl[c] = a.lo
    for k in range(j0):
        var lik = ff_ld(lh, ll, i * m + k)
        comptime for c in range(PB):
            if c < tb:
                var tv = ff_sub(FF(th[c], tl[c]), ff_mul(lik, ff_ld(lh, ll, (j0 + c) * m + k)))
                th[c] = tv.hi
                tl[c] = tv.lo
    comptime for c in range(PB):
        if c < tb:
            var tv = FF(th[c], tl[c])
            comptime for k in range(c):
                tv = ff_sub(tv, ff_mul(FF(th[k], tl[k]), FF(dh[unsafe_offset=c * PB + k], dl[unsafe_offset=c * PB + k])))
            var q = ff_div(tv, FF(dh[unsafe_offset=c * PB + c], dl[unsafe_offset=c * PB + c]))
            th[c] = q.hi
            tl[c] = q.lo
            ff_st(lh, ll, i * m + j0 + c, q)


def _svgp_chol_panels(ctx: DeviceContext, wp: FP, m: Int, n: Int, nfac: Int) raises:
    var j0 = 0
    while j0 < m:
        var bpf = (m - j0 + BLOCK - 1) // BLOCK
        ctx.enqueue_function[svgp_ff_chol_panel_kernel](
            wp, Int64(m), Int64(n), Int64(j0), Int64(nfac), grid_dim=nfac * bpf, block_dim=BLOCK,
        )
        j0 += SVGP_CHOL_PB


#: MOJOLEARN_SVGP_FAST_BSPLIT (with SYMTILE on): B = Kuf Kfu and b = Kuf y
#: over SVGP_BSPLIT_R (B) and SVGP_BSPLIT_RV (b) row slices of every Kfu
#: tile, each slice its own float-float partial carried across the tiles,
#: then the partials summed slice-ascending. SYMTILE's launch has 8,256
#: busy threads (m = 512) each 32,768 rows deep, and b's has m threads with
#: one dependent float-float chain each: too few to fill the M3 Ultra. Bits
#: change (float-float re-association, ~1e-14 relative in B and b).
#: Source lane/apple-fast-w2-svgp@146898d2c.
#: OUTCOME (M3 afc_ab_def, full board size, 1 run per arm, 2026-10-05,
#: rab19-svgpbsplit): svgp istella 224.6 -> 167.1 ms, taxi 211.3 -> 149.1 ms,
#: r2 equal. KEEP: the FAST + Apple default (with SYMTILE). See
#: docs/apple-fast/EXPERIMENTS.md.
# TOMBSTONE: MOJOLEARN_SVGP_FAST_BSPLIT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 6d5bdfc57a.
# Restore: git apply experiments/removed/MOJOLEARN_SVGP_FAST_BSPLIT_OFF.patch; record in docs/TOMBSTONES.md.
comptime SVGP_FAST_BSPLIT = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and SVGP_FAST_SYMTILE
comptime SVGP_BSPLIT_R = 4
comptime SVGP_BSPLIT_RV = 32


def matmul_tn_sym_ff_split_kernel(a: FP, ph: FP, pl: FP, rows_: Int64, m_: Int64):
    var t = _tid()
    var m = Int(m_)
    var nb = svgp_sym_nb(m)
    var nbb = nb * nb
    if t < SVGP_BSPLIT_R * nbb:
        var s = t // nbb
        var rows = Int(rows_)
        var lo = rows * s // SVGP_BSPLIT_R
        var hi = rows * (s + 1) // SVGP_BSPLIT_R
        matmul_tn_sym_ff_tile_item(t - s * nbb, a.unsafe_offset(lo * m), ph.unsafe_offset(s * m * m), pl.unsafe_offset(s * m * m), hi - lo, m)


def matmul_tn_vec_ff_split_kernel(a: FP, y: FP, ph: FP, pl: FP, rows_: Int64, m_: Int64):
    var t = _tid()
    var m = Int(m_)
    if t < SVGP_BSPLIT_RV * m:
        var s = t // m
        var rows = Int(rows_)
        var lo = rows * s // SVGP_BSPLIT_RV
        var hi = rows * (s + 1) // SVGP_BSPLIT_RV
        matmul_tn_acc_ff_item(t - s * m, a.unsafe_offset(lo * m), y.unsafe_offset(lo), ph.unsafe_offset(s * m), pl.unsafe_offset(s * m), hi - lo, m, 1)


def svgp_ff_split_sum_kernel(ph: FP, pl: FP, rh: FP, rl: FP, count_: Int64, parts_: Int64):
    """(rh, rl)[t] = the parts' cell t summed part-ascending, float-float."""
    var t = _tid()
    var count = Int(count_)
    if t < count:
        var acc = ff_ld(ph, pl, t)
        for s in range(1, Int(parts_)):
            acc = ff_add(acc, ff_ld(ph, pl, s * count + t))
        ff_st(rh, rl, t, acc)


def op_svgp_fit_ff(
    x: Int, z: Int, y: Int, alpha: Int, cmat: Int, qmu: Int, qsqrt: Int, info: Int, n: Int, m: Int, d: Int,
    gamma: Float32, variance: Float32, noise: Float32, jitter: Float32, kdiag: Float32,
) raises:
    """SVGP.fit in float-float on the device, one resident chain
    (lane/cgr-kernel): Kuu = variance * rbf(z, z), then B = Kuf Kfu and
    b = Kuf y accumulated in float-float over the Kfu row tiles (rows
    ascending), then the float-float solve (x_neighbors/svgp_ff.mojo). Kuu,
    B and b never leave the device; only alpha, C, q_mu, q_sqrt and
    [elbo, ok] come back. Before, B and b (hi and lo) were downloaded after
    the statistics and uploaded again for the solve."""
    var ctx = xn_ctx()
    var d_x = _up_direct(ctx, x, n * d)
    var d_z = _up_direct(ctx, z, m * d)
    var d_y = _up_direct(ctx, y, n)
    var mm = m * m
    var d_kuu = ctx.enqueue_create_buffer[DType.float32](max(mm, 1))
    var d_bh = ctx.enqueue_create_buffer[DType.float32](max(mm, 1))
    var d_bl = ctx.enqueue_create_buffer[DType.float32](max(mm, 1))
    var d_bvh = ctx.enqueue_create_buffer[DType.float32](max(m, 1))
    var d_bvl = ctx.enqueue_create_buffer[DType.float32](max(m, 1))
    enqueue_fill(ctx, d_bh, Float32(0))
    enqueue_fill(ctx, d_bl, Float32(0))
    enqueue_fill(ctx, d_bvh, Float32(0))
    enqueue_fill(ctx, d_bvl, Float32(0))
    var tr = max(_tile_rows(n, m), m)
    var d_k = ctx.enqueue_create_buffer[DType.float32](max(tr * m, 1))
    var d_ks = ctx.enqueue_create_buffer[DType.float32](max(tr * m, 1))
    var xp: FP = _p(d_x)
    var yp: FP = _p(d_y)
    if mm > 0:
        _launch_scaled_rbf(ctx, _p(d_z), _p(d_z), _p(d_k), _p(d_kuu), m, m, d, gamma, variance)
    var tile = _tile_rows(n, m)
    # MOJOLEARN_SVGP_FAST_BSPLIT: the row-slice partials of B and b
    var d_pbh = ctx.enqueue_create_buffer[DType.float32](max(SVGP_BSPLIT_R * mm, 1) if SVGP_FAST_BSPLIT else 1)
    var d_pbl = ctx.enqueue_create_buffer[DType.float32](max(SVGP_BSPLIT_R * mm, 1) if SVGP_FAST_BSPLIT else 1)
    var d_pvh = ctx.enqueue_create_buffer[DType.float32](max(SVGP_BSPLIT_RV * m, 1) if SVGP_FAST_BSPLIT else 1)
    var d_pvl = ctx.enqueue_create_buffer[DType.float32](max(SVGP_BSPLIT_RV * m, 1) if SVGP_FAST_BSPLIT else 1)
    comptime if SVGP_FAST_BSPLIT:
        enqueue_fill(ctx, d_pbh, Float32(0))
        enqueue_fill(ctx, d_pbl, Float32(0))
        enqueue_fill(ctx, d_pvh, Float32(0))
        enqueue_fill(ctx, d_pvl, Float32(0))
    # MOJOLEARN_IDN_SVGP_B_FP32_GATED: the whole Kfu stays resident (n x m,
    # 205 MB at 100k x 512) so B32 = Kfu^T Kfu is one identical-GEMM product
    # over k = n (the contract's leaves + fold); b stays float-float per tile.
    # With the gate on, r0 starts at n below, so the tiled B loop (SYMTILE or
    # plain) never launches: SYMTILE being the IDENTICAL default is harmless.
    # BSPLIT is the one real conflict: its final partial sum would overwrite
    # the gated B (integration compile 2026-10-11: the old assert also
    # refused SYMTILE and so could never pass in an IDENTICAL build).
    comptime assert not (IDN_SVGP_B_FP32_GATED and SVGP_FAST_BSPLIT), (
        "MOJOLEARN_IDN_SVGP_B_FP32_GATED is IDENTICAL-only (not with the FAST BSPLIT B kernel)"
    )
    var d_kf = ctx.enqueue_create_buffer[DType.float32](max(n * m, 1) if IDN_SVGP_B_FP32_GATED else 1)
    var d_b32 = ctx.enqueue_create_buffer[DType.float32](max(mm, 1) if IDN_SVGP_B_FP32_GATED else 1)
    var d_ga = ctx.enqueue_create_buffer[DType.float32](max(mm, 1) if IDN_SVGP_B_FP32_GATED else 1)
    var d_gd = ctx.enqueue_create_buffer[DType.float32](max(m, 1) if IDN_SVGP_B_FP32_GATED else 1)
    var d_ginfo = ctx.enqueue_create_buffer[DType.float32](1)
    var d_gflag = ctx.enqueue_create_buffer[DType.float32](1)
    var d_gws = ctx.enqueue_create_buffer[DType.float32](
        max(_svgp_gemm_ws(m, m, n), 1) if (IDN_SVGP_B_FP32_GATED and mm > 0 and n > 0) else 1
    )
    comptime if IDN_SVGP_B_FP32_GATED:
        enqueue_fill(ctx, d_gflag, Float32(0))
        var g0 = 0
        while g0 < n:
            var grows = min(tile, n - g0)
            var kfp = _p(d_kf).unsafe_offset(g0 * m)
            _launch_scaled_rbf(ctx, xp.unsafe_offset(g0 * d), _p(d_z), _p(d_k), kfp, grows, m, d, gamma, variance)
            ctx.enqueue_function[matmul_tn_acc_ff_kernel](
                kfp, yp.unsafe_offset(g0), _p(d_bvh), _p(d_bvl), Int64(grows), Int64(m), Int64(1),
                grid_dim=_grid(m), block_dim=(BLOCK if m > 1 else 1),
            )
            g0 += grows
        if mm > 0 and n > 0:
            # B32 = Kfu^T Kfu (OP_TN: A and B both k x m = n x m); the second
            # operand is a non-owning view of the same words
            var d_kf2 = d_kf.create_sub_buffer[DType.float32](0, n * m)
            _svgp_gemm_into[False](ctx, d_b32, d_kf, d_kf2, d_gws, m, m, n, _SVGP_OP_TN)
            ctx.enqueue_function[svgp_b32_sigma_kernel](
                _p(d_kuu), _p(d_b32), _p(d_ga), _p(d_gd), _p(d_ginfo), Int64(m), noise, jitter,
                grid_dim=_grid(mm), block_dim=BLOCK,
            )
            for j in range(m):
                ctx.enqueue_function[svgp_b32_chol_kernel](
                    _p(d_ga), _p(d_gd), _p(d_ginfo), Int64(m), Int64(j), grid_dim=_grid(m - j), block_dim=BLOCK,
                )
            ctx.enqueue_function[svgp_b32_trust_kernel](  # small-launch(m: inducing points): reads the m pivots of the m x m factor, never rows
                _p(d_ga), _p(d_gd), _p(d_ginfo), _p(d_gflag), Int64(m), grid_dim=1, block_dim=1,
            )
            _ = d_kf2^
        # rejected fits only: today's float-float B over the same row tiles
        g0 = 0
        while g0 < n:
            var grows = min(tile, n - g0)
            ctx.enqueue_function[matmul_tn_acc_ff_gated_kernel](
                _p(d_gflag), _p(d_kf).unsafe_offset(g0 * m), _p(d_bh), _p(d_bl), Int64(grows), Int64(m),
                grid_dim=_grid(mm), block_dim=(BLOCK if mm > 1 else 1),
            )
            g0 += grows
        if mm > 0:
            ctx.enqueue_function[svgp_b32_select_kernel](
                _p(d_gflag), _p(d_b32), _p(d_bh), _p(d_bl), Int64(mm), grid_dim=_grid(mm), block_dim=BLOCK,
            )
    var r0 = n if IDN_SVGP_B_FP32_GATED else 0
    while r0 < n:
        var rows = min(tile, n - r0)
        _launch_scaled_rbf(ctx, xp.unsafe_offset(r0 * d), _p(d_z), _p(d_k), _p(d_ks), rows, m, d, gamma, variance)
        comptime if SVGP_FAST_BSPLIT:
            var nbs2 = svgp_sym_nb(m)
            ctx.enqueue_function[matmul_tn_sym_ff_split_kernel](
                _p(d_ks), _p(d_pbh), _p(d_pbl), Int64(rows), Int64(m),
                grid_dim=_grid(SVGP_BSPLIT_R * nbs2 * nbs2), block_dim=BLOCK,
            )
            ctx.enqueue_function[matmul_tn_vec_ff_split_kernel](
                _p(d_ks), yp.unsafe_offset(r0), _p(d_pvh), _p(d_pvl), Int64(rows), Int64(m),
                grid_dim=_grid(SVGP_BSPLIT_RV * m), block_dim=BLOCK,
            )
        else:
            comptime if SVGP_FAST_SYMTILE:
                var nbs = svgp_sym_nb(m)
                ctx.enqueue_function[matmul_tn_sym_ff_kernel](
                    _p(d_ks), _p(d_bh), _p(d_bl), Int64(rows), Int64(m),
                    grid_dim=_grid(nbs * nbs), block_dim=BLOCK,
                )
            else:
                ctx.enqueue_function[matmul_tn_acc_ff_kernel](
                    _p(d_ks), _p(d_ks), _p(d_bh), _p(d_bl), Int64(rows), Int64(m), Int64(m),
                    grid_dim=_grid(mm), block_dim=(BLOCK if mm > 1 else 1),
                )
            ctx.enqueue_function[matmul_tn_acc_ff_kernel](
                _p(d_ks), yp.unsafe_offset(r0), _p(d_bvh), _p(d_bvl), Int64(rows), Int64(m), Int64(1),
                grid_dim=_grid(m), block_dim=(BLOCK if m > 1 else 1),
            )
        r0 += rows
    comptime if SVGP_FAST_BSPLIT:
        if mm > 0:
            ctx.enqueue_function[svgp_ff_split_sum_kernel](
                _p(d_pbh), _p(d_pbl), _p(d_bh), _p(d_bl), Int64(mm), Int64(SVGP_BSPLIT_R),
                grid_dim=_grid(mm), block_dim=BLOCK,
            )
            ctx.enqueue_function[svgp_ff_split_sum_kernel](
                _p(d_pvh), _p(d_pvl), _p(d_bvh), _p(d_bvl), Int64(m), Int64(SVGP_BSPLIT_RV),
                grid_dim=_grid(m), block_dim=BLOCK,
            )
    var d_alpha = _buf(ctx, 0, m, False)
    var d_c = _buf(ctx, 0, mm, False)
    var d_qmu = _buf(ctx, 0, m, False)
    var d_qs = _buf(ctx, 0, mm, False)
    var d_info = _buf(ctx, 0, 2, False)
    var d_w = ctx.enqueue_create_buffer[DType.float32](max(svgp_ff_ws_size(m, n), 1))
    enqueue_fill(ctx, d_w, Float32(0))
    var wp = _p(d_w)
    var d_xb = ctx.enqueue_create_buffer[DType.float32](max(2 * mm, 1) if SVGP_FAST_COLSPLIT else 1)
    if mm > 0:
        ctx.enqueue_function[svgp_ff_init_kernel](
            _p(d_kuu), _p(d_bh), _p(d_bl), wp, Int64(m), Int64(n), noise, jitter,
            grid_dim=_grid(mm), block_dim=BLOCK,
        )
    comptime if SVGP_BLKCHOL:
        _svgp_chol_panels(ctx, wp, m, n, 2)
    else:
        for j in range(m):
            ctx.enqueue_function[svgp_ff_chol_kernel](wp, Int64(m), Int64(n), Int64(j),
                                                      grid_dim=_grid(2 * (m - j)), block_dim=BLOCK)
    if m > 0:
        comptime if SVGP_FAST_COLSPLIT:
            ctx.enqueue_function[svgp_ff_col_solve_kernel](
                _p(d_kuu), _p(d_bh), _p(d_bl), wp, _p(d_xb), Int64(m), Int64(n), jitter,
                grid_dim=_grid(4 * m), block_dim=BLOCK,
            )
            ctx.enqueue_function[svgp_ff_col_fin_kernel](
                _p(d_kuu), _p(d_c), wp, Int64(m), Int64(n), jitter, grid_dim=_grid(mm), block_dim=BLOCK,
            )
        else:
            ctx.enqueue_function[svgp_ff_column_kernel](
                _p(d_kuu), _p(d_bh), _p(d_bl), _p(d_c), wp, Int64(m), Int64(n), jitter,
                grid_dim=_grid(m), block_dim=BLOCK,
            )
        ctx.enqueue_function[svgp_ff_x_kernel](
            _p(d_bvh), _p(d_bvl), _p(d_alpha), wp, Int64(m), Int64(n), noise, grid_dim=_grid(m), block_dim=BLOCK,
        )
        ctx.enqueue_function[svgp_ff_qmu_kernel](
            _p(d_kuu), _p(d_qmu), wp, Int64(m), Int64(n), jitter, grid_dim=_grid(m), block_dim=BLOCK,
        )
    comptime if SVGP_BLKCHOL:
        _svgp_chol_panels(ctx, wp, m, n, 1)
    else:
        for j in range(m):
            ctx.enqueue_function[svgp_ff_chol_s_kernel](wp, Int64(m), Int64(n), Int64(j),
                                                        grid_dim=_grid(m - j), block_dim=BLOCK)
    if mm > 0:
        ctx.enqueue_function[svgp_ff_qsqrt_kernel](_p(d_qs), wp, Int64(m), Int64(n), grid_dim=_grid(mm), block_dim=BLOCK)
    var nbn = svgp_ff_nbn(n)
    var nbm = svgp_ff_nbm(m)
    if nbn + nbm > 0:
        ctx.enqueue_function[svgp_ff_part_kernel](
            yp, _p(d_bvh), _p(d_bvl), wp, Int64(m), Int64(n), grid_dim=_grid(nbn + nbm), block_dim=BLOCK,
        )
    # lane apple-fast-purity: one block of SVGP_TREE threads folds the
    # nbn + nbm block partials (svgp_ff_fin_item's tree order)
    ctx.enqueue_function[svgp_ff_fin_tree_kernel](
        wp, _p(d_info), Int64(nbn), Int64(nbm), Float32(n), noise, kdiag, grid_dim=1, block_dim=SVGP_TREE,
    )
    _down(ctx, d_alpha, alpha, m)
    _down(ctx, d_c, cmat, mm)
    _down(ctx, d_qmu, qmu, m)
    _down(ctx, d_qs, qsqrt, mm)
    _down(ctx, d_info, info, 2)
    ctx.synchronize()
    _ = d_x^
    _ = d_z^
    _ = d_y^
    _ = d_kuu^
    _ = d_bh^
    _ = d_bl^
    _ = d_bvh^
    _ = d_bvl^
    _ = d_k^
    _ = d_ks^
    _ = d_alpha^
    _ = d_c^
    _ = d_qmu^
    _ = d_qs^
    _ = d_info^
    _ = d_w^
    _ = d_xb^
    _ = d_pbh^
    _ = d_pbl^
    _ = d_pvh^
    _ = d_pvl^
    _ = d_kf^
    _ = d_b32^
    _ = d_ga^
    _ = d_gd^
    _ = d_ginfo^
    _ = d_gflag^
    _ = d_gws^
    _ = ctx^


def op_svgp_predict(
    q: Int, z: Int, alpha: Int, cmat: Int, mean: Int, var_: Int,
    n: Int, m: Int, d: Int, gamma: Float32, variance: Float32, kdiag: Float32,
) raises:
    """SVGP.predict_f: Ksu = variance * rbf(q, z), mean = Ksu alpha,
    var = svgp_var(Ksu, C), per row tile on the device."""
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, n * d, True)
    var d_z = _buf(ctx, z, m * d, True)
    var d_al = _buf(ctx, alpha, m, True)
    var d_c = _buf(ctx, cmat, m * m, True)
    var d_mean = _buf(ctx, 0, n, False)
    var d_var = _buf(ctx, 0, n, False)
    var tr = _tile_rows(n, m)
    var d_k = _buf(ctx, 0, tr * m, False)
    var d_ks = _buf(ctx, 0, tr * m, False)
    var qp: FP = _p(d_q)
    var mp: FP = _p(d_mean)
    var vp: FP = _p(d_var)
    var r0 = 0
    while r0 < n:
        var rows = min(tr, n - r0)
        _launch_scaled_rbf(ctx, qp.unsafe_offset(r0 * d), _p(d_z), _p(d_k), _p(d_ks), rows, m, d, gamma, variance)
        _launch_matmul(ctx, _p(d_ks), _p(d_al), mp.unsafe_offset(r0), rows, m, 1)
        ctx.enqueue_function[svgp_var_kernel](
            _p(d_ks), _p(d_c), vp.unsafe_offset(r0), Int64(rows), Int64(m), kdiag,
            grid_dim=_grid(rows), block_dim=(BLOCK if rows > 1 else 1),
        )
        r0 += rows
    _down(ctx, d_mean, mean, n)
    _down(ctx, d_var, var_, n)
    ctx.synchronize()
    _ = d_q^
    _ = d_z^
    _ = d_al^
    _ = d_c^
    _ = d_mean^
    _ = d_var^
    _ = d_k^
    _ = d_ks^
    _ = ctx^


from x_neighbors.lp_knn import (
    lp_knn_finite, lp_knn_graph_admit, lp_knn_graph_refuse, lp_knn_product_item, lp_knn_row_item, lp_knn_scale_item,
)


def lp_knn_row_kernel(idx: IP, cols: IP, vals: FP, deg: IP, outside: IP, n_: Int64, m_: Int64, k_: Int64, variant_: Int64):
    var t = _tid()
    if t < Int(n_):
        lp_knn_row_item(t, idx, cols, vals, deg, outside, Int(m_), Int(k_), Int(variant_))


def lp_knn_scale_kernel(cols: IP, vals: FP, deg: IP, n_: Int64, k_: Int64):
    var t = _tid()
    if t < Int(n_):
        lp_knn_scale_item(t, cols, vals, deg, Int(k_))


def op_lp_knn_graph(idx: Int, cols: Int, vals: Int, n: Int, m: Int, k: Int, variant: Int) raises:
    """The compact graph's two steps, one thread a row (lane w1149: the search's answer came home, a host walk built the
    graph, and the graph went up again)."""
    lp_knn_graph_admit(n, m, variant)
    var ctx = xn_ctx()
    var d_idx = _buf_i(ctx, idx, n * k, True)
    var d_cols = _buf_i(ctx, cols, n * k, False)
    var d_vals = _buf(ctx, vals, n * k, False)
    var d_deg = _buf_i(ctx, 0, m if variant == 1 else 1, False)
    ctx.enqueue_memset(d_deg, Int32(0))
    var d_out = _buf_i(ctx, 0, 1, False)
    ctx.enqueue_memset(d_out, Int32(0))
    var outside = List[Int32](length=1, fill=Int32(0))
    if n > 0:
        ctx.enqueue_function[lp_knn_row_kernel](
            d_idx.unsafe_ptr(), d_cols.unsafe_ptr(), d_vals.unsafe_ptr(), d_deg.unsafe_ptr(), d_out.unsafe_ptr(),
            Int64(n), Int64(m), Int64(k), Int64(variant),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
        if variant == 1:
            ctx.enqueue_function[lp_knn_scale_kernel](
                d_cols.unsafe_ptr(), d_vals.unsafe_ptr(), d_deg.unsafe_ptr(), Int64(n), Int64(k),
                grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
            )
    _down_i(ctx, d_cols, cols, n * k)
    _down(ctx, d_vals, vals, n * k)
    _down_i(ctx, d_out, Int(outside.unsafe_ptr()), 1)
    ctx.synchronize()
    _ = d_idx^
    _ = d_cols^
    _ = d_vals^
    _ = d_deg^
    _ = d_out^
    _ = ctx^
    lp_knn_graph_refuse(outside[0])


def lp_knn_product_kernel(cols: IP, vals: FP, x: FP, res: FP, n_: Int64, m_: Int64, k_: Int64, c_: Int64, finite_: Int64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n_) * Int(c_):
        lp_knn_product_item(t, cols, vals, x, res, Int(n_), Int(m_), Int(k_), Int(c_), finite_ != Int64(0))


def op_lp_knn_product(cols: Int, vals: Int, x: Int, res: Int, n: Int, m: Int, k: Int, c: Int) raises:
    comptime if LP_IDN_RESIDENT:
        # lane/fam2-neighbors: the finiteness scan of x on the device (a
        # host walk over m x c before, `lp_knn_finite`); the same product
        var ctx_i = xn_ctx()
        var dc_i = _buf_i(ctx_i, cols, n * k, True)
        var dv_i = _buf(ctx_i, vals, n * k, True)
        var dx_i = _buf(ctx_i, x, m * c, True)
        var dr_i = _buf(ctx_i, 0, n * c, False)
        var d_fl = ctx_i.enqueue_create_buffer[DType.int32](4)
        ctx_i.enqueue_memset(d_fl, Int32(0))
        # called outside a loop: the kernels' gate is one open (zeroed) word
        var d_gate = step_gate_open_word(ctx_i)
        if m * c > 0:
            ctx_i.enqueue_function[lpki_nonfinite_kernel](
                dx_i.unsafe_ptr(), d_gate.unsafe_ptr(), d_fl.unsafe_ptr(), Int64(m * c),
                grid_dim=_grid(m * c), block_dim=(BLOCK if m * c > 1 else 1),
            )
        if n * c > 0:
            ctx_i.enqueue_function[lpki_product_kernel](
                dc_i.unsafe_ptr(), dv_i.unsafe_ptr(), dx_i.unsafe_ptr(), dr_i.unsafe_ptr(), d_gate.unsafe_ptr(),
                d_fl.unsafe_ptr(), Int64(n), Int64(m), Int64(k), Int64(c),
                grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1),
            )
        _down(ctx_i, dr_i, res, n * c)
        ctx_i.synchronize()
        _ = d_gate^
        _ = dc_i^
        _ = dv_i^
        _ = dx_i^
        _ = dr_i^
        _ = d_fl^
        _ = ctx_i^
        return
    var finite = lp_knn_finite(FP(unsafe_from_address=x), m * c)
    var ctx = xn_ctx()
    var dc = _buf_i(ctx, cols, n * k, True)
    var dv = _buf(ctx, vals, n * k, True)
    var dx = _buf(ctx, x, m * c, True)
    var dr = _buf(ctx, 0, n * c, False)
    if n * c > 0:
        ctx.enqueue_function[lp_knn_product_kernel](dc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _p(dv), _p(dx), _p(dr),
            Int64(n), Int64(m), Int64(k), Int64(c), Int64(1 if finite else 0),
            grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1))
    _down(ctx, dr, res, n * c)
    ctx.synchronize()
    # lane w697: the queued product and the download read these; each was last named in the statement that queued
    # it, so it could be freed while the launch was still in the queue (as the neighbouring ops do: named past the
    # synchronize)
    _ = dc^
    _ = dv^
    _ = dx^
    _ = dr^


# lane/neural-pass95 follow-up (2026-10-02): NearestCentroid's statistics
# with the rows staged. nc_stats_item ran one thread per feature through
# every class's mean chain, the std chain and the centroid chain, each a
# million rows read at a stride of d words (MI325X taxi 1M x 11: 351 ms on
# 11 threads; main's nc_shrink 177). Here a block takes 16 features and
# stages NCS_TR rows of them (and the labels) in threadgroup memory; every
# (class, feature) mean chain and the feature's centroid chain is its own
# thread (`nc_means_kernel`), then the std chains (`nc_std_kernel`, which
# needs the means). Each chain keeps nc_stats_item's statements and rows
# ascending: the same words.
comptime NCS_TR = 128
comptime NCS_TC = 16
comptime NCS_NT = 256
comptime NCS_RU = 16


@always_inline
def _ncs_stage(x: FP, lab: IP, n: Int, d: Int, c0: Int, r0: Int, xs: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], ls: Pointer[Int32, MutUntrackedOrigin, address_space=AddressSpace.SHARED]):
    var tid = Int(thread_idx.x)
    var cnt = min(NCS_TR, n - r0)
    for u in range(tid, NCS_TR * NCS_TC, NCS_NT):
        var r = u // NCS_TC
        var c = c0 + u % NCS_TC
        var v = Float32(0)
        if r < cnt and c < d:
            v = x.unsafe_load((r0 + r) * d + c)
        xs[unsafe_offset=u] = v
    for u in range(tid, NCS_TR, NCS_NT):
        ls[unsafe_offset=u] = lab.unsafe_load(r0 + u) if u < cnt else Int32(-1)


def nc_means_kernel(x: FP, lab: IP, cent: FP, dsc: FP, n_: Int64, d_: Int64, nc_: Int64):
    """Block b: features [16b, 16b + 16). Chain q = g * 16 + c (g < classes)
    is class g's mean of feature 16b + c; chain classes * 16 + c is the
    feature's centroid chain."""
    var n = Int(n_)
    var d = Int(d_)
    var ncl = Int(nc_)
    var tid = Int(thread_idx.x)
    var c0 = Int(block_idx.x) * NCS_TC
    var xs = stack_allocation[NCS_TR * NCS_TC, Float32, address_space=AddressSpace.SHARED]()
    var ls = stack_allocation[NCS_TR, Int32, address_space=AddressSpace.SHARED]()
    var chains = (ncl + 1) * NCS_TC
    # each thread runs chains tid, tid + NT, ... (at most a few)
    comptime MAXC = 8
    var acc = SIMD[DType.float32, MAXC](0)
    var cnt = SIMD[DType.int32, MAXC](0)
    var r0 = 0
    while r0 < n:
        barrier()
        _ncs_stage(x, lab, n, d, c0, r0, xs, ls)
        barrier()
        var rows = min(NCS_TR, n - r0)
        comptime for k in range(MAXC):
            var q = tid + k * NCS_NT
            if q < chains:
                var g = q // NCS_TC
                var c = q % NCS_TC
                if c0 + c < d:
                    var a = acc[k]
                    var m = cnt[k]
                    var r = 0
                    while r + NCS_RU <= rows:
                        var bv = SIMD[DType.float32, NCS_RU]()
                        var bl = SIMD[DType.int32, NCS_RU]()
                        comptime for u in range(NCS_RU):
                            bv[u] = xs[unsafe_offset=(r + u) * NCS_TC + c]
                            bl[u] = ls[unsafe_offset=r + u]
                        comptime for u in range(NCS_RU):
                            if g >= ncl or Int(bl[u]) == g:
                                a = _add(a, bv[u])
                                if g < ncl:
                                    m += 1
                        r += NCS_RU
                    while r < rows:
                        if g >= ncl or Int(ls[unsafe_offset=r]) == g:
                            a = _add(a, xs[unsafe_offset=r * NCS_TC + c])
                            if g < ncl:
                                m += 1
                        r += 1
                    acc[k] = a
                    cnt[k] = m
        r0 += NCS_TR
    comptime for k in range(MAXC):
        var q = tid + k * NCS_NT
        if q < chains:
            var g = q // NCS_TC
            var c = q % NCS_TC
            var f = c0 + c
            if f < d:
                if g < ncl:
                    if cnt[k] == 0:
                        cent.unsafe_store(g * d + f, Float32(0))
                    else:
                        cent.unsafe_store(g * d + f, ftz(identical_div(acc[k], Float32(Int(cnt[k])))))
                else:
                    dsc.unsafe_store(f, ftz(identical_div(acc[k], Float32(n))))


def nc_std_kernel(x: FP, lab: IP, cent: FP, std: FP, n_: Int64, d_: Int64, nc_: Int64):
    """Block b: features [16b, 16b + 16), thread c < 16 the std chain."""
    var n = Int(n_)
    var d = Int(d_)
    var ncl = Int(nc_)
    var tid = Int(thread_idx.x)
    var c0 = Int(block_idx.x) * NCS_TC
    var xs = stack_allocation[NCS_TR * NCS_TC, Float32, address_space=AddressSpace.SHARED]()
    var ls = stack_allocation[NCS_TR, Int32, address_space=AddressSpace.SHARED]()
    var f = c0 + tid
    var live = tid < NCS_TC and f < d
    var ss = Float32(0)
    var r0 = 0
    while r0 < n:
        barrier()
        _ncs_stage(x, lab, n, d, c0, r0, xs, ls)
        barrier()
        if live:
            var rows = min(NCS_TR, n - r0)
            var r = 0
            while r + NCS_RU <= rows:
                var bv = SIMD[DType.float32, NCS_RU]()
                var bc = SIMD[DType.float32, NCS_RU]()
                comptime for u in range(NCS_RU):
                    bv[u] = xs[unsafe_offset=(r + u) * NCS_TC + tid]
                    bc[u] = cent.unsafe_load(Int(ls[unsafe_offset=r + u]) * d + f)
                comptime for u in range(NCS_RU):
                    ss = l2_unexp_core(ss, ftz(bv[u]), ftz(bc[u]))  # the one distance body (audit w530-t3a)
                r += NCS_RU
            while r < rows:
                ss = l2_unexp_core(ss, ftz(xs[unsafe_offset=r * NCS_TC + tid]), ftz(cent.unsafe_load(Int(ls[unsafe_offset=r]) * d + f)))  # the one distance body (audit w530-t3a)
                r += 1
        r0 += NCS_TR
    if live:
        if n - ncl <= 0:
            std.unsafe_store(f, Float32(0))
        else:
            std.unsafe_store(f, ftz(identical_sqrt(ftz(identical_div(ss, Float32(n - ncl))))))


#: FAST on Apple (lane/apple-fast-classical, 2026-10-02): the staged chains
#: above split over row chunks as well as feature tiles. `nc_means_kernel`
#: and `nc_std_kernel` run one block per 16 features (14 blocks at Istella's
#: 220), each walking every row; here a block is (16 features, NCC_ROWS rows)
#: and a second launch sums the chunk partials. FAST's words move (the sums
#: are chunked). No runtime switch: the A/B arm is main's build.
#: lane/fam-neighbors (2026-10-04): also the IDENTICAL default on every
#: vendor (XN_NC_IDN_CHUNKED, x_neighbors/items.mojo), with the pinned
#: arithmetic in the `comptime if XN_NC_IDN_CHUNKED` arms below; the host
#: column folds the same chunks.
from x_neighbors.items import XN_NC_IDN_CHUNKED, XN_NC_CHUNK_ROWS
# lane fast-2-classical (2026-12-02): `or CF_XN_NC_CHUNKED` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime XN_NC_CHUNKED = ((GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or XN_NC_IDN_CHUNKED) or CF_XN_NC_CHUNKED
comptime NCC_ROWS = XN_NC_CHUNK_ROWS


def nc_means_part_kernel(x: FP, lab: IP, psum: FP, pcnt: FP, n_: Int64, d_: Int64, nc_: Int64, tiles_: Int64):
    """Block b: features [16 t, 16 t + 16) (t = b % tiles) over chunk
    b // tiles; chain q = g * 16 + c as `nc_means_kernel`'s, its sum (and
    count) into the chunk's partials."""
    var n = Int(n_)
    var d = Int(d_)
    var ncl = Int(nc_)
    var tiles = Int(tiles_)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var c0 = (b % tiles) * NCS_TC
    var ch = b // tiles
    var lo = ch * NCC_ROWS
    var hi = min(n, lo + NCC_ROWS)
    var xs = stack_allocation[NCS_TR * NCS_TC, Float32, address_space=AddressSpace.SHARED]()
    var ls = stack_allocation[NCS_TR, Int32, address_space=AddressSpace.SHARED]()
    var chains = (ncl + 1) * NCS_TC
    comptime MAXC = 8
    var acc = SIMD[DType.float32, MAXC](0)
    var cnt = SIMD[DType.int32, MAXC](0)
    var r0 = lo
    while r0 < hi:
        barrier()
        _ncs_stage(x, lab, n, d, c0, r0, xs, ls)
        barrier()
        var rows = min(NCS_TR, hi - r0)
        comptime for k in range(MAXC):
            var q = tid + k * NCS_NT
            if q < chains:
                var g = q // NCS_TC
                var c = q % NCS_TC
                if c0 + c < d:
                    var a = acc[k]
                    var m = cnt[k]
                    comptime if XN_NC_IDN_CHUNKED:
                        for r in range(rows):
                            if g >= ncl or Int(ls[unsafe_offset=r]) == g:
                                a = _add(a, xs[unsafe_offset=r * NCS_TC + c])
                                m += 1
                    else:
                        for r in range(rows):
                            if g >= ncl or Int(ls[unsafe_offset=r]) == g:
                                a += xs[unsafe_offset=r * NCS_TC + c]
                                m += 1
                    acc[k] = a
                    cnt[k] = m
        r0 += NCS_TR
    comptime for k in range(MAXC):
        var q = tid + k * NCS_NT
        if q < chains:
            var g = q // NCS_TC
            var c = q % NCS_TC
            var f = c0 + c
            if f < d:
                psum.unsafe_store((ch * (ncl + 1) + g) * d + f, acc[k])
                pcnt.unsafe_store((ch * (ncl + 1) + g) * d + f, Float32(Int(cnt[k])))


def nc_means_red_kernel(psum: FP, pcnt: FP, cent: FP, dsc: FP, n_: Int64, d_: Int64, nc_: Int64, nch_: Int64):
    """Thread (g, f): the chunk partials summed; class g's mean of feature f
    (g == classes: the centroid of every row)."""
    var d = Int(d_)
    var ncl = Int(nc_)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < (ncl + 1) * d:
        var g = t // d
        var f = t - g * d
        var a = Float32(0)
        var m = Float32(0)
        comptime if XN_NC_IDN_CHUNKED:
            for ch in range(Int(nch_)):
                a = _add(a, psum.unsafe_load((ch * (ncl + 1) + g) * d + f))
                m = _add(m, pcnt.unsafe_load((ch * (ncl + 1) + g) * d + f))
            if g < ncl:
                if m > 0:
                    cent.unsafe_store(g * d + f, ftz(identical_div(a, m)))
                else:
                    cent.unsafe_store(g * d + f, Float32(0))
            else:
                dsc.unsafe_store(f, ftz(identical_div(a, Float32(Int(n_)))))
        else:
            for ch in range(Int(nch_)):
                a += psum.unsafe_load((ch * (ncl + 1) + g) * d + f)
                m += pcnt.unsafe_load((ch * (ncl + 1) + g) * d + f)
            if g < ncl:
                cent.unsafe_store(g * d + f, a / m if m > 0 else Float32(0))
            else:
                dsc.unsafe_store(f, a / Float32(Int(n_)))


def nc_std_part_kernel(x: FP, lab: IP, cent: FP, pss: FP, n_: Int64, d_: Int64, tiles_: Int64):
    """Block (16 features, a chunk): thread c < 16 the chunk's squared
    deviations of feature 16 t + c from its class mean."""
    var n = Int(n_)
    var d = Int(d_)
    var tiles = Int(tiles_)
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var c0 = (b % tiles) * NCS_TC
    var ch = b // tiles
    var lo = ch * NCC_ROWS
    var hi = min(n, lo + NCC_ROWS)
    var xs = stack_allocation[NCS_TR * NCS_TC, Float32, address_space=AddressSpace.SHARED]()
    var ls = stack_allocation[NCS_TR, Int32, address_space=AddressSpace.SHARED]()
    var f = c0 + tid
    var live = tid < NCS_TC and f < d
    var ss = Float32(0)
    var r0 = lo
    while r0 < hi:
        barrier()
        _ncs_stage(x, lab, n, d, c0, r0, xs, ls)
        barrier()
        if live:
            var rows = min(NCS_TR, hi - r0)
            comptime if XN_NC_IDN_CHUNKED:
                for r in range(rows):
                    ss = l2_unexp_core(ss, ftz(xs[unsafe_offset=r * NCS_TC + tid]), ftz(cent.unsafe_load(Int(ls[unsafe_offset=r]) * d + f)))  # the one distance body (audit w530-t3a)
            else:
                for r in range(rows):
                    var df = xs[unsafe_offset=r * NCS_TC + tid] - cent.unsafe_load(Int(ls[unsafe_offset=r]) * d + f)
                    ss += df * df
        r0 += NCS_TR
    if live:
        pss.unsafe_store(ch * d + f, ss)


def nc_std_red_kernel(pss: FP, std: FP, n_: Int64, d_: Int64, nc_: Int64, nch_: Int64):
    var d = Int(d_)
    var f = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if f < d:
        var ss = Float32(0)
        var dof = Int(n_) - Int(nc_)
        comptime if XN_NC_IDN_CHUNKED:
            for ch in range(Int(nch_)):
                ss = _add(ss, pss.unsafe_load(ch * d + f))
            if dof > 0:
                std.unsafe_store(f, ftz(identical_sqrt(ftz(identical_div(ss, Float32(dof))))))
            else:
                std.unsafe_store(f, Float32(0))
        else:
            for ch in range(Int(nch_)):
                ss += pss.unsafe_load(ch * d + f)
            std.unsafe_store(f, sqrt(ss / Float32(dof)) if dof > 0 else Float32(0))


def op_nc_stats(x: Int, lab: Int, nk: Int, cent: Int, std: Int, dsc: Int, n: Int, d: Int, n_classes: Int,
                status: Int = 0) raises:
    if (n_classes + 1) * NCS_TC > 8 * NCS_NT:
        raise Error("nc_stats: more classes than the staged kernel's chains (" + String(n_classes) + ")")
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    # lane a8b-device-x-neighbors-rest: X's finite status behind its upload
    var d_s = xn_finite_behind(ctx, d_x, n * d, status)
    var d_lab = _buf_i(ctx, lab, n, True)
    var d_cent = _buf(ctx, cent, n_classes * d, False)
    var d_std = _buf(ctx, std, d, False)
    var d_dsc = _buf(ctx, dsc, d, False)
    var tiles = (d + NCS_TC - 1) // NCS_TC
    # FAST on Apple: rows in NCC_ROWS chunks across the grid, then a fold per
    # cell; otherwise one block per feature tile walking every row.
    var chunked = False
    comptime if XN_NC_CHUNKED:
        chunked = n > NCC_ROWS
    var nch = (n + NCC_ROWS - 1) // NCC_ROWS if chunked else 1
    var cells = (n_classes + 1) * d
    var d_ps = ctx.enqueue_create_buffer[DType.float32](nch * cells if chunked else 1)
    var d_pc = ctx.enqueue_create_buffer[DType.float32](nch * cells if chunked else 1)
    var d_pss = ctx.enqueue_create_buffer[DType.float32](nch * d if chunked else 1)
    if chunked:
        ctx.enqueue_function[nc_means_part_kernel](
            d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_ps.unsafe_ptr(), d_pc.unsafe_ptr(),
            Int64(n), Int64(d), Int64(n_classes), Int64(tiles), grid_dim=tiles * nch, block_dim=NCS_NT,
        )
        ctx.enqueue_function[nc_means_red_kernel](
            d_ps.unsafe_ptr(), d_pc.unsafe_ptr(), d_cent.unsafe_ptr(), d_dsc.unsafe_ptr(),
            Int64(n), Int64(d), Int64(n_classes), Int64(nch), grid_dim=(cells + 255) // 256, block_dim=256,
        )
        ctx.enqueue_function[nc_std_part_kernel](
            d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_cent.unsafe_ptr(), d_pss.unsafe_ptr(),
            Int64(n), Int64(d), Int64(tiles), grid_dim=tiles * nch, block_dim=NCS_NT,
        )
        ctx.enqueue_function[nc_std_red_kernel](
            d_pss.unsafe_ptr(), d_std.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes), Int64(nch),
            grid_dim=(d + 255) // 256, block_dim=256,
        )
    else:
        ctx.enqueue_function[nc_means_kernel](
            d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_cent.unsafe_ptr(), d_dsc.unsafe_ptr(),
            Int64(n), Int64(d), Int64(n_classes), grid_dim=max(tiles, 1), block_dim=NCS_NT,
        )
        ctx.enqueue_function[nc_std_kernel](
            d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_cent.unsafe_ptr(), d_std.unsafe_ptr(),
            Int64(n), Int64(d), Int64(n_classes), grid_dim=max(tiles, 1), block_dim=NCS_NT,
        )
    _down(ctx, d_cent, cent, n_classes * d)
    _down(ctx, d_std, std, d)
    _down(ctx, d_dsc, dsc, d)
    ctx.synchronize()
    _ = d_s^
    _ = d_ps^
    _ = d_pc^
    _ = d_pss^
    _ = d_x^
    _ = d_lab^
    _ = d_cent^
    _ = d_std^
    _ = d_dsc^


# ---------------------------------------------------------------- lp_iterate_knn
#: LP_FAST_RESIDENT (lane/apple-fast-neighbors2, 2026-10-02; FAST + Apple
#: default; every vendor and tier since 2026-11-09): LabelPropagation /
#: LabelSpreading's fit loop over the compact kNN graph as ONE resident op.
#: Cause: with kernel='knn' `_LabelPropagationBase.fit`
#: (bindings/mojolearn/_expansion_neighbors.py) runs the loop in Python, three
#: binding calls per iteration: `absdiff_sum` (a one-item serial fold over
#: n x C on the host), `lp_knn_product` (uploads cols, vals and the
#: distributions, downloads the product) and `lp_clamp` / `ls_clamp` (upload,
#: download) -- about 10 MB across the boundary and two drains per iteration
#: at the board's 200,000 rows, for up to 1,000 iterations. Here the graph
#: goes up once, the stopping sum is block partials + a one-block fold on the
#: device (`pinned_block_sum`, FAST's block sum), the stopping test sets a
#: device flag the later kernels of the batch honour, and LPK_BATCH iterations
#: are enqueued per drain. The product is the finite-x item (a kNN graph's
#: values and the distributions are finite); the fold order differs from the
#: item's ascending chain (FAST promises quality, not bits); tol is compared
#: in float32 on the device. Expected: the per-iteration boundary crossings
#: gone (LabelPropagation taxi runs its 1,000 steps).
comptime LPK_TPB = 256
# TOMBSTONE: MOJOLEARN_C33_CHUNK_4 (unmeasured opt-in arm: four iterations per register read; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 1afc78b64a.
# Restore: git apply experiments/removed/MOJOLEARN_C33_CHUNK_4.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_C33_FROZEN_CHUNKS (superseded arm, EXP:2323 DELETED; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 707a4b8732.
# Restore: git apply experiments/removed/MOJOLEARN_C33_FROZEN_CHUNKS.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
comptime LPK_BATCH = 16
from checks.mode_policy import KERNEL_FORM_LEGACY_FAST as LPK_FAST_BUILD
#: The resident loop is the only kNN-graph path on every vendor and tier
#: (lane n4-mds-labelprop-nmf-loops, 2026-11-09). It was the measured
#: default: FAST + Apple since the M3 A/B n2-lp-res-taxi (label-propagation
#: taxi 6,793 -> 2,086 ms, -69%, accuracy .7016 same), IDENTICAL on every
#: vendor since lane/fam2-neighbors (2026-10-04, no bit change). The
#: rollbacks `-D MOJOLEARN_LP_FAST_RESIDENT_OFF` and
#: `-D MOJOLEARN_IDN_LP_RESIDENT_OFF` (and IDN_ALL_OFF's arm here) kept the
#: binding's per-iteration loop alive, which allocated n x C per iteration;
#: both are refused now (core/experiment_guards_cluster.mojo).
# TOMBSTONE: MOJOLEARN_LP_FAST_RESIDENT_OFF (rollback of a measured winner) deleted 2026-11-09 by lane/n4-mds-labelprop-nmf-loops; code recoverable at f59d913b0b.
# Restore: git apply -3 experiments/removed/N4_MDS_LABELPROP_NMF_HOST_LOOPS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_LP_RESIDENT_OFF (rollback of a measured default) deleted 2026-11-09 by lane/n4-mds-labelprop-nmf-loops; code recoverable at f59d913b0b.
# Restore: git apply -3 experiments/removed/N4_MDS_LABELPROP_NMF_HOST_LOOPS.patch; record in docs/TOMBSTONES.md.
#: lane/fam2-neighbors (2026-10-04), IDENTICAL on every vendor: the loop
#: resident in IDENTICAL, every launch the op's own item:
#: `absdiff_part_item` + `absdiff_fin_item` (the `absdiff_sum` op's bits),
#: the stopping test against the float32 ceiling of tol (the same decision
#: as Python's float64 compare of a float32 sum), the finiteness scan on the
#: device, `lp_knn_product_item`, `lp_clamp_item` / `ls_clamp_item`. The
#: stop flag gates the later launches of the batch; LPK_BATCH iterations per
#: drain. The host column runs the same items (x_neighbors/iter_host.mojo).
# lane fast-2-classical (2026-12-02): `or CF_LP_IDN_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime LP_IDN_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_LP_IDN_RESIDENT


# TOMBSTONE: x_neighbors_lp_fast_resident (dead export: always 1, the resident kNN-graph loop is the only path) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch


# Lane n3b-sgd-on-program-fit (2026-11-09): both kNN-graph loops (IDENTICAL's item
# loop and FAST's block-sum loop) run as the executor's bounded device loop
# (autograd/program_loop_device.mojo), as the dense loop above does: every
# kernel takes the loop's register block as its gate (word 0, the done word),
# the stopping test is the criterion (it sets the stopping iteration and the
# done word), and `bounded_device_loop` reads the block once per LPK_BATCH
# iterations. The hand chunk loops and their own flag / step-count words are
# gone: the steps taken are the loop's outcome (the stop at iteration s took
# s - 1 steps). Same kernels, same order: no bit moves.
# TOMBSTONE: lp-knn-hand-chunk-loops (REFACTORED onto autograd/program_loop_device.mojo) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch; record in docs/TOMBSTONES.md.
def lpki_absdiff_part_kernel(a: FP, b: FP, part: FP, gate: IP, count_: Int64):
    """`absdiff_part_item` per fold block; nothing once the loop is done."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var count = Int(count_)
    var t = _tid()
    if t < xn_fold_blocks(count):
        absdiff_part_item(t, a, b, part, part, count)


def lpki_check_kernel(a: FP, b: FP, sres: FP, part: FP, gate: IP, fin: IP, count_: Int64, tol_: Float32, it: Int32):
    """ONE item, the loop's criterion: `absdiff_fin_item`, then the stopping
    test. Below tol the loop stops at iteration `it` (before this step: the
    stopping iteration and the done word), else the finiteness flag
    (fin[0]) is cleared for this step's scan."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var t = _tid()
    if t < 1:
        absdiff_fin_item(t, a, b, sres, part, Int(count_))
        gate.unsafe_store(STEP_ITER, it)
        if sres.unsafe_load(0) < tol_:
            gate.unsafe_store(STEP_STOP_ITER, it)
            gate.unsafe_store(STEP_DONE, Int32(1))
        else:
            fin.unsafe_store(0, Int32(0))


def lpki_nonfinite_kernel(x: FP, gate: IP, fin: IP, count_: Int64):
    """fin[0] = 1 when any x is Inf or NaN (`lp_knn_finite`'s test, every
    element its own thread); nothing once the loop is done."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var t = _tid()
    if t < Int(count_):
        var bits = bitcast[DType.uint32](x.unsafe_load(t)) & UInt32(0x7F800000)
        if bits == UInt32(0x7F800000):
            fin.unsafe_store(0, Int32(1))


def lpki_product_kernel(
    cols: IP, vals: FP, x: FP, res: FP, gate: IP, fin: IP, n_: Int64, m_: Int64, k_: Int64, c_: Int64,
):
    """`lp_knn_product_item` with the device's finiteness flag; nothing once
    the loop is done."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var t = _tid()
    if t < Int(n_) * Int(c_):
        lp_knn_product_item(t, cols, vals, x, res, Int(n_), Int(m_), Int(k_), Int(c_), fin.unsafe_load(0) == 0)


def _lpki_tol_ceil(tol: Float64) -> Float32:
    """The least float32 >= tol, so `s < result` decides `Float64(s) < tol`
    for every float32 s (the sum is >= 0: a tol <= 0 never stops)."""
    if not (tol > Float64(0)):
        return Float32(0)
    var t32 = Float32(tol)
    if Float64(t32) < tol:
        t32 = bitcast[DType.float32](bitcast[DType.uint32](t32) + UInt32(1))
    return t32


def lpk_absdiff_partial_kernel(a: FP, b: FP, part: FP, gate: IP, count_: Int64):
    """Block partials of sum |a - b|; nothing once the loop is done."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var tid = Int(thread_idx.x)
    var i = Int(block_idx.x) * LPK_TPB + tid
    var v = Float32(0)
    if i < Int(count_):
        v = abs(a.unsafe_load(i) - b.unsafe_load(i))
    var s = pinned_block_sum[LPK_TPB](v)
    if tid == 0:
        part.unsafe_store(Int(block_idx.x), s)


def lpk_check_kernel(part: FP, nparts_: Int64, gate: IP, tol_: Float32, it: Int32):
    """ONE block of LPK_TPB threads, the loop's criterion: the partials
    folded; below tol the loop stops at iteration `it` (before this step)."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var tid = Int(thread_idx.x)
    var acc = Float32(0)
    var i = tid
    while i < Int(nparts_):
        acc += part.unsafe_load(i)
        i += LPK_TPB
    var s = pinned_block_sum[LPK_TPB](acc)
    if tid == 0:
        gate.unsafe_store(STEP_ITER, it)
        if s < tol_:
            gate.unsafe_store(STEP_STOP_ITER, it)
            gate.unsafe_store(STEP_DONE, Int32(1))


def lpk_product_kernel(cols: IP, vals: FP, x: FP, res: FP, gate: IP, n_: Int64, k_: Int64, c_: Int64):
    """`lp_knn_product_item` (finite x); nothing once the loop is done."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var t = _tid()
    if t < Int(n_) * Int(c_):
        lp_knn_product_item(t, cols, vals, x, res, Int(n_), Int(n_), Int(k_), Int(c_), True)


def lpk_clamp_kernel(
    ld: FP, ystatic: FP, unlabeled: IP, res: FP, gate: IP, n_: Int64, c_: Int64, variant_: Int64, alpha_: Float32,
):
    """variant 0 `lp_clamp_item` per row, 1 `ls_clamp_item` per cell;
    nothing once the loop is done."""
    if gate.unsafe_load(STEP_DONE) != 0:
        return
    var t = _tid()
    var n = Int(n_)
    var c = Int(c_)
    if variant_ == 0:
        if t < n:
            lp_clamp_item(t, ld, ystatic, unlabeled, res, n, c)
    else:
        if t < n * c:
            ls_clamp_item(t, ld, ystatic, res, n * c, alpha_)


@fieldwise_init
struct _LpKnnStep(LoopStep, Movable):
    """One iteration of `_LabelPropagationBase.fit` over the compact kNN
    graph as a step of the bounded device loop: the stopping sum and its
    criterion first (IDENTICAL: the `absdiff_sum` items, the finiteness
    scan; FAST: the block sums), then the gated product and the gated clamp
    into the buffer the old prev held. The ping-pong pair is chosen by the
    iteration's parity (as `_LpDenseStep`)."""
    var cols: _LpI
    var vals: _LpF
    var a: _LpF
    var b: _LpF
    var nxt: _LpF
    var ys: _LpF
    var unl: _LpI
    var part: _LpF
    var s: _LpF
    var fin: _LpI
    var n: Int
    var k: Int
    var c: Int
    var variant: Int
    var alpha: Float32
    var tol32: Float32
    var nparts: Int
    var idn: Bool

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        var nc = self.n * self.c
        var vals: FP = self.vals.unsafe_origin_cast[MutAnyOrigin]()
        var a: FP = self.a.unsafe_origin_cast[MutAnyOrigin]()
        var b: FP = self.b.unsafe_origin_cast[MutAnyOrigin]()
        var nxt: FP = self.nxt.unsafe_origin_cast[MutAnyOrigin]()
        var ys: FP = self.ys.unsafe_origin_cast[MutAnyOrigin]()
        var part: FP = self.part.unsafe_origin_cast[MutAnyOrigin]()
        var s: FP = self.s.unsafe_origin_cast[MutAnyOrigin]()
        var cols: IP = self.cols.unsafe_origin_cast[MutAnyOrigin]()
        var unl: IP = self.unl.unsafe_origin_cast[MutAnyOrigin]()
        var fin: IP = self.fin.unsafe_origin_cast[MutAnyOrigin]()
        var even = (it - 1) % 2 == 0
        var cur = a if even else b
        var prev = b if even else a
        var gate: IP = registers.words.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if self.idn:
            var nfb = xn_fold_blocks(nc)
            ctx.enqueue_function[lpki_absdiff_part_kernel](
                cur, prev, part, gate, Int64(nc), grid_dim=_grid(nfb), block_dim=(BLOCK if nfb > 1 else 1),
            )
            ctx.enqueue_function[lpki_check_kernel](  # small-launch(one item): the loop's stopping criterion
                cur, prev, s, part, gate, fin, Int64(nc), self.tol32, Int32(it),
                grid_dim=1, block_dim=1,
            )
            loop_lap(ctx, timers, "stopping_sum")
            ctx.enqueue_function[lpki_nonfinite_kernel](
                cur, gate, fin, Int64(nc), grid_dim=_grid(nc), block_dim=(BLOCK if nc > 1 else 1),
            )
            ctx.enqueue_function[lpki_product_kernel](
                cols, vals, cur, nxt, gate, fin,
                Int64(self.n), Int64(self.n), Int64(self.k), Int64(self.c),
                grid_dim=_grid(nc), block_dim=(BLOCK if nc > 1 else 1),
            )
        else:
            ctx.enqueue_function[lpk_absdiff_partial_kernel](
                cur, prev, part, gate, Int64(nc), grid_dim=self.nparts, block_dim=LPK_TPB,
            )
            ctx.enqueue_function[lpk_check_kernel](
                part, Int64(self.nparts), gate, self.tol32, Int32(it), grid_dim=1, block_dim=LPK_TPB,
            )
            loop_lap(ctx, timers, "stopping_sum")
            ctx.enqueue_function[lpk_product_kernel](
                cols, vals, cur, nxt, gate, Int64(self.n), Int64(self.k), Int64(self.c),
                grid_dim=_grid(nc), block_dim=(BLOCK if nc > 1 else 1),
            )
        loop_lap(ctx, timers, "product")
        # prev = ld; ld = clamp(nxt): the clamp writes over the buffer the old
        # prev held; the next iteration's parity swaps the two names
        ctx.enqueue_function[lpk_clamp_kernel](
            nxt, ys, unl, prev, gate, Int64(self.n), Int64(self.c), Int64(self.variant), self.alpha,
            grid_dim=_grid(nc), block_dim=(BLOCK if nc > 1 else 1),
        )
        loop_lap(ctx, timers, "clamp")


def op_lp_iterate_knn(
    cols: Int, vals: Int, ld: Int, ystatic: Int, unlabeled: Int, info: Int,
    n: Int, k: Int, c: Int, max_iter: Int, variant: Int, tol_hi: Int, tol_lo: Int, alpha: Float32,
) raises:
    """The Python loop of `_LabelPropagationBase.fit` over the compact kNN
    graph, resident (see LPK_TPB above), as the bounded device loop over
    `_LpKnnStep`. `ld` in: the initial distributions, out: the last. info
    (int32 x 2): n_iter_, converged. tol is Python's float64 bits.
    IDENTICAL (LP_IDN_RESIDENT): every launch the op's own item, tol against
    its float32 ceiling; FAST: the block sums, tol in float32."""
    var tol = bitcast[DType.float64]((UInt64(tol_hi) << UInt64(32)) | UInt64(tol_lo))
    var idn = not LPK_FAST_BUILD
    var nc = n * c
    var ctx = xn_ctx()
    var d_cols = _buf_i(ctx, cols, n * k, True)
    var d_vals = _buf(ctx, vals, n * k, True)
    var d_a = _buf(ctx, ld, nc, True)
    var d_b = _buf(ctx, 0, nc, False)
    ctx.enqueue_memset(d_b, Float32(0))
    var d_nxt = _buf(ctx, 0, nc, False)
    var d_ys = _buf(ctx, ystatic, nc, True)
    var d_unl = _buf_i(ctx, unlabeled, n, True)
    var d_s = _buf(ctx, 0, 1, False)
    var nparts = max(1, (nc + LPK_TPB - 1) // LPK_TPB)
    var d_part = _buf(ctx, 0, max(xn_fold_blocks(nc), 1) if idn else nparts, False)
    # IDENTICAL's finiteness word (cleared by each step's criterion)
    var d_fin = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(d_fin, Int32(0))
    comptime U = MutUntrackedOrigin
    var step = _LpKnnStep(
        d_cols.unsafe_ptr().unsafe_origin_cast[U](), _p(d_vals).unsafe_origin_cast[U](), _p(d_a).unsafe_origin_cast[U](),
        _p(d_b).unsafe_origin_cast[U](), _p(d_nxt).unsafe_origin_cast[U](), _p(d_ys).unsafe_origin_cast[U](),
        d_unl.unsafe_ptr().unsafe_origin_cast[U](), _p(d_part).unsafe_origin_cast[U](), _p(d_s).unsafe_origin_cast[U](),
        d_fin.unsafe_ptr().unsafe_origin_cast[U](), n, k, c, variant, alpha,
        _lpki_tol_ceil(tol) if idn else Float32(tol), nparts, idn,
    )
    var converged = False
    var n_iter = 0
    # the fit loop clock (`fit_loop_`): around the bounded loop, whose last
    # register read drains the stream (no synchronization added)
    var loop_ns = 0
    if nc == 0 and idn:
        # the Python loop over nothing: the empty sum 0 against tol
        converged = Float64(0) < tol
        n_iter = 0 if (converged or max_iter <= 0) else max_iter
    else:
        var registers = LoopRegisters(ctx)
        var timers = LoopTimers("label_propagation.knn")
        # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
        # clock, outside the loop, so the loop region holds loop work only
        ctx.synchronize()
        var loop_start = fit_loop_start()
        var outcome = bounded_device_loop(ctx, step, registers, 1, max_iter, LPK_BATCH, timers)
        loop_ns = fit_loop_stop(loop_start, 0).loop_ns
        timers.report()
        converged = outcome.converged
        # steps taken: the stop at 1-based iteration s took s - 1 steps;
        # without a stop every iteration stepped
        n_iter = outcome.stop_iteration - 1 if converged else max(max_iter, 0)
        if n_iter % 2 == 0:
            _down(ctx, d_a, ld, nc)
        else:
            _down(ctx, d_b, ld, nc)
        ctx.synchronize()
        _ = registers^
    var inf = IP(unsafe_from_address=info)
    inf.unsafe_store(0, Int32(n_iter))
    inf.unsafe_store(1, Int32(1 if converged else 0))
    xn_loop_words_store(info, FitLoop(n_iter, loop_ns, True))
    _ = d_fin^
    _ = d_s^
    _ = d_part^
    _ = d_cols^
    _ = d_vals^
    _ = d_a^
    _ = d_b^
    _ = d_nxt^
    _ = d_ys^
    _ = d_unl^
    _ = ctx^

