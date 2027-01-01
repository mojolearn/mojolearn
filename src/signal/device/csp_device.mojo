# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CSP and SPoC on the device (lane new-csp, 2026-12-06): `CspDevice`, signal/csp.mojo's `CspColumn` over one
device float32 arena. ONE UPLOAD of X (and of the class codes), every operation a launch of one thread per unit
calling the bodies of signal/csp.mojo (the host column, signal/host/csp_host.mojo, runs the same units), the dense
solvers the existing device ones: cholesky/checks/potrf.mojo:1974 `potrf_lower` (after `add_jitter` with no ridge,
as the host twin's `chol_host_factor_lower`), cholesky/checks/trsm.mojo:770 `trsm_lower` / :882 `trsm_upper`, and
x_decomp/eigh_ops.mojo:207 `eigh_op_dense` (the round-robin Jacobi, batched: one block a problem).

WHAT COMES DOWN DURING A FIT (each a decision on the model's structure, a few words, never rows): the class sizes
(K words: the sample counts and the empty-class refusal), the total covariance's C eigenvalues (rank None), the r
eigenvalues or mutual informations (the component order), SPoC's target mean and std (the constant-target
refusal), the solvers' status words; at the end the fitted words. Everything else stays on the device.

`csp_pham_kernel` is ONE BLOCK: the joint diagonalization is serial by nature over its pairs and sweeps (each
rotation reads the last one's matrices); the block's threads share each rotation's 2 K r + r words, and a block
barrier orders the steps (a grid-wide order would be a launch per pair). Every other launch is one thread per
unit. No module state beyond the signal family's process context."""
from max.gpu import block_dim, block_idx, thread_idx
# (the blocks of threads here share their words through the device's memory, which Metal's plain barrier does not order)
from core.block_barrier import team_barrier as barrier
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view, device_words_copy
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_i32
from core.hostptr import f32_ptr
from core.abi.abi_core import MemberMatrix, MEMBER_HOME_DEVICE
from core.transfer import transfer_upload_ptr
from core.step_gate import step_gate_open_word
from core.identity_trace import IdentityTrace
from cholesky.checks.potrf import (
    potrf_lower, add_jitter, chol_workspace_floats, chol_nb_for, chol_default_nb_hint, CHOL_NB_PINNED,
    CHOL_PANEL_TPB, CHOL_ELEM_TPB,
)
from cholesky.checks.trsm import trsm_lower, trsm_upper
from x_decomp.cells import F32Ptr
from x_decomp.eigh_ops import eigh_op_dense, eigh_op_dense_words
from x_prep.common import FP
from x_prep.prims import mul, sub
from signal.csp import (
    CspColumn, CspRequest, CspFitted, CspTold, CspTransform, CspCodes, csp_fit_on, csp_transform_on, csp_covariances_on,
    csp_row_mean, csp_pooled_mean, csp_corr_entry,
    csp_gram_cell, csp_fourth_cell, csp_shrink_info, csp_cv_best, csp_pham_pair, csp_pham_col, csp_pham_row,
    csp_pham_v, csp_pham_decr, csp_mutual_info, csp_power_cell, csp_project_cell, csp_col_mean_std, csp_feature,
    csp_range_cell, csp_fold_cell, csp_matmul_cell, csp_combine_cell, csp_copy_cell, csp_scale_cell,
    csp_shrink_apply_cell, csp_cv_train_cell, csp_trace_norm_matrix, csp_col_dot_cell, csp_gather_cell,
    csp_col_rscale_cell, csp_least_cell, csp_damp_cell, csp_factor_pivot, csp_factor_below, csp_mahalanobis_cell,
    csp_gram64_cell, csp_fold64_cell, csp_piv_tol, csp_piv_pick, csp_piv_update, csp_basis_cell,
    csp_basis_project_cell, csp_class_mean_cell,
    CSP_PHAM_EPS, CSP_PHAM_SWEEPS,
)
from signal.design_words import DW
from core.d64_words import dgt
from signal.csp import csp_ged64_serial, csp_ged64_words  # lane w50-core: the float64 two-class decomposition

comptime _TPB = 256
#: the joint diagonalization's one block
comptime CSP_PHAM_TPB = 256


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


# ---------------------------------------------------------------- the kernels (one unit a thread; the bodies)


def csp_gram_kernel(x: FP, f: FP, n: Int32, c: Int32, t: Int32, dst: Int32):
    var u = _tid()
    var cc = Int(c) * Int(c)
    if u < Int(n) * cc:
        var e = u // cc
        var ij = u - e * cc
        var i = ij // Int(c)
        f[unsafe_offset=Int(dst) + u] = csp_gram_cell(x, e, i, ij - i * Int(c), Int(c), Int(t))


def csp_fourth_kernel(x: FP, f: FP, n: Int32, c: Int32, t: Int32, dst: Int32):
    var u = _tid()
    if u < Int(n) * Int(t):
        var e = u // Int(t)
        f[unsafe_offset=Int(dst) + u] = csp_fourth_cell(x, e, u - e * Int(t), Int(c), Int(t))


def csp_range_kernel(x: FP, f: FP, codes: CspCodes, cells: Int32, folds: Int32, c: Int32, t: Int32,
                     by_class: Int32, counts: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_range_cell(x, f, codes, w, Int(folds), Int(c), Int(t), by_class != 0, Int(counts))


def csp_fold_kernel(f: FP, codes: CspCodes, cells: Int32, src: Int32, per: Int32, count: Int32, by_code: Int32,
                    weights: Int32, div_at: Int32, div_mul: Float32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_fold_cell(f, codes, w, Int(src), Int(per), Int(count), by_code != 0, Int(weights),
                                        Int(div_at), div_mul)


def csp_matmul_kernel(f: FP, cells: Int32, m: Int32, n: Int32, k: Int32, a: Int32, a_bs: Int32, a_rs: Int32,
                      a_cs: Int32, b: Int32, b_bs: Int32, b_rs: Int32, b_cs: Int32, dst: Int32, d_bs: Int32):
    var w = _tid()
    if w < Int(cells):
        csp_matmul_cell(f, w, Int(m), Int(n), Int(k), Int(a), Int(a_bs), Int(a_rs), Int(a_cs), Int(b), Int(b_bs),
                        Int(b_rs), Int(b_cs), Int(dst), Int(d_bs))


def csp_combine_kernel(f: FP, words: Int32, a: Int32, alpha: Float32, b: Int32, beta: Float32, dst: Int32):
    var w = _tid()
    if w < Int(words):
        f[unsafe_offset=Int(dst) + w] = csp_combine_cell(f, w, Int(a), alpha, Int(b), beta)


def csp_multiply_kernel(f: FP, words: Int32, a: Int32, b: Int32, dst: Int32):
    var w = _tid()
    if w < Int(words):
        f[unsafe_offset=Int(dst) + w] = mul(f[unsafe_offset=Int(a) + w], f[unsafe_offset=Int(b) + w])


def csp_least_kernel(f: FP, words: Int32, a: Int32, low: Float32, dst: Int32):
    var w = _tid()
    if w < Int(words):
        f[unsafe_offset=Int(dst) + w] = csp_least_cell(f, w, Int(a), low)


def csp_copy_kernel(f: FP, stage: FP, cells: Int32, rows: Int32, cols: Int32, src: Int32, s_bs: Int32, s_rs: Int32,
                    s_cs: Int32):
    """Into a stage buffer (a transposed copy may overlap its source); `csp_stage_kernel` writes it back."""
    var w = _tid()
    if w < Int(cells):
        stage[unsafe_offset=w] = csp_copy_cell(f, w, Int(rows), Int(cols), Int(src), Int(s_bs), Int(s_rs), Int(s_cs))


def csp_stage_kernel(f: FP, stage: FP, cells: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = stage[unsafe_offset=w]


def csp_gather_kernel(f: FP, cells: Int32, cols: Int32, src: Int32, perm: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_gather_cell(f, w, Int(cols), Int(src), Int(perm))


def csp_scale_kernel(f: FP, cells: Int32, per: Int32, src: Int32, div_at: Int32, period: Int32, div_mul: Float32,
                     dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_scale_cell(f, w, Int(per), Int(src), Int(div_at), Int(period), div_mul)


def csp_cv_train_kernel(f: FP, cells: Int32, folds: Int32, per: Int32, total: Int32, held: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_cv_train_cell(f, w, Int(folds), Int(per), Int(total), Int(held))


def csp_trace_norm_kernel(f: FP, count: Int32, d: Int32, m: Int32):
    var u = _tid()
    if u < Int(count):
        csp_trace_norm_matrix(f, Int(m) + u * Int(d) * Int(d), Int(d))


def csp_shrink_info_kernel(f: FP, count: Int32, d: Int32, rk: Int32, reg: Int32, m: Int32, lam: Int32, beta: Int32,
                           nsamp: Int32, info: Int32):
    var u = _tid()
    if u < Int(count):
        var dd = Int(d) * Int(d)
        csp_shrink_info(f, Int(m) + u * dd, Int(d), Int(f[unsafe_offset=Int(rk) + u]), Int(reg), f[unsafe_offset=Int(lam) + u], f[unsafe_offset=Int(beta) + u],
                        f[unsafe_offset=Int(nsamp) + u], Int(info) + 4 * u)


def csp_shrink_apply_kernel(f: FP, cells: Int32, d: Int32, m: Int32, rk: Int32, info: Int32):
    var w = _tid()
    if w < Int(cells):
        csp_shrink_apply_cell(f, w, Int(d), Int(m), Int(rk), Int(info))


def csp_factor_kernel(f: FP, c_in: Int32, a: Int32, l: Int32, failed: Int32):
    """One block a matrix (signal/csp.mojo, THE COVARIANCES' CHOLESKY FACTORS): thread 0 takes each column's pivot, the
    block's threads the rows below it, a barrier between (each step reads the last; before, one thread took a matrix)."""
    var u = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var c = Int(c_in)
    var ua = Int(a) + u * c * c
    var ul = Int(l) + u * c * c
    var said = Int(failed) + u
    if tid == 0:
        f[unsafe_offset=said] = Float32(0)
    barrier()
    for j in range(c):  # serial by nature: the columns
        if tid == 0:
            if not csp_factor_pivot(f, ua, ul, c, j):
                f[unsafe_offset=said] = Float32(1)
        barrier()
        if f[unsafe_offset=said] != Float32(0):
            break
        for i in range(j + 1 + tid, c, nt):  # this thread's rows below the pivot
            csp_factor_below(f, ua, ul, c, i, j)
        barrier()


def csp_mahalanobis_kernel(f: FP, cells: Int32, c: Int32, samples: Int32, l: Int32, x: Int32, y: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_mahalanobis_cell(f, w, Int(c), Int(samples), Int(l), Int(x), Int(y))


def csp_damp_kernel(f: FP, cells: Int32, d: Int32, m: Int32, keep: Int32, whole: Float32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(m) + w] = csp_damp_cell(f, w, Int(d), Int(m), Int(keep), whole)


def csp_gram64_kernel(x: FP, g: DW, cells: Int32, c: Int32, t: Int32):
    var u = _tid()
    if u < Int(cells):
        var cc = Int(c) * Int(c)
        var e = u // cc
        var ij = u - e * cc
        var i = ij // Int(c)
        g[unsafe_offset=u] = csp_gram64_cell(x, e, i, ij - i * Int(c), Int(c), Int(t))


def csp_fold64_kernel(g: DW, a: DW, n: Int32, cc: Int32):
    var w = _tid()
    if w < Int(cc):
        a[unsafe_offset=w] = csp_fold64_cell(g, w, Int(n), Int(cc))


def csp_ged64_kernel(g: DW, codes: CspCodes, w: DW, f: FP, answer: CspCodes, n: Int32, c: Int32, t: Int32,
                     epoch_mode: Int32, norm_trace: Int32, ew: Int32, vpp: Int32, pat: Int32):
    """Lane w50-core: THE FLOAT64 TWO-CLASS DECOMPOSITION on one thread (signal/csp.mojo `csp_ged64_serial`, the host
    column's words): serial by nature over a c x c problem, launched once per such fit."""
    if _tid() == 0:
        answer[unsafe_offset=0] = Int32(csp_ged64_serial(g, codes, w, f, Int(n), Int(c), Int(t), epoch_mode != 0, norm_trace != 0,
                                           Int(ew), Int(vpp), Int(pat)))


def csp_rank64_kernel(a: DW, used: CspCodes, piv: CspCodes, ranks: CspCodes, c_in: Int32):
    """One block per group: the pivoted Cholesky count (signal/csp.mojo `csp_rank64_serial`, the same words):
    thread 0 picks each pivot (a scan of the c diagonals), the block's threads update the trailing words, a barrier
    between. Serial by nature over the pivots."""
    var u = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var c = Int(c_in)
    var cc = c * c
    var au = a.unsafe_offset(u * cc)
    var uu = used.unsafe_offset(u * c)
    var tol = csp_piv_tol(au, c)
    if tid == 0:
        ranks[unsafe_offset=u] = Int32(c)
    barrier()
    for k in range(c):  # serial by nature: the pivots
        if tid == 0:
            var p = csp_piv_pick(au, uu, c)
            if p < 0 or not dgt(au[unsafe_offset=p * c + p], tol):
                piv[unsafe_offset=u] = Int32(-1)
                ranks[unsafe_offset=u] = Int32(k)
            else:
                piv[unsafe_offset=u] = Int32(p)
                uu[unsafe_offset=p] = Int32(1)
        barrier()
        var p = Int(piv[unsafe_offset=u])
        if p < 0:
            break
        for w in range(tid, cc, nt):  # the trailing words
            csp_piv_update(au, uu, c, p, w)
        barrier()


def csp_class_mean_kernel(x: FP, codes: CspCodes, f: FP, cells: Int32, n: Int32, c: Int32, t: Int32, counts: Int32,
                          dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_class_mean_cell(x, codes, f, w, Int(n), Int(c), Int(t), Int(counts))


def csp_basis_kernel(f: FP, cells: Int32, c: Int32, d: Int32, v: Int32, rk: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_basis_cell(f, w, Int(c), Int(d), Int(v), Int(rk))


def csp_basis_project_kernel(x: FP, codes: CspCodes, f: FP, cells: Int32, c: Int32, t: Int32, d: Int32, bas: Int32,
                             by_code: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_basis_project_cell(x, codes, f, w, Int(c), Int(t), Int(d), Int(bas), by_code != 0)


def csp_cv_kernel(f: FP, units: Int32, folds: Int32, d: Int32, e: Int32, dt: Int32, grid: Int32, rk: Int32,
                  lam: Int32):
    var u = _tid()
    if u < Int(units):
        f[unsafe_offset=Int(lam) + u] = csp_cv_best(f, Int(e), Int(dt), Int(d), Int(folds), Int(grid), u, Int(rk))


def csp_col_dot_kernel(f: FP, cells: Int32, rows: Int32, cols: Int32, a: Int32, a_bs: Int32, b: Int32, b_bs: Int32,
                       dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_col_dot_cell(f, w, Int(rows), Int(cols), Int(a), Int(a_bs), Int(b), Int(b_bs))


def csp_col_rscale_kernel(f: FP, cells: Int32, rows: Int32, cols: Int32, src: Int32, sq: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(dst) + w] = csp_col_rscale_cell(f, w, Int(rows), Int(cols), Int(src), Int(sq))


def csp_mi_kernel(f: FP, kk: Int32, r: Int32, tmp: Int32, probs: Int32, dst: Int32):
    var j = _tid()
    if j < Int(r):
        f[unsafe_offset=Int(dst) + j] = csp_mutual_info(f, Int(tmp), Int(probs), Int(kk), Int(r), j)


def csp_pham_kernel(f: FP, kk: Int32, n_in: Int32, covs: Int32, v: Int32, coef: Int32, eps: Float32):
    """MNE `_ajd_pham` in ONE block (module note): thread 0 forms each pair's coefficients and the sweep's
    decrease; the block's threads update the pair's columns, then its rows and the diagonalizer's rows; a barrier
    between the steps. Every word is the host column's: the same bodies in the same order per word."""
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var n = Int(n_in)
    var k2 = Int(kk)
    var cv = Int(covs)
    var vv = Int(v)
    var co = Int(coef)
    for _sweep in range(CSP_PHAM_SWEEPS):  # serial by nature: the sweeps
        if tid == 0:
            f[unsafe_offset=co + 3] = Float32(0)
        barrier()
        for ii in range(1, n):  # serial by nature: the pairs, MNE's order
            for jj in range(ii):
                if tid == 0:
                    csp_pham_pair(f, cv, k2, n, ii, jj, co)
                    f[unsafe_offset=co + 3] = csp_pham_decr(f[unsafe_offset=co + 3], f[unsafe_offset=co + 2])
                barrier()
                for u in range(tid, k2 * n, nt):  # the column step's words
                    csp_pham_col(f, cv, n, ii, jj, co, u)
                barrier()
                for u in range(tid, k2 * n, nt):  # the row step's words
                    csp_pham_row(f, cv, n, ii, jj, co, u)
                for s in range(tid, n, nt):  # the diagonalizer's words (disjoint from the matrices)
                    csp_pham_v(f, vv, n, ii, jj, co, s)
                barrier()
        var stop = f[unsafe_offset=co + 3] < eps
        barrier()
        if stop:
            break


def csp_power_kernel(x: FP, f: FP, cells: Int32, c: Int32, t: Int32, k: Int32, filt: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        var e = w // Int(k)
        f[unsafe_offset=Int(dst) + w] = csp_power_cell(x, Int(filt), f, e, w - e * Int(k), Int(c), Int(t))


def csp_project_kernel(x: FP, f: FP, cells: Int32, c: Int32, t: Int32, k: Int32, filt: Int32, dst: Int32):
    var w = _tid()
    if w < Int(cells):
        var kt = Int(k) * Int(t)
        var e = w // kt
        var js = w - e * kt
        var j = js // Int(t)
        f[unsafe_offset=Int(dst) + w] = csp_project_cell(x, Int(filt), f, e, j, js - j * Int(t), Int(c), Int(t))


def csp_col_stats_kernel(f: FP, rows: Int32, cols: Int32, src: Int32, mean_at: Int32, std_at: Int32):
    var j = _tid()
    if j < Int(cols):
        csp_col_mean_std(f, Int(src), Int(rows), Int(cols), j, Int(mean_at), Int(std_at))


def csp_features_kernel(f: FP, cells: Int32, cols: Int32, src: Int32, log: Int32, mean_at: Int32, std_at: Int32,
                        dst: Int32):
    var w = _tid()
    if w < Int(cells):
        var j = w % Int(cols)
        f[unsafe_offset=Int(dst) + w] = csp_feature(f[unsafe_offset=Int(src) + w], log != 0, f[unsafe_offset=Int(mean_at) + j], f[unsafe_offset=Int(std_at) + j])


# ---------------------------------------------------------------- the column


struct CspDevice(CspColumn):
    """One device run on `ctx`: the arena, X uploaded once (x_words float32 words), the class codes (n_codes int32
    words; 0: none, a one-word stand-in no operation reads)."""
    var ctx: DeviceContext
    var df: DeviceBuffer[DType.float32]
    var dx: DeviceBuffer[DType.float32]
    var dc: DeviceBuffer[DType.int32]
    var x: Int
    var x_words: Int
    var codes: Int
    var n_codes: Int
    #: `copy2d`'s stage, kept for the run (care-signal: was a buffer created, and a wait, per copy: the Xdawn class
    #: loop made seven a class); it grows to the largest copy, waiting once before the old one is released
    var stage: DeviceBuffer[DType.float32]
    var stage_words: Int
    #: lane w910: bit 0, X lies on the device (copied there once: the run centres its own copy in place); bit 1, the answer
    #: stays there
    var there: Int

    def __init__(out self, ctx: DeviceContext, x: Int, x_words: Int, codes: Int, n_codes: Int, there: Int = 0) raises:
        self.ctx = ctx
        self.there = there
        self.df = ctx.enqueue_create_buffer[DType.float32](1)
        self.dx = ctx.enqueue_create_buffer[DType.float32](1)
        self.dc = ctx.enqueue_create_buffer[DType.int32](1)
        self.x = x
        self.x_words = x_words
        self.codes = codes
        self.n_codes = n_codes
        self.stage = ctx.enqueue_create_buffer[DType.float32](1)
        self.stage_words = 1

    @always_inline
    def _f(self) -> FP:
        return FP(unsafe_from_address=Int(self.df.unsafe_ptr()))

    @always_inline
    def _xp(self) -> FP:
        return FP(unsafe_from_address=Int(self.dx.unsafe_ptr()))

    @always_inline
    def _cp(self) -> CspCodes:
        return CspCodes(unsafe_from_address=Int(self.dc.unsafe_ptr()))

    def begin(mut self, words: Int) raises:
        self.df = self.ctx.enqueue_create_buffer[DType.float32](max(words, 1))
        self.ctx.enqueue_memset(self.df, Float32(0))
        if self.there & 1 != 0 and self.x_words > 0:
            self.dx = self.ctx.enqueue_create_buffer[DType.float32](self.x_words)
            var lent = device_view[DType.float32](self.ctx, self.x, self.x_words)
            self.ctx.enqueue_copy(dst_buf=self.dx, src_buf=lent)
            _ = lent^  # (a view: its owner keeps the words past this call)
        elif self.x < 0 and self.x_words > 0:  # (a hand-off slot: one device copy, which the run may centre in place)
            self.dx = self.ctx.enqueue_create_buffer[DType.float32](self.x_words)
            fold_x_fill(self.ctx, self.dx, self.x, self.x_words)
        elif self.x != 0 and self.x_words > 0:
            self.dx = transfer_upload_ptr[DType.float32](self.ctx, f32_ptr(self.x), self.x_words, self.x_words)
        if self.codes != 0 and self.n_codes > 0:
            self.dc = self.ctx.enqueue_create_buffer[DType.int32](self.n_codes)
            fold_x_fill_i32(self.ctx, self.dc, self.codes, self.n_codes)
            if self.codes > 0:  # (host words: read before the caller's call goes on)
                self.ctx.synchronize()

    def put(mut self, dst: Int, values: List[Float32]) raises:
        if len(values) > 0:
            var part = self.df.create_sub_buffer[DType.float32](dst, len(values))
            self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
            self.ctx.synchronize()
            _ = part^

    def load(mut self, dst: Int, addr: Int, count: Int) raises:
        if count > 0:
            var part = self.df.create_sub_buffer[DType.float32](dst, count)
            fold_x_fill(self.ctx, part, addr, count)
            if addr > 0:
                self.ctx.synchronize()
            _ = part^

    def fetch(mut self, src: Int, count: Int) raises -> List[Float32]:
        var out = List[Float32](length=max(count, 0), fill=Float32(0))
        if count > 0:
            var part = self.df.create_sub_buffer[DType.float32](src, count)
            self.ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=part)
            self.ctx.synchronize()
            _ = part^
        return out^

    def keep_x(mut self, words: Int, dst: Int) raises:
        if words > 0:
            var part = self.df.create_sub_buffer[DType.float32](dst, words)
            var x = self.dx.create_sub_buffer[DType.float32](0, words)
            self.ctx.enqueue_copy(dst_buf=part, src_buf=x)
            _ = part^  # (views: the column keeps both buffers for the run)
            _ = x^

    def rows_view(mut self, at: Int, rows: Int, cols: Int) raises -> MemberMatrix:
        self.ctx.synchronize()  # the member copies the words on a stream of its own
        var view = MemberMatrix(Int(self.df.unsafe_ptr()) + 4 * at, rows, cols)
        view.home = MEMBER_HOME_DEVICE
        return view

    def gram(mut self, n: Int, c: Int, t: Int, src: Int, dst: Int) raises:
        var x = self._xp() if src < 0 else self._f().unsafe_offset(src)
        self.ctx.enqueue_function[csp_gram_kernel](x, self._f(), Int32(n), Int32(c), Int32(t), Int32(dst),
                                                   grid_dim=_grid(n * c * c), block_dim=_TPB)

    def class_mean(mut self, n: Int, c: Int, t: Int, kk: Int, counts: Int, dst: Int) raises:
        var cells = kk * c * t
        self.ctx.enqueue_function[csp_class_mean_kernel](self._xp(), self._cp(), self._f(), Int32(cells), Int32(n),
                                                         Int32(c), Int32(t), Int32(counts), Int32(dst),
                                                         grid_dim=_grid(cells), block_dim=_TPB)

    def fourth(mut self, n: Int, c: Int, t: Int, src: Int, dst: Int) raises:
        var x = self._xp() if src < 0 else self._f().unsafe_offset(src)
        self.ctx.enqueue_function[csp_fourth_kernel](x, self._f(), Int32(n), Int32(c), Int32(t), Int32(dst),
                                                     grid_dim=_grid(n * t), block_dim=_TPB)

    def range_gram(mut self, units: Int, folds: Int, c: Int, t: Int, by_class: Bool, kk: Int, counts: Int,
                   src: Int, dst: Int) raises:
        var cells = units * folds * c * c
        var x = self._xp() if src < 0 else self._f().unsafe_offset(src)
        self.ctx.enqueue_function[csp_range_kernel](x, self._f(), self._cp(), Int32(cells), Int32(folds),
                                                    Int32(c), Int32(t), Int32(1 if by_class else 0), Int32(counts),
                                                    Int32(dst), grid_dim=_grid(cells), block_dim=_TPB)
        _ = kk

    def rank64(mut self, n: Int, c: Int, t: Int, one_group: Bool) raises -> List[Int]:
        # every epoch's float64 Gram in one launch, the one group's sum (or each epoch its own), one block a group
        var cc = c * c
        var cells = n * cc
        var g = self.ctx.enqueue_create_buffer[DType.uint64](max(cells, 1))
        self.ctx.enqueue_function[csp_gram64_kernel](self._xp(), g.unsafe_ptr(), Int32(cells), Int32(c), Int32(t),
                                                     grid_dim=_grid(cells), block_dim=_TPB)
        var groups = 1 if one_group else n
        # the one group's sum (each epoch is its own group otherwise: its Gram is read in place)
        var a = self.ctx.enqueue_create_buffer[DType.uint64](cc if one_group else 1)
        if one_group:
            self.ctx.enqueue_function[csp_fold64_kernel](g.unsafe_ptr(), a.unsafe_ptr(), Int32(n), Int32(cc),
                                                         grid_dim=_grid(cc), block_dim=_TPB)
        var ap = a.unsafe_ptr() if one_group else g.unsafe_ptr()
        var used = self.ctx.enqueue_create_buffer[DType.int32](max(groups * c, 1))
        self.ctx.enqueue_memset(used, Int32(0))
        var piv = self.ctx.enqueue_create_buffer[DType.int32](max(groups, 1))
        var rk = self.ctx.enqueue_create_buffer[DType.int32](max(groups, 1))
        self.ctx.enqueue_function[csp_rank64_kernel](ap, used.unsafe_ptr(), piv.unsafe_ptr(),
                                                     rk.unsafe_ptr(), Int32(c), grid_dim=groups,
                                                     block_dim=CSP_PHAM_TPB)
        var got = List[Int32](length=max(groups, 1), fill=Int32(0))
        self.ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=rk)
        self.ctx.synchronize()
        var ranks = List[Int](length=groups, fill=0)
        for u in range(groups):  # small-loop(the groups' rank words, once per fit)
            ranks[u] = Int(got[u])
        _ = g^
        _ = a^
        _ = used^
        _ = piv^
        _ = rk^
        return ranks^

    def ged64(mut self, n: Int, c: Int, t: Int, epoch_mode: Bool, norm_trace: Bool, ew: Int, vpp: Int, pat: Int
              ) raises -> Int:
        # lane w50-core: every epoch's float64 Gram in one launch (as `rank64`), then the serial decomposition on one
        # thread (serial by nature over a c x c problem: signal/csp.mojo section note), its answer word brought down
        var cc = c * c
        var cells = n * cc
        var g = self.ctx.enqueue_create_buffer[DType.uint64](max(cells, 1))
        self.ctx.enqueue_function[csp_gram64_kernel](self._xp(), g.unsafe_ptr(), Int32(cells), Int32(c), Int32(t),
                                                     grid_dim=_grid(cells), block_dim=_TPB)
        var work = self.ctx.enqueue_create_buffer[DType.uint64](csp_ged64_words(c))
        var answer = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.ctx.enqueue_function[csp_ged64_kernel](g.unsafe_ptr(), self._cp(), work.unsafe_ptr(), self._f(),
                                                    answer.unsafe_ptr(), Int32(n), Int32(c), Int32(t),
                                                    Int32(1 if epoch_mode else 0), Int32(1 if norm_trace else 0),
                                                    Int32(ew), Int32(vpp), Int32(pat), grid_dim=1, block_dim=1)
        var got = List[Int32](length=1, fill=Int32(0))
        self.ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=answer)
        self.ctx.synchronize()
        _ = g^
        _ = work^
        _ = answer^
        return Int(got[0])

    def basis(mut self, units: Int, c: Int, d: Int, v: Int, rk: Int, dst: Int) raises:
        var cells = units * c * d
        self.ctx.enqueue_function[csp_basis_kernel](self._f(), Int32(cells), Int32(c), Int32(d), Int32(v), Int32(rk),
                                                    Int32(dst), grid_dim=_grid(cells), block_dim=_TPB)

    def project_basis(mut self, n: Int, c: Int, t: Int, d: Int, bas: Int, by_code: Bool, dst: Int) raises:
        var cells = n * d * t
        self.ctx.enqueue_function[csp_basis_project_kernel](self._xp(), self._cp(), self._f(), Int32(cells), Int32(c),
                                                            Int32(t), Int32(d), Int32(bas),
                                                            Int32(1 if by_code else 0), Int32(dst),
                                                            grid_dim=_grid(cells), block_dim=_TPB)

    def fold(mut self, src: Int, per: Int, count: Int, groups: Int, by_code: Bool, weights: Int, div_at: Int,
             div_mul: Float32, dst: Int) raises:
        var cells = groups * per
        self.ctx.enqueue_function[csp_fold_kernel](self._f(), self._cp(), Int32(cells), Int32(src), Int32(per),
                                                   Int32(count), Int32(1 if by_code else 0), Int32(weights),
                                                   Int32(div_at), div_mul, Int32(dst), grid_dim=_grid(cells),
                                                   block_dim=_TPB)

    def matmul(mut self, batch: Int, m: Int, n: Int, k: Int, a: Int, a_bs: Int, a_rs: Int, a_cs: Int, b: Int,
               b_bs: Int, b_rs: Int, b_cs: Int, dst: Int, d_bs: Int) raises:
        var cells = batch * m * n
        self.ctx.enqueue_function[csp_matmul_kernel](self._f(), Int32(cells), Int32(m), Int32(n), Int32(k), Int32(a),
                                                     Int32(a_bs), Int32(a_rs), Int32(a_cs), Int32(b), Int32(b_bs),
                                                     Int32(b_rs), Int32(b_cs), Int32(dst), Int32(d_bs),
                                                     grid_dim=_grid(cells), block_dim=_TPB)

    def combine(mut self, words: Int, a: Int, alpha: Float32, b: Int, beta: Float32, dst: Int) raises:
        self.ctx.enqueue_function[csp_combine_kernel](self._f(), Int32(words), Int32(a), alpha, Int32(b), beta,
                                                      Int32(dst), grid_dim=_grid(words), block_dim=_TPB)

    def multiply(mut self, words: Int, a: Int, b: Int, dst: Int) raises:
        self.ctx.enqueue_function[csp_multiply_kernel](self._f(), Int32(words), Int32(a), Int32(b), Int32(dst),
                                                       grid_dim=_grid(words), block_dim=_TPB)

    def at_least(mut self, words: Int, a: Int, low: Float32, dst: Int) raises:
        self.ctx.enqueue_function[csp_least_kernel](self._f(), Int32(words), Int32(a), low, Int32(dst),
                                                    grid_dim=_grid(words), block_dim=_TPB)

    def copy2d(mut self, batch: Int, rows: Int, cols: Int, src: Int, s_bs: Int, s_rs: Int, s_cs: Int, dst: Int
               ) raises:
        # the two launches in stream order over the kept stage: no wait (the next copy's first launch follows this
        # one's second on the stream)
        var cells = batch * rows * cols
        if cells > self.stage_words:
            self.ctx.synchronize()  # queued copies may still read the old stage
            self.stage = self.ctx.enqueue_create_buffer[DType.float32](cells)
            self.stage_words = cells
        var sp = FP(unsafe_from_address=Int(self.stage.unsafe_ptr()))
        self.ctx.enqueue_function[csp_copy_kernel](self._f(), sp, Int32(cells), Int32(rows),
                                                   Int32(cols), Int32(src), Int32(s_bs), Int32(s_rs), Int32(s_cs),
                                                   grid_dim=_grid(cells), block_dim=_TPB)
        self.ctx.enqueue_function[csp_stage_kernel](self._f(), sp, Int32(cells), Int32(dst),
                                                    grid_dim=_grid(cells), block_dim=_TPB)

    def gather_rows(mut self, rows: Int, cols: Int, src: Int, perm: Int, dst: Int) raises:
        var cells = rows * cols
        self.ctx.enqueue_function[csp_gather_kernel](self._f(), Int32(cells), Int32(cols), Int32(src), Int32(perm),
                                                     Int32(dst), grid_dim=_grid(cells), block_dim=_TPB)

    def scale_rows(mut self, count: Int, per: Int, src: Int, div_at: Int, period: Int, div_mul: Float32, dst: Int
                   ) raises:
        var cells = count * per
        self.ctx.enqueue_function[csp_scale_kernel](self._f(), Int32(cells), Int32(per), Int32(src), Int32(div_at),
                                                    Int32(period), div_mul, Int32(dst), grid_dim=_grid(cells),
                                                    block_dim=_TPB)

    def cv_train(mut self, units: Int, folds: Int, per: Int, total: Int, held: Int, dst: Int) raises:
        var cells = units * folds * per
        self.ctx.enqueue_function[csp_cv_train_kernel](self._f(), Int32(cells), Int32(folds), Int32(per),
                                                       Int32(total), Int32(held), Int32(dst), grid_dim=_grid(cells),
                                                       block_dim=_TPB)

    def trace_norm(mut self, count: Int, d: Int, m: Int) raises:
        self.ctx.enqueue_function[csp_trace_norm_kernel](self._f(), Int32(count), Int32(d), Int32(m),
                                                         grid_dim=_grid(count), block_dim=_TPB)

    def shrink(mut self, count: Int, d: Int, rk: Int, reg: Int, m: Int, lam: Int, beta: Int, nsamp: Int, info: Int
               ) raises:
        self.ctx.enqueue_function[csp_shrink_info_kernel](self._f(), Int32(count), Int32(d), Int32(rk), Int32(reg),
                                                          Int32(m), Int32(lam), Int32(beta), Int32(nsamp),
                                                          Int32(info), grid_dim=_grid(count), block_dim=_TPB)
        var cells = count * d * d
        self.ctx.enqueue_function[csp_shrink_apply_kernel](self._f(), Int32(cells), Int32(d), Int32(m), Int32(rk),
                                                           Int32(info), grid_dim=_grid(cells), block_dim=_TPB)

    def cv_scores(mut self, units: Int, folds: Int, d: Int, e: Int, dt: Int, grid: Int, rk: Int, lam: Int) raises:
        self.ctx.enqueue_function[csp_cv_kernel](self._f(), Int32(units), Int32(folds), Int32(d), Int32(e), Int32(dt),
                                                 Int32(grid), Int32(rk), Int32(lam), grid_dim=_grid(units),
                                                 block_dim=_TPB)

    def col_dot(mut self, batch: Int, rows: Int, cols: Int, a: Int, a_bs: Int, b: Int, b_bs: Int, dst: Int) raises:
        var cells = batch * cols
        self.ctx.enqueue_function[csp_col_dot_kernel](self._f(), Int32(cells), Int32(rows), Int32(cols), Int32(a),
                                                      Int32(a_bs), Int32(b), Int32(b_bs), Int32(dst),
                                                      grid_dim=_grid(cells), block_dim=_TPB)

    def col_rscale(mut self, batch: Int, rows: Int, cols: Int, src: Int, sq: Int, dst: Int) raises:
        var cells = batch * rows * cols
        self.ctx.enqueue_function[csp_col_rscale_kernel](self._f(), Int32(cells), Int32(rows), Int32(cols),
                                                         Int32(src), Int32(sq), Int32(dst), grid_dim=_grid(cells),
                                                         block_dim=_TPB)

    def mutual_info(mut self, kk: Int, r: Int, tmp: Int, probs: Int, dst: Int) raises:
        self.ctx.enqueue_function[csp_mi_kernel](self._f(), Int32(kk), Int32(r), Int32(tmp), Int32(probs), Int32(dst),
                                                 grid_dim=_grid(r), block_dim=_TPB)

    def pham(mut self, kk: Int, n: Int, covs: Int, v: Int, coef: Int) raises:
        var eps = Float32(Float64(n * (n - 1)) * CSP_PHAM_EPS)
        self.ctx.enqueue_function[csp_pham_kernel](self._f(), Int32(kk), Int32(n), Int32(covs), Int32(v),
                                                   Int32(coef), eps, grid_dim=1, block_dim=CSP_PHAM_TPB)

    def eigh(mut self, batch: Int, n: Int, a: Int, w: Int, v: Int) raises -> Int:
        # the op consumes its input: a copy; its outputs are arena views
        var words = batch * n * n
        var da = self.ctx.enqueue_create_buffer[DType.float32](words)
        var src = self.df.create_sub_buffer[DType.float32](a, words)
        self.ctx.enqueue_copy(dst_buf=da, src_buf=src)
        var dw_ = self.df.create_sub_buffer[DType.float32](w, batch * n)
        var dv_ = self.df.create_sub_buffer[DType.float32](v, words)
        var status = self.ctx.enqueue_create_buffer[DType.int32](1)
        var gate = step_gate_open_word(self.ctx)
        var scratch = self.ctx.enqueue_create_buffer[DType.float32](eigh_op_dense_words(batch, n))
        eigh_op_dense(self.ctx, gate, da, dw_, dv_, status, batch, n,
                      F32Ptr(unsafe_from_address=Int(scratch.unsafe_ptr())))
        var bad = List[Int32](length=1, fill=Int32(0))
        self.ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
        self.ctx.synchronize()
        _ = scratch^
        _ = da^
        _ = src^
        _ = dw_^
        _ = dv_^
        _ = status^
        _ = gate^
        return Int(bad[0])

    def chol(mut self, n: Int, a: Int, l: Int) raises -> Int:
        # the factor in place over a copy (potrf_lower's contract), then into the arena at l
        var words = n * n
        var da = self.ctx.enqueue_create_buffer[DType.float32](words)
        var src = self.df.create_sub_buffer[DType.float32](a, words)
        self.ctx.enqueue_copy(dst_buf=da, src_buf=src)
        var nb = chol_nb_for(n, CHOL_NB_PINNED)
        var ws = self.ctx.enqueue_create_buffer[DType.float32](chol_workspace_floats(n, nb))
        var trace = IdentityTrace()
        add_jitter(self.ctx, da, n, Float32(0.0), CHOL_ELEM_TPB)
        var run = potrf_lower(self.ctx, da, ws, n, trace, chol_default_nb_hint(), CHOL_PANEL_TPB, CHOL_ELEM_TPB)
        var dst = self.df.create_sub_buffer[DType.float32](l, words)
        self.ctx.enqueue_copy(dst_buf=dst, src_buf=da)
        self.ctx.synchronize()
        _ = da^
        _ = src^
        _ = ws^
        _ = dst^
        return run.info

    def trsm(mut self, n: Int, nrhs: Int, l: Int, b: Int, upper: Bool) raises:
        var lb = self.df.create_sub_buffer[DType.float32](l, n * n)
        var bb = self.df.create_sub_buffer[DType.float32](b, n * nrhs)
        var trace = IdentityTrace()
        if upper:
            trsm_upper(self.ctx, lb, bb, n, nrhs, trace, "csp.trsm.upper")
        else:
            trsm_lower(self.ctx, lb, bb, n, nrhs, trace, "csp.trsm.lower")
        # no wait (care-signal: was one a solve): both are views of the arena, which the column keeps for the run, and
        # every later stage follows on the stream (trsm's contract: the caller keeps the buffers past its own wait)
        _ = lb^
        _ = bb^

    def mahalanobis(mut self, units: Int, c: Int, samples: Int, a: Int, l: Int, x: Int, y: Int, dst: Int, failed: Int
                    ) raises:
        self.ctx.enqueue_function[csp_factor_kernel](self._f(), Int32(c), Int32(a), Int32(l), Int32(failed),
                                                     grid_dim=units, block_dim=min(c, CSP_PHAM_TPB))
        var cells = units * samples
        self.ctx.enqueue_function[csp_mahalanobis_kernel](self._f(), Int32(cells), Int32(c), Int32(samples), Int32(l),
                                                          Int32(x), Int32(y), Int32(dst), grid_dim=_grid(cells),
                                                          block_dim=_TPB)

    def damp(mut self, count: Int, d: Int, m: Int, keep: Int, whole: Float32) raises:
        var cells = count * d * d
        self.ctx.enqueue_function[csp_damp_kernel](self._f(), Int32(cells), Int32(d), Int32(m), Int32(keep), whole,
                                                   grid_dim=_grid(cells), block_dim=_TPB)

    def power(mut self, n: Int, c: Int, t: Int, k: Int, filt: Int, dst: Int) raises:
        var cells = n * k
        self.ctx.enqueue_function[csp_power_kernel](self._xp(), self._f(), Int32(cells), Int32(c), Int32(t), Int32(k),
                                                    Int32(filt), Int32(dst), grid_dim=_grid(cells), block_dim=_TPB)

    def project(mut self, n: Int, c: Int, t: Int, k: Int, filt: Int, dst: Int) raises:
        var cells = n * k * t
        self.ctx.enqueue_function[csp_project_kernel](self._xp(), self._f(), Int32(cells), Int32(c), Int32(t),
                                                      Int32(k), Int32(filt), Int32(dst), grid_dim=_grid(cells),
                                                      block_dim=_TPB)

    def col_stats(mut self, rows: Int, cols: Int, src: Int, mean_at: Int, std_at: Int) raises:
        self.ctx.enqueue_function[csp_col_stats_kernel](self._f(), Int32(rows), Int32(cols), Int32(src),
                                                        Int32(mean_at), Int32(std_at), grid_dim=_grid(cols),
                                                        block_dim=_TPB)

    def features(mut self, rows: Int, cols: Int, src: Int, log: Bool, mean_at: Int, std_at: Int, dst: Int) raises:
        var cells = rows * cols
        self.ctx.enqueue_function[csp_features_kernel](self._f(), Int32(cells), Int32(cols), Int32(src),
                                                       Int32(1 if log else 0), Int32(mean_at), Int32(std_at),
                                                       Int32(dst), grid_dim=_grid(cells), block_dim=_TPB)

    def finish(mut self, src: Int, count: Int, dst_addr: Int) raises:
        if count > 0:
            var part = self.df.create_sub_buffer[DType.float32](src, count)
            if self.there & 2 != 0:
                device_words_copy(self.ctx, dst_addr, Int(part.unsafe_ptr()), count)
            else:
                fold_x_emit(self.ctx, part, dst_addr, count)  # (a host address, or a hand-off slot's word; waits)
            _ = part^

    def center(mut self, n: Int, c: Int, t: Int, pooled: Bool) raises:
        # the column's uploaded X is centred in place (the caller's words are never written)
        var rows = n * c
        var means = self.ctx.enqueue_create_buffer[DType.float32](max(rows, 1))
        self.ctx.enqueue_function[csp_row_mean_kernel](self._xp(), means.unsafe_ptr(), Int32(rows), Int32(t),
                                                       grid_dim=_grid(rows), block_dim=_TPB)
        if pooled:
            # audit2-trees: the channel means' buffer only for the pooled (Xdawn) call, not on every centring
            var pooled_means = self.ctx.enqueue_create_buffer[DType.float32](max(c, 1))
            self.ctx.enqueue_function[csp_pooled_mean_kernel](means.unsafe_ptr(), pooled_means.unsafe_ptr(), Int32(n),
                                                              Int32(c), grid_dim=_grid(c), block_dim=_TPB)
            self.ctx.enqueue_function[csp_center_pooled_kernel](self._xp(), pooled_means.unsafe_ptr(), Int32(rows * t),
                                                                Int32(t), Int32(c), grid_dim=_grid(rows * t),
                                                                block_dim=_TPB)
            self.ctx.synchronize()
            _ = pooled_means^
        else:
            self.ctx.enqueue_function[csp_center_kernel](self._xp(), means.unsafe_ptr(), Int32(rows * t), Int32(t),
                                                         grid_dim=_grid(rows * t), block_dim=_TPB)
            self.ctx.synchronize()
        _ = means^

    def corr(mut self, count: Int, d: Int, m: Int) raises:
        var cells = count * d * d
        var stage = self.ctx.enqueue_create_buffer[DType.float32](max(cells, 1))
        var src = self.df.create_sub_buffer[DType.float32](m, cells)
        self.ctx.enqueue_copy(dst_buf=stage, src_buf=src)
        self.ctx.enqueue_function[csp_corr_kernel](self._f(), stage.unsafe_ptr(), Int32(cells), Int32(d), Int32(m),
                                                   grid_dim=_grid(cells), block_dim=_TPB)
        self.ctx.synchronize()
        _ = src^
        _ = stage^


def csp_row_mean_kernel(x: FP, means: FP, rows: Int32, t: Int32):
    var r = _tid()
    if r < Int(rows):
        means[unsafe_offset=r] = csp_row_mean(x, r, Int(t))


def csp_center_kernel(x: FP, means: FP, words: Int32, t: Int32):
    var w = _tid()
    if w < Int(words):
        x[unsafe_offset=w] = sub(x[unsafe_offset=w], means[unsafe_offset=w // Int(t)])


def csp_pooled_mean_kernel(means: FP, pooled: FP, n: Int32, c: Int32):
    var ch = _tid()
    if ch < Int(c):
        pooled[unsafe_offset=ch] = csp_pooled_mean(means, ch, Int(n), Int(c))


def csp_center_pooled_kernel(x: FP, pooled: FP, words: Int32, t: Int32, c: Int32):
    var w = _tid()
    if w < Int(words):
        x[unsafe_offset=w] = sub(x[unsafe_offset=w], pooled[unsafe_offset=(w // Int(t)) % Int(c)])


def csp_corr_kernel(f: FP, stage: FP, cells: Int32, d: Int32, m: Int32):
    var w = _tid()
    if w < Int(cells):
        f[unsafe_offset=Int(m) + w] = csp_corr_entry(f, stage, w, Int(d), Int(m))


def csp_covariances_device(ctx: DeviceContext, x: Int, n: Int, c: Int, t: Int, estimator: Int, dst: Int,
                           there: Int = 0) raises -> CspTold:
    """pyriemann's covariances on the device (signal/csp.mojo `csp_covariances_on`); `there` (lane w910): bit 0, x lies on
    the device; bit 1, dst is the answer's own device memory."""
    var col = CspDevice(ctx, x, n * c * t, 0, 0, there)
    return csp_covariances_on(col, n, c, t, estimator, dst)


def csp_inverse_kernel(x: FP, p: FP, dst: FP, words: Int64, k: Int32, c: Int32):
    """One word of inverse_transform a thread: (epoch e, channel a, component j), X[e, j] patterns_[j, a]."""
    var w = _tid()
    if w < Int(words):
        var line = w // Int(k)
        var j = w - line * Int(k)
        var e = line // Int(c)
        dst[unsafe_offset=w] = mul(x[unsafe_offset=e * Int(k) + j], p[unsafe_offset=j * Int(c) + line - e * Int(c)])


def csp_inverse_device(ctx: DeviceContext, x: Int, n: Int, k: Int, c: Int, patterns: List[Float32], dst: Int) raises:
    """MNE CSP.inverse_transform on the device (signal/csp.mojo `csp_inverse_host`'s products; lane w910a: the host made
    them for a GPU request too)."""
    var words = n * c * k
    if words == 0:
        return
    var dx = ctx.enqueue_create_buffer[DType.float32](n * k) if x < 0 else (
        transfer_upload_ptr[DType.float32](ctx, f32_ptr(x), n * k, n * k))
    if x < 0:  # (a hand-off slot's words)
        fold_x_fill(ctx, dx, x, n * k)
    var dp = ctx.enqueue_create_buffer[DType.float32](k * c)
    ctx.enqueue_copy(dst_buf=dp, src_ptr=patterns.unsafe_ptr())
    var made = ctx.enqueue_create_buffer[DType.float32](words)
    ctx.enqueue_function[csp_inverse_kernel](dx.unsafe_ptr(), dp.unsafe_ptr(), made.unsafe_ptr(), Int64(words), Int32(k),
                                             Int32(c), grid_dim=_grid(words), block_dim=_TPB)
    fold_x_emit(ctx, made, dst, words)  # (waits)
    _ = len(patterns)  # read, as the buffers, by what the wait ended
    _ = dx^
    _ = dp^
    _ = made^


def csp_fit_device(ctx: DeviceContext, req: CspRequest) raises -> CspFitted:
    """The fit on the device (signal/csp.mojo `csp_fit_on`)."""
    var col = CspDevice(ctx, req.x, req.n * req.c * req.t, req.codes, req.n if req.codes != 0 else 0)
    return csp_fit_on(col, req)


def csp_transform_device(ctx: DeviceContext, req: CspTransform, x: Int, filters: List[Float32], mean: List[Float32],
                         std: List[Float32]) raises:
    """transform on the device (signal/csp.mojo `csp_transform_on`)."""
    var col = CspDevice(ctx, x, req.n * req.c * req.t, 0, 0)
    csp_transform_on(col, req, filters, mean, std)
