# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the scorecard operations (lane scorecard-1, 2026-11-29): one kernel per stage of
x_prep/scorecard.mojo, one thread per unit of its body (a feature, an element, a row, a column, a chunk of an entry),
and the table entry `scorecard_ops_device_v1` (x_prep/scorecard_table.mojo).

EACH OPERATION IS ONE CALL ON THE DEVICE. Its inputs are uploaded once, its scratch and outputs are this call's
device buffers, every stage runs in stream order on the x_prep image's one context (x_prep/store_slot.mojo
`x_prep_ctx`), and its outputs are downloaded once before the one synchronize; no word is read back between stages.
The CPU column is x_prep/host/scorecard_host.mojo, the same bodies."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_prep.store_slot import x_prep_ctx
from x_prep.scorecard_table import (
    SC_OP_BIN_FIT, SC_OP_BIN_APPLY, SC_OP_POINTS, SC_OP_PSI, SC_OP_KS, SC_OP_LOGIT, sc_ops_check_spans,
)
from x_prep.scorecard import (
    ScF, ScI, ScU, SCQ_WORDS, SC_METRIC_SCORE, SC_METRIC_INDICES, SC_COV_NONROBUST, SC_KS_OI, SC_KS_OF, SC_LOGIT_ROW,
    SC_LOGIT_SCALARS, sc_rows, sc_oi_stride, sc_of_stride, sc_wi_stride, sc_wf_stride, sc_bin_fit_unit, sc_apply_unit,
    sc_score_unit, sc_points_scale_unit, sc_points_unit, sc_psi_unit, sc_psi_oi_stride, sc_psi_of_stride, sc_ks_unit,
    sc_logit_entries, sc_logit_chunks, sc_logit_row_unit, sc_logit_part_unit, sc_logit_fold_unit, sc_logit_solve_unit,
    sc_ks_exact_live, SC_KS_ASYMP, sc_ks_exact_tiles, sc_ks_exact_init_unit, sc_ks_exact_tile_unit, sc_ks_exact_end_unit,
)
from x_linear.team import team_barrier

comptime SC_TPB = 128


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    var g = (total + SC_TPB - 1) // SC_TPB
    return g if g > 0 else 1


@always_inline
def _f(address: Int) -> ScF:
    return ScF(unsafe_from_address=address)


@always_inline
def _i(address: Int) -> ScI:
    return ScI(unsafe_from_address=address)


# ---------------------------------------------------------------- kernels (one thread per unit of a body)


def sc_bin_fit_kernel(x: ScF, y: ScI, kinds: ScI, special: ScF, q: ScI, qf: ScF, u: ScU, wi: ScI, wf: ScF,
                      outi: ScI, outf: ScF, cv: ScF, cb: ScI, d: Int32):
    var j = _tid()
    if j < Int(d):
        sc_bin_fit_unit(j, x, y, kinds, special, q, qf, u, wi, wf, outi, outf, cv, cb)


def sc_apply_kernel(x: ScF, kinds: ScI, special: ScF, bi: ScI, bf: ScF, cv: ScF, cb: ScI, out_f: ScF, out_i: ScI,
                    total: Int32, d: Int32, metric: Int32, spec_const: Int32, spec_val: Float32, miss_const: Int32,
                    miss_val: Float32, bmax: Int32, cstride: Int32, s: Int32):
    var t = _tid()
    if t < Int(total):
        sc_apply_unit(t, x, Int(d), Int(metric), spec_const != 0, spec_val, miss_const != 0, miss_val, Int(bmax),
                      Int(cstride), Int(s), kinds, special, bi, bf, cv, cb, out_f, out_i)


def sc_score_kernel(x: ScF, kinds: ScI, special: ScF, bi: ScI, bf: ScF, cv: ScF, cb: ScI, points: ScF, out_f: ScF,
                    rows: Int32, d: Int32, bmax: Int32, cstride: Int32, s: Int32, base_pts: Float32):
    var i = _tid()
    if i < Int(rows):
        sc_score_unit(i, x, Int(d), Int(bmax), Int(cstride), Int(s), kinds, special, bi, bf, cv, cb, points,
                      base_pts, out_f)


def sc_points_scale_kernel(d: Int32, bmax: Int32, method: Int32, flags: Int32, intercept: Float32, pdo: Float32,
                           odds: Float32, points0: Float32, smin: Float32, smax: Float32, coef: ScF, bi: ScI, bf: ScF,
                           scale: ScF):
    """One thread: the scaling (a fold over the features, model-sized). flags: bit 1 intercept_based, 2 reverse,
    3 rounding."""
    if _tid() == 0:
        var fl = Int(flags)
        sc_points_scale_unit(Int(d), Int(bmax), Int(method), (fl & 2) != 0, (fl & 4) != 0, (fl & 8) != 0,
                             intercept, pdo, odds, points0, smin, smax, coef, bi, bf, scale)


def sc_points_kernel(d: Int32, bmax: Int32, flags: Int32, intercept: Float32, coef: ScF, bi: ScI, bf: ScF,
                     scale: ScF, points: ScF):
    var j = _tid()
    if j < Int(d):
        var fl = Int(flags)
        # flags >> 4: the scaling method (lane api-gaps-tab: the points depend on it, x_prep/scorecard.mojo)
        sc_points_unit(j, Int(d), Int(bmax), (fl & 2) != 0, (fl & 4) != 0, (fl & 8) != 0, intercept, coef, bi, bf,
                       scale, points, fl >> 4)


def sc_psi_kernel(e: ScF, ne: Int32, act: ScF, na: Int32, d: Int32, nb: Int32, method: Int32, given: ScF,
                  ngiven: Int32, eps: Float32, u: ScU, outi: ScI, outf: ScF):
    var j = _tid()
    if j < Int(d):
        sc_psi_unit(j, e, Int(ne), act, Int(na), Int(d), Int(nb), Int(method), given, Int(ngiven), eps, u, outi, outf)


def sc_ks_kernel(s1: ScF, s2: ScF, ylab: ScI, n1: Int32, n2: Int32, d: Int32, alternative: Int32, method: Int32,
                 labelled: Int32, u: ScU, outi: ScI, outf: ScF):
    var j = _tid()
    if j < Int(d):
        sc_ks_unit(j, s1, s2, ylab, Int(n1), Int(n2), Int(d), Int(alternative), Int(method), labelled != 0, u,
                   outi, outf)


def sc_ks_exact_kernel(alternative: Int32, outi: ScI, outf: ScF, w: ScF, stride: Int32):
    """One block per column (lane gbdt-gaps-1): the exact p-value's tiles, one anti-diagonal after another, the
    tiles of a diagonal across the block's threads, a block barrier that orders device memory between diagonals
    (x_linear/team.mojo `team_barrier`). Every thread of the block reads the same method word and lattice size,
    so every thread meets every barrier."""
    var j = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var oi = outi + j * SC_KS_OI
    var live = sc_ks_exact_live(oi)
    if live:
        if tid == 0:
            sc_ks_exact_init_unit(j, Int(alternative), outi, w, Int(stride))
        team_barrier()
        var rows_t = sc_ks_exact_tiles(Int(oi[2]))
        var cols_t = sc_ks_exact_tiles(Int(oi[3]))
        if rows_t > 0 and cols_t > 0:
            for diag in range(rows_t + cols_t - 1):
                var a_lo = max(0, diag - (cols_t - 1))
                var a_hi = min(diag, rows_t - 1)
                var q = tid
                while q <= a_hi - a_lo:
                    var a_ = a_lo + q
                    sc_ks_exact_tile_unit(j, a_, diag - a_, Int(alternative), outi, w, Int(stride))
                    q += nt
                team_barrier()
    if tid == 0:
        sc_ks_exact_end_unit(j, outi, outf, w, Int(stride))


def sc_logit_row_kernel(x: ScF, y: ScI, beta: ScF, n: Int32, pf: Int32, icpt: Int32, wrow: ScF):
    var i = _tid()
    if i < Int(n):
        sc_logit_row_unit(i, x, y, beta, Int(pf), Int(icpt), wrow)


def sc_logit_part_kernel(x: ScF, y: ScI, units: Int32, pf: Int32, icpt: Int32, n: Int32, robust: Int32, wrow: ScF,
                         part: ScF, ipart: ScI):
    var t = _tid()
    if t < Int(units):
        sc_logit_part_unit(t, x, y, Int(pf), Int(icpt), Int(n), robust != 0, wrow, part, ipart)


def sc_logit_fold_kernel(nent: Int32, pf: Int32, icpt: Int32, n: Int32, robust: Int32, part: ScF, ipart: ScI,
                         hmat: ScF, mmat: ScF, sc: ScF):
    var ent = _tid()
    if ent < Int(nent):
        sc_logit_fold_unit(ent, Int(pf), Int(icpt), Int(n), robust != 0, part, ipart, hmat, mmat, sc)


def sc_logit_solve_kernel(pf: Int32, icpt: Int32, n: Int32, cov_type: Int32, lam: Float32, alpha: Float32, beta: ScF,
                          hmat: ScF, mmat: ScF, work: ScF, out_vec: ScF, out_cov: ScF, sc: ScF, status: ScI):
    """One thread: the k x k solve (model-sized)."""
    if _tid() == 0:
        sc_logit_solve_unit(Int(pf), Int(icpt), Int(n), Int(cov_type), lam, alpha, beta, hmat, mmat, work, out_vec,
                            out_cov, sc, status)


# ---------------------------------------------------------------- the operations


def sc_bin_fit_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                      diff: Float32) raises:
    var n = p[0]
    var d = p[1]
    var s = p[2]
    var mm = p[4]
    var bmax = p[9]
    var has_cat = p[14]
    var q_words = List[Int32](length=SCQ_WORDS, fill=Int32(0))
    for w in range(SCQ_WORDS):  # small-loop(plan words: fixed count)
        q_words[w] = Int32(p[w])
    var qf_words = List[Float32](length=1, fill=diff)
    var ctx = x_prep_ctx()
    var cvw = d * n if has_cat != 0 else 1
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n * d, 1))
    if n * d > 0:
        ctx.enqueue_copy(dst_buf=dx, src_ptr=_f(a[0]))
    var dy = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    if n > 0:
        ctx.enqueue_copy(dst_buf=dy, src_ptr=_i(a[1]))
    var dk = ctx.enqueue_create_buffer[DType.int32](max(d, 1))
    ctx.enqueue_copy(dst_buf=dk, src_ptr=_i(a[2]))
    var dsp = ctx.enqueue_create_buffer[DType.float32](max(s, 1))
    if s > 0:
        ctx.enqueue_copy(dst_buf=dsp, src_ptr=_f(a[3]))
    var dq = ctx.enqueue_create_buffer[DType.int32](SCQ_WORDS)
    ctx.enqueue_copy(dst_buf=dq, src_ptr=_i(Int(q_words.unsafe_ptr())))
    var dqf = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.enqueue_copy(dst_buf=dqf, src_ptr=_f(Int(qf_words.unsafe_ptr())))
    var du = ctx.enqueue_create_buffer[DType.uint64](max(d * n, 1))
    var dwi = ctx.enqueue_create_buffer[DType.int32](max(d * sc_wi_stride(n, bmax, mm, has_cat), 1))
    var dwf = ctx.enqueue_create_buffer[DType.float32](max(d * sc_wf_stride(n, bmax, mm), 1))
    var oi_n = d * sc_oi_stride(bmax)
    var of_n = d * sc_of_stride(bmax)
    var doi = ctx.enqueue_create_buffer[DType.int32](max(oi_n, 1))
    var dof = ctx.enqueue_create_buffer[DType.float32](max(of_n, 1))
    var dcv = ctx.enqueue_create_buffer[DType.float32](cvw)
    var dcb = ctx.enqueue_create_buffer[DType.int32](cvw)
    ctx.enqueue_function[sc_bin_fit_kernel](
        dx.unsafe_ptr(), dy.unsafe_ptr(), dk.unsafe_ptr(), dsp.unsafe_ptr(), dq.unsafe_ptr(), dqf.unsafe_ptr(),
        du.unsafe_ptr(), dwi.unsafe_ptr(), dwf.unsafe_ptr(), doi.unsafe_ptr(), dof.unsafe_ptr(), dcv.unsafe_ptr(),
        dcb.unsafe_ptr(), Int32(d), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    if oi_n > 0:
        ctx.enqueue_copy(dst_ptr=_i(a[4]), src_buf=doi)
        ctx.enqueue_copy(dst_ptr=_f(a[5]), src_buf=dof)
    if has_cat != 0 and cvw > 0:
        ctx.enqueue_copy(dst_ptr=_f(a[6]), src_buf=dcv)
        ctx.enqueue_copy(dst_ptr=_i(a[7]), src_buf=dcb)
    ctx.synchronize()
    _ = q_words^
    _ = qf_words^
    _ = dx^
    _ = dy^
    _ = dk^
    _ = dsp^
    _ = dq^
    _ = dqf^
    _ = du^
    _ = dwi^
    _ = dwf^
    _ = doi^
    _ = dof^
    _ = dcv^
    _ = dcb^


def sc_bin_apply_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                        f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var rows = p[0]
    var d = p[1]
    var s = p[2]
    var bmax = p[3]
    var cstride = p[4]
    var metric = p[5]
    var ctx = x_prep_ctx()
    var cvw = max(d * cstride, 1)
    var dx = ctx.enqueue_create_buffer[DType.float32](max(rows * d, 1))
    if rows * d > 0:
        ctx.enqueue_copy(dst_buf=dx, src_ptr=_f(a[0]))
    var dk = ctx.enqueue_create_buffer[DType.int32](max(d, 1))
    ctx.enqueue_copy(dst_buf=dk, src_ptr=_i(a[1]))
    var dsp = ctx.enqueue_create_buffer[DType.float32](max(s, 1))
    if s > 0:
        ctx.enqueue_copy(dst_buf=dsp, src_ptr=_f(a[2]))
    var dbi = ctx.enqueue_create_buffer[DType.int32](max(d * sc_oi_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbi, src_ptr=_i(a[3]))
    var dbf = ctx.enqueue_create_buffer[DType.float32](max(d * sc_of_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbf, src_ptr=_f(a[4]))
    var dcv = ctx.enqueue_create_buffer[DType.float32](cvw)
    var dcb = ctx.enqueue_create_buffer[DType.int32](cvw)
    if cstride > 0:
        ctx.enqueue_copy(dst_buf=dcv, src_ptr=_f(a[5]))
        ctx.enqueue_copy(dst_buf=dcb, src_ptr=_i(a[6]))
    var score = metric == SC_METRIC_SCORE
    var nout = rows if score else rows * d
    var dpts = ctx.enqueue_create_buffer[DType.float32](max(d * sc_rows(bmax), 1) if score else 1)
    if score:
        ctx.enqueue_copy(dst_buf=dpts, src_ptr=_f(a[7]))
    var dof = ctx.enqueue_create_buffer[DType.float32](max(nout, 1))
    var doi = ctx.enqueue_create_buffer[DType.int32](max(nout, 1) if metric == SC_METRIC_INDICES else 1)
    if score:
        ctx.enqueue_function[sc_score_kernel](
            dx.unsafe_ptr(), dk.unsafe_ptr(), dsp.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(), dcv.unsafe_ptr(),
            dcb.unsafe_ptr(), dpts.unsafe_ptr(), dof.unsafe_ptr(), Int32(rows), Int32(d), Int32(bmax), Int32(cstride),
            Int32(s), Float32(f[2]), grid_dim=_grid(rows), block_dim=SC_TPB,
        )
    else:
        ctx.enqueue_function[sc_apply_kernel](
            dx.unsafe_ptr(), dk.unsafe_ptr(), dsp.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(), dcv.unsafe_ptr(),
            dcb.unsafe_ptr(), dof.unsafe_ptr(), doi.unsafe_ptr(), Int32(nout), Int32(d), Int32(metric), Int32(p[6]),
            Float32(f[0]), Int32(p[7]), Float32(f[1]), Int32(bmax), Int32(cstride), Int32(s),
            grid_dim=_grid(nout), block_dim=SC_TPB,
        )
    if nout > 0:
        if metric == SC_METRIC_INDICES:
            ctx.enqueue_copy(dst_ptr=_i(a[9]), src_buf=doi)
        else:
            ctx.enqueue_copy(dst_ptr=_f(a[8]), src_buf=dof)
    ctx.synchronize()
    _ = dx^
    _ = dk^
    _ = dsp^
    _ = dbi^
    _ = dbf^
    _ = dcv^
    _ = dcb^
    _ = dpts^
    _ = dof^
    _ = doi^


def sc_points_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                     f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var d = p[0]
    var bmax = p[1]
    var flags = (2 if p[3] != 0 else 0) | (4 if p[4] != 0 else 0) | (8 if p[5] != 0 else 0)
    var ctx = x_prep_ctx()
    var dbi = ctx.enqueue_create_buffer[DType.int32](max(d * sc_oi_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbi, src_ptr=_i(a[1]))
    var dbf = ctx.enqueue_create_buffer[DType.float32](max(d * sc_of_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbf, src_ptr=_f(a[2]))
    var dcoef = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    ctx.enqueue_copy(dst_buf=dcoef, src_ptr=_f(a[3]))
    var npts = d * sc_rows(bmax)
    var dpts = ctx.enqueue_create_buffer[DType.float32](max(npts, 1))
    var dscale = ctx.enqueue_create_buffer[DType.float32](5)
    ctx.enqueue_function[sc_points_scale_kernel](
        Int32(d), Int32(bmax), Int32(p[2]), Int32(flags), Float32(f[0]), Float32(f[1]), Float32(f[2]), Float32(f[3]),
        Float32(f[4]), Float32(f[5]), dcoef.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(), dscale.unsafe_ptr(),
        grid_dim=1, block_dim=1,
    )
    ctx.enqueue_function[sc_points_kernel](
        Int32(d), Int32(bmax), Int32(flags | (p[2] << 4)), Float32(f[0]), dcoef.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(),
        dscale.unsafe_ptr(), dpts.unsafe_ptr(), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    if npts > 0:
        ctx.enqueue_copy(dst_ptr=_f(a[4]), src_buf=dpts)
    ctx.enqueue_copy(dst_ptr=_f(a[5]), src_buf=dscale)
    ctx.synchronize()
    _ = dbi^
    _ = dbf^
    _ = dcoef^
    _ = dpts^
    _ = dscale^


def sc_psi_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                  eps: Float32) raises:
    var ne = p[0]
    var na = p[1]
    var d = p[2]
    var nb = p[3]
    var method = p[4]
    var ngiven = p[5]
    var ctx = x_prep_ctx()
    var de = ctx.enqueue_create_buffer[DType.float32](max(ne * d, 1))
    if ne * d > 0:
        ctx.enqueue_copy(dst_buf=de, src_ptr=_f(a[0]))
    var da = ctx.enqueue_create_buffer[DType.float32](max(na * d, 1))
    if na * d > 0:
        ctx.enqueue_copy(dst_buf=da, src_ptr=_f(a[1]))
    var dg = ctx.enqueue_create_buffer[DType.float32](max(ngiven, 1))
    if ngiven > 0:
        ctx.enqueue_copy(dst_buf=dg, src_ptr=_f(a[2]))
    var du = ctx.enqueue_create_buffer[DType.uint64](max(d * ne, 1))
    var oi_n = d * sc_psi_oi_stride(nb)
    var of_n = d * sc_psi_of_stride(nb)
    var doi = ctx.enqueue_create_buffer[DType.int32](max(oi_n, 1))
    var dof = ctx.enqueue_create_buffer[DType.float32](max(of_n, 1))
    ctx.enqueue_function[sc_psi_kernel](
        de.unsafe_ptr(), Int32(ne), da.unsafe_ptr(), Int32(na), Int32(d), Int32(nb), Int32(method), dg.unsafe_ptr(),
        Int32(ngiven), eps, du.unsafe_ptr(), doi.unsafe_ptr(), dof.unsafe_ptr(), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    if oi_n > 0:
        ctx.enqueue_copy(dst_ptr=_i(a[3]), src_buf=doi)
        ctx.enqueue_copy(dst_ptr=_f(a[4]), src_buf=dof)
    ctx.synchronize()
    _ = de^
    _ = da^
    _ = dg^
    _ = du^
    _ = doi^
    _ = dof^


def sc_ks_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises:
    var n1 = p[0]
    var n2 = p[1]
    var d = p[2]
    var labelled = p[5] != 0
    var total = n1 + n2
    var ctx = x_prep_ctx()
    var d1 = ctx.enqueue_create_buffer[DType.float32](max(n1 * d, 1))
    if n1 * d > 0:
        ctx.enqueue_copy(dst_buf=d1, src_ptr=_f(a[0]))
    var d2 = ctx.enqueue_create_buffer[DType.float32](max(n2 * d, 1))
    var dlab = ctx.enqueue_create_buffer[DType.int32](max(n1, 1) if labelled else 1)
    if labelled:
        if n1 > 0:
            ctx.enqueue_copy(dst_buf=dlab, src_ptr=_i(a[1]))
    elif n2 * d > 0:
        ctx.enqueue_copy(dst_buf=d2, src_ptr=_f(a[1]))
    var du = ctx.enqueue_create_buffer[DType.uint64](max(d * total, 1))
    # the exact p-value's edge row and column per column (x_prep/scorecard.mojo sc_ks_exact_words: n1 + n2 + 2)
    var stride = total + 2
    var dw = ctx.enqueue_create_buffer[DType.float32](max(d * stride, 1))
    var doi = ctx.enqueue_create_buffer[DType.int32](max(d * SC_KS_OI, 1))
    var dof = ctx.enqueue_create_buffer[DType.float32](max(d * SC_KS_OF, 1))
    ctx.enqueue_function[sc_ks_kernel](
        d1.unsafe_ptr(), d2.unsafe_ptr(), dlab.unsafe_ptr(), Int32(n1), Int32(n2), Int32(d), Int32(p[3]),
        Int32(p[4]), Int32(1 if labelled else 0), du.unsafe_ptr(), doi.unsafe_ptr(),
        dof.unsafe_ptr(), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    # the exact p-value (lane gbdt-gaps-1): one block per column, in stream order after the statistic; no launch
    # when the caller asked for the asymptotic form
    if d > 0 and p[4] != SC_KS_ASYMP:
        ctx.enqueue_function[sc_ks_exact_kernel](
            Int32(p[3]), doi.unsafe_ptr(), dof.unsafe_ptr(), dw.unsafe_ptr(), Int32(stride),
            grid_dim=d, block_dim=SC_TPB,
        )
    if d > 0:
        ctx.enqueue_copy(dst_ptr=_i(a[2]), src_buf=doi)
        ctx.enqueue_copy(dst_ptr=_f(a[3]), src_buf=dof)
    ctx.synchronize()
    _ = d1^
    _ = d2^
    _ = dlab^
    _ = du^
    _ = dw^
    _ = doi^
    _ = dof^


def sc_logit_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                    f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var n = p[0]
    var pf = p[1]
    var icpt = p[2]
    var cov_type = p[3]
    var robust = cov_type != SC_COV_NONROBUST
    var k = pf + icpt
    var ne = sc_logit_entries(k)
    var nch = sc_logit_chunks(n)
    var nent = ne + (ne if robust else 0) + 2
    var units = nent * nch
    var ctx = x_prep_ctx()
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n * pf, 1))
    if n * pf > 0:
        ctx.enqueue_copy(dst_buf=dx, src_ptr=_f(a[0]))
    var dy = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    if n > 0:
        ctx.enqueue_copy(dst_buf=dy, src_ptr=_i(a[1]))
    var db = ctx.enqueue_create_buffer[DType.float32](max(k, 1))
    ctx.enqueue_copy(dst_buf=db, src_ptr=_f(a[2]))
    var drow = ctx.enqueue_create_buffer[DType.float32](max(SC_LOGIT_ROW * n, 1))
    var dpart = ctx.enqueue_create_buffer[DType.float32](max(units, 1))
    var dipart = ctx.enqueue_create_buffer[DType.int32](max(nch, 1))
    var dh = ctx.enqueue_create_buffer[DType.float32](max(k * k, 1))
    var dm = ctx.enqueue_create_buffer[DType.float32](max(k * k, 1))
    var dwork = ctx.enqueue_create_buffer[DType.float32](max(3 * k * k, 1))
    var dvec = ctx.enqueue_create_buffer[DType.float32](max(6 * k, 1))
    var dcov = ctx.enqueue_create_buffer[DType.float32](max(k * k, 1))
    var dsc = ctx.enqueue_create_buffer[DType.float32](SC_LOGIT_SCALARS + 1)
    var dst = ctx.enqueue_create_buffer[DType.int32](1)
    var rflag = Int32(1 if robust else 0)
    ctx.enqueue_function[sc_logit_row_kernel](
        dx.unsafe_ptr(), dy.unsafe_ptr(), db.unsafe_ptr(), Int32(n), Int32(pf), Int32(icpt), drow.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_logit_part_kernel](
        dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(units), Int32(pf), Int32(icpt), Int32(n), rflag, drow.unsafe_ptr(),
        dpart.unsafe_ptr(), dipart.unsafe_ptr(), grid_dim=_grid(units), block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_logit_fold_kernel](
        Int32(nent), Int32(pf), Int32(icpt), Int32(n), rflag, dpart.unsafe_ptr(), dipart.unsafe_ptr(),
        dh.unsafe_ptr(), dm.unsafe_ptr(), dsc.unsafe_ptr(), grid_dim=_grid(nent), block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_logit_solve_kernel](
        Int32(pf), Int32(icpt), Int32(n), Int32(cov_type), Float32(f[0]), Float32(f[1]), db.unsafe_ptr(),
        dh.unsafe_ptr(), dm.unsafe_ptr(), dwork.unsafe_ptr(), dvec.unsafe_ptr(), dcov.unsafe_ptr(), dsc.unsafe_ptr(),
        dst.unsafe_ptr(), grid_dim=1, block_dim=1,
    )
    ctx.enqueue_copy(dst_ptr=_f(a[3]), src_buf=dvec)
    ctx.enqueue_copy(dst_ptr=_f(a[4]), src_buf=dcov)
    ctx.enqueue_copy(dst_ptr=_f(a[5]), src_buf=dsc)
    ctx.enqueue_copy(dst_ptr=_i(a[6]), src_buf=dst)
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = db^
    _ = drow^
    _ = dpart^
    _ = dipart^
    _ = dh^
    _ = dm^
    _ = dwork^
    _ = dvec^
    _ = dcov^
    _ = dsc^
    _ = dst^


# ---------------------------------------------------------------- the table entry


def scorecard_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                            context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        sc_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        if operation == SC_OP_BIN_FIT:
            sc_bin_fit_device(a, p, Float32(f[0]))
        elif operation == SC_OP_BIN_APPLY:
            sc_bin_apply_device(a, p, f)
        elif operation == SC_OP_POINTS:
            sc_points_device(a, p, f)
        elif operation == SC_OP_PSI:
            sc_psi_device(a, p, Float32(f[0]))
        elif operation == SC_OP_KS:
            sc_ks_device(a, p)
        else:
            sc_logit_device(a, p, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct ScorecardOpsDeviceAPI(Defaultable, Movable):
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(scorecard_ops_device_v1)


comptime _OPS_SLOT = "MojolearnScorecardOpsDeviceIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnScorecardOpsDeviceFastV1"
# The publisher identity of this image's table (its entry list's address).
comptime SCORECARD_OPS_DEVICE_API = SharedSlot[ScorecardOpsDeviceAPI, _OPS_SLOT]
