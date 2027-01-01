# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The resident (device-pool) operations of the x_decomp kernel-call table (x_decomp/descriptor_schema.mojo),
# moved unchanged out of x_decomp/descriptor_device.mojo (lane untangle-loads-2, 2026-12-02) so a table that
# serves only the address and resident operations (LinearRegression's TSQR table,
# x_decomp/tsqr_descriptor_device.mojo) compiles without the owner, factor and manifold operations and their
# closures. x_decomp/descriptor_device.mojo calls them from here; no numeric change.
from x_decomp.cells import F32Ptr
from x_decomp.resident import (
    pool_alloc, pool_free, dev_upload_run, dev_download_run, dev_ew_run, dev_gemm_run,
    dev_svd_run, dev_svd_to_run, dev_orth_diag_run,
    dev_colsum_run, dev_rowsum_run, dev_sqdist_run, dev_move_run, dev_upload_finite_run,
    dev_rand_run, dev_absmax_run, dev_lu_run, dev_lu_aux_run, dev_code_rows_run, dev_eigh_to_run,
    IDN_LU_RESIDENT, IDN_CODE_RESIDENT, IDN_EIGH_RESIDENT,
)
from x_decomp.select_dev import (
    dev_reduce_run, dev_order_f_run, dev_argmin_all_run, dev_select_smallest_run, dev_order_small_run,
    dev_topn_rows_run,
)
from x_decomp.resident_qr import dev_eye_run, dev_geqrf_run, dev_orgqr_run, dev_triu_run
from x_decomp.resident_train import (
    dev_from_train_run, dev_to_train_run, dev_tsqr_r_run, dev_tsqr_q_run, dev_finite_run, dev_r_signs_run,
    dev_lu_gesv_run,
)
from x_decomp.s_linalg_fast import (
    LU_RESIDENT_ENTRIES, dev_lu_answers_run, dev_lu_factor_in_run, dev_lu_solve_in_run,
)
from x_decomp.qfix import LU_QFIX, TSVD_QFIX
# (`lu_resid_run`, x_decomp/qfix_fast.mojo, is fast-only: `_lu_resid_run` below imports it inside its
# `comptime if LU_QFIX`)
from x_decomp.s_linalg_fast import s_flags_run
from x_decomp.descriptor_ops import xd_f32, xd_float, xd_i32
from x_decomp.resident_lent import xd_lent_op
from x_decomp.descriptor_schema import (
    XD_DEV_ORDER_SMALL,
    XD_DEV_ALLOC, XD_DEV_FREE, XD_DEV_UPLOAD, XD_DEV_DOWNLOAD, XD_DEV_EW, XD_DEV_GEMM,
    XD_DEV_COLSUM, XD_DEV_ROWSUM, XD_DEV_SQDIST, XD_DEV_MOVE, XD_DEV_ISO_GATHER_MIN, XD_DEV_UPLOAD_FINITE,
    XD_CELL_ADD, XD_CELL_MIN, XD_MV_TAKE_ROWS, XD_MV_TAKE_COLS,
    XD_DEV_REDUCE, XD_DEV_ORDER, XD_DEV_SVD, XD_DEV_ORTH_DIAG,
    XD_LU_RESID, XD_S_FLAGS, XD_QFIX_FLAGS, XD_DEV_RAND, XD_DEV_ABSMAX, XD_DEV_LU, XD_DEV_LU_AUX,
    XD_DEV_CODE_ROWS, XD_DEV_EIGH_TO, XD_DEV_ARGMIN_ALL, XD_DEV_SELECT_SMALLEST,
    XD_DEV_GEQRF, XD_DEV_ORGQR, XD_DEV_TRIU, XD_DEV_EYE, XD_DEV_LU_ANSWERS,
    XD_DEV_FROM_TRAIN, XD_DEV_TO_TRAIN, XD_DEV_TSQR_R, XD_DEV_TSQR_Q,
    XD_DEV_FINITE, XD_DEV_R_SIGNS, XD_DEV_LU_GESV, XD_DEV_LU_FACTOR_IN, XD_DEV_LU_SOLVE_IN,
    XD_DEV_TOPN_ROWS, XD_DEV_SVD_TO,
    xd_dim,
)


def xd_iso_gather_min(d: Int, im: Int, sq: Int, q: Int, dc: Int, nn: Int, one: Int,
                      dn: Int, imn: Int) raises -> Int:
    """Isomap.transform's geodesic step (row N295) on device ids: the kit's
    per-rank `take_rows_at(D, im, q, nn, a, 0)`, `take_cols(SQ, [a])`,
    `ew(ADD, rows, col)` and `ew(MIN, G, cand)`, the same launches with the
    same parameter words in the same order, without a host crossing between
    them. Returns G's id (q x dc); the caller owns it. Temporaries go back
    to the pool as the kit's buffers did when their holders died."""
    var count = q * dc
    if count <= 0 or nn <= 0:
        raise Error("x_decomp: the geodesic gather needs a nonempty query and neighbor set")
    # `_mode_of(col, rows)`: a q x 1 column against q x dc rows.
    var bmode = 0 if dc == 1 else 2
    var g = -1
    # The uploaded index word: a native List held across the rank loop, not an
    # Array per rank (an Array local whose address escapes only as an Int is not
    # initialised for the callee in an optimized Mojo 1.2 build; smoke-triage C01).
    var word = List[Float32](length=1, fill=Float32(0))
    for a in range(nn):  # driver-loop: over neighbor ranks (n_neighbors), one gather-and-min step each, all enqueued on the device
        var rows = pool_alloc(max(count, 1))
        _ = dev_move_run(d, im, rows, XD_MV_TAKE_ROWS, count, dc, 0, 0, nn, a, dn, count, imn)
        # mk_dev_gather(SQ, TAKE_COLS, [a]): the index word uploaded as an
        # exact float32, then the q x 1 column moved out.
        word[0] = Float32(Float64(a))
        var di = pool_alloc(1)
        _ = dev_upload_run(di, F32Ptr(unsafe_from_address=Int(word.unsafe_ptr())), 1)
        _ = word[0]  # keep the index word alive through the synchronous upload
        var col = pool_alloc(max(q, 1))
        _ = dev_move_run(sq, di, col, XD_MV_TAKE_COLS, q, 1, nn, 0, 0, 0, q * nn, q, 1)
        var cand = pool_alloc(max(count, 1))
        _ = dev_ew_run(rows, col, one, cand, XD_CELL_ADD, count, dc, q, bmode, 1, 3, 0.0)
        pool_free(rows)
        pool_free(di)
        pool_free(col)
        if g < 0:
            g = cand
        else:
            var folded = pool_alloc(max(count, 1))
            _ = dev_ew_run(g, cand, one, folded, XD_CELL_MIN, count, dc, count, 0, 1, 3, 0.0)
            pool_free(g)
            pool_free(cand)
            g = folded
    return g


@always_inline
def _lu_resid_run(pa: F32Ptr, px: F32Ptr, pb: F32Ptr, pr: F32Ptr, n: Int, nrhs: Int) raises -> Int:
    """Forwards to `lu_resid_run` (x_decomp/qfix_fast.mojo, fast-only) with the same arguments. It exists because
    `xd_resident_op` calls it inside `if op == XD_LU_RESID:`, where an import cannot be written: the import of the
    fast-only module sits here, directly under this function's `comptime if LU_QFIX`. Inlined; once per XD_LU_RESID
    call and only inside `xd_resident_op`'s own `comptime if LU_QFIX`, so the refusal below is that branch's own text
    and is reached in no build."""
    comptime if LU_QFIX:
        from x_decomp.qfix_fast import lu_resid_run
        return lu_resid_run(pa, px, pb, pr, n, nrhs)
    raise Error("x_decomp native ABI: this binding has no x_decomp_lu_resid")


def xd_resident_op[lent: Bool = False](op: Int, p: List[Int], floats: Int, a: List[Int]) raises -> Int:
    """`lent`: this table also serves a matrix lent on the device (x_decomp/resident_lent.mojo); LinearRegression's TSQR
    table does not, and compiles none of it."""
    if op == XD_DEV_ALLOC:
        return pool_alloc(p[0])
    if op == XD_DEV_FREE:
        pool_free(p[0])
        return 0
    if op == XD_DEV_UPLOAD:
        return dev_upload_run(p[0], xd_f32(a[0]), p[1])
    if op == XD_DEV_UPLOAD_FINITE:
        return dev_upload_finite_run(p[0], xd_f32(a[0]), p[1])
    if op == XD_DEV_DOWNLOAD:
        return dev_download_run(p[0], xd_f32(a[0]), p[1])
    if op == XD_DEV_EW:
        # p = [a, b, c, dst, op, count, d, lb, bm, lc, cm], as dev_ew_py
        return dev_ew_run(p[0], p[1], p[2], p[3], p[4], xd_dim(p[5]), xd_dim(p[6]), xd_dim(p[7]), p[8],
                          xd_dim(p[9]), p[10], xd_float(floats, 0))
    if op == XD_DEV_GEMM:
        return dev_gemm_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]), xd_dim(p[5]), p[6] != 0, p[7] != 0)
    if op == XD_DEV_COLSUM:
        return dev_colsum_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]))
    if op == XD_DEV_ROWSUM:
        return dev_rowsum_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]))
    if op == XD_DEV_SQDIST:
        return dev_sqdist_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]), xd_dim(p[5]), xd_dim(p[6]),
                              xd_float(floats, 0))
    if op == XD_DEV_MOVE:
        return dev_move_run(p[0], p[1], p[2], p[3], xd_dim(p[4]), xd_dim(p[5]), xd_dim(p[6]), xd_dim(p[7]),
                            xd_dim(p[8]), xd_dim(p[9]), xd_dim(p[10]), xd_dim(p[11]), xd_dim(p[12]))
    if op == XD_DEV_ISO_GATHER_MIN:
        return xd_iso_gather_min(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]), xd_dim(p[5]), p[6],
                                 xd_dim(p[7]), xd_dim(p[8]))
    if op == XD_DEV_REDUCE:
        return dev_reduce_run(p[0], p[1], xd_dim(p[2]), p[3])
    if op == XD_DEV_ORDER_SMALL:
        # dev_order_small_py: p = [a, dst, n] (lane entangled-kits, 2026-11-12)
        return dev_order_small_run(p[0], p[1], xd_dim(p[2]))
    if op == XD_DEV_ORDER:
        return dev_order_f_run(p[0], p[1], p[2], p[3], xd_dim(p[4]), p[5], p[6])
    if op == XD_DEV_TOPN_ROWS:
        # p = [s, skip, ids, scores, rows, m, w, skip mode] (AlternatingLeastSquares' batch queries)
        return dev_topn_rows_run(p[0], p[1], p[2], p[3], xd_dim(p[4]), xd_dim(p[5]), xd_dim(p[6]), p[7])
    if op == XD_DEV_SVD:
        return dev_svd_run(p[0], xd_f32(a[0]), xd_f32(a[1]), xd_dim(p[1]), xd_dim(p[2]))
    if op == XD_DEV_SVD_TO:
        # lane w890: p = [a, s, vt, m, n]
        return dev_svd_to_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_ORTH_DIAG:
        return dev_orth_diag_run(p[0], p[1], xd_f32(a[0]), xd_dim(p[2]), xd_dim(p[3]))
    if op == XD_DEV_GEQRF:
        # lane vdf-linalg2: p = [a, h, tau, rows, cols]
        return dev_geqrf_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_ORGQR:
        # p = [h, tau, q, rows, cols, k, qc]
        return dev_orgqr_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]), xd_dim(p[5]), xd_dim(p[6]))
    if op == XD_DEV_TRIU:
        # p = [h, dst, r, c]
        return dev_triu_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]))
    if op == XD_DEV_EYE:
        # p = [dst, r, c]
        return dev_eye_run(p[0], xd_dim(p[1]), xd_dim(p[2]))
    if op == XD_DEV_LU_ANSWERS:
        comptime if LU_RESIDENT_ENTRIES:
            # a = [a, l, u, p], p = [ilu, ipv, n, permute (bit 1: the four addresses are device memory), want]
            return dev_lu_answers_run(xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_f32(a[3]), p[0], p[1], xd_dim(p[2]),
                                      p[3] & 1 != 0, p[4], p[3] & 2 != 0)
        raise Error("x_decomp native ABI: this binding has no resident LU pair")
    if op == XD_DEV_FROM_TRAIN:
        # lane vdf-linalg6: p = [train handle, dst id, n]
        return dev_from_train_run(p[0], p[1], xd_dim(p[2]))
    if op == XD_DEV_TO_TRAIN:
        # p = [src id, train handle, n]
        return dev_to_train_run(p[0], p[1], xd_dim(p[2]))
    if op == XD_DEV_TSQR_R:
        # a = [r, read when r id < 0], p = [x id, rows, cols, keep, r id, b id, nrhs] (lane vdf-linalg7: R into a
        # pool id, and the right-hand sides beside X)
        var pr = F32Ptr(unsafe_from_address=Int(0)) if p[4] >= 0 else xd_f32(a[0])
        return dev_tsqr_r_run(p[0], pr, xd_dim(p[1]), xd_dim(p[2]), p[3] != 0, p[4], p[5], xd_dim(p[6]))
    if op == XD_DEV_FINITE:
        # p = [id, n]
        return dev_finite_run(p[0], xd_dim(p[1]))
    if op == XD_DEV_R_SIGNS:
        # p = [r id, c id, n]
        return dev_r_signs_run(p[0], p[1], xd_dim(p[2]))
    if op == XD_DEV_LU_GESV:
        # a = [info, 0: not told, and no wait], p = [a id, b id, x id, n, nrhs]
        var told = F32Ptr(unsafe_from_address=Int(0)) if a[0] == 0 else xd_f32(a[0])
        return dev_lu_gesv_run(p[0], p[1], p[2], told, xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_LU_FACTOR_IN:
        comptime if LU_RESIDENT_ENTRIES:
            # a = [info], p = [ia (holds A), ilu, ipv, n]
            return dev_lu_factor_in_run(xd_f32(a[0]), p[0], p[1], p[2], xd_dim(p[3]))
        raise Error("x_decomp native ABI: this binding has no resident LU pair")
    if op == XD_DEV_LU_SOLVE_IN:
        comptime if LU_RESIDENT_ENTRIES:
            # p = [ilu, ipv, ia, ib, ix, n, nrhs, refine]
            return dev_lu_solve_in_run(p[0], p[1], p[2], p[3], p[4], xd_dim(p[5]), xd_dim(p[6]), xd_dim(p[7]))
        raise Error("x_decomp native ABI: this binding has no resident LU pair")
    if op == XD_DEV_TSQR_Q:
        # a = [c, read when c id < 0], p = [owner, c id, q id, m, n, k]; the owner is freed on every path
        var qm = 0
        var qn = 0
        var qk = 0
        try:
            qm = xd_dim(p[3])
            qn = xd_dim(p[4])
            qk = xd_dim(p[5])
            if p[1] < 0 and a[0] == 0:
                raise Error("x_decomp: null float32 buffer address")
        except e:
            _ = dev_tsqr_q_run(p[0], -1, F32Ptr(unsafe_from_address=Int(0)), -1, 0, 0, 0)
            raise e^
        var pc = F32Ptr(unsafe_from_address=a[0]) if p[1] < 0 else F32Ptr(unsafe_from_address=Int(0))
        return dev_tsqr_q_run(p[0], p[1], pc, p[2], qm, qn, qk)
    # lane calltable-prep-decomp (2026-11-11): the kit's remaining resident
    # doors (x_decomp_resident_pyapi.mojo, x_decomp_select_dev_pyapi.mojo),
    # compiled in exactly where the binding registers the door.
    if op == XD_DEV_RAND:
        # dev_rand_py: p = [dst, count, seed, stream, kind]
        return dev_rand_run(p[0], xd_dim(p[1]), p[2], p[3], p[4])
    if op == XD_DEV_ABSMAX:
        return dev_absmax_run(p[0], p[1], xd_dim(p[2]), xd_dim(p[3]), p[4] != 0)
    if op == XD_DEV_ARGMIN_ALL:
        return dev_argmin_all_run(p[0], p[1], p[2], xd_dim(p[3]))
    if op == XD_DEV_SELECT_SMALLEST:
        return dev_select_smallest_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]))
    if op == XD_DEV_LU:
        comptime if IDN_LU_RESIDENT:
            return dev_lu_run(p[0], p[1], xd_i32(a[0]), xd_f32(a[1]), xd_dim(p[2]))
        raise Error("x_decomp native ABI: this binding has no x_decomp_dev_lu")
    if op == XD_DEV_LU_AUX:
        comptime if IDN_LU_RESIDENT:
            return dev_lu_aux_run(p[0], xd_i32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_f32(a[3]), xd_f32(a[4]),
                                  xd_dim(p[1]), xd_dim(p[2]))
        raise Error("x_decomp native ABI: this binding has no x_decomp_dev_lu_aux")
    if op == XD_DEV_CODE_ROWS:
        # dev_code_rows_py: kind unchecked; alpha and tol as binary64
        comptime if IDN_CODE_RESIDENT:
            return dev_code_rows_run(p[0], p[1], p[2], p[3], xd_dim(p[4]), xd_dim(p[5]), xd_dim(p[6]),
                                     xd_dim(p[7]), xd_float(floats, 0), xd_float(floats, 1))
        raise Error("x_decomp native ABI: this binding has no x_decomp_dev_code_rows")
    if op == XD_DEV_EIGH_TO:
        comptime if IDN_EIGH_RESIDENT:
            return dev_eigh_to_run(p[0], p[1], p[2], xd_dim(p[3]), xd_dim(p[4]))
        raise Error("x_decomp native ABI: this binding has no x_decomp_dev_eigh_to")
    if op == XD_LU_RESID:
        # lu_resid_py: n and nrhs unchecked, as the door read them
        comptime if LU_QFIX:
            return _lu_resid_run(xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_f32(a[3]), p[0], p[1])
        raise Error("x_decomp native ABI: this binding has no x_decomp_lu_resid")
    if op == XD_S_FLAGS:
        return s_flags_run()
    if op == XD_QFIX_FLAGS:
        # qfix_flags_py: bit 2 TSVD_QFIX, bit 4 LU_QFIX
        var f = 0
        comptime if TSVD_QFIX:
            f |= 2
        comptime if LU_QFIX:
            f |= 4
        return f
    comptime if lent:
        return xd_lent_op(op, p, floats, a)
    raise Error("x_decomp native ABI: unknown resident operation " + String(op))
