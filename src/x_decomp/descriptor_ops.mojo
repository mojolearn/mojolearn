# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The host-address operations of the x_decomp kernel-call table
# (x_decomp/descriptor_schema.mojo), generic over the image's executor:
# x_decomp/descriptor_device.mojo instantiates them on DevExec (the GPU
# binding's `x_decomp_ew` etc. are `ew_py[DevExec]`), x_decomp/descriptor_host.mojo
# on HostExec. Each branch is the body of the matching door in
# providers/python/x_decomp_api_pyapi.mojo (`ew_py`, `gemm_py`, `colsum_py`,
# `rowsum_py`, `sqdist_py`, `move_py`) on typed words instead of Python objects:
# the same dimension checks, the same float32 rounding of the scalar, the same
# typed entry. The caller (bindings/kit_call.mojo) releases the GIL around
# these, as the doors did.
from x_decomp.api import ew_run, gemm_run, sqdist_run, move_run, idn_flags_run, tsqr_r_run, ols_tsqr_r_run, order_f_run, svd_run, rank_above_run, geqrf_run, orgqr_run
from x_decomp.api import tsqr_q_run, r_signs_run
from x_decomp.api import (
    rand_run, lu_solve_run, eigh_run, lasso_rows_run, lars_rows_run, omp_rows_run, lu_aux_run, absmax_sign_run,
    select_smallest_run, argmin_all_run,
)
from x_decomp.select_ops import reduce_run, order_small_run
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.exec_trait import Exec
from x_decomp.descriptor_schema import (
    XD_EW, XD_GEMM, XD_COLSUM, XD_ROWSUM, XD_SQDIST, XD_MOVE, xd_dim,
    XD_FLAGS, XD_TSQR_R, XD_OLS_TSQR_R, XD_ORDER, XD_SVD, XD_RANK, XD_ORTH_DIAG, XD_GEQRF, XD_ORGQR,
    XD_RAND, XD_LU, XD_LU_SOLVE, XD_EIGH, XD_LASSO_ROWS, XD_LARS_ROWS, XD_OMP_ROWS, XD_LU_AUX, XD_ABSMAX_SIGN,
    XD_REDUCE, XD_SELECT_SMALLEST, XD_ARGMIN_ALL, XD_ORDER_SMALL, XD_TSQR_Q, XD_R_SIGNS, XD_NORM,
    XD_PIVOT_ORDER,
)
from x_decomp.norm_cell import NORM_KIND_COUNT


def xd_f32(address: Int) raises -> F32Ptr:
    """`_f` of the doors: a host float32 buffer, never null."""
    if address == 0:
        raise Error("x_decomp: null float32 buffer address")
    return F32Ptr(unsafe_from_address=address)


def xd_i32(address: Int) raises -> I32Ptr:
    """`_i` of the doors: a host int32 buffer, never null."""
    if address == 0:
        raise Error("x_decomp: null int32 buffer address")
    return I32Ptr(unsafe_from_address=address)


def xd_float(floats: Int, i: Int) raises -> Float64:
    if floats == 0:
        raise Error("x_decomp native ABI: null float span")
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=floats)[unsafe_offset=i]


def xd_is_address_op(op: Int) -> Bool:
    return ((op >= XD_EW and op <= XD_MOVE) or op == XD_FLAGS or op == XD_TSQR_R or op == XD_OLS_TSQR_R or op == XD_ORDER
            or op == XD_SVD or op == XD_RANK or op == XD_ORTH_DIAG or op == XD_GEQRF or op == XD_ORGQR
            or (op >= XD_RAND and op <= XD_ARGMIN_ALL) or op == XD_ORDER_SMALL or op == XD_TSQR_Q or op == XD_R_SIGNS
            or op == XD_NORM or op == XD_PIVOT_ORDER)


def xd_address_op[E: Exec](op: Int, a: List[Int], p: List[Int], floats: Int) raises -> Int:
    """One host-address operation; returns what the door returned."""
    if op == XD_EW:
        # p = [op, count, d, lb, bm, lc, cm], as x_decomp_ew
        var count = xd_dim(p[1])
        var d = xd_dim(p[2])
        var lb = xd_dim(p[3])
        var lc = xd_dim(p[5])
        var sv = Float32(xd_float(floats, 0))
        ew_run[E](p[0], xd_f32(a[0]), xd_f32(a[1]), lb, p[4], xd_f32(a[2]), lc, p[6], xd_f32(a[3]), count, d, sv)
        return count
    if op == XD_GEMM:
        return gemm_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_dim(p[0]), xd_dim(p[1]), xd_dim(p[2]),
                           p[3] != 0, p[4] != 0)
    if op == XD_COLSUM:
        var n = xd_dim(p[0])
        var d = xd_dim(p[1])
        E.colsum(xd_f32(a[0]), xd_f32(a[1]), n, d)
        return d
    if op == XD_ROWSUM:
        var n = xd_dim(p[0])
        var d = xd_dim(p[1])
        E.rowsum(xd_f32(a[0]), xd_f32(a[1]), n, d)
        return n
    if op == XD_SQDIST:
        # the Minkowski p rounded once to float32, as sqdist_py rounds it
        var pw = Float32(xd_float(floats, 0))
        return sqdist_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_dim(p[0]), xd_dim(p[1]), xd_dim(p[2]),
                             xd_dim(p[3]), pw)
    if op == XD_MOVE:
        var count = xd_dim(p[1])
        move_run(p[0], xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), count, xd_dim(p[2]), xd_dim(p[3]), xd_dim(p[4]),
                 xd_dim(p[5]), xd_dim(p[6]), xd_dim(p[7]), xd_dim(p[8]), xd_dim(p[9]))
        return count
    if op == XD_FLAGS:
        return idn_flags_run()
    if op == XD_TSQR_R:
        return tsqr_r_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_dim(p[0]), xd_dim(p[1]), xd_dim(p[2]), p[3] != 0)
    if op == XD_OLS_TSQR_R:
        return ols_tsqr_r_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_f32(a[3]), a[4], xd_dim(p[0]), xd_dim(p[1]))
    if op == XD_ORDER:
        order_f_run(a[0], xd_dim(p[0]), a[1])
        return p[0]
    if op == XD_ORDER_SMALL:
        # order_small_py: p = [n] (lane entangled-kits, 2026-11-12)
        var n = xd_dim(p[0])
        order_small_run(xd_f32(a[0]), xd_f32(a[1]), n)
        return n
    if op == XD_TSQR_Q:
        # tsqr_q_py: q (m x k) = Q c for the factorization XD_TSQR_R kept,
        # then released; p = [m, n, k, handle] (lane entangled-decompkit,
        # 2026-11-12; the owner handle XD_TSQR_R returned with keep, lane
        # linalg-owner 2026-11-22). k == 0 only releases the owner.
        if len(p) != 4:
            raise Error("x_decomp: tsqr_q needs [m, n, k, owner handle]")
        var qm = 0
        var qn = 0
        var k = 0
        try:
            qm = xd_dim(p[0])
            qn = xd_dim(p[1])
            k = xd_dim(p[2])
            if a[0] == 0 or a[1] == 0:
                raise Error("x_decomp: null float32 buffer address")
        except e:
            # a refused descriptor still frees the owner it was handed
            # (k == 0 reads neither buffer; one word stands in for both)
            var word = List[Float32](length=1, fill=0.0)
            var pw = F32Ptr(unsafe_from_address=Int(word.unsafe_ptr()))
            tsqr_q_run[E](p[3], pw, pw, 0, 0, 0)
            _ = word^  # keep the word alive through the release above
            raise e^
        tsqr_q_run[E](p[3], xd_f32(a[0]), xd_f32(a[1]), qm, qn, k)
        return k
    if op == XD_R_SIGNS:
        # r_signs_py: p = [n] (lane entangled-decompkit, 2026-11-12)
        r_signs_run(xd_f32(a[0]), xd_f32(a[1]), xd_dim(p[0]))
        return 0
    if op == XD_SVD:
        svd_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_dim(p[0]), xd_dim(p[1]))
        return p[1]
    if op == XD_RANK:
        return rank_above_run(a[0], xd_dim(p[0]), xd_float(floats, 0))
    if op == XD_ORTH_DIAG:
        E.orth_diag(xd_f32(a[0]), xd_dim(p[0]), xd_dim(p[1]), xd_f32(a[1]))
        return p[1]
    if op == XD_GEQRF:
        return geqrf_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_dim(p[0]), xd_dim(p[1]))
    if op == XD_ORGQR:
        orgqr_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_dim(p[0]), xd_dim(p[1]), xd_dim(p[2]), xd_dim(p[3]))
        return p[3]
    # lane calltable-prep-decomp (2026-11-11): the kit's remaining host doors.
    if op == XD_RAND:
        # rand_py: p = [count, seed, stream, kind]
        var count = xd_dim(p[0])
        rand_run[E](xd_f32(a[0]), count, p[1], p[2], p[3])
        return count
    if op == XD_LU:
        var n = xd_dim(p[0])
        E.lu(xd_f32(a[0]), xd_i32(a[1]), xd_f32(a[2]), n)
        return n
    if op == XD_LU_SOLVE:
        var n = xd_dim(p[0])
        lu_solve_run[E](xd_f32(a[0]), xd_i32(a[1]), xd_f32(a[2]), n, xd_dim(p[1]), xd_dim(p[2]))
        return n
    if op == XD_EIGH:
        var n = xd_dim(p[0])
        eigh_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), n, xd_dim(p[1]))
        return n
    if op == XD_LASSO_ROWS:
        # lasso_rows_py: alpha and tol rounded once to float32
        var n = xd_dim(p[0])
        lasso_rows_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_f32(a[3]), n, xd_dim(p[1]), xd_dim(p[2]),
                          p[3] != 0, Float32(xd_float(floats, 0)), Float32(xd_float(floats, 1)))
        return n
    if op == XD_LARS_ROWS:
        var n = xd_dim(p[0])
        lars_rows_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_f32(a[3]), n, xd_dim(p[1]), xd_dim(p[2]),
                         xd_dim(p[3]))
        return n
    if op == XD_OMP_ROWS:
        var n = xd_dim(p[0])
        omp_rows_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), xd_f32(a[3]), n, xd_dim(p[1]), xd_dim(p[2]))
        return n
    if op == XD_LU_AUX:
        var n = xd_dim(p[0])
        lu_aux_run[E](xd_f32(a[0]), xd_i32(a[1]), xd_f32(a[2]), xd_f32(a[3]), xd_f32(a[4]), xd_f32(a[5]), n,
                      xd_dim(p[1]))
        return n
    if op == XD_ABSMAX_SIGN:
        return absmax_sign_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_dim(p[0]), xd_dim(p[1]), p[2] != 0)
    if op == XD_REDUCE:
        reduce_run(xd_f32(a[0]), xd_f32(a[1]), xd_dim(p[0]), p[1])
        return 1
    if op == XD_SELECT_SMALLEST:
        var h = xd_dim(p[1])
        select_smallest_run(a[0], xd_dim(p[0]), h, a[1], a[2])
        return h
    if op == XD_ARGMIN_ALL:
        # argmin_all_py: the count unchecked, as the door passed it
        return argmin_all_run(a[0], p[0], a[1])
    if op == XD_PIVOT_ORDER:
        var m = xd_dim(p[0])
        var n = xd_dim(p[1])
        if p[2] != 1 and p[2] != 2:
            raise Error("x_decomp: a pivot order's matrix has 1 or 2 words an entry, got " + String(p[2]))
        if m > 0 and n * p[2] > 2147483647 // m:
            raise Error("x_decomp: a pivot order's matrix passes 2^31 - 1 words")
        E.pivot_order(xd_f32(a[0]), xd_i32(a[1]), m, n, p[2])
        return n
    if op == XD_NORM:
        # lane w530-t13: linalg.norm / linalg.cond (x_decomp/norm_cell.mojo); p = [outer, length, inner, kind]
        var outer = xd_dim(p[0])
        var length = xd_dim(p[1])
        var inner = xd_dim(p[2])
        if p[3] < 0 or p[3] >= NORM_KIND_COUNT:
            raise Error("x_decomp: unknown norm kind " + String(p[3]))
        if inner < 1 or (outer > 0 and length * inner > 2147483647 // outer):
            raise Error("x_decomp: norm shape out of range")
        E.norm_reduce(xd_f32(a[0]), xd_f32(a[1]), outer, length, inner, p[3], Float32(xd_float(floats, 0)))
        return outer * inner
    raise Error("x_decomp native ABI: not a host-address operation " + String(op))
