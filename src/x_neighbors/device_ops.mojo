# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Hand-maintained (its generator was deleted 2026-12-03). The GPU driver of every op: host_ops.mojo is the
# CPU column over the SAME items (x_neighbors/items.mojo) in the same order; change both together.
"""The neighbors lane's GPU drivers: one GPU thread per item of x_neighbors/items.mojo."""
from core.launch_words import launch_tid as _tid
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys.compile import is_defined
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.fold_x_device import fold_x_fill, fold_x_fill_i32, fold_x_store_into
from core.fold_x_wide import fold_x_wide_store
from core.admitted_finite_status import enqueue_finite_word
from x_neighbors.items import FP, IP, xn_fold_blocks, sqdist_item, nan_sqdist_item, l1dist_item, kernel_item, matmul_item, rowsum_item, colsum_item, unary_item, knn_select_item, knn_sq_item, take_rows_item, take_cols_item, variance_part_item, variance_mean_item, variance_ss_part_item, variance_fin_item, lof_lrd_item, lof_score_item, kpca_center_item, scale_div_item, svd_flip_item, kpca_alpha_scale_item, nc_std_item, nc_shrink_d_item, nc_shrink_item, nc_decision_item, softmax_item, log_softmax_item, achi2_item, skew_weights_item, skew_transform_item, absdiff_part_item, absdiff_fin_item, row_normalize_item, lp_clamp_item, ls_clamp_item, knn_impute_item, col_degree_item, ls_laplacian_deg_item, row_all_zero_item, pcs_sketch_item, pcs_conv_item, pcs_copy0_item, knn_impute_cell_item, graph_symmetry_row_item, graph_symmetry_fin_item, svgp_var_item, row_argmax_item
from x_neighbors.proba64_nc import softmax64_item
from x_neighbors.sort_items import nc_median_init_item, nc_median_step_item, nc_median_pick_item, nc_med_std_init_item, nc_med_std_step_item, nc_med_std_pick_item, pos_count_item, pos_scan_item, pos_emit_item
from x_neighbors.py2mojo_items import knn_drop_self_item, p2m_mask_value_item, p2m_zero_cols_item, p2m_nan_indicator_item, p2m_sign_label_item, p2m_relabel_init_item, p2m_relabel_first_item, p2m_relabel_count_item, p2m_relabel_scan_item, p2m_relabel_emit_item, p2m_relabel_map_item, p2m_ccount_zero_item, p2m_ccount_add_item, p2m_ccount_emit_item, p2m_const_init_item, p2m_const_cmp_item, p2m_lp_labels_item, p2m_fill_item, p2m_iota_item, p2m_transpose_item, p2m_transpose_i_item, p2m_row_sort_init_item, p2m_row_sort_step_item, p2m_row_sort_emit_item
from core.device_plan import DevicePlan
from core.neural_context import process_ctx

comptime BLOCK = 128


comptime _CTX_NAME = "MojolearnXNeighborsContextIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXNeighborsContextFastV4"


def xn_ctx() raises -> DeviceContext:
    # Native descriptor calls release the GIL. The shared owner synchronizes
    # first construction and publishes the process-lifetime context before
    # other callers read it. Root zero retains this family's device choice;
    # it does not consult a newly bound thread plan or create per-call contexts.
    var plan = DevicePlan("", 1, 0, List[Int](), False)
    return process_ctx[_CTX_NAME](plan)


def xn_plan_ctx() raises -> DeviceContext:
    """`xn_ctx` on the device the calling thread is bound to (lane w1142; core/device_plan.mojo): the same context for a
    thread bound to none, or to device 0. For an operation whose words all lie in host memory, so that a call over several
    devices runs each unit's search on the unit's own device (x_neighbors/fp_dev.mojo)."""
    return process_ctx[_CTX_NAME]()


def _grid(count: Int) -> Int:
    return (count + BLOCK - 1) // BLOCK if count > 0 else 1


def _buf(ctx: DeviceContext, addr: Int, count: Int, upload: Bool) raises -> DeviceBuffer[DType.float32]:
    # THE FOLD X WORD (core/fold_x_device.mojo; lane vdf-scope-cluster3): a NEGATIVE `addr` names a slot of the
    # x_prep store holding a model-selection fold's rows, taken on the device by the member
    # (core/member_fold_x.mojo); the upload is then one device-to-device copy of its first `count` words on this
    # stream, the same bytes as the host gather's upload. A host address is never negative.
    var buf = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
    if upload and count > 0:
        if addr < 0:
            fold_x_fill(ctx, buf, addr, count)
        else:
            ctx.enqueue_copy(dst_buf=buf, src_ptr=FP(unsafe_from_address=addr))
    return buf^


def _buf_i(ctx: DeviceContext, addr: Int, count: Int, upload: Bool) raises -> DeviceBuffer[DType.int32]:
    # lane w997 (OPEN_WORK E2 (1)): a NEGATIVE `addr` is THE FOLD X WORD of a slot holding int32 words as their bits
    # (a tree's row numbers left on the device: cluster/space_tree_device.mojo THE ANSWER STAYS ON THE DEVICE), read
    # by one device copy into the buffer between int32 views of its words (in stream order: no launch, no wait). A host
    # address uploads as before (one compare more an int upload).
    var buf = ctx.enqueue_create_buffer[DType.int32](count if count > 0 else 1)
    if upload and count > 0:
        if addr < 0:
            fold_x_fill_i32(ctx, buf, addr, count)
        else:
            ctx.enqueue_copy(dst_buf=buf, src_ptr=IP(unsafe_from_address=addr))
    return buf^


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], addr: Int, count: Int) raises:
    # one device-to-host DMA of the result; no host-thread staging copy
    # lane w997 (OPEN_WORK E2 (2)): a NEGATIVE `addr` is THE FOLD X WORD of a slot the caller owns (core/
    # member_device_io.mojo): the result's first `count` words go into it by one device-to-device copy, waited
    # (core/fold_x_device.mojo `fold_x_store_into`, the hand-off's output form), and nothing comes to host memory:
    # FeatureAgglomeration's turned X for its merge tree. One compare more a host download.
    if count > 0:
        if addr < 0:
            fold_x_store_into(ctx, addr, buf, count)
        else:
            ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=addr), src_buf=buf)


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], addr: Int, count: Int) raises:
    # (lane w1132b) `_down` of int32 words: a negative `addr` names an int32 slot (a predict's codes), copied as integers
    if count > 0:
        if addr < 0:
            fold_x_store_into(ctx, addr, buf, count)
        else:
            ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=addr), src_buf=buf)


def xn_finite_behind(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], count: Int, status: Int,
) raises -> DeviceBuffer[DType.int32]:
    """The status slot of an x_neighbors op (lane
    a8b-device-x-neighbors-rest): when `status` (a host int32 address) is not
    0, the finite test of the `count` words just uploaded into `buf` is
    enqueued behind that upload (core/admitted_finite_status.mojo: 0 every
    word finite, 1 a NaN or an infinity) and the word is copied to `status`
    on the same stream, so it is valid after the op's own final
    synchronisation: no new sync and no second upload. The door refuses on a
    1 through `admitted_finite_refuse` (the op's outputs are then
    discarded). The caller keeps the returned buffer alive until that
    synchronisation."""
    var word = ctx.enqueue_create_buffer[DType.int32](1)
    if status == 0 or count <= 0:
        return word^
    if status < 0 or status % 4 != 0:
        raise Error("x_neighbors: the status address must be a positive int32-aligned address")
    enqueue_finite_word(ctx, buf.unsafe_ptr(), count, word, 0)
    ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=status), src_buf=word)
    return word^


@always_inline
def _f(addr: Int) -> FP:
    return FP(unsafe_from_address=addr)


@always_inline
def _i(addr: Int) -> IP:
    return IP(unsafe_from_address=addr)


def sqdist_kernel(x: FP, y: FP, res: FP, n_: Int64, m_: Int64, d_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var t = _tid()
    if t < n * m:
        sqdist_item(t, x, y, res, n, m, d)


def op_sqdist(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int, status: Int = 0) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_s = xn_finite_behind(ctx, d_x, n * d, status)
    var d_y = _buf(ctx, y, m * d, True)
    var d_res = _buf(ctx, res, n * m, False)
    ctx.enqueue_function[sqdist_kernel](
        d_x.unsafe_ptr(), d_y.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d),
        grid_dim=_grid(n * m), block_dim=(BLOCK if n * m > 1 else 1),
    )
    _down(ctx, d_res, res, n * m)
    ctx.synchronize()
    _ = d_s^
    _ = d_x^
    _ = d_y^
    _ = d_res^
    _ = ctx^


def nan_sqdist_kernel(x: FP, y: FP, res: FP, n_: Int64, m_: Int64, d_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var t = _tid()
    if t < n * m:
        nan_sqdist_item(t, x, y, res, n, m, d)


def op_nan_sqdist(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_y = _buf(ctx, y, m * d, True)
    var d_res = _buf(ctx, res, n * m, False)
    ctx.enqueue_function[nan_sqdist_kernel](
        d_x.unsafe_ptr(), d_y.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d),
        grid_dim=_grid(n * m), block_dim=(BLOCK if n * m > 1 else 1),
    )
    _down(ctx, d_res, res, n * m)
    ctx.synchronize()
    _ = d_x^
    _ = d_y^
    _ = d_res^
    _ = ctx^


def l1dist_kernel(x: FP, y: FP, res: FP, n_: Int64, m_: Int64, d_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var t = _tid()
    if t < n * m:
        l1dist_item(t, x, y, res, n, m, d)


def op_l1dist(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_y = _buf(ctx, y, m * d, True)
    var d_res = _buf(ctx, res, n * m, False)
    ctx.enqueue_function[l1dist_kernel](
        d_x.unsafe_ptr(), d_y.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d),
        grid_dim=_grid(n * m), block_dim=(BLOCK if n * m > 1 else 1),
    )
    _down(ctx, d_res, res, n * m)
    ctx.synchronize()
    _ = d_x^
    _ = d_y^
    _ = d_res^
    _ = ctx^


def kernel_kernel(x: FP, y: FP, res: FP, n_: Int64, m_: Int64, d_: Int64, kind_: Int64, gamma_: Float32, coef0_: Float32, degree_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var kind = Int(kind_)
    var gamma = gamma_
    var coef0 = coef0_
    var degree = Int(degree_)
    var t = _tid()
    if t < n * m:
        kernel_item(t, x, y, res, n, m, d, kind, gamma, coef0, degree)


def op_kernel(x: Int, y: Int, res: Int, n: Int, m: Int, d: Int, kind: Int, gamma: Float32, coef0: Float32, degree: Int,
              status: Int = 0) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_s = xn_finite_behind(ctx, d_x, n * d, status)
    var d_y = _buf(ctx, y, m * d, True)
    var d_res = _buf(ctx, res, n * m, False)
    ctx.enqueue_function[kernel_kernel](
        d_x.unsafe_ptr(), d_y.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d), Int64(kind), gamma, coef0, Int64(degree),
        grid_dim=_grid(n * m), block_dim=(BLOCK if n * m > 1 else 1),
    )
    _down(ctx, d_res, res, n * m)
    ctx.synchronize()
    _ = d_s^
    _ = d_x^
    _ = d_y^
    _ = d_res^
    _ = ctx^


def matmul_kernel(a: FP, b: FP, res: FP, n_: Int64, k_: Int64, m_: Int64):
    var n = Int(n_)
    var k = Int(k_)
    var m = Int(m_)
    var t = _tid()
    if t < n * m:
        matmul_item(t, a, b, res, n, k, m)


def op_matmul(a: Int, b: Int, res: Int, n: Int, k: Int, m: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * k, True)
    var d_b = _buf(ctx, b, k * m, True)
    var d_res = _buf(ctx, res, n * m, False)
    ctx.enqueue_function[matmul_kernel](
        d_a.unsafe_ptr(), d_b.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(k), Int64(m),
        grid_dim=_grid(n * m), block_dim=(BLOCK if n * m > 1 else 1),
    )
    _down(ctx, d_res, res, n * m)
    ctx.synchronize()
    _ = d_a^
    _ = d_b^
    _ = d_res^
    _ = ctx^


def rowsum_kernel(a: FP, res: FP, n_: Int64, m_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var t = _tid()
    if t < n:
        rowsum_item(t, a, res, n, m)


def op_rowsum(a: Int, res: Int, n: Int, m: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * m, True)
    var d_res = _buf(ctx, res, n, False)
    ctx.enqueue_function[rowsum_kernel](
        d_a.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n)
    ctx.synchronize()
    _ = d_a^
    _ = d_res^
    _ = ctx^


def colsum_kernel(a: FP, res: FP, n_: Int64, m_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var t = _tid()
    if t < m:
        colsum_item(t, a, res, n, m)


def op_colsum(a: Int, res: Int, n: Int, m: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * m, True)
    var d_res = _buf(ctx, res, m, False)
    ctx.enqueue_function[colsum_kernel](
        d_a.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m),
        grid_dim=_grid(m), block_dim=(BLOCK if m > 1 else 1),
    )
    _down(ctx, d_res, res, m)
    ctx.synchronize()
    _ = d_a^
    _ = d_res^
    _ = ctx^


def unary_kernel(x: FP, res: FP, count_: Int64, op_: Int64, a_: Float32, b_: Float32):
    var count = Int(count_)
    var op = Int(op_)
    var a = a_
    var b = b_
    var t = _tid()
    if t < count:
        unary_item(t, x, res, count, op, a, b)


def op_unary(x: Int, res: Int, count: Int, op: Int, a: Float32, b: Float32) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, count, True)
    var d_res = _buf(ctx, res, count, False)
    ctx.enqueue_function[unary_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(count), Int64(op), a, b,
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def knn_select_kernel(dmat: FP, dist: FP, idx: IP, n_: Int64, m_: Int64, k_: Int64, exclude_self_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var k = Int(k_)
    var exclude_self = Int(exclude_self_)
    var t = _tid()
    if t < n:
        knn_select_item(t, dmat, dist, idx, n, m, k, exclude_self)


def op_knn_select(dmat: Int, dist: Int, idx: Int, n: Int, m: Int, k: Int, exclude_self: Int) raises:
    var ctx = xn_ctx()
    var d_dmat = _buf(ctx, dmat, n * m, True)
    var d_dist = _buf(ctx, dist, n * k, False)
    var d_idx = _buf_i(ctx, idx, n * k, False)
    ctx.enqueue_function[knn_select_kernel](
        d_dmat.unsafe_ptr(), d_dist.unsafe_ptr(), d_idx.unsafe_ptr(), Int64(n), Int64(m), Int64(k), Int64(exclude_self),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_dist, dist, n * k)
    _down_i(ctx, d_idx, idx, n * k)
    ctx.synchronize()
    _ = d_dmat^
    _ = d_dist^
    _ = d_idx^
    _ = ctx^


def knn_sq_kernel(x: FP, y: FP, dist: FP, idx: IP, n_: Int64, m_: Int64, d_: Int64, k_: Int64, exclude_self_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var exclude_self = Int(exclude_self_)
    var t = _tid()
    if t < n:
        knn_sq_item(t, x, y, dist, idx, n, m, d, k, exclude_self)


def op_knn_sq(x: Int, y: Int, dist: Int, idx: Int, n: Int, m: Int, d: Int, k: Int, exclude_self: Int,
              status: Int = 0) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_s = xn_finite_behind(ctx, d_x, n * d, status)
    var d_y = _buf(ctx, y, m * d, True)
    var d_dist = _buf(ctx, dist, n * k, False)
    var d_idx = _buf_i(ctx, idx, n * k, False)
    ctx.enqueue_function[knn_sq_kernel](
        d_x.unsafe_ptr(), d_y.unsafe_ptr(), d_dist.unsafe_ptr(), d_idx.unsafe_ptr(), Int64(n), Int64(m), Int64(d), Int64(k), Int64(exclude_self),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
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


def take_rows_kernel(src: FP, rows: IP, res: FP, n_out_: Int64, d_: Int64, n_src_: Int64):
    var n_out = Int(n_out_)
    var d = Int(d_)
    var n_src = Int(n_src_)
    var t = _tid()
    if t < n_out * d:
        take_rows_item(t, src, rows, res, n_out, d, n_src)


def op_take_rows(src: Int, rows: Int, res: Int, n_out: Int, d: Int, n_src: Int) raises:
    var ctx = xn_ctx()
    var d_src = _buf(ctx, src, n_src * d, True)
    var d_rows = _buf_i(ctx, rows, n_out, True)
    var d_res = _buf(ctx, res, n_out * d, False)
    ctx.enqueue_function[take_rows_kernel](
        d_src.unsafe_ptr(), d_rows.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n_out), Int64(d), Int64(n_src),
        grid_dim=_grid(n_out * d), block_dim=(BLOCK if n_out * d > 1 else 1),
    )
    _down(ctx, d_res, res, n_out * d)
    ctx.synchronize()
    _ = d_src^
    _ = d_rows^
    _ = d_res^
    _ = ctx^


def take_cols_kernel(src: FP, cols: IP, res: FP, n_: Int64, src_c_: Int64, c_: Int64):
    var n = Int(n_)
    var src_c = Int(src_c_)
    var c = Int(c_)
    var t = _tid()
    if t < n * c:
        take_cols_item(t, src, cols, res, n, src_c, c)


def op_take_cols(src: Int, cols: Int, res: Int, n: Int, src_c: Int, c: Int) raises:
    var ctx = xn_ctx()
    var d_src = _buf(ctx, src, n * src_c, True)
    var d_cols = _buf_i(ctx, cols, c, True)
    var d_res = _buf(ctx, res, n * c, False)
    ctx.enqueue_function[take_cols_kernel](
        d_src.unsafe_ptr(), d_cols.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(src_c), Int64(c),
        grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1),
    )
    _down(ctx, d_res, res, n * c)
    ctx.synchronize()
    _ = d_src^
    _ = d_cols^
    _ = d_res^
    _ = ctx^


def variance_k0(x: FP, res: FP, part: FP, count_: Int64):
    var count = Int(count_)
    var t = _tid()
    if t < xn_fold_blocks(count):
        variance_part_item(t, x, res, part, count)


def variance_k1(x: FP, res: FP, part: FP, count_: Int64):
    var count = Int(count_)
    var t = _tid()
    if t < 1:
        variance_mean_item(t, x, res, part, count)


def variance_k2(x: FP, res: FP, part: FP, count_: Int64):
    var count = Int(count_)
    var t = _tid()
    if t < xn_fold_blocks(count):
        variance_ss_part_item(t, x, res, part, count)


def variance_k3(x: FP, res: FP, part: FP, count_: Int64):
    var count = Int(count_)
    var t = _tid()
    if t < 1:
        variance_fin_item(t, x, res, part, count)


def op_variance(x: Int, res: Int, count: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, count, True)
    var d_res = _buf(ctx, res, 1, False)
    var d_part = _buf(ctx, 0, xn_fold_blocks(count), False)
    ctx.enqueue_function[variance_k0](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), d_part.unsafe_ptr(), Int64(count),
        grid_dim=_grid(xn_fold_blocks(count)), block_dim=(BLOCK if xn_fold_blocks(count) > 1 else 1),
    )
    ctx.enqueue_function[variance_k1](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), d_part.unsafe_ptr(), Int64(count),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    ctx.enqueue_function[variance_k2](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), d_part.unsafe_ptr(), Int64(count),
        grid_dim=_grid(xn_fold_blocks(count)), block_dim=(BLOCK if xn_fold_blocks(count) > 1 else 1),
    )
    ctx.enqueue_function[variance_k3](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), d_part.unsafe_ptr(), Int64(count),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    _down(ctx, d_res, res, 1)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = d_part^
    _ = ctx^


def lof_lrd_kernel(dist: FP, idx: IP, fit_dist: FP, lrd: FP, k_: Int64, n_: Int64, n_fit_: Int64):
    var k = Int(k_)
    var n = Int(n_)
    var n_fit = Int(n_fit_)
    var t = _tid()
    if t < n:
        lof_lrd_item(t, dist, idx, fit_dist, lrd, k, n, n_fit)


def op_lof_lrd(dist: Int, idx: Int, fit_dist: Int, lrd: Int, k: Int, n: Int, n_fit: Int) raises:
    var ctx = xn_ctx()
    var d_dist = _buf(ctx, dist, n * k, True)
    var d_idx = _buf_i(ctx, idx, n * k, True)
    var d_fit_dist = _buf(ctx, fit_dist, n_fit * k, True)
    var d_lrd = _buf(ctx, lrd, n, False)
    ctx.enqueue_function[lof_lrd_kernel](
        d_dist.unsafe_ptr(), d_idx.unsafe_ptr(), d_fit_dist.unsafe_ptr(), d_lrd.unsafe_ptr(), Int64(k), Int64(n), Int64(n_fit),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_lrd, lrd, n)
    ctx.synchronize()
    _ = d_dist^
    _ = d_idx^
    _ = d_fit_dist^
    _ = d_lrd^
    _ = ctx^


def lof_score_kernel(idx: IP, fit_lrd: FP, lrd: FP, score: FP, k_: Int64, n_: Int64, n_fit_: Int64):
    var k = Int(k_)
    var n = Int(n_)
    var n_fit = Int(n_fit_)
    var t = _tid()
    if t < n:
        lof_score_item(t, idx, fit_lrd, lrd, score, k, n, n_fit)


def op_lof_score(idx: Int, fit_lrd: Int, lrd: Int, score: Int, k: Int, n: Int, n_fit: Int) raises:
    var ctx = xn_ctx()
    var d_idx = _buf_i(ctx, idx, n * k, True)
    var d_fit_lrd = _buf(ctx, fit_lrd, n_fit, True)
    var d_lrd = _buf(ctx, lrd, n, True)
    var d_score = _buf(ctx, score, n, False)
    ctx.enqueue_function[lof_score_kernel](
        d_idx.unsafe_ptr(), d_fit_lrd.unsafe_ptr(), d_lrd.unsafe_ptr(), d_score.unsafe_ptr(), Int64(k), Int64(n), Int64(n_fit),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_score, score, n)
    ctx.synchronize()
    _ = d_idx^
    _ = d_fit_lrd^
    _ = d_lrd^
    _ = d_score^
    _ = ctx^


def kpca_center_kernel(k: FP, fit_cols: FP, pred_rows: FP, fit_all: FP, res: FP, n_: Int64, m_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var t = _tid()
    if t < n * m:
        kpca_center_item(t, k, fit_cols, pred_rows, fit_all, res, n, m)


def op_kpca_center(k: Int, fit_cols: Int, pred_rows: Int, fit_all: Int, res: Int, n: Int, m: Int) raises:
    var ctx = xn_ctx()
    var d_k = _buf(ctx, k, n * m, True)
    var d_fit_cols = _buf(ctx, fit_cols, m, True)
    var d_pred_rows = _buf(ctx, pred_rows, n, True)
    var d_fit_all = _buf(ctx, fit_all, 1, True)
    var d_res = _buf(ctx, res, n * m, False)
    ctx.enqueue_function[kpca_center_kernel](
        d_k.unsafe_ptr(), d_fit_cols.unsafe_ptr(), d_pred_rows.unsafe_ptr(), d_fit_all.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m),
        grid_dim=_grid(n * m), block_dim=(BLOCK if n * m > 1 else 1),
    )
    _down(ctx, d_res, res, n * m)
    ctx.synchronize()
    _ = d_k^
    _ = d_fit_cols^
    _ = d_pred_rows^
    _ = d_fit_all^
    _ = d_res^
    _ = ctx^


def scale_div_kernel(x: FP, res: FP, count_: Int64, s_: Float32):
    var count = Int(count_)
    var s = s_
    var t = _tid()
    if t < count:
        scale_div_item(t, x, res, count, s)


def op_scale_div(x: Int, res: Int, count: Int, s: Float32) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, count, True)
    var d_res = _buf(ctx, res, count, False)
    ctx.enqueue_function[scale_div_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(count), s,
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def svd_flip_kernel(v: FP, n_: Int64, c_: Int64):
    var n = Int(n_)
    var c = Int(c_)
    var t = _tid()
    if t < c:
        svd_flip_item(t, v, n, c)


def op_svd_flip(v: Int, n: Int, c: Int) raises:
    var ctx = xn_ctx()
    var d_v = _buf(ctx, v, n * c, True)
    ctx.enqueue_function[svd_flip_kernel](
        d_v.unsafe_ptr(), Int64(n), Int64(c),
        grid_dim=_grid(c), block_dim=(BLOCK if c > 1 else 1),
    )
    _down(ctx, d_v, v, n * c)
    ctx.synchronize()
    _ = d_v^
    _ = ctx^


def kpca_alpha_scale_kernel(v: FP, w: FP, res: FP, n_: Int64, c_: Int64, divide_: Int64):
    var n = Int(n_)
    var c = Int(c_)
    var divide = Int(divide_)
    var t = _tid()
    if t < n * c:
        kpca_alpha_scale_item(t, v, w, res, n, c, divide)


def op_kpca_alpha_scale(v: Int, w: Int, res: Int, n: Int, c: Int, divide: Int) raises:
    var ctx = xn_ctx()
    var d_v = _buf(ctx, v, n * c, True)
    var d_w = _buf(ctx, w, c, True)
    var d_res = _buf(ctx, res, n * c, False)
    ctx.enqueue_function[kpca_alpha_scale_kernel](
        d_v.unsafe_ptr(), d_w.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c), Int64(divide),
        grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1),
    )
    _down(ctx, d_res, res, n * c)
    ctx.synchronize()
    _ = d_v^
    _ = d_w^
    _ = d_res^
    _ = ctx^


def nc_std_kernel(x: FP, lab: IP, cent: FP, std: FP, n_: Int64, d_: Int64, n_classes_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var n_classes = Int(n_classes_)
    var t = _tid()
    if t < d:
        nc_std_item(t, x, lab, cent, std, n, d, n_classes)


def op_nc_std(x: Int, lab: Int, cent: Int, std: Int, n: Int, d: Int, n_classes: Int, status: Int = 0) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_s = xn_finite_behind(ctx, d_x, n * d, status)
    var d_lab = _buf_i(ctx, lab, n, True)
    var d_cent = _buf(ctx, cent, n_classes * d, True)
    var d_std = _buf(ctx, std, d, False)
    ctx.enqueue_function[nc_std_kernel](
        d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_cent.unsafe_ptr(), d_std.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes),
        grid_dim=_grid(d), block_dim=(BLOCK if d > 1 else 1),
    )
    _down(ctx, d_std, std, d)
    ctx.synchronize()
    _ = d_s^
    _ = d_x^
    _ = d_lab^
    _ = d_cent^
    _ = d_std^
    _ = ctx^


def nc_shrink_d_kernel(dsc: FP, cent: FP, nk: FP, std: FP, res: FP, devs: FP, n_: Int64, d_: Int64, n_classes_: Int64, do_shrink_: Int64, med_: Float32, shrink_: Float32):
    var n = Int(n_)
    var d = Int(d_)
    var n_classes = Int(n_classes_)
    var do_shrink = Int(do_shrink_)
    var med = med_
    var shrink = shrink_
    var t = _tid()
    if t < n_classes * d:
        nc_shrink_d_item(t, dsc, cent, nk, std, res, devs, n, d, n_classes, do_shrink, med, shrink)


def op_nc_shrink_d(dsc: Int, cent: Int, nk: Int, std: Int, res: Int, devs: Int, n: Int, d: Int, n_classes: Int, do_shrink: Int, med: Float32, shrink: Float32) raises:
    var ctx = xn_ctx()
    var d_dsc = _buf(ctx, dsc, d, True)
    var d_cent = _buf(ctx, cent, n_classes * d, True)
    var d_nk = _buf(ctx, nk, n_classes, True)
    var d_std = _buf(ctx, std, d, True)
    var d_res = _buf(ctx, res, n_classes * d, False)
    var d_devs = _buf(ctx, devs, n_classes * d, False)
    ctx.enqueue_function[nc_shrink_d_kernel](
        d_dsc.unsafe_ptr(), d_cent.unsafe_ptr(), d_nk.unsafe_ptr(), d_std.unsafe_ptr(), d_res.unsafe_ptr(), d_devs.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes), Int64(do_shrink), med, shrink,
        grid_dim=_grid(n_classes * d), block_dim=(BLOCK if n_classes * d > 1 else 1),
    )
    _down(ctx, d_res, res, n_classes * d)
    _down(ctx, d_devs, devs, n_classes * d)
    ctx.synchronize()
    _ = d_dsc^
    _ = d_cent^
    _ = d_nk^
    _ = d_std^
    _ = d_res^
    _ = d_devs^
    _ = ctx^


def nc_shrink_kernel(x: FP, cent: FP, nk: FP, std: FP, res: FP, devs: FP, n_: Int64, d_: Int64, n_classes_: Int64, do_shrink_: Int64, med_: Float32, shrink_: Float32):
    var n = Int(n_)
    var d = Int(d_)
    var n_classes = Int(n_classes_)
    var do_shrink = Int(do_shrink_)
    var med = med_
    var shrink = shrink_
    var t = _tid()
    if t < n_classes * d:
        nc_shrink_item(t, x, cent, nk, std, res, devs, n, d, n_classes, do_shrink, med, shrink)


def op_nc_shrink(x: Int, cent: Int, nk: Int, std: Int, res: Int, devs: Int, n: Int, d: Int, n_classes: Int, do_shrink: Int, med: Float32, shrink: Float32) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_cent = _buf(ctx, cent, n_classes * d, True)
    var d_nk = _buf(ctx, nk, n_classes, True)
    var d_std = _buf(ctx, std, d, True)
    var d_res = _buf(ctx, res, n_classes * d, False)
    var d_devs = _buf(ctx, devs, n_classes * d, False)
    ctx.enqueue_function[nc_shrink_kernel](
        d_x.unsafe_ptr(), d_cent.unsafe_ptr(), d_nk.unsafe_ptr(), d_std.unsafe_ptr(), d_res.unsafe_ptr(), d_devs.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes), Int64(do_shrink), med, shrink,
        grid_dim=_grid(n_classes * d), block_dim=(BLOCK if n_classes * d > 1 else 1),
    )
    _down(ctx, d_res, res, n_classes * d)
    _down(ctx, d_devs, devs, n_classes * d)
    ctx.synchronize()
    _ = d_x^
    _ = d_cent^
    _ = d_nk^
    _ = d_std^
    _ = d_res^
    _ = d_devs^
    _ = ctx^


def nc_decision_kernel(q: FP, cent: FP, std: FP, prior: FP, res: FP, n_: Int64, d_: Int64, n_classes_: Int64,
                       l1_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var n_classes = Int(n_classes_)
    var t = _tid()
    if t < n * n_classes:
        nc_decision_item(t, q, cent, std, prior, res, n, d, n_classes, l1_ != 0)


def op_nc_decision(q: Int, cent: Int, std: Int, prior: Int, res: Int, n: Int, d: Int, n_classes: Int,
                   status: Int = 0) raises:
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, n * d, True)
    var d_s = xn_finite_behind(ctx, d_q, n * d, status)
    var d_cent = _buf(ctx, cent, n_classes * d, True)
    var d_std = _buf(ctx, std, d, True)
    var d_prior = _buf(ctx, prior, n_classes, True)
    var d_res = _buf(ctx, res, n * n_classes, False)
    ctx.enqueue_function[nc_decision_kernel](
        d_q.unsafe_ptr(), d_cent.unsafe_ptr(), d_std.unsafe_ptr(), d_prior.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes),
        Int64(0),
        grid_dim=_grid(n * n_classes), block_dim=(BLOCK if n * n_classes > 1 else 1),
    )
    _down(ctx, d_res, res, n * n_classes)
    ctx.synchronize()
    _ = d_s^
    _ = d_q^
    _ = d_cent^
    _ = d_std^
    _ = d_prior^
    _ = d_res^
    _ = ctx^


def softmax_kernel(x: FP, res: FP, n_: Int64, c_: Int64):
    var n = Int(n_)
    var c = Int(c_)
    var t = _tid()
    if t < n:
        softmax_item(t, x, res, n, c)


def op_softmax(x: Int, res: Int, n: Int, c: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * c, True)
    var d_res = _buf(ctx, res, n * c, False)
    ctx.enqueue_function[softmax_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n * c)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def softmax64_kernel(x: FP, res: FP, n_: Int64, c_: Int64):
    """Lane apple-fast-q-clf: `softmax64_item` (x_neighbors/proba64_nc.mojo)."""
    var n = Int(n_)
    var c = Int(c_)
    var t = _tid()
    if t < n:
        softmax64_item(t, x, res, n, c)


def op_softmax64(x: Int, res: Int, n: Int, c: Int) raises:
    """NC_PROBA64: res holds 2 * n * c float32 words (n x c float64 values)."""
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * c, True)
    var d_res = _buf(ctx, res, 2 * n * c, False)
    ctx.enqueue_function[softmax64_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, 2 * n * c)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def log_softmax_kernel(x: FP, res: FP, n_: Int64, c_: Int64):
    var n = Int(n_)
    var c = Int(c_)
    var t = _tid()
    if t < n:
        log_softmax_item(t, x, res, n, c)


def op_log_softmax(x: Int, res: Int, n: Int, c: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * c, True)
    var d_res = _buf(ctx, res, n * c, False)
    ctx.enqueue_function[log_softmax_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n * c)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def achi2_kernel(x: FP, res: FP, n_: Int64, d_: Int64, steps_: Int64, interval_: Float32):
    var n = Int(n_)
    var d = Int(d_)
    var steps = Int(steps_)
    var interval = interval_
    var t = _tid()
    if t < n * d:
        achi2_item(t, x, res, n, d, steps, interval)


def op_achi2(x: Int, res: Int, n: Int, d: Int, steps: Int, interval: Float32) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_res = _buf(ctx, res, n * d * (2 * steps - 1), False)
    ctx.enqueue_function[achi2_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(d), Int64(steps), interval,
        grid_dim=_grid(n * d), block_dim=(BLOCK if n * d > 1 else 1),
    )
    _down(ctx, d_res, res, n * d * (2 * steps - 1))
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def skew_weights_kernel(z: FP, res: FP, count_: Int64):
    var count = Int(count_)
    var t = _tid()
    if t < count:
        skew_weights_item(t, z, res, count)


def op_skew_weights(z: Int, res: Int, count: Int) raises:
    var ctx = xn_ctx()
    var d_z = _buf(ctx, z, count, True)
    var d_res = _buf(ctx, res, count, False)
    ctx.enqueue_function[skew_weights_kernel](
        d_z.unsafe_ptr(), d_res.unsafe_ptr(), Int64(count),
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_z^
    _ = d_res^
    _ = ctx^


def skew_transform_kernel(lx: FP, w: FP, off: FP, res: FP, n_: Int64, d_: Int64, nc_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var nc = Int(nc_)
    var t = _tid()
    if t < n * nc:
        skew_transform_item(t, lx, w, off, res, n, d, nc)


def op_skew_transform(lx: Int, w: Int, off: Int, res: Int, n: Int, d: Int, nc: Int) raises:
    var ctx = xn_ctx()
    var d_lx = _buf(ctx, lx, n * d, True)
    var d_w = _buf(ctx, w, d * nc, True)
    var d_off = _buf(ctx, off, nc, True)
    var d_res = _buf(ctx, res, n * nc, False)
    ctx.enqueue_function[skew_transform_kernel](
        d_lx.unsafe_ptr(), d_w.unsafe_ptr(), d_off.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(d), Int64(nc),
        grid_dim=_grid(n * nc), block_dim=(BLOCK if n * nc > 1 else 1),
    )
    _down(ctx, d_res, res, n * nc)
    ctx.synchronize()
    _ = d_lx^
    _ = d_w^
    _ = d_off^
    _ = d_res^
    _ = ctx^


def absdiff_sum_k0(a: FP, b: FP, res: FP, part: FP, count_: Int64):
    var count = Int(count_)
    var t = _tid()
    if t < xn_fold_blocks(count):
        absdiff_part_item(t, a, b, res, part, count)


def absdiff_sum_k1(a: FP, b: FP, res: FP, part: FP, count_: Int64):
    var count = Int(count_)
    var t = _tid()
    if t < 1:
        absdiff_fin_item(t, a, b, res, part, count)


def op_absdiff_sum(a: Int, b: Int, res: Int, count: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, count, True)
    var d_b = _buf(ctx, b, count, True)
    var d_res = _buf(ctx, res, 1, False)
    var d_part = _buf(ctx, 0, xn_fold_blocks(count), False)
    ctx.enqueue_function[absdiff_sum_k0](
        d_a.unsafe_ptr(), d_b.unsafe_ptr(), d_res.unsafe_ptr(), d_part.unsafe_ptr(), Int64(count),
        grid_dim=_grid(xn_fold_blocks(count)), block_dim=(BLOCK if xn_fold_blocks(count) > 1 else 1),
    )
    ctx.enqueue_function[absdiff_sum_k1](
        d_a.unsafe_ptr(), d_b.unsafe_ptr(), d_res.unsafe_ptr(), d_part.unsafe_ptr(), Int64(count),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    _down(ctx, d_res, res, 1)
    ctx.synchronize()
    _ = d_a^
    _ = d_b^
    _ = d_res^
    _ = d_part^
    _ = ctx^


def row_normalize_kernel(a: FP, res: FP, n_: Int64, m_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var t = _tid()
    if t < n:
        row_normalize_item(t, a, res, n, m)


def op_row_normalize(a: Int, res: Int, n: Int, m: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * m, True)
    var d_res = _buf(ctx, res, n * m, False)
    ctx.enqueue_function[row_normalize_kernel](
        d_a.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n * m)
    ctx.synchronize()
    _ = d_a^
    _ = d_res^
    _ = ctx^


def lp_clamp_kernel(ld: FP, ystatic: FP, unlabeled: IP, res: FP, n_: Int64, c_: Int64):
    var n = Int(n_)
    var c = Int(c_)
    var t = _tid()
    if t < n:
        lp_clamp_item(t, ld, ystatic, unlabeled, res, n, c)


def op_lp_clamp(ld: Int, ystatic: Int, unlabeled: Int, res: Int, n: Int, c: Int) raises:
    var ctx = xn_ctx()
    var d_ld = _buf(ctx, ld, n * c, True)
    var d_ystatic = _buf(ctx, ystatic, n * c, True)
    var d_unlabeled = _buf_i(ctx, unlabeled, n, True)
    var d_res = _buf(ctx, res, n * c, False)
    ctx.enqueue_function[lp_clamp_kernel](
        d_ld.unsafe_ptr(), d_ystatic.unsafe_ptr(), d_unlabeled.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n * c)
    ctx.synchronize()
    _ = d_ld^
    _ = d_ystatic^
    _ = d_unlabeled^
    _ = d_res^
    _ = ctx^


def ls_clamp_kernel(ld: FP, ystatic: FP, res: FP, count_: Int64, alpha_: Float32):
    var count = Int(count_)
    var alpha = alpha_
    var t = _tid()
    if t < count:
        ls_clamp_item(t, ld, ystatic, res, count, alpha)


def op_ls_clamp(ld: Int, ystatic: Int, res: Int, count: Int, alpha: Float32) raises:
    var ctx = xn_ctx()
    var d_ld = _buf(ctx, ld, count, True)
    var d_ystatic = _buf(ctx, ystatic, count, True)
    var d_res = _buf(ctx, res, count, False)
    ctx.enqueue_function[ls_clamp_kernel](
        d_ld.unsafe_ptr(), d_ystatic.unsafe_ptr(), d_res.unsafe_ptr(), Int64(count), alpha,
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_ld^
    _ = d_ystatic^
    _ = d_res^
    _ = ctx^


# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_neighbors.patch


def knn_impute_kernel(x: FP, fx: FP, best_d: FP, best_i: IP, res: FP, n_: Int64, m_: Int64, d_: Int64, k_: Int64, weights_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var weights = Int(weights_)
    var t = _tid()
    if t < n * d:
        knn_impute_item(t, x, fx, best_d, best_i, res, n, m, d, k, weights)


def op_knn_impute(x: Int, fx: Int, res: Int, n: Int, m: Int, d: Int, k: Int, weights: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_fx = _buf(ctx, fx, m * d, True)
    var d_best_d = _buf(ctx, 0, n * d * k, False)
    var d_best_i = _buf_i(ctx, 0, n * d * k, False)
    var d_res = _buf(ctx, res, n * d, False)
    ctx.enqueue_function[knn_impute_kernel](
        d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_best_d.unsafe_ptr(), d_best_i.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d), Int64(k), Int64(weights),
        grid_dim=_grid(n * d), block_dim=(BLOCK if n * d > 1 else 1),
    )
    _down(ctx, d_res, res, n * d)
    ctx.synchronize()
    _ = d_x^
    _ = d_fx^
    _ = d_best_d^
    _ = d_best_i^
    _ = d_res^
    _ = ctx^


def col_degree_kernel(a: FP, res: FP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n:
        col_degree_item(t, a, res, n)


def op_col_degree(a: Int, res: Int, n: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * n, True)
    var d_res = _buf(ctx, res, n, False)
    ctx.enqueue_function[col_degree_kernel](
        d_a.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n)
    ctx.synchronize()
    _ = d_a^
    _ = d_res^
    _ = ctx^


def ls_laplacian_deg_kernel(a: FP, deg: FP, res: FP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n * n:
        ls_laplacian_deg_item(t, a, deg, res, n)


def op_ls_laplacian_deg(a: Int, deg: Int, res: Int, n: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * n, True)
    var d_deg = _buf(ctx, deg, n, True)
    var d_res = _buf(ctx, res, n * n, False)
    ctx.enqueue_function[ls_laplacian_deg_kernel](
        d_a.unsafe_ptr(), d_deg.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n * n), block_dim=(BLOCK if n * n > 1 else 1),
    )
    _down(ctx, d_res, res, n * n)
    ctx.synchronize()
    _ = d_a^
    _ = d_deg^
    _ = d_res^
    _ = ctx^


def row_all_zero_kernel(a: IP, res: IP, n_: Int64, m_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var t = _tid()
    if t < n:
        row_all_zero_item(t, a, res, n, m)


def op_row_all_zero(a: Int, res: Int, n: Int, m: Int) raises:
    var ctx = xn_ctx()
    var d_res = _buf_i(ctx, res, n, False)
    if a < 0:
        # THE FOLD X WORD (lane vdf-scope-cluster8: AgglomerativeClustering's cosine zero-row test on a fold taken
        # on the device): the slot's float32 words copied device to device (`_buf`), read as the same 32-bit
        # words the host upload of the int32 view would hold.
        var d_f = _buf(ctx, a, n * m, True)
        ctx.enqueue_function[row_all_zero_kernel](
            d_f.unsafe_ptr().unsafe_bitcast[Int32](), d_res.unsafe_ptr(), Int64(n), Int64(m),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
        _down_i(ctx, d_res, res, n)
        ctx.synchronize()
        _ = d_f^
        _ = d_res^
        _ = ctx^
        return
    var d_a = _buf_i(ctx, a, n * m, True)
    ctx.enqueue_function[row_all_zero_kernel](
        d_a.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down_i(ctx, d_res, res, n)
    ctx.synchronize()
    _ = d_a^
    _ = d_res^
    _ = ctx^


def pcs_sketch_kernel(x: FP, hidx: IP, hbit: IP, sk: FP, n_: Int64, d_in_: Int64, nf_: Int64, nc_: Int64, degree_: Int64, gamma_: Float32, coef0_: Float32):
    var n = Int(n_)
    var d_in = Int(d_in_)
    var nf = Int(nf_)
    var nc = Int(nc_)
    var degree = Int(degree_)
    var gamma = gamma_
    var coef0 = coef0_
    var t = _tid()
    if t < n * degree:
        pcs_sketch_item(t, x, hidx, hbit, sk, n, d_in, nf, nc, degree, gamma, coef0)


def pcs_conv_kernel(acc: FP, sk: FP, res: FP, n_: Int64, nc_: Int64, degree_: Int64, p_: Int64):
    var n = Int(n_)
    var nc = Int(nc_)
    var degree = Int(degree_)
    var p = Int(p_)
    var t = _tid()
    if t < n * nc:
        pcs_conv_item(t, acc, sk, res, n, nc, degree, p)


def pcs_copy0_kernel(sk: FP, res: FP, n_: Int64, nc_: Int64, degree_: Int64):
    var n = Int(n_)
    var nc = Int(nc_)
    var degree = Int(degree_)
    var t = _tid()
    if t < n * nc:
        pcs_copy0_item(t, sk, res, n, nc, degree)


def knn_impute_cells_kernel(cells: IP, x: FP, fx: FP, best_d: FP, best_i: IP, res: FP, n_: Int64, m_: Int64, d_: Int64, k_: Int64, weights_: Int64, nc_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var d = Int(d_)
    var k = Int(k_)
    var weights = Int(weights_)
    var nc = Int(nc_)
    var t = _tid()
    if t < nc:
        knn_impute_cell_item(t, cells, x, fx, best_d, best_i, res, n, m, d, k, weights, nc)


def op_knn_impute_cells(cells: Int, x: Int, fx: Int, res: Int, n: Int, m: Int, d: Int, k: Int, weights: Int, nc: Int) raises:
    var ctx = xn_ctx()
    var d_cells = _buf_i(ctx, cells, nc, True)
    var d_x = _buf(ctx, x, n * d, True)
    var d_fx = _buf(ctx, fx, m * d, True)
    var d_best_d = _buf(ctx, 0, n * d * k, False)
    var d_best_i = _buf_i(ctx, 0, n * d * k, False)
    # A present cell keeps x: res starts as a device copy of x (lane vdf-scope-cluster6; was a host copy of x
    # into res and a second upload).
    var d_res = _buf(ctx, 0, n * d, False)
    if n * d > 0:
        ctx.enqueue_copy(dst_buf=d_res, src_buf=d_x)
    ctx.enqueue_function[knn_impute_cells_kernel](
        d_cells.unsafe_ptr(), d_x.unsafe_ptr(), d_fx.unsafe_ptr(), d_best_d.unsafe_ptr(), d_best_i.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m), Int64(d), Int64(k), Int64(weights), Int64(nc),
        grid_dim=_grid(nc), block_dim=(BLOCK if nc > 1 else 1),
    )
    _down(ctx, d_res, res, n * d)
    ctx.synchronize()
    _ = d_cells^
    _ = d_x^
    _ = d_fx^
    _ = d_best_d^
    _ = d_best_i^
    _ = d_res^
    _ = ctx^


def graph_symmetry_k0(a: FP, flags: IP, rf: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n:
        graph_symmetry_row_item(t, a, flags, rf, n)


def graph_symmetry_k1(a: FP, flags: IP, rf: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < 1:
        graph_symmetry_fin_item(t, a, flags, rf, n)


def op_graph_symmetry(a: Int, flags: Int, n: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * n, True)
    var d_flags = _buf_i(ctx, flags, 2, False)
    var d_rf = _buf_i(ctx, 0, 2 * n, False)
    ctx.enqueue_function[graph_symmetry_k0](
        d_a.unsafe_ptr(), d_flags.unsafe_ptr(), d_rf.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    ctx.enqueue_function[graph_symmetry_k1](
        d_a.unsafe_ptr(), d_flags.unsafe_ptr(), d_rf.unsafe_ptr(), Int64(n),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    _down_i(ctx, d_flags, flags, 2)
    ctx.synchronize()
    _ = d_a^
    _ = d_flags^
    _ = d_rf^
    _ = ctx^


def svgp_var_kernel(ksu: FP, cmat: FP, res: FP, n_: Int64, m_: Int64, kdiag_: Float32):
    var n = Int(n_)
    var m = Int(m_)
    var kdiag = kdiag_
    var t = _tid()
    if t < n:
        svgp_var_item(t, ksu, cmat, res, n, m, kdiag)


def op_svgp_var(ksu: Int, cmat: Int, res: Int, n: Int, m: Int, kdiag: Float32) raises:
    var ctx = xn_ctx()
    var d_ksu = _buf(ctx, ksu, n * m, True)
    var d_cmat = _buf(ctx, cmat, m * m, True)
    var d_res = _buf(ctx, res, n, False)
    ctx.enqueue_function[svgp_var_kernel](
        d_ksu.unsafe_ptr(), d_cmat.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m), kdiag,
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down(ctx, d_res, res, n)
    ctx.synchronize()
    _ = d_ksu^
    _ = d_cmat^
    _ = d_res^
    _ = ctx^


def nc_median_k0(x: FP, lab: IP, start: IP, cent: FP, perm: IP, n_: Int64, d_: Int64, n_classes_: Int64, p_: Int64, n_steps_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var n_classes = Int(n_classes_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var t = _tid()
    if t < d * p:
        nc_median_init_item(t, x, lab, start, cent, perm, n, d, n_classes, p, n_steps)


def nc_median_k1(x: FP, lab: IP, start: IP, cent: FP, perm: IP, n_: Int64, d_: Int64, n_classes_: Int64, p_: Int64, n_steps_: Int64, lj_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var n_classes = Int(n_classes_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var lj = Int(lj_)
    var t = _tid()
    if t < d * (p // 2):
        nc_median_step_item(t, lj, x, lab, start, cent, perm, n, d, n_classes, p, n_steps)


def nc_median_k2(x: FP, lab: IP, start: IP, cent: FP, perm: IP, n_: Int64, d_: Int64, n_classes_: Int64, p_: Int64, n_steps_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var n_classes = Int(n_classes_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var t = _tid()
    if t < n_classes * d:
        nc_median_pick_item(t, x, lab, start, cent, perm, n, d, n_classes, p, n_steps)


def op_nc_median(x: Int, lab: Int, start: Int, cent: Int, n: Int, d: Int, n_classes: Int, p: Int, n_steps: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_lab = _buf_i(ctx, lab, n, True)
    var d_start = _buf_i(ctx, start, n_classes + 1, True)
    var d_cent = _buf(ctx, cent, n_classes * d, False)
    var d_perm = _buf_i(ctx, 0, d * p, False)
    ctx.enqueue_function[nc_median_k0](
        d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_start.unsafe_ptr(), d_cent.unsafe_ptr(), d_perm.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes), Int64(p), Int64(n_steps),
        grid_dim=_grid(d * p), block_dim=(BLOCK if d * p > 1 else 1),
    )
    for lj in range(n_steps):
        ctx.enqueue_function[nc_median_k1](
            d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_start.unsafe_ptr(), d_cent.unsafe_ptr(), d_perm.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes), Int64(p), Int64(n_steps), Int64(lj),
            grid_dim=_grid(d * (p // 2)), block_dim=(BLOCK if d * (p // 2) > 1 else 1),
        )
    ctx.enqueue_function[nc_median_k2](
        d_x.unsafe_ptr(), d_lab.unsafe_ptr(), d_start.unsafe_ptr(), d_cent.unsafe_ptr(), d_perm.unsafe_ptr(), Int64(n), Int64(d), Int64(n_classes), Int64(p), Int64(n_steps),
        grid_dim=_grid(n_classes * d), block_dim=(BLOCK if n_classes * d > 1 else 1),
    )
    _down(ctx, d_cent, cent, n_classes * d)
    ctx.synchronize()
    _ = d_x^
    _ = d_lab^
    _ = d_start^
    _ = d_cent^
    _ = d_perm^
    _ = ctx^


def row_argmax_kernel(a: FP, res: IP, n_: Int64, m_: Int64):
    var n = Int(n_)
    var m = Int(m_)
    var t = _tid()
    if t < n:
        row_argmax_item(t, a, res, n, m)


def op_row_argmax(a: Int, res: Int, n: Int, m: Int) raises:
    var ctx = xn_ctx()
    var d_a = _buf(ctx, a, n * m, True)
    var d_res = _buf_i(ctx, res, n, False)
    ctx.enqueue_function[row_argmax_kernel](
        d_a.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(m),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down_i(ctx, d_res, res, n)
    ctx.synchronize()
    _ = d_a^
    _ = d_res^
    _ = ctx^


def nc_med_std_k0(std: FP, res: FP, key: FP, d_: Int64, p_: Int64, n_steps_: Int64):
    var d = Int(d_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var t = _tid()
    if t < p:
        nc_med_std_init_item(t, std, res, key, d, p, n_steps)


def nc_med_std_k1(std: FP, res: FP, key: FP, d_: Int64, p_: Int64, n_steps_: Int64, lj_: Int64):
    var d = Int(d_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var lj = Int(lj_)
    var t = _tid()
    if t < p // 2:
        nc_med_std_step_item(t, lj, std, res, key, d, p, n_steps)


def nc_med_std_k2(std: FP, res: FP, key: FP, d_: Int64, p_: Int64, n_steps_: Int64):
    var d = Int(d_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var t = _tid()
    if t < 1:
        nc_med_std_pick_item(t, std, res, key, d, p, n_steps)


def op_nc_med_std(std: Int, res: Int, d: Int, p: Int, n_steps: Int) raises:
    var ctx = xn_ctx()
    var d_std = _buf(ctx, std, d, True)
    var d_res = _buf(ctx, res, 2, False)
    var d_key = _buf(ctx, 0, p, False)
    ctx.enqueue_function[nc_med_std_k0](
        d_std.unsafe_ptr(), d_res.unsafe_ptr(), d_key.unsafe_ptr(), Int64(d), Int64(p), Int64(n_steps),
        grid_dim=_grid(p), block_dim=(BLOCK if p > 1 else 1),
    )
    for lj in range(n_steps):
        ctx.enqueue_function[nc_med_std_k1](
            d_std.unsafe_ptr(), d_res.unsafe_ptr(), d_key.unsafe_ptr(), Int64(d), Int64(p), Int64(n_steps), Int64(lj),
            grid_dim=_grid(p // 2), block_dim=(BLOCK if p // 2 > 1 else 1),
        )
    ctx.enqueue_function[nc_med_std_k2](
        d_std.unsafe_ptr(), d_res.unsafe_ptr(), d_key.unsafe_ptr(), Int64(d), Int64(p), Int64(n_steps),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    _down(ctx, d_res, res, 2)
    ctx.synchronize()
    _ = d_std^
    _ = d_res^
    _ = d_key^
    _ = ctx^


def pos_compact_k0(w: FP, rows: IP, vals: FP, info: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < xn_fold_blocks(n):
        pos_count_item(t, w, rows, vals, info, part, n)


def pos_compact_k1(w: FP, rows: IP, vals: FP, info: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < 1:
        pos_scan_item(t, w, rows, vals, info, part, n)


def pos_compact_k2(w: FP, rows: IP, vals: FP, info: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < xn_fold_blocks(n):
        pos_emit_item(t, w, rows, vals, info, part, n)


def op_pos_compact(w: Int, rows: Int, vals: Int, info: Int, n: Int) raises:
    var ctx = xn_ctx()
    var d_w = _buf(ctx, w, n, True)
    var d_rows = _buf_i(ctx, rows, n, False)
    var d_vals = _buf(ctx, vals, n, False)
    var d_info = _buf_i(ctx, info, 1, False)
    var d_part = _buf_i(ctx, 0, xn_fold_blocks(n), False)
    ctx.enqueue_function[pos_compact_k0](
        d_w.unsafe_ptr(), d_rows.unsafe_ptr(), d_vals.unsafe_ptr(), d_info.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(xn_fold_blocks(n)), block_dim=(BLOCK if xn_fold_blocks(n) > 1 else 1),
    )
    ctx.enqueue_function[pos_compact_k1](
        d_w.unsafe_ptr(), d_rows.unsafe_ptr(), d_vals.unsafe_ptr(), d_info.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    ctx.enqueue_function[pos_compact_k2](
        d_w.unsafe_ptr(), d_rows.unsafe_ptr(), d_vals.unsafe_ptr(), d_info.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(xn_fold_blocks(n)), block_dim=(BLOCK if xn_fold_blocks(n) > 1 else 1),
    )
    _down_i(ctx, d_rows, rows, n)
    _down(ctx, d_vals, vals, n)
    _down_i(ctx, d_info, info, 1)
    ctx.synchronize()
    _ = d_w^
    _ = d_rows^
    _ = d_vals^
    _ = d_info^
    _ = d_part^
    _ = ctx^


def p2m_mask_value_kernel(x: FP, res: FP, count_: Int64, want_: Float32):
    var count = Int(count_)
    var want = want_
    var t = _tid()
    if t < count:
        p2m_mask_value_item(t, x, res, count, want)


def op_p2m_mask_value(x: Int, res: Int, count: Int, want: Float32) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, count, True)
    var d_res = _buf(ctx, res, count, False)
    ctx.enqueue_function[p2m_mask_value_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(count), want,
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def p2m_zero_cols_kernel(x: FP, flags: IP, res: FP, n_: Int64, d_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var t = _tid()
    if t < n * d:
        p2m_zero_cols_item(t, x, flags, res, n, d)


def op_p2m_zero_cols(x: Int, flags: Int, res: Int, n: Int, d: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_flags = _buf_i(ctx, flags, d, True)
    var d_res = _buf(ctx, res, n * d, False)
    ctx.enqueue_function[p2m_zero_cols_kernel](
        d_x.unsafe_ptr(), d_flags.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(d),
        grid_dim=_grid(n * d), block_dim=(BLOCK if n * d > 1 else 1),
    )
    _down(ctx, d_res, res, n * d)
    ctx.synchronize()
    _ = d_x^
    _ = d_flags^
    _ = d_res^
    _ = ctx^


def p2m_nan_indicator_kernel(src: FP, cur: FP, cols: IP, res: FP, n_: Int64, d_: Int64, c_: Int64, q_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var c = Int(c_)
    var q = Int(q_)
    var t = _tid()
    if t < n * (c + q):
        p2m_nan_indicator_item(t, src, cur, cols, res, n, d, c, q)


def op_p2m_nan_indicator(src: Int, cur: Int, cols: Int, res: Int, n: Int, d: Int, c: Int, q: Int) raises:
    var ctx = xn_ctx()
    var d_src = _buf(ctx, src, n * d, True)
    var d_cur = _buf(ctx, cur, n * c, True)
    var d_cols = _buf_i(ctx, cols, q, True)
    var d_res = _buf(ctx, res, n * (c + q), False)
    ctx.enqueue_function[p2m_nan_indicator_kernel](
        d_src.unsafe_ptr(), d_cur.unsafe_ptr(), d_cols.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(d), Int64(c), Int64(q),
        grid_dim=_grid(n * (c + q)), block_dim=(BLOCK if n * (c + q) > 1 else 1),
    )
    _down(ctx, d_res, res, n * (c + q))
    ctx.synchronize()
    _ = d_src^
    _ = d_cur^
    _ = d_cols^
    _ = d_res^
    _ = ctx^


def p2m_sign_label_kernel(x: FP, res: IP, count_: Int64, mode_: Int64, thr_: Float32):
    var count = Int(count_)
    var mode = Int(mode_)
    var thr = thr_
    var t = _tid()
    if t < count:
        p2m_sign_label_item(t, x, res, count, mode, thr)


def op_p2m_sign_label(x: Int, res: Int, count: Int, mode: Int, thr: Float32) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, count, True)
    var d_res = _buf_i(ctx, res, count, False)
    ctx.enqueue_function[p2m_sign_label_kernel](
        d_x.unsafe_ptr(), d_res.unsafe_ptr(), Int64(count), Int64(mode), thr,
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down_i(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^
    _ = ctx^


def knn_drop_self_kernel(ids: IP, dist: FP, res_ids: IP, res_dist: FP, n_: Int64, k_: Int64):
    var n = Int(n_)
    var k = Int(k_)
    var t = _tid()
    if t < n:
        knn_drop_self_item(t, ids, dist, res_ids, res_dist, n, k)


def op_knn_drop_self(ids: Int, dist: Int, res_ids: Int, res_dist: Int, n: Int, k: Int) raises:
    var ctx = xn_ctx()
    var d_ids = _buf_i(ctx, ids, n * (k + 1), True)
    var d_dist = _buf(ctx, dist, n * (k + 1), True)
    var d_res_ids = _buf_i(ctx, res_ids, n * k, False)
    var d_res_dist = _buf(ctx, res_dist, n * k, False)
    ctx.enqueue_function[knn_drop_self_kernel](
        d_ids.unsafe_ptr(), d_dist.unsafe_ptr(), d_res_ids.unsafe_ptr(), d_res_dist.unsafe_ptr(), Int64(n), Int64(k),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down_i(ctx, d_res_ids, res_ids, n * k)
    _down(ctx, d_res_dist, res_dist, n * k)
    ctx.synchronize()
    _ = d_ids^
    _ = d_dist^
    _ = d_res_ids^
    _ = d_res_dist^
    _ = ctx^


def p2m_relabel_k0(lab: IP, res: IP, info: IP, first: IP, rk: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n:
        p2m_relabel_init_item(t, lab, res, info, first, rk, part, n)


def p2m_relabel_k1(lab: IP, res: IP, info: IP, first: IP, rk: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n:
        p2m_relabel_first_item(t, lab, res, info, first, rk, part, n)


def p2m_relabel_k2(lab: IP, res: IP, info: IP, first: IP, rk: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < xn_fold_blocks(n):
        p2m_relabel_count_item(t, lab, res, info, first, rk, part, n)


def p2m_relabel_k3(lab: IP, res: IP, info: IP, first: IP, rk: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < 1:
        p2m_relabel_scan_item(t, lab, res, info, first, rk, part, n)


def p2m_relabel_k4(lab: IP, res: IP, info: IP, first: IP, rk: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < xn_fold_blocks(n):
        p2m_relabel_emit_item(t, lab, res, info, first, rk, part, n)


def p2m_relabel_k5(lab: IP, res: IP, info: IP, first: IP, rk: IP, part: IP, n_: Int64):
    var n = Int(n_)
    var t = _tid()
    if t < n:
        p2m_relabel_map_item(t, lab, res, info, first, rk, part, n)


def op_p2m_relabel(lab: Int, res: Int, info: Int, n: Int) raises:
    var ctx = xn_ctx()
    var d_lab = _buf_i(ctx, lab, n, True)
    var d_res = _buf_i(ctx, res, n, False)
    var d_info = _buf_i(ctx, info, 2, False)
    var d_first = _buf_i(ctx, 0, n, False)
    var d_rk = _buf_i(ctx, 0, n, False)
    var d_part = _buf_i(ctx, 0, xn_fold_blocks(n), False)
    ctx.enqueue_function[p2m_relabel_k0](
        d_lab.unsafe_ptr(), d_res.unsafe_ptr(), d_info.unsafe_ptr(), d_first.unsafe_ptr(), d_rk.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    ctx.enqueue_function[p2m_relabel_k1](
        d_lab.unsafe_ptr(), d_res.unsafe_ptr(), d_info.unsafe_ptr(), d_first.unsafe_ptr(), d_rk.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    ctx.enqueue_function[p2m_relabel_k2](
        d_lab.unsafe_ptr(), d_res.unsafe_ptr(), d_info.unsafe_ptr(), d_first.unsafe_ptr(), d_rk.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(xn_fold_blocks(n)), block_dim=(BLOCK if xn_fold_blocks(n) > 1 else 1),
    )
    ctx.enqueue_function[p2m_relabel_k3](
        d_lab.unsafe_ptr(), d_res.unsafe_ptr(), d_info.unsafe_ptr(), d_first.unsafe_ptr(), d_rk.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    ctx.enqueue_function[p2m_relabel_k4](
        d_lab.unsafe_ptr(), d_res.unsafe_ptr(), d_info.unsafe_ptr(), d_first.unsafe_ptr(), d_rk.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(xn_fold_blocks(n)), block_dim=(BLOCK if xn_fold_blocks(n) > 1 else 1),
    )
    ctx.enqueue_function[p2m_relabel_k5](
        d_lab.unsafe_ptr(), d_res.unsafe_ptr(), d_info.unsafe_ptr(), d_first.unsafe_ptr(), d_rk.unsafe_ptr(), d_part.unsafe_ptr(), Int64(n),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    _down_i(ctx, d_res, res, n)
    _down_i(ctx, d_info, info, 2)
    ctx.synchronize()
    _ = d_lab^
    _ = d_res^
    _ = d_info^
    _ = d_first^
    _ = d_rk^
    _ = d_part^
    _ = ctx^


def p2m_class_counts_k0(lab: IP, nk: FP, info: IP, cnt: IP, n_: Int64, n_classes_: Int64):
    var n = Int(n_)
    var n_classes = Int(n_classes_)
    var t = _tid()
    if t < n_classes:
        p2m_ccount_zero_item(t, lab, nk, info, cnt, n, n_classes)


def p2m_class_counts_k1(lab: IP, nk: FP, info: IP, cnt: IP, n_: Int64, n_classes_: Int64):
    var n = Int(n_)
    var n_classes = Int(n_classes_)
    var t = _tid()
    if t < n:
        p2m_ccount_add_item(t, lab, nk, info, cnt, n, n_classes)


def p2m_class_counts_k2(lab: IP, nk: FP, info: IP, cnt: IP, n_: Int64, n_classes_: Int64):
    var n = Int(n_)
    var n_classes = Int(n_classes_)
    var t = _tid()
    if t < n_classes:
        p2m_ccount_emit_item(t, lab, nk, info, cnt, n, n_classes)


def op_p2m_class_counts(lab: Int, nk: Int, info: Int, n: Int, n_classes: Int) raises:
    var ctx = xn_ctx()
    var d_lab = _buf_i(ctx, lab, n, True)
    var d_nk = _buf(ctx, nk, n_classes, False)
    var d_info = _buf_i(ctx, info, 1, False)
    var d_cnt = _buf_i(ctx, 0, n_classes, False)
    ctx.enqueue_function[p2m_class_counts_k0](
        d_lab.unsafe_ptr(), d_nk.unsafe_ptr(), d_info.unsafe_ptr(), d_cnt.unsafe_ptr(), Int64(n), Int64(n_classes),
        grid_dim=_grid(n_classes), block_dim=(BLOCK if n_classes > 1 else 1),
    )
    ctx.enqueue_function[p2m_class_counts_k1](
        d_lab.unsafe_ptr(), d_nk.unsafe_ptr(), d_info.unsafe_ptr(), d_cnt.unsafe_ptr(), Int64(n), Int64(n_classes),
        grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
    )
    ctx.enqueue_function[p2m_class_counts_k2](
        d_lab.unsafe_ptr(), d_nk.unsafe_ptr(), d_info.unsafe_ptr(), d_cnt.unsafe_ptr(), Int64(n), Int64(n_classes),
        grid_dim=_grid(n_classes), block_dim=(BLOCK if n_classes > 1 else 1),
    )
    _down(ctx, d_nk, nk, n_classes)
    _down_i(ctx, d_info, info, 1)
    ctx.synchronize()
    _ = d_lab^
    _ = d_nk^
    _ = d_info^
    _ = d_cnt^
    _ = ctx^


def p2m_const_cols_k0(x: FP, flag: IP, n_: Int64, d_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var t = _tid()
    if t < 1:
        p2m_const_init_item(t, x, flag, n, d)


def p2m_const_cols_k1(x: FP, flag: IP, n_: Int64, d_: Int64):
    var n = Int(n_)
    var d = Int(d_)
    var t = _tid()
    if t < n * d:
        p2m_const_cmp_item(t, x, flag, n, d)


def op_p2m_const_cols(x: Int, flag: Int, n: Int, d: Int) raises:
    var ctx = xn_ctx()
    var d_x = _buf(ctx, x, n * d, True)
    var d_flag = _buf_i(ctx, flag, 1, False)
    ctx.enqueue_function[p2m_const_cols_k0](
        d_x.unsafe_ptr(), d_flag.unsafe_ptr(), Int64(n), Int64(d),
        grid_dim=_grid(1), block_dim=(BLOCK if 1 > 1 else 1),
    )
    ctx.enqueue_function[p2m_const_cols_k1](
        d_x.unsafe_ptr(), d_flag.unsafe_ptr(), Int64(n), Int64(d),
        grid_dim=_grid(n * d), block_dim=(BLOCK if n * d > 1 else 1),
    )
    _down_i(ctx, d_flag, flag, 1)
    ctx.synchronize()
    _ = d_x^
    _ = d_flag^
    _ = ctx^


def p2m_lp_labels_kernel(codes: IP, ld: FP, ys: FP, unl: IP, n_: Int64, c_: Int64, skip_: Int64, a_: Float32):
    var n = Int(n_)
    var c = Int(c_)
    var skip = Int(skip_)
    var a = a_
    var t = _tid()
    if t < n * c:
        p2m_lp_labels_item(t, codes, ld, ys, unl, n, c, skip, a)


def op_p2m_lp_labels(codes: Int, ld: Int, ys: Int, unl: Int, n: Int, c: Int, skip: Int, a: Float32) raises:
    var ctx = xn_ctx()
    var d_codes = _buf_i(ctx, codes, n, True)
    var d_ld = _buf(ctx, ld, n * c, False)
    var d_ys = _buf(ctx, ys, n * c, False)
    var d_unl = _buf_i(ctx, unl, n, False)
    ctx.enqueue_function[p2m_lp_labels_kernel](
        d_codes.unsafe_ptr(), d_ld.unsafe_ptr(), d_ys.unsafe_ptr(), d_unl.unsafe_ptr(), Int64(n), Int64(c), Int64(skip), a,
        grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1),
    )
    _down(ctx, d_ld, ld, n * c)
    _down(ctx, d_ys, ys, n * c)
    _down_i(ctx, d_unl, unl, n)
    ctx.synchronize()
    _ = d_codes^
    _ = d_ld^
    _ = d_ys^
    _ = d_unl^
    _ = ctx^


def p2m_fill_kernel(res: FP, count_: Int64, value_: Float32):
    var count = Int(count_)
    var value = value_
    var t = _tid()
    if t < count:
        p2m_fill_item(t, res, count, value)


def op_p2m_fill(res: Int, count: Int, value: Float32) raises:
    var ctx = xn_ctx()
    var d_res = _buf(ctx, res, count, False)
    ctx.enqueue_function[p2m_fill_kernel](
        d_res.unsafe_ptr(), Int64(count), value,
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_res^
    _ = ctx^


def p2m_iota_kernel(res: IP, count_: Int64, step_: Int64):
    var count = Int(count_)
    var step = Int(step_)
    var t = _tid()
    if t < count:
        p2m_iota_item(t, res, count, step)


def op_p2m_iota(res: Int, count: Int, step: Int) raises:
    var ctx = xn_ctx()
    var d_res = _buf_i(ctx, res, count, False)
    ctx.enqueue_function[p2m_iota_kernel](
        d_res.unsafe_ptr(), Int64(count), Int64(step),
        grid_dim=_grid(count), block_dim=(BLOCK if count > 1 else 1),
    )
    _down_i(ctx, d_res, res, count)
    ctx.synchronize()
    _ = d_res^
    _ = ctx^


def p2m_transpose_kernel(src: FP, res: FP, r_: Int64, c_: Int64):
    var r = Int(r_)
    var c = Int(c_)
    var t = _tid()
    if t < r * c:
        p2m_transpose_item(t, src, res, r, c)


def op_p2m_transpose(src: Int, res: Int, r: Int, c: Int) raises:
    var ctx = xn_ctx()
    var d_src = _buf(ctx, src, r * c, True)
    var d_res = _buf(ctx, res, r * c, False)
    ctx.enqueue_function[p2m_transpose_kernel](
        d_src.unsafe_ptr(), d_res.unsafe_ptr(), Int64(r), Int64(c),
        grid_dim=_grid(r * c), block_dim=(BLOCK if r * c > 1 else 1),
    )
    _down(ctx, d_res, res, r * c)
    ctx.synchronize()
    _ = d_src^
    _ = d_res^
    _ = ctx^


def p2m_transpose_i_kernel(src: IP, res: IP, r_: Int64, c_: Int64):
    var r = Int(r_)
    var c = Int(c_)
    var t = _tid()
    if t < r * c:
        p2m_transpose_i_item(t, src, res, r, c)


def op_p2m_transpose_i(src: Int, res: Int, r: Int, c: Int) raises:
    var ctx = xn_ctx()
    var d_src = _buf_i(ctx, src, r * c, True)
    var d_res = _buf_i(ctx, res, r * c, False)
    ctx.enqueue_function[p2m_transpose_i_kernel](
        d_src.unsafe_ptr(), d_res.unsafe_ptr(), Int64(r), Int64(c),
        grid_dim=_grid(r * c), block_dim=(BLOCK if r * c > 1 else 1),
    )
    _down_i(ctx, d_res, res, r * c)
    ctx.synchronize()
    _ = d_src^
    _ = d_res^
    _ = ctx^


def p2m_row_sort_k0(indptr: IP, cols: IP, dists: FP, out_cols: IP, out_d: FP, perm: IP, rowid: IP, nq_: Int64, nnz_: Int64, p_: Int64, n_steps_: Int64):
    var nq = Int(nq_)
    var nnz = Int(nnz_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var t = _tid()
    if t < p:
        p2m_row_sort_init_item(t, indptr, cols, dists, out_cols, out_d, perm, rowid, nq, nnz, p, n_steps)


def p2m_row_sort_k1(indptr: IP, cols: IP, dists: FP, out_cols: IP, out_d: FP, perm: IP, rowid: IP, nq_: Int64, nnz_: Int64, p_: Int64, n_steps_: Int64, lj_: Int64):
    var nq = Int(nq_)
    var nnz = Int(nnz_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var lj = Int(lj_)
    var t = _tid()
    if t < p // 2:
        p2m_row_sort_step_item(t, lj, indptr, cols, dists, out_cols, out_d, perm, rowid, nq, nnz, p, n_steps)


def p2m_row_sort_k2(indptr: IP, cols: IP, dists: FP, out_cols: IP, out_d: FP, perm: IP, rowid: IP, nq_: Int64, nnz_: Int64, p_: Int64, n_steps_: Int64):
    var nq = Int(nq_)
    var nnz = Int(nnz_)
    var p = Int(p_)
    var n_steps = Int(n_steps_)
    var t = _tid()
    if t < nnz:
        p2m_row_sort_emit_item(t, indptr, cols, dists, out_cols, out_d, perm, rowid, nq, nnz, p, n_steps)


def op_p2m_row_sort(indptr: Int, cols: Int, dists: Int, out_cols: Int, out_d: Int, nq: Int, nnz: Int, p: Int, n_steps: Int) raises:
    var ctx = xn_ctx()
    var d_indptr = _buf_i(ctx, indptr, nq + 1, True)
    var d_cols = _buf_i(ctx, cols, nnz, True)
    var d_dists = _buf(ctx, dists, nnz, True)
    var d_out_cols = _buf_i(ctx, out_cols, nnz, False)
    var d_out_d = _buf(ctx, out_d, nnz, False)
    var d_perm = _buf_i(ctx, 0, p, False)
    var d_rowid = _buf_i(ctx, 0, nnz, False)
    ctx.enqueue_function[p2m_row_sort_k0](
        d_indptr.unsafe_ptr(), d_cols.unsafe_ptr(), d_dists.unsafe_ptr(), d_out_cols.unsafe_ptr(), d_out_d.unsafe_ptr(), d_perm.unsafe_ptr(), d_rowid.unsafe_ptr(), Int64(nq), Int64(nnz), Int64(p), Int64(n_steps),
        grid_dim=_grid(p), block_dim=(BLOCK if p > 1 else 1),
    )
    for lj in range(n_steps):
        ctx.enqueue_function[p2m_row_sort_k1](
            d_indptr.unsafe_ptr(), d_cols.unsafe_ptr(), d_dists.unsafe_ptr(), d_out_cols.unsafe_ptr(), d_out_d.unsafe_ptr(), d_perm.unsafe_ptr(), d_rowid.unsafe_ptr(), Int64(nq), Int64(nnz), Int64(p), Int64(n_steps), Int64(lj),
            grid_dim=_grid(p // 2), block_dim=(BLOCK if p // 2 > 1 else 1),
        )
    ctx.enqueue_function[p2m_row_sort_k2](
        d_indptr.unsafe_ptr(), d_cols.unsafe_ptr(), d_dists.unsafe_ptr(), d_out_cols.unsafe_ptr(), d_out_d.unsafe_ptr(), d_perm.unsafe_ptr(), d_rowid.unsafe_ptr(), Int64(nq), Int64(nnz), Int64(p), Int64(n_steps),
        grid_dim=_grid(nnz), block_dim=(BLOCK if nnz > 1 else 1),
    )
    _down_i(ctx, d_out_cols, out_cols, nnz)
    _down(ctx, d_out_d, out_d, nnz)
    ctx.synchronize()
    _ = d_indptr^
    _ = d_cols^
    _ = d_dists^
    _ = d_out_cols^
    _ = d_out_d^
    _ = d_perm^
    _ = d_rowid^
    _ = ctx^


# ---------------------------------------------- NearestCentroid fused queries
# Lane ne3-g-svc-gp-neighbors (row N327 of the native entry-point plan):
# NearestCentroid predict / predict_proba / predict_log_proba as one device
# session each. The launches are the ops the caller ran one by one (sqdist or
# l1dist then knn_select with k = 1; nc_decision then row_argmax, softmax,
# log_softmax or softmax64) with the same kernels, items and dimension words;
# only the nq x C matrix no longer crosses to the host and back, so the codes
# and probabilities are the same bits.
comptime XN_NC_SQDIST = 0
comptime XN_NC_L1DIST = 1
comptime XN_NC_DECISION = 2
#: The metric='manhattan' discriminant then row_argmax (lane oracle-G7b; host_ops.mojo's twin).
comptime XN_NC_DECISION_L1 = 3
comptime XN_NC_SOFTMAX = 0
comptime XN_NC_LOG_SOFTMAX = 1
comptime XN_NC_SOFTMAX64 = 2


def _nc_decision_launch(ctx: DeviceContext, mut d_q: DeviceBuffer[DType.float32],
                        mut d_cent: DeviceBuffer[DType.float32], mut d_std: DeviceBuffer[DType.float32],
                        mut d_prior: DeviceBuffer[DType.float32], mut d_mat: DeviceBuffer[DType.float32],
                        n: Int, d: Int, c: Int, l1: Bool = False) raises:
    ctx.enqueue_function[nc_decision_kernel](
        d_q.unsafe_ptr(), d_cent.unsafe_ptr(), d_std.unsafe_ptr(), d_prior.unsafe_ptr(), d_mat.unsafe_ptr(),
        Int64(n), Int64(d), Int64(c), Int64(1 if l1 else 0),
        grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1),
    )


def op_nc_labels(q: Int, cent: Int, std: Int, prior: Int, codes: Int, n: Int, d: Int, c: Int, mode: Int,
                 status: Int = 0) raises:
    """codes (n int32): the nearest centroid (mode XN_NC_SQDIST /
    XN_NC_L1DIST: the distance matrix then knn_select k = 1, ties to the
    lowest index as before) or the first maximum of the decision matrix
    (XN_NC_DECISION: nc_decision then row_argmax). `std` and `prior` are
    read in XN_NC_DECISION only."""
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, n * d, True)
    var d_s = xn_finite_behind(ctx, d_q, n * d, status)
    var d_cent = _buf(ctx, cent, c * d, True)
    var d_mat = _buf(ctx, 0, n * c, False)
    var d_codes = _buf_i(ctx, 0, n, False)
    var decision = mode == XN_NC_DECISION or mode == XN_NC_DECISION_L1
    var d_std = _buf(ctx, std, d if decision else 0, decision)
    var d_prior = _buf(ctx, prior, c if decision else 0, decision)
    var d_dist = _buf(ctx, 0, 0 if decision else n, False)
    if decision:
        _nc_decision_launch(ctx, d_q, d_cent, d_std, d_prior, d_mat, n, d, c, mode == XN_NC_DECISION_L1)
        if n > 0:
            ctx.enqueue_function[row_argmax_kernel](
                d_mat.unsafe_ptr(), d_codes.unsafe_ptr(), Int64(n), Int64(c),
                grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
            )
    else:
        if mode == XN_NC_SQDIST:
            ctx.enqueue_function[sqdist_kernel](
                d_q.unsafe_ptr(), d_cent.unsafe_ptr(), d_mat.unsafe_ptr(), Int64(n), Int64(c), Int64(d),
                grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1),
            )
        else:
            ctx.enqueue_function[l1dist_kernel](
                d_q.unsafe_ptr(), d_cent.unsafe_ptr(), d_mat.unsafe_ptr(), Int64(n), Int64(c), Int64(d),
                grid_dim=_grid(n * c), block_dim=(BLOCK if n * c > 1 else 1),
            )
        ctx.enqueue_function[knn_select_kernel](
            d_mat.unsafe_ptr(), d_dist.unsafe_ptr(), d_codes.unsafe_ptr(), Int64(n), Int64(c), Int64(1), Int64(0),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
    _down_i(ctx, d_codes, codes, n)
    ctx.synchronize()
    _ = d_s^
    _ = d_q^
    _ = d_cent^
    _ = d_std^
    _ = d_prior^
    _ = d_mat^
    _ = d_dist^
    _ = d_codes^
    _ = ctx^


def op_nc_proba(q: Int, cent: Int, std: Int, prior: Int, res: Int, n: Int, d: Int, c: Int, mode: Int,
                status: Int = 0) raises:
    """res: the softmax (XN_NC_SOFTMAX, n x c float32), the log-softmax
    (XN_NC_LOG_SOFTMAX) or the float64 softmax (XN_NC_SOFTMAX64, 2 n c
    float32 words) of the nc_decision matrix, in one device session."""
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, n * d, True)
    var d_s = xn_finite_behind(ctx, d_q, n * d, status)
    var d_cent = _buf(ctx, cent, c * d, True)
    var d_std = _buf(ctx, std, d, True)
    var d_prior = _buf(ctx, prior, c, True)
    var d_mat = _buf(ctx, 0, n * c, False)
    var words = 2 * n * c if mode == XN_NC_SOFTMAX64 else n * c
    var d_res = _buf(ctx, 0, words, False)
    _nc_decision_launch(ctx, d_q, d_cent, d_std, d_prior, d_mat, n, d, c)
    if mode == XN_NC_SOFTMAX:
        ctx.enqueue_function[softmax_kernel](
            d_mat.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
    elif mode == XN_NC_LOG_SOFTMAX:
        ctx.enqueue_function[log_softmax_kernel](
            d_mat.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
    else:
        ctx.enqueue_function[softmax64_kernel](
            d_mat.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n), Int64(c),
            grid_dim=_grid(n), block_dim=(BLOCK if n > 1 else 1),
        )
    if res < 0 and mode == XN_NC_SOFTMAX64:
        # a hand-off slot (lane w1041): each float64 probability rounded once to float32, on the device
        fold_x_wide_store(ctx, d_res.create_sub_buffer[DType.uint64](0, n * c), res, n * c)
    else:
        _down(ctx, d_res, res, words)
    ctx.synchronize()
    _ = d_s^
    _ = d_q^
    _ = d_cent^
    _ = d_std^
    _ = d_prior^
    _ = d_mat^
    _ = d_res^
    _ = ctx^


# ------------------------------------------- label propagation dense queries
def op_lp_dense_proba(q: Int, xfit: Int, dist: Int, res: Int, codes: Int, nq: Int, n: Int, d: Int, c: Int,
                      kind: Int, gamma: Float32, coef0: Float32, want_codes: Int, status: Int = 0) raises:
    """LabelPropagation / LabelSpreading predict_proba (and predict) with
    kernel='rbf' in one device session (row N324 of the native entry-point
    plan, lane ne3-g-svc-gp-neighbors): `kernel_kernel` (q against X_), the
    `matmul_kernel` product with label_distributions_, `row_normalize_kernel`,
    then with `want_codes` the `row_argmax_kernel` codes of the normalized
    rows. The kernels and words of the ops the caller ran one by one (kernel,
    matmul, row_normalize, row_argmax); the nq x n kernel matrix and the
    product stay on the device, so the result is the same bits."""
    var ctx = xn_ctx()
    var d_q = _buf(ctx, q, nq * d, True)
    var d_s = xn_finite_behind(ctx, d_q, nq * d, status)
    var d_x = _buf(ctx, xfit, n * d, True)
    var d_dist = _buf(ctx, dist, n * c, True)
    var d_k = _buf(ctx, 0, nq * n, False)
    var d_p = _buf(ctx, 0, nq * c, False)
    var d_res = _buf(ctx, 0, nq * c, False)
    var d_codes = _buf_i(ctx, 0, nq if want_codes != 0 else 0, False)
    ctx.enqueue_function[kernel_kernel](
        d_q.unsafe_ptr(), d_x.unsafe_ptr(), d_k.unsafe_ptr(), Int64(nq), Int64(n), Int64(d), Int64(kind), gamma, coef0,
        Int64(0),
        grid_dim=_grid(nq * n), block_dim=(BLOCK if nq * n > 1 else 1),
    )
    ctx.enqueue_function[matmul_kernel](
        d_k.unsafe_ptr(), d_dist.unsafe_ptr(), d_p.unsafe_ptr(), Int64(nq), Int64(n), Int64(c),
        grid_dim=_grid(nq * c), block_dim=(BLOCK if nq * c > 1 else 1),
    )
    ctx.enqueue_function[row_normalize_kernel](
        d_p.unsafe_ptr(), d_res.unsafe_ptr(), Int64(nq), Int64(c),
        grid_dim=_grid(nq), block_dim=(BLOCK if nq > 1 else 1),
    )
    if want_codes != 0:
        if nq > 0:
            ctx.enqueue_function[row_argmax_kernel](
                d_res.unsafe_ptr(), d_codes.unsafe_ptr(), Int64(nq), Int64(c),
                grid_dim=_grid(nq), block_dim=(BLOCK if nq > 1 else 1),
            )
            _down_i(ctx, d_codes, codes, nq)
    else:
        _down(ctx, d_res, res, nq * c)
    ctx.synchronize()
    _ = d_s^
    _ = d_q^
    _ = d_x^
    _ = d_dist^
    _ = d_k^
    _ = d_p^
    _ = d_res^
    _ = d_codes^
    _ = ctx^
