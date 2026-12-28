# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU binding's resident half of randomized PCA (x_decomp/pca_randomized.mojo):
each method is the typed body of the resident entry the Python kit called
(`x_decomp_dev_*`), with that entry's build flags: the pooled orth when
DECOMP_FAST_ORTH_WS is compiled in (`s_flags` bit 2), the resident small SVD
when IDN_SVD_RESIDENT is (`x_decomp_dev_svd` registered)."""
from x_decomp.cells import F32Ptr
from x_decomp.pca_randomized import RDev
from x_decomp.resident import (
    IDN_SVD_RESIDENT,
    dev_absmax_run,
    dev_colsum_run,
    dev_download_run,
    dev_ew_run,
    dev_gemm_run,
    dev_move_run,
    dev_orth_run,
    dev_rand_run,
    dev_rowsum_run,
    dev_svd_run,
    dev_upload_finite_run,
    dev_upload_run,
    pool_alloc,
    pool_buffer,
    pool_free,
)
from x_decomp.device import orth_diag_work_floats, orth_work_floats as device_orth_work_floats, xd_ctx
from x_decomp.lu_rect import lur_l_on_device
from x_decomp.orth_step_cells import OrthStep
from x_decomp.orth_step_device import dev_orth_step_run
from x_decomp.s_linalg_fast import DECOMP_FAST_ORTH_WS
from x_decomp.select_dev import dev_order_f_run, dev_order_small_run, dev_reduce_run
from x_decomp.member_store import xd_store_words
from x_decomp.csr_device import (
    dev_csr_cov_run, dev_csr_mm_run, dev_csr_segment_css_run, dev_csr_segment_sums_run, dev_csr_transpose_run,
)
from x_decomp.pca import eig_and_truncate


struct DevRDev(RDev):
    @staticmethod
    def alloc(n: Int) raises -> Int:
        return pool_alloc(n)

    @staticmethod
    def free(id: Int) raises:
        pool_free(id)

    @staticmethod
    def upload(id: Int, src: F32Ptr, n: Int) raises:
        _ = dev_upload_run(id, src, n)

    @staticmethod
    def copy(src: Int, dst: Int, n: Int) raises:
        if n <= 0:
            return
        var ctx = xd_ctx()
        var source = pool_buffer(src, n)
        var target = pool_buffer(dst, n)
        ctx.enqueue_copy(dst_buf=target.create_sub_buffer[DType.float32](0, n),
                         src_buf=source.create_sub_buffer[DType.float32](0, n))
        ctx.synchronize()
        _ = source^
        _ = target^

    @staticmethod
    def upload_finite(id: Int, src: F32Ptr, n: Int) raises -> Int:
        # RSVD_FAST_DEVSCAN (restored 2026-11-09): the ONE upload-finite body
        return dev_upload_finite_run(id, src, n)

    @staticmethod
    def download(id: Int, dst: F32Ptr, n: Int) raises:
        _ = dev_download_run(id, dst, n)

    @staticmethod
    def ew(
        a: Int, b: Int, c: Int, dst: Int, op: Int, count: Int, d: Int, lb: Int, bm: Int, lc: Int, cm: Int,
        s: Float64,
    ) raises:
        _ = dev_ew_run(a, b, c, dst, op, count, d, lb, bm, lc, cm, s)

    @staticmethod
    def gemm(a: Int, b: Int, c: Int, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises:
        _ = dev_gemm_run(a, b, c, m, k, n, ta, tb)

    @staticmethod
    def colsum(a: Int, dst: Int, n: Int, d: Int) raises:
        _ = dev_colsum_run(a, dst, n, d)

    @staticmethod
    def rowsum(a: Int, dst: Int, n: Int, d: Int) raises:
        _ = dev_rowsum_run(a, dst, n, d)

    @staticmethod
    def move(
        src: Int, idx: Int, dst: Int, op: Int, count: Int, a1: Int, a2: Int, a3: Int, ist: Int, ioff: Int,
        nsrc: Int, ndst: Int, nidx: Int,
    ) raises:
        _ = dev_move_run(src, idx, dst, op, count, a1, a2, a3, ist, ioff, nsrc, ndst, nidx)

    @staticmethod
    def rand(dst: Int, count: Int, seed: Int, stream: Int, kind: Int) raises:
        _ = dev_rand_run(dst, count, seed, stream, kind)

    @staticmethod
    def orth_work_floats(m: Int, l: Int) -> Int:
        comptime if DECOMP_FAST_ORTH_WS:
            return orth_diag_work_floats(m, l)
        else:
            return device_orth_work_floats(m, l)

    @staticmethod
    def orth(a: Int, dst: Int, m: Int, l: Int, work: Int) raises:
        comptime if DECOMP_FAST_ORTH_WS:
            from x_decomp.s_linalg_fast_fast import dev_orth_ws_run
            _ = dev_orth_ws_run(a, dst, m, l, work)
        else:
            _ = dev_orth_run(a, dst, m, l, work)

    @staticmethod
    def orth_step(v: Int, basis: Int, state: Int, held: Int, scratch: Int, state_words: Int, step: OrthStep) raises:
        dev_orth_step_run(v, basis, state, held, scratch, state_words, step)

    @staticmethod
    def lu_l(a: Int, dst: Int, m: Int, l: Int) raises:
        var source = pool_buffer(a, m * l)
        var target = pool_buffer(dst, m * l)
        lur_l_on_device(xd_ctx(), source, target, m, l)
        _ = source^
        _ = target^

    @staticmethod
    def absmax(a: Int, dst: Int, n: Int, d: Int, by_col: Bool) raises:
        _ = dev_absmax_run(a, dst, n, d, by_col)

    @staticmethod
    def has_svd() -> Bool:
        return IDN_SVD_RESIDENT

    @staticmethod
    def svd(a: Int, s: F32Ptr, v: F32Ptr, m: Int, n: Int) raises:
        _ = dev_svd_run(a, s, v, m, n)

    @staticmethod
    def reduce(a: Int, dst: Int, count: Int, op: Int) raises:
        _ = dev_reduce_run(a, dst, count, op)

    @staticmethod
    def order_f(a: Int, skip: Int, dst: Int, cnt: Int, n: Int, neg: Int, has: Int) raises:
        _ = dev_order_f_run(a, skip, dst, cnt, n, neg, has)

    @staticmethod
    def order_small(a: Int, dst: Int, n: Int) raises:
        _ = dev_order_small_run(a, dst, n)

    @staticmethod
    def held_words(id: Int) raises -> Int:
        return xd_store_words(id)

    # The sparse (CSR) entries (lane sc-sparse-pca-1): x_decomp/csr_device.mojo, enqueued, no sync.
    @staticmethod
    def csr_mm(ptr: Int, idx: Int, val: Int, q: Int, dst: Int, rows: Int, inner: Int, l: Int, nnz: Int) raises:
        dev_csr_mm_run(ptr, idx, val, q, dst, rows, inner, l, nnz)

    @staticmethod
    def csr_transpose(ptr: Int, idx: Int, val: Int, tptr: Int, trow: Int, tval: Int, rows: Int, cols: Int,
                      nnz: Int) raises:
        dev_csr_transpose_run(ptr, idx, val, tptr, trow, tval, rows, cols, nnz)

    @staticmethod
    def csr_segment_sums(ptr: Int, val: Int, dst: Int, segments: Int, nnz: Int) raises:
        dev_csr_segment_sums_run(ptr, val, dst, segments, nnz)

    @staticmethod
    def csr_segment_css(ptr: Int, val: Int, mean: Int, dst: Int, segments: Int, rows: Int, nnz: Int) raises:
        dev_csr_segment_css_run(ptr, val, mean, dst, segments, rows, nnz)

    @staticmethod
    def csr_cov(cptr: Int, crow: Int, cval: Int, ptr: Int, idx: Int, val: Int, mean: Int, dst: Int, rows: Int,
                cols: Int, nnz: Int, inv: Float32) raises:
        dev_csr_cov_run(cptr, crow, cval, ptr, idx, val, mean, dst, rows, cols, nnz, inv)

    @staticmethod
    def cov_eig_into(cov: Int, cols: Int, components: Int, scale: Int, components_out: F32Ptr,
                     explained_out: F32Ptr, ratio_out: F32Ptr, singular_out: F32Ptr) raises -> Float64:
        # THE dense covariance solver's body (decomposition/impl/linalg/detail/pca.mojo `eig_and_truncate`, the
        # Jacobi with its range scale, the sign flip, the truncation), on the family context that wrote `cov`
        # (in order: the covariance kernels finish first); the arrays published as `pca_fit_cov_device_x`
        # publishes them (one Float32 conversion each).
        var ctx = xd_ctx()
        var pooled = pool_buffer(cov, cols * cols)
        # exactly cols x cols words (a pool buffer's size class is larger; the solver copies its whole buffer)
        var buffer = pooled.create_sub_buffer[DType.float32](0, cols * cols)
        var result = eig_and_truncate(ctx, buffer, cols, components, scale)
        _ = pooled^
        for i in range(components * cols):  # driver-loop: over the fitted components' host words (the publish)
            components_out.unsafe_store(i, Float32(result.components[i]))
        for i in range(components):  # driver-loop: over the fitted components (the publish)
            explained_out.unsafe_store(i, Float32(result.explained_var[i]))
            ratio_out.unsafe_store(i, Float32(result.explained_var_ratio[i]))
            singular_out.unsafe_store(i, Float32(result.singular_vals[i]))
        _ = buffer^
        return result.noise_var
