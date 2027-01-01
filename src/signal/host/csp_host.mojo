# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CSP and SPoC on the host column (lane new-csp, 2026-12-06): `CspHost`, signal/csp.mojo's `CspColumn` over one
host float32 arena, every operation the units the device launches (signal/device/csp_device.mojo), run across the
host cores (`host_parallelize`, CSP_HOST_CHUNK units a task), calling the same bodies, so every word is the device's.
The dense solvers are the existing host twins of the device ones: cholesky/host/chol_oracle.mojo:347
`chol_host_factor_lower`, :488 `chol_host_trsm_lower`, :505 `chol_host_trsm_upper`, and x_decomp/eigh_ops_host.mojo:58
`eigh_op_dense_host`. X and the class codes are read in place from the caller's words (no copy). No accelerator
import. No module state."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import HOST_MIN_TASK_WORK
from core.native_unit_os_threads_run import native_unit_cores
from core.abi.abi_core import MemberMatrix
from x_prep.common import FP
from x_prep.prims import mul, sub
from cholesky.host.chol_oracle import chol_host_factor_lower
from cholesky.host.trsm_host import trsm_host, TrsmPtr
from x_decomp.eigh_ops_host import eigh_op_dense_host
from signal.csp import (
    CspColumn, CspRequest, CspFitted, CspTold, CspTransform, CspCodes, csp_fit_on, csp_transform_on, csp_covariances_on,
    csp_row_mean, csp_pooled_mean, csp_corr_entry,
    csp_gram_cell, csp_fourth_cell, csp_shrink_info, csp_cv_best, csp_pham_pair, csp_pham_col, csp_pham_row,
    csp_pham_v, csp_pham_decr, csp_mutual_info, csp_power_cell, csp_project_cell, csp_col_mean_std, csp_feature,
    csp_range_cell, csp_fold_cell, csp_matmul_cell, csp_combine_cell, csp_copy_cell, csp_scale_cell,
    csp_shrink_apply_cell, csp_cv_train_cell, csp_trace_norm_matrix, csp_col_dot_cell, csp_gather_cell,
    csp_col_rscale_cell, csp_least_cell, csp_damp_cell, csp_factor_pivot, csp_factor_below, csp_mahalanobis_cell,
    csp_gram64_cell, csp_fold64_cell, csp_rank64_serial, csp_basis_cell, csp_basis_project_cell, csp_class_mean_cell,
    CSP_PHAM_EPS, CSP_PHAM_SWEEPS,
)
from signal.design_words import DW
from signal.csp import csp_ged64_serial, csp_ged64_words  # lane w50-core: the float64 two-class decomposition

#: units per host task
comptime CSP_HOST_CHUNK = 256


@always_inline
def _tasks(units: Int) -> Int:
    return max((units + CSP_HOST_CHUNK - 1) // CSP_HOST_CHUNK, 0)


struct CspHost(CspColumn):
    """One host run: the arena, the caller's X (n x c x t float32) and class codes (int32; 0: none, then a one-word
    stand-in that no operation reads)."""
    var arena: List[Float32]
    var x: Int
    var codes: Int
    var no_codes: List[Int32]
    #: X's centred copy (`center`; empty until asked): `x` then points at it
    var centred: List[Float32]
    #: `copy2d`'s stage, kept for the run and grown to the largest copy (care-signal: was a list per copy)
    var stage: List[Float32]

    def __init__(out self, x: Int, codes: Int):
        self.arena = List[Float32]()
        self.x = x
        self.codes = codes
        self.no_codes = List[Int32](length=1, fill=Int32(-1))
        self.centred = List[Float32]()
        self.stage = List[Float32]()

    @always_inline
    def _f(self) -> FP:
        return FP(unsafe_from_address=Int(self.arena.unsafe_ptr()))

    @always_inline
    def _xp(self) -> FP:
        return FP(unsafe_from_address=self.x)

    @always_inline
    def _codes(self) -> CspCodes:
        if self.codes != 0:
            return CspCodes(unsafe_from_address=self.codes)
        return CspCodes(unsafe_from_address=Int(self.no_codes.unsafe_ptr()))

    def begin(mut self, words: Int) raises:
        self.arena = List[Float32](length=max(words, 1), fill=Float32(0))

    def put(mut self, dst: Int, values: List[Float32]) raises:
        if len(values) > 0:
            unsafe_memcpy(dest=self._f().unsafe_offset(dst), src=values.unsafe_ptr(), count=len(values))

    def load(mut self, dst: Int, addr: Int, count: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=self._f().unsafe_offset(dst), src=FP(unsafe_from_address=addr), count=count)

    def fetch(mut self, src: Int, count: Int) raises -> List[Float32]:
        var out = List[Float32](length=max(count, 0), fill=Float32(0))
        if count > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(), src=self._f().unsafe_offset(src), count=count)
        return out^

    def keep_x(mut self, words: Int, dst: Int) raises:
        if words > 0:
            unsafe_memcpy(dest=self._f().unsafe_offset(dst), src=self._xp(), count=words)

    def rows_view(mut self, at: Int, rows: Int, cols: Int) raises -> MemberMatrix:
        return MemberMatrix(Int(self.arena.unsafe_ptr()) + 4 * at, rows, cols)

    def class_mean(mut self, n: Int, c: Int, t: Int, kk: Int, counts: Int, dst: Int) raises:
        var f = self._f()
        var x = self._xp()
        var codes = self._codes()
        var cells = kk * c * t

        def task(q: Int) {imm f, imm x, imm codes, imm n, imm c, imm t, imm counts, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_class_mean_cell(x, codes, f, w, n, c, t, counts)

        host_parallelize(task, _tasks(cells), 2 * n * c * t)

    def gram(mut self, n: Int, c: Int, t: Int, src: Int, dst: Int) raises:
        var f = self._f()
        var x = self._xp() if src < 0 else f.unsafe_offset(src)
        var units = n * c * c

        def task(k: Int) {imm f, imm x, imm c, imm t, imm dst, imm units}:
            for u in range(k * CSP_HOST_CHUNK, min((k + 1) * CSP_HOST_CHUNK, units)):  # the task's (epoch, i, j)
                var e = u // (c * c)
                var ij = u - e * c * c
                var i = ij // c
                f[unsafe_offset=dst + u] = csp_gram_cell(x, e, i, ij - i * c, c, t)

        host_parallelize(task, _tasks(units), 2 * units * t)

    def fourth(mut self, n: Int, c: Int, t: Int, src: Int, dst: Int) raises:
        var f = self._f()
        var x = self._xp() if src < 0 else f.unsafe_offset(src)
        var units = n * t

        def task(k: Int) {imm f, imm x, imm c, imm t, imm dst, imm units}:
            for u in range(k * CSP_HOST_CHUNK, min((k + 1) * CSP_HOST_CHUNK, units)):  # the task's (epoch, time)
                var e = u // t
                f[unsafe_offset=dst + u] = csp_fourth_cell(x, e, u - e * t, c, t)

        host_parallelize(task, _tasks(units), 2 * units * c)

    def range_gram(mut self, units: Int, folds: Int, c: Int, t: Int, by_class: Bool, kk: Int, counts: Int,
                   src: Int, dst: Int) raises:
        var f = self._f()
        var x = self._xp() if src < 0 else f.unsafe_offset(src)
        var codes = self._codes()
        var cells = units * folds * c * c

        def task(k: Int) {imm f, imm x, imm codes, imm folds, imm c, imm t, imm by_class, imm counts, imm dst,
                          imm cells}:
            for w in range(k * CSP_HOST_CHUNK, min((k + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_range_cell(x, f, codes, w, folds, c, t, by_class, counts)

        host_parallelize(task, _tasks(cells), 2 * cells * t)
        _ = kk

    def rank64(mut self, n: Int, c: Int, t: Int, one_group: Bool) raises -> List[Int]:
        # every epoch's float64 Gram (one unit per (epoch, i, j)), the groups' sums, one pivoted count per group
        var x = self._xp()
        var cc = c * c
        var cells = n * cc
        var g = List[UInt64](length=max(cells, 1), fill=0)
        var gp = DW(unsafe_from_address=Int(g.unsafe_ptr()))

        def gram_task(k: Int) {imm x, imm gp, imm c, imm t, imm cc, imm cells}:
            for u in range(k * CSP_HOST_CHUNK, min((k + 1) * CSP_HOST_CHUNK, cells)):  # the task's (epoch, i, j)
                var e = u // cc
                var ij = u - e * cc
                var i = ij // c
                gp[unsafe_offset=u] = csp_gram64_cell(x, e, i, ij - i * c, c, t)

        host_parallelize(gram_task, _tasks(cells), 8 * cells * t)
        var groups = 1 if one_group else n
        var a = List[UInt64](length=max(groups * cc, 1), fill=0)
        var ap = DW(unsafe_from_address=Int(a.unsafe_ptr()))
        if one_group:

            def fold_task(k: Int) {imm gp, imm ap, imm n, imm cc}:
                for w in range(k * CSP_HOST_CHUNK, min((k + 1) * CSP_HOST_CHUNK, cc)):  # the task's words
                    ap[unsafe_offset=w] = csp_fold64_cell(gp, w, n, cc)

            host_parallelize(fold_task, _tasks(cc), 8 * n * cc)
        else:
            unsafe_memcpy(dest=a.unsafe_ptr(), src=g.unsafe_ptr(), count=cells)
        var used = List[Int32](length=max(groups * c, 1), fill=Int32(0))
        var up = used.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ranks = List[Int](length=groups, fill=0)
        var rp = ranks.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def rank_task(u: Int) {imm ap, imm up, imm rp, imm c, imm cc}:
            rp[unsafe_offset=u] = csp_rank64_serial(ap.unsafe_offset(u * cc), up.unsafe_offset(u * c), c)

        host_parallelize(rank_task, groups, 32 * groups * cc * c)
        _ = len(g)
        _ = len(a)
        _ = len(used)
        return ranks^

    def ged64(mut self, n: Int, c: Int, t: Int, epoch_mode: Bool, norm_trace: Bool, ew: Int, vpp: Int, pat: Int
              ) raises -> Int:
        # lane w50-core: every epoch's float64 Gram across the cores (as `rank64`), then the one serial decomposition
        var x = self._xp()
        var cc = c * c
        var cells = n * cc
        var g = List[UInt64](length=max(cells, 1), fill=0)
        var gp = DW(unsafe_from_address=Int(g.unsafe_ptr()))

        def gram_task(k: Int) {imm x, imm gp, imm c, imm t, imm cc, imm cells}:
            for u in range(k * CSP_HOST_CHUNK, min((k + 1) * CSP_HOST_CHUNK, cells)):  # the task's (epoch, i, j)
                var e = u // cc
                var ij = u - e * cc
                var i = ij // c
                gp[unsafe_offset=u] = csp_gram64_cell(x, e, i, ij - i * c, c, t)

        host_parallelize(gram_task, _tasks(cells), 8 * cells * t)
        var work = List[UInt64](length=csp_ged64_words(c), fill=0)
        var answer = csp_ged64_serial(gp, self._codes(), DW(unsafe_from_address=Int(work.unsafe_ptr())), self._f(), n,
                                      c, t, epoch_mode, norm_trace, ew, vpp, pat)
        _ = len(g)  # read through gp above
        _ = len(work)
        return answer

    def basis(mut self, units: Int, c: Int, d: Int, v: Int, rk: Int, dst: Int) raises:
        var f = self._f()
        var cells = units * c * d

        def task(q: Int) {imm f, imm c, imm d, imm v, imm rk, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_basis_cell(f, w, c, d, v, rk)

        host_parallelize(task, _tasks(cells), 2 * cells)  # (was times `v`, a place in the arena, not a size)

    def project_basis(mut self, n: Int, c: Int, t: Int, d: Int, bas: Int, by_code: Bool, dst: Int) raises:
        var f = self._f()
        var x = self._xp()
        var codes = self._codes()
        var cells = n * d * t

        def task(q: Int) {imm f, imm x, imm codes, imm c, imm t, imm d, imm bas, imm by_code, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_basis_project_cell(x, codes, f, w, c, t, d, bas, by_code)

        host_parallelize(task, _tasks(cells), 2 * cells * c)

    def fold(mut self, src: Int, per: Int, count: Int, groups: Int, by_code: Bool, weights: Int, div_at: Int,
             div_mul: Float32, dst: Int) raises:
        var f = self._f()
        var codes = self._codes()
        var cells = groups * per

        def task(k: Int) {imm f, imm codes, imm src, imm per, imm count, imm by_code, imm weights, imm div_at,
                          imm div_mul, imm dst, imm cells}:
            for w in range(k * CSP_HOST_CHUNK, min((k + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_fold_cell(f, codes, w, src, per, count, by_code, weights, div_at, div_mul)

        host_parallelize(task, _tasks(cells), 2 * cells * count)

    def matmul(mut self, batch: Int, m: Int, n: Int, k: Int, a: Int, a_bs: Int, a_rs: Int, a_cs: Int, b: Int,
               b_bs: Int, b_rs: Int, b_cs: Int, dst: Int, d_bs: Int) raises:
        # an operand may be the destination's own words (none of the driver's are): the staging is not needed
        var f = self._f()
        var cells = batch * m * n

        def task(q: Int) {imm f, imm m, imm n, imm k, imm a, imm a_bs, imm a_rs, imm a_cs, imm b, imm b_bs, imm b_rs,
                          imm b_cs, imm dst, imm d_bs, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's output words
                csp_matmul_cell(f, w, m, n, k, a, a_bs, a_rs, a_cs, b, b_bs, b_rs, b_cs, dst, d_bs)

        host_parallelize(task, _tasks(cells), 2 * cells * k)

    def combine(mut self, words: Int, a: Int, alpha: Float32, b: Int, beta: Float32, dst: Int) raises:
        var f = self._f()

        def task(q: Int) {imm f, imm words, imm a, imm alpha, imm b, imm beta, imm dst}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, words)):  # the task's words
                f[unsafe_offset=dst + w] = csp_combine_cell(f, w, a, alpha, b, beta)

        host_parallelize(task, _tasks(words), 4 * words)

    def multiply(mut self, words: Int, a: Int, b: Int, dst: Int) raises:
        var f = self._f()

        def task(q: Int) {imm f, imm words, imm a, imm b, imm dst}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, words)):  # the task's words
                f[unsafe_offset=dst + w] = mul(f[unsafe_offset=a + w], f[unsafe_offset=b + w])

        host_parallelize(task, _tasks(words), 2 * words)

    def at_least(mut self, words: Int, a: Int, low: Float32, dst: Int) raises:
        var f = self._f()

        def task(q: Int) {imm f, imm words, imm a, imm low, imm dst}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, words)):  # the task's words
                f[unsafe_offset=dst + w] = csp_least_cell(f, w, a, low)

        host_parallelize(task, _tasks(words), 2 * words)

    def copy2d(mut self, batch: Int, rows: Int, cols: Int, src: Int, s_bs: Int, s_rs: Int, s_cs: Int, dst: Int
               ) raises:
        # read into a stage, then written: a transposed copy may overlap its source
        var f = self._f()
        var cells = batch * rows * cols
        if len(self.stage) < cells:
            self.stage = List[Float32](length=cells, fill=Float32(0))
        var sp = FP(unsafe_from_address=Int(self.stage.unsafe_ptr()))

        def task(q: Int) {imm f, imm sp, imm rows, imm cols, imm src, imm s_bs, imm s_rs, imm s_cs, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                sp[unsafe_offset=w] = csp_copy_cell(f, w, rows, cols, src, s_bs, s_rs, s_cs)

        host_parallelize(task, _tasks(cells), 8 * cells)
        if cells > 0:
            unsafe_memcpy(dest=f.unsafe_offset(dst), src=sp, count=cells)

    def gather_rows(mut self, rows: Int, cols: Int, src: Int, perm: Int, dst: Int) raises:
        var f = self._f()
        var cells = rows * cols

        def task(q: Int) {imm f, imm cols, imm src, imm perm, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_gather_cell(f, w, cols, src, perm)

        host_parallelize(task, _tasks(cells), 8 * cells)

    def scale_rows(mut self, count: Int, per: Int, src: Int, div_at: Int, period: Int, div_mul: Float32, dst: Int
                   ) raises:
        var f = self._f()
        var cells = count * per

        def task(q: Int) {imm f, imm per, imm src, imm div_at, imm period, imm div_mul, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_scale_cell(f, w, per, src, div_at, period, div_mul)

        host_parallelize(task, _tasks(cells), 8 * cells)

    def cv_train(mut self, units: Int, folds: Int, per: Int, total: Int, held: Int, dst: Int) raises:
        var f = self._f()
        var cells = units * folds * per

        def task(q: Int) {imm f, imm folds, imm per, imm total, imm held, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_cv_train_cell(f, w, folds, per, total, held)

        host_parallelize(task, _tasks(cells), 8 * cells)

    def trace_norm(mut self, count: Int, d: Int, m: Int) raises:
        var f = self._f()

        def task(u: Int) {imm f, imm d, imm m}:
            csp_trace_norm_matrix(f, m + u * d * d, d)

        host_parallelize(task, count, 2 * count * d * d)

    def shrink(mut self, count: Int, d: Int, rk: Int, reg: Int, m: Int, lam: Int, beta: Int, nsamp: Int, info: Int
               ) raises:
        var f = self._f()

        def lam_task(u: Int) {imm f, imm d, imm rk, imm reg, imm m, imm lam, imm beta, imm nsamp, imm info}:
            csp_shrink_info(f, m + u * d * d, d, Int(f[unsafe_offset=rk + u]), reg, f[unsafe_offset=lam + u], f[unsafe_offset=beta + u], f[unsafe_offset=nsamp + u],
                            info + 4 * u)

        host_parallelize(lam_task, count, 4 * count * d * d)
        var cells = count * d * d

        def apply_task(q: Int) {imm f, imm d, imm m, imm rk, imm info, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                csp_shrink_apply_cell(f, w, d, m, rk, info)

        host_parallelize(apply_task, _tasks(cells), 8 * cells)

    def cv_scores(mut self, units: Int, folds: Int, d: Int, e: Int, dt: Int, grid: Int, rk: Int, lam: Int) raises:
        var f = self._f()

        def task(u: Int) {imm f, imm folds, imm d, imm e, imm dt, imm grid, imm rk, imm lam}:
            f[unsafe_offset=lam + u] = csp_cv_best(f, e, dt, d, folds, grid, u, rk)

        host_parallelize(task, units, 256 * units * folds * d)

    def col_dot(mut self, batch: Int, rows: Int, cols: Int, a: Int, a_bs: Int, b: Int, b_bs: Int, dst: Int) raises:
        var f = self._f()
        var cells = batch * cols

        def task(q: Int) {imm f, imm rows, imm cols, imm a, imm a_bs, imm b, imm b_bs, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_col_dot_cell(f, w, rows, cols, a, a_bs, b, b_bs)

        host_parallelize(task, _tasks(cells), 2 * cells * rows)

    def col_rscale(mut self, batch: Int, rows: Int, cols: Int, src: Int, sq: Int, dst: Int) raises:
        var f = self._f()
        var cells = batch * rows * cols

        def task(q: Int) {imm f, imm rows, imm cols, imm src, imm sq, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=dst + w] = csp_col_rscale_cell(f, w, rows, cols, src, sq)

        host_parallelize(task, _tasks(cells), 8 * cells)

    def mutual_info(mut self, kk: Int, r: Int, tmp: Int, probs: Int, dst: Int) raises:
        var f = self._f()

        def task(j: Int) {imm f, imm kk, imm r, imm tmp, imm probs, imm dst}:
            f[unsafe_offset=dst + j] = csp_mutual_info(f, tmp, probs, kk, r, j)

        host_parallelize(task, r, 64 * r * kk)

    def pham(mut self, kk: Int, n: Int, covs: Int, v: Int, coef: Int) raises:
        """SERIAL BY NATURE (signal/csp.mojo module note): one pair after another on this thread; a pair updates
        2 kk n + n words, too few to pay a task split per pair (the device runs them as the threads of one block)."""
        var f = self._f()
        var eps = Float32(Float64(n * (n - 1)) * CSP_PHAM_EPS)
        for _sweep in range(CSP_PHAM_SWEEPS):  # serial by nature: the sweeps
            var decr = Float32(0)
            for ii in range(1, n):  # serial by nature: the pairs, MNE's order
                for jj in range(ii):
                    csp_pham_pair(f, covs, kk, n, ii, jj, coef)
                    decr = csp_pham_decr(decr, f[unsafe_offset=coef + 2])
                    for u in range(kk * n):  # the column step's words
                        csp_pham_col(f, covs, n, ii, jj, coef, u)
                    for u in range(kk * n):  # the row step's words
                        csp_pham_row(f, covs, n, ii, jj, coef, u)
                    for s in range(n):  # the diagonalizer's words
                        csp_pham_v(f, v, n, ii, jj, coef, s)
            if decr < eps:
                break

    def eigh(mut self, batch: Int, n: Int, a: Int, w: Int, v: Int) raises -> Int:
        var f = self._f()
        return eigh_op_dense_host(f.unsafe_offset(a), f.unsafe_offset(w), f.unsafe_offset(v), batch, n)

    def chol(mut self, n: Int, a: Int, l: Int) raises -> Int:
        var f = self._f()
        var words = List[Float32](length=n * n, fill=Float32(0))
        unsafe_memcpy(dest=words.unsafe_ptr(), src=f.unsafe_offset(a), count=n * n)
        var factor = chol_host_factor_lower(words, n, Float32(0))
        unsafe_memcpy(dest=f.unsafe_offset(l), src=factor.l.unsafe_ptr(), count=n * n)
        return factor.info

    def trsm(mut self, n: Int, nrhs: Int, l: Int, b: Int, upper: Bool) raises:
        # lane w530-t6: the one host triangular solve (cholesky/host/trsm_host.mojo), in place over the arena's B,
        # reading the arena's L through its strides (L: rs n, cs 1; L^T: rs 1, cs n). Gone: the two List copies in and
        # the copy back out this solve made per call (the same words: the same driver and cell ran on the copies).
        var f = self._f()
        var lp = TrsmPtr(unsafe_from_address=Int(f.unsafe_offset(l)))
        var bp = TrsmPtr(unsafe_from_address=Int(f.unsafe_offset(b)))
        if upper:
            trsm_host(lp, 1, n, bp, n, nrhs, False)
        else:
            trsm_host(lp, n, 1, bp, n, nrhs, True)

    def mahalanobis(mut self, units: Int, c: Int, samples: Int, a: Int, l: Int, x: Int, y: Int, dst: Int, failed: Int
                    ) raises:
        var f = self._f()
        var cells = units * samples

        if c * c >= 4 * HOST_MIN_TASK_WORK and units < native_unit_cores():
            # fewer matrices than cores, each so wide that a middle column's rows pay for a split of their own
            for u in range(units):  # driver-loop: over the matrices (each one's rows split below)
                var ua = a + u * c * c
                var ul = l + u * c * c
                f[unsafe_offset=failed + u] = Float32(0)
                for j in range(c):  # driver-loop: over the columns (each reads the ones before it)
                    if not csp_factor_pivot(f, ua, ul, c, j):
                        f[unsafe_offset=failed + u] = Float32(1)
                        break
                    var rows = c - j - 1

                    def below_task(q: Int) {imm f, imm ua, imm ul, imm c, imm j}:
                        for i in range(j + 1 + 16 * q, min(j + 17 + 16 * q, c)):  # the task's rows
                            csp_factor_below(f, ua, ul, c, i, j)

                    host_parallelize(below_task, (rows + 15) // 16, 2 * rows * (j + 1))
        else:

            def factor_task(u: Int) {imm f, imm c, imm a, imm l, imm failed}:
                var ua = a + u * c * c
                var ul = l + u * c * c
                var held = True
                for j in range(c):  # the columns, ascending
                    held = held and csp_factor_pivot(f, ua, ul, c, j)
                    if not held:
                        break
                    for i in range(j + 1, c):  # the rows below the pivot
                        csp_factor_below(f, ua, ul, c, i, j)
                f[unsafe_offset=failed + u] = Float32(0) if held else Float32(1)

            host_parallelize(factor_task, units, units * c * c * (c + 3) // 3)

        def solve_task(q: Int) {imm f, imm c, imm samples, imm l, imm x, imm y, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's samples
                f[unsafe_offset=dst + w] = csp_mahalanobis_cell(f, w, c, samples, l, x, y)

        host_parallelize(solve_task, _tasks(cells), cells * c * (c + 3))

    def damp(mut self, count: Int, d: Int, m: Int, keep: Int, whole: Float32) raises:
        var f = self._f()
        var cells = count * d * d

        def task(q: Int) {imm f, imm d, imm m, imm keep, imm whole, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=m + w] = csp_damp_cell(f, w, d, m, keep, whole)

        host_parallelize(task, _tasks(cells), 2 * cells)

    def power(mut self, n: Int, c: Int, t: Int, k: Int, filt: Int, dst: Int) raises:
        var f = self._f()
        var x = self._xp()
        var cells = n * k

        def task(q: Int) {imm f, imm x, imm c, imm t, imm k, imm filt, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's (epoch, filter)
                var e = w // k
                f[unsafe_offset=dst + w] = csp_power_cell(x, filt, f, e, w - e * k, c, t)

        host_parallelize(task, _tasks(cells), 2 * n * k * c * t)

    def project(mut self, n: Int, c: Int, t: Int, k: Int, filt: Int, dst: Int) raises:
        var f = self._f()
        var x = self._xp()
        var cells = n * k * t

        def task(q: Int) {imm f, imm x, imm c, imm t, imm k, imm filt, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                var e = w // (k * t)
                var js = w - e * k * t
                var j = js // t
                f[unsafe_offset=dst + w] = csp_project_cell(x, filt, f, e, j, js - j * t, c, t)

        host_parallelize(task, _tasks(cells), 2 * cells * c)

    def col_stats(mut self, rows: Int, cols: Int, src: Int, mean_at: Int, std_at: Int) raises:
        var f = self._f()

        def task(j: Int) {imm f, imm rows, imm cols, imm src, imm mean_at, imm std_at}:
            csp_col_mean_std(f, src, rows, cols, j, mean_at, std_at)

        host_parallelize(task, cols, 4 * rows * cols)

    def features(mut self, rows: Int, cols: Int, src: Int, log: Bool, mean_at: Int, std_at: Int, dst: Int) raises:
        var f = self._f()
        var cells = rows * cols

        def task(q: Int) {imm f, imm cols, imm src, imm log, imm mean_at, imm std_at, imm dst, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                var j = w % cols
                f[unsafe_offset=dst + w] = csp_feature(f[unsafe_offset=src + w], log, f[unsafe_offset=mean_at + j], f[unsafe_offset=std_at + j])

        host_parallelize(task, _tasks(cells), 32 * cells)

    def finish(mut self, src: Int, count: Int, dst_addr: Int) raises:
        if count > 0:
            unsafe_memcpy(dest=FP(unsafe_from_address=dst_addr), src=self._f().unsafe_offset(src), count=count)

    def center(mut self, n: Int, c: Int, t: Int, pooled: Bool) raises:
        # the caller's X is read only: the centred copy is the column's own (once per call)
        var rows = n * c
        var means = List[Float32](length=max(rows, 1), fill=Float32(0))
        var mp = means.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var x = self._xp()

        def mean_task(q: Int) {imm x, imm mp, imm t, imm rows}:
            for r in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, rows)):  # the task's rows
                mp[unsafe_offset=r] = csp_row_mean(x, r, t)

        host_parallelize(mean_task, _tasks(rows), rows * t)
        self.centred = List[Float32](length=max(rows * t, 1), fill=Float32(0))
        var cp = self.centred.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var words = rows * t
        # audit2-trees: the pooled (Xdawn) choice is made once here, not tested per word; the unpooled copy is the
        # old one, and only the pooled call allocates the channel means
        if pooled:
            # each channel's mean over every epoch (`csp_pooled_mean` of the row means), read at w // t mod c
            var pooled_means = List[Float32](length=max(c, 1), fill=Float32(0))
            var pp = pooled_means.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

            def pool_task(q: Int) {imm mp, imm pp, imm n, imm c}:
                for ch in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, c)):  # the task's channels
                    pp[unsafe_offset=ch] = csp_pooled_mean(mp, ch, n, c)

            host_parallelize(pool_task, _tasks(c), n * c)

            def pooled_task(q: Int) {imm x, imm pp, imm cp, imm t, imm c, imm words}:
                for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, words)):  # the task's words
                    cp[unsafe_offset=w] = sub(x[unsafe_offset=w], pp[unsafe_offset=(w // t) % c])

            host_parallelize(pooled_task, _tasks(words), 8 * words)
            _ = len(pooled_means)
        else:

            def copy_task(q: Int) {imm x, imm mp, imm cp, imm t, imm words}:
                for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, words)):  # the task's words
                    cp[unsafe_offset=w] = sub(x[unsafe_offset=w], mp[unsafe_offset=w // t])

            host_parallelize(copy_task, _tasks(words), 4 * words)
        self.x = Int(self.centred.unsafe_ptr())
        _ = len(means)

    def corr(mut self, count: Int, d: Int, m: Int) raises:
        var f = self._f()
        var cells = count * d * d
        var stage = List[Float32](length=max(cells, 1), fill=Float32(0))
        if cells > 0:
            unsafe_memcpy(dest=stage.unsafe_ptr(), src=f.unsafe_offset(m), count=cells)
        var sp = stage.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        def task(q: Int) {imm f, imm sp, imm d, imm m, imm cells}:
            for w in range(q * CSP_HOST_CHUNK, min((q + 1) * CSP_HOST_CHUNK, cells)):  # the task's words
                f[unsafe_offset=m + w] = csp_corr_entry(f, sp, w, d, m)

        host_parallelize(task, _tasks(cells), 16 * cells)
        _ = len(stage)


def csp_covariances_host(x: Int, n: Int, c: Int, t: Int, estimator: Int, dst: Int) raises -> CspTold:
    """pyriemann's covariances on the host column (signal/csp.mojo `csp_covariances_on`)."""
    var col = CspHost(x, 0)
    return csp_covariances_on(col, n, c, t, estimator, dst)


def csp_fit_host(req: CspRequest) raises -> CspFitted:
    """The fit on the host column (signal/csp.mojo `csp_fit_on`)."""
    var col = CspHost(req.x, req.codes)
    return csp_fit_on(col, req)


def csp_transform_host(req: CspTransform, x: Int, filters: List[Float32], mean: List[Float32], std: List[Float32]
                       ) raises:
    """transform on the host column (signal/csp.mojo `csp_transform_on`)."""
    var col = CspHost(x, 0)
    csp_transform_on(col, req, filters, mean, std)
