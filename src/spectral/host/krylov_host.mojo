# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host column of the Krylov solvers (lane w740; spectral/krylov.mojo `KrylovOps`): the buffers are lists, every
matrix product, every row of a matrix-vector product and every element cell split over the host's cores; the scalar steps
run on the calling thread. The form of spectral/host/lobpcg_host.mojo, whose sparse row it calls. State: none."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from decomposition.eig_general_run import ge_reorder
from gemm.contract import OP_NT
from gemm.host.gemm_host_rows import GhrPtr, gemm_host_rows_into
from spectral.host.lobpcg_host import _I32, _spmv_row
from spectral.krylov import KrylovOps
from spectral.krylov_cells import (
    KRY_PEAK_BLOCK, kry_cell, kry_diagonal_cell, kry_peak_fold, kry_peak_part, kry_phase_cell, kry_step,
)
from spectral.krylov_small import krylov_eigen, krylov_schur
from x_decomp.cells import F32Ptr
from x_decomp.lanczos_step import lz_break_word


@fieldwise_init
struct KrylovCsr(Copyable, Movable):
    """A CSR matrix at three addresses (int32 offsets and columns, float32 values), borrowed: the caller keeps it past
    the solve."""
    var rows: Int
    var cols: Int
    var entries: Int
    var offsets: Int
    var columns: Int
    var values: Int


struct KrylovHostOps(KrylovOps):
    var a: KrylovCsr
    var turned_a: KrylovCsr  # the transpose; no rows when the solver never asks for it
    var buffers: List[List[Float32]]

    def __init__(out self, a: KrylovCsr, turned_a: KrylovCsr, sizes: List[Int]):
        self.a = a.copy()
        self.turned_a = turned_a.copy()
        self.buffers = List[List[Float32]]()
        for i in range(len(sizes)):  # small-loop(the solve's buffers)
            self.buffers.append(List[Float32](length=max(sizes[i], 1), fill=Float32(0.0)))

    def _at(mut self, b: Int, offset: Int = 0) -> Int:
        return Int(self.buffers[b].unsafe_ptr()) + 4 * offset

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        gemm_host_rows_into(GhrPtr(unsafe_from_address=self._at(a)), GhrPtr(unsafe_from_address=self._at(b)),
                            GhrPtr(unsafe_from_address=self._at(0, slot)), OP_NT, 1, 1, count)

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        gemm_host_rows_into(GhrPtr(unsafe_from_address=self._at(a)), GhrPtr(unsafe_from_address=self._at(b)),
                            GhrPtr(unsafe_from_address=self._at(dst)), op, m, n, k)

    def apply(mut self, turned: Bool, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        var m = self.turned_a.copy() if turned else self.a.copy()
        var offsets = _I32(unsafe_from_address=m.offsets)
        var columns = _I32(unsafe_from_address=m.columns)
        var values = F32Ptr(unsafe_from_address=m.values)
        var x = F32Ptr(unsafe_from_address=self._at(src, src_at))
        var y = F32Ptr(unsafe_from_address=self._at(dst, dst_at))
        var rows = m.rows
        var tasks = max(host_predict_task_count_work(rows, m.entries + rows), 1)
        var chunk = host_predict_chunk(rows, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm x, imm y, imm rows, imm chunk}:
            for r in range(t * chunk, min(t * chunk + chunk, rows)):  # native data loop (this task's rows)
                y.unsafe_store(r, _spmv_row(offsets, columns, values, x, r))

        host_parallelize(part, tasks)

    def cells[CELL: Int, S: Int, T: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int,
                                         b_at: Int) raises:
        var w = F32Ptr(unsafe_from_address=self._at(0))
        var pd = F32Ptr(unsafe_from_address=self._at(dst, dst_at))
        var pa = F32Ptr(unsafe_from_address=self._at(a, a_at))
        var pb = F32Ptr(unsafe_from_address=self._at(b, b_at))
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def part(t: Int) {imm w, imm pd, imm pa, imm pb, imm count, imm chunk}:
            for i in range(t * chunk, min(t * chunk + chunk, count)):  # native data loop (this task's elements)
                pd.unsafe_store(i, kry_cell[CELL, S, T](w, pd, pa, pb, i))

        host_parallelize(part, tasks)

    def step[STEP: Int](mut self, a: Int, b: Int, j: Int) raises:
        kry_step[STEP](F32Ptr(unsafe_from_address=self._at(0)), F32Ptr(unsafe_from_address=self._at(a)),
                       F32Ptr(unsafe_from_address=self._at(b)), j)

    def hashed(mut self, dst: Int, count: Int, seed: UInt64) raises:
        var pd = F32Ptr(unsafe_from_address=self._at(dst))
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def part(t: Int) {imm pd, imm seed, imm count, imm chunk}:
            for i in range(t * chunk, min(t * chunk + chunk, count)):  # native data loop (this task's elements)
                pd.unsafe_store(i, lz_break_word(seed, i))

        host_parallelize(part, tasks)

    def diagonal(mut self, dst: Int) raises:
        var offsets = _I32(unsafe_from_address=self.a.offsets)
        var columns = _I32(unsafe_from_address=self.a.columns)
        var values = F32Ptr(unsafe_from_address=self.a.values)
        var pd = F32Ptr(unsafe_from_address=self._at(dst))
        var rows = self.a.rows
        var tasks = max(host_predict_task_count_work(rows, self.a.entries + rows), 1)
        var chunk = host_predict_chunk(rows, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm pd, imm rows, imm chunk}:
            for r in range(t * chunk, min(t * chunk + chunk, rows)):  # native data loop (this task's rows)
                pd.unsafe_store(r, kry_diagonal_cell(offsets, columns, values, r))

        host_parallelize(part, tasks)

    def read(mut self, mut words: List[Float32]) raises:
        for i in range(len(words)):  # small-loop(the stopping test's words)
            words[i] = self.buffers[0][i]

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        unsafe_memcpy(dest=F32Ptr(unsafe_from_address=self._at(dst)), src=F32Ptr(unsafe_from_address=src), count=count)

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        for i in range(count):  # small-loop(W or a small matrix of a restart)
            self.buffers[dst][i] = words[i]

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        unsafe_memcpy(dest=F32Ptr(unsafe_from_address=dst), src=F32Ptr(unsafe_from_address=self._at(src)), count=count)

    def schur(mut self, n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
        krylov_schur[False](n, h, t, z)

    def reorder(mut self, n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
        ge_reorder[False](n, t, z, sort, level)

    def eigen(mut self, n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
        krylov_eigen[False](n, t, w, v)

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: Int) raises:
        var slices = (n + KRY_PEAK_BLOCK - 1) // KRY_PEAK_BLOCK
        var parts = List[Float32](unsafe_uninit_length=3 * slices * k)
        var units = List[Float32](unsafe_uninit_length=2 * k)
        var pr = F32Ptr(unsafe_from_address=self._at(re))
        var pi = F32Ptr(unsafe_from_address=self._at(im))
        var pp = F32Ptr(unsafe_from_address=Int(parts.unsafe_ptr()))
        var pu = F32Ptr(unsafe_from_address=Int(units.unsafe_ptr()))
        var pd = F32Ptr(unsafe_from_address=dst)

        def slice_of(t: Int) {imm pr, imm pi, imm pp, imm n, imm slices}:
            var c = t // slices
            var lo = (t - c * slices) * KRY_PEAK_BLOCK
            kry_peak_part(pr + c * n, pi + c * n, lo, min(lo + KRY_PEAK_BLOCK, n), pp + 3 * t)

        host_parallelize(slice_of, slices * k, n * k)

        def fold(c: Int) {imm pp, imm pu, imm slices}:
            kry_peak_fold(pp + 3 * c * slices, slices, pu + 2 * c)

        host_parallelize(fold, k, slices * k)
        var total = 2 * n * k
        var tasks = max(host_predict_task_count_work(total, total), 1)
        var chunk = host_predict_chunk(total, tasks)

        def words(t: Int) {imm pr, imm pi, imm pu, imm pd, imm n, imm k, imm total, imm chunk}:
            for i in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's words)
                pd.unsafe_store(i, kry_phase_cell(pr, pi, pu, n, k, i))

        host_parallelize(words, tasks)
        _ = len(parts)  # read and written through their addresses above
        _ = len(units)
