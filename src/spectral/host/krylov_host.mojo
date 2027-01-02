# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host column of the Krylov solvers (lane w740; spectral/krylov.mojo `KrylovOps`): the buffers are lists, every
matrix product, every row of a matrix-vector product and every element cell split over the host's cores; the scalar steps
run on the calling thread. The form of spectral/host/lobpcg_host.mojo; both call spectral/spmv_order.mojo's row. State:
none."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from decomposition.eig_general_run import ge_reorder
from gemm.contract import OP_NT
from gemm.host.gemm_host_rows import GhrPtr, gemm_host_rows_into
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan
from spectral.krylov import (
    KrylovCsr, KrylovMatrices, KrylovOps, KrylovPlain, KrylovWords, OF_A, OF_AT, OF_M, OF_M2, OF_M2T, OF_MT,
)
from spectral.krylov_cells import (
    KRY_PEAK_BLOCK, kry_cell, kry_diagonal_cell, kry_peak_fold, kry_peak_part, kry_phase_cell, kry_ritz_word,
    kry_ritz_words, kry_step,
)
from spectral.krylov_small import f32_words, krylov_eigen, krylov_schur
from spectral.sparse_operand import sparse_largest_word, sparse_ldexp_words
from spectral.spmv_order import spmv_row
from x_decomp.cells import F32Ptr
from x_decomp.eigh_ops_host import eigh_op_sym_host
from x_decomp.lanczos_step import lz_break_word


struct KrylovHostOps(KrylovOps, Movable):
    var matrices: KrylovMatrices
    var plain: KrylovPlain  # which of the six are matrices
    var operators: List[OperatorHost]  # those that are linear operators, and at `runs[of]` the place of each
    var runs: List[Int]
    var buffers: List[List[Float32]]

    def __init__(out self, matrices: KrylovMatrices, sizes: List[Int]) raises:
        self.matrices = matrices.copy()
        self.plain = KrylovPlain(matrices)
        self.operators = List[OperatorHost]()
        self.runs = List[Int](length=OF_M2T + 1, fill=-1)
        for of in range(OF_M2T + 1):  # small-loop(the six matrices of a solve)
            var one = matrices.matrix(of)
            if one.is_operator():
                self.runs[of] = len(self.operators)
                self.operators.append(OperatorHost(OperatorPlan(one.view(), False, 1, String("LinearOperator"))))
        self.buffers = List[List[Float32]]()
        for i in range(len(sizes)):  # small-loop(the solve's buffers)
            self.buffers.append(List[Float32](length=max(sizes[i], 1), fill=Float32(0.0)))

    @always_inline
    def _words(self, b: Int, at: Int = 0) -> F32Ptr:
        """Where word `at` of buffer b is. Two operands of one operation may lie in one buffer, which no two mutable
        views of a list may: the one place this file leaves the list's own type."""
        return f32_words(self.buffers[b]).unsafe_offset(at)

    @always_inline
    def _gemm(self, dst: F32Ptr, a: Int, b: Int, op: Int, m: Int, n: Int, k: Int) raises:
        gemm_host_rows_into(rebind[GhrPtr](self._words(a)), rebind[GhrPtr](self._words(b)), rebind[GhrPtr](dst),
                            op, m, n, k)

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        self._gemm(self._words(0, slot), a, b, OP_NT, 1, 1, count)

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        self._gemm(self._words(dst), a, b, op, m, n, k)

    def reserve(mut self, m: Int, n: Int, k: Int) raises:
        # the host product holds no workspace of the caller's
        pass

    def apply[OF: Int](mut self, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        var x = self._words(src, src_at)
        var y = self._words(dst, dst_at)
        if not self.plain.holds[OF]():
            self.operators[self.runs[OF]].apply(1, x, y)
            return
        comptime if OF == OF_A:
            self._product(self.matrices.a, x, y)
        elif OF == OF_AT:
            self._product(self.matrices.at, x, y)
        elif OF == OF_M:
            self._product(self.matrices.m, x, y)
        elif OF == OF_MT:
            self._product(self.matrices.mt, x, y)
        elif OF == OF_M2:
            self._product(self.matrices.m2, x, y)
        else:
            self._product(self.matrices.m2t, x, y)

    @staticmethod
    def _product(m: KrylovCsr, x: F32Ptr, y: F32Ptr):
        """y = m x, a row a unit."""
        var offsets = m.offset_words()
        var columns = m.column_words()
        var values = m.value_words()
        var rows = m.rows
        var tasks = max(host_predict_task_count_work(rows, m.entries + rows), 1)
        var chunk = host_predict_chunk(rows, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm x, imm y, imm rows, imm chunk}:
            for r in range(t * chunk, min(t * chunk + chunk, rows)):  # native data loop (this task's rows)
                y.unsafe_store(r, spmv_row(offsets, columns, values, x, r))

        host_parallelize(part, tasks)

    def cells[CELL: Int, S: Int, T: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int,
                                         b_at: Int) raises:
        var w = self._words(0)
        var pd = self._words(dst, dst_at)
        var pa = self._words(a, a_at)
        var pb = self._words(b, b_at)
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def part(t: Int) {imm w, imm pd, imm pa, imm pb, imm count, imm chunk}:
            for i in range(t * chunk, min(t * chunk + chunk, count)):  # native data loop (this task's elements)
                pd.unsafe_store(i, kry_cell[CELL, S, T](w, pd, pa, pb, i))

        host_parallelize(part, tasks)

    def step[STEP: Int](mut self, a: Int, b: Int, j: Int) raises:
        kry_step[STEP](self._words(0), self._words(a), self._words(b), j)

    def hashed(mut self, dst: Int, count: Int, seed: UInt64) raises:
        var pd = self._words(dst)
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def part(t: Int) {imm pd, imm seed, imm count, imm chunk}:
            for i in range(t * chunk, min(t * chunk + chunk, count)):  # native data loop (this task's elements)
                pd.unsafe_store(i, lz_break_word(seed, i))

        host_parallelize(part, tasks)

    def diagonal(mut self, dst: Int) raises:
        var offsets = self.matrices.a.offset_words()
        var columns = self.matrices.a.column_words()
        var values = self.matrices.a.value_words()
        var pd = self._words(dst)
        var rows = self.matrices.a.rows
        var tasks = max(host_predict_task_count_work(rows, self.matrices.a.entries + rows), 1)
        var chunk = host_predict_chunk(rows, tasks)

        def part(t: Int) {imm offsets, imm columns, imm values, imm pd, imm rows, imm chunk}:
            for r in range(t * chunk, min(t * chunk + chunk, rows)):  # native data loop (this task's rows)
                pd.unsafe_store(r, kry_diagonal_cell(offsets, columns, values, r))

        host_parallelize(part, tasks)

    def read(mut self, mut words: List[Float32]) raises:
        for i in range(len(words)):  # small-loop(the stopping test's words)
            words[i] = self.buffers[0][i]

    def said(self, mut words: List[Float32]):
        for i in range(len(words)):  # small-loop(the words, which are the host's)
            words[i] = self.buffers[0][i]

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        unsafe_memcpy(dest=self._words(dst), src=F32Ptr(unsafe_from_address=src), count=count)

    def take(mut self, dst: Int, src: KrylovWords, count: Int) raises:
        self.put(dst, src.address, count)
        if src.k != 0:  # (spectral/krylov.mojo `bring_in_range` alone; the entry scales host words itself)
            self.ldexp(dst, count, src.k)

    def give(mut self, src: Int, count: Int, dst: KrylovWords) raises:
        raise Error("RuntimeError: mojolearn.sparse.linalg: an answer on the device from the CPU's solver")

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        self.put(dst, Int(words.unsafe_ptr()), count)
        _ = len(words)  # read through its address above

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        unsafe_memcpy(dest=F32Ptr(unsafe_from_address=dst), src=self._words(src), count=count)

    def place(self, b: Int, at: Int) -> Int:
        return Int(self._words(b, at))

    def largest(mut self, b: Int, count: Int) raises -> Float32:
        return sparse_largest_word(self.place(b, 0), count)

    def ldexp(mut self, b: Int, count: Int, k: Int) raises:
        sparse_ldexp_words(self.place(b, 0), count, k)

    def schur(mut self, n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
        krylov_schur[False](n, h, t, z)

    def reorder(mut self, n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
        ge_reorder[False](n, t, z, sort, level)

    def eigen(mut self, n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
        krylov_eigen[False](n, t, w, v)

    def ritz(mut self, src: Int, d: Int, q: Int, k: Int, largest: Bool, dst: Int, said: Int, said_at: Int,
             again: Bool) raises:
        # (`again` is the device's: `eigh_op_sym_host` takes its own fallback, so no verdict here asks for it)
        var values = List[Float32](length=d, fill=Float32(0.0))
        var vectors = List[Float32](length=d * d, fill=Float32(0.0))
        var w = f32_words(values)
        var z = f32_words(vectors)
        var bad = Float32(eigh_op_sym_host(self._words(src), w, z, d))
        var left = self._words(src, d * d)
        var pd = self._words(dst)
        var ps = self._words(said, said_at)
        var first = kry_ritz_words(q, k)
        var total = first + q + 1
        var tasks = max(host_predict_task_count_work(total, first * d), 1)
        var chunk = host_predict_chunk(total, tasks)

        def part(t: Int) {imm left, imm z, imm w, imm bad, imm pd, imm ps, imm first, imm total, imm chunk, imm d, imm q,
                          imm k, imm largest}:
            for i in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's words)
                var word = kry_ritz_word(left, z, w, bad, d, q, k, largest, i)
                if i < first:
                    pd.unsafe_store(i, word)
                else:
                    ps.unsafe_store(i - first, word)

        host_parallelize(part, tasks)
        _ = len(values)  # read and written through their addresses above
        _ = len(vectors)

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: KrylovWords) raises:
        var slices = (n + KRY_PEAK_BLOCK - 1) // KRY_PEAK_BLOCK
        var parts = List[Float32](unsafe_uninit_length=3 * slices * k)
        var units = List[Float32](unsafe_uninit_length=2 * k)
        var pr = self._words(re)
        var pi = self._words(im)
        var pp = f32_words(parts)
        var pu = f32_words(units)
        var pd = F32Ptr(unsafe_from_address=dst.address)

        def slice_of(t: Int) {imm pr, imm pi, imm pp, imm n, imm slices}:
            var c = t // slices
            var lo = (t - c * slices) * KRY_PEAK_BLOCK
            kry_peak_part(pr.unsafe_offset(c * n), pi.unsafe_offset(c * n), lo, min(lo + KRY_PEAK_BLOCK, n), pp.unsafe_offset(3 * t))

        host_parallelize(slice_of, slices * k, n * k)

        def fold(c: Int) {imm pp, imm pu, imm slices}:
            kry_peak_fold(pp.unsafe_offset(3 * c * slices), slices, pu.unsafe_offset(2 * c))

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
