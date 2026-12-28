# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SHIPS: compiled into the CPU host column with spectral/host/spectral_oracle.mojo; product, not only a check.
"""The host column of LOBPCG (spectral/lobpcg.mojo `LobpcgOps`): the buffers are lists, every product, every row of a
matrix-vector product and every element cell split over the host's cores. State: none."""
from checks.numerics import ftz, identical_mul_add
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from gemm.host.gemm_host_rows import GhrPtr, gemm_host_rows_into
from spectral.lobpcg import (
    LobpcgOps, LobPtr, lobpcg_cell, LOB_S, LOB_AS, LOB_S_NEXT, LOB_AS_NEXT, LOB_W, LOB_D, LOB_R, LOB_BUFFERS,
)
from spectral.spmv_order import IDN_SPMV_LANES, SPMV_LANES
from x_decomp.cells import F32Ptr
from x_decomp.eigh_ops_host import eigh_op_sym_host

comptime _I32 = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _spmv_row(offsets: _I32, cols: _I32, vals: LobPtr, x: LobPtr, r: Int) -> Float32:
    """One row of A x in the device kernels' order (spectral/spmv_order.mojo): the strided lanes and their pairwise tree,
    or the ascending chain."""
    var lo = Int(offsets[unsafe_offset=r])
    var hi = Int(offsets[unsafe_offset=r + 1])
    comptime if IDN_SPMV_LANES:
        var part = SIMD[DType.float32, SPMV_LANES](0)
        for l in range(SPMV_LANES):  # the lanes (fixed count)
            var acc = Float32(0)
            var j = lo + l
            while j < hi:  # native data loop (one lane of the row's entries)
                acc = ftz(identical_mul_add(vals[unsafe_offset=j], x[unsafe_offset=Int(cols[unsafe_offset=j])], acc))
                j += SPMV_LANES
            part[l] = acc
        var w = SPMV_LANES // 2
        while w >= 1:  # the fixed pairwise tree
            for l in range(w):
                part[l] = ftz(part[l] + part[l + w])
            w = w // 2
        return part[0]
    else:
        var acc = Float32(0)
        for j in range(lo, hi):  # native data loop (the row's entries)
            acc = ftz(identical_mul_add(vals[unsafe_offset=j], x[unsafe_offset=Int(cols[unsafe_offset=j])], acc))
        return acc


struct LobpcgHostOps(LobpcgOps):
    """The operator is the CSR at the three addresses (`HostLaplacian`: the caller keeps it alive past the solve); `diag`
    is D^(1/2) 1, empty for the plain Laplacian."""
    var n: Int
    var entries: Int
    var offsets: Int
    var cols: Int
    var vals: Int
    var buffers: List[List[Float32]]

    def __init__(out self, n: Int, entries: Int, offsets: Int, cols: Int, vals: Int, diag: List[Float32], q: Int):
        self.n = n
        self.entries = entries
        self.offsets = offsets
        self.cols = cols
        self.vals = vals
        self.buffers = List[List[Float32]]()
        for b in range(LOB_BUFFERS):  # small-loop(the solve's buffers)
            if b == LOB_D:
                self.buffers.append(diag.copy())
            else:
                var width = n if b <= LOB_AS_NEXT else (1 if b == LOB_W else (2 if b == LOB_R else q))
                self.buffers.append(List[Float32](length=q * width, fill=Float32(0)))

    def _at(mut self, b: Int, offset: Int = 0) -> Int:
        return Int(self.buffers[b].unsafe_ptr()) + 4 * offset

    def product(mut self, dst: Int, dst_row: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        gemm_host_rows_into(GhrPtr(unsafe_from_address=self._at(a)), GhrPtr(unsafe_from_address=self._at(b)),
            GhrPtr(unsafe_from_address=self._at(dst, dst_row * n)), op, m, n, k)

    def apply(mut self, row: Int, count: Int) raises:
        var n = self.n
        var offsets = _I32(unsafe_from_address=self.offsets)
        var cols = _I32(unsafe_from_address=self.cols)
        var vals = LobPtr(unsafe_from_address=self.vals)
        var x = LobPtr(unsafe_from_address=self._at(LOB_S, row * n))
        var y = LobPtr(unsafe_from_address=self._at(LOB_AS, row * n))
        var rows = count * n
        var tasks = max(host_predict_task_count_work(rows, count * (self.entries + n)), 1)
        var chunk = host_predict_chunk(rows, tasks)

        def _rows(t: Int) {imm offsets, imm cols, imm vals, imm x, imm y, imm n, imm rows, imm chunk}:
            for at in range(t * chunk, min(t * chunk + chunk, rows)):  # native data loop (this task's rows)
                var v = at // n
                y.unsafe_store(at, _spmv_row(offsets, cols, vals, x.unsafe_offset(v * n), at - v * n))

        host_parallelize(_rows, tasks)

    def eigh(mut self, a: Int, w: Int, v: Int, q: Int) raises:
        if eigh_op_sym_host(F32Ptr(unsafe_from_address=self._at(a)), F32Ptr(unsafe_from_address=self._at(w)),
                            F32Ptr(unsafe_from_address=self._at(v)), q) != 0:
            raise Error("spectral: the symmetric eigensolver did not converge")

    def cells[CELL: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int, b_at: Int, c: Int,
                         c_at: Int, q: Int, m: Int, n: Int, seed: UInt64) raises:
        var pd = LobPtr(unsafe_from_address=self._at(dst, dst_at))
        var pa = LobPtr(unsafe_from_address=self._at(a, a_at))
        var pb = LobPtr(unsafe_from_address=self._at(b, b_at))
        var pc = LobPtr(unsafe_from_address=self._at(c, c_at))
        var tasks = max(host_predict_task_count_work(count, count), 1)
        var chunk = host_predict_chunk(count, tasks)

        def _part(t: Int) {imm pd, imm pa, imm pb, imm pc, imm count, imm chunk, imm q, imm m, imm n, imm seed}:
            for i in range(t * chunk, min(t * chunk + chunk, count)):  # native data loop (this task's elements)
                pd.unsafe_store(i, lobpcg_cell[CELL](pa, pb, pc, i, q, m, n, seed))

        host_parallelize(_part, tasks)

    def advance(mut self) raises:
        # the next lists take the current ones' places (list headers swapped, no element copied)
        self.buffers.swap_elements(LOB_S, LOB_S_NEXT)
        self.buffers.swap_elements(LOB_AS, LOB_AS_NEXT)

    def stop(mut self, mut words: List[Float32]) raises:
        for i in range(len(words)):  # small-loop(the stopping test's 2 q words)
            words[i] = self.buffers[LOB_R][i]

    def values(mut self, q: Int) raises -> List[Float32]:
        return self.buffers[LOB_W].copy()
