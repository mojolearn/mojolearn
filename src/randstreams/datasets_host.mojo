# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SAMPLE GENERATORS ON THE HOST COLUMN (audit w743a, 2026-12-23): `DsHost`, randstreams/datasets_column.mojo's
interface over the host's cores. A launch is one split of its cells into contiguous runs, each cell written by one task;
the answers are written in place in the caller's words. HOST ONLY: no launch on a device.

The sort is the library's parallel stable sort (core/host_sort64.mojo; a key below 2^32 is exact in float64), the QR,
the eigenproblem (x_decomp) and the matrix product (gemm) its host forms, whose words the device column's kernels give.
Every list whose address a task reads is a field of the column, alive until the column ends."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from gemm.host.gemm_host_rows import gemm_host_rows_into
from randstreams.datasets_cells import DsArgs, DsF, DsI, ds_cell, ds_member, ds_row_compress, ds_row_entries
from randstreams.datasets_column import DS_RAN_HOST, DsAnswer, DsB, DsColumn, DsI32, DsWords
from x_decomp.eigh_ops_host import eigh_op_sym_host
from x_decomp.qr_cells import F32Ptr
from x_decomp.qr_sliced_host import qs_geqrf_host, qs_orgqr_host


def _tasks(units: Int, work: Int) -> Int:
    return max(host_predict_task_count_work(units, units * work), 1)


def _floats(mut held: List[List[Float32]], words: DsWords) -> DsF:
    """The caller's words, or `count` of the column's own."""
    if words.to != 0:
        return DsF(unsafe_from_address=words.to)
    held.append(List[Float32](unsafe_uninit_length=max(words.count, 1)))
    return host_list_ptr(held[len(held) - 1])


def _longs(mut held: List[List[Int64]], words: DsWords) -> DsI:
    if words.to != 0:
        return DsI(unsafe_from_address=words.to)
    held.append(List[Int64](unsafe_uninit_length=max(words.count, 1)))
    return rebind[DsI](held[len(held) - 1].unsafe_ptr())


def _entries[T: DType](rows: Int, cols: Int, source: MutPointer[Scalar[T], MutUntrackedOrigin],
                       mut starts: List[Int32]) raises -> Int:
    starts = List[Int32](length=rows + 1, fill=Int32(0))
    var at = rebind[DsI32](starts.unsafe_ptr())
    var tasks = _tasks(rows, cols)
    var chunk = host_predict_chunk(rows, tasks)

    def count(t: Int) {imm at, imm rows, imm cols, imm source, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows)):  # native data loop (this task's rows)
            at[unsafe_offset=r] = ds_row_entries(r, cols, source)

    host_parallelize(count, tasks)
    var total = Int32(0)
    for r in range(rows + 1):  # native data loop (the running sum: each row's first entry)
        var here = starts[r]
        starts[r] = total
        total += here
    return Int(total)


def _compress[T: DType](rows: Int, cols: Int, source: MutPointer[Scalar[T], MutUntrackedOrigin],
                        starts: List[Int32], indptr: Int, indices: Int, data: Int):
    var at = rebind[DsI32](starts.unsafe_ptr())
    var ip = DsI(unsafe_from_address=indptr)
    var ix = DsI32(unsafe_from_address=indices)
    var dp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=data)
    var tasks = _tasks(rows + 1, cols)
    var chunk = host_predict_chunk(rows + 1, tasks)

    def fill(t: Int) {imm at, imm ip, imm ix, imm dp, imm rows, imm cols, imm source, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, rows + 1)):  # native data loop (this task's rows)
            ds_row_compress(r, rows, cols, source, at, ip, ix, dp)

    host_parallelize(fill, tasks)
    _ = len(starts)


struct DsHost(DsColumn):
    var x: DsF
    var y: DsF
    var z: DsF
    var l: DsI
    var w: DsF
    var v: DsI
    var held_floats: List[List[Float32]]
    var held_longs: List[List[Int64]]
    #: a CSR answer's first entry of each row (`x_entries`, `l_entries`)
    var starts: List[Int32]

    def __init__(out self, answer: DsAnswer, floats: Int, longs: Int) raises:
        self.held_floats = List[List[Float32]]()
        self.held_longs = List[List[Int64]]()
        self.starts = List[Int32]()
        self.x = _floats(self.held_floats, answer.x)
        self.y = _floats(self.held_floats, answer.y)
        self.z = _floats(self.held_floats, answer.z)
        self.l = _longs(self.held_longs, answer.l)
        self.w = _floats(self.held_floats, DsWords(0, floats))
        self.v = _longs(self.held_longs, DsWords(0, longs))

    def run[CELL: Int](mut self, rows: Int, cols: Int, work: Int, a: DsArgs) raises:
        var cells = rows * cols
        if cells <= 0:
            return
        var x = self.x
        var y = self.y
        var z = self.z
        var l = self.l
        var w = self.w
        var v = self.v
        var tasks = _tasks(cells, work)
        var chunk = host_predict_chunk(cells, tasks)

        def task(t: Int) {imm a, imm x, imm y, imm z, imm l, imm w, imm v, imm cells, imm cols, imm chunk}:
            var first = t * chunk
            var r = first // cols
            var j = first - r * cols
            for _ in range(first, min(first + chunk, cells)):  # native data loop (this task's cells, in order)
                ds_cell[CELL](r, j, a, x, y, z, l, w, v)
                j += 1
                if j == cols:
                    j = 0
                    r += 1

        host_parallelize(task, tasks)

    def put_floats(mut self, at: Int, var values: List[Float32]) raises:
        for k in range(len(values)):  # small-loop(a table's words)
            self.w[unsafe_offset=at + k] = values[k]

    def put_longs(mut self, at: Int, var values: List[Int64]) raises:
        for k in range(len(values)):  # small-loop(a table's words)
            self.v[unsafe_offset=at + k] = values[k]

    def take_floats(mut self, at: Int, count: Int, to: DsF) raises:
        for k in range(count):  # small-loop(a table's words)
            to[unsafe_offset=k] = self.w[unsafe_offset=at + k]

    def take_longs(mut self, at: Int, count: Int) raises -> List[Int64]:
        var values = List[Int64](capacity=count)
        for k in range(count):  # small-loop(a table's words)
            values.append(self.v[unsafe_offset=at + k])
        return values^

    def leave_floats(mut self, at: Int, count: Int, to: Int) raises:
        # (lane w1009: no caller of the host column keeps an answer on a device; the entry asks this of the device
        # column alone, randstreams/datasets_fn_entry.mojo `DsOut.there`)
        raise Error("RuntimeError: mojolearn datasets: the host column was asked to leave an answer on a device")

    def order(mut self, count: Int, keys: Int, to: Int) raises:
        var v = self.v
        var exact = List[Float64](unsafe_uninit_length=max(count, 1))
        var ep = rebind[MutPointer[Float64, MutUntrackedOrigin]](exact.unsafe_ptr())
        var tasks = _tasks(count, 1)
        var chunk = host_predict_chunk(count, tasks)

        def widen(t: Int) {imm ep, imm v, imm keys, imm count, imm chunk}:
            for k in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's keys)
                ep[unsafe_offset=k] = Float64(v[unsafe_offset=keys + k])

        host_parallelize(widen, tasks)
        var places = host_sort_ids64(ep, count)
        _ = len(exact)

        def store(t: Int) {imm places, imm v, imm to, imm count, imm chunk}:
            for k in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's places)
                v[unsafe_offset=to + k] = Int64(places[k])

        host_parallelize(store, tasks)

    def orthonormal(mut self, source: Int, to: Int, m: Int, k: Int) raises:
        var tau = List[Float32](length=k, fill=Float32(0.0))
        var tp = rebind[F32Ptr](host_list_ptr(tau))
        var a = rebind[F32Ptr](self.w.unsafe_offset(source))
        qs_geqrf_host(a, tp, m, k)
        qs_orgqr_host(a, tp, rebind[F32Ptr](self.w.unsafe_offset(to)), m, k, k, k)
        _ = len(tau)

    def eigenvectors(mut self, source: Int, to: Int, n: Int) raises:
        var values = List[Float32](length=n, fill=Float32(0.0))
        if eigh_op_sym_host(rebind[F32Ptr](self.w.unsafe_offset(source)), rebind[F32Ptr](host_list_ptr(values)),
                            rebind[F32Ptr](self.w.unsafe_offset(to)), n) != 0:
            raise Error("LinAlgError: Eigenvalues did not converge")
        _ = len(values)

    def product(mut self, op: Int, a: Int, b: Int, to: Int, m: Int, n: Int, k: Int) raises:
        gemm_host_rows_into(self.w.unsafe_offset(a), self.w.unsafe_offset(b), self.x if to < 0 else self.w.unsafe_offset(to), op, m, n, k)

    def members(mut self, to: Int, count: Int, n: Int, labels: Int, apart: Int, groups: Int) raises:
        var dst = DsB(unsafe_from_address=to)
        var lp = self.v.unsafe_offset(labels)
        var tasks = _tasks(count * n, 1)
        var chunk = host_predict_chunk(count * n, tasks)

        def task(t: Int) {imm dst, imm lp, imm count, imm n, imm apart, imm groups, imm chunk}:
            for k in range(t * chunk, min((t + 1) * chunk, count * n)):  # native data loop (this task's bytes)
                dst[unsafe_offset=k] = ds_member(k // n, k % n, lp, apart, groups)

        host_parallelize(task, tasks)

    def x_entries(mut self, rows: Int, cols: Int) raises -> Int:
        return _entries[DType.float32](rows, cols, self.x, self.starts)

    def l_entries(mut self, rows: Int, cols: Int) raises -> Int:
        return _entries[DType.int64](rows, cols, self.l, self.starts)

    def x_compress(mut self, rows: Int, cols: Int, entries: Int, indptr: Int, indices: Int, data: Int) raises:
        _compress[DType.float32](rows, cols, self.x, self.starts, indptr, indices, data)

    def l_compress(mut self, rows: Int, cols: Int, entries: Int, indptr: Int, indices: Int, data: Int) raises:
        _compress[DType.int64](rows, cols, self.l, self.starts, indptr, indices, data)

    def l_lists(mut self, rows: Int, cols: Int, entries: Int, starts: Int, items: Int) raises:
        var ones = List[Int64](unsafe_uninit_length=max(entries, 1))  # (the values, all 1: nobody asked for them)
        self.l_compress(rows, cols, entries, starts, items, Int(ones.unsafe_ptr()))
        _ = len(ones)

    def finish(mut self) raises -> Int:
        return DS_RAN_HOST

    def settle(mut self):
        pass  # (no queue: every cell of a launch has run when `run` returns)
