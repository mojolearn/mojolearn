# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SAMPLE GENERATORS ON THE DEVICE COLUMN (audit w743a, 2026-12-23): `DsDevice`, randstreams/datasets_column.mojo's
interface as launches on the random streams' process context (randstreams/device.mojo). One kernel a launch, one thread
a cell (randstreams/datasets_cells.mojo `ds_cell`, the host column's function), the launch a compile-time choice. The
answers and the work words are device buffers; a table is uploaded once, an answer is copied out once, by `finish`. No
host step over rows or elements.

The sort is core/stable_radix_sort.mojo (integers only; equal keys keep their order, which is the host's tie by the
lower place), the QR x_decomp/qr_sliced_device.mojo, the eigenproblem DevExec.eigh_into (it reads its own convergence
test), the matrix product the library's GEMM (gemm/checks/gemm_identical.mojo), a CSR answer's offsets
core/fast_radix_sort.mojo's scan.

LIFETIMES: every buffer a queued launch reads is a field, or is named again after a wait."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.neural_context import process_ctx
from core.stable_radix_sort import stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_into, transfer_download_list
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from randstreams.datasets_cells import DsArgs, DsF, DsI, ds_cell, ds_member, ds_row_compress, ds_row_entries
from randstreams.datasets_column import DS_RAN_DEVICE, DsAnswer, DsB, DsColumn, DsI32
from randstreams.device import _RS_DEVCTX_SLOT
from x_decomp.device import DevExec
from x_decomp.qr_cells import F32Ptr
from x_decomp.qr_sliced_device import qs_geqrf_device, qs_geqrf_words, qs_orgqr_device, qs_orgqr_words

comptime DS_TPB = 256
comptime _U32 = MutPointer[UInt32, MutUntrackedOrigin]
#: the pinned stages of a large answer's copy out (core/transfer.mojo)
comptime _DS_POOL = ("MojolearnDatasetsTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                     else "MojolearnDatasetsTransferStagesFastV1")


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(units: Int) -> Int:
    return (units + DS_TPB - 1) // DS_TPB


# ---------------------------------------------------------------- the kernels


def ds_kernel[CELL: Int](x: DsF, y: DsF, z: DsF, l: DsI, w: DsF, v: DsI, cells: Int64, cols: Int64, seed: UInt64,
                         i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, i5: Int64, i6: Int64, i7: Int64,
                         f0: Float32, f1: Float32, f2: Float32):
    var t = _tid()
    if t >= Int(cells):
        return
    var r = t // Int(cols)
    ds_cell[CELL](r, t - r * Int(cols), DsArgs(seed, Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), Int(i5), Int(i6),
                                               Int(i7), f0, f1, f2), x, y, z, l, w, v)


def ds_key_kernel(v: DsI, keys: _U32, places: _U32, at: Int64, count: Int64):
    var t = _tid()
    if t < Int(count):
        keys[unsafe_offset=t] = v[unsafe_offset=Int(at) + t].cast[DType.uint32]()
        places[unsafe_offset=t] = UInt32(t)


def ds_place_kernel(places: _U32, v: DsI, at: Int64, count: Int64):
    var t = _tid()
    if t < Int(count):
        v[unsafe_offset=Int(at) + t] = places[unsafe_offset=t].cast[DType.int64]() & 0xFFFFFFFF


def ds_member_kernel(dst: DsB, v: DsI, labels: Int64, count: Int64, n: Int64, apart: Int64, groups: Int64):
    var t = _tid()
    if t < Int(count) * Int(n):
        var c = t // Int(n)
        dst[unsafe_offset=t] = ds_member(c, t - c * Int(n), v.unsafe_offset(Int(labels)), Int(apart), Int(groups))


def ds_entries_kernel[T: DType](source: MutPointer[Scalar[T], MutUntrackedOrigin], starts: DsI32, rows: Int64,
                                cols: Int64):
    var r = _tid()
    if r < Int(rows):
        starts[unsafe_offset=r] = ds_row_entries(r, Int(cols), source)
    elif r == Int(rows):
        starts[unsafe_offset=r] = Int32(0)


def ds_compress_kernel[T: DType](source: MutPointer[Scalar[T], MutUntrackedOrigin], starts: DsI32, indptr: DsI,
                                 indices: DsI32, data: MutPointer[Scalar[T], MutUntrackedOrigin], rows: Int64,
                                 cols: Int64):
    var r = _tid()
    if r <= Int(rows):
        ds_row_compress(r, Int(rows), Int(cols), source, starts, indptr, indices, data)


# ---------------------------------------------------------------- the column


struct DsDevice(DsColumn):
    var ctx: DeviceContext
    var answer: DsAnswer
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var z: DeviceBuffer[DType.float32]
    var l: DeviceBuffer[DType.int64]
    var w: DeviceBuffer[DType.float32]
    var v: DeviceBuffer[DType.int64]
    #: uploaded tables, kept to `finish`'s wait
    var held_floats: List[List[Float32]]
    var held_longs: List[List[Int64]]
    #: the byte answers, copied out by `finish`'s wait
    var held_bytes: List[DeviceBuffer[DType.uint8]]
    #: a CSR answer's first entry of each row (`x_entries`, `l_entries`)
    var starts: DeviceBuffer[DType.int32]
    #: the sort's buffers and the size they were made for: made at the first sort, used by the next, held to `finish`
    var sort_words: List[DeviceBuffer[DType.uint32]]
    var sort_sums: List[DeviceBuffer[DType.int32]]
    var sorted: Int

    def __init__(out self, answer: DsAnswer, floats: Int, longs: Int) raises:
        self.ctx = process_ctx[_RS_DEVCTX_SLOT]()
        self.answer = answer
        # one word where the generator has no such answer: no cell reads it
        self.x = self.ctx.enqueue_create_buffer[DType.float32](max(answer.x.count, 1))
        self.y = self.ctx.enqueue_create_buffer[DType.float32](max(answer.y.count, 1))
        self.z = self.ctx.enqueue_create_buffer[DType.float32](max(answer.z.count, 1))
        self.l = self.ctx.enqueue_create_buffer[DType.int64](max(answer.l.count, 1))
        self.w = self.ctx.enqueue_create_buffer[DType.float32](max(floats, 1))
        self.v = self.ctx.enqueue_create_buffer[DType.int64](max(longs, 1))
        self.held_floats = List[List[Float32]]()
        self.held_longs = List[List[Int64]]()
        self.held_bytes = List[DeviceBuffer[DType.uint8]]()
        self.starts = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.sort_words = List[DeviceBuffer[DType.uint32]]()
        self.sort_sums = List[DeviceBuffer[DType.int32]]()
        self.sorted = 0

    def _float_words(self) -> DsF:
        return rebind[DsF](self.w.unsafe_ptr())

    def _long_words(self) -> DsI:
        return rebind[DsI](self.v.unsafe_ptr())

    def _block(self, at: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
        return self.w.create_sub_buffer[DType.float32](at, count)

    def run[CELL: Int](mut self, rows: Int, cols: Int, work: Int, a: DsArgs) raises:
        var cells = rows * cols
        if cells <= 0:
            return
        self.ctx.enqueue_function[ds_kernel[CELL]](
            rebind[DsF](self.x.unsafe_ptr()), rebind[DsF](self.y.unsafe_ptr()), rebind[DsF](self.z.unsafe_ptr()),
            rebind[DsI](self.l.unsafe_ptr()), self._float_words(), self._long_words(), Int64(cells), Int64(cols),
            a.seed, Int64(a.i0), Int64(a.i1), Int64(a.i2), Int64(a.i3), Int64(a.i4), Int64(a.i5), Int64(a.i6),
            Int64(a.i7), a.f0, a.f1, a.f2, grid_dim=_grid(cells), block_dim=DS_TPB)

    def put_floats(mut self, at: Int, var values: List[Float32]) raises:
        if len(values) == 0:
            return
        var part = self._block(at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held_floats.append(values^)

    def put_longs(mut self, at: Int, var values: List[Int64]) raises:
        if len(values) == 0:
            return
        var part = self.v.create_sub_buffer[DType.int64](at, len(values))
        self.ctx.enqueue_copy(dst_buf=part, src_ptr=values.unsafe_ptr())
        self.held_longs.append(values^)

    def take_floats(mut self, at: Int, count: Int, to: DsF) raises:
        if count > 0:
            var part = self._block(at, count)
            transfer_download_f32_into[_DS_POOL](self.ctx, part, count, to)

    def take_longs(mut self, at: Int, count: Int) raises -> List[Int64]:
        if count <= 0:
            return List[Int64]()
        var part = self.v.create_sub_buffer[DType.int64](at, count)
        return transfer_download_list[DType.int64](self.ctx, part, count)

    def order(mut self, count: Int, keys: Int, to: Int) raises:
        if count <= 0:
            return
        if self.sorted != count:
            if self.sorted > 0:
                self.ctx.synchronize()  # a sort of the last size may still run (no generator sorts two sizes)
            self.sort_words.clear()
            self.sort_sums.clear()
            for _ in range(4):  # small-loop(the keys, the places and the two they move to)
                self.sort_words.append(self.ctx.enqueue_create_buffer[DType.uint32](count))
            self.sort_sums.append(self.ctx.enqueue_create_buffer[DType.int32](stable_radix_counts_len(count)))
            self.sort_sums.append(self.ctx.enqueue_create_buffer[DType.int32](stable_radix_bsum_len(count)))
            self.sorted = count
        # handles of the held buffers: the sort takes six buffers it may change, which one list cannot lend at once
        var k = self.sort_words[0].copy()
        var p = self.sort_words[1].copy()
        var k_next = self.sort_words[2].copy()
        var p_next = self.sort_words[3].copy()
        var counts = self.sort_sums[0].copy()
        var sums = self.sort_sums[1].copy()
        self.ctx.enqueue_function[ds_key_kernel](
            self._long_words(), rebind[_U32](k.unsafe_ptr()), rebind[_U32](p.unsafe_ptr()), Int64(keys), Int64(count),
            grid_dim=_grid(count), block_dim=DS_TPB)
        stable_radix_sort_pairs_u32(self.ctx, count, 32, k, p, k_next, p_next, counts, sums)
        self.ctx.enqueue_function[ds_place_kernel](
            rebind[_U32](p.unsafe_ptr()), self._long_words(), Int64(to), Int64(count), grid_dim=_grid(count),
            block_dim=DS_TPB)

    def orthonormal(mut self, source: Int, to: Int, m: Int, k: Int) raises:
        var a = self._block(source, m * k)
        var q = self._block(to, m * k)
        var tau = self.ctx.enqueue_create_buffer[DType.float32](k)
        var scratch = self.ctx.enqueue_create_buffer[DType.float32](max(qs_geqrf_words(m, k), qs_orgqr_words(m, k)))
        var sp = F32Ptr(unsafe_from_address=Int(scratch.unsafe_ptr()))
        qs_geqrf_device(self.ctx, a, tau, m, k, sp)
        qs_orgqr_device(self.ctx, a, tau, q, m, k, k, k, sp)
        self.ctx.synchronize()
        _ = scratch^
        _ = tau^
        _ = a^
        _ = q^

    def eigenvectors(mut self, source: Int, to: Int, n: Int) raises:
        var a = self._block(source, n * n)
        var vectors = self._block(to, n * n)
        var values = self.ctx.enqueue_create_buffer[DType.float32](n)
        var tail = DevExec.eigh_into(self.ctx, a, values, vectors, n)
        self.ctx.synchronize()
        _ = tail^
        _ = values^
        _ = a^
        _ = vectors^

    def product(mut self, op: Int, a: Int, b: Int, to: Int, m: Int, n: Int, k: Int) raises:
        var left = self._block(a, m * k)
        var right = self._block(b, n * k)
        var dst: DeviceBuffer[DType.float32]
        if to < 0:
            dst = self.x.create_sub_buffer[DType.float32](0, m * n)
        else:
            dst = self._block(to, m * n)
        var ws = self.ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(m, n, k))
        identical_gemm_into(self.ctx, dst, left, right, ws, m, n, k, op)
        self.ctx.synchronize()
        _ = ws^
        _ = dst^
        _ = left^
        _ = right^

    def members(mut self, to: Int, count: Int, n: Int, labels: Int, apart: Int, groups: Int) raises:
        var bytes = self.ctx.enqueue_create_buffer[DType.uint8](count * n)
        self.ctx.enqueue_function[ds_member_kernel](
            rebind[DsB](bytes.unsafe_ptr()), self._long_words(), Int64(labels), Int64(count), Int64(n), Int64(apart),
            Int64(groups), grid_dim=_grid(count * n), block_dim=DS_TPB)
        self.ctx.enqueue_copy(dst_ptr=DsB(unsafe_from_address=to), src_buf=bytes)
        self.held_bytes.append(bytes^)

    def _entries[T: DType](mut self, rows: Int, cols: Int,
                           source: MutPointer[Scalar[T], MutUntrackedOrigin]) raises -> Int:
        self.starts = self.ctx.enqueue_create_buffer[DType.int32](rows + 1)
        self.ctx.enqueue_function[ds_entries_kernel[T]](
            source, rebind[DsI32](self.starts.unsafe_ptr()), Int64(rows), Int64(cols), grid_dim=_grid(rows + 1),
            block_dim=DS_TPB)
        var sums = self.ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(rows + 1), 1))
        frs_exclusive_scan(self.ctx, self.starts, rows + 1, sums)
        var last = self.starts.create_sub_buffer[DType.int32](rows, 1)
        var total = transfer_download_list[DType.int32](self.ctx, last, 1)  # it sizes the answer; waits
        _ = sums^
        return Int(total[0])

    def _compress[T: DType](mut self, rows: Int, cols: Int, entries: Int,
                            source: MutPointer[Scalar[T], MutUntrackedOrigin], indptr: Int, indices: Int,
                            data: Int) raises:
        var ip = self.ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var ix = self.ctx.enqueue_create_buffer[DType.int32](max(entries, 1))
        var dp = self.ctx.enqueue_create_buffer[T](max(entries, 1))
        self.ctx.enqueue_function[ds_compress_kernel[T]](
            source, rebind[DsI32](self.starts.unsafe_ptr()), rebind[DsI](ip.unsafe_ptr()),
            rebind[DsI32](ix.unsafe_ptr()), rebind[MutPointer[Scalar[T], MutUntrackedOrigin]](dp.unsafe_ptr()),
            Int64(rows), Int64(cols), grid_dim=_grid(rows + 1), block_dim=DS_TPB)
        self.ctx.enqueue_copy(dst_ptr=DsI(unsafe_from_address=indptr), src_buf=ip)
        if entries > 0:
            self.ctx.enqueue_copy(dst_ptr=DsI32(unsafe_from_address=indices), src_buf=ix)
            self.ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=data),
                                  src_buf=dp)
        self.ctx.synchronize()
        _ = ip^
        _ = ix^
        _ = dp^

    def x_entries(mut self, rows: Int, cols: Int) raises -> Int:
        return self._entries[DType.float32](rows, cols, rebind[DsF](self.x.unsafe_ptr()))

    def l_entries(mut self, rows: Int, cols: Int) raises -> Int:
        return self._entries[DType.int64](rows, cols, rebind[DsI](self.l.unsafe_ptr()))

    def x_compress(mut self, rows: Int, cols: Int, entries: Int, indptr: Int, indices: Int, data: Int) raises:
        self._compress[DType.float32](rows, cols, entries, rebind[DsF](self.x.unsafe_ptr()), indptr, indices, data)

    def l_compress(mut self, rows: Int, cols: Int, entries: Int, indptr: Int, indices: Int, data: Int) raises:
        self._compress[DType.int64](rows, cols, entries, rebind[DsI](self.l.unsafe_ptr()), indptr, indices, data)

    def finish(mut self) raises -> Int:
        var a = self.answer
        if a.l.to != 0 and a.l.count > 0:
            self.ctx.enqueue_copy(dst_ptr=DsI(unsafe_from_address=a.l.to), src_buf=self.l)
        if a.x.to != 0:
            transfer_download_f32_into[_DS_POOL](self.ctx, self.x, a.x.count, DsF(unsafe_from_address=a.x.to))
        if a.y.to != 0:
            transfer_download_f32_into[_DS_POOL](self.ctx, self.y, a.y.count, DsF(unsafe_from_address=a.y.to))
        if a.z.to != 0:
            transfer_download_f32_into[_DS_POOL](self.ctx, self.z, a.z.count, DsF(unsafe_from_address=a.z.to))
        self.ctx.synchronize()
        self.held_floats.clear()
        self.held_longs.clear()
        self.held_bytes.clear()
        return DS_RAN_DEVICE
