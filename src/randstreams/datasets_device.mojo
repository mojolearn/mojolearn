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

LIFETIMES: every buffer a queued launch reads is a field, or is named again after a wait. A step that RAISES with
launches queued waits before its buffers go: a method names its own buffers after `settle` in its `except` arm, and a
holder of the column calls `settle` from its `except` arm before it drops the column. A call that does not raise
executes none of it.

THE ANSWERS OF A CALLER THAT KEEPS THEM ON ITS DEVICE (lane w1009, 2026-12-28; `DsAnswer.there`: a device Session's
function node, randstreams/datasets_fn_entry.mojo `DsOut`). The answers' words are device memory the CALLER'S owner made
on the session's context before the column existed (core/device_lent.mojo `LentAnswers`) and keeps after it is gone.
The column then runs on that context (a kernel reads a buffer of its own context only), holds a VIEW of each answer
(`device_view`: owning=False, so the column's end frees none of them), writes through the view's pointer, publishes the
float words and waits in `finish`, and copies nothing to the host. Who owns each buffer of each generator from its
first launch to its last read: ~/mojolearn-evidence/w1009/owners.tsv. Every other caller: as before, the answers are
the column's own buffers on the random streams' context and `finish` copies them out."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import device_view, publish_words  # lane w1009: an answer that stays where the caller keeps it
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.session_context import sequence_ctx
from core.stable_radix_sort import stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_f32_into, transfer_download_list
from gemm.checks.gemm_identical import identical_gemm_into, identical_gemm_workspace_max_floats
from randstreams.datasets_cells import DsArgs, DsF, DsI, ds_cell, ds_member, ds_row_compress, ds_row_entries
from randstreams.datasets_column import DS_RAN_DEVICE, DsAnswer, DsB, DsColumn, DsI32, DsWords
from randstreams.device import _RS_DEVCTX_SLOT
from x_decomp.device import DevExec
from x_decomp.qr_cells import F32Ptr
from x_decomp.qr_sliced_device import qs_geqrf_device, qs_geqrf_words, qs_orgqr_device, qs_orgqr_words

comptime DS_TPB = 256
comptime _U32 = MutPointer[UInt32, MutUntrackedOrigin]
#: the pinned stages of a large answer's copy out (core/transfer.mojo)
comptime _DS_POOL = ("MojolearnDatasetsTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                     else "MojolearnDatasetsTransferStagesFastV1")


from core.launch_words import launch_tid as _tid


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


def _own_words[D: DType](ctx: DeviceContext, words: DsWords) raises -> DeviceBuffer[D]:
    """`max(count, 1)` words of the column's own for one answer (one word where the generator has no such answer: no cell
    reads it)."""
    return ctx.enqueue_create_buffer[D](max(words.count, 1))


def _kept_words[D: DType](ctx: DeviceContext, words: DsWords) raises -> DeviceBuffer[D]:
    """The column's buffer of one answer of a caller that keeps them on its device (lane w1009; `DsAnswer.there`). Of at
    least one element at an address: a VIEW of the device words the caller's owner keeps: nothing allocated, nothing
    owned, and the column's end frees nothing of it. Else words of the column's own."""
    if words.to != 0 and words.count > 0:
        return device_view[D](ctx, words.to, words.count)
    return _own_words[D](ctx, words)


struct DsDevice(DsColumn):
    var ctx: DeviceContext
    #: the answers as the caller asked for them; for a caller that keeps them on its device with every address 0:
    #: `finish` brings none home
    var answer: DsAnswer
    #: lane w1040: the float answers that stay on the caller's device, which `finish` publishes; none for every other
    #: caller
    var stay: List[DsWords]
    #: the answers: the column's own buffers, or (`answer.there`) views of the words the caller's owner keeps
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var z: DeviceBuffer[DType.float32]
    var l: DeviceBuffer[DType.int64]
    var w: DeviceBuffer[DType.float32]
    var v: DeviceBuffer[DType.int64]
    #: uploaded tables, kept to `finish`'s wait
    var held_floats: List[List[Float32]]
    var held_longs: List[List[Int64]]
    #: the byte answers (`members`), kept to `finish`'s wait: buffers its copy out reads, or (`answer.there`) views of
    #: the caller's device words its kernel writes
    var held_bytes: List[DeviceBuffer[DType.uint8]]
    #: lane w1009: the two views of each `leave_floats` copy (the work words read, the caller's device words written),
    #: kept to `finish`'s wait
    var held_views: List[DeviceBuffer[DType.float32]]
    #: a CSR answer's first entry of each row (`x_entries`, `l_entries`)
    var starts: DeviceBuffer[DType.int32]
    #: the sort's buffers and the size they were made for: made at the first sort, used by the next, held to `finish`
    var sort_words: List[DeviceBuffer[DType.uint32]]
    var sort_sums: List[DeviceBuffer[DType.int32]]
    var sorted: Int

    def __init__(out self, answer: DsAnswer, floats: Int, longs: Int) raises:
        # lane w1009: the answers of a caller that keeps them on its device were made on the session's context, and a
        # kernel reads a buffer of its own context only: the whole column runs there. Every other caller: the random
        # streams' own context, as before.
        # Lane w1040: THE ONE TEST of `there` for a dense answer. What follows from it is kept as values (whose words the
        # buffers are, what `finish` publishes, what it brings home), so `run`, `product` and `finish` do not ask again.
        # (A second column type chosen at compile time asked never, and compiled every generator twice.)
        self.answer = answer
        self.stay = List[DsWords]()
        if answer.there:
            self.ctx = sequence_ctx()
            self.x = _kept_words[DType.float32](self.ctx, answer.x)
            self.y = _kept_words[DType.float32](self.ctx, answer.y)
            self.z = _kept_words[DType.float32](self.ctx, answer.z)
            self.l = _kept_words[DType.int64](self.ctx, answer.l)
            var floats_kept: List[DsWords] = [answer.x, answer.y, answer.z]
            for k in range(len(floats_kept)):  # small-loop(the three float answers)
                if floats_kept[k].to != 0 and floats_kept[k].count > 0:
                    self.stay.append(floats_kept[k])
            self.answer.x.to = 0
            self.answer.y.to = 0
            self.answer.z.to = 0
            self.answer.l.to = 0
        else:
            self.ctx = process_ctx[_RS_DEVCTX_SLOT]()
            self.x = _own_words[DType.float32](self.ctx, answer.x)
            self.y = _own_words[DType.float32](self.ctx, answer.y)
            self.z = _own_words[DType.float32](self.ctx, answer.z)
            self.l = _own_words[DType.int64](self.ctx, answer.l)
        self.w = self.ctx.enqueue_create_buffer[DType.float32](max(floats, 1))
        self.v = self.ctx.enqueue_create_buffer[DType.int64](max(longs, 1))
        self.held_floats = List[List[Float32]]()
        self.held_longs = List[List[Int64]]()
        self.held_bytes = List[DeviceBuffer[DType.uint8]]()
        self.held_views = List[DeviceBuffer[DType.float32]]()
        self.starts = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.sort_words = List[DeviceBuffer[DType.uint32]]()
        self.sort_sums = List[DeviceBuffer[DType.int32]]()
        self.sorted = 0

    def _later_words[D: DType, HOME: Bool = False](self, words: DsWords) raises -> DeviceBuffer[D]:
        """The buffer of an answer whose size or place the generator says after the column was made: the byte answers and
        the arrays of a CSR answer (`members`, `_compress`), the only ones that ask `there` again, once an array. HOME: one
        that goes to the host whatever the caller keeps."""
        comptime if not HOME:
            if self.answer.there:
                return _kept_words[D](self.ctx, words)
        return _own_words[D](self.ctx, words)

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

    def leave_floats(mut self, at: Int, count: Int, to: Int) raises:
        # lane w1009: a table of the work words as an answer that stays (make_blobs' centers, the class probabilities
        # of make_multilabel_classification): one device copy into the words the caller's owner keeps, then their
        # publishing pass, both enqueued behind the launches that wrote the table. The two views are read by the queued
        # copy: they are the column's until `finish` has waited (AGENTS.md part 6)
        var part = self._block(at, count)
        var dst = device_view[DType.float32](self.ctx, to, count)
        self.ctx.enqueue_copy(dst_buf=dst, src_buf=part)
        publish_words(self.ctx, to, count, MEMBER_F32)
        self.held_views.append(part^)
        self.held_views.append(dst^)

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
        try:
            qs_geqrf_device(self.ctx, a, tau, m, k, sp)
            qs_orgqr_device(self.ctx, a, tau, q, m, k, k, k, sp)
            self.ctx.synchronize()
        except error:
            # (a raise with launches queued: the wait first, then this method's buffers, named after it)
            self.settle()
            _ = len(scratch) + len(tau) + len(a) + len(q)
            raise error^
        _ = scratch^
        _ = tau^
        _ = a^
        _ = q^

    def eigenvectors(mut self, source: Int, to: Int, n: Int) raises:
        var a = self._block(source, n * n)
        var vectors = self._block(to, n * n)
        var values = self.ctx.enqueue_create_buffer[DType.float32](n)
        try:
            var tail = DevExec.eigh_into(self.ctx, a, values, vectors, n)
            self.ctx.synchronize()
            _ = tail^
        except error:
            # (a raise with launches queued: the wait first, then this method's buffers, named after it)
            self.settle()
            _ = len(values) + len(a) + len(vectors)
            raise error^
        _ = values^
        _ = a^
        _ = vectors^

    def product(mut self, op: Int, a: Int, b: Int, to: Int, m: Int, n: Int, k: Int) raises:
        var left = self._block(a, m * k)
        var right = self._block(b, n * k)
        var dst: DeviceBuffer[DType.float32]
        if to < 0:
            # The answer x, m * n words from its first: a handle of its buffer, whoever owns the words. For a caller that
            # keeps the answers on its device that buffer is a VIEW, which keeps no storage alive: the words' OWNER is
            # the caller's `DeviceAnswer` (randstreams/datasets_fn_entry.mojo `DsOut.stay`, a local of `_run` made before
            # this column and named after it is gone), and this method waits before it returns
            dst = self.x.copy()
        else:
            dst = self._block(to, m * n)
        var ws = self.ctx.enqueue_create_buffer[DType.float32](identical_gemm_workspace_max_floats(m, n, k))
        try:
            identical_gemm_into(self.ctx, dst, left, right, ws, m, n, k, op)
            self.ctx.synchronize()
        except error:
            # (a raise with launches queued: the wait first, then this method's buffers, named after it)
            self.settle()
            _ = len(ws) + len(dst) + len(left) + len(right)
            raise error^
        _ = ws^
        _ = dst^
        _ = left^
        _ = right^

    def members(mut self, to: Int, count: Int, n: Int, labels: Int, apart: Int, groups: Int) raises:
        # lane w1009: for a caller that keeps the answers on its device `to` is the device address of the bytes its
        # owner keeps: the kernel writes them there through a view and nothing is copied out. Else a buffer of the
        # column's own and its copy into the caller's host bytes, as before. Either is read or written by a queued
        # launch: held to `finish`'s wait
        var bytes = self._later_words[DType.uint8](DsWords(to, count * n))
        self.ctx.enqueue_function[ds_member_kernel](
            rebind[DsB](bytes.unsafe_ptr()), self._long_words(), Int64(labels), Int64(count), Int64(n), Int64(apart),
            Int64(groups), grid_dim=_grid(count * n), block_dim=DS_TPB)
        if not self.answer.there:
            self.ctx.enqueue_copy(dst_ptr=DsB(unsafe_from_address=to), src_buf=bytes)
        self.held_bytes.append(bytes^)

    def _entries[T: DType](mut self, rows: Int, cols: Int,
                           source: MutPointer[Scalar[T], MutUntrackedOrigin]) raises -> Int:
        self.starts = self.ctx.enqueue_create_buffer[DType.int32](rows + 1)
        var sums = self.ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(rows + 1), 1))
        var entries = 0
        try:
            self.ctx.enqueue_function[ds_entries_kernel[T]](
                source, rebind[DsI32](self.starts.unsafe_ptr()), Int64(rows), Int64(cols), grid_dim=_grid(rows + 1),
                block_dim=DS_TPB)
            frs_exclusive_scan(self.ctx, self.starts, rows + 1, sums)
            var last = self.starts.create_sub_buffer[DType.int32](rows, 1)
            var total = transfer_download_list[DType.int32](self.ctx, last, 1)  # it sizes the answer; waits
            entries = Int(total[0])
        except error:
            # (a raise with launches queued: the wait first, then the scan's sums, named after it)
            self.settle()
            _ = len(sums)
            raise error^
        _ = sums^
        return entries

    def _compress[T: DType, HOME: Bool = False](mut self, rows: Int, cols: Int, entries: Int,
                                                source: MutPointer[Scalar[T], MutUntrackedOrigin], indptr: Int,
                                                indices: Int, data: Int) raises:
        # lane w1009: for a caller that keeps the answers on its device the three addresses are device words its owner
        # keeps (the offsets always: rows + 1 >= 1 of them; the columns and the values when there is an entry, else
        # they are host fields of no element and the kernel writes one word of the column's own, as before): the kernel
        # writes them through views, the float values are published, and nothing is copied out. Else three buffers of
        # the column's own and their copies into the caller's host words, as before. HOME (`l_lists`): host words always,
        # and no values asked (`data` 0)
        var ip = self._later_words[DType.int64, HOME](DsWords(indptr, rows + 1))
        var ix = self._later_words[DType.int32, HOME](DsWords(indices, entries))
        var dp = self._later_words[T, HOME](DsWords(data, entries))
        try:
            self.ctx.enqueue_function[ds_compress_kernel[T]](
                source, rebind[DsI32](self.starts.unsafe_ptr()), rebind[DsI](ip.unsafe_ptr()),
                rebind[DsI32](ix.unsafe_ptr()), rebind[MutPointer[Scalar[T], MutUntrackedOrigin]](dp.unsafe_ptr()),
                Int64(rows), Int64(cols), grid_dim=_grid(rows + 1), block_dim=DS_TPB)
            if HOME or not self.answer.there:
                self.ctx.enqueue_copy(dst_ptr=DsI(unsafe_from_address=indptr), src_buf=ip)
                if entries > 0:
                    self.ctx.enqueue_copy(dst_ptr=DsI32(unsafe_from_address=indices), src_buf=ix)
                    comptime if not HOME:
                        self.ctx.enqueue_copy(
                            dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=data), src_buf=dp)
            elif entries > 0:
                comptime if T == DType.float32:
                    publish_words(self.ctx, data, entries, MEMBER_F32)  # (an int64 value has no NaN word)
            self.ctx.synchronize()
        except error:
            # (a raise with launches queued: the wait first, then this method's buffers, named after it)
            self.settle()
            _ = len(ip) + len(ix) + len(dp)
            raise error^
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

    def l_lists(mut self, rows: Int, cols: Int, entries: Int, starts: Int, items: Int) raises:
        self._compress[DType.int64, True](rows, cols, entries, rebind[DsI](self.l.unsafe_ptr()), starts, items, 0)

    def finish(mut self) raises -> Int:
        var a = self.answer
        try:
            # lane w1009: the answers that stay (the words the caller's owner keeps, written through this column's
            # views): the publishing pass over each float answer of at least one element, enqueued behind the launches
            # that wrote it (an int64 answer has no NaN word), then the queue's one wait below
            for k in range(len(self.stay)):  # small-loop(the float answers that stay: none but for such a caller)
                publish_words(self.ctx, self.stay[k].to, self.stay[k].count, MEMBER_F32)
            # the answers that come home: none of such a caller's has an address here
            if a.l.to != 0 and a.l.count > 0:
                self.ctx.enqueue_copy(dst_ptr=DsI(unsafe_from_address=a.l.to), src_buf=self.l)
            if a.x.to != 0:
                transfer_download_f32_into[_DS_POOL](self.ctx, self.x, a.x.count, DsF(unsafe_from_address=a.x.to))
            if a.y.to != 0:
                transfer_download_f32_into[_DS_POOL](self.ctx, self.y, a.y.count, DsF(unsafe_from_address=a.y.to))
            if a.z.to != 0:
                transfer_download_f32_into[_DS_POOL](self.ctx, self.z, a.z.count, DsF(unsafe_from_address=a.z.to))
            self.ctx.synchronize()
        except error:
            # a step of the end raised with launches still queued: the wait before the holder drops the column
            self.settle()
            raise error^
        self.held_floats.clear()
        self.held_longs.clear()
        self.held_bytes.clear()
        self.held_views.clear()
        return DS_RAN_DEVICE

    def settle(mut self):
        # The repair of owners.tsv D2 (audit of lane w1009). The column's work words (w, v), its uploaded tables, its
        # sort buffers, its row starts and, where it owns them, its answers are fields: they are freed when the holder
        # drops the column. A holder that drops it because a step raised after the first launch calls this first, from
        # its `except` arm (randstreams/datasets_run.mojo, datasets_fn_entry.mojo and the methods above), so the queue
        # has drained before any of that storage goes. Nothing on a call that does not raise: no flag is kept and no
        # destructor is added, the wait is reached only through an `except`
        try:
            self.ctx.synchronize()
        except:
            pass  # (the first error is the one reported; a wait that failed has no queue left to protect)
