# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The run of signal/samples_cells.mojo on a column (lane w752, 2026-12-23): `samples_run[OP, T, WORDS, DEVICE]` writes
the elements of one answer, each the cell's first WORDS words, as T (uint32: rounded once to float32; uint64: float64).
On the GPU one upload of the operands, one launch of one thread an element, one download; on the host the elements split
over the cores by their cost.

CARE: once per answer; the operation is a compile-time parameter chosen before the launch. No state (the context is
signal/device/sig_device.mojo's slot)."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from core.d64_words import D64, dcanon, dto_f32
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.transfer import transfer_upload_list
from signal.design_words import DW
from signal.device.sig_device import SIG_TPB, _SIG_DEVCTX_SLOT
from signal.samples_cells import SIntPtr, sample_cell

#: The operations of a task below which the host does not look for a second core
comptime SA_HOST_CHUNK_WORK = 32768


struct SampleTables(Movable):
    """The operands of a call (signal/samples_cells.mojo); none is empty, so that each has an address."""
    var a: List[UInt64]
    var b: List[UInt64]
    var c: List[UInt64]
    var q: List[Int64]

    def __init__(out self, var a: List[UInt64], var b: List[UInt64], var c: List[UInt64], var q: List[Int64]):
        self.a = a^
        self.b = b^
        self.c = c^
        self.q = q^
        if len(self.a) == 0:
            self.a.append(0)
        if len(self.b) == 0:
            self.b.append(0)
        if len(self.c) == 0:
            self.c.append(0)
        if len(self.q) == 0:
            self.q.append(0)


@always_inline
def _word[T: DType](w: D64) -> Scalar[T]:
    comptime if T == DType.uint32:
        return bitcast[DType.uint32](dto_f32(dcanon(w))).cast[T]()
    else:
        return dcanon(w).cast[T]()


@always_inline
def _store[OP: Int, T: DType, WORDS: Int](e: Int, a: DW, b: DW, c: DW, q: SIntPtr, dst: MutPointer[Scalar[T], MutAnyOrigin]):
    var v = sample_cell[OP](e, a, b, c, q)
    dst.unsafe_store(WORDS * e, _word[T](v.re))
    comptime if WORDS == 2:
        dst.unsafe_store(2 * e + 1, _word[T](v.im))


def samples_kernel[OP: Int, T: DType, WORDS: Int](a: DW, b: DW, c: DW, q: SIntPtr,
                                                  dst: MutPointer[Scalar[T], MutAnyOrigin], total: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(total):
        _store[OP, T, WORDS](e, a, b, c, q, dst)


def samples_run[OP: Int, T: DType, WORDS: Int, DEVICE: Bool](t: SampleTables, total: Int, work: Int, dst: Int) raises:
    """`total` elements at `dst` (WORDS words each); `work`: the scalar operations of one element, for the host's split."""
    if total == 0:
        return
    comptime if DEVICE:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        var ab = transfer_upload_list[DType.uint64](ctx, t.a, len(t.a), len(t.a))
        var bb = transfer_upload_list[DType.uint64](ctx, t.b, len(t.b), len(t.b))
        var cb = transfer_upload_list[DType.uint64](ctx, t.c, len(t.c), len(t.c))
        var qb = transfer_upload_list[DType.int64](ctx, t.q, len(t.q), len(t.q))
        var made = ctx.enqueue_create_buffer[T](WORDS * total)
        ctx.enqueue_function[samples_kernel[OP, T, WORDS]](
            ab.unsafe_ptr(), bb.unsafe_ptr(), cb.unsafe_ptr(), qb.unsafe_ptr(), made.unsafe_ptr(), Int64(total),
            grid_dim=((total + SIG_TPB - 1) // SIG_TPB, 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst), src_buf=made)
        ctx.synchronize()
        _ = ab^  # read by the launch above
        _ = bb^
        _ = cb^
        _ = qb^
        _ = made^
    else:
        var a = DW(unsafe_from_address=Int(t.a.unsafe_ptr()))
        var b = DW(unsafe_from_address=Int(t.b.unsafe_ptr()))
        var c = DW(unsafe_from_address=Int(t.c.unsafe_ptr()))
        var q = SIntPtr(unsafe_from_address=Int(t.q.unsafe_ptr()))
        var d = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst)
        var chunk = max(1, SA_HOST_CHUNK_WORK // max(work, 1))

        def task(k: Int) {imm a, imm b, imm c, imm q, imm d, imm chunk, imm total}:
            for e in range(k * chunk, min((k + 1) * chunk, total)):  # parallel: this task's elements
                _store[OP, T, WORDS](e, a, b, c, q, d)

        host_parallelize(task, (total + chunk - 1) // chunk, total * max(work, 1))
