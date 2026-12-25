# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL'S ARRAYS AND THE STEPS OVER THEM, ON A COLUMN (lane w842, 2026-12-24): `StepRun[B, DEVICE]` holds the
int32 words and the 64-bit words of a call, on the device or on the host, and runs a step of the family's body `B` over
them, one thread an item or the items over the host's cores. The body is written once (`StepBody.item[STEP]`), so every
column makes the same words; which step runs is a compile-time parameter.

An item writes words that no other item of its step reads or writes; a step reads what the steps before it left. On the
device the words go up once, the steps are queued on the family's one in-order queue (the context it hands over) and only a
read waits. LIFETIMES: the run owns its buffers; a driver ends with a read, so no launch outlives them. No state
outside the call."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_column import host_items
from core.transfer import transfer_download_list, transfer_upload_list

comptime _TPB = 256


struct StepInts(ImplicitlyCopyable, Movable):
    """The whole numbers a step's items share; each step says which it reads."""

    var a0: Int
    var a1: Int
    var a2: Int
    var a3: Int
    var a4: Int
    var a5: Int
    var a6: Int
    var a7: Int

    @always_inline
    def __init__(out self, a0: Int = 0, a1: Int = 0, a2: Int = 0, a3: Int = 0, a4: Int = 0, a5: Int = 0, a6: Int = 0,
                 a7: Int = 0):
        self.a0 = a0
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.a4 = a4
        self.a5 = a5
        self.a6 = a6
        self.a7 = a7


trait StepBody:
    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step over the int32 words `i` and the 64-bit words `u`."""
        ...


def step_kernel[B: StepBody, STEP: Int](
    count: Int64, a0: Int64, a1: Int64, a2: Int64, a3: Int64, a4: Int64, a5: Int64, a6: Int64, a7: Int64,
    i: MutPointer[Int32, MutAnyOrigin], u: MutPointer[UInt64, MutAnyOrigin],
):
    """Item t of the step on thread t."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        B.item[STEP](t, StepInts(Int(a0), Int(a1), Int(a2), Int(a3), Int(a4), Int(a5), Int(a6), Int(a7)), i, u)


struct StepRun[B: StepBody, DEVICE: Bool](Movable):
    var i: List[Int32]  # the host's; empty on the device
    var u: List[UInt64]
    var on_i: List[DeviceBuffer[DType.int32]]  # the device's one buffer each; empty on the host
    var on_u: List[DeviceBuffer[DType.uint64]]
    var ctx: List[DeviceContext]

    def __init__(out self, var ctx: List[DeviceContext], var ints: List[Int32], int_room: Int, var words: List[UInt64],
                 word_room: Int) raises:
        """`ctx`: the family's one context; on the host none. `int_room` int32 words and `word_room` 64-bit words, the first
        of them given; the others are written before they are read."""
        self.on_i = List[DeviceBuffer[DType.int32]]()
        self.on_u = List[DeviceBuffer[DType.uint64]]()
        self.ctx = ctx^
        comptime if Self.DEVICE:
            self.i = List[Int32]()
            self.u = List[UInt64]()
            self.on_i.append(transfer_upload_list[DType.int32](self.ctx[0], ints, len(ints), max(int_room, 1)))
            self.on_u.append(transfer_upload_list[DType.uint64](self.ctx[0], words, len(words), max(word_room, 1)))
        else:
            self.i = ints^
            self.u = words^
            self.i.resize(max(int_room, 1), Int32(0))
            self.u.resize(max(word_room, 1), UInt64(0))

    def run[STEP: Int](mut self, count: Int, work: Int, q: StepInts) raises:
        """The step's items 0 .. count - 1; `work` its scalar operations, about (they size the host's split)."""
        if count < 1:
            return
        comptime if Self.DEVICE:
            self.ctx[0].enqueue_function[step_kernel[Self.B, STEP]](
                Int64(count), Int64(q.a0), Int64(q.a1), Int64(q.a2), Int64(q.a3), Int64(q.a4), Int64(q.a5), Int64(q.a6),
                Int64(q.a7), self.on_i[0].unsafe_ptr(), self.on_u[0].unsafe_ptr(), grid_dim=(count + _TPB - 1) // _TPB,
                block_dim=_TPB)
        else:
            var pi = self.i.unsafe_ptr()
            var pu = self.u.unsafe_ptr()

            def one(t: Int) {imm pi, imm pu, imm q}:
                Self.B.item[STEP](t, q, pi, pu)

            host_items(one, count, work)

    def ints(mut self, at: Int, count: Int) raises -> List[Int32]:
        """`count` int32 words from `at`; waits."""
        if count < 1:
            return List[Int32]()
        comptime if Self.DEVICE:
            var part = self.on_i[0].create_sub_buffer[DType.int32](at, count)
            var made = transfer_download_list[DType.int32](self.ctx[0], part, count)
            _ = part^
            return made^
        else:
            var made = List[Int32](capacity=count)
            made.extend(Span(self.i)[at : at + count])
            return made^

    def words(mut self, at: Int, count: Int) raises -> List[UInt64]:
        """`count` 64-bit words from `at`; waits."""
        if count < 1:
            return List[UInt64]()
        comptime if Self.DEVICE:
            var part = self.on_u[0].create_sub_buffer[DType.uint64](at, count)
            var made = transfer_download_list[DType.uint64](self.ctx[0], part, count)
            _ = part^
            return made^
        else:
            var made = List[UInt64](capacity=count)
            made.extend(Span(self.u)[at : at + count])
            return made^
