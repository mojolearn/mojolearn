# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL OF precision_plan OR hold_formats ON ITS COLUMN: differentiate/precision_body.mojo's stages in their order, each split over the host's cores or
launched. The plan's table, a few numbers a tensor, comes home for the choice; the tensors' numbers never do. No state."""
from std.math import ceildiv
from core.device_lent import answer_land, answer_words, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.member_dtypes import MEMBER_F32
from core.session_context import sequence_ctx
from core.transfer import transfer_upload_list
from differentiate.call import DqArray
from differentiate.precision_body import (
    PC_B, PC_BLOCK, PC_BLOCKS, PC_C, PC_CHUNK, PC_CHUNKS, PC_COLS, PC_ERROR, PC_FORMATS, PC_HEAD, PC_HOLD, PC_KEPT, PC_OFF, PC_PARTS, PC_R, PC_ROW,
    PC_ROWS, PC_SHARE, PC_T, PC_TENSOR, PC_TOTAL, PC_WIDE, pc_unit,
)
from differentiate.words import PF, PI, PW
from max.gpu.host import DeviceBuffer, DeviceContext

comptime _TPB = 64


struct PcCall(Movable):
    """One call: the tensors' layout and where the numbers lie. `slopes` without words: hold_formats."""
    var spec: List[Int32]
    var tensors: Int
    var blocks: Int
    var rows: Int
    var chunks: Int
    var numbers: Int
    var values: DqArray
    var slopes: DqArray
    var held: Int  # hold_formats' answer
    var there: Bool

    def __init__(out self, rows: List[Int], cols: List[Int], kept: List[Int], values: DqArray, slopes: DqArray):
        self.tensors = len(rows)
        self.blocks = 0
        self.rows = 0
        self.chunks = 0
        self.numbers = 0
        self.values = values.copy()
        self.slopes = slopes.copy()
        self.held = 0
        self.there = values.lent != 0 or slopes.lent != 0
        var line = self.tensors + 1
        self.spec = List[Int32](length=PC_HEAD + PC_PARTS * line, fill=Int32(0))
        for t in range(line):  # driver-loop: over the tensors, once a call
            self.spec[PC_HEAD + PC_OFF * line + t] = Int32(self.numbers)
            self.spec[PC_HEAD + PC_ROWS * line + t] = Int32(self.rows)
            self.spec[PC_HEAD + PC_BLOCKS * line + t] = Int32(self.blocks)
            self.spec[PC_HEAD + PC_CHUNKS * line + t] = Int32(self.chunks)
            if t == self.tensors:
                break
            self.spec[PC_HEAD + PC_COLS * line + t] = Int32(cols[t])
            self.spec[PC_HEAD + PC_KEPT * line + t] = Int32(kept[t] if len(kept) > 0 else 0)
            var own = rows[t] * ((cols[t] + PC_WIDE - 1) // PC_WIDE)
            self.numbers += rows[t] * cols[t]
            self.rows += rows[t]
            self.blocks += own
            self.chunks += (own + PC_SHARE - 1) // PC_SHARE
        self.spec[PC_T] = Int32(self.tensors)
        self.spec[PC_B] = Int32(self.blocks)
        self.spec[PC_R] = Int32(self.rows)
        self.spec[PC_C] = Int32(self.chunks)

    def marks(self) -> Int:
        return self.blocks + self.rows + self.tensors

    def sums(self) -> Int:
        return (self.blocks + self.chunks + self.tensors) * PC_FORMATS if self.slopes.words > 0 else 1

    def table_at(self) -> Int:
        """Where the plan's table stands among the sums."""
        return (self.blocks + self.chunks) * PC_FORMATS

    def table(self) -> Int:
        return self.tensors * PC_FORMATS


# ================================================================================================ the host


def _host_stage[STAGE: Int](units: Int, work: Int, spec: PI, values: PF, slopes: PF, marks: PI, sums: PW, dst: PF):
    var tasks = max(host_predict_task_count_work(units, work), 1)
    var chunk = host_predict_chunk(units, tasks)

    def stage(t: Int) {imm spec, imm values, imm slopes, imm marks, imm sums, imm dst, imm units, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # native data loop (this task's units)
            pc_unit[STAGE](u, spec, values, slopes, marks, sums, dst)

    host_parallelize(stage, tasks, work)


def pc_run_host(call: PcCall) -> List[UInt64]:
    """The call on the CPU library: the plan's table (hold_formats: one word, and the answer in place)."""
    var marked = List[Int32](length=call.marks(), fill=Int32(0))
    var summed = List[UInt64](length=call.sums(), fill=UInt64(0))
    var spec = PI(unsafe_from_address=Int(call.spec.unsafe_ptr()))
    var values = PF(unsafe_from_address=call.values.at)
    var slopes = PF(unsafe_from_address=call.slopes.at if call.slopes.words > 0 else call.values.at)
    var marks = PI(unsafe_from_address=Int(marked.unsafe_ptr()))
    var sums = PW(unsafe_from_address=Int(summed.unsafe_ptr()))
    var dst = PF(unsafe_from_address=call.held if call.held != 0 else call.values.at)  # (written by PC_HOLD alone)
    _host_stage[PC_BLOCK](call.blocks, call.numbers, spec, values, slopes, marks, sums, dst)
    _host_stage[PC_ROW](call.rows, call.blocks, spec, values, slopes, marks, sums, dst)
    _host_stage[PC_TENSOR](call.tensors, call.rows, spec, values, slopes, marks, sums, dst)
    var table = List[UInt64]()
    if call.slopes.words > 0:
        _host_stage[PC_ERROR](call.blocks * PC_FORMATS, 32 * call.numbers * PC_FORMATS, spec, values, slopes, marks, sums, dst)
        _host_stage[PC_CHUNK](call.chunks * PC_FORMATS, 8 * call.blocks * PC_FORMATS, spec, values, slopes, marks, sums, dst)
        _host_stage[PC_TOTAL](call.table(), 8 * call.chunks * PC_FORMATS, spec, values, slopes, marks, sums, dst)
        for k in range(call.table()):  # driver-loop: over the plan's table
            table.append(summed[call.table_at() + k])
    else:
        _host_stage[PC_HOLD](call.numbers, 16 * call.numbers, spec, values, slopes, marks, sums, dst)
    _ = len(marked)  # read through their addresses above
    _ = len(summed)
    _ = len(call.spec)
    return table^


# ================================================================================================ the device


def pc_kernel[STAGE: Int](spec: PI, values: PF, slopes: PF, marks: PI, sums: PW, dst: PF, count: Int64):
    var u = launch_tid()
    if u >= Int(count):
        return
    pc_unit[STAGE](u, spec, values, slopes, marks, sums, dst)


def _launch[STAGE: Int](ctx: DeviceContext, units: Int, mut spec: DeviceBuffer[DType.int32], mut values: DeviceBuffer[DType.float32],
                        mut slopes: DeviceBuffer[DType.float32], mut marks: DeviceBuffer[DType.int32], mut sums: DeviceBuffer[DType.uint64],
                        mut dst: DeviceBuffer[DType.float32]) raises:
    ctx.enqueue_function[pc_kernel[STAGE]](
        spec.unsafe_ptr(), values.unsafe_ptr(), slopes.unsafe_ptr(), marks.unsafe_ptr(), sums.unsafe_ptr(), dst.unsafe_ptr(), Int64(units),
        grid_dim=(ceildiv(max(units, 1), _TPB), 1, 1), block_dim=(_TPB, 1, 1))


def pc_run_device(call: PcCall) raises -> List[UInt64]:
    """The call on a GPU library."""
    var ctx = sequence_ctx()
    var holds = call.slopes.words == 0
    var spec = transfer_upload_list[DType.int32](ctx, call.spec, len(call.spec), len(call.spec))
    var values = lent_words[DType.float32](ctx, call.values.at, call.values.words, call.values.lent != 0)
    var slopes = lent_words[DType.float32](ctx, call.slopes.at, call.slopes.words, call.slopes.lent != 0)
    var marks = ctx.enqueue_create_buffer[DType.int32](call.marks())
    var sums = ctx.enqueue_create_buffer[DType.uint64](call.sums())
    var dst = answer_words[DType.float32](ctx, call.held, call.numbers, call.there) if holds else ctx.enqueue_create_buffer[DType.float32](1)
    _launch[PC_BLOCK](ctx, call.blocks, spec, values, slopes, marks, sums, dst)
    _launch[PC_ROW](ctx, call.rows, spec, values, slopes, marks, sums, dst)
    _launch[PC_TENSOR](ctx, call.tensors, spec, values, slopes, marks, sums, dst)
    var table = List[UInt64]()
    if holds:
        _launch[PC_HOLD](ctx, call.numbers, spec, values, slopes, marks, sums, dst)
        answer_land[DType.float32](ctx, dst, call.held, call.numbers, call.there, MEMBER_F32)
        ctx.synchronize()
    else:
        _launch[PC_ERROR](ctx, call.blocks * PC_FORMATS, spec, values, slopes, marks, sums, dst)
        _launch[PC_CHUNK](ctx, call.chunks * PC_FORMATS, spec, values, slopes, marks, sums, dst)
        _launch[PC_TOTAL](ctx, call.table(), spec, values, slopes, marks, sums, dst)
        table = List[UInt64](length=call.table(), fill=UInt64(0))
        var part = sums.create_sub_buffer[DType.uint64](call.table_at(), call.table())
        ctx.enqueue_copy(dst_ptr=table.unsafe_ptr(), src_buf=part)
        ctx.synchronize()
        _ = part^
    _ = spec^
    _ = values^
    _ = slopes^
    _ = marks^
    _ = sums^
    _ = dst^
    _ = len(call.spec)
    return table^
