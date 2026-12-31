# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A STATISTIC OF THE CALLER'S OWN, THE DEVICE COLUMN (lane w1287, 2026-12-31): resample/program_statistic.mojo's interface as launches on
the resample family's process context. A thread writes one element of the rows (`arranged_word`, the host column's function) or narrows one
value; the program itself runs in the optimizers' unit on the rows where they lie, its answers left there (a ProgramRequest whose `device`
holds them), and the sort, the counts and the sums are the named statistics' own (resample/estimator.mojo `_sort_segments`,
resample/device_post.mojo).

LIFETIMES. A buffer a queued launch reads is a field of the column, or is named after the wait that ends the launch; the plan's words are
held until the evaluation, whose answer waits."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import ftz
from core.d64_words import dto_f32
from core.device_lent import device_view
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.science_ctx_slots import RESAMPLE_CTX_SLOT
from metrics.checks.pinned_sum import canonicalize_nan
from optimize.program_request import PROGRAM_SAMPLES, ProgramRequest
from optimize.seam_program_points import seam_program_over
from resample.arranged_rows import AR_POOLP, AR_WORDP, RowPlan, arranged_word
from resample.device_post import device_bca_moments, device_counts, device_standard_error
from resample.estimator import _answer_f32, _interval_there, _sort_segments
from resample.lent_rows import rows_held
from resample.program_statistic import StatisticColumn
from resample.resample_intervals import BcaEnds

comptime PS_TPB = 256


def _blocks(units: Int) -> Int:
    return max((units + PS_TPB - 1) // PS_TPB, 1)


def _copied_in(ctx: DeviceContext, mut part: DeviceBuffer[DType.float32], address: Int, count: Int, there: Bool) raises:
    """The caller's `count` words at `address`, on the host or (`there`) on the device, into `part`. Enqueued."""
    if there:
        var given = device_view[DType.float32](ctx, address, count)
        ctx.enqueue_copy(dst_buf=part, src_buf=given)
        _ = given^  # a view: the entry's caller keeps the words past the call
        return
    ctx.enqueue_copy(dst_buf=part, src_ptr=f32_ptr(address))


def arranged_rows_kernel[KIND: Int, EXACT: Bool](rows: MutPointer[UInt64, MutAnyOrigin], pool: AR_POOLP, plan: AR_WORDP, units: Int64):
    """Element u of the rows on thread u."""
    var u = Int(block_idx.x) * PS_TPB + Int(thread_idx.x)
    if u >= Int(units):
        return
    rows.unsafe_store(u, arranged_word[KIND, EXACT](pool, plan, u))


def narrowed_values_kernel(values: MutPointer[Float32, MutAnyOrigin], answers: MutPointer[UInt64, MutAnyOrigin], units: Int64, lead: Int64,
                           lead_at: Int64, to: Int64):
    """The program's answer u as a float32 value: the `lead` first at `lead_at`, the others from `to` on."""
    var u = Int(block_idx.x) * PS_TPB + Int(thread_idx.x)
    if u >= Int(units):
        return
    var at = Int(lead_at) + u if u < Int(lead) else Int(to) + u - Int(lead)
    values.unsafe_store(at, canonicalize_nan(ftz(dto_f32(answers.unsafe_load(u)))))


struct StatisticDevice(StatisticColumn):
    var ctx: DeviceContext
    var pool: DeviceBuffer[DType.float32]
    var values_: DeviceBuffer[DType.float32]
    var line: DeviceBuffer[DType.float32]        # the ordered values
    var rows_: List[DeviceBuffer[DType.uint64]]  # the batch's rows: one buffer, handed to the evaluation
    var words: List[Int64]                       # the plan's words a queued copy reads, until the next wait
    var there: Bool                              # the caller's arrays are device words

    def __init__(out self, samples: List[Int], sizes: List[Int], room: Int, there: Bool) raises:
        self.there = there
        self.ctx = process_ctx[RESAMPLE_CTX_SLOT]()
        var total = 0
        for j in range(len(sizes)):  # small-loop(the samples)
            total += sizes[j]
        self.pool = self.ctx.enqueue_create_buffer[DType.float32](max(total, 1))
        self.values_ = self.ctx.enqueue_create_buffer[DType.float32](max(room, 1))
        self.line = self.ctx.enqueue_create_buffer[DType.float32](1)
        self.rows_ = List[DeviceBuffer[DType.uint64]]()
        self.words = List[Int64]()
        var at = 0
        for j in range(len(samples)):  # driver-loop: over the samples, each copied from the caller's words into its place
            var part = self.pool.create_sub_buffer[DType.float32](at, sizes[j])
            _copied_in(self.ctx, part, samples[j], sizes[j], there)
            at += sizes[j]
        self.ctx.synchronize()

    def finite(self, samples: List[Int], sizes: List[Int]) raises:
        for j in range(len(samples)):  # driver-loop: over the samples (a scan there and its two words each)
            if rows_held(samples[j], sizes[j]).what != 0:
                raise Error("ValueError: mojolearn bootstrap: sample " + String(j) + " contains NaN or infinity; every value of the "
                            + "samples must be finite.")

    def rows[KIND: Int, EXACT: Bool](mut self, plan: RowPlan, rows: Int) raises:
        var units = rows * plan.each
        self.words = plan.words.copy()
        var words = self.ctx.enqueue_create_buffer[DType.int64](len(self.words))
        self.ctx.enqueue_copy(dst_buf=words, src_ptr=self.words.unsafe_ptr())
        var made = self.ctx.enqueue_create_buffer[DType.uint64](max(units, 1))
        self.ctx.enqueue_function[arranged_rows_kernel[KIND, EXACT]](
            made.unsafe_ptr(), self.pool.unsafe_ptr(), words.unsafe_ptr(), Int64(units),
            grid_dim=(_blocks(units), 1, 1), block_dim=(PS_TPB, 1, 1),
        )
        self.ctx.synchronize()  # (the plan's words are this call's)
        _ = words^
        self.rows_.clear()
        self.rows_.append(made^)

    def values(mut self, handle: Int, where: String, plan: RowPlan, rows: Int, lead: Int, lead_at: Int, to: Int) raises:
        var request = ProgramRequest(PROGRAM_SAMPLES, handle, String("statistic"), where.copy(), rows * plan.each, rows)
        request.lengths = plan.lengths.copy()
        request.keeps = True
        request.device.append(self.rows_.pop())
        seam_program_over(request)
        self.ctx.enqueue_function[narrowed_values_kernel](
            self.values_.unsafe_ptr(), request.device[1].unsafe_ptr(), Int64(rows), Int64(lead), Int64(lead_at), Int64(to),
            grid_dim=(_blocks(rows), 1, 1), block_dim=(PS_TPB, 1, 1),
        )
        self.ctx.synchronize()
        _ = request^  # its buffers, read by the launch above

    def given(mut self, address: Int, count: Int, to: Int) raises:
        var part = self.values_.create_sub_buffer[DType.float32](to, count)
        _copied_in(self.ctx, part, address, count, self.there)
        self.ctx.synchronize()
        _ = part^

    def one(mut self, at: Int) raises -> Float32:
        var word = List[Float32](length=1, fill=Float32(0.0))
        var part = self.values_.create_sub_buffer[DType.float32](at, 1)
        _answer_f32(self.ctx, part, f32_ptr(Int(word.unsafe_ptr())), 1, False)
        _ = part^
        return word[0]

    def answered(mut self, first: Int, count: Int, address: Int) raises:
        if count <= 0:
            return
        var part = self.values_.create_sub_buffer[DType.float32](first, count)
        _answer_f32(self.ctx, part, f32_ptr(address), count, self.there)
        _ = part^

    def ordered(mut self, first: Int, count: Int) raises -> List[Float32]:
        var part = self.values_.create_sub_buffer[DType.float32](first, count)
        self.line = self.ctx.enqueue_create_buffer[DType.float32](count)
        _sort_segments(self.ctx, part, self.line, 1, count)  # (waits)
        _ = part^
        if self.there:
            return List[Float32]()
        var got = List[Float32](unsafe_uninit_length=count)
        self.ctx.enqueue_copy(dst_ptr=f32_ptr(Int(got.unsafe_ptr())), src_buf=self.line)
        self.ctx.synchronize()
        return got^

    def ended(mut self, total: Int, method: Int, alpha: Float32, estimate: Float32, bias: Float32, accel: Float32, to: Int) raises -> BcaEnds:
        _answer_f32(self.ctx, self.line, f32_ptr(to), total, True)
        return _interval_there(self.ctx, self.line, total, method, alpha, estimate, bias, accel)

    def placed(mut self, count: Int, a: Float32) raises -> Tuple[Int, Int]:
        return device_counts(self.ctx, self.line, count, a, a, 1)

    def beyond(mut self, first: Int, count: Int, below: Float32, above: Float32) raises -> Tuple[Int, Int]:
        var part = self.values_.create_sub_buffer[DType.float32](first, count)
        var counts = device_counts(self.ctx, part, count, below, above, 0)
        _ = part^
        return counts

    def moments(mut self, first: Int, count: Int) raises -> Tuple[Float32, Float32]:
        var part = self.values_.create_sub_buffer[DType.float32](first, count)
        var made = device_bca_moments(self.ctx, part, count)
        _ = part^
        return (made.num, made.den)

    def error(mut self, first: Int, count: Int) raises -> Float32:
        var part = self.values_.create_sub_buffer[DType.float32](first, count)
        var made = device_standard_error(self.ctx, part, count)
        _ = part^
        return made
