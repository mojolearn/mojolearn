# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE ITERATION'S SCORE ON THE DEVICE (lane w1068; gbdt/stage_scorer.mojo, the rule): the response a scorer reads made
from the raw scores the stage driver holds, by the links of the fitted model's own predict, predict_proba and
decision_function (gbdt/models/kernel/resident_link.mojo, gbdt/binary_prediction.mojo), into the slot the metric's
program reads. No row comes home. The host twin: gbdt/host/stage_score_host.mojo.

Launches per side and iteration: a gather of the sampled rows (only where the training rows are a sample, or the
scorer's positive class is the first of two), the link (none where the response is the raw score itself), one copy into
the slot; then the metric's own. One thread a row or a (plane, row)."""
from max.gpu import block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fold_x_device import fold_x_emit
from gbdt.binary_prediction import binary_prediction_kernel
from gbdt.models.binary_link_body import binary_positive
from gbdt.models.kernel.resident_link import (
    LINK_BLOCK, LINK_SOFTMAX, exp_link_kernel, pinned_codes_link_kernel, raw_pinned_link_kernel, resident_link_kernel,
)
from gbdt.stage_scorer import (
    STAGE_RESPONSE_CODES, STAGE_RESPONSE_DECISION, STAGE_RESPONSE_PROBA, STAGE_RESPONSE_VALUE, StageScorer,
)

comptime _SCORE_MAX_BLOCKS = 65535


def stage_rows_kernel[sampled: Bool](
    raw: MutPointer[Float32, MutAnyOrigin],
    picked: MutPointer[UInt32, MutAnyOrigin],
    n_rows_in: Int32,
    planes_in: Int32,
    count_in: Int32,
    sign: Float32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """`dst[d * count + j]` = sign * raw[d * n_rows + picked[j]] (with `sampled` False, row j), one (plane, row) a
    thread, grid-stride. The largest index written is planes * count - 1; sign is 1 or -1 (exact)."""
    var n = Int(n_rows_in)
    var count = Int(count_in)
    var cells = Int(planes_in) * count
    var i = Int(block_idx.x) * LINK_BLOCK + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * LINK_BLOCK
    while i < cells:
        var d = i // count
        var row = i - d * count
        comptime if sampled:
            row = Int(picked.unsafe_load(row))
        dst.unsafe_store(i, raw.unsafe_load(d * n + row) * sign)
        i += stride


def stage_positive_kernel(
    raw: MutPointer[Float32, MutAnyOrigin],
    count_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """Each row's probability of the second of two classes (`binary_positive`), one row a thread, grid-stride."""
    var count = Int(count_in)
    var i = Int(block_idx.x) * LINK_BLOCK + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * LINK_BLOCK
    while i < count:
        dst.unsafe_store(i, binary_positive(raw.unsafe_load(i)))
        i += stride


def _score_blocks(cells: Int) -> Int:
    return max(1, min((cells + LINK_BLOCK - 1) // LINK_BLOCK, _SCORE_MAX_BLOCKS))


struct StageScoreDevice(Movable):
    """The buffers of a fit's scores, made once per fit with a scorer: the sampled rows' numbers, the gathered raw
    scores, the response before it is copied into the slot, and the two words `resident_link_kernel`'s other forms
    write."""
    var picked: DeviceBuffer[DType.uint32]
    var gathered: DeviceBuffer[DType.float32]
    var answer: DeviceBuffer[DType.float32]
    var no_u64: DeviceBuffer[DType.uint64]
    var no_i64: DeviceBuffer[DType.int64]
    var centre: Float32  # the starting scores' centre, which decision_function subtracts

    def __init__(out self, ctx: DeviceContext, scorer: StageScorer, planes: Int, centre: Float32) raises:
        var rows = max(max(scorer.rows(False), scorer.rows(True)), 1)
        var sampled = len(scorer.picked)
        self.picked = ctx.enqueue_create_buffer[DType.uint32](max(sampled, 1))
        self.gathered = ctx.enqueue_create_buffer[DType.float32](planes * rows)
        self.answer = ctx.enqueue_create_buffer[DType.float32](max(scorer.train.cols, 1) * rows)
        self.no_u64 = ctx.enqueue_create_buffer[DType.uint64](1)
        self.no_i64 = ctx.enqueue_create_buffer[DType.int64](1)
        self.centre = centre
        if sampled > 0:
            ctx.enqueue_copy(dst_buf=self.picked, src_ptr=scorer.picked.unsafe_ptr())
        ctx.synchronize()  # the upload reads the scorer's list

    def score(mut self, ctx: DeviceContext, mut scorer: StageScorer, held: Bool, raw: DeviceBuffer[DType.float32],
              n_rows: Int, planes: Int) raises -> Float64:
        """The scorer over a side at the raw scores `raw` (`planes` planes of `n_rows`): its response written, then its
        metric. Twice an iteration at most."""
        var count = scorer.rows(held)
        var sampled = not held and len(scorer.picked) > 0
        var sign = scorer.scorer.sign() if scorer.kind == STAGE_RESPONSE_DECISION else Float32(1.0)
        var source = raw.copy()  # (handles)
        var point = raw.copy()
        if sampled:
            ctx.enqueue_function[stage_rows_kernel[True]](
                source.unsafe_ptr(), self.picked.unsafe_ptr(), Int32(n_rows), Int32(planes), Int32(count), sign,
                self.gathered.unsafe_ptr(), grid_dim=_score_blocks(planes * count), block_dim=LINK_BLOCK,
            )
            point = self.gathered.copy()
        elif sign < Float32(0.0):
            ctx.enqueue_function[stage_rows_kernel[False]](
                source.unsafe_ptr(), self.picked.unsafe_ptr(), Int32(n_rows), Int32(planes), Int32(count), sign,
                self.gathered.unsafe_ptr(), grid_dim=_score_blocks(planes * count), block_dim=LINK_BLOCK,
            )
            point = self.gathered.copy()
        var cols = scorer.train.cols
        var many = scorer.classes > 2
        var blocks = _score_blocks(count)
        var linked = True
        if scorer.kind == STAGE_RESPONSE_VALUE:
            if scorer.exponential:
                ctx.enqueue_function[exp_link_kernel](
                    point.unsafe_ptr(), self.answer.unsafe_ptr(), Int32(count), Int32(1), grid_dim=blocks,
                    block_dim=LINK_BLOCK,
                )
            else:
                linked = False
        elif scorer.kind == STAGE_RESPONSE_CODES:
            var codes = self.answer.create_sub_buffer[DType.int32](0, count)  # int32 codes in the four-byte words
            if many:
                ctx.enqueue_function[pinned_codes_link_kernel](
                    point.unsafe_ptr(), codes.unsafe_ptr(), Int32(count), Int32(planes), grid_dim=blocks,
                    block_dim=LINK_BLOCK,
                )
            else:
                ctx.enqueue_function[binary_prediction_kernel[False, DType.int32]](
                    point.unsafe_ptr(), codes.unsafe_ptr(), Int32(count), grid_dim=(count + 255) // 256, block_dim=256,
                )
        elif scorer.kind == STAGE_RESPONSE_PROBA:
            if many:
                ctx.enqueue_function[resident_link_kernel](
                    point.unsafe_ptr(), self.answer.unsafe_ptr(), self.no_u64.unsafe_ptr(), self.no_i64.unsafe_ptr(),
                    Int32(count), Int32(planes), Int32(LINK_SOFTMAX), Int32(0), Int32(0), grid_dim=blocks,
                    block_dim=LINK_BLOCK,
                )
            else:
                ctx.enqueue_function[stage_positive_kernel](
                    point.unsafe_ptr(), Int32(count), self.answer.unsafe_ptr(), grid_dim=blocks, block_dim=LINK_BLOCK,
                )
        elif many:
            ctx.enqueue_function[raw_pinned_link_kernel](
                point.unsafe_ptr(), self.answer.unsafe_ptr(), Int32(count), Int32(planes), self.centre,
                grid_dim=blocks, block_dim=LINK_BLOCK,
            )
        else:
            linked = False
        # into the slot the metric reads (device to device), or home for a store that is not published; it waits, so
        # the metric's own context reads finished words
        var word = scorer.held.response() if held else scorer.train.response()
        if linked:
            fold_x_emit(ctx, self.answer, word, cols * count)
        else:
            fold_x_emit(ctx, point, word, cols * count)
        _ = point^  # past the wait
        _ = source^
        return scorer.value(held)
