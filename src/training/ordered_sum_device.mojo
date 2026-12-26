# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""parallel_training.ordered_sum_gradients AND cross_vendor.ordered_fold ON THE DEVICE (lane w923, 2026-12-25). Every
tensor is a host address, uploaded, or a hand-off word (core/fold_x_word.mojo), copied on the device; every answer the
same (core/lent_io.mojo).

What the ordered sum's GPU column did before: every shard copied into one [shards, count] block on the host, that block and
the running total read by a host pass for a value that is not finite, and two folds, each with its own upload, download and
wait. Here the same steps run where the words are: the shards 1 .. S - 2 folded into shard 0 in groups of at most
HPD_FOLD_STAGE elements (one launch each, the fold kernel of core/hotpath_device.mojo), each group scanned before its fold,
the last shard scanned, the running total scanned, the last shard folded. Per element the recurrence and the shard order are
the old ones, so the bits are too; the refusals name the index they named (training/ordered_gradient_sum_host.mojo). State:
none."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.device_scan import device_first_nonfinite
from core.fold_x_device import fold_x_fill
from core.hotpath_device import (
    HPD_FOLD_STAGE, HPD_TPB, _blocks, _ordered_fold_kernel, device_ordered_fold_f32,
)
from core.lent_io import is_lent_word, lent_land, lent_out
from core.neural_context import process_ctx

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _refuse(ctx: DeviceContext, mut words: DeviceBuffer[DType.float32], n: Int, before: Int, count: Int,
            total: Bool) raises:
    """The refusal of ordered_gradient_sum_host.mojo `_ogs_refuse_nonfinite` for `n` words that start at flat index `before`
    of the [shards, count] block (`total`: the running total)."""
    var at = device_first_nonfinite(ctx, words, n)
    if at < 0:
        return
    var flat = before + at
    if not total and flat >= 2 * count:
        flat = count + flat % count
    raise Error("mojolearn samba ops: non-finite accumulate parts at flat index " + String(flat))


def _shard(ctx: DeviceContext, dst: DeviceBuffer[DType.float32], at: Int, items: List[Int], counts: List[Int],
           shard: Int) raises:
    """Shard `shard`'s tensors into `dst` from element `at`, one enqueued copy each."""
    var place = at
    for j in range(len(counts)):  # driver-loop: over this shard's gradient tensors
        if counts[j] > 0:
            var part = dst.create_sub_buffer[DType.float32](place, counts[j])
            fold_x_fill(ctx, part, items[shard * len(counts) + j], counts[j])
            _ = part^  # the queued copy holds its own reference
        place += counts[j]


def ordered_sum_device(items: List[Int], counts: List[Int], shards: Int, count: Int, outs: List[Int]) raises:
    """The ordered sum over `shards` shards of the tensors at `items` (shard after shard, `counts` elements each, `count` in
    all) into `outs`, one address word a tensor. `shards` 1: the tensors' copies. Waits."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    var total = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
    _shard(ctx, total, 0, items, counts, 0)
    if shards > 1 and count > 0:
        _refuse(ctx, total, count, 0, count, False)
        var middle = shards - 2
        var group = max(1, min(middle, HPD_FOLD_STAGE // count))
        var stage = ctx.enqueue_create_buffer[DType.float32](group * count)
        var first = 0
        while first < middle:  # driver-loop: over groups of shards in logical order (one launch each)
            var here = min(group, middle - first)
            for k in range(here):  # driver-loop: over this group's shards
                _shard(ctx, stage, k * count, items, counts, 1 + first + k)
            _refuse(ctx, stage, here * count, (1 + first) * count, count, False)
            ctx.enqueue_function[_ordered_fold_kernel](
                total.unsafe_ptr(), stage.unsafe_ptr(), Int32(here), Int32(count), grid_dim=_blocks(count),
                block_dim=HPD_TPB,
            )
            first += here
        _shard(ctx, stage, 0, items, counts, shards - 1)
        _refuse(ctx, stage, count, (shards - 1) * count, count, False)
        if middle > 0:
            _refuse(ctx, total, count, 0, count, True)
        ctx.enqueue_function[_ordered_fold_kernel](
            total.unsafe_ptr(), stage.unsafe_ptr(), Int32(1), Int32(count), grid_dim=_blocks(count), block_dim=HPD_TPB,
        )
        ctx.synchronize()
        _ = stage^  # read by the launches above: named after the wait
    var at = 0
    for j in range(len(counts)):  # driver-loop: over the owned folded output tensors
        if counts[j] > 0:
            var part = total.create_sub_buffer[DType.float32](at, counts[j])
            var dst = _F32P(unsafe_from_address=outs[j])
            if is_lent_word(outs[j]):
                var there = lent_out(ctx, dst, counts[j])
                ctx.enqueue_copy(dst_buf=there, src_buf=part)
                _ = there^
            else:
                lent_land(ctx, dst, part)
            _ = part^
        at += counts[j]
    ctx.synchronize()
    _ = total^  # read by the copies above: named after the wait


def ordered_fold_lent(total: Int, first: Int, table: Int, shards: Int, n: Int) raises:
    """ordered_fold where an array was lent: the prefix (or the first gradient) at `first` into the answer's device words
    `total`, then the fold of the `shards` buffers of `table` over them. Waits."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    var there = lent_out(ctx, _F32P(unsafe_from_address=total), n)
    fold_x_fill(ctx, there, first, n)
    if shards > 0:
        device_ordered_fold_f32(ctx, total, table, shards, n)
    ctx.synchronize()
    _ = there^
