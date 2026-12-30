# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Feature partitions for the QN objective's X-transpose times dZ.

Each output cell keeps the one-device chain: the tile order of
`glm/impl/qn/qn_tiled_multi.mojo` `qntm_tiled_into` (QNTM_ROWS row tiles,
then the pinned STATS_TPB fold of the tile partials), the order IDENTICAL's
one-device gradient takes at every C (`linear_bwd`, `enqueue_tiled`). A cell
reads only its own column of X, so packing a column range onto a device and
running the same call there stores the same words: a plan of any size gives
the bits of one device. The forward, the loss, the bias gradient, the
regularization and the optimizer stay on the root.

Lane ne2-i-j (2026-11-07, plan row N453): the shards used the STATS_TPB
256-chain kernels (`xty_kernel`, `xtdz_multi_kernel`), an order no
IDENTICAL one-device gradient takes any more, and `linear_bwd` skipped this
dispatcher whenever the C > 1 tile order applied while binary fits never
reached `linear_bwd` at all (`enqueue_tiled`), so `devices=` ran every GLM on
one device. Now both objectives call it and the shards run the tile order.
BITS: one-device fits are unchanged; multi-device GLM fits equal them.
"""
from core.device_plan import DevicePlan, device_plan_current
from std.os import getenv
from max.gpu.host import DeviceContext, DeviceBuffer
from core.driver_device_ctx import driver_device_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.multi_gpu import peer_clone, copy_columns_kernel, transfer_queued
from glm.impl.qn.qn_tiled_rule import qntm_ws_floats
from glm.impl.qn.qn_tiled_multi import qntm_tiled_into

#: The device-range refusal: the IDENTICAL library keeps its old words; `fast` names the range only.
comptime _GLM_DEVICE_RANGE_TEXT = (
    "parallel GLM requires IDENTICAL and 1..64 devices" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "parallel GLM requires 1..64 devices"
)

@fieldwise_init
struct GradientColumnShard(Movable):
    var ctx: DeviceContext
    var x: DeviceBuffer[DType.float32]
    var dz: DeviceBuffer[DType.float32]
    var output: DeviceBuffer[DType.float32]
    # the tile partials of this shard's cells (`qntm_ws_floats`)
    var ws: DeviceBuffer[DType.float32]
    var first: Int
    var width: Int

    def __deinit__(deinit self):
        _ = self.x^
        _ = self.dz^
        _ = self.output^
        _ = self.ws^
        try:
            self.ctx.synchronize()
        except:
            pass
        _ = self.ctx^


def glm_device_plan() raises -> DevicePlan:
    """The GLM family's device plan, read once at a family entry
    (plan MULTI_GPU_ENCAPSULATION_20261103 (git history)). Its `setting` is what
    `device_plan_setting("MOJOLEARN_GLM_DEVICE_COUNT")` returned, so
    `gradient_columns` tests the same text as before."""
    return device_plan_current("MOJOLEARN_GLM_DEVICE_COUNT", "")


def gradient_columns(
    dplan: DevicePlan,
    ctx: DeviceContext, mut output: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32], mut dz: DeviceBuffer[DType.float32],
    rows: Int, columns: Int, classes: Int,
    mut shards: List[GradientColumnShard],
) raises -> Bool:
    """The GLM gradient dispatcher: False (the caller's single-device route
    runs) when the plan is single (`DevicePlan.single()`: setting "" or "1"),
    else `output[c + C * j]` = the un-scaled `X^T dZ` cell in the tile order,
    computed over column shards, one per device, and True. Synchronous.

    `shards` is the objective's, empty until its first gradient: X, which no
    evaluation writes, is packed and sent to the devices once a fit; every
    gradient sends dZ alone, into the buffers it was first given."""
    if dplan.single():
        return False
    if len(shards) == 0:
        _gradient_shards(dplan, ctx, x, len(dz), rows, columns, classes, shards)
    ctx.synchronize()  # dZ is written: a copy may run on its device's own queue
    for rank in range(len(shards)):  # driver-loop: over the plan's device shards
        transfer_queued(ctx, shards[rank].ctx, dz, shards[rank].dz)
    ctx.synchronize()  # one wait for every device's copy
    for rank in range(len(shards)):  # driver-loop: over the plan's device shards
        ref shard = shards[rank]
        # the one-device tile order over this shard's packed columns: cell
        # `c + C * (j - first)` here is cell `c + C * j` of the full call
        qntm_tiled_into(shard.ctx, shard.output, shard.x, shard.dz, shard.ws, rows, shard.width, classes)
    var places = List[DeviceBuffer[DType.float32]](capacity=len(shards))
    for rank in range(len(shards)):  # driver-loop: over the plan's device shards
        ref shard = shards[rank]
        shard.ctx.synchronize()
        places.append(output.create_sub_buffer[DType.float32](shard.first * classes, shard.width * classes))
        transfer_queued(shard.ctx, ctx, shard.output, places[rank])
    for rank in range(len(shards)):  # driver-loop: over the plan's device shards (every copy is under way)
        shards[rank].ctx.synchronize()
    ctx.synchronize()
    _ = places^  # the copies above run on the root's queue: past its wait
    return True


def _gradient_shards(
    dplan: DevicePlan, ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], dz_words: Int,
    rows: Int, columns: Int, classes: Int, mut shards: List[GradientColumnShard],
) raises:
    """The column shards of a fit, one a device: its columns of X there, and
    room for dZ (`dz_words`), its cells and their tile partials. Waits."""
    var value = dplan.setting
    var count = Int(value)
    # fast-refusals (2026-12-07): the refusal outside IDENTICAL is gone; the
    # device-range refusal keeps its IDENTICAL words unchanged. Each owner runs
    # `qntm_tiled_into` over its own feature columns; no cell combines owners.
    if count < 1 or count > 64:
        raise Error(String(_GLM_DEVICE_RANGE_TEXT))
    var active = min(count, columns)
    if active < 1:
        raise Error("parallel GLM needs features")
    ctx.synchronize()
    for rank in range(active):  # driver-loop: over the plan's device shards
        var first = columns * rank // active
        var width = columns * (rank + 1) // active - first
        var cells = rows * width
        var source = first
        var packed = ctx.enqueue_create_buffer[DType.float32](cells)
        ctx.enqueue_function[copy_columns_kernel[False]](x.unsafe_ptr(), packed.unsafe_ptr(),
            Int32(columns), Int32(source), Int32(width), Int32(cells),
            grid_dim=((cells + 255) // 256, 1, 1), block_dim=(256, 1, 1))
        ctx.synchronize()
        var device = driver_device_ctx(dplan, rank)
        var local_x = peer_clone(ctx, device, packed)
        var local_dz = device.enqueue_create_buffer[DType.float32](dz_words)
        var out = device.enqueue_create_buffer[DType.float32](width * classes)
        var ws = device.enqueue_create_buffer[DType.float32](max(1, qntm_ws_floats(rows, width * classes)))
        device.synchronize()
        _ = packed^  # past the target device's drain: the peer copy runs on its queue (lane w697c)
        shards.append(GradientColumnShard(device^, local_x^, local_dz^, out^, ws^, first, width))
