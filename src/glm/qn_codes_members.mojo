# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""QN_NATIVE_CODES_MEMBERS on a device (lane w1445): the class codes several LogisticRegression members say of one set of
rows (glm/qn_members_types.mojo `QnCodesMembers`; core/abi/abi_members.mojo THE SCORES).

EACH MODEL'S CODES ARE ITS LONE QUERY'S (glm/estimator.mojo `qn_predict_binary_host`, `qn_predict_multiclass_host`): the rows
and their finite word are there once and no model's words enter them; a model has the lone decision launch and the lone code
launch over them (glm/qn_infer.mojo `qn_scores_into`, `qn_codes_launch`) and its own buffers.

ONE WAIT for the models the device's room holds at once (core/device_room.mojo); the count changes no word, for no model reads
another's. NOT SERVED (1): an Apple image, where no witness guards these launches and a longer queue could lose one to a cut
command buffer and say nothing (x_linear/witness.mojo). State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import unsafe_memcpy

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_room import device_room
from core.fold_x_device import fold_x_fill
from glm.qn_infer import qn_codes_launch, qn_scores_into, qn_x_status
from glm.qn_members_types import QnCodesMembers

comptime _Request = MutPointer[QnCodesMembers, MutUntrackedOrigin]


def qn_codes_members_device(ctx: DeviceContext, request: _Request) raises -> Int:
    """The entry (the module note): 0, every model's codes written, or `finite` set; 1, nothing written."""
    comptime if TARGET_HAS_APPLE_GPU:
        return 1
    var n = request[].rows
    var d = request[].features
    var count = len(request[].coefficients)
    if n < 1 or d < 1 or count < 1:
        raise Error("qn_codes_members: rows, columns and a model are required")
    var item = 0
    for m in range(count):  # small-loop(the models: their sizes, for the room)
        var targets = max(request[].targets[m], 1)
        item = max(item, 4 * (n * targets + (d + 1) * targets + 2 * n))
    request[].codes = List[Int64](length=n * count, fill=Int64(0))
    var status = List[Int32](length=1, fill=Int32(0))
    var x = ctx.enqueue_create_buffer[DType.float32](n * d)
    fold_x_fill(ctx, x, request[].x, n * d)  # host rows, or a slot's
    var dstat = qn_x_status(ctx, x, n * d, Int(status.unsafe_ptr()))
    var per = max(device_room(ctx, count, item), 1)
    var first = 0
    while first < count:  # driver-loop: over the runs of models the device's room holds
        var last = min(first + per, count)
        var held = List[DeviceBuffer[DType.float32]](capacity=2 * (last - first))
        var codes = ctx.enqueue_create_buffer[DType.int64](n * (last - first))
        var home = ctx.enqueue_create_host_buffer[DType.int64](n * (last - first))
        try:
            for m in range(first, last):  # driver-loop: over the run's models (each its own launches, no wait)
                var targets = request[].targets[m] if request[].targets[m] > 2 else 1
                var width = d + (1 if request[].intercept[m] else 0)
                # (both buffers before the model's first launch: a device without room refuses with nothing queued over them)
                var scores = ctx.enqueue_create_buffer[DType.float32](n * targets)
                var w = ctx.enqueue_create_buffer[DType.float32](width * targets)
                var block = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=request[].coefficients[m])
                qn_scores_into(ctx, x, block, scores, n, d, request[].intercept[m], targets, w)
                qn_codes_launch(ctx, scores, codes, n * (m - first), n, targets)
                held.append(scores^)
                held.append(w^)
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=codes)
            ctx.synchronize()
        except error:
            # what is queued ends before the buffers it reads are released
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(held)
            _ = len(codes)
            _ = len(home)
            _ = len(x)
            _ = len(dstat)
            _ = len(status)
            raise error^
        request[].waits += 1
        unsafe_memcpy(dest=request[].codes.unsafe_ptr().unsafe_offset(n * first), src=home.unsafe_ptr(),
                      count=n * (last - first))
        _ = len(held)  # read by the launches above
        _ = codes^
        _ = home^
        first = last
    request[].finite = Int(status[0])
    _ = x^
    _ = dstat^
    return 0
