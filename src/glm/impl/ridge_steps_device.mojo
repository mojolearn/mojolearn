# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LF_STEPS on the device: glm/impl/ridge_steps.mojo's body, a thread block a target. X and y are read where they lie (a
slot's word is copied device to device); the coefficients and the iterations come home. A launch runs at most
`STEP_BUDGET` steps, then one word a target says whether another is needed."""
from std.atomic import Atomic
from std.math import ceildiv
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_room import device_room
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill
from core.hostptr import f32_ptr, f64_ptr, i32_ptr
from glm.impl.ridge_steps import (
    IP, RIDGE_STEPS_SAGA, STEP_BUDGET, STEP_DONE, STEP_EPOCHS, STEP_HEAD, ridge_sag_team, ridge_step_size, row_square,
    step_words,
)
from solver.impl.cd_selection import cd_seed_word
from x_decomp.ops import FP, fd
from x_linear.team import LINEAR_TPB, TEAM_SLOTS, device_team


def ridge_row_square_kernel(x: FP, top: IP, n: Int32, d: Int32):
    """`top[0]` the word of the largest squared row norm: a row a thread, one integer maximum (the word order of numbers
    that are not negative is their order)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        _ = Atomic.max(top, bitcast[DType.int32](row_square(x, i * Int(d), Int(d))))


def ridge_sag_kernel(x: FP, y: FP, words: FP, state: IP, slots: FP, n: Int32, d: Int32, targets: Int32, saga: Int32,
                     step: Float32, lam: Float32, tol: Float32, max_iter: Int32, seed: Int32, first: Int64, last: Int64):
    """Block t: steps first .. last - 1 of target t."""
    var t = Int(block_idx.x)
    if t >= Int(targets):
        return
    var team = device_team(slots.unsafe_offset(t * TEAM_SLOTS), 0, 0, 0)
    ridge_sag_team(
        team, x, y, t, Int(targets), words.unsafe_offset(t * step_words(Int(n), Int(d))),
        state.unsafe_offset(t * (STEP_HEAD + Int(n))), Int(n), Int(d), saga != Int32(0), step, lam, tol, Int(max_iter),
        Int(seed), Int(first), Int(last),
    )


#: a member's words of `ridge_sag_members_kernel`: numbers [step, lam, tol], limits [max_iter, seed word]
comptime STEPS_NUMBERS = 3
comptime STEPS_LIMITS = 2


def ridge_sag_members_kernel(x: FP, y: FP, words: FP, state: IP, slots: FP, numbers: FP, limits: IP, n: Int32, d: Int32,
                             targets: Int32, members: Int32, saga: Int32, first: Int64, last: Int64):
    """Block t + targets m (lane w1443): steps first .. last - 1 of target t with member m's numbers and limits, as
    `ridge_sag_kernel`'s block t with its own. A member past its max_iter is done and runs nothing."""
    var b = Int(block_idx.x)
    if b >= Int(targets) * Int(members):
        return
    var m = b // Int(targets)
    var t = b - m * Int(targets)
    var team = device_team(slots.unsafe_offset(b * TEAM_SLOTS), 0, 0, 0)
    var own = numbers.unsafe_offset(m * STEPS_NUMBERS)
    var most = limits.unsafe_offset(m * STEPS_LIMITS)
    ridge_sag_team(
        team, x, y, t, Int(targets), words.unsafe_offset(b * step_words(Int(n), Int(d))),
        state.unsafe_offset(b * (STEP_HEAD + Int(n))), Int(n), Int(d), saga != Int32(0), own.unsafe_load(0),
        own.unsafe_load(1), own.unsafe_load(2), Int(most.unsafe_load(0)), Int(most.unsafe_load(1)), Int(first), Int(last),
    )


# TOMBSTONE: Ridge(solver='cd') `ridge_cd_kernel` deleted 2026-12-31 by lane w1289d; code recoverable at
# lane/w1289d@9b7ecb0348 (docs/TOMBSTONES.md "Ridge solver='cd'").
# Restore: git show 9b7ecb0348:src/glm/impl/ridge_steps_device.mojo (never reached main: no patch)


def ridge_steps_device(ctx: DeviceContext, method: Int, x: Int, y: Int, coef: Int, iterations: Int, n: Int, d: Int,
                       targets: Int, max_iter: Int, seed: Int, alpha: Float32, tol: Float32) raises:
    """LF_STEPS (glm/linear_fit_types.mojo says what each address holds)."""
    var head = STEP_HEAD + n
    var words = ctx.enqueue_create_buffer[DType.float32](targets * step_words(n, d))
    var state = ctx.enqueue_create_buffer[DType.int32](targets * head)
    var slots = ctx.enqueue_create_buffer[DType.float32](targets * TEAM_SLOTS)
    enqueue_fill(ctx, words, Float32(0))
    enqueue_fill(ctx, state, Int32(0))
    enqueue_fill(ctx, slots, Float32(0))
    var home = ctx.enqueue_create_host_buffer[DType.int32](targets * STEP_HEAD)  # a target's head, never its rows
    var dx = ctx.enqueue_create_buffer[DType.float32](n * d)
    var dy = ctx.enqueue_create_buffer[DType.float32](n * targets)
    fold_x_fill(ctx, dx, x, n * d)
    fold_x_fill(ctx, dy, y, n * targets)
    var top = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, top, Int32(0))
    ctx.enqueue_function[ridge_row_square_kernel](
        dx.unsafe_ptr(), top.unsafe_ptr(), Int32(n), Int32(d), grid_dim=ceildiv(n, 256), block_dim=256,
    )
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=top)
    ctx.synchronize()
    _ = top^
    var lam = fd(alpha, Float32(n))
    var step = ridge_step_size(bitcast[DType.float32](home.unsafe_ptr().unsafe_load(0)), lam, n, method == RIDGE_STEPS_SAGA)
    var first = 0
    var last_step = n * max_iter
    var running = True
    var heads = List[DeviceBuffer[DType.int32]](capacity=targets)  # the targets' state words, viewed once
    for t in range(targets):  # driver-loop: over the targets
        heads.append(state.create_sub_buffer[DType.int32](t * head, STEP_HEAD))
    while running:  # driver-loop: over the launches of at most STEP_BUDGET steps
        var last = min(first + STEP_BUDGET, last_step)
        ctx.enqueue_function[ridge_sag_kernel](
            dx.unsafe_ptr(), dy.unsafe_ptr(), words.unsafe_ptr(), state.unsafe_ptr(), slots.unsafe_ptr(), Int32(n),
            Int32(d), Int32(targets), Int32(1) if method == RIDGE_STEPS_SAGA else Int32(0), step, lam, tol,
            Int32(max_iter), cd_seed_word(seed), Int64(first), Int64(last), grid_dim=targets, block_dim=LINEAR_TPB,
        )
        first = last
        running = False
        for t in range(targets):  # driver-loop: over the targets (their state's first words home)
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr() + t * STEP_HEAD, src_buf=heads[t])
        ctx.synchronize()
        for t in range(targets):  # small-loop(the targets)
            if home.unsafe_ptr().unsafe_load(t * STEP_HEAD + STEP_DONE) == Int32(0):
                running = True
    for t in range(targets):  # driver-loop: over the targets (their coefficients home)
        var own = words.create_sub_buffer[DType.float32](t * step_words(n, d), d)
        ctx.enqueue_copy(dst_ptr=f32_ptr(coef + 4 * t * d), src_buf=own)
        i32_ptr(iterations)[unsafe_offset=t] = home.unsafe_ptr().unsafe_load(t * STEP_HEAD + STEP_EPOCHS)
    ctx.synchronize()
    _ = words^
    _ = heads^
    _ = state^
    _ = slots^
    _ = home^
    _ = dx^
    _ = dy^


def ridge_steps_members_device(ctx: DeviceContext, method: Int, x: Int, y: Int, coefs: Int, iterations: Int, limits: Int,
                               numbers: Int, n: Int, d: Int, targets: Int, members: Int) raises:
    """LF_STEPS_MEMBERS (glm/linear_fit_types.mojo says what each address holds; lane w1443): `ridge_steps_device` of
    several members over one X and Y. A thread block a (member, target) in every launch, each with its member's alpha,
    tol, max_iter and seed: what a block runs, and on which words, is what the lone fit's block of that target runs, and
    it reads no word another writes, so a member's words are its lone fit's. X, Y and the largest row norm are made once;
    a launch's waits are the longest member's. A member that is done runs nothing. The blocks go in queues the device's
    room holds (core/device_room.mojo), one member at least."""
    var head = STEP_HEAD + n
    var wide = step_words(n, d)
    var coef_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=coefs)
    var limit_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=limits)
    var number_at = f64_ptr(numbers)
    var dx = ctx.enqueue_create_buffer[DType.float32](n * d)
    var dy = ctx.enqueue_create_buffer[DType.float32](n * targets)
    fold_x_fill(ctx, dx, x, n * d)
    fold_x_fill(ctx, dy, y, n * targets)
    var top = ctx.enqueue_create_buffer[DType.int32](1)
    var largest = ctx.enqueue_create_host_buffer[DType.int32](1)
    enqueue_fill(ctx, top, Int32(0))
    ctx.enqueue_function[ridge_row_square_kernel](
        dx.unsafe_ptr(), top.unsafe_ptr(), Int32(n), Int32(d), grid_dim=ceildiv(n, 256), block_dim=256,
    )
    ctx.enqueue_copy(dst_buf=largest, src_buf=top)
    ctx.synchronize()
    _ = top^
    var bound = bitcast[DType.float32](largest.unsafe_ptr().unsafe_load(0))
    var saga = method == RIDGE_STEPS_SAGA
    var per = max(device_room(ctx, members, 4 * targets * (wide + head + TEAM_SLOTS)), 1)
    var from_member = 0
    while from_member < members:  # driver-loop: over the queues of members that the device's room holds
        var count = min(per, members - from_member)
        var blocks = count * targets
        var words = ctx.enqueue_create_buffer[DType.float32](blocks * wide)
        var state = ctx.enqueue_create_buffer[DType.int32](blocks * head)
        var slots = ctx.enqueue_create_buffer[DType.float32](blocks * TEAM_SLOTS)
        enqueue_fill(ctx, words, Float32(0))
        enqueue_fill(ctx, state, Int32(0))
        enqueue_fill(ctx, slots, Float32(0))
        var home = ctx.enqueue_create_host_buffer[DType.int32](blocks * STEP_HEAD)
        # the members' own numbers and limits, as `ridge_steps_device` makes them of its request
        var own = ctx.enqueue_create_host_buffer[DType.float32](count * STEPS_NUMBERS)
        var most = ctx.enqueue_create_host_buffer[DType.int32](count * STEPS_LIMITS)
        ctx.synchronize()
        var last_step = 0
        for k in range(count):  # driver-loop: over the queue's members (their five words)
            var m = from_member + k
            var lam = fd(Float32(number_at.unsafe_load(2 * m)), Float32(n))
            own.unsafe_ptr().unsafe_store(k * STEPS_NUMBERS, ridge_step_size(bound, lam, n, saga))
            own.unsafe_ptr().unsafe_store(k * STEPS_NUMBERS + 1, lam)
            own.unsafe_ptr().unsafe_store(k * STEPS_NUMBERS + 2, Float32(number_at.unsafe_load(2 * m + 1)))
            most.unsafe_ptr().unsafe_store(k * STEPS_LIMITS, Int32(limit_at[unsafe_offset=2 * m]))
            most.unsafe_ptr().unsafe_store(k * STEPS_LIMITS + 1, cd_seed_word(limit_at[unsafe_offset=2 * m + 1]))
            last_step = max(last_step, n * limit_at[unsafe_offset=2 * m])
        var own_there = ctx.enqueue_create_buffer[DType.float32](count * STEPS_NUMBERS)
        var most_there = ctx.enqueue_create_buffer[DType.int32](count * STEPS_LIMITS)
        ctx.enqueue_copy(dst_buf=own_there, src_buf=own)
        ctx.enqueue_copy(dst_buf=most_there, src_buf=most)
        var heads = List[DeviceBuffer[DType.int32]](capacity=blocks)  # the blocks' state words, viewed once
        for b in range(blocks):  # driver-loop: over the queue's (member, target) blocks
            heads.append(state.create_sub_buffer[DType.int32](b * head, STEP_HEAD))
        # a launch's steps (where the loop is cut changes no word). On Apple fewer with more blocks: the launch then ends
        # in time for a display's watchdog however many blocks stand one behind another
        var budget = STEP_BUDGET
        comptime if TARGET_HAS_APPLE_GPU:
            budget = max(STEP_BUDGET // blocks, 1)
        var first = 0
        var running = True
        while running:  # driver-loop: over the launches of at most `budget` steps
            var last = min(first + budget, last_step)
            ctx.enqueue_function[ridge_sag_members_kernel](
                dx.unsafe_ptr(), dy.unsafe_ptr(), words.unsafe_ptr(), state.unsafe_ptr(), slots.unsafe_ptr(),
                own_there.unsafe_ptr(), most_there.unsafe_ptr(), Int32(n), Int32(d), Int32(targets), Int32(count),
                Int32(1) if saga else Int32(0), Int64(first), Int64(last), grid_dim=blocks, block_dim=LINEAR_TPB,
            )
            first = last
            running = False
            for b in range(blocks):  # driver-loop: over the blocks (their state's first words home)
                ctx.enqueue_copy(dst_ptr=home.unsafe_ptr() + b * STEP_HEAD, src_buf=heads[b])
            ctx.synchronize()
            for b in range(blocks):  # small-loop(the queue's members times the targets)
                if home.unsafe_ptr().unsafe_load(b * STEP_HEAD + STEP_DONE) == Int32(0):
                    running = True
        for b in range(blocks):  # driver-loop: over the blocks (their coefficients home)
            var k = b // targets
            var t = b - k * targets
            var found = words.create_sub_buffer[DType.float32](b * wide, d)
            ctx.enqueue_copy(dst_ptr=f32_ptr(coef_at[unsafe_offset=from_member + k] + 4 * t * d), src_buf=found)
            i32_ptr(iterations)[unsafe_offset=(from_member + k) * targets + t] = home.unsafe_ptr().unsafe_load(
                b * STEP_HEAD + STEP_EPOCHS)
        ctx.synchronize()
        _ = words^
        _ = heads^
        _ = state^
        _ = slots^
        _ = home^
        _ = own^
        _ = most^
        _ = own_there^
        _ = most_there^
        from_member += count
    _ = dx^
    _ = dy^
    _ = largest^
