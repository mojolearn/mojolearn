# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LF_GRAM_MEMBERS on a device (lane w1426): the centered-Gram fits of several Ridge members
(glm/gram_members_types.mojo `GramMembers`; core/abi/abi_members.mojo), their launches in ONE queue.

EVERY MEMBER'S WORDS ARE ITS LONE FIT'S (glm/impl/gram_solve.mojo `linear_gram_fit_host`). The launches of a lone fit, in
its order, with the waits it takes in brackets:

    fill X, y; column sums; means; [copy the means home; wait]; leaf Gram; its fold's levels and final; [wait];
    leaf cross; its fold's levels and final; [wait]; equilibrate(alpha); info; Cholesky column 0 .. d-1; trust;
    [copy the verdict home; wait]; forward column 0 .. d-1; backward column d-1 .. 0; unscale; [copy w home; wait]

Here the unbracketed launches run for each member on the same input words, by the same kernels, in the same order; only
the bracketed copies and waits move. A wait changes no word, and a copy home reads words that no later launch of that
member writes (the means, the verdict, w).

WHAT IS MADE ONCE: everything before `equilibrate`, per FOLD GROUP. The members of a group read the same rows and center
alike, and alpha enters at `equilibrate`: the group's sums, means, Gram and cross products are the words each member's
lone fit forms. They are NOT taken from another group's (a fold's Gram is never a whole set's less a block of rows: that
is another summation order, other bits).

WHAT EACH MEMBER HAS: its own solve buffers (`GsSolve`) and w. No kernel body is edited and none takes a member index:
the members are side by side, each in buffers of its own, reading the group's Gram and cross products, which nothing
writes after their folds.

THE WAITS: two for a queue of any number of groups and members (the verdicts; the coefficients), where the lone fits take
five a member. THE FOLDS' LAUNCHES are `core/blocked_moments.mojo` `bm_sum_fold`'s, enqueued here by `_fold_queued` with
their work buffers kept to the queue's wait, where `bm_sum_fold` waits and drops them: the kernels are that file's, the
launch arguments its own (the Ridge verify test of the members' equality with their lone fits holds the two together).

A MEMBER WHOSE FACTOR IS NOT TRUSTED is answered GRAM_MEMBER_ALONE with nothing of its coefficients written. Its lone fit
then takes the second chances of `linear_gram_fit_host` (the float-float Gram, the eigen route), which use the fold's X
as scratch: a group's shared X cannot be given to one member.

THE ROOM (core/device_room.mojo): the groups are enqueued in runs that the device's free memory holds (one at least);
each run is waited for and dropped before the next. WHY THE ANSWER DOES NOT DEPEND ON THE RUN: a member reads its group's
words and its own, and no other's.

ONE DEVICE. Under a plan of several devices the entry answers 1 (not served): the lone fits split their leaves over the
plan (glm/blocked_moments_multi_gpu.mojo). State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.blocked_moments import BmPtr, bm_leaf_cross_kernel, bm_leaf_gram_kernel, bm_sum_final_kernel, bm_sum_level_kernel
from core.blocked_moments_ops import BM_MAX_LEVELS, BM_TILE, BM_TPB, bm_leaf_count
from core.device_plan import DevicePlan
from core.device_room import device_room
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill
from core.hostptr import f32_ptr
from gemm.contract import contract_leaf_size
from glm.gram_members_types import GRAM_MEMBER_ALONE, GRAM_MEMBER_FITTED, GramMembers
from glm.impl.gs_solve import GsSolve
from x_decomp.center_device import col_means_buf, col_sums_pair_buf

comptime _Request = MutPointer[GramMembers, MutUntrackedOrigin]


@always_inline
def _bp(buf: DeviceBuffer[DType.float32]) -> BmPtr:
    # the address form core/blocked_moments.mojo passes to its kernels
    return BmPtr(unsafe_from_address=Int(buf.unsafe_ptr()))


def _grid(total: Int) -> Int:
    return max(1, (total + BM_TPB - 1) // BM_TPB)


struct _FoldKept(Movable):
    """One fold group's device buffers, kept to the wait that ends the launches that read them."""
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var mx: DeviceBuffer[DType.float32]
    var my: DeviceBuffer[DType.float32]
    var g: DeviceBuffer[DType.float32]
    var c: DeviceBuffer[DType.float32]
    var part_g: DeviceBuffer[DType.float32]
    var ws_g: DeviceBuffer[DType.float32]
    var rem_g: DeviceBuffer[DType.float32]
    var part_c: DeviceBuffer[DType.float32]
    var ws_c: DeviceBuffer[DType.float32]
    var rem_c: DeviceBuffer[DType.float32]
    var m64: DeviceBuffer[DType.uint64]
    var sx: DeviceBuffer[DType.uint64]
    var sy: DeviceBuffer[DType.uint64]

    def __init__(
        out self, var x: DeviceBuffer[DType.float32], var y: DeviceBuffer[DType.float32],
        var mx: DeviceBuffer[DType.float32], var my: DeviceBuffer[DType.float32], var g: DeviceBuffer[DType.float32],
        var c: DeviceBuffer[DType.float32], var part_g: DeviceBuffer[DType.float32],
        var ws_g: DeviceBuffer[DType.float32], var rem_g: DeviceBuffer[DType.float32],
        var part_c: DeviceBuffer[DType.float32], var ws_c: DeviceBuffer[DType.float32],
        var rem_c: DeviceBuffer[DType.float32], var m64: DeviceBuffer[DType.uint64], var sx: DeviceBuffer[DType.uint64],
        var sy: DeviceBuffer[DType.uint64],
    ):
        self.x = x^
        self.y = y^
        self.mx = mx^
        self.my = my^
        self.g = g^
        self.c = c^
        self.part_g = part_g^
        self.ws_g = ws_g^
        self.rem_g = rem_g^
        self.part_c = part_c^
        self.ws_c = ws_c^
        self.rem_c = rem_c^
        self.m64 = m64^
        self.sx = sx^
        self.sy = sy^


struct _WKept(Movable):
    """One member's w on the device and its place in the request."""
    var w: DeviceBuffer[DType.float32]
    var index: Int

    def __init__(out self, var w: DeviceBuffer[DType.float32], index: Int):
        self.w = w^
        self.index = index


def _fold_queued(ctx: DeviceContext, mut part: DeviceBuffer[DType.float32], mut ws: DeviceBuffer[DType.float32],
                 mut rem: DeviceBuffer[DType.float32], leaves: Int, cells: Int, into: BmPtr) raises:
    """`bm_sum_fold(ctx, part, leaves, cells, into, 0)`'s launches, enqueued with NO wait: `into[c]` = the binary-counter
    fold of `part[k * cells + c]` over the leaves. `ws` (max(1, leaves // 2) x cells words) and `rem` (BM_MAX_LEVELS x
    cells words) are that function's two work buffers, which the caller keeps, with `part`, to its wait."""
    var count = leaves
    var level = 0
    var mask = 0
    var flip = False
    while count > 0:  # driver-loop: over the levels of the fold (one launch each)
        var src = _bp(ws) if flip else _bp(part)
        var to = _bp(part) if flip else _bp(ws)
        ctx.enqueue_function[bm_sum_level_kernel](
            to, src, _bp(rem), Int32(count), Int32(cells), Int32(level),
            grid_dim=_grid(((count + 1) // 2) * cells), block_dim=BM_TPB,
        )
        if count % 2 == 1:
            mask |= 1 << level
        count //= 2
        level += 1
        flip = not flip
    ctx.enqueue_function[bm_sum_final_kernel](
        into, _bp(rem), Int32(cells), Int32(mask), Int32(0),
        grid_dim=_grid(cells), block_dim=BM_TPB,
    )


def _group_queued(ctx: DeviceContext, request: _Request, f: Int, mut folds: List[_FoldKept], mut systems: List[GsSolve],
                  mut answers: List[_WKept]) raises:
    """Fold group `f`: its rows, sums, means, Gram and cross products, then each member's factor and verdict, enqueued
    (the module note). Its buffers go into `folds`, its members' into `systems` and `answers`, one a member in one order."""
    var n = request[].fold_rows[f]
    var d = request[].fold_cols[f]
    var first = request[].fold_first[f]
    var count = request[].fold_count[f]
    var cells = n * d
    var d_x = ctx.enqueue_create_buffer[DType.float32](cells)
    var d_y = ctx.enqueue_create_buffer[DType.float32](n)
    fold_x_fill(ctx, d_x, request[].fold_x[f], cells)
    fold_x_fill(ctx, d_y, request[].fold_y[f], n)
    var d_mx = ctx.enqueue_create_buffer[DType.float32](d)
    var d_my = ctx.enqueue_create_buffer[DType.float32](1)
    var d_m64 = ctx.enqueue_create_buffer[DType.uint64](d + 1)
    var d_sx = ctx.enqueue_create_buffer[DType.uint64](d)
    var d_sy = ctx.enqueue_create_buffer[DType.uint64](1)
    if request[].fold_center[f] != 0:
        col_sums_pair_buf(ctx, d_x, d_y, d_sx, d_sy, n, d)
        col_means_buf(ctx, d_sx, d_sy, d_mx, d_my, d_m64, n, d)
        for m in range(first, first + count):  # driver-loop: over the group's members (their means' copies home)
            ctx.enqueue_copy(dst_ptr=f32_ptr(request[].mean[m]), src_buf=d_mx)
            ctx.enqueue_copy(
                dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=request[].ymean[m]),
                src_buf=d_m64.create_sub_buffer[DType.uint64](d, 1),
            )
    else:
        enqueue_fill(ctx, d_mx, Float32(0))
        enqueue_fill(ctx, d_my, Float32(0))
    var leaf = contract_leaf_size(n)
    var leaves = bm_leaf_count(n, leaf)
    var square = d * d
    var d_g = ctx.enqueue_create_buffer[DType.float32](square)
    var d_c = ctx.enqueue_create_buffer[DType.float32](d)
    # `bm_centered_gram_panels(ctx, g, x, mx, n, d, leaf)`: its leaf launch, then its fold
    var part_g = ctx.enqueue_create_buffer[DType.float32](leaves * square)
    var ws_g = ctx.enqueue_create_buffer[DType.float32](max(1, (leaves // 2) * square))
    var rem_g = ctx.enqueue_create_buffer[DType.float32](BM_MAX_LEVELS * square)
    var tiles = (d + BM_TILE - 1) // BM_TILE
    ctx.enqueue_function[bm_leaf_gram_kernel](
        _bp(part_g), _bp(part_g), _bp(d_x), _bp(d_mx),
        Int32(n), Int32(d), Int32(leaf), Int32(tiles), Int32(0),
        grid_dim=(leaves, tiles * (tiles + 1) // 2, 1), block_dim=BM_TPB,
    )
    _fold_queued(ctx, part_g, ws_g, rem_g, leaves, square, _bp(d_g))
    # `bm_centered_cross_panels(ctx, c, x, mx, y, my, n, d, leaf)`: its leaf launch, then its fold
    var part_c = ctx.enqueue_create_buffer[DType.float32](leaves * d)
    var ws_c = ctx.enqueue_create_buffer[DType.float32](max(1, (leaves // 2) * d))
    var rem_c = ctx.enqueue_create_buffer[DType.float32](BM_MAX_LEVELS * d)
    ctx.enqueue_function[bm_leaf_cross_kernel](
        _bp(part_c), _bp(d_x), _bp(d_mx), _bp(d_y), _bp(d_my), Int32(n), Int32(d), Int32(leaf),
        grid_dim=leaves, block_dim=BM_TPB,
    )
    _fold_queued(ctx, part_c, ws_c, rem_c, leaves, d, _bp(d_c))
    for m in range(first, first + count):  # driver-loop: over the group's members (each one's factor, side by side)
        var system = GsSolve(ctx, d)
        var d_w = ctx.enqueue_create_buffer[DType.float32](d)
        system.factor(ctx, d_g, d_c, Float32(request[].alpha[m]))
        systems.append(system^)
        answers.append(_WKept(d_w^, m))
    folds.append(_FoldKept(d_x^, d_y^, d_mx^, d_my^, d_g^, d_c^, part_g^, ws_g^, rem_g^, part_c^, ws_c^, rem_c^, d_m64^,
                           d_sx^, d_sy^))


def _group_bytes(request: _Request, f: Int) -> Int:
    """The device bytes fold group `f` and its members hold in a queue (float32 and binary64 words; the room's item)."""
    var n = request[].fold_rows[f]
    var d = request[].fold_cols[f]
    var leaves = bm_leaf_count(n, contract_leaf_size(n))
    var levels = leaves + max(1, leaves // 2) + BM_MAX_LEVELS
    var group = n * d + n + (d * d + d) * (levels + 1) + 2 * d + 1
    var member = d * d + 5 * d + 2
    return 4 * (group + request[].fold_count[f] * member) + 8 * (2 * d + 2)


def linear_gram_fit_members_host(plan: DevicePlan, ctx: DeviceContext, request: _Request) raises -> Int:
    """The entry (the module note): 0 with every member's status written (its coefficients, and of a group that centers
    its means and y mean, written for a FITTED member); 1, with nothing written, under a plan of several devices."""
    if not plan.single():
        return 1
    var groups = len(request[].fold_x)
    if groups == 0:
        return 0
    var item = 1
    for f in range(groups):  # driver-loop: over the fold groups (their sizes, for the room)
        if request[].fold_rows[f] <= 0 or request[].fold_cols[f] <= 0:
            raise Error("linear_gram_fit_members: n_rows and n_features must be positive")
        item = max(item, _group_bytes(request, f))
    for m in range(len(request[].alpha)):  # driver-loop: over the members (their alphas, as the lone entry tests them)
        if Float32(request[].alpha[m]) < Float32(0.0):
            raise Error("linear_gram_fit_members: alpha must be non-negative")
    # THE ROOM (the module note): `per` groups a queue, one at least. Once a request
    var per = max(device_room(ctx, groups, item), 1)
    var f0 = 0
    while f0 < groups:  # driver-loop: over the queues of fold groups that the device's room holds
        var f1 = min(groups, f0 + per)
        var folds = List[_FoldKept]()
        var systems = List[GsSolve]()
        var answers = List[_WKept]()
        for f in range(f0, f1):  # driver-loop: over this queue's fold groups
            _group_queued(ctx, request, f, folds, systems, answers)
        request[].queued = max(request[].queued, len(systems))
        ctx.synchronize()  # every member's verdict word is home
        request[].waits += 1
        var solved = List[GsSolve]()
        var written = List[_WKept]()
        while len(systems) > 0:  # driver-loop: over this queue's members (the solves of a trusted factor)
            var system = systems.pop()
            var answer = answers.pop()
            if system.trusted():
                system.back(ctx, answer.w)
                ctx.enqueue_copy(dst_ptr=f32_ptr(request[].coef[answer.index]), src_buf=answer.w)
                request[].status[answer.index] = GRAM_MEMBER_FITTED
            else:
                request[].status[answer.index] = GRAM_MEMBER_ALONE
            solved.append(system^)
            written.append(answer^)
        ctx.synchronize()  # every coefficient is home
        request[].waits += 1
        # the launches above read these to that wait
        _ = solved^
        _ = written^
        _ = folds^
        f0 = f1
    return 0
