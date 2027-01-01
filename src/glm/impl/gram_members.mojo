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

THE ROWS ARE READ AND NEVER WRITTEN, so a fold slot on this queue's context is read where it lies (`fold_x_here`); the
lone fit copies it, for its second chances write over X.

THE WAITS: two for a queue of any number of groups and members (the verdicts; the coefficients; on Apple one more between
groups of many rows, GRAM_APPLE_QUEUE_STEPS), where the lone fits take five a member. THE FOLDS' LAUNCHES are core/blocked_moments.mojo `bm_sum_fold_queued`'s, which `bm_sum_fold` makes too.

LIFETIMES: a buffer a launch reads is in `folds`, `systems` or `ws` before that launch is enqueued, and those lists are
released after a wait, whether the queue was made whole or a step of it was refused (`linear_gram_fit_members_host`).

A MEMBER WHOSE FACTOR IS NOT TRUSTED is answered GRAM_MEMBER_ALONE with nothing of its coefficients written. Its lone fit
then takes the second chances of `linear_gram_fit_host` (the float-float Gram, the eigen route), which use the fold's X
as scratch: a group's shared X cannot be given to one member.

THE ROOM (core/device_room.mojo): the groups are enqueued in runs that the device's free memory holds (one at least);
each run is waited for and dropped before the next. WHY THE ANSWER DOES NOT DEPEND ON THE RUN: a member reads its group's
words and its own, and no other's.

ONE DEVICE. Under a plan of several devices the entry answers 1 (not served): the lone fits split their leaves over the
plan (glm/blocked_moments_multi_gpu.mojo). State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.blocked_moments import BmPtr, bm_leaf_cross_kernel, bm_leaf_gram_kernel, bm_sum_fold_queued
from core.blocked_moments_ops import BM_MAX_LEVELS, BM_TILE, BM_TPB, bm_leaf_count
from core.device_plan import DevicePlan
from core.device_room import device_room
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill, fold_x_here, fold_x_view
from core.hostptr import f32_ptr
from gemm.contract import contract_leaf_size
from glm.gram_members_types import GRAM_MEMBER_ALONE, GRAM_MEMBER_FITTED, GramMembers
from glm.impl.gs_solve import GsSolve
from x_decomp.center_device import col_means_buf, col_sums_pair_buf

comptime _Request = MutPointer[GramMembers, MutUntrackedOrigin]

#: ON APPLE, the Gram chain steps enqueued between two waits: the bound x_linear/device.mojo keeps a launch under
#: (GLM_APPLE_SLICE_MACS). A lone fit waits behind each fold of its leaves
comptime GRAM_APPLE_QUEUE_STEPS = 1 << 29


@always_inline
def _bp(buf: DeviceBuffer[DType.float32]) -> BmPtr:
    # the address form core/blocked_moments.mojo passes to its kernels
    return BmPtr(unsafe_from_address=Int(buf.unsafe_ptr()))


def _rows_there(ctx: DeviceContext, word: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """`words` float32 words that the queue reads and never writes: the slot a negative word names where it lies, where
    `ctx` reads it there; else a buffer filled as the lone fit fills its own."""
    if fold_x_here(ctx, word):
        return fold_x_view(word, words)
    var made = ctx.enqueue_create_buffer[DType.float32](words)
    fold_x_fill(ctx, made, word, words)
    return made^


struct _FoldKept(Movable):
    """One fold group's device buffers, kept to the wait that ends the launches that read them."""
    var n: Int
    var d: Int
    var leaf: Int
    var leaves: Int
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
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, request: _Request, f: Int) raises:
        """Fold group `f`'s buffers, its rows on their way. No launch."""
        var n = request[].fold_rows[f]
        var d = request[].fold_cols[f]
        var leaf = contract_leaf_size(n)
        var leaves = bm_leaf_count(n, leaf)
        var square = d * d
        self.n = n
        self.d = d
        self.leaf = leaf
        self.leaves = leaves
        self.mx = ctx.enqueue_create_buffer[DType.float32](d)
        self.my = ctx.enqueue_create_buffer[DType.float32](1)
        self.g = ctx.enqueue_create_buffer[DType.float32](square)
        self.c = ctx.enqueue_create_buffer[DType.float32](d)
        self.part_g = ctx.enqueue_create_buffer[DType.float32](leaves * square)
        self.ws_g = ctx.enqueue_create_buffer[DType.float32](max(1, (leaves // 2) * square))
        self.rem_g = ctx.enqueue_create_buffer[DType.float32](BM_MAX_LEVELS * square)
        self.part_c = ctx.enqueue_create_buffer[DType.float32](leaves * d)
        self.ws_c = ctx.enqueue_create_buffer[DType.float32](max(1, (leaves // 2) * d))
        self.rem_c = ctx.enqueue_create_buffer[DType.float32](BM_MAX_LEVELS * d)
        self.m64 = ctx.enqueue_create_buffer[DType.uint64](d + 1)
        self.sx = ctx.enqueue_create_buffer[DType.uint64](d)
        self.sy = ctx.enqueue_create_buffer[DType.uint64](1)
        self.x = _rows_there(ctx, request[].fold_x[f], n * d)
        self.y = _rows_there(ctx, request[].fold_y[f], n)

    def moments(mut self, ctx: DeviceContext, request: _Request, f: Int) raises:
        """The group's sums, means, Gram and cross products, enqueued (the module note)."""
        if request[].fold_center[f] != 0:
            col_sums_pair_buf(ctx, self.x, self.y, self.sx, self.sy, self.n, self.d)
            col_means_buf(ctx, self.sx, self.sy, self.mx, self.my, self.m64, self.n, self.d)
            var first = request[].fold_first[f]
            for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (their means' copies home)
                ctx.enqueue_copy(dst_ptr=f32_ptr(request[].mean[m]), src_buf=self.mx)
                ctx.enqueue_copy(
                    dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=request[].ymean[m]),
                    src_buf=self.m64.create_sub_buffer[DType.uint64](self.d, 1),
                )
        else:
            enqueue_fill(ctx, self.mx, Float32(0))
            enqueue_fill(ctx, self.my, Float32(0))
        # `bm_centered_gram_panels(ctx, g, x, mx, n, d, leaf)`: its leaf launch, then its fold
        var tiles = (self.d + BM_TILE - 1) // BM_TILE
        ctx.enqueue_function[bm_leaf_gram_kernel](
            _bp(self.part_g), _bp(self.part_g), _bp(self.x), _bp(self.mx),
            Int32(self.n), Int32(self.d), Int32(self.leaf), Int32(tiles), Int32(0),
            grid_dim=(self.leaves, tiles * (tiles + 1) // 2, 1), block_dim=BM_TPB,
        )
        bm_sum_fold_queued(ctx, _bp(self.part_g), _bp(self.ws_g), _bp(self.rem_g), self.leaves, self.d * self.d, _bp(self.g), 0)
        # `bm_centered_cross_panels(ctx, c, x, mx, y, my, n, d, leaf)`: its leaf launch, then its fold
        ctx.enqueue_function[bm_leaf_cross_kernel](
            _bp(self.part_c), _bp(self.x), _bp(self.mx), _bp(self.y), _bp(self.my), Int32(self.n), Int32(self.d), Int32(self.leaf),
            grid_dim=self.leaves, block_dim=BM_TPB,
        )
        bm_sum_fold_queued(ctx, _bp(self.part_c), _bp(self.ws_c), _bp(self.rem_c), self.leaves, self.d, _bp(self.c), 0)

    def factors(mut self, ctx: DeviceContext, request: _Request, f: Int, mut systems: List[GsSolve],
                mut ws: List[DeviceBuffer[DType.float32]]) raises:
        """Each member's factor of the group's system and its verdict, enqueued; its buffers go behind `systems` and `ws`,
        one of each a member, in the request's order, before its launches."""
        var first = request[].fold_first[f]
        for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (side by side)
            ws.append(ctx.enqueue_create_buffer[DType.float32](self.d))
            systems.append(GsSolve(ctx, self.d))
            systems[len(systems) - 1].factor(ctx, self.g, self.c, Float32(request[].alpha[m]))


def _group_bytes(ctx: DeviceContext, request: _Request, f: Int) raises -> Int:
    """The device bytes fold group `f` and its members take in a queue (float32 and binary64 words; the room's item). Rows
    read where they lie take none."""
    var n = request[].fold_rows[f]
    var d = request[].fold_cols[f]
    var leaves = bm_leaf_count(n, contract_leaf_size(n))
    var levels = leaves + max(1, leaves // 2) + BM_MAX_LEVELS
    var group = (d * d + d) * (levels + 1) + d + 1
    if not fold_x_here(ctx, request[].fold_x[f]):
        group += n * d
    if not fold_x_here(ctx, request[].fold_y[f]):
        group += n
    var member = d * d + 5 * d + 2
    return 4 * (group + request[].fold_count[f] * member) + 8 * (2 * d + 2)


def linear_gram_fit_members_host(plan: DevicePlan, ctx: DeviceContext, request: _Request) raises -> Int:
    """The entry (the module note): 0 with every member's status written (its coefficients, and of a group that centers
    its means and y mean, written for a FITTED member); 1, with nothing written, under a plan of several devices.
    Raised: no member is fitted, and nothing of the request is read any more."""
    if not plan.single():
        return 1
    var groups = len(request[].fold_x)
    if groups == 0:
        return 0
    var item = 1
    for f in range(groups):  # driver-loop: over the fold groups (their sizes, for the room)
        if request[].fold_rows[f] <= 0 or request[].fold_cols[f] <= 0:
            raise Error("linear_gram_fit_members: n_rows and n_features must be positive")
        item = max(item, _group_bytes(ctx, request, f))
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
        var ws = List[DeviceBuffer[DType.float32]]()
        var first = request[].fold_first[f0]  # the queue's first member: its members follow one another
        var steps = 0
        try:
            for f in range(f0, f1):  # driver-loop: over this queue's fold groups
                folds.append(_FoldKept(ctx, request, f))
                folds[len(folds) - 1].moments(ctx, request, f)
                folds[len(folds) - 1].factors(ctx, request, f, systems, ws)
                comptime if TARGET_HAS_APPLE_GPU:
                    # (lane w1443) macOS cuts a command buffer that holds a contended GPU too long and says nothing
                    # (x_linear/witness.mojo): a wait between groups once their Gram steps pass the bound. It moves no
                    # word, and the lists keep every buffer
                    steps += request[].fold_rows[f] * request[].fold_cols[f] * (request[].fold_cols[f] + 1) // 2
                    if steps >= GRAM_APPLE_QUEUE_STEPS and f + 1 < f1:
                        ctx.synchronize()
                        request[].waits += 1
                        steps = 0
            request[].queued = max(request[].queued, len(systems))
            ctx.synchronize()  # every member's verdict word is home
            request[].waits += 1
            for s in range(len(systems)):  # driver-loop: over this queue's members (the solves of a trusted factor)
                if systems[s].trusted():
                    systems[s].back(ctx, ws[s])
                    ctx.enqueue_copy(dst_ptr=f32_ptr(request[].coef[first + s]), src_buf=ws[s])
                    request[].status[first + s] = GRAM_MEMBER_FITTED
                else:
                    request[].status[first + s] = GRAM_MEMBER_ALONE
            ctx.synchronize()  # every coefficient is home
            request[].waits += 1
        except error:
            # a step refused (the device's memory): what is queued ends before the buffers it reads are released here
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(folds)
            _ = len(systems)
            _ = len(ws)
            raise error^
        # the launches above read these to that wait
        _ = len(folds)
        _ = len(systems)
        _ = len(ws)
        f0 = f1
    return 0
