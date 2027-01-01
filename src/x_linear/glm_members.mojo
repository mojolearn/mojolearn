# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XL_OP_FIT_MEMBERS on a device (lane w1431): the Newton fits of several generalized linear regressors
(x_linear/glm_members_types.mojo `GlmMembers`; core/abi/abi_members.mojo): BATCHED ITERATIONS WITH PER-MEMBER STOPPING.

EVERY MEMBER'S WORDS ARE ITS LONE FIT'S (x_linear/device.mojo `_glm_fit_grid`, a cold start). A lone fit's launches, in
its order, with the waits it takes in brackets:

    X and the block [targets | weights] on the device; the finite test of both [its flags home; wait];
    the init kernels (the start and the objective's denominator) and the targets' range [its flags home; wait];
    the objective at the start [home; wait];
    a Newton step: the rows' derivatives, the cells' parts and their combine, the step (gradient flag, Cholesky, the two
    substitutions, the slope), the trial at length 1, its objective, the first Armijo test on the device
    [the step's words home; wait];
    where that first trial is refused: the trial at half the length and its objective [home; wait], again and again;
    where one is accepted: the accept launch; and so on until the flag, the stall count or max_iter ends it;
    [the coefficients home; wait]

A MEMBER IS A MACHINE (`_Newton`): the lone loop's buffers, its host words (f, the slope, the stall count, the trial
length) and WHERE ITS LOOP STANDS. `queue` enqueues the launches of the lone loop up to its next wait, with NO wait;
`collect` is the lone loop's host statements on the words that wait brought home, and says what the member queues next.
A ROUND: every live member's `queue`, ONE wait, every live member's `collect`. A member whose loop has ended queues its
coefficients' copy home and leaves the rounds; the others go on. No member reads a word another writes: its launches
read the fold's rows and its own buffers. So its launches, in its order, on its words are its lone fit's whatever the
set, and the set's waits are the LONGEST member's, not their sum.

WHAT IS MADE ONCE, per FOLD GROUP: the rows and the block on the device (a slot is read where it lies: nothing here
writes them), the finite test, the reading of the targets' range (each member judges its flags by its own power).

WHAT IS ANSWERED GLM_MEMBER_ALONE, with nothing of its result read: every member of a group whose rows or block hold a
NaN or an infinity, and a member whose targets are outside its loss's range (each lone fit raises its own words).

NOT SERVED (the entry answers 1 and every member is its lone fit's): an Apple library, whose lone fit waits for a
witness word a stage and cuts its cells' parts into slices (x_linear/witness.mojo, `_glm_blocks_slice`); a build that
does not test finiteness on the device. `dtw`, which the lone fit makes and no launch of this route reads, is not made.

THE ROOM (core/device_room.mojo): the groups are enqueued in runs that the device's free memory holds (one at least);
each run's rounds end before the next begins. WHY THE ANSWER DOES NOT DEPEND ON THE RUN: a member reads its group's
words and its own, and no other's.

LIFETIMES: a buffer a launch reads is in `folds` or `machines` before that launch is enqueued, and those lists are
released after a wait, whether the rounds ended or a step of them was refused. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_room import device_room
from core.fold_x_device import fold_x_here
from x_decomp.ops import FP, IP, fa, fm, i2f
from x_linear.device import (
    XG_TPB, _glm_blocks_slice, _glm_grid_objective_enqueue, _glm_step_device, _xg_blocks, glm_accept_kernel,
    glm_cell_combine_kernel, glm_cell_parts_kernel, glm_deriv_kernel, glm_ls_first_kernel, glm_trial_kernel, linear_ctx,
    xl_words_there,
)
from x_linear.finite_device import XF_TPB, XLIN_IDN_DEV_FINITE, _xf_blocks, xlin_finite_kernel
from x_linear.glm import GLM_STALL_ITERS, _glm_slot_count, glm_slope_blocks
from x_linear.glm_init_device import glm_init_finish_kernel, glm_init_parts_kernel, glm_ydom_kernel
from x_linear.glm_members_types import GLM_MEMBER_FITTED, GlmMembers
from x_linear.glm_ydom import XLIN_GLM_DEV_YDOM, glm_ydom_bad
from x_linear.tops import fold_blocks
from x_linear.witness import Witness

comptime _Request = MutPointer[GlmMembers, MutUntrackedOrigin]

#: what a machine queues next (`_Newton.phase`): the init and the first objective; a Newton step with its first trial; a
#: trial at the halved length; the coefficients' copy home; nothing more
comptime _GLM_INIT = 0
comptime _GLM_STEP = 1
comptime _GLM_HALVE = 2
comptime _GLM_LAST = 3
comptime _GLM_DONE = 4
#: the halvings of a refused first trial (`_glm_fit_grid`'s loop bound)
comptime _GLM_HALVINGS = 39


@always_inline
def _fp(buf: DeviceBuffer[DType.float32]) -> FP:
    # the address form `_glm_fit_grid` passes to its objective and step
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


def _slot_ub(m: Int) -> Int:
    """`_glm_fit_grid`'s bound of the cells' slots."""
    return m + m * (m + 1) // 2 + 4 * 64


struct _Newton(Movable):
    """One member's fit: `_glm_fit_grid`'s buffers and host words, and where its loop stands between two waits (the
    module note)."""
    var member: Int
    var fold: Int
    var n: Int
    var d: Int
    var m: Int
    var fi: Int
    var link: Int
    var sw: Int
    var max_iter: Int
    var power: Float32
    var alpha: Float32
    var tol: Float32
    var phase: Int  # what the member queues next (_GLM_*)
    var accept: Bool  # an accepted halved trial's launch is owed before the member's next launches
    var alone: Bool  # the member is not fitted here (its fold's rows, or its targets' range)
    var it: Int
    var iters: Int
    var converged: Bool
    var f: Float32
    var slope: Float32
    var tt: Float32
    var stall: Int
    var halves: Int
    var dres: DeviceBuffer[DType.float32]
    var deta: DeviceBuffer[DType.float32]
    var dlt: DeviceBuffer[DType.float32]
    var dgr: DeviceBuffer[DType.float32]
    var dhr: DeviceBuffer[DType.float32]
    var dg: DeviceBuffer[DType.float32]
    var dh: DeviceBuffer[DType.float32]
    var dstep: DeviceBuffer[DType.float32]
    var dtrial: DeviceBuffer[DType.float32]
    var dsc: DeviceBuffer[DType.float32]
    var dl: DeviceBuffer[DType.float32]
    var dyv: DeviceBuffer[DType.float32]
    var dslp: DeviceBuffer[DType.float32]
    var dgm: DeviceBuffer[DType.int32]
    var dfparts: DeviceBuffer[DType.float32]
    var dparts: DeviceBuffer[DType.float32]
    var hsc: List[Float32]
    var wit: Witness

    def __init__(out self, mut ctx: DeviceContext, member: Int, fold: Int, n: Int, d: Int, fi: Int, link: Int, sw: Int,
                 max_iter: Int, power: Float32, alpha: Float32, tol: Float32) raises:
        var m = d + 1 if fi != 0 else d
        var nb = fold_blocks(n)
        var rows_grid = _xg_blocks(n)
        var slot_ub = _slot_ub(m)
        var blocks_slice = _glm_blocks_slice(nb, _glm_slot_count(d, m))
        self.member = member
        self.fold = fold
        self.n = n
        self.d = d
        self.m = m
        self.fi = fi
        self.link = link
        self.sw = sw
        self.max_iter = max_iter
        self.power = power
        self.alpha = alpha
        self.tol = tol
        self.phase = _GLM_INIT
        self.accept = False
        self.alone = False
        self.it = 0
        self.iters = 0
        self.converged = False
        self.f = Float32(0)
        self.slope = Float32(0)
        self.tt = Float32(1)
        self.stall = 0
        self.halves = 0
        self.dres = ctx.enqueue_create_buffer[DType.float32](d + 3)
        self.deta = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.dlt = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.dgr = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.dhr = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        self.dg = ctx.enqueue_create_buffer[DType.float32](m)
        self.dh = ctx.enqueue_create_buffer[DType.float32](m * m)
        self.dstep = ctx.enqueue_create_buffer[DType.float32](m)
        self.dtrial = ctx.enqueue_create_buffer[DType.float32](m)
        self.dsc = ctx.enqueue_create_buffer[DType.float32](8)
        self.dl = ctx.enqueue_create_buffer[DType.float32](m * m)
        self.dyv = ctx.enqueue_create_buffer[DType.float32](m)
        self.dslp = ctx.enqueue_create_buffer[DType.float32](glm_slope_blocks(m))
        self.dgm = ctx.enqueue_create_buffer[DType.int32](1)
        self.dfparts = ctx.enqueue_create_buffer[DType.float32](max(2 * nb, 1))
        self.dparts = ctx.enqueue_create_buffer[DType.float32](max(slot_ub * nb, 1))
        self.hsc = List[Float32](length=8, fill=Float32(0))
        self.wit = Witness(ctx, max(rows_grid + _xg_blocks(nb) + 1,
                                    max(_xg_blocks(slot_ub * blocks_slice), _xg_blocks(slot_ub) + 1)))

    def _objective(mut self, mut ctx: DeviceContext, theta: FP, x: FP, y: FP) raises:
        """The objective at `theta` into sc[1], enqueued (`_glm_grid_objective_enqueue`, which waits for nothing off
        Apple)."""
        var eta = _fp(self.deta)
        var lt = _fp(self.dlt)
        var fparts = _fp(self.dfparts)
        var sc = _fp(self.dsc)
        var gr = _fp(self.dgr)
        var hr = _fp(self.dhr)
        var n = self.n
        var d = self.d
        var fi = self.fi
        var link = self.link
        var sw = self.sw
        var power = self.power
        var alpha = self.alpha
        _glm_grid_objective_enqueue(ctx, theta, x, y, eta, lt, fparts, sc, n, d, fi, power, link, sw, alpha,
                                    _xg_blocks(n), self.wit, gr, hr)

    def queue(mut self, mut ctx: DeviceContext, x: FP, y: FP, home: FP) raises:
        """The member's launches up to its next wait, by `phase` (the module note): enqueued, NO wait. `x`, `y`: its
        fold's rows and block; `home`: its result words on the host."""
        var n = self.n
        var d = self.d
        var m = self.m
        var nb = fold_blocks(n)
        var rows_grid = _xg_blocks(n)
        if self.accept:
            ctx.enqueue_function[glm_accept_kernel](_fp(self.dres), _fp(self.dtrial), Int32(m),
                                                    grid_dim=_xg_blocks(m), block_dim=XG_TPB)
            self.accept = False
        if self.phase == _GLM_INIT:
            self.dsc.enqueue_fill(Float32(0))
            self.dh.enqueue_fill(Float32(0))
            var nonce = self.wit.begin()
            ctx.enqueue_function[glm_init_parts_kernel](y, Int32(n), Int32(nb), Int32(self.sw), _fp(self.dfparts),
                                                        self.wit.p(), Int32(0), nonce, grid_dim=_xg_blocks(nb),
                                                        block_dim=XG_TPB)
            ctx.enqueue_function[glm_init_finish_kernel](_fp(self.dfparts), i2f(n), Int32(nb), Int32(d), Int32(self.fi),
                                                         Int32(self.link), Int32(self.sw), _fp(self.dres), _fp(self.dsc),
                                                         self.wit.p(), Int32(_xg_blocks(nb)), nonce, grid_dim=1,
                                                         block_dim=1)
            self._objective(ctx, _fp(self.dres), x, y)
            ctx.enqueue_copy(dst_ptr=self.hsc.unsafe_ptr(), src_buf=self.dsc)
        elif self.phase == _GLM_STEP:
            var slot_ub = _slot_ub(m)
            var nonce = self.wit.begin()
            ctx.enqueue_function[glm_deriv_kernel](y, Int32(n), self.power, Int32(self.link), Int32(self.sw),
                                                   _fp(self.deta), _fp(self.dgr), _fp(self.dhr), self.wit.p(), Int32(0),
                                                   nonce, grid_dim=rows_grid, block_dim=XG_TPB)
            # every row block in one launch: off Apple `_glm_blocks_slice` is all of them
            ctx.enqueue_function[glm_cell_parts_kernel](x, _fp(self.dgr), _fp(self.dhr), Int32(n), Int32(d), Int32(m),
                                                        Int32(nb), Int32(0), Int32(nb), _fp(self.dparts), self.wit.p(),
                                                        Int32(0), nonce, grid_dim=_xg_blocks(slot_ub * nb),
                                                        block_dim=XG_TPB)
            ctx.enqueue_function[glm_cell_combine_kernel](_fp(self.dparts), Int32(d), Int32(m), Int32(nb), _fp(self.dg),
                                                          _fp(self.dh), self.wit.p(), Int32(0), nonce,
                                                          grid_dim=_xg_blocks(slot_ub), block_dim=XG_TPB)
            _glm_step_device(ctx, _fp(self.dg), _fp(self.dh), _fp(self.dstep), _fp(self.dres), _fp(self.dl),
                             _fp(self.dyv), _fp(self.dslp), IP(unsafe_from_address=Int(self.dgm.unsafe_ptr())),
                             _fp(self.dsc), m, d, self.alpha, self.tol)
            ctx.enqueue_function[glm_trial_kernel](_fp(self.dstep), _fp(self.dres), _fp(self.dtrial), Int32(m),
                                                   Float32(1), grid_dim=_xg_blocks(m), block_dim=XG_TPB)
            self._objective(ctx, _fp(self.dtrial), x, y)
            ctx.enqueue_function[glm_ls_first_kernel](_fp(self.dsc), _fp(self.dres), _fp(self.dtrial), Int32(m), self.f,
                                                      Float32(1), grid_dim=_xg_blocks(m), block_dim=XG_TPB)
            ctx.enqueue_copy(dst_ptr=self.hsc.unsafe_ptr(), src_buf=self.dsc)
        elif self.phase == _GLM_HALVE:
            ctx.enqueue_function[glm_trial_kernel](_fp(self.dstep), _fp(self.dres), _fp(self.dtrial), Int32(m), self.tt,
                                                   grid_dim=_xg_blocks(m), block_dim=XG_TPB)
            self._objective(ctx, _fp(self.dtrial), x, y)
            ctx.enqueue_copy(dst_ptr=self.hsc.unsafe_ptr(), src_buf=self.dsc)
        elif self.phase == _GLM_LAST:
            ctx.enqueue_copy(dst_ptr=home, src_buf=self.dres)

    def _stepped(mut self, ft: Float32):
        """An accepted trial of objective `ft`: the stall count, the objective, and the loop's tail (the stall's end,
        the next step or max_iter's end)."""
        if ft == self.f:
            self.stall += 1
        else:
            self.stall = 0
        self.f = ft
        if self.stall >= GLM_STALL_ITERS:
            self.converged = True
            self.phase = _GLM_LAST
            return
        self.it += 1
        self.phase = _GLM_STEP if self.it < self.max_iter else _GLM_LAST

    def collect(mut self):
        """After the wait that ends `queue`'s launches: `_glm_fit_grid`'s host statements on the words it brought home,
        and what the member queues next."""
        if self.phase == _GLM_INIT:
            self.f = self.hsc[1]
            self.phase = _GLM_STEP if self.max_iter > 0 else _GLM_LAST
        elif self.phase == _GLM_STEP:
            var flag = Int(self.hsc[2])
            self.slope = self.hsc[3]
            if flag == 1:
                self.converged = True
                self.phase = _GLM_LAST
                return
            self.iters = self.it + 1
            if flag == 2:
                self.phase = _GLM_LAST
                return
            self.tt = Float32(1)
            if self.hsc[5] != Float32(0):
                self._stepped(self.hsc[1])
            else:
                self.tt = fm(self.tt, Float32(0.5))
                self.halves = 0
                self.phase = _GLM_HALVE
        elif self.phase == _GLM_HALVE:
            var ft = self.hsc[1]
            if ft == ft and ft <= fa(self.f, fm(fm(Float32(1e-4), self.tt), self.slope)):
                self.accept = True
                self._stepped(ft)
            else:
                self.tt = fm(self.tt, Float32(0.5))
                self.halves += 1
                if self.halves >= _GLM_HALVINGS:
                    self.phase = _GLM_LAST  # (no trial was accepted: the loop ends where it stands)
        elif self.phase == _GLM_LAST:
            self.phase = _GLM_DONE


struct _Fold(Movable):
    """One fold group's rows, block and flags on the device, kept to the wait that ends the launches that read them."""
    var n: Int
    var d: Int
    var sw: Int
    var first: Int
    var count: Int
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var flags: DeviceBuffer[DType.int32]
    var ydom: DeviceBuffer[DType.int32]
    var wit: Witness

    def __init__(out self, mut ctx: DeviceContext, request: _Request, f: Int) raises:
        var n = request[].fold_rows[f]
        var d = request[].fold_cols[f]
        var sw = request[].fold_weighted[f]
        var n_y = n * (1 + sw)
        self.n = n
        self.d = d
        self.sw = sw
        self.first = request[].fold_first[f]
        self.count = request[].fold_count[f]
        self.x = xl_words_there(ctx, request[].fold_x[f], n * d)
        self.y = xl_words_there(ctx, request[].fold_y[f], n_y)
        self.flags = ctx.enqueue_create_buffer[DType.int32](2)
        self.ydom = ctx.enqueue_create_buffer[DType.int32](4)
        self.wit = Witness(ctx, _xf_blocks(n * d) + _xf_blocks(n_y) + _xg_blocks(n) + 1)

    def tested(mut self, ctx: DeviceContext) raises:
        """The group's finite test (x_linear/finite_device.mojo `xlin_finite_device`'s two launches: flag 0 is X's, 1
        the block's) and the reading of its targets' range (`glm_ydom_kernel`: negative, positive, zero): enqueued, NO
        wait. The caller copies `flags` and `ydom` home."""
        var n_x = self.n * self.d
        var n_y = self.n * (1 + self.sw)
        var gx = _xf_blocks(n_x)
        var gy = _xf_blocks(n_y)
        var nonce = self.wit.begin()
        self.flags.enqueue_fill(Int32(0))
        if n_x > 0:
            ctx.enqueue_function[xlin_finite_kernel](
                _fp(self.x), Int32(n_x), self.flags.unsafe_ptr(), Int32(0), self.wit.p(), Int32(0), nonce,
                grid_dim=gx, block_dim=XF_TPB,
            )
        ctx.enqueue_function[xlin_finite_kernel](
            _fp(self.y), Int32(n_y), self.flags.unsafe_ptr(), Int32(1), self.wit.p(), Int32(gx), nonce,
            grid_dim=gy, block_dim=XF_TPB,
        )
        self.ydom.enqueue_fill(Int32(0))
        ctx.enqueue_function[glm_ydom_kernel](_fp(self.y), Int32(self.n), self.ydom.unsafe_ptr(), self.wit.p(),
                                              Int32(gx + gy), nonce, grid_dim=_xg_blocks(self.n), block_dim=XG_TPB)


def _fold_bytes(ctx: DeviceContext, request: _Request, f: Int) raises -> Int:
    """The device bytes fold group `f` and its members take in a queue (the room's item). Rows read where they lie take
    none."""
    var n = request[].fold_rows[f]
    var d = request[].fold_cols[f]
    var n_y = n * (1 + request[].fold_weighted[f])
    var m = d + 1
    var nb = fold_blocks(n)
    var group = _xf_blocks(n * d) + _xf_blocks(n_y) + _xg_blocks(n) + 8
    if not fold_x_here(ctx, request[].fold_x[f]):
        group += n * d
    if not fold_x_here(ctx, request[].fold_y[f]):
        group += n_y
    var member = (d + 3) + 4 * n + 2 * m * m + 5 * m + 16 + glm_slope_blocks(m) + 2 * nb + _slot_ub(m) * nb
    member += n + nb + 2 * _slot_ub(m)  # (its witness words)
    return 4 * (group + request[].fold_count[f] * member)


def glm_fit_members_device(request: _Request) raises -> Int:
    """The entry (the module note): 0 with every member's status written (a FITTED member's result words are at its
    address); 1, with nothing written, where the request is not served. Raised: no member is fitted, and nothing of the
    request is read any more."""
    comptime if TARGET_HAS_APPLE_GPU or not XLIN_IDN_DEV_FINITE or not XLIN_GLM_DEV_YDOM:
        return 1
    var groups = len(request[].fold_x)
    if groups == 0:
        return 0
    var ctx = linear_ctx()
    var item = 1
    for f in range(groups):  # driver-loop: over the fold groups (their sizes, for the room)
        if request[].fold_rows[f] <= 0 or request[].fold_cols[f] < 0:
            raise Error("x_linear: positive dimensions required")
        item = max(item, _fold_bytes(ctx, request, f))
    # THE ROOM (the module note): `per` groups a queue, one at least. Once a request
    var per = max(device_room(ctx, groups, item), 1)
    var f0 = 0
    while f0 < groups:  # driver-loop: over the queues of fold groups that the device's room holds
        var f1 = min(groups, f0 + per)
        var base = request[].fold_first[f0]  # the queue's first member: its members follow one another
        var total = request[].fold_first[f1 - 1] + request[].fold_count[f1 - 1] - base
        var folds = List[_Fold](capacity=f1 - f0)
        var machines = List[_Newton](capacity=total)
        var hflags = List[Int32](length=2 * (f1 - f0), fill=Int32(0))
        var hrange = List[Int32](length=4 * (f1 - f0), fill=Int32(0))
        try:
            for f in range(f0, f1):  # driver-loop: over this queue's fold groups
                folds.append(_Fold(ctx, request, f))
                var g = len(folds) - 1
                folds[g].tested(ctx)
                ctx.enqueue_copy(dst_ptr=hflags.unsafe_ptr().unsafe_offset(2 * g), src_buf=folds[g].flags)
                ctx.enqueue_copy(dst_ptr=hrange.unsafe_ptr().unsafe_offset(4 * g), src_buf=folds[g].ydom)
                var first = request[].fold_first[f]
                for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members
                    machines.append(_Newton(ctx, m, g, request[].fold_rows[f], request[].fold_cols[f],
                                            request[].center[m], request[].link[m], request[].fold_weighted[f],
                                            request[].max_iter[m], Float32(request[].power[m]),
                                            Float32(request[].alpha[m]), Float32(request[].tol[m])))
                    var q = len(machines) - 1
                    var home = FP(unsafe_from_address=request[].values[m])
                    machines[q].queue(ctx, _fp(folds[g].x), _fp(folds[g].y), home)
            request[].queued = max(request[].queued, total)
            var rounds = 0
            var live = total
            while live > 0:  # driver-loop: over the rounds (their number is the longest member's loop)
                ctx.synchronize()  # every live member's words of this round are home
                request[].waits += 1
                live = 0
                for q in range(len(machines)):  # driver-loop: over the queue's members (the live ones' host steps)
                    if machines[q].phase == _GLM_DONE:
                        continue
                    var g = machines[q].fold
                    if rounds == 0:
                        # the group's verdicts, read once: rows that are not finite, or targets outside this member's
                        # loss's range, end the member here (GLM_MEMBER_ALONE: its lone fit raises its own words)
                        var bad = hflags[2 * g] != Int32(0) or hflags[2 * g + 1] != Int32(0)
                        bad = bad or glm_ydom_bad(machines[q].power, hrange[4 * g] != Int32(0),
                                                  hrange[4 * g + 1] != Int32(0), hrange[4 * g + 2] != Int32(0))
                        if bad:
                            machines[q].phase = _GLM_DONE
                            machines[q].alone = True
                            continue
                    machines[q].collect()
                    if machines[q].phase != _GLM_DONE:
                        var home = FP(unsafe_from_address=request[].values[machines[q].member])
                        machines[q].queue(ctx, _fp(folds[g].x), _fp(folds[g].y), home)
                        live += 1
                rounds += 1
            # the members' result words, as `_glm_fit_grid` stores them after its last wait
            for q in range(len(machines)):  # driver-loop: over the queue's members (their statuses)
                if machines[q].alone:
                    continue
                var m = machines[q].member
                var d = machines[q].d
                var values = FP(unsafe_from_address=request[].values[m])
                if machines[q].fi == 0:
                    values.unsafe_store(d, Float32(0))
                values.unsafe_store(d + 1, i2f(machines[q].iters))
                values.unsafe_store(d + 2, Float32(1) if machines[q].converged else Float32(0))
                request[].status[m] = GLM_MEMBER_FITTED
        except error:
            # a step refused (the device's memory): what is queued ends before the buffers it reads are released here
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(folds)
            _ = len(machines)
            _ = len(hflags)
            _ = len(hrange)
            raise error^
        # the launches above read these to the last wait
        _ = len(folds)
        _ = len(machines)
        _ = len(hflags)
        _ = len(hrange)
        f0 = f1
    return 0
