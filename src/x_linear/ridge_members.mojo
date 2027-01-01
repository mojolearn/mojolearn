# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RIDGE_FIT_MEMBERS on a device (lane w1431): the fits of several Ridge members on the weighted / one-column /
several-target route (glm/ridge_members_types.mojo `RidgeMembers`; core/abi/abi_members.mojo), their launches in ONE
queue.

EVERY MEMBER'S WORDS ARE ITS LONE FIT'S (x_linear/device.mojo `_ridge_device`, x_linear/ridge_grid.mojo
`ridge_fit_grid[False]` with one alpha). The launches of a lone fit on an identical library, in its order, with the
waits it takes in brackets:

    X and the block [targets | weights] on the device; the finite test of both [its two flags home; wait];
    the statistics xm, G, ym, X'Y (`ridge_stats_queued`); `ra_best_kernel`: M = G + alpha I, its factor, the trust
    verdict and every target's solve [the result home; wait] [`_ridge_device`'s wait]
    positive=True, in the place of `ra_best_kernel`: launches of `rn_step_kernel` until no target runs
    [a state word a target home and a wait, a launch]

Here the unbracketed launches run for each member on the same input words, by the same kernels, in the same order; only
the bracketed copies and waits move. A wait changes no word.

WHAT IS MADE ONCE: everything before alpha is read, per FOLD GROUP: the rows on the device (a slot is read where it
lies: nothing here writes X or the block), the finite test, the statistics. `ra_best_kernel` READS xm, G, ym and X'Y of
the statistics it is handed and WRITES their M block and its own result words; `rn_step_kernel` reads G and X'Y and
writes its own scratch and result. NO MEMBER READS A WORD ANOTHER MEMBER WRITES: each `ra_best_kernel` is handed the
member's own copy of the group's statistics and state (a device copy, no wait), its own solve scratch and team words
(`_Solve`); the group's statistics are written by the group's launches alone. So a member's answer does not rest on
its place in the queue (the first version stood the members over one statistics buffer by queue order).
A group's statistics are never taken from another group's (another summation order, other bits).

WHAT EACH MEMBER HAS: its alpha (and tolerance) words, its result buffer, its `_Solve`, or with positive=True its
pivoting scratch, team words and state words. No kernel body is edited and none takes a member index.

THE WAITS: ONE for a queue of any number of groups and members, where the lone fits take three a member; with
positive=True members, one more a ROUND of their step launches (every live member's launch in the round; a member whose
targets are all done leaves it: its steps read its own scratch and the statistics, so its step sequence is its lone
fit's whatever the set).

WHAT IS ANSWERED RIDGE_MEMBER_ALONE, with nothing of its result read (glm/ridge_members_types.mojo): a member whose
factor is not trusted in float32 (its lone fit makes the float-float refit); every member of a group whose rows or
block hold a NaN or an infinity (each lone fit raises its own words); on Apple every member of a group, or a
positive=True member, one of whose launches did not write its witness word (x_linear/witness.mojo: the lone fit reruns
or raises). This file re-implements no refusal and no second chance.

THE ROOM (core/device_room.mojo): the groups are enqueued in runs that the device's free memory holds (one at least);
each run is waited for and dropped before the next. WHY THE ANSWER DOES NOT DEPEND ON THE RUN: a member reads its
group's words and its own, and no other's.

LIFETIMES: a buffer a launch reads is in `folds`, `fps`, `outs` or `steppers` before that launch is enqueued, and those
lists are released after a wait, whether the queue was made whole or a step of it was refused.

IDENTICAL BUILDS ONLY: a fast build answers 1 (not served): its lone fit tests finiteness and forms the Gram by other
routes (x_linear/fast_gram.mojo), which stay in their marked modules. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_room import device_room
from core.fold_x_device import fold_x_here
from glm.linear_fit_types import ridge_fit_result_words
from glm.ridge_members_types import RIDGE_MEMBER_FITTED, RidgeMembers
from x_decomp.ops import FP, st
from x_linear.device import linear_ctx, xl_words_there
from x_linear.finite_device import XF_TPB, XLIN_IDN_DEV_FINITE, _xf_blocks, xlin_finite_kernel
from x_linear.moments_grid import MOMENTS_GRID
from x_linear.ridge_grid import (
    NN_LAUNCH_WORDS, RS_WORDS, _ridge_off, ra_best_kernel, ridge_stats_blocks, ridge_stats_queued, rn_step_kernel,
)
from x_linear.ridge_positive import NN_CUT, NN_DONE, NN_RUN, NN_UNTRUSTED, nn_words
from x_linear.team import LINEAR_TPB, team_work
from x_linear.tops import fold_blocks
from x_linear.witness import Witness

comptime _Request = MutPointer[RidgeMembers, MutUntrackedOrigin]


@always_inline
def _fp(buf: DeviceBuffer[DType.float32]) -> FP:
    # the address form x_linear/device.mojo `_ridge_device` passes to the grid's kernels
    return FP(unsafe_from_address=Int(buf.unsafe_ptr()))


def _positive_slice(d: Int, t_n: Int) -> Int:
    """The targets one launch of `rn_step_kernel` steps (x_linear/ridge_grid.mojo `ridge_positive_grid`'s rule)."""
    return max(1, min(t_n, NN_LAUNCH_WORDS // nn_words(d)))


struct _Positive(Movable):
    """One positive=True member's pivoting: the buffers and host words of `ridge_positive_grid[False]`, and where its
    loop stands between two waits. `step` is that loop's launch and copy, `collect` its reading of the state words."""
    var member: Int
    var fold: Int
    var place: Int  # its place in the queue's `outs`
    var d: Int
    var t_n: Int
    var fi: Int
    var cap: Int
    var alpha: Float32
    var tol: Float32
    var slice: Int
    var lo: Int
    var cnt: Int
    var answer: Int
    var live: Bool
    var cut: Bool
    var fresh: Bool
    var ds: DeviceBuffer[DType.float32]
    var dt: DeviceBuffer[DType.float32]
    var df: DeviceBuffer[DType.float32]
    var hf: List[Float32]
    var wit: Witness

    def __init__(out self, mut ctx: DeviceContext, member: Int, fold: Int, place: Int, d: Int, t_n: Int, fi: Int, cap: Int,
                 alpha: Float32, tol: Float32) raises:
        var slice = _positive_slice(d, t_n)
        self.member = member
        self.fold = fold
        self.place = place
        self.d = d
        self.t_n = t_n
        self.fi = fi
        self.cap = cap
        self.alpha = alpha
        self.tol = tol
        self.slice = slice
        self.lo = 0
        self.cnt = min(slice, t_n)
        self.answer = NN_DONE
        self.live = True
        self.cut = False
        self.fresh = True
        self.ds = ctx.enqueue_create_buffer[DType.float32](slice * nn_words(d))
        self.dt = ctx.enqueue_create_buffer[DType.float32](slice * team_work(0, 3, 0))
        self.df = ctx.enqueue_create_buffer[DType.float32](slice)
        self.hf = List[Float32](length=slice, fill=Float32(0))
        self.wit = Witness(ctx, slice)

    def step(mut self, ctx: DeviceContext, fw: FP, res: DeviceBuffer[DType.float32], home: FP) raises:
        """One launch of the targets `lo .. lo + cnt` over the statistics `fw` into the result `res`, its state words on
        their way home, and the result's words with them (a wait may be the member's last): enqueued, NO wait."""
        if self.fresh:
            self.ds.enqueue_fill(Float32(0))
            self.df.enqueue_fill(Float32(0))
            self.fresh = False
        # in place (the step continues the last one): a cut launch is the member's lone fit's
        var nonce = self.wit.begin()
        ctx.enqueue_function[rn_step_kernel](
            Int32(self.lo), Int32(self.d), Int32(self.t_n), Int32(self.fi), self.alpha, self.tol, Int32(self.cap), fw,
            _fp(self.ds), _fp(self.dt), _fp(res), _fp(self.df), self.wit.p(), Int32(0), nonce,
            grid_dim=self.cnt, block_dim=LINEAR_TPB)
        ctx.enqueue_copy(dst_ptr=self.hf.unsafe_ptr(), src_buf=self.df)
        ctx.enqueue_copy(dst_ptr=home, src_buf=res)
        # (behind the two copies, lane w1443: a check that is home says they are; before them, a launch of another member
        # that Metal cut between the check and the copies left stale states and a stale result that the check passed)
        comptime if TARGET_HAS_APPLE_GPU:
            var blocks = self.cnt
            self.wit.check_queued(ctx, blocks)

    def collect(mut self):
        """After the wait that ends `step`'s launch: the slice's states, as `ridge_positive_grid` reads them. `live`:
        another step is owed (the slice still runs, or the next slice begins)."""
        comptime if TARGET_HAS_APPLE_GPU:
            if self.wit.check_bad(self.cnt) < self.cnt:
                self.cut = True
                self.live = False
                return
        var running = False
        for k in range(self.cnt):  # small-loop(the slice's states)
            running = running or Int(self.hf[k]) == NN_RUN
        if running:
            return
        for k in range(self.cnt):  # small-loop(the slice's states)
            var now = Int(self.hf[k])
            if now == NN_UNTRUSTED or (now == NN_CUT and self.answer == NN_DONE):
                self.answer = now
        self.lo += self.cnt
        if self.lo < self.t_n:
            self.cnt = min(self.slice, self.t_n - self.lo)
            self.fresh = True
        else:
            self.live = False


struct _Solve(Movable):
    """One member's `ra_best_kernel` words: ITS OWN copy of its group's statistics and state (the kernel writes the M
    block of the statistics it reads), its own solve scratch and team words. So no member reads a word another member
    writes, and a member's answer does not rest on its place in the queue; what every fit rests on is left (its launch
    reads what the launches before it wrote: the copy reads the group's statistics, the kernel reads the copy)."""
    var fw: DeviceBuffer[DType.float32]
    var state: DeviceBuffer[DType.float32]
    var tscr: DeviceBuffer[DType.float32]
    var tw: DeviceBuffer[DType.float32]

    def __init__(out self, mut ctx: DeviceContext, d: Int, t_n: Int) raises:
        self.fw = ctx.enqueue_create_buffer[DType.float32](_ridge_off(d, t_n)[5] + d * t_n)
        self.state = ctx.enqueue_create_buffer[DType.float32](RS_WORDS)
        self.tscr = ctx.enqueue_create_buffer[DType.float32](max(t_n * d, 1))
        # (not filled: `ridge_fit_grid` does not fill its team words either)
        self.tw = ctx.enqueue_create_buffer[DType.float32](team_work(0, 3, 0))


struct _Fold(Movable):
    """One fold group's device buffers and witness, kept to the wait that ends the launches that read them."""
    var n: Int
    var d: Int
    var t_n: Int
    var fi: Int
    var sw: Int
    var n_out: Int
    var first: Int
    var count: Int
    #: the witness words its launches write, and the nonce they write
    var used: Int
    var nonce: Int32
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var fw: DeviceBuffer[DType.float32]
    var state: DeviceBuffer[DType.float32]
    var wp: DeviceBuffer[DType.float32]
    var gp: DeviceBuffer[DType.float32]
    var flags: DeviceBuffer[DType.int32]
    var wit: Witness

    def __init__(out self, mut ctx: DeviceContext, request: _Request, f: Int) raises:
        """Fold group `f`'s buffers (`ridge_fit_grid`'s, by its sizes), its rows on their way. No launch."""
        var n = request[].fold_rows[f]
        var d = request[].fold_cols[f]
        var t_n = request[].fold_targets[f]
        var sw = request[].fold_weighted[f]
        var o = _ridge_off(d, t_n)
        var nb = fold_blocks(n)
        var cells = d * (d + 1) // 2
        var n_y = n * (t_n + sw)
        var count = request[].fold_count[f]
        self.n = n
        self.d = d
        self.t_n = t_n
        self.fi = request[].fold_center[f]
        self.sw = sw
        self.n_out = ridge_fit_result_words(t_n, d)
        self.first = request[].fold_first[f]
        self.count = count
        self.used = 0
        self.nonce = Int32(0)
        self.x = xl_words_there(ctx, request[].fold_x[f], n * d)
        self.y = xl_words_there(ctx, request[].fold_y[f], n_y)
        self.fw = ctx.enqueue_create_buffer[DType.float32](o[5] + d * t_n)
        self.state = ctx.enqueue_create_buffer[DType.float32](RS_WORDS)
        self.wp = ctx.enqueue_create_buffer[DType.float32](max((d + t_n + 1) * nb, 1) if sw != 0 else 1)
        self.gp = ctx.enqueue_create_buffer[DType.float32](max((cells + d * t_n) * nb, 1) if sw != 0 else 1)
        self.flags = ctx.enqueue_create_buffer[DType.int32](2)
        # a word a block of the finite test and of the weighted statistics, and one a member's `ra_best_kernel`
        self.wit = Witness(ctx, _xf_blocks(n * d) + _xf_blocks(n_y) + ridge_stats_blocks(n, d, t_n, sw) + count + 1)

    def statistics(mut self, ctx: DeviceContext) raises:
        """The group's finite test (x_linear/finite_device.mojo `xlin_finite_device`'s two launches: flag 0 is X's, 1
        the block's) and its statistics (`ridge_fit_grid`'s fills, then `ridge_stats_queued`): enqueued, NO wait. The
        caller copies `flags` home."""
        var n_x = self.n * self.d
        var n_y = self.n * (self.t_n + self.sw)
        var gx = _xf_blocks(n_x)
        var gy = _xf_blocks(n_y)
        self.nonce = self.wit.begin()
        self.flags.enqueue_fill(Int32(0))
        ctx.enqueue_function[xlin_finite_kernel](
            _fp(self.x), Int32(n_x), self.flags.unsafe_ptr(), Int32(0), self.wit.p(), Int32(0), self.nonce,
            grid_dim=gx, block_dim=XF_TPB,
        )
        ctx.enqueue_function[xlin_finite_kernel](
            _fp(self.y), Int32(n_y), self.flags.unsafe_ptr(), Int32(1), self.wit.p(), Int32(gx), self.nonce,
            grid_dim=gy, block_dim=XF_TPB,
        )
        self.fw.enqueue_fill(Float32(0))
        self.state.enqueue_fill(Float32(0))
        var wrote = ridge_stats_queued(ctx, _fp(self.x), _fp(self.y), self.n, self.d, self.t_n, self.fi, self.sw,
                                       _fp(self.fw), _fp(self.state), _fp(self.wp), _fp(self.gp), self.wit.p(), gx + gy,
                                       self.nonce)
        self.used = gx + gy + wrote

    def members(mut self, mut ctx: DeviceContext, request: _Request, fold: Int, base: Int, mut halpha: List[Float32],
                mut fps: List[DeviceBuffer[DType.float32]], mut outs: List[DeviceBuffer[DType.float32]],
                mut steppers: List[_Positive], mut stepper_of: List[Int], mut solves: List[_Solve]) raises:
        """Each member's fit over the group's statistics, enqueued behind them: `ra_best_kernel` with its alpha word, its
        own copy of the statistics (`_Solve`) and its result buffer, and the result's copy home; or the first step of
        its positive=True pivoting, which reads the group's statistics and writes none of them. Its buffers go
        behind `fps`, `outs`, `solves` and `steppers` before its launches; `stepper_of` says which of `steppers` is a member's
        (-1: none). `fold`: the group's place in the queue; `base`: the queue's first member; `halpha`: two host words
        a member of the queue, which the caller keeps to its wait."""
        for k in range(self.count):  # driver-loop: over the group's members (one behind another)
            var m = self.first + k
            var positive = request[].cap[m] > 0
            var at = 2 * (m - base)
            halpha[at] = Float32(request[].alpha[m])
            halpha[at + 1] = Float32(request[].tol[m])
            fps.append(ctx.enqueue_create_buffer[DType.float32](2 if positive else 1))
            outs.append(ctx.enqueue_create_buffer[DType.float32](self.n_out))
            var s = len(outs) - 1
            ctx.enqueue_copy(dst_buf=fps[s], src_ptr=halpha.unsafe_ptr().unsafe_offset(at))
            outs[s].enqueue_fill(Float32(0))
            var home = FP(unsafe_from_address=request[].values[m])
            if positive:
                var alpha = halpha[at]
                var tol = halpha[at + 1]
                steppers.append(_Positive(ctx, m, fold, s, self.d, self.t_n, self.fi, request[].cap[m], alpha, tol))
                var q = len(steppers) - 1
                stepper_of.append(q)
                steppers[q].step(ctx, _fp(self.fw), outs[s], home)
            else:
                stepper_of.append(-1)
                solves.append(_Solve(ctx, self.d, self.t_n))
                var v = len(solves) - 1
                ctx.enqueue_copy(dst_buf=solves[v].fw, src_buf=self.fw)
                ctx.enqueue_copy(dst_buf=solves[v].state, src_buf=self.state)
                ctx.enqueue_function[ra_best_kernel](
                    Int32(self.d), Int32(self.t_n), Int32(self.fi), Int32(1), _fp(fps[s]), _fp(outs[s]),
                    _fp(solves[v].fw), _fp(solves[v].state), _fp(solves[v].tscr), _fp(solves[v].tw), self.wit.p(),
                    Int32(self.used), self.nonce, grid_dim=1, block_dim=LINEAR_TPB)
                self.used += 1
                ctx.enqueue_copy(dst_ptr=home, src_buf=outs[s])


def _fold_bytes(ctx: DeviceContext, request: _Request, f: Int) raises -> Int:
    """The device bytes fold group `f` and its members take in a queue (the room's item). Rows read where they lie take
    none."""
    var n = request[].fold_rows[f]
    var d = request[].fold_cols[f]
    var t_n = request[].fold_targets[f]
    var sw = request[].fold_weighted[f]
    var nb = fold_blocks(n)
    var cells = d * (d + 1) // 2
    var n_y = n * (t_n + sw)
    var o = _ridge_off(d, t_n)
    var group = o[5] + d * t_n + RS_WORDS + 2
    group += ((d + t_n + 1) * nb + (cells + d * t_n) * nb) if sw != 0 else 2
    group += _xf_blocks(n * d) + _xf_blocks(n_y) + ridge_stats_blocks(n, d, t_n, sw) + 3
    if not fold_x_here(ctx, request[].fold_x[f]):
        group += n * d
    if not fold_x_here(ctx, request[].fold_y[f]):
        group += n_y
    var members = 0
    var first = request[].fold_first[f]
    for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (their sizes)
        members += ridge_fit_result_words(t_n, d) + 3
        if request[].cap[m] > 0:
            members += _positive_slice(d, t_n) * (nn_words(d) + team_work(0, 3, 0) + 2) + 2
        else:
            members += o[5] + d * t_n + RS_WORDS + team_work(0, 3, 0) + max(t_n * d, 1)  # (its `_Solve`)
    return 4 * (group + members)


def ridge_fit_members_device(request: _Request) raises -> Int:
    """The entry (the module note): 0 with every member's status written (a FITTED member's result words are at its
    address); 1, with nothing written, in a fast build. Raised: no member is fitted, and nothing of the request is read
    any more."""
    comptime if not XLIN_IDN_DEV_FINITE:
        return 1
    comptime assert MOMENTS_GRID, "the moments grid's page must fit every GPU column"
    var groups = len(request[].fold_x)
    if groups == 0:
        return 0
    var ctx = linear_ctx()
    var item = 1
    for f in range(groups):  # driver-loop: over the fold groups (their sizes, for the room)
        if request[].fold_rows[f] <= 0 or request[].fold_cols[f] <= 0 or request[].fold_targets[f] < 1:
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
        var fps = List[DeviceBuffer[DType.float32]](capacity=total)
        var outs = List[DeviceBuffer[DType.float32]](capacity=total)
        var steppers = List[_Positive]()
        var solves = List[_Solve](capacity=total)
        var stepper_of = List[Int](capacity=total)
        var fold_of = List[Int](capacity=total)
        var hflags = List[Int32](length=2 * (f1 - f0), fill=Int32(0))
        var halpha = List[Float32](length=2 * max(total, 1), fill=Float32(0))
        try:
            for f in range(f0, f1):  # driver-loop: over this queue's fold groups
                folds.append(_Fold(ctx, request, f))
                var g = len(folds) - 1
                folds[g].statistics(ctx)
                ctx.enqueue_copy(dst_ptr=hflags.unsafe_ptr().unsafe_offset(2 * g), src_buf=folds[g].flags)
                folds[g].members(ctx, request, g, base, halpha, fps, outs, steppers, stepper_of, solves)
                for _ in range(request[].fold_count[f]):  # driver-loop: over the group's members (their group's place)
                    fold_of.append(g)
                comptime if TARGET_HAS_APPLE_GPU:
                    var wrote = folds[g].used
                    folds[g].wit.check_queued(ctx, wrote)
            request[].queued = max(request[].queued, total)
            ctx.synchronize()  # every result, flag and state word of the queue is home
            request[].waits += 1
            # a group whose rows are finite and whose launches landed
            var sound = List[Bool](capacity=len(folds))
            for g in range(len(folds)):  # driver-loop: over this queue's fold groups (their verdicts)
                var good = hflags[2 * g] == Int32(0) and hflags[2 * g + 1] == Int32(0)
                comptime if TARGET_HAS_APPLE_GPU:
                    var wrote = folds[g].used
                    good = good and folds[g].wit.check_bad(wrote) >= wrote
                sound.append(good)
            # THE ROUNDS of the positive=True members (the module note): each reads the states of its last launch
            var live = 0
            for p in range(len(steppers)):  # driver-loop: over the positive=True members (their first launch's states)
                if not sound[steppers[p].fold]:
                    steppers[p].cut = True
                    steppers[p].live = False
                else:
                    steppers[p].collect()
                if steppers[p].live:
                    live += 1
            while live > 0:  # driver-loop: over the rounds of pivoting launches (their number is the data's)
                for p in range(len(steppers)):  # driver-loop: over the positive=True members (the live ones' launches)
                    if steppers[p].live:
                        var g = steppers[p].fold
                        var s = steppers[p].place
                        var home = FP(unsafe_from_address=request[].values[steppers[p].member])
                        steppers[p].step(ctx, _fp(folds[g].fw), outs[s], home)
                ctx.synchronize()  # every live member's state words are home
                request[].waits += 1
                live = 0
                for p in range(len(steppers)):  # driver-loop: over the positive=True members (the live ones' states)
                    if steppers[p].live:
                        steppers[p].collect()
                        if steppers[p].live:
                            live += 1
            # the members' statuses: a member not named here stays RIDGE_MEMBER_ALONE
            for s in range(total):  # driver-loop: over this queue's members
                var m = base + s
                var g = fold_of[s]
                if not sound[g]:
                    continue
                var values = FP(unsafe_from_address=request[].values[m])
                var last = folds[g].n_out - 1
                var p = stepper_of[s]
                if p >= 0:
                    if steppers[p].cut or steppers[p].answer == NN_UNTRUSTED:
                        continue
                    # the alpha, score (1: max_iter cut a target) and status words, as `ridge_fit_grid` stores them
                    st(values, last - 3, steppers[p].alpha)
                    st(values, last - 2, Float32(1) if steppers[p].answer == NN_CUT else Float32(0))
                    st(values, last, Float32(0))
                    request[].status[m] = RIDGE_MEMBER_FITTED
                elif values.unsafe_load(last) == Float32(0):
                    request[].status[m] = RIDGE_MEMBER_FITTED
        except error:
            # a step refused (the device's memory): what is queued ends before the buffers it reads are released here
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(folds)
            _ = len(fps)
            _ = len(outs)
            _ = len(steppers)
            _ = len(solves)
            _ = len(hflags)
            _ = len(halpha)
            raise error^
        # the launches above read these to the last wait
        _ = len(folds)
        _ = len(fps)
        _ = len(outs)
        _ = len(steppers)
        _ = len(solves)
        _ = len(hflags)
        _ = len(halpha)
        f0 = f1
    return 0
