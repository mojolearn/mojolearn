# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LEAST-SQUARES ITERATION OF A PROBLEM OF FEW UNKNOWNS, ONE LAUNCH A STEP (audit w1006a, 2026-12-28): what
optimize/lsq_model.mojo does in a launch a stage, about 2 (n + 1) of them a factorization, done by one block of threads
in one launch. The stages, their cells, their order and their folds are the same, so the words are: the cells are
lsq_model.mojo's and lsq_whole.mojo's, the factorization is the library's own one-launch panel
(x_decomp/householder_qr.mojo `qr_panel_body`, the bits of `qr_factor`), More's iteration is optimize/lsq_region.mojo's.
Which form runs is THE COST RULE below, from the sizes alone; it decides where a word is computed, never what it is. (A CPU
library has no launches: it runs the cells as optimize/lsq_model.mojo has them.)

  open   the triangle T of the rows, the gradient and the norms, A = R D and the Gauss-Newton solve
  reset  with bounds: A from [R D; diag(sqrt(diag))], and its solve
  step   More's whole iteration for one radius, at most REGION_TRIALS factorizations; and, for a method without bounds, the
         point x + D p the step leads to
  newton dogbox's step over the free columns

ONE READ AN ITERATION. The step and the point it leads to are made on the device, so the residuals of the trial point are
queued behind them with no word read in between (`small_run`): the model of an accepted point, the next step and its cost
come home in one read, and so does each further radius' step with its cost. The radius and alpha the step starts from are
known before the point is linearized, but for the first iteration, whose radius is made from its norms: that one reads
twice. What was queued ahead is dropped where the gradient test ends the solve.

LAUNCHES, an iteration of n unknowns whose rows one launch makes: the rows (and the rows of zeros of a problem of at most n
points), the open, the step, the terms of the cost and the levels of its sum.

UNSAFE MEMORY OPERATIONS: the kernels' arguments."""
from max.gpu import thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from checks.numerics import _nd_add, _nd_mul
from optimize.linalg_body import PF, PI, opt_sqrt
from optimize.lsq_device import (
    LsqDevice, _ctx, lsq_device_kept, lsq_factor_enqueue, lsq_factor_scratch, lsq_rows_enqueue, lsq_sum_enqueue,
)
from optimize.lsq_model import (
    LsqModel, MH_GRADIENT, MH_STEP, MH_TURNED, SS_GRADIENT, SS_PARTS, SS_STEP, _M_A, _M_AT, _M_C, _M_D, _M_HOME, _M_ROOTS,
    _M_ROWS, _M_STRIP, _M_T, _M_TRIAL, _at, _raw, model_below_word, model_between_cell, model_column_cell, model_free_word,
    model_load_cell, model_scaled_word,
)
from optimize.lsq_region import (
    REGION_TRIALS, RegionStart, RegionWalk, region_damped, region_finish, region_norm,
)
from optimize.lsq_whole import TRI_TURNED, TRI_UPPER, WHOLE_BLOCK, tri_block_cell, tri_rest_cell
from optimize.nnls_device import _passive_up
from optimize.simplex_body import VF
from optimize.words import OPT_LP_LAUNCH_WORDS
from x_decomp.householder_qr import QR_TPB, qr_panel_body, qr_panel_kernel, qr_slice_count

#: what one fold of a block costs in the words one thread would have worked in the same time: its four barriers
comptime SMALL_FOLD_WORDS = 128


def small_fits(rows: Int, wide: Int) -> Bool:
    """THE COST RULE: whether a rows x wide factorization is made in one launch, by one block of QR_TPB threads. That block
    works about rows wide^2 / QR_TPB words a thread and waits for wide^2 / 2 folds; launched a stage at a time the trailing
    columns are spread over the device and the time is the launches', two a column. A launch costs OPT_LP_LAUNCH_WORDS
    words (optimize/words.mojo: some tens of microseconds). So the line runs through (rows, wide), about 115 columns of
    twice as many rows; no size is named in it. REASONED, NOT MEASURED: SMALL_FOLD_WORDS is to be measured once, at
    shapes on both sides of the line; it moves no word of an answer."""
    return rows * wide * wide // QR_TPB + wide * wide // 2 * SMALL_FOLD_WORDS <= 2 * wide * OPT_LP_LAUNCH_WORDS


# ---------------------------------------------------------------- one block's parts


@always_inline
def _told(tid: Int, value: Float32) -> Float32:
    """Thread 0's word, to every thread of the block (`fold_and_broadcast`'s own barriers)."""
    var slot = stack_allocation[1, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    if tid == 0:
        slot.unsafe_store(0, value)
    barrier()
    var said = slot.unsafe_load(0)
    barrier()
    return said


@always_inline
def _block_solve[FORM: Int](r: PF, ld: Int, m: Int, v: PF, tid: Int):
    """optimize/lsq_whole.mojo `tri_solve_device` for one right-hand side: a block's rows by thread 0, each after the one
    before it, then a row a thread for what the block takes from the rows behind it. A barrier ends it."""
    for first in range(0, m, WHOLE_BLOCK):  # over the triangle's blocks
        if tid == 0:
            tri_block_cell[FORM](r, ld, m, v, 1, first)
        barrier()
        var i = tid
        while i < m - first - WHOLE_BLOCK:
            tri_rest_cell[FORM](r, ld, m, v, 1, first, first + WHOLE_BLOCK + i)
            i += QR_TPB
        barrier()


@always_inline
def _model_solve(t: PF, d: PF, r: PF, dst: PF, n: Int, tid: Int):
    """optimize/lsq_model.mojo `_solve_device`: the first MH_GRADIENT vectors of the triangle at r, into dst."""
    var k = tid
    while k < n:
        model_load_cell(r, dst, n + 1, n, k)
        k += QR_TPB
    barrier()
    _block_solve[TRI_UPPER](r, n + 1, n, dst.unsafe_offset(MH_STEP * n), tid)
    var u = tid
    while u < 2 * n:
        model_between_cell(t, d, dst, n, u)
        u += QR_TPB
    barrier()
    _block_solve[TRI_TURNED](r, n + 1, n, dst.unsafe_offset(MH_TURNED * n), tid)


# ---------------------------------------------------------------- the kernels (one block of QR_TPB threads each)


def small_open_kernel[FACTOR: Bool](rows: PF, t: PF, d: PF, a: PF, home: PF, n_in: Int32, tall: Int32, jac: Int32,
                                    keep: Int32, solve: Int32):
    """`LsqModel.measure`, after the factorization of the `tall` rows into T where FACTOR (else T is there)."""
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var wide = n + 1
    comptime if FACTOR:
        qr_panel_body(rows, t, Int(tall), wide, wide, 1, 0)
        barrier()
    var k = tid
    while k < n:
        model_column_cell(t, d, home, n, k, k + 1, jac != Int32(0), keep != Int32(0))
        k += QR_TPB
    barrier()
    if solve == Int32(0):
        return
    var e = tid
    var scaled = VF(a)
    while e < n * wide:
        var i = e // wide
        scaled[e] = model_scaled_word(t, d, n, i, e - i * wide)
        e += QR_TPB
    barrier()
    _model_solve(t, d, a, home, n, tid)


def small_reset_kernel(t: PF, d: PF, roots: PF, rows: PF, a: PF, home: PF, n_in: Int32):
    """`LsqModel.reset`."""
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var wide = n + 1
    var stack = VF(rows)
    var e = tid
    while e < 2 * n * wide:
        var i = e // wide
        var j = e - i * wide
        if i < n:
            stack[e] = model_scaled_word(t, d, n, i, j)
        else:
            stack[e] = model_below_word(i - n, j, opt_sqrt(VF(roots)[i - n]))
        e += QR_TPB
    barrier()
    qr_panel_body(rows, a, 2 * n, wide, wide, 1, 0)
    barrier()
    _model_solve(t, d, a, home, n, tid)


def small_step_kernel[TRIAL: Bool](t: PF, d: PF, a: PF, home: PF, rows: PF, c: PF, strip: PF, at: PF, trial: PF,
                                   n_in: Int32, points: Int32, delta: Float32, alpha: Float32):
    """optimize/lsq_body.mojo `_Region.step`, statement for statement: thread 0 decides, the block solves. `points`: the
    rank test's count. TRIAL: the point at + D p, into `trial`."""
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var wide = n + 1
    var own = VF(strip)
    var p = own.words_from(SS_STEP * n)
    var g = own.words_from(SS_GRADIENT * n)
    var scale = VF(d)
    var walk = RegionWalk()  # (thread 0's, as the numbers below; the others are told `go` and `root`)
    var gn = Float32(0)
    var norm = Float32(0)
    var slope = Float32(0)
    var bent = Float32(0)
    var solved = False
    var inside = False
    var go = Float32(0)
    var root = Float32(0)
    if tid == 0:
        var start = RegionStart(home, n, Int(points))
        inside = start.inside(delta)
        if inside:
            for k in range(n):  # over the unknowns
                p[k] = -VF(home)[MH_STEP * n + k]
            bent = start.bent
        else:
            for k in range(n):  # over the unknowns
                g[k] = _nd_mul(scale[k], VF(home)[MH_GRADIENT * n + k])
            gn = region_norm(g, n)
            walk = RegionWalk(start, gn, delta, alpha)
            walk.aim()
            root = opt_sqrt(walk.alpha)
            go = Float32(1)
    go = _told(tid, go)
    root = _told(tid, root)
    var trials = 0
    while go != Float32(0):  # over the trials of alpha
        var stack = VF(rows)
        var e = tid
        while e < 2 * n * wide:
            var i = e // wide
            stack[e] = VF(a)[e] if i < n else model_below_word(i - n, e - i * wide, root)
            e += QR_TPB
        barrier()
        qr_panel_body(rows, c, 2 * n, wide, wide, 1, 0)
        barrier()
        _model_solve(t, d, c, strip, n, tid)
        trials += 1
        if tid == 0:
            solved = region_damped(own, n, p, norm, slope, bent)
            if walk.judge(solved, norm, slope) or trials == REGION_TRIALS:
                go = Float32(0)
            else:
                walk.aim()
                root = opt_sqrt(walk.alpha)
        go = _told(tid, go)
        root = _told(tid, root)
    if tid == 0:
        if not inside:
            region_finish(solved, norm, delta, gn, g, n, p, bent)
        own[SS_PARTS * n] = walk.alpha
        own[SS_PARTS * n + 1] = bent
        comptime if TRIAL:
            var to = VF(trial)
            for k in range(n):  # over the unknowns
                to[k] = _nd_add(VF(at)[k], _nd_mul(scale[k], p[k]))


def small_newton_kernel(t: PF, free: PI, rows: PF, c: PF, home: PF, n_in: Int32, kept_in: Int32, tall_in: Int32,
                        ridge: Float32):
    """`LsqModel.newton`."""
    var tid = Int(thread_idx.x)
    var kept = Int(kept_in)
    var tall = Int(tall_in)
    var wide = kept + 1
    var stack = VF(rows)
    var e = tid
    while e < tall * wide:
        var i = e // wide
        stack[e] = model_free_word(t, free, Int(n_in), kept, i, e - i * wide, ridge)
        e += QR_TPB
    barrier()
    qr_panel_body(rows, c, tall, wide, wide, 1, 0)
    barrier()
    var k = tid
    while k < kept:
        model_load_cell(c, home, wide, kept, k)
        k += QR_TPB
    barrier()
    _block_solve[TRI_UPPER](c, wide, kept, home.unsafe_offset(MH_STEP * kept), tid)


# ---------------------------------------------------------------- the launches


@fieldwise_init
struct SmallStep(ImplicitlyCopyable, Movable):
    """A step asked for: its radius, the alpha it starts from, the rank test's count; `trial`: the cost of the point it leads
    to as well."""

    var delta: Float32
    var alpha: Float32
    var points: Int
    var trial: Bool


def small_open(mut model: LsqModel, mut dev: LsqDevice, x: PF, scale: PF, flags: Int, loss: Int, f_scale: Float32,
               jac: Bool, keep: Bool, solve: Bool) raises:
    """The model at x, and with `solve` its Gauss-Newton solve: `LsqProblem.linearize`'s launches, `small_run` reads them.
    x and `scale` are the caller's, alive to that read. Enqueued (but for `lsq_factor_enqueue`'s wait in slices)."""
    var ctx = _ctx()
    var n = model.n
    var wide = n + 1
    var at = model.point(x)
    lsq_rows_enqueue(ctx, dev, at, flags, loss, f_scale)
    model.diagonal(scale)
    var t = model.held[_M_T].copy()
    var d = model.held[_M_D].copy()
    var a = model.held[_M_A].copy()
    var home = model.held[_M_HOME].copy()
    var rows = lsq_device_kept(dev, False)
    var slices = lsq_factor_scratch(dev)
    var count = qr_slice_count(dev.tall, wide)
    var j_in = Int32(1 if jac else 0)
    var k_in = Int32(1 if keep else 0)
    var s_in = Int32(1 if solve else 0)
    if count == 1 and small_fits(dev.tall, wide):
        ctx.enqueue_function[small_open_kernel[True]](
            _raw(rows), _raw(t), _raw(d), _raw(a), _raw(home), Int32(n), Int32(dev.tall), j_in, k_in, s_in,
            grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    elif count > 1 and small_fits(dev.tall // count + 1, wide) and small_fits(count * wide, wide):
        # `qr_factor` in slices: each slice's triangle by a block of its own, then the triangle of the triangles
        ctx.enqueue_function[qr_panel_kernel](_raw(rows), _raw(slices), Int32(dev.tall), Int32(wide), Int32(wide),
                                              Int32(count), grid_dim=(count, 1, 1), block_dim=(QR_TPB, 1, 1))
        ctx.enqueue_function[small_open_kernel[True]](
            _raw(slices), _raw(t), _raw(d), _raw(a), _raw(home), Int32(n), Int32(count * wide), j_in, k_in, s_in,
            grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    else:
        lsq_factor_enqueue(ctx, dev)
        ctx.enqueue_function[small_open_kernel[False]](
            _raw(rows), _raw(t), _raw(d), _raw(a), _raw(home), Int32(n), Int32(0), j_in, k_in, s_in,
            grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    _ = at^  # (the solve's own buffers, held to its end)
    _ = t^
    _ = d^
    _ = a^
    _ = home^
    _ = rows^
    _ = slices^


def small_reset(mut model: LsqModel, d_at: PF, diag: PF) raises:
    """`LsqModel.reset` in one launch, nothing read: d_at and `diag` are the caller's, alive to the step's read."""
    var ctx = _ctx()
    model.diagonal(d_at)
    var t = model.held[_M_T].copy()
    var d = model.held[_M_D].copy()
    var roots = model.held[_M_ROOTS].copy()
    var rows = model.held[_M_ROWS].copy()
    var a = model.held[_M_A].copy()
    var home = model.held[_M_HOME].copy()
    ctx.enqueue_copy(dst_buf=roots, src_ptr=diag)
    ctx.enqueue_function[small_reset_kernel](_raw(t), _raw(d), _raw(roots), _raw(rows), _raw(a), _raw(home), Int32(model.n),
                                             grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    _ = t^  # (the solve's own buffers, held to its end)
    _ = d^
    _ = roots^
    _ = rows^
    _ = a^
    _ = home^


def _step_enqueue[TRIAL: Bool](ctx: DeviceContext, mut model: LsqModel, ask: SmallStep) raises:
    var t = model.held[_M_T].copy()
    var d = model.held[_M_D].copy()
    var a = model.held[_M_A].copy()
    var home = model.held[_M_HOME].copy()
    var rows = model.held[_M_ROWS].copy()
    var c = model.held[_M_C].copy()
    var strip = model.held[_M_STRIP].copy()
    var at = model.held[_M_AT].copy()
    var trial = model.held[_M_TRIAL].copy()
    ctx.enqueue_function[small_step_kernel[TRIAL]](
        _raw(t), _raw(d), _raw(a), _raw(home), _raw(rows), _raw(c), _raw(strip), _raw(at), _raw(trial), Int32(model.n),
        Int32(ask.points), ask.delta, ask.alpha, grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    _ = t^  # (the solve's own buffers, held to its end)
    _ = d^
    _ = a^
    _ = home^
    _ = rows^
    _ = c^
    _ = strip^
    _ = at^
    _ = trial^


def small_run(mut model: LsqModel, mut dev: LsqDevice, opened: Bool, step: Bool, ask: SmallStep, flags: Int, loss: Int,
              f_scale: Float32, mut last: List[Float32]) raises:
    """THE ONE READ (module note): behind what is queued, with `step` the step `ask` asks for and the terms of its trial
    point; then `opened`: the model's gradient and norms into `home`, and the step, its alpha and its image's square into
    `strip`, and the last words of the trial's sum into `last` (optimize/lsq_point.mojo `lsq_sum_finish`)."""
    var ctx = _ctx()
    var n = model.n
    var home = model.held[_M_HOME].copy()
    var strip = model.held[_M_STRIP].copy()
    var trial = model.held[_M_TRIAL].copy()
    var sums = strip.copy()
    if step:
        if ask.trial:
            _step_enqueue[True](ctx, model, ask)
            var left = 0
            sums = lsq_sum_enqueue(ctx, dev, trial, flags, loss, f_scale, left)
            last = List[Float32](length=left, fill=Float32(0))
        else:
            _step_enqueue[False](ctx, model, ask)
    var slopes = home.create_sub_buffer[DType.float32](MH_GRADIENT * n, 2 * n)
    var found = strip.create_sub_buffer[DType.float32](SS_STEP * n, n + 2)
    var words = sums.create_sub_buffer[DType.float32](0, max(len(last), 1))
    if opened:
        ctx.enqueue_copy(dst_ptr=_at(model.home).words_from(MH_GRADIENT * n).raw(), src_buf=slopes)
    if step:
        ctx.enqueue_copy(dst_ptr=model.strip.unsafe_ptr(), src_buf=found)
        if ask.trial:
            ctx.enqueue_copy(dst_ptr=last.unsafe_ptr(), src_buf=words)
    ctx.synchronize()
    _ = slopes^
    _ = found^
    _ = words^
    _ = sums^
    _ = trial^
    _ = strip^
    _ = home^


def small_newton(mut model: LsqModel, free: List[Int32], ridge: Float32) raises:
    """`LsqModel.newton` in one launch and one read; that method itself where so few columns are free that `qr_factor` cuts
    the rows into slices (another fold, on every column)."""
    var ctx = _ctx()
    var kept = len(free)
    var tall = model.n + 1 + (kept if ridge != Float32(0) else 0)
    if qr_slice_count(tall, kept + 1) != 1:
        model.newton(free, ridge)
        return
    var t = model.held[_M_T].copy()
    var rows = model.held[_M_ROWS].copy()
    var c = model.held[_M_C].copy()
    var home = model.held[_M_HOME].copy()
    var columns = _passive_up(ctx, free)
    ctx.enqueue_function[small_newton_kernel](
        _raw(t), columns.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _raw(rows), _raw(c), _raw(home), Int32(model.n),
        Int32(kept), Int32(tall), ridge, grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    model._read(ctx, 0, 2 * kept)
    _ = t^
    _ = rows^
    _ = c^
    _ = home^
    _ = columns^
    _ = len(free)
