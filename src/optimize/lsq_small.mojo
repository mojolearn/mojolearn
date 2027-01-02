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

ONE READ AN ITERATION, AND NO VECTOR IN IT (lane w1328). The point, the radius and the damping are the solve's strip's
(optimize/lsq_drive_words.mojo), which the step reads and writes on the device; the residuals of the trial point and the
stage that judges it are queued behind the step with no word read in between, so the host reads the strip's head once a
trial (optimize/lsq_drive.mojo). Before, the step's vector, its trial's sum and the model's gradient came home in that
read, x and D went up before it, and the first iteration read twice. What was queued ahead is dropped where a stage ends
the solve: the step reads the status first.

LAUNCHES, an iteration of n unknowns whose rows one launch makes: the rows (and the rows of zeros of a problem of at most n
points), the open, the method's stage, the step, the terms of the cost and the levels of its sum, the trial's stage.

UNSAFE MEMORY OPERATIONS: the kernels' arguments."""
from max.gpu import thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.width_num import Num, NumWords
from optimize.width_numbers import nadd as _nd_add, nmul as _nd_mul
from optimize.linalg_body import PF, PI, opt_sqrt
from optimize.lsq_device import (
    LsqDevice, _ctx, lsq_device_kept, lsq_factor_enqueue, lsq_factor_scratch, lsq_rows_enqueue,
)
from optimize.lsq_drive_words import DH_ALPHA, DH_BENT, DH_DELTA, DH_STATUS, DV_PH, DV_X, DV_XN, dv_at  # lane w1328
from optimize.lsq_model import (
    LsqModel, LsqWords, MH_GRADIENT, MH_STEP, MH_TURNED, SS_GRADIENT, SS_STEP, _M_A, _M_C, _M_D, _M_HOME, _M_ROOTS,
    _M_ROWS, _M_STRIP, _M_T, _raw, model_below_word, model_between_cell, model_column_cell, model_free_word,
    model_load_cell, model_scaled_word,
)
from optimize.lsq_region import (
    REGION_TRIALS, RegionStart, RegionWalk, region_damped, region_finish, region_norm,
)
from optimize.lsq_whole import TRI_TURNED, TRI_UPPER, WHOLE_BLOCK, tri_block_cell, tri_rest_cell
from optimize.simplex_body import VF
from optimize.words import OPT_LP_LAUNCH_WORDS
from x_decomp.householder_qr import QR_TPB, qr_panel_body, qr_panel_kernel, qr_slice_count

#: a solve's numbers as optimize/lsq_region.mojo takes them. THIS FORM IS FLOAT32 ALONE (lane S10e): its factorization, x_decomp/householder_qr.mojo
#: `qr_panel_body`, is a hand-tuned float32 kernel. A binary64 solve is never `small` (`LsqProblem.open`): optimize/lsq_model.mojo's launches run it,
#: and the launches below are written over the word W only for the problem's types: they are compiled for float32 alone (their callers' `comptime if`)
comptime _NW = NumWords[DType.float32]
comptime _N = Num[DType.float32]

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
        model_load_cell[DType.float32](r, dst, n + 1, n, k)
        k += QR_TPB
    barrier()
    _block_solve[TRI_UPPER](r, n + 1, n, dst.unsafe_offset(MH_STEP * n), tid)
    var u = tid
    while u < 2 * n:
        model_between_cell[DType.float32](t, d, dst, n, u)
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
        model_column_cell[DType.float32](t, d, home, n, k, k + 1, jac != Int32(0), keep != Int32(0))
        k += QR_TPB
    barrier()
    if solve == Int32(0):
        return
    var e = tid
    var scaled = VF(a)
    while e < n * wide:
        var i = e // wide
        scaled[e] = model_scaled_word[DType.float32](t, d, n, i, e - i * wide)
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
            stack[e] = model_scaled_word[DType.float32](t, d, n, i, j)
        else:
            stack[e] = model_below_word(i - n, j, opt_sqrt(VF(roots)[i - n]))
        e += QR_TPB
    barrier()
    qr_panel_body(rows, a, 2 * n, wide, wide, 1, 0)
    barrier()
    _model_solve(t, d, a, home, n, tid)


def small_step_kernel[TRIAL: Bool](t: PF, d: PF, a: PF, home: PF, rows: PF, c: PF, strip: PF, drive: PF, n_in: Int32,
                                   points: Int32):
    """optimize/lsq_region.mojo's walk, statement for statement (as optimize/lsq_drive_cells.mojo's `walk_start_cell`
    and `judge_cell` run it a launch a trial): thread 0 decides, the block solves. `points`: the rank test's count.
    `drive`: the solve's strip (optimize/lsq_drive_words.mojo): the radius and the damping are its head's, the step goes
    to its DV_PH with its damping and `bent` in the head, and TRIAL writes the point x + D p at its DV_XN. A solve whose
    status says it has ended takes no step: what was queued behind its last stage moves no word."""
    var tid = Int(thread_idx.x)
    var n = Int(n_in)
    var wide = n + 1
    var own = _NW(strip)
    var head = _NW(drive)
    var p = own.words_from(SS_STEP * n)
    var g = own.words_from(SS_GRADIENT * n)
    var scale = _NW(d)
    var walk = RegionWalk[DType.float32]()  # (thread 0's, as the numbers below; the others are told `root`)
    var delta = _N(0)
    var live = False
    var gn = _N(0)
    var norm = _N(0)
    var slope = _N(0)
    var bent = _N(0)
    var solved = False
    var inside = False
    var root = Float32(-1)  # the damping's root; below 0: no trial follows (one word told a trial, its two barriers)
    if tid == 0:
        live = head[DH_STATUS] < _N(0)
        delta = head[DH_DELTA]
    if live:
        var alpha = head[DH_ALPHA]
        var start = RegionStart[DType.float32](home, n, Int(points))
        inside = start.inside(delta)
        if inside:
            for k in range(n):  # over the unknowns
                p[k] = -_NW(home)[MH_STEP * n + k]
            bent = start.bent
        else:
            for k in range(n):  # over the unknowns
                g[k] = _nd_mul(scale[k], _NW(home)[MH_GRADIENT * n + k])
            gn = region_norm(g, n)
            walk = RegionWalk[DType.float32](start, gn, delta, alpha)
            walk.aim()
            root = opt_sqrt(walk.alpha.w)
    root = _told(tid, root)
    var trials = 0
    while not (root < Float32(0)):  # over the trials of alpha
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
                root = Float32(-1)
            else:
                walk.aim()
                root = opt_sqrt(walk.alpha.w)
        root = _told(tid, root)
    if live:
        if not inside:
            region_finish(solved, norm, delta, gn, g, n, p, bent)
        var step = head.words_from(dv_at(n, DV_PH))
        head[DH_ALPHA] = walk.alpha
        head[DH_BENT] = bent
        for k in range(n):  # over the unknowns
            step[k] = p[k]
        comptime if TRIAL:
            var x = head.words_from(dv_at(n, DV_X))
            var xn = head.words_from(dv_at(n, DV_XN))
            for k in range(n):  # over the unknowns
                xn[k] = _nd_add(x[k], _nd_mul(scale[k], p[k]))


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
        stack[e] = model_free_word[DType.float32](t, free, Int(n_in), kept, i, e - i * wide, ridge)
        e += QR_TPB
    barrier()
    qr_panel_body(rows, c, tall, wide, wide, 1, 0)
    barrier()
    var k = tid
    while k < kept:
        model_load_cell[DType.float32](c, home, wide, kept, k)
        k += QR_TPB
    barrier()
    _block_solve[TRI_UPPER](c, wide, kept, home.unsafe_offset(MH_STEP * kept), tid)


# ---------------------------------------------------------------- the launches


@always_inline
def _p[W: DType, //](mut buffer: DeviceBuffer[W]) -> PF:
    """A float32 solve's buffer as its kernels take it (a binary64 one does not compile here)."""
    return rebind[PF](_raw(buffer))


def small_open_at[W: DType, //](mut model: LsqModel[W], mut dev: LsqDevice[W], mut at: DeviceBuffer[W], flags: Int, loss: Int,
                                f_scale: Scalar[W], jac: Bool, keep: Bool, solve: Bool) raises:
    """The model at the point that lies in `at` on the device (words of the solve's strip), with D where
    `LsqModel.diagonal` left it: the rows, their triangle, the gradient and the norms, and with `solve` the Gauss-Newton
    solve, all left in the model's buffers. Enqueued (but for `lsq_factor_enqueue`'s wait in slices); nothing read."""
    var ctx = _ctx()
    var n = model.n
    var wide = n + 1
    lsq_rows_enqueue(ctx, dev, at, flags, loss, f_scale)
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
            _p(rows), _p(t), _p(d), _p(a), _p(home), Int32(n), Int32(dev.tall), j_in, k_in, s_in,
            grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    elif count > 1 and small_fits(dev.tall // count + 1, wide) and small_fits(count * wide, wide):
        # `qr_factor` in slices: each slice's triangle by a block of its own, then the triangle of the triangles
        ctx.enqueue_function[qr_panel_kernel](_p(rows), _p(slices),Int32(dev.tall), Int32(wide), Int32(wide),
                                              Int32(count), grid_dim=(count, 1, 1), block_dim=(QR_TPB, 1, 1))
        ctx.enqueue_function[small_open_kernel[True]](
            _p(slices), _p(t), _p(d), _p(a), _p(home), Int32(n), Int32(count * wide), j_in, k_in, s_in,
            grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    else:
        lsq_factor_enqueue(ctx, dev)
        ctx.enqueue_function[small_open_kernel[False]](
            _p(rows), _p(t), _p(d), _p(a), _p(home), Int32(n), Int32(0), j_in, k_in, s_in,
            grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    _ = t^  # (the solve's own buffers, held to its end)
    _ = d^
    _ = a^
    _ = home^
    _ = rows^
    _ = slices^


def small_reset[W: DType, //](mut model: LsqModel[W], src: LsqWords[W], d_first: Int, diag_first: Int) raises:
    """`LsqModel.reset` in one launch, D and the bounds' diagonal block read from the solve's strip where they lie.
    Enqueued; nothing read."""
    var ctx = _ctx()
    model.diagonal(src, d_first)
    var t = model.held[_M_T].copy()
    var d = model.held[_M_D].copy()
    var roots = model.held[_M_ROOTS].copy()
    var part = src.view(diag_first, model.n)
    ctx.enqueue_copy(dst_buf=roots, src_buf=part)
    _ = part^  # a view: the strip outlives the next wait
    var rows = model.held[_M_ROWS].copy()
    var a = model.held[_M_A].copy()
    var home = model.held[_M_HOME].copy()
    ctx.enqueue_function[small_reset_kernel](_p(t), _p(d), _p(roots), _p(rows), _p(a), _p(home), Int32(model.n),
                                             grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    _ = t^  # (the solve's own buffers, held to its end)
    _ = d^
    _ = roots^
    _ = rows^
    _ = a^
    _ = home^


def small_step[W: DType, //, TRIAL: Bool](mut model: LsqModel[W], src: LsqWords[W], points: Int) raises:
    """One step of the solve whose strip is `src`: More's whole walk for the radius and the damping of its head, the step
    left in it and, TRIAL, the point it leads to (`small_step_kernel`). `points`: the rank test's count. Enqueued;
    nothing read."""
    var ctx = _ctx()
    var t = model.held[_M_T].copy()
    var d = model.held[_M_D].copy()
    var a = model.held[_M_A].copy()
    var home = model.held[_M_HOME].copy()
    var rows = model.held[_M_ROWS].copy()
    var c = model.held[_M_C].copy()
    var strip = model.held[_M_STRIP].copy()
    var drive = src.held[0].copy()
    ctx.enqueue_function[small_step_kernel[TRIAL]](
        _p(t), _p(d), _p(a), _p(home), _p(rows), _p(c), _p(strip), _p(drive), Int32(model.n),
        Int32(points), grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    _ = t^  # (the solve's own buffers, held to its end)
    _ = d^
    _ = a^
    _ = home^
    _ = rows^
    _ = c^
    _ = strip^
    _ = drive^


def small_newton[W: DType, //](mut model: LsqModel[W], src: LsqWords[W], kept: Int, ridge: Scalar[W]) raises:
    """`LsqModel.newton` of the `kept` free columns named in the strip's int32 words, in one launch (nothing sent up,
    nothing read); that method itself where so few columns are free that `qr_factor` cuts the rows into slices (another
    fold, on every column)."""
    var tall = model.n + 1 + (kept if rebind[Float32](ridge) != Float32(0) else 0)
    if qr_slice_count(tall, kept + 1) != 1:
        model.newton(src, kept, ridge)
        return
    var ctx = _ctx()
    var t = model.held[_M_T].copy()
    var rows = model.held[_M_ROWS].copy()
    var c = model.held[_M_C].copy()
    var home = model.held[_M_HOME].copy()
    var columns = src.held_free[0].copy()
    ctx.enqueue_function[small_newton_kernel](
        _p(t), columns.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _p(rows), _p(c), _p(home), Int32(model.n),
        Int32(kept), Int32(tall), rebind[Float32](ridge), grid_dim=(1, 1, 1), block_dim=(QR_TPB, 1, 1))
    _ = t^  # (the solve's own buffers, held to its end)
    _ = rows^
    _ = c^
    _ = home^
    _ = columns^
