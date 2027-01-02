# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORDER OF A LEAST-SQUARES SOLVE'S LAUNCHES (lane w1328, 2026-12-31): scipy's trf and dogbox and MINPACK's lm for
least_squares, leastsq, curve_fit and root(method='lm'), with the unknowns where the library computes.

What a method does with the unknowns is optimize/lsq_drive_cells.mojo's stages over the solve's strip
(optimize/lsq_drive_words.mojo); what it asks of the data is `LsqProblem`'s (optimize/lsq_body.mojo) and of the model
`LsqModel`'s (optimize/lsq_model.mojo, lsq_small.mojo, lsq_products.mojo). What is here is what stays the host's: WHICH
launch comes next. The three functions below queue the passes and the stages in the methods' order and read the strip's
head (DH_READ words) where that order depends on it:

    lm, trf without bounds, few unknowns   one read a trial: the model, the step, the trial's cost and its judgment are
                                           queued behind one another (a stage behind a solve that ended does nothing)
    the same, many unknowns                one for the walk's start, one a damped factorization (some 2 n launches that
                                           are not queued on a guess), one a trial
    trf with bounds                        one more where the step's first part says which products the rest needs
    dogbox                                 the free columns' count, their rank, a trial
    tr_solver='lsmr'                       LSMR's own polls (its state's two words), one a trial

No vector of the unknowns comes to the host during a solve, and none goes up but the start, the scale and the bounds, once.
In a CPU library a stage is its cell called on the same words in a list and a read is nothing: one body on every column.

`LsqDrive` also hands the answers over: left on the device for a call that was lent an array (`leave`, `leave_grad`),
brought home for a host call by copies that are queued (`take_queue`, `grad_queue`) and read behind ONE wait, `look`'s,
with the head (audit w1334: the solution and the gradient each waited, and lm's end waited a third time).

WHAT A CALL WAS LENT BESIDE ITS START (audit w1334): bounds given as tensors on the device are checked and placed
there (`lsq_bounds_there`: one launch, two flags read) and copied into the strip (`LsqDrive.bounds_from`); curve_fit's
sigma of one error a point is inverted there (`lsq_inverse_there`).

CARE: once a solve but for the stages; a stage is one launch (six handles copied, no allocation), a read one copy and
one wait. State: none. UNSAFE MEMORY OPERATIONS: the kernel's arguments; the lists' addresses of a CPU library's stage,
each list the solve's own."""
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import _nd_div
from core.device_lent import device_view, publish_words
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.width_num import Num, ninf, nint
from optimize.linalg_body import PF, PI
from optimize.lsq_body import LsqProblem, LsqSettings
from optimize.lsq_cells import LSQ_BAD_START, lsq_ints_at
from optimize.lsq_steps import lsq_feasible_start
from optimize.stepper_call import stepper_dtype
from pkpd.width_steps import WPtr, oint, om, oq
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid, _up
from optimize.lsq_drive_cells import drive_cell
from optimize.lsq_drive_words import (
    DH_BENT, DH_COST, DH_GO, DH_HIGH, DH_INSIDE, DH_KEPT, DH_LOW, DH_NEED, DH_NEXT, DH_NFEV, DH_OUTSIDE, DH_READ, DH_RIDGE,
    DH_ROOT, DH_STATUS, DH_FRESH, DN_CURVE, DN_END, DN_MODEL, DN_RADIUS, DS_BOUNDED, DS_DAMP, DS_FACTOR, DS_FTOL,
    DS_F_SCALE, DS_GTOL, DS_JAC, DS_LM, DS_LOSS, DS_MAX_NFEV, DS_REGULARIZE, DS_XTOL, DV_C, DV_D, DV_DIAG, DV_GH,
    DV_HI, DV_LO, DV_NEWTON, DV_PH, DV_Q0, DV_Q1, DV_SCALE, DV_STEP, DV_X, DV_XN, OPT_AGAIN, OPT_CURVED, OPT_LSMR,
    OPT_WALK, ST_BEGIN, ST_DOG_DECIDE, ST_DOG_FIRST, ST_DOG_MODEL, ST_DOG_NEWTON, ST_DOG_RANK, ST_JUDGE, ST_LM_DECIDE,
    ST_LM_END, ST_LM_MODEL, ST_PLANE_A, ST_PLANE_B, ST_PLANE_C, ST_PLANE_D, ST_REGION, ST_SELECT_A, ST_SELECT_B,
    ST_TRF_DECIDE, ST_TRF_FIRST, ST_TRF_MODEL, drive_words, dv_at,
)
from optimize.lsq_lsmr_body import LsmrSettings, _asked
from optimize.lsq_model import LsqWords, MH_GRADIENT, _M_CURVES, _M_D, _M_HOME, _M_ROOTS, _M_T, _at, _raw
from optimize.lsq_products import LsmrWords
from optimize.row_answers import opt_whole_kernel
from optimize.lsq_small import small_newton, small_reset, small_step
from optimize.simplex_body import VI

#: what `lsq_bounds_there` answers, OR-ed
comptime BOUNDS_CROSSED = 1  # some lower bound is not strictly below its upper one
comptime BOUNDS_FINITE = 2   # some side of some variable is finite


def lsq_drive_kernel[S: Int, W: DType](w: WPtr[W], home: WPtr[W], d: WPtr[W], sums: WPtr[W], work: WPtr[W], t: WPtr[W], free: PI, n: Int32,
                                       points: Int32, left: Int32, pairs_at: Int32, opt: Int32):
    """Stage S of a solve (optimize/lsq_drive_cells.mojo `drive_cell`) by thread 0 of the launch's one block."""
    if _gid() != 0:
        return
    drive_cell[S, W](w, home, d, sums, work, t, free, Int(n), Int(points), Int(left), Int(pairs_at), Int(opt))


def lsq_scale_kernel[W: DType](cov: WPtr[W], w: WPtr[W], count: Int32, freedom: Scalar[W]):
    """Thread e: word e of a covariance times the residuals' variance, 2 cost / `freedom` (the points less the unknowns),
    the cost the solve's own (curve_fit without absolute_sigma)."""
    var e = _gid()
    if e < Int(count):
        var s2 = oq(om(oint[W](2), w[unsafe_offset=DH_COST]), freedom)
        cov[unsafe_offset=e] = om(s2, cov[unsafe_offset=e])


def lsq_bounds_kernel[W: DType](lower: WPtr[W], upper: WPtr[W], dst: WPtr[W], flags: PI, n: Int32, lows: Int32, highs: Int32):
    """Thread k: the bounds of variable k of a call that was lent a side of them on the device (audit w1334): lb_k and
    ub_k (`lows`, `highs`: the words of each side: n, or 1 for one number of every variable, or 0 for a side that is
    absent: -inf, inf) into dst[k] and dst[n + k], and scipy's feasible start for them (optimize/lsq_steps.mojo
    `lsq_feasible_start`) into dst[2 n + k]; 1 stored in flags[0] where lb_k is not strictly below ub_k (a NaN
    included), in flags[1] where a side is finite. The flags start at 0 and only 1 is ever stored, so the threads'
    order does not matter (core/device_lent.mojo `lent_marks_kernel`'s form)."""
    var k = _gid()
    var count = Int(n)
    if k >= count:
        return
    var none = ninf[W]()
    var lo = -none
    var hi = none
    if lows != Int32(0):
        var low_at = k if lows != Int32(1) else 0
        lo = Num[W](lower[unsafe_offset=low_at])
    if highs != Int32(0):
        var high_at = k if highs != Int32(1) else 0
        hi = Num[W](upper[unsafe_offset=high_at])
    dst[unsafe_offset=k] = lo.w
    dst[unsafe_offset=count + k] = hi.w
    dst[unsafe_offset=2 * count + k] = lsq_feasible_start(lo, hi).w
    if not (lo < hi):
        flags[unsafe_offset=0] = Int32(1)
    if lo > -none or hi < none:
        flags[unsafe_offset=1] = Int32(1)


def lsq_inverse_kernel(sigma: PF, dst: PF, m: Int32, count: Int32):
    """Thread i: 1 / sigma of point i (`count` 1: one error for every point), the weight curve_fit's residual of that
    point is multiplied by: optimize/lsq_fn_entry.mojo `_inverses`' quotient, of errors that lie on the device (audit
    w1334)."""
    var i = _gid()
    if i < Int(m):
        var which = i if count != Int32(1) else 0
        dst[unsafe_offset=i] = _nd_div(Float32(1), sigma[unsafe_offset=which])


def lsq_bounds_there[W: DType, //](low_at: Int, lows: Int, low_lent: Bool, high_at: Int, highs: Int, high_lent: Bool, n: Int,
                                   mut held: List[DeviceBuffer[W]]) raises -> Int:
    """scipy's `prepare_bounds` and its two tests, of bounds of which a side was given as a tensor on the device (audit
    w1334: such bounds came to the host for the tests): `lows` words of the lower side at `low_at` (`low_lent`: device
    words, read where they lie; else host words, sent up; 0 words: absent) and the upper side likewise, for n
    variables. Appends to `held` 3 n device words: lb, ub, and the feasible start (`lsq_bounds_kernel`); answers
    BOUNDS_CROSSED | BOUNDS_FINITE. One launch, two flags read, one wait; no bound comes home. Once per such call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _ctx()
        var lower = _up[W](ctx, low_at, lows, low_lent)
        var upper = _up[W](ctx, high_at, highs, high_lent)
        var dst = ctx.enqueue_create_buffer[W](3 * n)
        var flags = ctx.enqueue_create_buffer[DType.int32](2)
        ctx.enqueue_memset(flags, Int32(0))
        ctx.enqueue_function[lsq_bounds_kernel[W]](
            _raw(lower), _raw(upper), _raw(dst), flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(n),
            Int32(lows), Int32(highs), grid_dim=(_grid(n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        var home = List[Int32](length=2, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
        ctx.synchronize()
        _ = flags^  # written by the launch and read by the copy: named after the wait
        _ = lower^
        _ = upper^
        held.append(dst^)
        return (BOUNDS_CROSSED if home[0] != 0 else 0) | (BOUNDS_FINITE if home[1] != 0 else 0)


def lsq_inverse_there(sigma_at: Int, count: Int, m: Int, mut held: List[DeviceBuffer[DType.float32]]) raises -> Int:
    """The weights 1 / sigma of m points from the `count` errors (m, or 1) that lie at device `sigma_at`, made there
    (`lsq_inverse_kernel`): appended to `held`, which the caller keeps to the solve's end; answers their device
    address (`LsqProblem.lend_weights`). Enqueued. Once per such call."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = _ctx()
        var sigma = device_view[DType.float32](ctx, sigma_at, count)
        var w = ctx.enqueue_create_buffer[DType.float32](m)
        ctx.enqueue_function[lsq_inverse_kernel](_raw(sigma), _raw(w), Int32(m), Int32(count),
                                                 grid_dim=(_grid(m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        var address = Int(w.unsafe_ptr())
        held.append(w^)
        _ = sigma^  # a view: the lender keeps its words to the call's end
        return address


struct LsqDrive[W: DType](Movable):
    """One solve's strip and its head as the host last read it (module note)."""

    var n: Int
    var points: Int
    var words: LsqWords[Self.W]
    var head: List[Scalar[Self.W]]

    def __init__(out self, n: Int, points: Int, o: LsqSettings[Self.W], x: List[Scalar[Self.W]], x_there: Int,
                 scale: List[Scalar[Self.W]], bounds: List[Scalar[Self.W]], bounded: Bool, lm: Bool, factor: Scalar[Self.W],
                 inner: LsmrSettings[Self.W], ones: Bool) raises:
        """The strip of a solve of n unknowns and `points` residuals: the settings; the start, `x` (n host words) or the
        n words that lie at device `x_there` (not 0: copied over the strip's there, nothing comes home); `scale`
        (x_scale, n words); `bounds` (lb then ub). `lm`: D is the model's own diagonal; `ones`: D is 1 (dogbox scales its
        box, not J). Sent up once in a GPU library; enqueued."""
        var words = List[Scalar[Self.W]](length=drive_words(n), fill=oint[Self.W](0))
        words[DH_STATUS] = oint[Self.W](-1)
        words[DS_FTOL] = o.ftol
        words[DS_XTOL] = o.xtol
        words[DS_GTOL] = o.gtol
        words[DS_MAX_NFEV] = oint[Self.W](o.max_nfev)
        words[DS_JAC] = oint[Self.W](1 if o.jac_scale else 0)
        words[DS_BOUNDED] = oint[Self.W](1 if bounded else 0)
        words[DS_LOSS] = oint[Self.W](o.loss)
        words[DS_F_SCALE] = o.f_scale
        words[DS_FACTOR] = factor
        words[DS_LM] = oint[Self.W](1 if lm else 0)
        words[DS_DAMP] = inner.damp
        words[DS_REGULARIZE] = oint[Self.W](1 if inner.regularize else 0)
        for k in range(n):  # admission: the unknowns' start, scale and bounds
            if x_there == 0:
                words[dv_at(n, DV_X) + k] = x[k]
            words[dv_at(n, DV_SCALE) + k] = scale[k]
            words[dv_at(n, DV_LO) + k] = bounds[k]
            words[dv_at(n, DV_HI) + k] = bounds[n + k]
            if ones:
                words[dv_at(n, DV_D) + k] = oint[Self.W](1)
        self.n = n
        self.points = points
        self.head = List[Scalar[Self.W]](length=DH_READ, fill=oint[Self.W](0))
        self.head[DH_STATUS] = oint[Self.W](-1)
        self.words = LsqWords[Self.W](n, words^)
        if x_there != 0:
            self.words.lend(dv_at(n, DV_X), x_there, n)

    def stage[S: Int](mut self, mut problem: LsqProblem[Self.W], opt: Int = 0) raises:
        """Stage S on the strip, behind everything queued (module note). Enqueued; in a CPU library, run."""
        var pairs_at = problem.model.pairs_at()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            drive_cell[S, Self.W](_at(self.words.words).raw(), _at(problem.model.home).raw(), _at(problem.model.d).raw(), _at(problem.tail).raw(),
                          _at(problem.model.work).raw(), _at(problem.model.t).raw(),
                          VI(lsq_ints_at(Int(self.words.free.unsafe_ptr()))), self.n, self.points, problem.left,
                          pairs_at, opt)
        else:
            var ctx = _ctx()
            var w = self.words.held[0].copy()
            var home = problem.model.held[_M_HOME].copy()
            var d = problem.model.held[_M_D].copy()
            var work = problem.model.held[_M_CURVES].copy()
            var t = problem.model.held[_M_T].copy()
            # (before the solve's first cost no stage reads a sum: any words of the solve's own stand in; one
            # handle is taken a stage, not that one and then the sums')
            var sums = (problem.sums[0].copy() if len(problem.sums) > 0
                        else problem.model.held[_M_ROOTS].copy())
            var free = self.words.held_free[0].copy()
            ctx.enqueue_function[lsq_drive_kernel[S, Self.W]](
                _raw(w), _raw(home), _raw(d), _raw(sums), _raw(work), _raw(t),
                free.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(self.n), Int32(self.points),
                Int32(problem.left), Int32(pairs_at), Int32(opt), grid_dim=(1, 1, 1), block_dim=(LSQ_TPB, 1, 1))
            _ = w^  # (the solve's own buffers, held to its end)
            _ = home^
            _ = d^
            _ = work^
            _ = t^
            _ = sums^
            _ = free^

    def look(mut self) raises:
        """The head's words home, behind everything queued: the one read between two decisions of the order. Nothing in a
        CPU library, whose head is the list's. (Not named `read`: AGENTS.md part 6.)"""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var part = self.words.view(0, DH_READ)
            ctx.enqueue_copy(dst_ptr=self.head.unsafe_ptr(), src_buf=part)
            ctx.synchronize()
            _ = part^

    @always_inline
    def h(self, k: Int) -> Num[Self.W]:
        """Word k of the head, as last read."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return Num[Self.W](self.words.words[k])
        else:
            return Num[Self.W](self.head[k])

    @always_inline
    def code(self, k: Int) -> Int:
        """Whole number k of the head (a status, a count, a flag), as last read."""
        return self.h(k).count()

    def bad(self) -> Bool:
        """The solve did not start: a residual at the start is not finite, or the start lies outside the bounds."""
        return self.code(DH_STATUS) == LSQ_BAD_START or self.code(DH_OUTSIDE) != 0

    # ---- the answers

    def take_queue(mut self, first: Int, count: Int) raises -> List[Scalar[Self.W]]:
        """`count` words of the strip from `first` on, for the host: a host call's answer. In a GPU library their copy
        home is QUEUED: the list holds them after the caller's next wait (`look`), one wait for every answer of the
        call (audit w1334: each answer waited for itself)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var l = List[Scalar[Self.W]](capacity=count)
            for k in range(count):  # PACK: the answer's words
                l.append(self.words.words[first + k])
            return l^
        else:
            var l = List[Scalar[Self.W]](length=count, fill=oint[Self.W](0))
            var part = self.words.view(first, count)
            _ctx().enqueue_copy(dst_ptr=l.unsafe_ptr(), src_buf=part)
            _ = part^  # a view: the strip outlives the caller's wait
            return l^

    def grad_queue(mut self, mut problem: LsqProblem[Self.W]) raises -> List[Scalar[Self.W]]:
        """The gradient of the last model, for the host: a host call's answer, as `take_queue`."""
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var l = List[Scalar[Self.W]](capacity=n)
            for k in range(n):  # PACK: the answer's words
                l.append(problem.model.home[MH_GRADIENT * n + k])
            return l^
        else:
            var l = List[Scalar[Self.W]](length=n, fill=oint[Self.W](0))
            var home = problem.model.held[_M_HOME].copy()
            var part = home.create_sub_buffer[Self.W](MH_GRADIENT * n, n)
            _ctx().enqueue_copy(dst_ptr=l.unsafe_ptr(), src_buf=part)
            _ = part^  # a view: the model's words outlive the caller's wait
            _ = home^
            return l^

    def bounds_from(mut self, mut src: DeviceBuffer[Self.W], start: Bool) raises:
        """In a GPU library, of a call that was lent a side of its bounds on the device: the 2 n words of lb and ub that
        `lsq_bounds_there` placed in `src` copied over the strip's (DV_LO and DV_HI lie one behind the other); `start`:
        the feasible start that lies behind them, over the strip's point (curve_fit without p0). Enqueued; the caller
        holds `src` to the solve's end."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var n = self.n
            self.words.place(dv_at(n, DV_LO), src, 0, 2 * n)
            if start:
                self.words.place(dv_at(n, DV_X), src, 2 * n, n)

    def leave(mut self, first: Int, count: Int, address: Int) raises:
        """In a GPU library: `count` words of the strip from `first` on copied into an answer's own device words at
        `address` and published there. Enqueued: the caller waits before it hands the answer over."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var part = self.words.view(first, count)
            var answer = device_view[Self.W](ctx, address, count)
            ctx.enqueue_copy(dst_buf=answer, src_buf=part)
            publish_words(ctx, address, count, stepper_dtype[Self.W]())
            _ = part^    # views: the strip and the answer's words outlive the caller's wait
            _ = answer^

    def leave_grad(mut self, mut problem: LsqProblem[Self.W], address: Int) raises:
        """In a GPU library: the gradient of the last model into an answer's own device words, as `leave`."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var n = self.n
            var home = problem.model.held[_M_HOME].copy()
            var part = home.create_sub_buffer[Self.W](MH_GRADIENT * n, n)
            var answer = device_view[Self.W](ctx, address, n)
            ctx.enqueue_copy(dst_buf=answer, src_buf=part)
            publish_words(ctx, address, n, stepper_dtype[Self.W]())
            _ = part^
            _ = answer^
            _ = home^

    def leave_codes(mut self, first: Int, count: Int, address: Int) raises:
        """In a GPU library: `count` whole numbers the strip holds as its words from `first` on, as int32 words of an
        answer at device `address` (the active mask). Enqueued."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var w = self.words.held[0].copy()
            var answer = device_view[DType.int32](ctx, address, count)
            ctx.enqueue_function[opt_whole_kernel[Self.W]](
                _raw(w).unsafe_offset(first), answer.unsafe_ptr(), Int64(count), grid_dim=(_grid(count), 1, 1),
                block_dim=(LSQ_TPB, 1, 1))
            _ = answer^  # a view: the words are the answer's own
            _ = w^

    def scale_there(mut self, address: Int, count: Int, freedom: Int) raises:
        """In a GPU library: the `count` words of a covariance at device `address` times the residuals' variance
        (`lsq_scale_kernel`), then published. Enqueued."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = _ctx()
            var w = self.words.held[0].copy()
            var cov = device_view[Self.W](ctx, address, count)
            ctx.enqueue_function[lsq_scale_kernel[Self.W]](_raw(cov), _raw(w), Int32(count), oint[Self.W](freedom),
                                                           grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
            publish_words(ctx, address, count, stepper_dtype[Self.W]())
            _ = cov^
            _ = w^

    def close(mut self):
        self.words.close()


# ---------------------------------------------------------------- the parts of an iteration


def _walk[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W]) raises:
    """More's walk to its end: a damped factorization and its solve, then the trial's judgment, and one read, while the
    walk asks for another."""
    while drive.h(DH_GO) != nint[W](0):  # driver-loop: over the trials of the damping (at most REGION_TRIALS)
        problem.model.damped(drive.h(DH_ROOT).w)
        drive.stage[ST_JUDGE](problem)
        drive.look()


def _small_step[W: DType, //, TRIAL: Bool](mut problem: LsqProblem[W], mut drive: LsqDrive[W], bounded: Bool) raises:
    """Of few unknowns, in a GPU library: the whole step in one launch (optimize/lsq_small.mojo). Of a float32 solve: another is never
    `small`, here and below."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and W == DType.float32:
        small_step[TRIAL](problem.model, drive.words, problem.points + (drive.n if bounded else 0))


def _small_reset[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W]) raises:
    """Of few unknowns, with bounds, in a GPU library: the iteration's scaled system in one launch, from the strip's D and
    diagonal block."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and W == DType.float32:
        small_reset(problem.model, drive.words, dv_at(drive.n, DV_D), dv_at(drive.n, DV_DIAG))


def _select_count[W: DType](drive: LsqDrive[W]) -> Int:
    """The images whose products `select_step` asks for (optimize/lsq_drive_cells.mojo `select_a_cell`): of a step
    inside the bounds its own, where its solve did not say it; else the step's, the steepest descent's and, where the
    reflected step has room, its."""
    if drive.h(DH_INSIDE) != nint[W](0):
        return 0 if drive.h(DH_BENT) >= nint[W](0) else 1
    return 3 if drive.h(DH_LOW) <= drive.h(DH_HIGH) else 2


# ---------------------------------------------------------------- lm


def lsq_lm[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], o: LsqSettings[W]) raises:
    """MINPACK's lmder as scipy's method 'lm' calls it, from the strip's start (optimize/lsq_drive_cells.mojo's lm
    stages); m >= n. Its D (1 / MINPACK's diag: x_scale, or with o.jac_scale the columns' norms) is the model's own
    diagonal. The answer is the strip's and the head's: `drive.h(DH_STATUS)` is scipy's (1 gtol, 2 ftol, 3 xtol, 4
    both, 0 max_nfev), or `drive.bad()`. THE END STAGE IS QUEUED AND NOT READ (audit w1334: it was read here, a wait
    of its own): the status, nfev and the cost are the head's as last read; the optimality and njev are the head's
    after the caller's next `look`, which it makes with its answers."""
    var n = drive.n
    var x = dv_at(n, DV_X)
    var xn = dv_at(n, DV_XN)
    var ph = dv_at(n, DV_PH)
    var small = problem.model.small
    var walk = 0 if small else OPT_WALK
    problem.model.diagonal(drive.words, dv_at(n, DV_SCALE))
    problem.cost_queue(drive.words, x)
    drive.stage[ST_BEGIN](problem)
    drive.look()
    if drive.bad():
        return
    var keep = False
    while True:  # driver-loop: over the iterations (each makes one model; at most max_nfev)
        problem.model_queue(drive.words, x, o.jac_scale, keep, True)
        keep = True
        drive.stage[ST_LM_MODEL](problem, walk)
        if small:
            _small_step[True](problem, drive, False)
            problem.cost_queue(drive.words, xn)
            drive.stage[ST_LM_DECIDE](problem)
        drive.look()
        while drive.h(DH_STATUS) < nint[W](0):  # driver-loop: over the radii of one iteration
            if not small:
                _walk(problem, drive)
                var opt = OPT_WALK
                if not (drive.h(DH_BENT) >= nint[W](0)):
                    problem.model.curves(drive.words, ph, 1)
                    opt = OPT_WALK | OPT_CURVED
                problem.cost_queue(drive.words, xn)
                drive.stage[ST_LM_DECIDE](problem, opt)
                drive.look()
            if drive.h(DH_NEXT) == nint[W](DN_CURVE):
                problem.model.curves(drive.words, ph, 1)
                drive.stage[ST_LM_DECIDE](problem, OPT_CURVED)
                drive.look()
            if drive.h(DH_NEXT) != nint[W](DN_RADIUS):
                break
            if small:
                _small_step[True](problem, drive, False)
                problem.cost_queue(drive.words, xn)
                drive.stage[ST_LM_DECIDE](problem)
                drive.look()
        if drive.h(DH_STATUS) >= nint[W](0):
            break
    if drive.h(DH_FRESH) == nint[W](0):
        # the last trial moved x: the model and the gradient belong to x again
        problem.model_queue(drive.words, x, False, False, False)
        drive.stage[ST_LM_END](problem, OPT_AGAIN)
    else:
        drive.stage[ST_LM_END](problem)


# ---------------------------------------------------------------- trf


def _plane_open[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], mut solver: LsmrWords[W], t: LsmrSettings[W],
                bounded: Bool) raises:
    """tr_solver='lsmr', once an iteration (optimize/lsq_lsmr_body.mojo's plane): the ridge, LSMR's Gauss-Newton step,
    the plane of it and the gradient, and the first radius' step in it. LSMR's polls wait; the rest is enqueued."""
    var n = drive.n
    problem.model.diagonal(drive.words, dv_at(n, DV_D))  # (the products below, here and at each radius, are J diag(d)'s)
    drive.stage[ST_PLANE_A](problem)
    if t.regularize:
        problem.model.curves(drive.words, dv_at(n, DV_GH), 1)
    drive.stage[ST_PLANE_B](problem)
    solver.solve(problem.model, drive.words, dv_at(n, DV_D), dv_at(n, DV_C), oint[W](1),
                 _asked(t, n if bounded else min(problem.m, n)), dv_at(n, DV_Q1))
    drive.stage[ST_PLANE_C](problem)
    problem.model.curves(drive.words, dv_at(n, DV_Q0), 2)  # (q1 stands behind q0)
    drive.stage[ST_PLANE_D](problem)


def _trf_trial[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], bounded: Bool, small: Bool, lsmr: Bool,
               first: Bool) raises:
    """One radius of trf: from its step to the read of its judged trial. `first`: the iteration's first (tr_solver
    'lsmr' with bounds: the plane's first step was queued behind the plane, and is not read yet)."""
    var n = drive.n
    var xn = dv_at(n, DV_XN)
    var ph = dv_at(n, DV_PH)
    if small and not bounded:
        _small_step[True](problem, drive, False)
        problem.cost_queue(drive.words, xn)
        drive.stage[ST_TRF_DECIDE](problem)
        drive.look()
        if drive.h(DH_NEXT) == nint[W](DN_CURVE):
            problem.model.curves(drive.words, ph, 1)
            drive.stage[ST_TRF_DECIDE](problem, OPT_CURVED)
            drive.look()
        return
    var opt = 0
    if small:
        _small_step[False](problem, drive, True)
        drive.stage[ST_SELECT_A](problem)
        drive.look()
        if drive.h(DH_STATUS) >= nint[W](0):
            return  # (the top that these were queued behind ended the solve)
    elif lsmr:
        opt = OPT_LSMR
        if bounded and first:
            drive.look()
    else:
        opt = OPT_WALK
        _walk(problem, drive)
    if bounded:
        var count = _select_count(drive)
        if count > 0:
            problem.model.curves(drive.words, ph, count)
        drive.stage[ST_SELECT_B](problem)
    elif lsmr or not (drive.h(DH_BENT) >= nint[W](0)):
        problem.model.curves(drive.words, ph, 1)
        opt |= OPT_CURVED
    problem.cost_queue(drive.words, xn)
    drive.stage[ST_TRF_DECIDE](problem, opt)
    drive.look()


def lsq_trf[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], o: LsqSettings[W], t: LsmrSettings[W], bounded: Bool) raises:
    """scipy's trf from the strip's start (strictly inside the bounds when `bounded`: the START stage), its subproblem
    by the factored Jacobian (tr_solver 'exact') or, `t.on`, in LSMR's plane, on a problem made with `products`. The
    answer is the strip's and the head's, as `lsq_lm`'s."""
    var n = drive.n
    var x = dv_at(n, DV_X)
    var scale = dv_at(n, DV_SCALE)
    var lsmr = t.on
    var small = problem.model.small
    # (without bounds the Gauss-Newton solve comes with the model, and the exact walk of many unknowns starts in the top)
    var top = OPT_WALK if (not bounded and not small and not lsmr) else 0
    var solver = List[LsmrWords[W]]()
    if lsmr:
        solver.append(LsmrWords[W](n, problem.m))
    problem.cost_queue(drive.words, x)
    drive.stage[ST_BEGIN](problem)
    drive.look()
    if drive.bad():
        return
    problem.model.diagonal(drive.words, scale)
    problem.model_queue(drive.words, x, o.jac_scale, False, not bounded)
    drive.stage[ST_TRF_FIRST](problem, top)
    while True:  # driver-loop: over the iterations: a top is queued and not read (at most max_nfev)
        if small:
            if bounded:
                _small_reset(problem, drive)
        else:
            drive.look()
            if drive.h(DH_NEXT) == nint[W](DN_END):
                break
            if lsmr:
                _plane_open(problem, drive, solver[0], t, bounded)
            elif bounded:
                problem.model.reset(drive.words, dv_at(n, DV_D), dv_at(n, DV_DIAG))
                drive.stage[ST_REGION](problem)
                drive.look()
        var first = True
        while True:  # driver-loop: over the radii of one iteration
            _trf_trial(problem, drive, bounded, small, lsmr, first)
            first = False
            if drive.h(DH_NEXT) != nint[W](DN_RADIUS):
                break
        if drive.h(DH_NEXT) != nint[W](DN_MODEL):
            break
        # x moved: its model (and without bounds, where another iteration may read it, the Gauss-Newton solve)
        var ahead = not bounded and drive.h(DH_STATUS) < nint[W](0) and drive.h(DH_NFEV) < nint[W](o.max_nfev)
        problem.model.diagonal(drive.words, scale)
        problem.model_queue(drive.words, x, o.jac_scale, True, ahead)
        drive.stage[ST_TRF_MODEL](problem, top)
    _ = len(solver)


# ---------------------------------------------------------------- dogbox


def _free_solve[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], kept: Int, ridge: Scalar[W]) raises:
    """dogbox's solve over its `kept` free columns (their numbers the strip's int32 words), with `ridge` below them."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST and W == DType.float32:
        if problem.model.small:
            small_newton(problem.model, drive.words, kept, ridge)
            return
    problem.model.newton(drive.words, kept, ridge)


def lsq_dogbox[W: DType](mut problem: LsqProblem[W], mut drive: LsqDrive[W], o: LsqSettings[W], t: LsmrSettings[W]) raises:
    """scipy's dogbox (Voglis and Lagaris' dogleg method in a rectangular trust region) from the strip's start, on or
    inside the bounds, its Newton steps by the QR of the free columns or, `t.on`, by LSMR. The model's diagonal is 1 (the
    strip's DV_D: this method scales its box, not J). The answer is the strip's and the head's, as `lsq_lm`'s."""
    var n = drive.n
    var x = dv_at(n, DV_X)
    var lsmr = t.on
    var opt = OPT_LSMR if lsmr else 0
    var solver = List[LsmrWords[W]]()
    if lsmr:
        solver.append(LsmrWords[W](n, problem.m))
    problem.cost_queue(drive.words, x)
    drive.stage[ST_BEGIN](problem)
    drive.look()
    if drive.bad():
        return
    problem.model.diagonal(drive.words, dv_at(n, DV_D))
    problem.model_queue(drive.words, x, False, False, False)
    drive.stage[ST_DOG_FIRST](problem, opt)
    while True:  # driver-loop: over the iterations: a top is queued and not read (at most max_nfev)
        drive.look()
        if drive.h(DH_NEXT) == nint[W](DN_END):
            break
        problem.model.curves(drive.words, dv_at(n, DV_GH), 1)  # (|J g|^2, read by the Newton stage)
        if lsmr:
            solver[0].solve(problem.model, drive.words, dv_at(n, DV_DIAG), dv_at(n, DV_C), oint[W](-1),
                            _asked(t, min(problem.m, n)), dv_at(n, DV_NEWTON))
        else:
            var kept = drive.code(DH_KEPT)
            if kept > 0:
                _free_solve(problem, drive, kept, oint[W](0))
                drive.stage[ST_DOG_RANK](problem)
                drive.look()
                if drive.h(DH_NEED) != nint[W](0):
                    _free_solve(problem, drive, kept, drive.h(DH_RIDGE).w)
        drive.stage[ST_DOG_NEWTON](problem, opt)
        while True:  # driver-loop: over the radii of one iteration
            problem.model.curves(drive.words, dv_at(n, DV_STEP), 1)  # (|J step|^2, read with the trial's cost)
            problem.cost_queue(drive.words, dv_at(n, DV_XN))
            drive.stage[ST_DOG_DECIDE](problem)
            drive.look()
            if drive.h(DH_NEXT) != nint[W](DN_RADIUS):
                break
        if drive.h(DH_NEXT) != nint[W](DN_MODEL):
            break
        problem.model_queue(drive.words, x, False, False, False)
        drive.stage[ST_DOG_MODEL](problem, opt)
    _ = len(solver)
