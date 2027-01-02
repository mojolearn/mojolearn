# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEAST SQUARES OF A PROGRAM THAT CALLS THE LIBRARY (lane w1255, 2026-12-31): the two data-sized passes of least_squares and
curve_fit, the terms of a trial's cost and the rows [J | r], where the program's words come from a replay
(usermodel/jacobian.mojo `ProgramDerivatives`) and not from its plan's instructions.

A replayed program is a WHOLE problem (optimize/lsq_whole.mojo) with another first step:
  the values    the replay leaves the m output words at the beginning of the values, where the header
                `replayed_plan` says the output stands: `whole_residual_kernel` and all behind it read them there
  the Jacobian  m pulls, row e written at its own place of [J | r] (n words, n + 1 from one row to the next); then
                the points' factors (`asked_weigh_cell`), a thread a word
The covariance's triangle, the loss, the sum, the factorization and the trust region are the whole problem's own.

No solve is run again: the terms and the rows were launches of their own already, so a replay stands between the upload
of x and the launch that reads its answer. On a GPU library every word is device memory of the family's context, which is
the session's own (core/session_queue.mojo): nothing of a replay comes to the host.

CARE: once a solve: the session, the program, one upload of the inputs that are no variable and of the pulls' window.
State: none beyond the solve's (`LsqDevice.asked`). UNSAFE MEMORY OPERATIONS: the addresses of the solve's own buffers
and lists as `Lent`, each alive for the solve."""
from std.math import ceildiv
from std.memory import ArcPointer
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import device_view
from core.host_column import host_items
from core.launch_words import launch_tid as _gid
from optimize.lsq_cells import LSQ_HAS_W, LSQ_STANDING
from optimize.lsq_whole import (
    WHOLE_TPB, whole_host_rows_behind, whole_host_terms_behind, whole_residual_cell, whole_residual_kernel,
    whole_rows_behind, whole_terms_behind,
)
from optimize.shooting_model import ShootingModel  # lane S2
from optimize.width_vectors import word_at, wzero
from pkpd.width_steps import WPtr, om
from usermodel.jacobian import ProgramDerivatives, pull_window
from usermodel.replay import Lent, replay_no_second


struct LsqReplay[W: DType](Movable):
    """One solve's program (module note): replayed at a point, with the words of its other inputs and of the pulls'
    window, on the library's column. W: the solve's word. A program that calls the library is replayed in a session of float32
    tensors, so its solve is a float32 one (the entries refuse the other in words); a multiple-shooting fit's segments are of either."""

    var program: List[ProgramDerivatives]  # one, or none of a multiple-shooting fit
    #: lane S2: a multiple-shooting fit's segments, in the program's place (optimize/shooting_model.mojo): one or none. The fit owns
    #: them past this solve, so `close` lets go of its share alone
    var segments: List[ArcPointer[ShootingModel[Self.W]]]
    var words: List[Float32]  # the given inputs' words, then the window (of inputs on the device: the window alone)
    var held: List[DeviceBuffer[DType.float32]]
    #: lane w1261: J BY COLUMNS (usermodel/jacobian.mojo `columns`: n products J e_j on one replay) where the variables
    #: are few beside the points (`by_columns`), turned into the rows of [J | r] by one launch. `columns` is decided once
    #: a solve and falls to False for good where the first Jacobian's products are refused (a first-order rule alone).
    #: `tail`: the unit directions' words behind the window (2 n, or none); the columns' own words: device, or host
    var columns: Bool
    var tail: Int
    var units: Lent
    var cols: Lent
    var turned: List[DeviceBuffer[Self.W]]
    var turned_host: List[Scalar[Self.W]]

    def __init__(out self, path: String, where: String, n: Int, m: Int, data: Int, var given: List[Float32]) raises:
        """The program saved at `path`: n variables behind `data` inputs that are not, m output words. `given`: the words
        of the inputs that are no variable, one behind another; none of those `open` is told lie on the device."""
        self.program = List[ProgramDerivatives]()
        self.program.append(ProgramDerivatives(path, where, n, data))
        self.segments = List[ArcPointer[ShootingModel[Self.W]]]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.turned = List[DeviceBuffer[Self.W]]()
        self.turned_host = List[Scalar[Self.W]]()
        self.units = Lent(0, 0)
        self.cols = Lent(0, 0)
        self.words = given^
        var window = pull_window(m)
        self.words.extend(Span(window))
        self.columns = self.program[0].by_columns()
        self.tail = 0
        if self.columns:
            var directions = pull_window(n)
            self.words.extend(Span(directions))
            self.tail = 2 * n
        if self.program[0].m != m:
            self.program[0].close()
            raise Error("RuntimeError: " + where + ": the program answers " + String(self.program[0].m) + " values; "
                        + String(m) + " were read from its file")

    def __init__(out self, segments: ArcPointer[ShootingModel[Self.W]]):
        """A multiple-shooting fit's: the words are the segments' to make."""
        self.program = List[ProgramDerivatives]()
        self.segments = List[ArcPointer[ShootingModel[Self.W]]]()
        self.segments.append(segments.copy())
        self.words = List[Float32]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.columns = False
        self.tail = 0
        self.units = Lent(0, 0)
        self.cols = Lent(0, 0)
        self.turned = List[DeviceBuffer[Self.W]]()
        self.turned_host = List[Scalar[Self.W]]()

    def blocks(self) -> List[Int32]:
        """Of a multiple-shooting fit whose rows are in blocks (optimize/shooting_cells.mojo): their description; else none. Once a solve."""
        if len(self.segments) > 0 and self.segments[0][].in_blocks:
            return self.segments[0][].h.copy()
        return List[Int32]()

    def row_words(self) -> Int:
        """The words of such a row, its residual the last."""
        return self.segments[0][].row_words()

    def value(mut self, point: Lent, value: Lent) raises:
        """The output's words at `point`, at `value`."""
        if len(self.segments) > 0:  # (one length test a pass that waits for an integration or a replay)
            self.segments[0][].value(point, value)
            return
        self.program[0].value(point, value)

    def count_crossed(self) raises:
        """After the solve (usermodel/jacobian.mojo `count_crossed`); segments cross nothing of their own."""
        for k in range(len(self.program)):  # small-loop(one or none)
            self.program[k].count_crossed()

    def open(mut self, ctx: DeviceContext, x_at: Int, x_count: Int) raises:
        """In a GPU library: the words sent up, behind the x_count words that lie at device x_at (0: none), copied
        there. Enqueued; the caller waits before the solve."""
        if len(self.segments) > 0:
            return
        var there = x_count if x_at != 0 else 0
        var all = ctx.enqueue_create_buffer[DType.float32](there + len(self.words))
        if there > 0:
            var source = device_view[DType.float32](ctx, x_at, there)
            var front = all.create_sub_buffer[DType.float32](0, there)
            ctx.enqueue_copy(dst_buf=front, src_buf=source)
            self.held.append(source^)  # views, held as long as the words
            self.held.append(front^)
        var behind = all.create_sub_buffer[DType.float32](there, len(self.words))
        ctx.enqueue_copy(dst_buf=behind, src_ptr=self.words.unsafe_ptr())
        var base = Int(all.unsafe_ptr())
        var window = there + len(self.words) - self.tail - 2 * self.program[0].m
        self.program[0].lent(Lent(base, 0), Lent(base, window))
        self.held.append(behind^)
        self.held.append(all^)
        if self.columns:
            self.units = Lent(base, there + len(self.words) - self.tail)
            self.turned.append(ctx.enqueue_create_buffer[Self.W](self.program[0].n * self.program[0].m))
            self.cols = Lent(Int(self.turned[0].unsafe_ptr()), 0)

    def open_host(mut self):
        """In a CPU library: the words where they lie."""
        if len(self.segments) > 0:
            return
        var base = Int(self.words.unsafe_ptr())
        var window = len(self.words) - self.tail - 2 * self.program[0].m
        self.program[0].lent(Lent(base, 0), Lent(base, window))
        if self.columns:
            self.units = Lent(base, len(self.words) - self.tail)
            self.turned_host = List[Scalar[Self.W]](length=self.program[0].n * self.program[0].m, fill=wzero[Self.W]())
            self.cols = Lent(Int(self.turned_host.unsafe_ptr()), 0)

    def jacobian(mut self, point: Lent, value: Lent, rows: Lent, wide: Int, standing: Bool = False) raises -> Bool:
        """J at `point` with the values at `value`. True: by columns, at `cols` (the caller turns them into its rows);
        False: by rows, at `rows`, `wide` words from one to the next. Where the first products are refused (the session's
        words: a rule that is first order alone) the rows are pulled, from this call on (module state: `columns`); any
        other error is raised as it is (usermodel/replay.mojo `replay_no_second`). `standing`: the last `value` was at this
        point (lsq_cells.mojo LSQ_STANDING), which a multiple-shooting fit's segments read."""
        if len(self.segments) > 0:
            self.segments[0][].jacobian(point, value, rows, wide, standing)
            return False
        if self.columns:
            var units = self.units
            var cols = self.cols
            try:
                self.program[0].columns(point, value, cols, units)
                return True
            except refused:
                if not replay_no_second(String(refused)):
                    raise refused^
                self.columns = False
        self.program[0].jacobian(point, value, rows, wide)
        return False

    def close(mut self):
        """The program and its session freed, the device words let go (the caller drains the context)."""
        for k in range(len(self.program)):  # small-loop(one or none)
            self.program[k].close()
        self.segments = List[ArcPointer[ShootingModel[Self.W]]]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.turned = List[DeviceBuffer[Self.W]]()


# ---------------------------------------------------------------- the points' factors


@always_inline
def asked_weigh_cell[W: DType, //](rows: WPtr[W], w: WPtr[W], wide: Int, t: Int):
    """Word t of J, its rows `wide` words apart, times its row's factor."""
    var n = wide - 1
    var e = t // n
    var at = e * wide + t - e * n
    var weighed = om(w[unsafe_offset=e], rows[unsafe_offset=at])
    rows[unsafe_offset=at] = weighed


def asked_weigh_kernel[W: DType](rows: WPtr[W], w: WPtr[W], wide: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        asked_weigh_cell(rows, w, Int(wide), t)


@always_inline
def asked_turn_cell[W: DType, //](rows: WPtr[W], cols: WPtr[W], wide: Int, m: Int, t: Int):
    """Word t of J (lane w1261): row e = t // n, variable j, read from column j's word e (`LsqReplay.jacobian`), a copy."""
    var n = wide - 1
    var e = t // n
    var j = t - e * n
    rows[unsafe_offset=e * wide + j] = cols[unsafe_offset=j * m + e]


def asked_turn_kernel[W: DType](rows: WPtr[W], cols: WPtr[W], wide: Int64, m: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        asked_turn_cell(rows, cols, Int(wide), Int(m), t)


def _turn_device[W: DType, //](ctx: DeviceContext, mut cols: DeviceBuffer[W], mut rows: DeviceBuffer[W], m: Int,
                 n: Int) raises:
    """The columns a replay left at `cols` into the rows of [J | r], a thread a word; queued."""
    ctx.enqueue_function[asked_turn_kernel[W]](rows.unsafe_ptr(), cols.unsafe_ptr(), Int64(n + 1), Int64(m), Int64(m * n),
                                            grid_dim=ceildiv(m * n, WHOLE_TPB), block_dim=WHOLE_TPB)


# ---------------------------------------------------------------- the device


def asked_device_terms[W: DType, //](
    ctx: DeviceContext, mut replay: LsqReplay[W], mut plan: DeviceBuffer[W], mut x: DeviceBuffer[W],
    mut y: DeviceBuffer[W], mut w: DeviceBuffer[W], mut ws: DeviceBuffer[W],
    mut terms: DeviceBuffer[W], m: Int, rho_at: Int, flags: Int, loss: Int, f_scale: Scalar[W],
) raises:
    """The m terms of the cost at x (`whole_device_terms`): one replay, which waits; the launches behind it queued."""
    replay.value(Lent(Int(x.unsafe_ptr()), 0), Lent(Int(ws.unsafe_ptr()), 0))
    whole_terms_behind(ctx, plan, y, w, ws, terms, m, rho_at, flags, loss, f_scale)


def asked_device_rows[W: DType, //](
    ctx: DeviceContext, mut replay: LsqReplay[W], mut plan: DeviceBuffer[W], mut x: DeviceBuffer[W],
    mut y: DeviceBuffer[W], mut w: DeviceBuffer[W], mut ws: DeviceBuffer[W],
    mut rows: DeviceBuffer[W], m: Int, n: Int, rho_at: Int, flags: Int, loss: Int, f_scale: Scalar[W],
) raises:
    """[J | r] at x (`whole_device_rows`): m pulls, each into its row; the launches behind them queued."""
    var wide = n + 1
    if replay.jacobian(Lent(Int(x.unsafe_ptr()), 0), Lent(Int(ws.unsafe_ptr()), 0), Lent(Int(rows.unsafe_ptr()), 0), wide,
                       (flags & LSQ_STANDING) != 0):
        _turn_device(ctx, replay.turned[0], rows, m, n)  # (lane w1261: n products on one replay, then one launch)
    ctx.enqueue_function[whole_residual_kernel[W]](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(wide),
        Int64(n), Int32(flags), grid_dim=ceildiv(m, WHOLE_TPB), block_dim=WHOLE_TPB)
    if (flags & LSQ_HAS_W) != 0:
        ctx.enqueue_function[asked_weigh_kernel[W]](rows.unsafe_ptr(), w.unsafe_ptr(), Int64(wide), Int64(m * n),
                                                 grid_dim=ceildiv(m * n, WHOLE_TPB), block_dim=WHOLE_TPB)
    whole_rows_behind(ctx, w, ws, rows, m, n, rho_at, flags, loss, f_scale)


# ---------------------------------------------------------------- the host twin (the words of lsq_whole.mojo `whole_host_open`)


def asked_host_terms[W: DType, //](mut replay: LsqReplay[W], x_at: Int, m: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                     f_scale: Scalar[W], mut terms: List[Scalar[W]], mut scratch: List[Scalar[W]]) raises:
    """`asked_device_terms` in a CPU library, the unknowns at x_at."""
    var t_at = Int(terms.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    replay.value(Lent(x_at, 0), Lent(t_at, 0))
    whole_host_terms_behind(m, m, y_at, w_at, flags, loss, f_scale, t_at, s_at)
    _ = len(terms)
    _ = len(scratch)


def asked_host_rows[W: DType, //](mut replay: LsqReplay[W], x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                    f_scale: Scalar[W], mut rows: List[Scalar[W]], mut scratch: List[Scalar[W]]) raises:
    """`asked_device_rows` in a CPU library."""
    var wide = n + 1
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    if replay.jacobian(Lent(x_at, 0), Lent(s_at, 0), Lent(r_at, 0), wide, (flags & LSQ_STANDING) != 0):
        var c_at = replay.cols.base

        def turned(t: Int) {imm r_at, imm c_at, imm wide, imm m}:
            asked_turn_cell(word_at[W](r_at), word_at[W](c_at), wide, m, t)

        host_items(turned, m * n, m * n)

    def residual(e: Int) {imm s_at, imm r_at, imm y_at, imm w_at, imm wide, imm flags}:
        word_at[W](r_at)[unsafe_offset=e * wide + wide - 1] = whole_residual_cell(word_at[W](s_at)[unsafe_offset=e], e, word_at[W](y_at),
                                                                              word_at[W](w_at), flags)

    host_items(residual, m, 2 * m)
    if (flags & LSQ_HAS_W) != 0:

        def weighed(t: Int) {imm r_at, imm w_at, imm wide}:
            asked_weigh_cell(word_at[W](r_at), word_at[W](w_at), wide, t)

        host_items(weighed, m * n, m * n)
    whole_host_rows_behind(m, m, n, w_at, flags, loss, f_scale, r_at, s_at)
    _ = len(rows)
    _ = len(scratch)
