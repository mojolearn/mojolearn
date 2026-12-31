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
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import _nd_mul
from core.device_lent import device_view
from core.host_column import host_items
from core.launch_words import launch_tid as _gid
from optimize.linalg_body import PF
from optimize.lsq_cells import LSQ_HAS_W, lsq_at
from optimize.lsq_whole import (
    WHOLE_TPB, whole_host_rows_behind, whole_host_terms_behind, whole_residual_cell, whole_residual_kernel,
    whole_rows_behind, whole_terms_behind,
)
from usermodel.jacobian import ProgramDerivatives, pull_window
from usermodel.replay import Lent


struct LsqReplay(Movable):
    """One solve's program (module note): replayed at a point, with the words of its other inputs and of the pulls'
    window, on the library's column."""

    var program: ProgramDerivatives
    var words: List[Float32]  # the given inputs' words, then the window (of inputs on the device: the window alone)
    var held: List[DeviceBuffer[DType.float32]]

    def __init__(out self, path: String, where: String, n: Int, m: Int, data: Int, var given: List[Float32]) raises:
        """The program saved at `path`: n variables behind `data` inputs that are not, m output words. `given`: the words
        of the inputs that are no variable, one behind another; none of those `open` is told lie on the device."""
        self.program = ProgramDerivatives(path, where, n, data)
        self.held = List[DeviceBuffer[DType.float32]]()
        self.words = given^
        var window = pull_window(m)
        self.words.extend(Span(window))
        if self.program.m != m:
            self.program.close()
            raise Error("RuntimeError: " + where + ": the program answers " + String(self.program.m) + " values; "
                        + String(m) + " were read from its file")

    def open(mut self, ctx: DeviceContext, x_at: Int, x_count: Int) raises:
        """In a GPU library: the words sent up, behind the x_count words that lie at device x_at (0: none), copied
        there. Enqueued; the caller waits before the solve."""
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
        self.program.lent(Lent(base, 0), Lent(base, there + len(self.words) - 2 * self.program.m))
        self.held.append(behind^)
        self.held.append(all^)

    def open_host(mut self):
        """In a CPU library: the words where they lie."""
        var base = Int(self.words.unsafe_ptr())
        self.program.lent(Lent(base, 0), Lent(base, len(self.words) - 2 * self.program.m))

    def close(mut self):
        """The program and its session freed, the device words let go (the caller drains the context)."""
        self.program.close()
        self.held = List[DeviceBuffer[DType.float32]]()


# ---------------------------------------------------------------- the points' factors


@always_inline
def asked_weigh_cell(rows: PF, w: PF, wide: Int, t: Int):
    """Word t of J, its rows `wide` words apart, times its row's factor."""
    var n = wide - 1
    var e = t // n
    var at = e * wide + t - e * n
    var weighed = _nd_mul(w[unsafe_offset=e], rows[unsafe_offset=at])
    rows[unsafe_offset=at] = weighed


def asked_weigh_kernel(rows: PF, w: PF, wide: Int64, count: Int64):
    var t = _gid()
    if t < Int(count):
        asked_weigh_cell(rows, w, Int(wide), t)


# ---------------------------------------------------------------- the device


def asked_device_terms(
    ctx: DeviceContext, mut replay: LsqReplay, mut plan: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32], mut w: DeviceBuffer[DType.float32], mut ws: DeviceBuffer[DType.float32],
    mut terms: DeviceBuffer[DType.float32], m: Int, rho_at: Int, flags: Int, loss: Int, f_scale: Float32,
) raises:
    """The m terms of the cost at x (`whole_device_terms`): one replay, which waits; the launches behind it queued."""
    replay.program.value(Lent(Int(x.unsafe_ptr()), 0), Lent(Int(ws.unsafe_ptr()), 0))
    whole_terms_behind(ctx, plan, y, w, ws, terms, m, rho_at, flags, loss, f_scale)


def asked_device_rows(
    ctx: DeviceContext, mut replay: LsqReplay, mut plan: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32], mut w: DeviceBuffer[DType.float32], mut ws: DeviceBuffer[DType.float32],
    mut rows: DeviceBuffer[DType.float32], m: Int, n: Int, rho_at: Int, flags: Int, loss: Int, f_scale: Float32,
) raises:
    """[J | r] at x (`whole_device_rows`): m pulls, each into its row; the launches behind them queued."""
    var wide = n + 1
    replay.program.jacobian(Lent(Int(x.unsafe_ptr()), 0), Lent(Int(ws.unsafe_ptr()), 0), Lent(Int(rows.unsafe_ptr()), 0), wide)
    ctx.enqueue_function[whole_residual_kernel](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(wide),
        Int64(n), Int32(flags), grid_dim=ceildiv(m, WHOLE_TPB), block_dim=WHOLE_TPB)
    if (flags & LSQ_HAS_W) != 0:
        ctx.enqueue_function[asked_weigh_kernel](rows.unsafe_ptr(), w.unsafe_ptr(), Int64(wide), Int64(m * n),
                                                 grid_dim=ceildiv(m * n, WHOLE_TPB), block_dim=WHOLE_TPB)
    whole_rows_behind(ctx, w, ws, rows, m, n, rho_at, flags, loss, f_scale)


# ---------------------------------------------------------------- the host twin (the words of lsq_whole.mojo `whole_host_open`)


def asked_host_terms(mut replay: LsqReplay, x_at: Int, m: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                     f_scale: Float32, mut terms: List[Float32], mut scratch: List[Float32]) raises:
    """`asked_device_terms` in a CPU library, the unknowns at x_at."""
    var t_at = Int(terms.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    replay.program.value(Lent(x_at, 0), Lent(t_at, 0))
    whole_host_terms_behind(m, m, y_at, w_at, flags, loss, f_scale, t_at, s_at)
    _ = len(terms)
    _ = len(scratch)


def asked_host_rows(mut replay: LsqReplay, x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                    f_scale: Float32, mut rows: List[Float32], mut scratch: List[Float32]) raises:
    """`asked_device_rows` in a CPU library."""
    var wide = n + 1
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    replay.program.jacobian(Lent(x_at, 0), Lent(s_at, 0), Lent(r_at, 0), wide)

    def residual(e: Int) {imm s_at, imm r_at, imm y_at, imm w_at, imm wide, imm flags}:
        lsq_at(r_at)[unsafe_offset=e * wide + wide - 1] = whole_residual_cell(lsq_at(s_at)[unsafe_offset=e], e, lsq_at(y_at),
                                                                              lsq_at(w_at), flags)

    host_items(residual, m, 2 * m)
    if (flags & LSQ_HAS_W) != 0:

        def weighed(t: Int) {imm r_at, imm w_at, imm wide}:
            asked_weigh_cell(lsq_at(r_at), lsq_at(w_at), wide, t)

        host_items(weighed, m * n, m * n)
    whole_host_rows_behind(m, m, n, w_at, flags, loss, f_scale, r_at, s_at)
    _ = len(rows)
    _ = len(scratch)
