# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""least_squares and curve_fit ON THE DEVICE (lane w749b, 2026-12-23; AGENTS.md part 2 "a GPU request is never
silently served on the CPU"): the data-sized passes of a solve, ONE THREAD A DATA POINT.

What a solve asks of the data, and what answers it here:
  the cost of a trial point   `lsq_sum_enqueue`: one launch of `lsq_terms_kernel` (thread e: the residual of point e and
                              its term, optimize/lsq_cells.mojo `lsq_point_term`), then THE SUM (lsq_cells.mojo) by
                              `lsq_sum_kernel`, one thread a block, level after level; the last LSQ_SUM_BLOCK words at
                              most stay here, and the stage that judges the trial adds them.
  the model of a point        `lsq_rows_enqueue`: one launch of `lsq_rows_kernel` (thread e: row e of [J | r], n
                              forward-mode sweeps of the point plan, `lsq_point_row`), a problem of no more points than
                              unknowns filled up with rows of zeros; then the Householder QR of that matrix on this
                              context (x_decomp/householder_qr.mojo: `lsq_factor_enqueue`, or, of few unknowns, inside
                              one launch with what follows it, optimize/lsq_small.mojo): the (n + 1) x (n + 1) triangle
                              stays here, and the trust-region iteration works on it here (optimize/lsq_model.mojo).
                              Q is orthogonal, so the triangle's first
                              n columns and its last are a least-squares model with the same gradient, the same
                              Gauss-Newton matrix and the same residual norm as [J | r].
  the answer's fun and jac    `lsq_rows_enqueue` without the factorization: the m x (n + 1) rows are parted on the
                              device into the result's own words, or come home once, at the end, for a host call.

The host twin is optimize/lsq_point.mojo: the same cells in the same order (and `host_qr_factor`, whose answer is
`qr_factor`'s bit for bit), so a CPU library and a GPU library write the same words.

ONE CONTEXT: the linalg binding's process-lifetime context (x_decomp/linalg_public_device.mojo), on which the QR's
kernels run, so the rows are factored where they were written, with no copy. The point plan (which holds curve_fit's
xdata as its constants), the data y and the weights are uploaded ONCE a solve (`lsq_device_open`) and kept in
`LsqDevice`; an evaluation uploads nothing: its point is words of the solve's strip, on the device (lane w1328).

A thread's scratch is its own slice of one device workspace (never the thread's frame: AGENTS.md part 6), `per`
words a point (lsq_cells.mojo `lsq_point_scratch`). A problem whose workspace would pass OPT_WS_WORDS runs as
consecutive launches over contiguous ranges of points (optimize/words.mojo `opt_range`): the range decides which
thread computes a point, never what it computes.

A program that calls the library (lane w1255; optimize/lsq_asked.mojo) is a whole problem whose words a replay makes: the same
two passes and the same buffers, the replay in the place of the program's instructions.
"""
from std.math import ceildiv
from std.memory import ArcPointer
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import LENT_INFINITE, LENT_NAN, device_view, lent_marks
from core.neural_context import process_ctx
from core.session_queue import on_session_queue
from core.transfer import transfer_upload_ptr
from optimize.lsq_cells import (
    LSQ_STANDING, LSQ_SUM_BLOCK, lsq_point_scratch, lsq_point_term, lsq_point_row, lsq_block_sum,
)
from optimize.lsq_asked import LsqReplay, asked_device_rows, asked_device_terms  # lane w1255
from optimize.lsq_grouped import grouped_device_rows  # lane w1354
from optimize.lsq_triangle import triangle_enqueue, triangle_room
from optimize.lsq_whole import whole_device_rows, whole_device_terms, whole_instruction_units  # lane w842
from optimize.width_vectors import wzero
from optimize.words import opt_range
from pkpd.width_steps import WPtr
from usermodel.lower import um_plan_header
from usermodel.words import UH_SLOTS
from x_decomp.householder_qr import qr_factor, qr_slice_count, qr_split_enqueue
from x_decomp.linalg_public_device import _DEVCTX_SLOT

#: threads a block: one data point a thread, each a short chain of the program's instructions
comptime LSQ_TPB = 64

#: `LsqDevice.held`'s buffers
comptime _B_PLAN = 0
comptime _B_Y = 1
comptime _B_W = 2
comptime _B_WS = 3
comptime _B_TERMS = 4
comptime _B_SUM_A = 5
comptime _B_SUM_B = 6
comptime _B_ROWS = 7
comptime _B_QR = 8
comptime _B_R = 9
comptime _B_COUNT = 10


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(count: Int) -> Int:
    return ceildiv(max(count, 1), LSQ_TPB)


# ---------------------------------------------------------------------------------------------------- kernels


def lsq_terms_kernel[W: DType](pp: WPtr[W], y: WPtr[W], w: WPtr[W], x: WPtr[W], ws: WPtr[W], terms: WPtr[W], first_in: Int32, count_in: Int32, per_in: Int32,
                     flags_in: Int32, loss_in: Int32, f_scale: Scalar[W]):
    """Thread t: the cost's term of point first + t (lsq_cells.mojo `lsq_point_term`)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var e = Int(first_in) + t
    terms[unsafe_offset=e] = lsq_point_term(pp, ws.unsafe_offset(t * Int(per_in)), x, e, y, w, Int(flags_in), Int(loss_in), f_scale)


def lsq_rows_kernel[W: DType](pp: WPtr[W], y: WPtr[W], w: WPtr[W], x: WPtr[W], ws: WPtr[W], rows: WPtr[W], first_in: Int32, count_in: Int32, per_in: Int32,
                    n_in: Int32, flags_in: Int32, loss_in: Int32, f_scale: Scalar[W]):
    """Thread t: row first + t of [J | r] (lsq_cells.mojo `lsq_point_row`), n + 1 words of the row-major matrix."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var e = Int(first_in) + t
    var n = Int(n_in)
    lsq_point_row(pp, ws.unsafe_offset(t * Int(per_in)), x, e, n, y, w, Int(flags_in), Int(loss_in), f_scale, rows.unsafe_offset(e * (n + 1)))


def lsq_sum_kernel[W: DType](src: WPtr[W], dst: WPtr[W], count_in: Int32):
    """Thread t: block t of THE SUM over `count` words (lsq_cells.mojo `lsq_block_sum`)."""
    var t = _gid()
    var count = Int(count_in)
    if t >= ceildiv(count, LSQ_SUM_BLOCK):
        return
    dst[unsafe_offset=t] = lsq_block_sum(src, t, count)


# ---------------------------------------------------------------------------------------------------- the solve's words


struct LsqDevice[W: DType](Movable):
    """One solve's words on the device (module note), W the solve's (pkpd/width_steps.mojo): empty until `lsq_device_open`, empty again after
    `lsq_device_close`. A CPU library holds it empty for the whole solve, but for `asked`."""

    var held: List[DeviceBuffer[Self.W]]
    var singles: List[DeviceBuffer[DType.float32]]  # `lsq_singles` of the rows, the slices and the triangle
    var m: Int
    var n: Int
    var tall: Int   # the rows of the factorization (`lsq_device_open`)
    var per: Int    # scratch words a point (a whole problem: the program's values, or one unknown's tangents)
    var span: Int   # points a launch (a whole problem: unknowns)
    var whole: Bool       # a whole problem (optimize/lsq_whole.mojo), and the words each of its instructions makes
    var units: List[Int]
    #: lane w1255: a whole problem whose program calls the library: the program, replayed (optimize/lsq_asked.mojo); one or none
    var asked: List[ArcPointer[LsqReplay[Self.W]]]
    #: lane w1354: a whole problem with jac_sparsity: its groups of columns (0: none given) and the words of them (optimize/grouped_jacobian.mojo)
    var groups: Int
    var structure: List[DeviceBuffer[Self.W]]

    def __init__(out self):
        self.groups = 0
        self.structure = List[DeviceBuffer[Self.W]]()
        self.held = List[DeviceBuffer[Self.W]]()
        self.singles = List[DeviceBuffer[DType.float32]]()
        self.m = 0
        self.n = 0
        self.tall = 0
        self.per = 0
        self.span = 0
        self.whole = False
        self.units = List[Int]()
        self.asked = List[ArcPointer[LsqReplay[Self.W]]]()


def _ctx() raises -> DeviceContext:
    """The linalg binding's context (module note), which is the session's own (lane w922): a session's tensor is read where
    it lies."""
    comptime assert on_session_queue(_DEVCTX_SLOT), "core/session_queue.mojo lists the linalg binding's context slot"
    return process_ctx[_DEVCTX_SLOT]()


def lsq_device_finite(address: Int, count: Int) raises -> Bool:
    """Whether the `count` float32 words lent at device `address` are finite: one launch, one word read back."""
    return (lent_marks(_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0


def lsq_device_nan(address: Int, count: Int) raises -> Bool:
    """Whether the `count` float32 words lent at device `address` hold a NaN (audit w1334: curve_fit's nan_policy finds
    it where the data lies; before, the data came home for the test): one launch, one word read back."""
    return (lent_marks(_ctx(), address, count) & LENT_NAN) != 0


def _up[W: DType = DType.float32](ctx: DeviceContext, address: Int, count: Int, lent: Bool = False) raises -> DeviceBuffer[W]:
    """`count` words W at `address` (the caller's, alive for the call; `lent`: device words, read where they lie), or
    a one-word stand-in for an array the kernels never read (no data y, no weights)."""
    if count <= 0 or address == 0:
        return ctx.enqueue_create_buffer[W](1)
    if lent:
        return device_view[W](ctx, address, count)
    return transfer_upload_ptr[W](ctx, MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=address), count, count)


def lsq_device_open[W: DType, //](mut dev: LsqDevice[W], pp: List[Scalar[W]], y_at: Int, y_count: Int, w_at: Int, w_count: Int, m: Int,
                    n: Int, tall: Int, whole: Bool, x_at: Int = 0, x_count: Int = 0, y_lent: Bool = False,
                    w_lent: Bool = False) raises:
    """The solve's words: the point plan `pp` (`whole`: the program's own plan, optimize/lsq_whole.mojo), the data y
    (y_count words at y_at; 0: none; `y_lent`: on the device, read there) and the weights (likewise; `w_lent`, audit
    w1334: made on the device, read there) uploaded once, the
    x_count words of xdata that lie at device x_at (0: none) copied over the plan's last ones; the workspace, the terms,
    the sums' two levels, the m x (n + 1) rows and, for a problem whose rows are factored, the QR's scratch and triangle:
    `tall` rows are (m, or the n + 1 a problem of fewer points is filled up to with rows of zeros; 0: none). One wait."""
    var ctx = _ctx()
    var per = lsq_point_scratch(um_plan_header(pp, UH_SLOTS))
    var span = opt_range(per, m)
    var room = span * per
    dev.whole = whole
    if whole:  # the values, the tangents of `span` unknowns, the losses' three words a row
        per = um_plan_header(pp, UH_SLOTS)
        span = opt_range(per, n)
        if len(dev.asked) > 0:  # (lane w1255: a replayed program has no tangents; once a solve)
            span = 0
        room = (1 + span) * per + 3 * m
        dev.units = whole_instruction_units(pp)
    var wide = n + 1
    var blocks = ceildiv(m, LSQ_SUM_BLOCK)
    if len(dev.asked) > 0:  # lane w1255: xdata is an input of the replay, never a constant of a plan
        dev.asked[0][].open(ctx, x_at, x_count)
        dev.held.append(_up[W](ctx, Int(pp.unsafe_ptr()), len(pp)))
    elif x_at != 0 and x_count > 0:
        # the plan's own words go up, xdata's are copied behind them where they lie. The host's list ends where its
        # words end (lane w996: usermodel/lower.mojo `um_bind_first_input`'s `behind`; it held x_count zeros there, a
        # second list of them stood in for xdata, and neither was read)
        var plan = ctx.enqueue_create_buffer[W](len(pp) + x_count)
        var head = plan.create_sub_buffer[W](0, len(pp))
        ctx.enqueue_copy(dst_buf=head, src_ptr=pp.unsafe_ptr())
        var part = plan.create_sub_buffer[W](len(pp), x_count)
        var source = device_view[W](ctx, x_at, x_count)
        ctx.enqueue_copy(dst_buf=part, src_buf=source)
        dev.held.append(plan^)
        _ = head^  # views: the plan's buffer and the lender's words outlive the wait below
        _ = part^
        _ = source^
    else:
        dev.held.append(_up[W](ctx, Int(pp.unsafe_ptr()), len(pp)))
    dev.held.append(_up[W](ctx, y_at, y_count, y_lent))
    dev.held.append(_up[W](ctx, w_at, w_count, w_lent))
    dev.held.append(ctx.enqueue_create_buffer[W](room))
    dev.held.append(ctx.enqueue_create_buffer[W](m))
    dev.held.append(ctx.enqueue_create_buffer[W](blocks))
    dev.held.append(ctx.enqueue_create_buffer[W](max(ceildiv(blocks, LSQ_SUM_BLOCK), 1)))
    dev.held.append(ctx.enqueue_create_buffer[W](max(m, tall) * wide))
    dev.held.append(ctx.enqueue_create_buffer[W](
        lsq_slices_words[W](tall, wide) if tall > 0 else 1))
    dev.held.append(ctx.enqueue_create_buffer[W]((wide * wide) if tall > 0 else 1))
    var factored: List[Int] = [_B_ROWS, _B_QR, _B_R]
    dev.singles = lsq_singles(ctx, dev.held, factored)
    ctx.synchronize()
    dev.tall = tall
    dev.m = m
    dev.n = n
    dev.per = per
    dev.span = span
    _ = len(pp)  # read through its address by the upload above


def lsq_device_structure[W: DType, //](mut dev: LsqDevice[W], words: List[Scalar[W]]) raises:
    """After `lsq_device_open`, of a problem with jac_sparsity: its words up, once a solve. One wait."""
    var ctx = _ctx()
    dev.structure.append(_up[W](ctx, Int(words.unsafe_ptr()), len(words)))
    ctx.synchronize()
    _ = len(words)  # read through its address by the upload above


def lsq_device_close[W: DType, //](mut dev: LsqDevice[W]) raises:
    """The solve's words freed, and the frees drained on the context (x_decomp/linalg_public_device.mojo DEVIATION
    3010)."""
    if len(dev.held) == 0:
        return
    var ctx = _ctx()
    dev.singles = List[DeviceBuffer[DType.float32]]()
    dev.held = List[DeviceBuffer[W]]()
    dev.units = List[Int]()
    dev.structure = List[DeviceBuffer[W]]()
    ctx.synchronize()


def lsq_sum_enqueue[W: DType, //](ctx: DeviceContext, mut dev: LsqDevice[W], mut dx: DeviceBuffer[W], flags: Int, loss: Int,
                    f_scale: Scalar[W], mut left: Int) raises -> DeviceBuffer[W]:
    """The terms of the cost at the n unknowns in `dx` (words of the solve's strip, which outlives the caller's next
    wait), summed down to at most LSQ_SUM_BLOCK words (THE SUM); answers the solve's own buffer whose first `left` words
    are the sum's last ones, which the stage that judges the trial adds (optimize/lsq_drive_cells.mojo `trial_cell`).
    Enqueued only. (Lane w1328: `lsq_device_sum`, which sent x up and brought those words home, is deleted with its
    callers.)"""
    var m = dev.m
    var dpp = dev.held[_B_PLAN].copy()
    var dy = dev.held[_B_Y].copy()
    var dw = dev.held[_B_W].copy()
    var dws = dev.held[_B_WS].copy()
    var dterms = dev.held[_B_TERMS].copy()
    var da = dev.held[_B_SUM_A].copy()
    var db = dev.held[_B_SUM_B].copy()
    if dev.whole:
        if len(dev.asked) > 0:  # lane w1255: the program's words by a replay (one length test a whole problem's pass)
            asked_device_terms(ctx, dev.asked[0][], dpp, dx, dy, dw, dws, dterms, m, dev.per, flags, loss, f_scale)
        else:
            whole_device_terms(ctx, dpp, dx, dy, dw, dws, dterms, dev.units, m, dev.n, (1 + dev.span) * dev.per, flags,
                               loss, f_scale)
    var first = m if dev.whole else 0
    while first < m:  # driver-loop: over the launch ranges of the points (one launch unless the workspace is huge)
        var count = min(dev.span, m - first)
        ctx.enqueue_function[lsq_terms_kernel[W]](
            dpp.unsafe_ptr(), dy.unsafe_ptr(), dw.unsafe_ptr(), dx.unsafe_ptr(), dws.unsafe_ptr(),
            dterms.unsafe_ptr(), Int32(first), Int32(count), Int32(dev.per), Int32(flags), Int32(loss), f_scale,
            grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        first += count
    # THE SUM: terms -> a -> b -> a ..., until at most LSQ_SUM_BLOCK words are left
    left = m
    var level = 0
    while left > LSQ_SUM_BLOCK:  # driver-loop: over the sum's levels (log of m in base LSQ_SUM_BLOCK)
        var blocks = ceildiv(left, LSQ_SUM_BLOCK)
        if level == 0:
            ctx.enqueue_function[lsq_sum_kernel[W]](dterms.unsafe_ptr(), da.unsafe_ptr(), Int32(left),
                                                 grid_dim=(_grid(blocks), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        elif level % 2 == 1:
            ctx.enqueue_function[lsq_sum_kernel[W]](da.unsafe_ptr(), db.unsafe_ptr(), Int32(left),
                                                 grid_dim=(_grid(blocks), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        else:
            ctx.enqueue_function[lsq_sum_kernel[W]](db.unsafe_ptr(), da.unsafe_ptr(), Int32(left),
                                                 grid_dim=(_grid(blocks), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        left = blocks
        level += 1
    var sums = dterms.copy()
    if level > 0:
        sums = da.copy() if level % 2 == 1 else db.copy()
    _ = dpp^  # (the solve's own buffers, held to its end)
    _ = dy^
    _ = dw^
    _ = dws^
    _ = dterms^
    _ = da^
    _ = db^
    return sums^


def lsq_device_kept[W: DType, //](dev: LsqDevice[W], factored: Bool) -> DeviceBuffer[W]:
    """The buffer the triangles are left in, or the one of the rows themselves."""
    return dev.held[_B_R if factored else _B_ROWS].copy()


def lsq_factor_scratch[W: DType, //](dev: LsqDevice[W]) -> DeviceBuffer[W]:
    """The words of the slices' triangles (`qr_slice_count` of them)."""
    return dev.held[_B_QR].copy()


@always_inline
def lsq_slices_words[W: DType](tall: Int, wide: Int) -> Int:
    """The words a factorization of `tall` rows works in beside them: the slices' triangles, or optimize/lsq_triangle.mojo's."""
    comptime if W == DType.uint64:
        return triangle_room(tall, wide)
    else:
        return qr_slice_count(tall, wide) * wide * wide


@always_inline
def lsq_singles[W: DType, //](ctx: DeviceContext, held: List[DeviceBuffer[W]], places: List[Int]) -> List[DeviceBuffer[DType.float32]]:
    """Once a solve, of a float32 one: the buffers `held` at `places` under the type x_decomp's `qr_factor` takes, views that the owner of `held` keeps
    beside it. Of a binary64 solve none."""
    var views = List[DeviceBuffer[DType.float32]]()
    comptime if W == DType.float32:
        for k in range(len(places)):  # small-loop(the buffers of a factorization)
            views.append(device_view[DType.float32](ctx, Int(held[places[k]].unsafe_ptr()), len(held[places[k]])))
    return views^


def lsq_factor_enqueue[W: DType, //](ctx: DeviceContext, mut dev: LsqDevice[W]) raises:
    """R of the QR of the rows just made (`lsq_rows_enqueue`), left in `lsq_device_kept`'s buffer: nothing comes home. A
    matrix of one slice is only enqueued (`qr_factor`'s own launches; its scratch, which it does not touch then, lends tau
    its one word); one of more goes through `qr_factor`, which waits. Of a binary64 solve optimize/lsq_triangle.mojo's launches, always only enqueued."""
    var wide = dev.n + 1
    comptime if W == DType.uint64:
        var drows = dev.held[_B_ROWS].copy()
        var dqr = dev.held[_B_QR].copy()
        var dr = dev.held[_B_R].copy()
        triangle_enqueue(ctx, drows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dqr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                         dr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dev.tall, wide)
        _ = drows^  # destroyed; the next `lsq_rows_enqueue` writes every one again
        _ = dqr^
        _ = dr^
    else:
        var drows = dev.singles[0].copy()
        var dqr = dev.singles[1].copy()
        var dr = dev.singles[2].copy()
        if qr_slice_count(dev.tall, wide) == 1:
            qr_split_enqueue(ctx, drows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                             dr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                             dqr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dev.tall, wide, wide, 1)
        else:
            _ = qr_factor(ctx, drows, dqr, dr, dev.tall, wide)
        _ = drows^  # destroyed; the next `lsq_rows_enqueue` writes every one again
        _ = dqr^
        _ = dr^


def lsq_rows_enqueue[W: DType, //](ctx: DeviceContext, mut dev: LsqDevice[W], mut dx: DeviceBuffer[W], flags: Int, loss: Int,
                  f_scale: Scalar[W]) raises:
    """The launches that write [J | r] at x, and the rows of zeros behind them up to `dev.tall` (they change no R). Enqueued
    only: the caller holds `dx` to its next wait."""
    var m = dev.m
    var n = dev.n
    var dpp = dev.held[_B_PLAN].copy()
    var dy = dev.held[_B_Y].copy()
    var dw = dev.held[_B_W].copy()
    var dws = dev.held[_B_WS].copy()
    var drows = dev.held[_B_ROWS].copy()
    if dev.whole:
        if len(dev.asked) > 0:  # lane w1255, as in `lsq_sum_enqueue`
            asked_device_rows(ctx, dev.asked[0][], dpp, dx, dy, dw, dws, drows, m, n, dev.per, flags, loss, f_scale)
        elif dev.groups > 0:  # lane w1354: jac_sparsity
            var structure = dev.structure[0].copy()
            grouped_device_rows(ctx, dpp, dx, dy, dw, dws, drows, structure, dev.groups, dev.units, m, n, dev.span,
                                (1 + dev.span) * dev.per, flags, loss, f_scale)
            _ = structure^  # (the solve's own buffer, held to its end)
        else:
            whole_device_rows(ctx, dpp, dx, dy, dw, dws, drows, dev.units, m, n, dev.span, (1 + dev.span) * dev.per,
                              flags, loss, f_scale)
    var first = m if dev.whole else 0
    # (a workspace of fewer points than the problem has holds the last launch's values alone)
    var asked = flags if dev.span >= m else flags & ~LSQ_STANDING
    while first < m:  # driver-loop: over the launch ranges of the points (one launch unless the workspace is huge)
        var count = min(dev.span, m - first)
        ctx.enqueue_function[lsq_rows_kernel[W]](
            dpp.unsafe_ptr(), dy.unsafe_ptr(), dw.unsafe_ptr(), dx.unsafe_ptr(), dws.unsafe_ptr(),
            drows.unsafe_ptr(), Int32(first), Int32(count), Int32(dev.per), Int32(n), Int32(asked), Int32(loss),
            f_scale, grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
        first += count
    if dev.tall > m:
        var filled = drows.create_sub_buffer[W](m * (n + 1), (dev.tall - m) * (n + 1))
        ctx.enqueue_memset(filled, wzero[W]())
        _ = filled^
    _ = dpp^  # (the solve's own buffers, held to its end)
    _ = dy^
    _ = dw^
    _ = dws^
    _ = drows^
