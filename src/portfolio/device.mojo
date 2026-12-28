# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The portfolio family on the device (lane nf-portfolio-rsf, 2026-12-01): the launches of the table's operations
(portfolio/words.mojo). Every portfolio's arithmetic is the body of portfolio/qp_form.mojo (`pf_qp_problem`, which
forms the program and calls the optimize family's ADMM body) or portfolio/rp_body.mojo (`pf_rp_problem`), the same
bodies the host column (portfolio/host/host.mojo) calls.

ONE THREAD PER PORTFOLIO OF A BATCH. ADMM and coordinate descent are chains of iterations, each reading the last
(serial by nature within one portfolio); the independent units are the portfolios (a batch of expected-return
scenarios, of resampled covariances, of risk aversions), and a batch of them fills the device in one launch. Each
thread's scratch is its own slice of one device workspace (never the thread's frame), sized per portfolio from n
and the method. A batch whose workspace would pass PF_WS_WORDS runs as consecutive launches over contiguous ranges
of portfolios: the range decides WHICH THREAD runs a portfolio, never what it computes. One upload of the inputs,
the launches, one download of each output: no host step between them.
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_words, device_view, publish_words
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.science_ctx_slots import PORTFOLIO_CTX_SLOT
from core.session_queue import on_session_queue
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, TRANSFER_TIER_IDENTICAL
from core.hostptr import f32_ptr
from optimize.linalg_body import PF, PI
from portfolio.qp_form import pf_qp_problem, pf_qp_scratch, pf_qp_plan, pf_qp_settings
from portfolio.rp_body import pf_rp_problem, pf_rp_scratch
from optimize.lp_body import (
    PA_PART, PA_ROW, PA_X, pd_advance, pd_answer_cell, pd_answer_count, pd_layout_of, pd_steps_a_launch,
)
from optimize.pdlp_drive import PdDrive
from optimize.simplex_body import VF, VI
from optimize.words import LW_CHECK, LW_MAX_ITER, LW_SCALING
from portfolio.cvar_body import (
    PfCvarCall, PfCvarLayout, pf_cvar_close, pf_cvar_column_cell, pf_cvar_finish, pf_cvar_load_cell, pf_cvar_open,
    pf_cvar_open_state, pf_cvar_plan, pf_cvar_row_cell, pf_cvar_rows, pf_cvar_scratch, pf_cvar_settings, pf_cvar_spreads,
    pf_cvar_vars,
)
from portfolio.words import (
    PW_N, PW_BATCH, PW_METHOD, PW_HAS_MU, PW_HAS_TARGET, PW_SMU, PW_SCOV, PW_SLO, PW_SHI, PW_STARGET, PW_MAX_ITER,
    PF_EPS_ABS, PF_EPS_REL, RW_N, RW_BATCH, RW_HAS_MU, RW_SCOV, RW_SMU, RW_SB, PI_LEN, pf_words32, pf_floats32,
    PW_LENT, RW_LENT,
    CW_N, CW_BATCH, CW_T, CW_K, CW_HAS_MU, CW_HAS_TARGET, CW_SR, CW_SMU, CW_SLO, CW_SHI, CW_STARGET, CW_SA, CW_SB,
    CW_MAX_ITER, CW_LENT, CF_EPS_ABS, CF_EPS_REL, CI_LEN,
)

#: Threads per block: one portfolio per thread, each a long chain of small dense loops.
comptime PF_TPB = 64
#: The most Float32 workspace words one launch holds (256 MiB); a larger batch runs as consecutive ranges.
comptime PF_WS_WORDS = 64 * 1024 * 1024

comptime _PF_POOL = ("MojolearnPortfolioTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                     else "MojolearnPortfolioTransferStagesFastV1")


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), PF_TPB)


# ---------------------------------------------------------------------------------------------------- kernels


def pf_qp_kernel(mu: PF, cov: PF, lo: PF, hi: PF, tgt: PF, wo: PF, rco: PF, info: PF, pi: PI, pf: PF, qpi: PI,
                 qpf: PF, ws: PF, words_in: Int32, first_in: Int32, count_in: Int32):
    """Portfolio first + t of the batch on thread t, its scratch slice t of `ws` (`words_in` words each)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    pf_qp_problem(Int(first_in) + t, mu, cov, lo, hi, tgt, wo, rco, info, pi, pf, qpi, qpf, ws.unsafe_offset(t * Int(words_in)))


def pf_cvar_open_kernel(r: PF, mu: PF, lo: PF, hi: PF, tgt: PF, am: PF, bv: PF, pi: PI, pf: PF, lpi: PI, lpf: PF,
                        ws: PF, words_in: Int32, first_in: Int32, count_in: Int32):
    """Minimum-CVaR portfolio first + t of the batch on thread t (lane new-finance): its program formed and loaded in its
    scratch slice t of `ws` (`words_in` words each): portfolio/cvar_body.mojo."""
    var t = _gid()
    if t < Int(count_in):
        pf_cvar_open(PfCvarCall(Int(first_in) + t, r, mu, lo, hi, tgt, am, bv, pi, pf), lpi, lpf,
                     VF(ws).words_from(t * Int(words_in)))


def pf_cvar_advance_kernel(ws: PF, alive: PI, lpi: PI, lp_at: Int32, words_in: Int32, steps: Int32, count_in: Int32):
    """The solve of slice t carried on by at most `steps` steps (optimize/lp_body.mojo `pd_advance`); 1 into `alive` while
    it goes on (only 1 is ever stored, so the threads' order does not matter)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    if pd_advance[False](pd_layout_of(lpi), VF(ws).words_from(t * Int(words_in) + Int(lp_at)), Int(steps)):
        var flag = VI(alive)
        flag[0] = Int32(1)


def pf_cvar_close_kernel(r: PF, mu: PF, lo: PF, hi: PF, tgt: PF, am: PF, bv: PF, wo: PF, info: PF, pi: PI, pf: PF,
                         lpi: PI, ws: PF, words_in: Int32, first_in: Int32, count_in: Int32):
    """Portfolio first + t's weights and info row from its slice."""
    var t = _gid()
    if t < Int(count_in):
        var bidx = Int(first_in) + t
        var C = PfCvarCall(bidx, r, mu, lo, hi, tgt, am, bv, pi, pf)
        pf_cvar_close[False](C, lpi, VF(ws).words_from(t * Int(words_in)), VF(wo).words_from(bidx * C.n),
                             VF(info).words_from(bidx * CI_LEN))


# ---- one large portfolio on every device thread (`_cvar_spread`)


def pf_cvar_form_kernel(r: PF, mu: PF, lo: PF, hi: PF, tgt: PF, am: PF, bv: PF, pi: PI, pf: PF, ws: PF, bidx_in: Int32,
                        count_in: Int64):
    """Portfolio bidx's program formed, a thread a row, then a thread a variable."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var C = PfCvarCall(Int(bidx_in), r, mu, lo, hi, tgt, am, bv, pi, pf)
    if t < C.rows:
        pf_cvar_row_cell(C, ws, t)
    else:
        pf_cvar_column_cell(C, ws, t - C.rows)


def pf_cvar_load_kernel(ws: PF, lpi: PI, lpf: PF, lp: PF, n: Int32, count_in: Int64):
    """The formed program into PDLP's words: a thread a row, a thread a variable, the last one the state."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var L = pd_layout_of(lpi)
    var lay = PfCvarLayout(L.n, L.mub)
    if t < L.m + L.n:
        pf_cvar_load_cell(L, lay, ws, lp, t)
    else:
        pf_cvar_open_state(L, lay, ws, lp, lpi, lpf, Int(n))


def pf_cvar_answer_kernel[S: Int](ws: PF, lpi: PI, lp: PF, count_in: Int64):
    """Cell t of the answer's stage S (optimize/lp_body.mojo PA_*) into the portfolio's scratch."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var L = pd_layout_of(lpi)
    var lay = PfCvarLayout(L.n, L.mub)
    var own = VF(ws)
    pd_answer_cell[S, True](L, lp, t, own.words_from(lay.c), own.words_from(lay.aub), own.words_from(lay.bub),
                            own.words_from(lay.aeq), own.words_from(lay.beq), own.words_from(lay.x),
                            own.words_from(lay.dual), own.words_from(lay.info))


def pf_cvar_finish_kernel(r: PF, mu: PF, lo: PF, hi: PF, tgt: PF, am: PF, bv: PF, wo: PF, info: PF, pi: PI, pf: PF,
                          ws: PF, bidx_in: Int32):
    """One thread: portfolio bidx's weights and info row (T folds of n words and a sort of T: `pf_cvar_finish`)."""
    if _gid() != 0:
        return
    var bidx = Int(bidx_in)
    var C = PfCvarCall(bidx, r, mu, lo, hi, tgt, am, bv, pi, pf)
    pf_cvar_finish(C, ws, VF(wo).words_from(bidx * C.n), VF(info).words_from(bidx * CI_LEN))


def pf_rp_kernel(cov: PF, mu: PF, bud: PF, wo: PF, rco: PF, info: PF, pi: PI, pf: PF, ws: PF, first_in: Int32,
                 count_in: Int32):
    var t = _gid()
    if t >= Int(count_in):
        return
    var words = pf_rp_scratch(Int(pi[unsafe_offset=RW_N]))
    pf_rp_problem(Int(first_in) + t, cov, mu, bud, wo, rco, info, pi, pf, ws.unsafe_offset(t * words))


# ---------------------------------------------------------------------------------------------------- transfers


def _pf_ctx() raises -> DeviceContext:
    """The family's one process-lifetime context: the session's (core/session_queue.mojo)."""
    comptime assert on_session_queue(PORTFOLIO_CTX_SLOT), "core/session_queue.mojo lists core/science_ctx_slots.mojo"
    return process_ctx[PORTFOLIO_CTX_SLOT]()


@always_inline
def pf_input_count(stride: Int, per: Int, batch: Int) -> Int:
    """Words of one input: one block when shared (stride 0), else one per portfolio; 0 when the call has none."""
    if per <= 0:
        return 0
    if stride == 0:
        return per
    return batch * per


@always_inline
def _lent(word: Int, slot: Int) -> Bool:
    """Whether address `slot` of an operation is device memory, by its lent word (portfolio/words.mojo PW_LENT)."""
    return (word >> slot) & 1 != 0


def _up(ctx: DeviceContext, addr: Int, count: Int, lent: Bool = False) raises -> DeviceBuffer[DType.float32]:
    """`count` float32 words at `addr` (the caller's, alive for the call; `lent`: device words, read where they lie), or a
    one-word stand-in for an input the call does not have (never read)."""
    if count <= 0:
        return ctx.enqueue_create_buffer[DType.float32](1)
    if lent:
        return device_view[DType.float32](ctx, addr, count)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), count, count)


def _up_i32(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(words)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


def _up_f32(ctx: DeviceContext, words: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var n = len(words)
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, n)


def _download(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int) raises:
    transfer_download_f32_into[_PF_POOL](ctx, buf, n, f32_ptr(addr))


def _land(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int, there: Bool) raises:
    """An answer's end: its download, or (`there`) the publishing pass over the device words it was written to, which the
    info rows' download after it waits for."""
    if there:
        publish_words(ctx, addr, n, MEMBER_F32)
        return
    _download(ctx, buf, n, addr)


@always_inline
def pf_range(per_portfolio: Int, batch: Int) -> Int:
    """Portfolios per launch so one launch's workspace stays within PF_WS_WORDS (at least one)."""
    return max(1, min(batch, PF_WS_WORDS // max(per_portfolio, 1)))


# ---------------------------------------------------------------------------------------------------- operations


def portfolio_qp_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1: the batch of quadratic-program portfolios, one thread per portfolio (portfolio/qp_form.mojo)."""
    var n = p[PW_N]
    var batch = p[PW_BATCH]
    var method = p[PW_METHOD]
    var has_mu = p[PW_HAS_MU] != 0
    var has_t = p[PW_HAS_TARGET] != 0
    var ctx = _pf_ctx()
    var lent = p[PW_LENT]
    var dmu = _up(ctx, a[0], pf_input_count(p[PW_SMU], n if has_mu else 0, batch), _lent(lent, 0))
    var dcov = _up(ctx, a[1], pf_input_count(p[PW_SCOV], n * n, batch), _lent(lent, 1))
    var dlo = _up(ctx, a[2], pf_input_count(p[PW_SLO], n, batch))
    var dhi = _up(ctx, a[3], pf_input_count(p[PW_SHI], n, batch))
    var dt = _up(ctx, a[4], pf_input_count(p[PW_STARGET], 1 if has_t else 0, batch))
    var dw = answer_words[DType.float32](ctx, a[5], batch * n, _lent(lent, 5))
    var drc = answer_words[DType.float32](ctx, a[6], batch * n, _lent(lent, 6))
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * PI_LEN)
    var words = pf_words32(p)
    var floats = pf_floats32(f)
    var qwords = pf_words32(pf_qp_plan(n, method, has_t, p[PW_MAX_ITER]))
    var qfloats = pf_floats32(pf_qp_settings(f[PF_EPS_ABS], f[PF_EPS_REL]))
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var qpib = _up_i32(ctx, qwords)
    var qpfb = _up_f32(ctx, qfloats)
    var per = pf_qp_scratch(n, method, has_t)
    var span = pf_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[pf_qp_kernel](
            dmu.unsafe_ptr(), dcov.unsafe_ptr(), dlo.unsafe_ptr(), dhi.unsafe_ptr(), dt.unsafe_ptr(), dw.unsafe_ptr(),
            drc.unsafe_ptr(), dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), qpib.unsafe_ptr(),
            qpfb.unsafe_ptr(), ws.unsafe_ptr(), Int32(per), Int32(first), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(PF_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _land(ctx, dw, batch * n, a[5], _lent(lent, 5))
    _land(ctx, drc, batch * n, a[6], _lent(lent, 6))
    _download(ctx, dinfo, batch * PI_LEN, a[7])
    # the buffers the queued launches read stay alive past the last download (AGENTS.md part 6)
    _ = dmu^
    _ = dcov^
    _ = dlo^
    _ = dhi^
    _ = dt^
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = qpib^
    _ = qpfb^
    _ = words^
    _ = floats^
    _ = qwords^
    _ = qfloats^


def _cvar_answer[S: Int](ctx: DeviceContext, mut ws: DeviceBuffer[DType.float32], mut lpib: DeviceBuffer[DType.int32],
                         d: PdDrive) raises:
    """PDLP's answer, stage S of it, from the driver's words into the portfolio's scratch."""
    var count = pd_answer_count[S](d.L)
    ctx.enqueue_function[pf_cvar_answer_kernel[S]](
        ws.unsafe_ptr(), lpib.unsafe_ptr(), d.words.raw(), Int64(count), grid_dim=(_grid(count), 1, 1),
        block_dim=(PF_TPB, 1, 1))


def portfolio_cvar_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 3 (lane new-finance): the batch of minimum-CVaR portfolios (portfolio/cvar_body.mojo), by the optimize
    family's cost rule (`pf_cvar_spreads`, once a call): side by side, one thread per portfolio, each solve cut into launches
    of a bounded length; or one after another, each program's stages on every device thread (optimize/pdlp_drive.mojo). One upload of the inputs (none of one lent on the device), the launches, one download of
    each output (none of the weights where they are answered on the device)."""
    var n = p[CW_N]
    var batch = p[CW_BATCH]
    var T = p[CW_T]
    var k = p[CW_K]
    var has_mu = p[CW_HAS_MU] != 0
    var has_t = p[CW_HAS_TARGET] != 0
    var lent = p[CW_LENT]  # an input lent on the device is read where it lies (lanes w913c, w923)
    var ctx = _pf_ctx()
    var dr = _up(ctx, a[0], pf_input_count(p[CW_SR], T * n, batch), _lent(lent, 0))
    var dmu = _up(ctx, a[1], pf_input_count(p[CW_SMU], n if has_mu else 0, batch), _lent(lent, 1))
    var dlo = _up(ctx, a[2], pf_input_count(p[CW_SLO], n, batch))
    var dhi = _up(ctx, a[3], pf_input_count(p[CW_SHI], n, batch))
    var dt = _up(ctx, a[4], pf_input_count(p[CW_STARGET], 1 if has_t else 0, batch), _lent(lent, 4))
    var da = _up(ctx, a[5], pf_input_count(p[CW_SA], k * n, batch), _lent(lent, 5))
    var db = _up(ctx, a[6], pf_input_count(p[CW_SB], k, batch), _lent(lent, 6))
    var dw = answer_words[DType.float32](ctx, a[7], batch * n, _lent(lent, 7))
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * CI_LEN)
    var words = pf_words32(p)
    var floats = pf_floats32(f)
    var lwords = pf_words32(pf_cvar_plan(n, T, k, has_t, p[CW_MAX_ITER]))
    var lfloats = pf_floats32(pf_cvar_settings(f[CF_EPS_ABS], f[CF_EPS_REL]))
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var lpib = _up_i32(ctx, lwords)
    var lpfb = _up_f32(ctx, lfloats)
    var nv = pf_cvar_vars(n, T)
    var rows = pf_cvar_rows(T, k, has_t)
    var lp_at = PfCvarLayout(nv, rows).lp
    var spread = pf_cvar_spreads(n, T, k, has_t, batch)
    var per = lp_at if spread else pf_cvar_scratch(n, T, k, has_t)  # (the driver holds PDLP's own words)
    var span = 1 if spread else pf_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    if spread:
        # above the optimize family's cost rule: each portfolio's program on every device thread, one after another
        var d = PdDrive(ctx, nv, rows + 1, rows)
        for b in range(batch):  # driver-loop: over the portfolios of the batch
            ctx.enqueue_function[pf_cvar_form_kernel](
                dr.unsafe_ptr(), dmu.unsafe_ptr(), dlo.unsafe_ptr(), dhi.unsafe_ptr(), dt.unsafe_ptr(), da.unsafe_ptr(),
                db.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), Int32(b), Int64(rows + nv),
                grid_dim=(_grid(rows + nv), 1, 1), block_dim=(PF_TPB, 1, 1))
            ctx.enqueue_function[pf_cvar_load_kernel](
                ws.unsafe_ptr(), lpib.unsafe_ptr(), lpfb.unsafe_ptr(), d.words.raw(), Int32(n), Int64(rows + nv + 2),
                grid_dim=(_grid(rows + nv + 2), 1, 1), block_dim=(PF_TPB, 1, 1))
            d.solve(Int(lwords[LW_SCALING]), Int(lwords[LW_CHECK]), Int(lwords[LW_MAX_ITER]))
            _cvar_answer[PA_X](ctx, ws, lpib, d)
            _cvar_answer[PA_PART](ctx, ws, lpib, d)
            _cvar_answer[PA_ROW](ctx, ws, lpib, d)
            ctx.enqueue_function[pf_cvar_finish_kernel](
                dr.unsafe_ptr(), dmu.unsafe_ptr(), dlo.unsafe_ptr(), dhi.unsafe_ptr(), dt.unsafe_ptr(), da.unsafe_ptr(),
                db.unsafe_ptr(), dw.unsafe_ptr(), dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(),
                Int32(b), grid_dim=(1, 1, 1), block_dim=(PF_TPB, 1, 1))
        ctx.synchronize()
        _ = d^
    var alive = ctx.enqueue_create_buffer[DType.int32](1)
    var home = List[Int32](length=1, fill=Int32(0))
    var steps = pd_steps_a_launch(nv, rows + 1)
    var first = batch if spread else 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one range unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[pf_cvar_open_kernel](
            dr.unsafe_ptr(), dmu.unsafe_ptr(), dlo.unsafe_ptr(), dhi.unsafe_ptr(), dt.unsafe_ptr(), da.unsafe_ptr(),
            db.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), lpib.unsafe_ptr(), lpfb.unsafe_ptr(), ws.unsafe_ptr(),
            Int32(per), Int32(first), Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(PF_TPB, 1, 1))
        home[0] = Int32(1)
        while home[0] != Int32(0):  # driver-loop: over the slices of the solve (each a bounded launch: `pd_steps_a_launch`)
            ctx.enqueue_memset(alive, Int32(0))
            ctx.enqueue_function[pf_cvar_advance_kernel](
                ws.unsafe_ptr(), alive.unsafe_ptr(), lpib.unsafe_ptr(), Int32(lp_at), Int32(per), Int32(steps),
                Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(PF_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=alive)
            ctx.synchronize()
        ctx.enqueue_function[pf_cvar_close_kernel](
            dr.unsafe_ptr(), dmu.unsafe_ptr(), dlo.unsafe_ptr(), dhi.unsafe_ptr(), dt.unsafe_ptr(), da.unsafe_ptr(),
            db.unsafe_ptr(), dw.unsafe_ptr(), dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), lpib.unsafe_ptr(),
            ws.unsafe_ptr(), Int32(per), Int32(first), Int32(count), grid_dim=(_grid(count), 1, 1),
            block_dim=(PF_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _ = alive^
    _land(ctx, dw, batch * n, a[7], _lent(lent, 7))
    _download(ctx, dinfo, batch * CI_LEN, a[8])
    # the buffers the queued launches read stay alive past the last download (AGENTS.md part 6)
    _ = dr^
    _ = dmu^
    _ = dlo^
    _ = dhi^
    _ = dt^
    _ = da^
    _ = db^
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = lpib^
    _ = lpfb^
    _ = words^
    _ = floats^
    _ = lwords^
    _ = lfloats^


def portfolio_rp_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2: the batch of risk parity portfolios, one thread per portfolio (portfolio/rp_body.mojo)."""
    var n = p[RW_N]
    var batch = p[RW_BATCH]
    var has_mu = p[RW_HAS_MU] != 0
    var ctx = _pf_ctx()
    var lent = p[RW_LENT]
    var dcov = _up(ctx, a[0], pf_input_count(p[RW_SCOV], n * n, batch), _lent(lent, 0))
    var dmu = _up(ctx, a[1], pf_input_count(p[RW_SMU], n if has_mu else 0, batch), _lent(lent, 1))
    var db = _up(ctx, a[2], pf_input_count(p[RW_SB], n, batch))
    var dw = answer_words[DType.float32](ctx, a[3], batch * n, _lent(lent, 3))
    var drc = answer_words[DType.float32](ctx, a[4], batch * n, _lent(lent, 4))
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * PI_LEN)
    var words = pf_words32(p)
    var floats = pf_floats32(f)
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var per = pf_rp_scratch(n)
    var span = pf_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one launch unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[pf_rp_kernel](
            dcov.unsafe_ptr(), dmu.unsafe_ptr(), db.unsafe_ptr(), dw.unsafe_ptr(), drc.unsafe_ptr(),
            dinfo.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), ws.unsafe_ptr(), Int32(first), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(PF_TPB, 1, 1))
        first += count
    ctx.synchronize()
    _land(ctx, dw, batch * n, a[3], _lent(lent, 3))
    _land(ctx, drc, batch * n, a[4], _lent(lent, 4))
    _download(ctx, dinfo, batch * PI_LEN, a[5])
    _ = dcov^
    _ = dmu^
    _ = db^
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = floats^
