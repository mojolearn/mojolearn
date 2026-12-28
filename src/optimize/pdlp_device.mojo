# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""linprog's 'pdlp' on the device (operation 2), BY THE COST RULE (optimize/lp_body.mojo `opt_pdlp_spreads`, from the
call's sizes alone, once a call): the batch's problems side by side, one device thread each (the three kernels here), or
each problem's stages on every device thread, the problems one after another (optimize/pdlp_drive.mojo). The words are the
same either way (optimize/lp_body.mojo's note), so the rule decides where the answer is computed, never what it is.

A THREAD'S SOLVE IS CUT INTO LAUNCHES OF A BOUNDED LENGTH (`pd_steps_a_launch`): its state is the problem's own words, so a
launch carries every problem of the range on by so many steps and the next goes on where it stood; one word comes home
after each (whether any problem still runs). Before, the whole solve, up to the iteration limit, was one launch.

A FILE OF ITS OWN, as optimize/lp_spread.mojo is and for its reason: optimize/device.mojo's transfers and grid are
imported by the libraries of scipy.optimize's searches and of scipy.integrate, which do not compile this method.

UNSAFE MEMORY OPERATIONS: the kernels' arguments."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_words
from optimize.device import (
    OPT_TPB, _download, _gid, _grid, _land, _opt_ctx, _up, _up_f32, _up_i32, opt_floats32, opt_input_count, opt_words32,
)
from optimize.linalg_body import PF, PI
from optimize.lp_body import (
    LpLayout, opt_pdlp_close, opt_pdlp_open, opt_pdlp_scratch, opt_pdlp_spreads, pd_advance, pd_layout_of,
    pd_steps_a_launch,
)
from optimize.pdlp_drive import _held, pdlp_drive_buffers
from optimize.simplex_body import VF, VI
from optimize.words import (
    LI_LEN, LW_BATCH, LW_CHECK, LW_LEN, LW_MAX_ITER, LW_MEQ, LW_MUB, LW_N, LW_SAEQ, LW_SAUB, LW_SBEQ, LW_SBUB, LW_SC,
    LW_SCALING, LW_SL, LW_SU, opt_lent_at, opt_range,
)


# ------------------------------------------------------------------------------- a problem in one thread


def opt_pdlp_open_kernel(c: PF, aub: PF, bub: PF, aeq: PF, beq: PF, lb: PF, ub: PF, pi: PI, pf: PF, ws: PF,
                         first_in: Int32, count_in: Int32):
    """Problem first + t of the batch loaded into its scratch slice t of `ws`."""
    var t = _gid()
    if t < Int(count_in):
        opt_pdlp_open(Int(first_in) + t, c, aub, bub, aeq, beq, lb, ub, pi, pf,
                      VF(ws).words_from(t * pd_layout_of(pi).pr))


def opt_pdlp_advance_kernel(ws: PF, alive: PI, n: Int32, m: Int32, mub: Int32, steps: Int32, count_in: Int32):
    """The problem of slice t carried on by at most `steps` steps; 1 into `alive` while it goes on (only 1 is ever stored,
    so the threads' order does not matter)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var L = LpLayout(Int(n), Int(m), Int(mub))
    if pd_advance[False](L, VF(ws).words_from(t * L.pr), Int(steps)):
        var flag = VI(alive)
        flag[0] = Int32(1)


def opt_pdlp_close_kernel(c: PF, aub: PF, bub: PF, aeq: PF, beq: PF, xo: PF, dual: PF, info: PF, pi: PI, ws: PF,
                          first_in: Int32, count_in: Int32):
    """Problem first + t's answer from its slice."""
    var t = _gid()
    if t < Int(count_in):
        opt_pdlp_close[False](Int(first_in) + t, c, aub, bub, aeq, beq, xo, dual, info, pi,
                              VF(ws).words_from(t * pd_layout_of(pi).pr))


def pdlp_advance_all(ctx: DeviceContext, mut ws: DeviceBuffer[DType.float32], n: Int, m: Int, mub: Int, count: Int) raises:
    """The `count` loaded problems of `ws`, a slice each, to their ends, side by side (module note)."""
    var alive = ctx.enqueue_create_buffer[DType.int32](1)
    var home = List[Int32](length=1, fill=Int32(1))
    var steps = pd_steps_a_launch(n, m)
    var words = _held(ws)
    var flag = _held(alive)
    while home[0] != Int32(0):  # driver-loop: over the slices of the solve (each a bounded launch)
        ctx.enqueue_memset(alive, Int32(0))
        ctx.enqueue_function[opt_pdlp_advance_kernel](
            words.raw(), flag.raw(), Int32(n), Int32(m), Int32(mub), Int32(steps), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=alive)
        ctx.synchronize()
    _ = alive^


# ---------------------------------------------------------------------------------------------- the operation


def optimize_pdlp_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2: the batch of LPs by PDLP. One upload of the inputs, the launches, one download of each output: no host
    step between them but the stop words."""
    var n = p[LW_N]
    var mub = p[LW_MUB]
    var meq = p[LW_MEQ]
    var m = mub + meq
    var batch = p[LW_BATCH]
    var spread = opt_pdlp_spreads(n, mub, meq, batch)
    var ctx = _opt_ctx()
    var dc = _up(ctx, a[0], opt_input_count(p[LW_SC], n, batch), opt_lent_at(p, LW_LEN, 0))
    var daub = _up(ctx, a[1], opt_input_count(p[LW_SAUB], mub * n, batch), opt_lent_at(p, LW_LEN, 1))
    var dbub = _up(ctx, a[2], opt_input_count(p[LW_SBUB], mub, batch), opt_lent_at(p, LW_LEN, 2))
    var daeq = _up(ctx, a[3], opt_input_count(p[LW_SAEQ], meq * n, batch), opt_lent_at(p, LW_LEN, 3))
    var dbeq = _up(ctx, a[4], opt_input_count(p[LW_SBEQ], meq, batch), opt_lent_at(p, LW_LEN, 4))
    var dlb = _up(ctx, a[5], opt_input_count(p[LW_SL], n, batch))
    var dub = _up(ctx, a[6], opt_input_count(p[LW_SU], n, batch))
    var x_stays = opt_lent_at(p, LW_LEN, 7)
    var rows_stay = opt_lent_at(p, LW_LEN, 8)
    var dx = answer_words[DType.float32](ctx, a[7], batch * n, x_stays)
    var dd = answer_words[DType.float32](ctx, a[8], 2 * batch * m, rows_stay)
    var dinfo = ctx.enqueue_create_buffer[DType.float32](batch * LI_LEN)
    var words = opt_words32(p)
    var floats = opt_floats32(f)
    var pib = _up_i32(ctx, words)
    var pfb = _up_f32(ctx, floats)
    var per = opt_pdlp_scratch(n, m)
    var span = opt_range(per, batch)
    var ws = ctx.enqueue_create_buffer[DType.float32](1 if spread else span * per)
    if spread:
        pdlp_drive_buffers(ctx, dc, daub, dbub, daeq, dbeq, dlb, dub, dx, dd, dinfo, pib, pfb, n, mub, meq, batch,
                           p[LW_SCALING], p[LW_CHECK], p[LW_MAX_ITER])
    # each buffer's words for the launches, taken once; the buffers are named past the last download
    var c = _held(dc)
    var aub = _held(daub)
    var bub = _held(dbub)
    var aeq = _held(daeq)
    var beq = _held(dbeq)
    var lb = _held(dlb)
    var ub = _held(dub)
    var plan = _held(pib)
    var own = _held(ws)
    var first = batch if spread else 0
    while first < batch:  # driver-loop: over the launch ranges of one batch (one range unless the batch is huge)
        var count = min(span, batch - first)
        ctx.enqueue_function[opt_pdlp_open_kernel](
            c.raw(), aub.raw(), bub.raw(), aeq.raw(), beq.raw(), lb.raw(), ub.raw(), plan.raw(), _held(pfb).raw(), own.raw(),
            Int32(first), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        pdlp_advance_all(ctx, ws, n, m, mub, count)
        ctx.enqueue_function[opt_pdlp_close_kernel](
            c.raw(), aub.raw(), bub.raw(), aeq.raw(), beq.raw(), _held(dx).raw(), _held(dd).raw(), _held(dinfo).raw(),
            plan.raw(), own.raw(), Int32(first), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        first += count
    if not spread:
        ctx.synchronize()  # (the driver has waited)
    _land(ctx, dx, batch * n, a[7], x_stays)
    if m > 0 and not rows_stay:  # (rows that stay are words the entry packs into its fields and publishes there)
        _download(ctx, dd, 2 * batch * m, a[8])
    _download(ctx, dinfo, batch * LI_LEN, a[9])
    _ = dd^  # with m == 0 its last use is the launch: named past the drain
    _ = dc^
    _ = daub^
    _ = dbub^
    _ = daeq^
    _ = dbeq^
    _ = dlb^
    _ = dub^
    _ = ws^
    _ = pib^
    _ = pfb^
    _ = words^
    _ = floats^
