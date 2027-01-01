# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The geostat family on the device (lane nf-kriging, 2026-12-01): the requests of geostat/run.mojo, every item of
geostat/items.mojo one per device thread, the Cholesky factor and the triangular solves of the Gaussian-process
family (cholesky/checks/potrf.mojo `potrf_lower`, cholesky/checks/trsm.mojo `trsm_lower`), whose host spellings
(cholesky/host/chol_oracle.mojo) the host column calls, so both columns write the same words.

ONE UPLOAD PER INPUT, ONE DOWNLOAD PER RESULT. What runs on the host per call: the driver loop over target chunks
(each chunk's right-hand sides n x chunk stay under GEO_DEV_CELLS words). No host step between device steps (lane
cov-nf-d, 2026-12-01): the drift system (`k_drift`, one thread: an m x m Cholesky, m the drift terms), the
bounding box of `standard_bins`, the model evaluation, the variogram fit (`k_fit`, one thread: a sequential
Levenberg-Marquardt) and a kriging object's bins, experimental variogram and fit (`expfit_device`, no download
between) are kernels. No host loop over data points, pairs or targets.

Module state: this binding's DeviceContext slot (GEOSTAT_CTX_SLOT, one per tier; the session's context), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import answer_land, answer_words, device_view, lent_words
from core.device_plan import DevicePlan
from core.fold_x_device import fold_x_fill_at, fold_x_here, fold_x_store_at, fold_x_view
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.neural_context import process_ctx
from core.science_ctx_slots import GEOSTAT_CTX_SLOT
from core.session_queue import on_session_queue
from core.identity_trace import IdentityTrace
from cholesky.checks.potrf import (
    CHOL_ELEM_TPB, CHOL_NB_PINNED, CHOL_PANEL_TPB, add_jitter, chol_default_nb_hint, chol_nb_for,
    chol_workspace_floats, potrf_lower,
)
from cholesky.checks.trsm import trsm_lower
from gemm.launch_slices import SLICE_STEPS_INTEGER, launch_slice_cells
from geostat.items import (
    FP, IP, LP, VG_STATS, range_row_item, range_span_item, GEO_RANGE_BLOCK, vario_row_item, vario_fin_item, cov_cell_item,
    cross_cell_item, gram_item, drift_finish, resid_item, finish_item, local_item, local_words, GEO_BINS_CHUNK,
    bins_chunk_item, bins_finish_item, eval_item, pykrige_edges_item, compact_lags_item,
    centre_finish_item, aniso_item, aniso3_item, ANISO3_WORDS, drift_row_item, offset_item,
    models_of, MODELS_COVARIANCE, MODELS_MATERN, MODELS_PERIODIC, MODELS_UNBOUNDED, system_cell_item, system_rhs_item, system_solve_item, system_finish, local_general_words,
    local_general_item, GEO_SPHERE, any_sill, pinv_scale_item, pinv_cell_item, stat_factor_item,
    stat_merges, stat_border, stat_same_item, stat_cell_item, StatPlan, STAT_BLOCK, stat_wave_tiles, stat_wave_width,
    stat_tile_item, stat_sweep_item, stat_left_item, stat_parts, stat_part_item, stat_keep_item,
    stat_scale_item, stat_sum_item, stat_finish_item, drift_wells_item, drift_external_item,
)
from geostat.fit import GEO_W_GIVEN, fit_item, fit_words
from geostat.native_abi import (
    GEO_LENT_BINS, GEO_LENT_COUNTS, GEO_LENT_DIRS, GEO_LENT_EDGES, GEO_LENT_FIELD, GEO_LENT_GAMMA, GEO_LENT_POS,
)
from geostat.run import (
    WordReader, RangeRequest, VarioRequest, FactorRequest, PredictRequest, LocalRequest, BinsRequest, EvalRequest,
    FitRequest, ExpFitRequest, RUN_RANGE, RUN_VARIO, RUN_FACTOR, RUN_PREDICT, RUN_LOCAL, RUN_BINS, RUN_EVAL, RUN_FIT,
    RUN_EXPFIT, RUN_PREP, PrepRequest, prep_angle, fp, lp, RUN_SYSTEM, SystemRequest,
    RUN_PINV, RUN_STATS, RUN_DRIFT, PinvRequest, StatsRequest, DriftRequest, route_word,
)

#: threads per block of every launch
comptime GEO_TPB = 128

#: the largest right-hand-side block (n x chunk words) or local workspace (chunk x words) of one chunk: 2^25 words
comptime GEO_DEV_CELLS = 33554432

#: the turned cells of one launch of the statistics' elimination, at most 2^28 of about fourteen scalar operations: 4e9,
#: under the 6e9 a slice is known to hold on macOS, which ends a command buffer that holds the GPU for seconds
#: (gemm/launch_slices.mojo). Slices of one wave touch no common word, so no cell depends on where one ends
comptime GEO_TURN_CELLS = 268435456
#: and the cells between two waits, a launch counted for at least GEO_LAUNCH_CELLS (so at most 1024 of them are queued)
comptime GEO_WAIT_CELLS = 1073741824
comptime GEO_LAUNCH_CELLS = 1048576


def geo_ctx() raises -> DeviceContext:
    """The binding's process-lifetime context, on device 0 (the family's root, as x_neighbors' `xn_ctx`): the session's
    (core/session_queue.mojo)."""
    comptime assert on_session_queue(GEOSTAT_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    var plan = DevicePlan("", 1, 0, List[Int](), False)
    return process_ctx[GEOSTAT_CTX_SLOT](plan)


def k_pos_rows(src: FP, dst: FP, n_: Int64, d_: Int64):
    """Point t of (d, n) coordinates as row t of (n, d) ones: what geostat/door_run.mojo `geo_pos_rows` copies on the
    host."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(n_):
        for f in range(Int(d_)):
            dst.unsafe_store(t * Int(d_) + f, src.unsafe_load(f * Int(n_) + t))


def _points(ctx: DeviceContext, address: Int, n: Int, d: Int, lent: Bool) raises -> DeviceBuffer[DType.float32]:
    """The n x d points of a request on the device: the one upload, or, lent as (d, n) device words, one launch over
    them. One coordinate is read where it lies."""
    if not lent or n == 0:
        return _up(ctx, address, 0, n * d)
    var there = device_view[DType.float32](ctx, address, n * d)
    if d == 1:
        return there^
    var rows = ctx.enqueue_create_buffer[DType.float32](n * d)
    ctx.enqueue_function[k_pos_rows](there.unsafe_ptr(), rows.unsafe_ptr(), Int64(n), Int64(d),
                                     grid_dim=_grid(n), block_dim=GEO_TPB)
    _ = there^  # a view: its words are the caller's past the run
    return rows^


from core.launch_words import launch_tid as _tid


def _grid(count: Int) -> Int:
    return (count + GEO_TPB - 1) // GEO_TPB if count > 0 else 1


def _up(ctx: DeviceContext, addr: Int, offset: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """A buffer of max(count, 1) words of its own holding the `count` words at `addr` from word `offset` on: host words, or,
    below 0, a hand-off slot's (core/fold_x_word.mojo; one copy on the device)."""
    var buf = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
    if count > 0:
        fold_x_fill_at(ctx, buf, addr, offset, count)
    return buf^


def _in(ctx: DeviceContext, addr: Int, offset: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`_up` of words a request only reads: a slot's from its first word on are read where they lie."""
    if offset == 0 and count > 0 and fold_x_here(ctx, addr):
        return fold_x_view(addr, count)
    return _up(ctx, addr, offset, count)


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], addr: Int, offset: Int, count: Int) raises:
    """The whole of `buf` (exactly `count` words) to the words at `addr` from word `offset` on: host words, or, below 0, a
    hand-off slot's (which waits)."""
    if count <= 0:
        return
    if addr < 0:
        fold_x_store_at(ctx, addr, offset, buf, count)
        return
    ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=addr + offset * 4), src_buf=buf)


def k_first_part(status: IP, n_: Int64, blocks_: Int64, firsts: IP):
    """The first status that is not 0 of a block of GEO_RANGE_BLOCK, as its place and itself; place n without one."""
    var b = _tid()
    if b < Int(blocks_):
        var n = Int(n_)
        var place = n
        var said = Int32(0)
        for i in range(b * GEO_RANGE_BLOCK, min((b + 1) * GEO_RANGE_BLOCK, n)):
            if status.unsafe_load(i) != Int32(0):
                place = i
                said = status.unsafe_load(i)
                break
        firsts.unsafe_store(2 * b, Int32(place))
        firsts.unsafe_store(2 * b + 1, said)


def k_first_fin(firsts: IP, n_: Int64, blocks_: Int64, first: IP):
    """The first of the blocks' firsts (`k_first_part`)."""
    if _tid() == 0:
        first.unsafe_store(0, Int32(Int(n_)))
        first.unsafe_store(1, Int32(0))
        for b in range(Int(blocks_)):
            if firsts.unsafe_load(2 * b) < Int32(Int(n_)):
                first.unsafe_store(0, firsts.unsafe_load(2 * b))
                first.unsafe_store(1, firsts.unsafe_load(2 * b + 1))
                break


struct _FirstStatus(Movable):
    """The status words of one launch, a thread's each, read as the refusals read them (geostat/door_run.mojo): the first
    that is not 0 comes home with its place, two words for a word a point; the caller's zeros stand for the others."""
    var firsts: DeviceBuffer[DType.int32]
    var first: DeviceBuffer[DType.int32]
    var said: List[Int32]
    var n: Int

    def __init__(out self, ctx: DeviceContext, mut status: DeviceBuffer[DType.int32], n: Int) raises:
        var blocks = max((n + GEO_RANGE_BLOCK - 1) // GEO_RANGE_BLOCK, 1)
        self.n = n
        var firsts = ctx.enqueue_create_buffer[DType.int32](2 * blocks)
        var first = ctx.enqueue_create_buffer[DType.int32](2)
        var said = List[Int32](length=2, fill=Int32(0))
        var p_firsts = firsts.unsafe_ptr()
        ctx.enqueue_function[k_first_part](status.unsafe_ptr(), Int64(n), Int64(blocks), p_firsts, grid_dim=_grid(blocks),
                                           block_dim=GEO_TPB)
        ctx.enqueue_function[k_first_fin](p_firsts, Int64(n), Int64(blocks), first.unsafe_ptr(), grid_dim=1, block_dim=1)
        ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=Int(said.unsafe_ptr())), src_buf=first)
        self.firsts = firsts^
        self.first = first^
        self.said = said^  # (its words do not move)

    def land(self, addr: Int, offset: Int):
        """After the wait: that word into the caller's at `addr`, `offset` words on."""
        var at = Int(self.said[0])
        if at < self.n:
            IP(unsafe_from_address=addr).unsafe_store(offset + at, self.said[1])


def _down_l(ctx: DeviceContext, buf: DeviceBuffer[DType.int64], addr: Int, count: Int) raises:
    """The whole of `buf` (exactly `count` int64 words) to the host words at addr."""
    if count > 0:
        ctx.enqueue_copy(dst_ptr=LP(unsafe_from_address=addr), src_buf=buf)


# ================================================================ kernels (one item per thread)


def k_range_row_of[sphere: Bool](pos: FP, n_: Int64, d_: Int64, lo: FP, hi: FP):
    var t = _tid()
    if t < Int(n_):
        range_row_item[sphere](t, pos, Int(n_), Int(d_), lo, hi)


def k_range_part(lo: FP, hi: FP, n_: Int64, blocks_: Int64, plo: FP, phi: FP):
    var b = _tid()
    if b < Int(blocks_):
        range_span_item(lo, hi, b * GEO_RANGE_BLOCK, min((b + 1) * GEO_RANGE_BLOCK, Int(n_)), plo.unsafe_offset(b), phi.unsafe_offset(b))


def k_range_fin(plo: FP, phi: FP, blocks_: Int64, out2: FP):
    if _tid() == 0:
        range_span_item(plo, phi, 0, Int(blocks_), out2, out2.unsafe_offset(1))


def k_vario_row_of[sphere: Bool](
        pos: FP, z: FP, n_: Int64, d_: Int64, edges: FP, nb_: Int64, dirs: FP, groups_: Int64,
        iso_: Int64, cos_tol: Float32, bw2: Float32, use_bw_: Int64, cressie_: Int64, rows: FP, leaf: FP,
        counts: IP):
    var t = _tid()
    if t < Int(n_):
        vario_row_item[sphere](t, pos, z, Int(n_), Int(d_), edges, Int(nb_), dirs, Int(groups_), Int(iso_), cos_tol, bw2,
                       Int(use_bw_), Int(cressie_), rows, leaf, counts)


def k_vario_fin(n_: Int64, nb_: Int64, groups_: Int64, cressie_: Int64, rows: FP, counts: IP, gamma: FP,
                mean_h: FP, n_pairs: LP):
    var t = _tid()
    if t < Int(groups_) * Int(nb_):
        vario_fin_item(t, Int(n_), Int(nb_), Int(groups_), Int(cressie_), rows, counts, gamma, mean_h, n_pairs)


# the kernels a model reaches take its sort at compile time (geostat/items.mojo `models_of`, asked once in
# `run_device`): no thread tests it
def k_cov_of[unbounded: Bool, models: Int](
    pos: FP, n_: Int64, d_: Int64, kind_: Int64, nu_: Int64, psill: Float32, rng: Float32, nugget: Float32, dst: FP):
    var t = _tid()
    var n = Int(n_)
    if t < n * n:
        cov_cell_item[unbounded, models](t, pos, n, Int(d_), Int(kind_), Int(nu_), psill, rng, nugget, dst)


def k_cross_of[unbounded: Bool, models: Int](
    pos: FP, tg: FP, n_: Int64, nt_: Int64, d_: Int64, exact_: Int64, kind_: Int64, nu_: Int64,
    psill: Float32, rng: Float32, nugget: Float32, dst: FP):
    var t = _tid()
    if t < Int(n_) * Int(nt_):
        cross_cell_item[unbounded, models](t, pos, tg, Int(n_), Int(nt_), Int(d_), Int(exact_), Int(kind_), Int(nu_), psill, rng,
                        nugget, dst)


def k_gram(b: FP, n_: Int64, w_: Int64, dst: FP):
    var t = _tid()
    var w = Int(w_)
    if t < w * w:
        gram_item(t, b, 0, w, Int(n_), w, dst, 0)


def k_resid(b: FP, n_: Int64, m_: Int64, beta: FP):
    var t = _tid()
    if t < Int(n_):
        resid_item(t, b, 0, Int(m_) + 1, Int(m_), beta, 0)


def k_finish_of[unbounded: Bool](
    v: FP, n_: Int64, tc_: Int64, gr: FP, m_: Int64, beta: FP, la: FP, f0: FP, pos: FP, tg: FP, d_: Int64,
    kind_: Int64, nu_: Int64, psill: Float32, rng: Float32, nugget: Float32, offset: Float32, scratch: FP,
    mean: FP, var_: FP):
    var t = _tid()
    if t < Int(tc_):
        finish_item[unbounded](t, v, Int(n_), Int(tc_), gr, Int(m_), beta, la, f0, pos, tg, Int(d_), Int(kind_), Int(nu_), psill,
                    rng, nugget, offset, scratch, mean, var_)


def k_local_of[GENERAL: Bool, SORT: Bool, models: Int](
    tg: FP, f0: FP, pos: FP, zr: FP, fm: FP, n_: Int64, d_: Int64, m_: Int64, kind_: Int64, nu_: Int64,
    psill: Float32, rng: Float32, nugget: Float32, exact_: Int64, offset: Float32, k_: Int64, tc_: Int64,
    dist: FP, idx: IP, ws: FP, mean: FP, var_: FP, status: IP, flags_: Int64):
    var t = _tid()
    if t < Int(tc_):
        comptime if GENERAL:
            local_general_item[SORT](t, tg, f0, pos, zr, fm, Int(n_), Int(d_), Int(m_), Int(kind_), Int(nu_), psill, rng,
                                     nugget, Int(exact_), offset, Int(k_), Int(tc_), dist, idx, ws, mean, var_, status,
                                     Int(flags_))
        else:
            local_item[SORT, models](t, tg, f0, pos, zr, fm, Int(n_), Int(d_), Int(m_), Int(kind_), Int(nu_), psill, rng, nugget,
                             Int(exact_), offset, Int(k_), Int(tc_), dist, idx, ws, mean, var_, status)


def k_drift(g: FP, m_: Int64, la: FP, beta: FP, info: LP):
    # one thread: the m x m drift system (drift_finish), m the drift terms (lane cov-nf-d)
    if _tid() == 0:
        info.unsafe_store(0, Int64(drift_finish(g, 0, Int(m_), la, 0, beta, 0)))


def k_bins_chunk(pos: FP, n_: Int64, d_: Int64, chunks_: Int64, lo: FP, hi: FP):
    var t = _tid()
    if t < Int(chunks_):
        bins_chunk_item(t, pos, Int(n_), Int(d_), lo, hi)


def k_bins_fin(lo: FP, hi: FP, chunks_: Int64, d_: Int64, nb_: Int64, max_dist: Float32, edges: FP):
    if _tid() == 0:
        bins_finish_item(lo, hi, Int(chunks_), Int(d_), Int(nb_), max_dist, edges)


def k_eval_of[models: Int](
    kind_: Int64, nu_: Int64, psill: Float32, rng: Float32, nugget: Float32, which_: Int64, count_: Int64,
    h: FP, dst: FP):
    var t = _tid()
    if t < Int(count_):
        eval_item[models](t, Int(kind_), Int(nu_), psill, rng, nugget, Int(which_), h, dst)


def k_fit_of[models: Int](
    kind_: Int64, nu_: Int64, nl_: Int64, lags: FP, sv: FP, w: FP, wmode_: Int64, loss_: Int64, ws: FP,
    theta: FP, stat: LP):
    # one thread: one fit (sequential Levenberg-Marquardt iterations)
    if _tid() == 0:
        fit_item[models](Int(kind_), Int(nu_), Int(nl_), lags, sv, w, Int(wmode_), Int(loss_), ws, theta, stat)


def k_pk_edges(range2: FP, nlags_: Int64, edges: FP):
    if _tid() == 0:
        pykrige_edges_item(range2, Int(nlags_), edges)


def k_compact(nlags_: Int64, counts: LP, mean_h: FP, gamma: FP, lags: FP, sv: FP, stat: LP):
    if _tid() == 0:
        compact_lags_item(Int(nlags_), counts, mean_h, gamma, lags, sv, stat)


def k_expfit_fit_of[models: Int](
    kind_: Int64, nu_: Int64, lags: FP, sv: FP, wmode_: Int64, loss_: Int64, ws: FP, theta: FP, stat: LP):
    # one thread: the fit of the lags k_compact left (their number in stat[3], read here on the device)
    if _tid() == 0:
        fit_item[models](Int(kind_), Int(nu_), Int(stat.unsafe_load(3)), lags, sv, lags, Int(wmode_), Int(loss_), ws, theta,
                 stat)


# ================================================================ the requests on the device


def range_device(q: RangeRequest) raises:
    comptime k_range_row = k_range_row_of[False]
    var ctx = geo_ctx()
    var n = q.n
    var dpos = _in(ctx, q.pos, 0, n * q.d)
    var dlo = ctx.enqueue_create_buffer[DType.float32](n)
    var dhi = ctx.enqueue_create_buffer[DType.float32](n)
    var dout = ctx.enqueue_create_buffer[DType.float32](2)
    ctx.enqueue_function[k_range_row](dpos.unsafe_ptr(), Int64(n), Int64(q.d), dlo.unsafe_ptr(), dhi.unsafe_ptr(),
                                      grid_dim=_grid(n), block_dim=GEO_TPB)
    var nb = max((n + GEO_RANGE_BLOCK - 1) // GEO_RANGE_BLOCK, 1)
    var dplo = ctx.enqueue_create_buffer[DType.float32](nb)
    var dphi = ctx.enqueue_create_buffer[DType.float32](nb)
    ctx.enqueue_function[k_range_part](dlo.unsafe_ptr(), dhi.unsafe_ptr(), Int64(n), Int64(nb), dplo.unsafe_ptr(),
                                       dphi.unsafe_ptr(), grid_dim=_grid(nb), block_dim=GEO_TPB)
    ctx.enqueue_function[k_range_fin](dplo.unsafe_ptr(), dphi.unsafe_ptr(), Int64(nb), dout.unsafe_ptr(),
                                      grid_dim=1, block_dim=1)
    _down(ctx, dout, q.dst, 0, 2)
    ctx.synchronize()
    _ = dpos^
    _ = dlo^
    _ = dhi^
    _ = dplo^
    _ = dphi^
    _ = dout^


def vario_device(q: VarioRequest, lent: Int) raises:
    """The empirical variogram; `lent` (GEO_LENT_*, 0: every address is a host one) as the module's lent word."""
    comptime k_vario_row = k_vario_row_of[False]
    var ctx = geo_ctx()
    var n = q.n
    var cells = q.groups * q.nb
    var s_cells = cells * VG_STATS
    var gamma_there = (lent & GEO_LENT_GAMMA) != 0
    var counts_there = (lent & GEO_LENT_COUNTS) != 0
    var dpos = _points(ctx, q.pos, n, q.d, (lent & GEO_LENT_POS) != 0)
    var dz = lent_words[DType.float32](ctx, q.z, n, (lent & GEO_LENT_FIELD) != 0)
    var dedges = lent_words[DType.float32](ctx, q.edges, q.nb + 1, (lent & GEO_LENT_BINS) != 0)
    var ddirs = lent_words[DType.float32](ctx, q.dirs, q.groups * q.d, (lent & GEO_LENT_DIRS) != 0)
    var drows = ctx.enqueue_create_buffer[DType.float32](n * s_cells)
    var dleaf = ctx.enqueue_create_buffer[DType.float32](n * s_cells)
    var dcounts = ctx.enqueue_create_buffer[DType.int32](n * cells)
    var dgamma = answer_words[DType.float32](ctx, q.gamma, cells, gamma_there)
    var dmean = ctx.enqueue_create_buffer[DType.float32](cells)
    var dnp = answer_words[DType.int64](ctx, q.n_pairs, cells, counts_there)
    ctx.enqueue_function[k_vario_row](
        dpos.unsafe_ptr(), dz.unsafe_ptr(), Int64(n), Int64(q.d), dedges.unsafe_ptr(), Int64(q.nb),
        ddirs.unsafe_ptr(), Int64(q.groups), Int64(q.iso), q.cos_tol, q.bw2, Int64(q.use_bw), Int64(q.cressie),
        drows.unsafe_ptr(), dleaf.unsafe_ptr(), dcounts.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=GEO_TPB,
    )
    ctx.enqueue_function[k_vario_fin](
        Int64(n), Int64(q.nb), Int64(q.groups), Int64(q.cressie), drows.unsafe_ptr(), dcounts.unsafe_ptr(),
        dgamma.unsafe_ptr(), dmean.unsafe_ptr(), dnp.unsafe_ptr(),
        grid_dim=_grid(cells), block_dim=GEO_TPB,
    )
    answer_land(ctx, dgamma, q.gamma, cells, gamma_there, MEMBER_F32)
    if q.mean_h != 0:  # (lane w923: the function entry reads no mean distance and names none)
        _down(ctx, dmean, q.mean_h, 0, cells)
    if q.n_pairs != 0:
        answer_land(ctx, dnp, q.n_pairs, cells, counts_there, MEMBER_I64)
    ctx.synchronize()
    _ = dpos^
    _ = dz^
    _ = dedges^
    _ = ddirs^
    _ = drows^
    _ = dleaf^
    _ = dcounts^
    _ = dgamma^
    _ = dmean^
    _ = dnp^


def factor_device[unbounded: Bool, models: Int = MODELS_COVARIANCE](q: FactorRequest) raises:
    comptime k_cov = k_cov_of[unbounded, models]
    var ctx = geo_ctx()
    var n = q.n
    var m = q.m
    var w = m + 1
    var info_p = lp(q.info)
    var dpos = _in(ctx, q.pos, 0, n * q.d)
    var dk = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.enqueue_function[k_cov](
        dpos.unsafe_ptr(), Int64(n), Int64(q.d), Int64(q.model.kind), Int64(q.model.nu), q.model.psill,
        q.model.rng, q.model.nugget, dk.unsafe_ptr(), grid_dim=_grid(n * n), block_dim=GEO_TPB,
    )
    var nb_pin = chol_nb_for(n, CHOL_NB_PINNED)
    var ws = ctx.enqueue_create_buffer[DType.float32](chol_workspace_floats(n, nb_pin))
    ctx.synchronize()
    var trace = IdentityTrace()
    # the Gaussian-process family's device factor: the jitter step at +0 (its flush is part of the profile, the
    # host spelling applies the same step), then the pinned panels; info is read back
    add_jitter(ctx, dk, n, Float32(0.0), CHOL_ELEM_TPB)
    var run = potrf_lower(ctx, dk, ws, n, trace, chol_default_nb_hint(), CHOL_PANEL_TPB, CHOL_ELEM_TPB)
    _ = ws^
    if run.info != 0:
        info_p.unsafe_store(0, Int64(run.info))
        _ = dk^
        _ = dpos^
        return
    var db = _up(ctx, q.gr, 0, n * w)
    trsm_lower(ctx, dk, db, n, w, trace)
    var dg = ctx.enqueue_create_buffer[DType.float32](w * w)
    ctx.enqueue_function[k_gram](db.unsafe_ptr(), Int64(n), Int64(w), dg.unsafe_ptr(),
                                 grid_dim=_grid(w * w), block_dim=GEO_TPB)
    # the drift system (m x m) on the device, one thread (lane cov-nf-d; was a host finish between the launches):
    # beta stays on the device for the residual; a failed drift factor is reported and its outputs not used
    var dla = ctx.enqueue_create_buffer[DType.float32](m * m if m > 0 else 1)
    var dbeta = ctx.enqueue_create_buffer[DType.float32](m if m > 0 else 1)
    var dinfo = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_function[k_drift](dg.unsafe_ptr(), Int64(m), dla.unsafe_ptr(), dbeta.unsafe_ptr(), dinfo.unsafe_ptr(),
                                  grid_dim=1, block_dim=1)
    ctx.enqueue_function[k_resid](db.unsafe_ptr(), Int64(n), Int64(m), dbeta.unsafe_ptr(),
                                  grid_dim=_grid(n), block_dim=GEO_TPB)
    var dword = List[Int64](length=1, fill=Int64(0))
    _down_l(ctx, dinfo, Int(dword.unsafe_ptr()), 1)
    _down(ctx, db, q.gr, 0, n * w)
    _down(ctx, dk, q.l, 0, n * n)
    if m > 0:
        _down(ctx, dla, q.la, 0, m * m)
        _down(ctx, dbeta, q.beta, 0, m)
    ctx.synchronize()
    if dword[0] != Int64(0):
        info_p.unsafe_store(0, -dword[0])
    else:
        info_p.unsafe_store(0, Int64(0))
    _ = dpos^
    _ = dk^
    _ = db^
    _ = dg^
    _ = dla^
    _ = dbeta^
    _ = dinfo^
    _ = len(dword)


def k_system_of[ANY: Bool](
        pos: FP, fm: FP, n_: Int64, d_: Int64, m_: Int64, kind_: Int64, nu_: Int64, psill: Float32,
        rng: Float32, nugget: Float32, dst: FP, ident: FP, flags_: Int64):
    var t = _tid()
    var w = Int(n_) + Int(m_)
    if t < w * w:
        system_cell_item[ANY](t, pos, fm, Int(n_), Int(d_), Int(m_), Int(kind_), Int(nu_), psill, rng, nugget, dst,
                              ident, Int(flags_))


def k_system_rhs_of[ANY: Bool](
        pos: FP, tg: FP, f0: FP, n_: Int64, nt_: Int64, d_: Int64, m_: Int64, exact_: Int64, kind_: Int64,
        nu_: Int64, psill: Float32, rng: Float32, nugget: Float32, dst: FP, flags_: Int64):
    var t = _tid()
    if t < (Int(n_) + Int(m_)) * Int(nt_):
        system_rhs_item[ANY](t, pos, tg, f0, Int(n_), Int(nt_), Int(d_), Int(m_), Int(exact_), Int(kind_), Int(nu_),
                             psill, rng, nugget, dst, Int(flags_))


def k_pinv_scale(vals: FP, vecs: FP, w_: Int64, dst: FP):
    var t = _tid()
    if t < Int(w_) * Int(w_):
        pinv_scale_item(t, vals, vecs, Int(w_), dst)


def k_pinv_cell(from_: Int64, scaled: FP, vecs: FP, w_: Int64, dst: FP):
    var t = Int(from_) + _tid()
    if t < Int(w_) * Int(w_):
        pinv_cell_item(t, scaled, vecs, Int(w_), dst)


# THE STATISTICS' KERNELS share two blocks of words: `v`, the floats, laid out by geostat/items.mojo `StatPlan`, and
# `ints`, each point's first equal point and then its status. The three that read the request's arrays have a launch of
# their own; the others are the stages of one kernel form, a kernel each, launched by `_stat_launch`.


def k_stat_factor(l: FP, n_: Int64, gr: FP, m_: Int64, beta: FP, pos: FP, z: FP, d_: Int64, v: FP, ints: IP):
    var t = _tid()
    var n = Int(n_)
    if t < n:
        var s = StatPlan(n, Int(m_))
        stat_factor_item(t, l, n, gr, Int(m_), beta, pos, z, Int(d_), v.unsafe_offset(s.delta), v.unsafe_offset(s.sigma))
        ints.unsafe_store(n + t, Int32(0))


def k_stat_same(n_: Int64, m_: Int64, pos: FP, z: FP, d_: Int64, flags_: Int64, v: FP, ints: IP):
    var i = _tid()
    if i < Int(n_):
        var s = StatPlan(Int(n_), Int(m_))
        stat_same_item(i, Int(m_), pos, z, Int(d_), Int(flags_), ints, v.unsafe_offset(s.step), v.unsafe_offset(s.turned))


def k_stat_cell(pos: FP, z: FP, n_: Int64, d_: Int64, m_: Int64, kind_: Int64, nu_: Int64, psill: Float32,
                rng: Float32, nugget: Float32, border: Float32, merge_: Int64, flags_: Int64, v: FP, ints: IP):
    var t = _tid()
    var s = StatPlan(Int(n_), Int(m_))
    if t < s.w * s.ld:
        stat_cell_item(t, pos, z, Int(n_), Int(d_), Int(m_), Int(kind_), Int(nu_), psill, rng, nugget, border,
                       merge_ != Int64(0), ints, v.unsafe_offset(s.step), v.unsafe_offset(s.a), Int(flags_))


comptime ST_TILE = 0  # a tile a thread: its rotations
comptime ST_SWEEP = 1  # a column of a tile's rows a thread
comptime ST_LEFT = 2  # a point a thread, from its row
comptime ST_SCALE = 3
comptime ST_PART = 4
comptime ST_SUM = 5
comptime ST_FINISH = 6
comptime ST_KEEP = 7


def k_stat_of[STAGE: Int](v: FP, ints: IP, n_: Int64, m_: Int64, merge_: Int64, flags_: Int64, nugget: Float32,
                          wave_: Int64, from_: Int64, count_: Int64):
    """Items from_ .. from_ + count_ - 1 of a stage; wave_ and from_ are 0 where a stage has none."""
    var t = _tid()
    if t >= Int(count_):
        return
    var n = Int(n_)
    var s = StatPlan(n, Int(m_))
    comptime if STAGE == ST_TILE:
        stat_tile_item(t, Int(wave_), s, merge_ != Int64(0), ints, v)
    elif STAGE == ST_SWEEP:
        stat_sweep_item(Int(from_) + t, Int(wave_), s, v)
    elif STAGE == ST_LEFT:
        stat_left_item(t, Int(m_), merge_ != Int64(0), nugget, ints, v.unsafe_offset(s.turned), v.unsafe_offset(s.diag),
                       v.unsafe_offset(s.last), v.unsafe_offset(s.delta), v.unsafe_offset(s.sigma), ints.unsafe_offset(n),
                       Int(flags_))
    elif STAGE == ST_SCALE:
        stat_scale_item(t, v.unsafe_offset(s.delta), v.unsafe_offset(s.sigma), v.unsafe_offset(s.eps),
                        v.unsafe_offset(s.sq), v.unsafe_offset(s.logs), v.unsafe_offset(s.kept))
    elif STAGE == ST_PART:
        stat_part_item(t, v.unsafe_offset(s.eps), v.unsafe_offset(s.sq), v.unsafe_offset(s.logs), v.unsafe_offset(s.kept),
                       n, v.unsafe_offset(s.parts))
    elif STAGE == ST_SUM:
        stat_sum_item(t, v.unsafe_offset(s.parts), n, v.unsafe_offset(s.sums))
    elif STAGE == ST_FINISH:
        stat_finish_item(v.unsafe_offset(s.sums), v.unsafe_offset(s.q))
    else:
        comptime assert STAGE == ST_KEEP, "a stage of the kriging statistics"
        stat_keep_item(t, n, v.unsafe_offset(s.parts), v.unsafe_offset(s.kept), v.unsafe_offset(s.delta),
                       v.unsafe_offset(s.sigma), v.unsafe_offset(s.eps), v.unsafe_offset(s.k_delta),
                       v.unsafe_offset(s.k_sigma), v.unsafe_offset(s.k_eps))


@always_inline
def _stat_launch[STAGE: Int](ctx: DeviceContext, mut work: DeviceBuffer[DType.float32],
                             mut ints: DeviceBuffer[DType.int32], q: StatsRequest, merge: Int64, count: Int,
                             wave: Int = 0, first: Int = 0) raises:
    """The one launch of a stage: items first .. first + count - 1, one a thread. The caller holds both buffers past its
    wait."""
    comptime kernel = k_stat_of[STAGE]
    ctx.enqueue_function[kernel](work.unsafe_ptr(), ints.unsafe_ptr(), Int64(q.n), Int64(q.m), merge, Int64(q.route),
                                 q.model.nugget, Int64(wave), Int64(first), Int64(count), grid_dim=_grid(count),
                                 block_dim=GEO_TPB)


def k_drift_extra(pos: FP, raw: FP, n_: Int64, m_: Int64, at_: Int64, wells: FP, n_wells_: Int64, gx: FP, nx_: Int64,
                  gy: FP, ny_: Int64, gz: FP, fm: FP, out_of: IP):
    var t = _tid()
    if t < Int(n_):
        drift_wells_item(t, pos, Int(m_), Int(at_), wells, Int(n_wells_), fm)
        out_of.unsafe_store(t, Int32(0))
        if nx_ > Int64(0):
            drift_external_item(t, raw, Int(m_), Int(at_) + Int(n_wells_), gx, Int(nx_), gy, Int(ny_), gz, fm, out_of)


def k_system_solve(from_: Int64, ainv: FP, b: FP, w_: Int64, nt_: Int64, dst: FP):
    var t = Int(from_) + _tid()
    if t < Int(w_) * Int(nt_):
        system_solve_item(t, ainv, b, Int(w_), Int(nt_), dst)


def k_system_finish(x: FP, b: FP, z: FP, n_: Int64, w_: Int64, nt_: Int64, sill: Float32, offset: Float32, mean: FP,
                    var_: FP):
    var t = _tid()
    if t < Int(nt_):
        system_finish(x, t, b, t, Int(nt_), z, 0, Int(n_), Int(w_), sill, offset, mean, var_, t)


def pinv_device(q: PinvRequest) raises:
    """`pinv_host` on the device: the scaled eigenvectors, then a cell a thread."""
    var ctx = geo_ctx()
    var cells = q.w * q.w
    var dw = _in(ctx, q.vals, 0, q.w)
    var dv = _in(ctx, q.vecs, 0, cells)
    var ds = ctx.enqueue_create_buffer[DType.float32](cells)
    var dd = ctx.enqueue_create_buffer[DType.float32](cells)
    var p_v = dv.unsafe_ptr()
    var p_s = ds.unsafe_ptr()
    ctx.enqueue_function[k_pinv_scale](dw.unsafe_ptr(), p_v, Int64(q.w), p_s, grid_dim=_grid(cells), block_dim=GEO_TPB)
    # w^2 cells of w steps: the Apple column takes them in slices with a wait between (gemm/launch_slices.mojo)
    var most = launch_slice_cells(cells, q.w, SLICE_STEPS_INTEGER, GEO_TPB)
    var at = 0
    while at < cells:  # driver-loop: over the slices of the product
        if at > 0:
            ctx.synchronize()
        ctx.enqueue_function[k_pinv_cell](Int64(at), p_s, p_v, Int64(q.w), dd.unsafe_ptr(),
                                          grid_dim=_grid(min(most, cells - at)), block_dim=GEO_TPB)
        at += most
    _down(ctx, dd, q.dst, 0, cells)
    ctx.synchronize()
    _ = dw^
    _ = dv^
    _ = ds^
    _ = dd^


def stats_device(q: StatsRequest) raises:
    """`stats_host` on the device: a point a thread from the factor, or the general route's one elimination
    (geostat/items.mojo, its waves: a launch for the tiles' rotations, one for the columns they turn); then the four sums,
    PyKrige's three statistics and the kept points closed up."""
    var ctx = geo_ctx()
    var n = q.n
    var m = q.m
    var s = StatPlan(n, m)
    var merge = Int64(1 if stat_merges(q.route, q.model.nugget) else 0)
    var dpos = _in(ctx, q.pos, 0, n * q.d)
    var dz = _in(ctx, q.z, 0, n)
    var work = ctx.enqueue_create_buffer[DType.float32](s.short if q.route == 0 else s.words)
    var ints = ctx.enqueue_create_buffer[DType.int32](2 * n)
    var p_pos = dpos.unsafe_ptr()
    var p_z = dz.unsafe_ptr()
    var p_v = work.unsafe_ptr()
    var p_ints = ints.unsafe_ptr()
    if q.route == 0:
        var dl = _in(ctx, q.l, 0, n * n)
        var dgr = _in(ctx, q.gr, 0, n * (m + 1))
        var dbeta = _in(ctx, q.beta, 0, m)
        ctx.enqueue_function[k_stat_factor](
            dl.unsafe_ptr(), Int64(n), dgr.unsafe_ptr(), Int64(m), dbeta.unsafe_ptr(), p_pos, p_z, Int64(q.d), p_v, p_ints,
            grid_dim=_grid(n), block_dim=GEO_TPB,
        )
        ctx.synchronize()
        _ = dl^
        _ = dgr^
        _ = dbeta^
    else:
        var border = stat_border(q.model.kind, q.model.nu, q.model.psill, q.model.nugget)
        ctx.enqueue_function[k_stat_same](
            Int64(n), Int64(m), p_pos, p_z, Int64(q.d), Int64(q.route), p_v, p_ints, grid_dim=_grid(n), block_dim=GEO_TPB,
        )
        ctx.enqueue_function[k_stat_cell](
            p_pos, p_z, Int64(n), Int64(q.d), Int64(m), Int64(q.model.kind), Int64(q.model.nu), q.model.psill, q.model.rng,
            q.model.nugget, border, merge, Int64(q.route), p_v, p_ints, grid_dim=_grid(s.w * s.ld), block_dim=GEO_TPB,
        )
        var most = GEO_TURN_CELLS // (STAT_BLOCK * STAT_BLOCK)  # columns of one launch
        var queued = 0
        for wave in range(2 * s.blocks - 1):  # driver-loop: over the waves of the elimination
            var tiles = stat_wave_tiles(wave, s.blocks)
            _stat_launch[ST_TILE](ctx, work, ints, q, merge, tiles, wave)
            var columns = tiles * max(stat_wave_width(wave, s), 0)
            var at = 0
            while at < columns:  # driver-loop: over the slices of a wave
                var count = min(most, columns - at)
                _stat_launch[ST_SWEEP](ctx, work, ints, q, merge, count, wave, at)
                at += count
                queued += max(count * STAT_BLOCK * STAT_BLOCK, GEO_LAUNCH_CELLS)
                if queued >= GEO_WAIT_CELLS:
                    ctx.synchronize()
                    queued = 0
        _stat_launch[ST_LEFT](ctx, work, ints, q, merge, n)
    _stat_launch[ST_SCALE](ctx, work, ints, q, merge, n)
    _stat_launch[ST_PART](ctx, work, ints, q, merge, 4 * stat_parts(n))
    _stat_launch[ST_SUM](ctx, work, ints, q, merge, 4)
    _stat_launch[ST_FINISH](ctx, work, ints, q, merge, 1)
    _stat_launch[ST_KEEP](ctx, work, ints, q, merge, n)
    var kept_delta = work.create_sub_buffer[DType.float32](s.k_delta, n)
    var kept_sigma = work.create_sub_buffer[DType.float32](s.k_sigma, n)
    var kept_eps = work.create_sub_buffer[DType.float32](s.k_eps, n)
    var three = work.create_sub_buffer[DType.float32](s.q, 4)  # Q1, Q2, cR; and N
    var status = ints.create_sub_buffer[DType.int32](n, n)
    _down(ctx, kept_delta, q.delta, 0, n)
    _down(ctx, kept_sigma, q.sigma, 0, n)
    _down(ctx, kept_eps, q.epsilon, 0, n)
    _down(ctx, three, q.q, 0, 4)
    var first = _FirstStatus(ctx, status, n)
    ctx.synchronize()
    first.land(q.status, 0)
    _ = first^
    _ = kept_delta^
    _ = kept_sigma^
    _ = kept_eps^
    _ = three^
    _ = status^
    _ = dpos^
    _ = dz^
    _ = work^
    _ = ints^


def drift_device(q: DriftRequest) raises:
    """`drift_host` on the device: a drift row a thread."""
    var ctx = geo_ctx()
    var dpos = _in(ctx, q.pos, 0, q.n * 2)
    var draw = _in(ctx, q.raw, 0, q.n * 2)
    var dwells = _up(ctx, q.wells, 0, q.n_wells * 3)
    var dgx = _up(ctx, q.gx, 0, q.nx)
    var dgy = _up(ctx, q.gy, 0, q.ny)
    var dgz = _up(ctx, q.gz, 0, q.nx * q.ny)
    var dfm = _up(ctx, q.fm, 0, q.n * q.m)
    var dout = ctx.enqueue_create_buffer[DType.int32](q.n)
    ctx.enqueue_function[k_drift_extra](
        dpos.unsafe_ptr(), draw.unsafe_ptr(), Int64(q.n), Int64(q.m), Int64(q.at), dwells.unsafe_ptr(),
        Int64(q.n_wells), dgx.unsafe_ptr(), Int64(q.nx), dgy.unsafe_ptr(), Int64(q.ny), dgz.unsafe_ptr(),
        dfm.unsafe_ptr(), dout.unsafe_ptr(), grid_dim=_grid(q.n), block_dim=GEO_TPB,
    )
    _down(ctx, dfm, q.fm, 0, q.n * q.m)
    var first = _FirstStatus(ctx, dout, q.n)
    ctx.synchronize()
    first.land(q.outside, 0)
    _ = first^
    _ = dpos^
    _ = draw^
    _ = dwells^
    _ = dgx^
    _ = dgy^
    _ = dgz^
    _ = dfm^
    _ = dout^


def system_device[ANY: Bool = False](q: SystemRequest, flags: Int = 0) raises:
    comptime k_system = k_system_of[ANY]
    var ctx = geo_ctx()
    var w = q.n + q.m
    var dpos = _in(ctx, q.pos, 0, q.n * q.d)
    var dfm = _in(ctx, q.fm, 0, q.n * q.m)
    var da = ctx.enqueue_create_buffer[DType.float32](w * w)
    var de = ctx.enqueue_create_buffer[DType.float32](w * w)
    ctx.enqueue_function[k_system](
        dpos.unsafe_ptr(), dfm.unsafe_ptr(), Int64(q.n), Int64(q.d), Int64(q.m), Int64(q.model.kind),
        Int64(q.model.nu), q.model.psill, q.model.rng, q.model.nugget, da.unsafe_ptr(), de.unsafe_ptr(),
        Int64(flags), grid_dim=_grid(w * w), block_dim=GEO_TPB,
    )
    _down(ctx, da, q.a, 0, w * w)
    _down(ctx, de, q.ident, 0, w * w)
    ctx.synchronize()
    _ = dpos^
    _ = dfm^
    _ = da^
    _ = de^


def predict_general_device[ANY: Bool = False](q: PredictRequest, flags: Int = 0) raises:
    """`predict_device` for an indefinite model or on the general route: the right-hand sides, their products with the
    kept inverse (one cell per thread) and the sums, in the same target chunks."""
    comptime k_system_rhs = k_system_rhs_of[ANY]
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var m = q.m
    var w = n + m
    var nt = q.nt
    var sill = any_sill[ANY](q.model.kind, q.model.psill, q.model.nugget)
    var dpos = _in(ctx, q.pos, 0, n * d)
    var dinv = _in(ctx, q.l, 0, w * w)
    var dz = _in(ctx, q.gr, 0, n)
    var chunk = GEO_DEV_CELLS // w
    if chunk < 1:
        chunk = 1
    if chunk > nt:
        chunk = nt
    var t0 = 0
    while t0 < nt:  # driver-loop: over target chunks
        var tc = min(chunk, nt - t0)
        var dtg = _up(ctx, q.tg, t0 * d, tc * d)
        var df0 = _up(ctx, q.f0, t0 * m, tc * m)
        var db = ctx.enqueue_create_buffer[DType.float32](w * tc)
        var dx = ctx.enqueue_create_buffer[DType.float32](w * tc)
        var dmean = ctx.enqueue_create_buffer[DType.float32](tc)
        var dvar = ctx.enqueue_create_buffer[DType.float32](tc)
        var p_b = db.unsafe_ptr()
        var p_x = dx.unsafe_ptr()
        ctx.enqueue_function[k_system_rhs](
            dpos.unsafe_ptr(), dtg.unsafe_ptr(), df0.unsafe_ptr(), Int64(n), Int64(tc), Int64(d), Int64(m),
            Int64(q.exact), Int64(q.model.kind), Int64(q.model.nu), q.model.psill, q.model.rng, q.model.nugget,
            p_b, Int64(flags), grid_dim=_grid(w * tc), block_dim=GEO_TPB,
        )
        # w x tc cells of w steps: in slices on the Apple column, as `pinv_device`'s product
        var most = launch_slice_cells(w * tc, w, SLICE_STEPS_INTEGER, GEO_TPB)
        var at = 0
        while at < w * tc:  # driver-loop: over the slices of the product
            if at > 0:
                ctx.synchronize()
            ctx.enqueue_function[k_system_solve](
                Int64(at), dinv.unsafe_ptr(), p_b, Int64(w), Int64(tc), p_x,
                grid_dim=_grid(min(most, w * tc - at)), block_dim=GEO_TPB,
            )
            at += most
        ctx.enqueue_function[k_system_finish](
            p_x, p_b, dz.unsafe_ptr(), Int64(n), Int64(w), Int64(tc), sill, q.offset,
            dmean.unsafe_ptr(), dvar.unsafe_ptr(), grid_dim=_grid(tc), block_dim=GEO_TPB,
        )
        _down(ctx, dmean, q.mean, t0, tc)
        _down(ctx, dvar, q.var_, t0, tc)
        ctx.synchronize()
        _ = dtg^
        _ = df0^
        _ = db^
        _ = dx^
        _ = dmean^
        _ = dvar^
        t0 += tc
    _ = dpos^
    _ = dinv^
    _ = dz^


def predict_device[unbounded: Bool, models: Int = MODELS_COVARIANCE](q: PredictRequest) raises:
    comptime k_cross = k_cross_of[unbounded, models]
    comptime k_finish = k_finish_of[unbounded]
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var m = q.m
    var nt = q.nt
    var dpos = _in(ctx, q.pos, 0, n * d)
    var dl = _in(ctx, q.l, 0, n * n)
    var dgr = _in(ctx, q.gr, 0, n * (m + 1))
    var dbeta = _in(ctx, q.beta, 0, m)
    var dla = _in(ctx, q.la, 0, m * m)
    var chunk = GEO_DEV_CELLS // n
    if chunk < 1:
        chunk = 1
    if chunk > nt:
        chunk = nt
    var t0 = 0
    while t0 < nt:  # driver-loop: over target chunks
        var tc = min(chunk, nt - t0)
        var dtg = _up(ctx, q.tg, t0 * d, tc * d)
        var df0 = _up(ctx, q.f0, t0 * m, tc * m)
        var dx = ctx.enqueue_create_buffer[DType.float32](n * tc)
        var dscr = ctx.enqueue_create_buffer[DType.float32](tc * m if m > 0 else 1)
        var dmean = ctx.enqueue_create_buffer[DType.float32](tc)
        var dvar = ctx.enqueue_create_buffer[DType.float32](tc)
        ctx.enqueue_function[k_cross](
            dpos.unsafe_ptr(), dtg.unsafe_ptr(), Int64(n), Int64(tc), Int64(d), Int64(q.exact), Int64(q.model.kind),
            Int64(q.model.nu), q.model.psill, q.model.rng, q.model.nugget, dx.unsafe_ptr(),
            grid_dim=_grid(n * tc), block_dim=GEO_TPB,
        )
        var trace = IdentityTrace()
        trsm_lower(ctx, dl, dx, n, tc, trace)
        ctx.enqueue_function[k_finish](
            dx.unsafe_ptr(), Int64(n), Int64(tc), dgr.unsafe_ptr(), Int64(m), dbeta.unsafe_ptr(), dla.unsafe_ptr(),
            df0.unsafe_ptr(), dpos.unsafe_ptr(), dtg.unsafe_ptr(), Int64(d), Int64(q.model.kind), Int64(q.model.nu),
            q.model.psill, q.model.rng, q.model.nugget, q.offset, dscr.unsafe_ptr(), dmean.unsafe_ptr(),
            dvar.unsafe_ptr(),
            grid_dim=_grid(tc), block_dim=GEO_TPB,
        )
        _down(ctx, dmean, q.mean, t0, tc)
        _down(ctx, dvar, q.var_, t0, tc)
        ctx.synchronize()
        _ = dtg^
        _ = df0^
        _ = dx^
        _ = dscr^
        _ = dmean^
        _ = dvar^
        t0 += tc
    _ = dpos^
    _ = dl^
    _ = dgr^
    _ = dbeta^
    _ = dla^


def local_device[GENERAL: Bool, SORT: Bool, models: Int = MODELS_COVARIANCE](q: LocalRequest, flags: Int = 0) raises:
    """Local kriging, one target a thread: `local_item` (SORT its `unbounded`, `models` its covariances), or with GENERAL
    the bordered systems of `local_general_item` (SORT its ANY, `flags` the general route's)."""
    comptime k_local = k_local_of[GENERAL, SORT, models]
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var m = q.m
    var k = q.k
    var nt = q.nt
    var words = local_general_words(k, m) if GENERAL else local_words(k, m)
    var ids = 2 * k + m if GENERAL else k  # the neighbours, then the general system's pivots
    var dpos = _in(ctx, q.pos, 0, n * d)
    var dfm = _in(ctx, q.fm, 0, n * m)
    var dzr = _in(ctx, q.zr, 0, n)
    var chunk = GEO_DEV_CELLS // words
    if chunk < 1:
        chunk = 1
    if chunk > nt:
        chunk = nt
    var t0 = 0
    while t0 < nt:  # driver-loop: over target chunks
        var tc = min(chunk, nt - t0)
        var dtg = _up(ctx, q.tg, t0 * d, tc * d)
        var df0 = _up(ctx, q.f0, t0 * m, tc * m)
        var dws = ctx.enqueue_create_buffer[DType.float32](tc * words)
        var ddist = ctx.enqueue_create_buffer[DType.float32](tc * k)
        var didx = ctx.enqueue_create_buffer[DType.int32](tc * ids)
        var dmean = ctx.enqueue_create_buffer[DType.float32](tc)
        var dvar = ctx.enqueue_create_buffer[DType.float32](tc)
        var dst = ctx.enqueue_create_buffer[DType.int32](tc)
        ctx.enqueue_function[k_local](
            dtg.unsafe_ptr(), df0.unsafe_ptr(), dpos.unsafe_ptr(), dzr.unsafe_ptr(), dfm.unsafe_ptr(), Int64(n),
            Int64(d), Int64(m), Int64(q.model.kind), Int64(q.model.nu), q.model.psill, q.model.rng, q.model.nugget,
            Int64(q.exact), q.offset, Int64(k), Int64(tc), ddist.unsafe_ptr(), didx.unsafe_ptr(), dws.unsafe_ptr(),
            dmean.unsafe_ptr(), dvar.unsafe_ptr(), dst.unsafe_ptr(), Int64(flags),
            grid_dim=_grid(tc), block_dim=GEO_TPB,
        )
        _down(ctx, dmean, q.mean, t0, tc)
        _down(ctx, dvar, q.var_, t0, tc)
        var first = _FirstStatus(ctx, dst, tc)
        ctx.synchronize()
        first.land(q.status, t0)
        _ = first^
        _ = dtg^
        _ = df0^
        _ = dws^
        _ = ddist^
        _ = didx^
        _ = dmean^
        _ = dvar^
        _ = dst^
        t0 += tc
    _ = dpos^
    _ = dfm^
    _ = dzr^


def bins_device(q: BinsRequest, lent: Int) raises:
    """`standard_bins`; `lent` (GEO_LENT_*, 0: every address is a host one) as the module's lent word."""
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var there = (lent & GEO_LENT_EDGES) != 0
    var chunks = (n + GEO_BINS_CHUNK - 1) // GEO_BINS_CHUNK
    var dpos = _points(ctx, q.pos, n, d, (lent & GEO_LENT_POS) != 0)
    var dlo = ctx.enqueue_create_buffer[DType.float32](max(chunks * d, 1))
    var dhi = ctx.enqueue_create_buffer[DType.float32](max(chunks * d, 1))
    var dedges = answer_words[DType.float32](ctx, q.dst, q.nb + 1, there)
    if chunks > 0:
        ctx.enqueue_function[k_bins_chunk](dpos.unsafe_ptr(), Int64(n), Int64(d), Int64(chunks), dlo.unsafe_ptr(),
                                           dhi.unsafe_ptr(), grid_dim=_grid(chunks), block_dim=GEO_TPB)
    ctx.enqueue_function[k_bins_fin](dlo.unsafe_ptr(), dhi.unsafe_ptr(), Int64(chunks), Int64(d), Int64(q.nb),
                                     q.max_dist, dedges.unsafe_ptr(), grid_dim=1, block_dim=1)
    answer_land(ctx, dedges, q.dst, q.nb + 1, there, MEMBER_F32)
    ctx.synchronize()
    _ = dpos^
    _ = dlo^
    _ = dhi^
    _ = dedges^


def eval_device[models: Int](q: EvalRequest) raises:
    comptime k_eval = k_eval_of[models]
    var ctx = geo_ctx()
    var dh = _in(ctx, q.h, 0, q.count)
    var dd = ctx.enqueue_create_buffer[DType.float32](q.count if q.count > 0 else 1)
    if q.count > 0:
        ctx.enqueue_function[k_eval](
            Int64(q.model.kind), Int64(q.model.nu), q.model.psill, q.model.rng, q.model.nugget, Int64(q.which),
            Int64(q.count), dh.unsafe_ptr(), dd.unsafe_ptr(), grid_dim=_grid(q.count), block_dim=GEO_TPB,
        )
    _down(ctx, dd, q.dst, 0, q.count)
    ctx.synchronize()
    _ = dh^
    _ = dd^


def fit_device[models: Int](q: FitRequest) raises:
    comptime k_fit = k_fit_of[models]
    var ctx = geo_ctx()
    var nl = q.nl
    var dlags = _in(ctx, q.lags, 0, nl)
    var dsv = _in(ctx, q.sv, 0, nl)
    var dw = _in(ctx, q.w, 0, nl if q.wmode == GEO_W_GIVEN else 0)  # (read for a caller's weights alone)
    var dws = ctx.enqueue_create_buffer[DType.float32](fit_words(max(nl, 1)))
    var dtheta = ctx.enqueue_create_buffer[DType.float32](3)
    var dstat = ctx.enqueue_create_buffer[DType.int64](3)
    ctx.enqueue_function[k_fit](
        Int64(q.kind), Int64(q.nu), Int64(nl), dlags.unsafe_ptr(), dsv.unsafe_ptr(), dw.unsafe_ptr(), Int64(q.wmode),
        Int64(q.loss), dws.unsafe_ptr(), dtheta.unsafe_ptr(), dstat.unsafe_ptr(), grid_dim=1, block_dim=1,
    )
    _down(ctx, dtheta, q.theta, 0, 3)
    _down_l(ctx, dstat, q.stat, 3)
    ctx.synchronize()
    _ = dlags^
    _ = dsv^
    _ = dw^
    _ = dws^
    _ = dtheta^
    _ = dstat^


def expfit_device[models: Int, sphere: Bool = False](q: ExpFitRequest) raises:
    """A kriging object's bins, experimental variogram and fit on the device, no download between: the pair range,
    PyKrige's edges, the pair pass, the compaction of the bins with pairs and the fit (expfit_host's order)."""
    comptime k_expfit_fit = k_expfit_fit_of[models]
    comptime k_range_row = k_range_row_of[sphere]
    comptime k_vario_row = k_vario_row_of[sphere]
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var nlags = q.nlags
    var dpos = _in(ctx, q.pos, 0, n * d)
    var dz = _in(ctx, q.z, 0, n)
    var dlo = ctx.enqueue_create_buffer[DType.float32](n)
    var dhi = ctx.enqueue_create_buffer[DType.float32](n)
    var drange = ctx.enqueue_create_buffer[DType.float32](2)
    # a buffer two launches read has its pointer taken once; every buffer is held past the wait
    var p_pos = dpos.unsafe_ptr()
    var p_lo = dlo.unsafe_ptr()
    var p_hi = dhi.unsafe_ptr()
    var p_range = drange.unsafe_ptr()
    ctx.enqueue_function[k_range_row](p_pos, Int64(n), Int64(d), p_lo, p_hi, grid_dim=_grid(n), block_dim=GEO_TPB)
    ctx.enqueue_function[k_range_fin](p_lo, p_hi, Int64(n), p_range, grid_dim=1, block_dim=1)
    var dedges = ctx.enqueue_create_buffer[DType.float32](nlags + 1)
    var p_edges = dedges.unsafe_ptr()
    ctx.enqueue_function[k_pk_edges](p_range, Int64(nlags), p_edges, grid_dim=1, block_dim=1)
    var zeros = List[Float32](length=d, fill=Float32(0.0))
    var ddirs = _up(ctx, Int(zeros.unsafe_ptr()), 0, d)
    var s_cells = nlags * VG_STATS
    var drows = ctx.enqueue_create_buffer[DType.float32](n * s_cells)
    var dleaf = ctx.enqueue_create_buffer[DType.float32](n * s_cells)
    var dcounts = ctx.enqueue_create_buffer[DType.int32](n * nlags)
    var dgamma = ctx.enqueue_create_buffer[DType.float32](nlags)
    var dmean = ctx.enqueue_create_buffer[DType.float32](nlags)
    var dnp = ctx.enqueue_create_buffer[DType.int64](nlags)
    var p_rows = drows.unsafe_ptr()
    var p_counts = dcounts.unsafe_ptr()
    var p_gamma = dgamma.unsafe_ptr()
    var p_mean = dmean.unsafe_ptr()
    var p_np = dnp.unsafe_ptr()
    ctx.enqueue_function[k_vario_row](
        p_pos, dz.unsafe_ptr(), Int64(n), Int64(d), p_edges, Int64(nlags), ddirs.unsafe_ptr(), Int64(1), Int64(1),
        Float32(0.0), Float32(0.0), Int64(0), Int64(0), p_rows, dleaf.unsafe_ptr(), p_counts,
        grid_dim=_grid(n), block_dim=GEO_TPB,
    )
    ctx.enqueue_function[k_vario_fin](
        Int64(n), Int64(nlags), Int64(1), Int64(0), p_rows, p_counts, p_gamma, p_mean, p_np,
        grid_dim=_grid(nlags), block_dim=GEO_TPB,
    )
    var dlags = ctx.enqueue_create_buffer[DType.float32](nlags)
    var dsv = ctx.enqueue_create_buffer[DType.float32](nlags)
    var dstat = ctx.enqueue_create_buffer[DType.int64](4)
    var p_lags = dlags.unsafe_ptr()
    var p_sv = dsv.unsafe_ptr()
    var p_stat = dstat.unsafe_ptr()
    ctx.enqueue_function[k_compact](Int64(nlags), p_np, p_mean, p_gamma, p_lags, p_sv, p_stat, grid_dim=1, block_dim=1)
    var dws = ctx.enqueue_create_buffer[DType.float32](fit_words(max(nlags, 1)))
    var dtheta = ctx.enqueue_create_buffer[DType.float32](3)
    if q.fit != 0:
        ctx.enqueue_function[k_expfit_fit](
            Int64(q.kind), Int64(q.nu), p_lags, p_sv, Int64(q.wmode), Int64(q.loss),
            dws.unsafe_ptr(), dtheta.unsafe_ptr(), p_stat, grid_dim=1, block_dim=1,
        )
        _down(ctx, dtheta, q.theta, 0, 3)
    _down(ctx, dlags, q.lags, 0, nlags)
    _down(ctx, dsv, q.sv, 0, nlags)
    _down_l(ctx, dstat, q.stat, 4)
    ctx.synchronize()
    _ = dpos^
    _ = dz^
    _ = dlo^
    _ = dhi^
    _ = drange^
    _ = dedges^
    _ = ddirs^
    _ = len(zeros)
    _ = drows^
    _ = dleaf^
    _ = dcounts^
    _ = dgamma^
    _ = dmean^
    _ = dnp^
    _ = dlags^
    _ = dsv^
    _ = dstat^
    _ = dws^
    _ = dtheta^


def k_centre_fin(lo: FP, hi: FP, chunks_: Int64, d_: Int64, cxy: FP):
    if _tid() == 0:
        centre_finish_item(lo, hi, Int(chunks_), Int(d_), cxy)


def k_aniso3(pos: FP, n_: Int64, words: FP):
    var t = _tid()
    if t < Int(n_):
        aniso3_item(t, pos, words)


def k_aniso(pos: FP, n_: Int64, cxy: FP, ca: Float32, sa: Float32, scaling: Float32):
    var t = _tid()
    if t < Int(n_):
        aniso_item(t, pos, cxy, ca, sa, scaling)


def k_drift_rows(pos: FP, n_: Int64, d_: Int64, m_: Int64, linear_: Int64, spec: FP, n_spec_: Int64, fm: FP):
    var t = _tid()
    if t < Int(n_):
        drift_row_item(t, pos, Int(d_), Int(m_), Int(linear_), spec, Int(n_spec_), Int(n_), fm)


def k_offset(z: FP, n_: Int64, offset: Float32):
    var t = _tid()
    if t < Int(n_):
        offset_item(t, z, offset)


def prep_device(q: PrepRequest) raises:
    """A kriging object's input preparation on the device (lane nf-leftovers, 2026-12-02): the bounding-box chunks
    and centre, the anisotropy transform, the drift rows and the offset, one item per thread (prep_host's items
    and order); the prepared words go back to the host fields the door keeps."""
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var dpos = _up(ctx, q.pos, 0, n * d)  # (turned in place below)
    var dcxy: DeviceBuffer[DType.float32]
    if q.aniso != 0 and d == 3:
        dcxy = _up(ctx, q.cxy, 0, ANISO3_WORDS)  # (the matrix's words, whichever centre)
    elif q.aniso != 0 and q.centre != 0:
        dcxy = _up(ctx, q.cxy, 0, 2)
    else:
        dcxy = ctx.enqueue_create_buffer[DType.float32](2)
    var chunks = (n + GEO_BINS_CHUNK - 1) // GEO_BINS_CHUNK
    var dlo = ctx.enqueue_create_buffer[DType.float32](max(chunks * d, 1))
    var dhi = ctx.enqueue_create_buffer[DType.float32](max(chunks * d, 1))
    if q.aniso != 0:
        if q.centre == 0:
            if chunks > 0:
                ctx.enqueue_function[k_bins_chunk](dpos.unsafe_ptr(), Int64(n), Int64(d), Int64(chunks),
                                                   dlo.unsafe_ptr(), dhi.unsafe_ptr(), grid_dim=_grid(chunks),
                                                   block_dim=GEO_TPB)
            ctx.enqueue_function[k_centre_fin](dlo.unsafe_ptr(), dhi.unsafe_ptr(), Int64(chunks), Int64(d),
                                               dcxy.unsafe_ptr(), grid_dim=1, block_dim=1)
            _down(ctx, dcxy, q.cxy, 0, ANISO3_WORDS if d == 3 else 2)  # (the whole buffer: the matrix comes back as it went)
        if d == 3:
            ctx.enqueue_function[k_aniso3](dpos.unsafe_ptr(), Int64(n), dcxy.unsafe_ptr(), grid_dim=_grid(n),
                                           block_dim=GEO_TPB)
        else:
            var cs = prep_angle(q.angle)
            ctx.enqueue_function[k_aniso](dpos.unsafe_ptr(), Int64(n), dcxy.unsafe_ptr(), cs[0], cs[1], q.scaling,
                                          grid_dim=_grid(n), block_dim=GEO_TPB)
        _down(ctx, dpos, q.pos, 0, n * d)
    var dspec = _up(ctx, q.spec, 0, q.n_spec * n if q.m > 0 else 0)
    var dfm = ctx.enqueue_create_buffer[DType.float32](max(n * q.m, 1))
    if q.m > 0:
        ctx.enqueue_function[k_drift_rows](dpos.unsafe_ptr(), Int64(n), Int64(d), Int64(q.m), Int64(q.linear),
                                           dspec.unsafe_ptr(), Int64(q.n_spec), dfm.unsafe_ptr(),
                                           grid_dim=_grid(n), block_dim=GEO_TPB)
        _down(ctx, dfm, q.fm, 0, n * q.m)
    var dz = _up(ctx, q.z, 0, n if q.z != 0 else 0)
    if q.z != 0:
        ctx.enqueue_function[k_offset](dz.unsafe_ptr(), Int64(n), q.offset, grid_dim=_grid(n), block_dim=GEO_TPB)
        _down(ctx, dz, q.z, 0, n)
    ctx.synchronize()
    _ = dpos^
    _ = dcxy^
    _ = dlo^
    _ = dhi^
    _ = dspec^
    _ = dfm^
    _ = dz^


def run_device(address: Int, count: Int) raises:
    """RUN of a request on the device column (operation 0 of the GPU image's typed table, geostat/native_entry.mojo)."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op == RUN_RANGE:
        range_device(RangeRequest.read(reader))
    elif op == RUN_VARIO:
        var q = VarioRequest.read(reader)
        vario_device(q, reader.int() if reader.at < reader.count else 0)
    elif op == RUN_FACTOR:
        var q = FactorRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        if models == MODELS_UNBOUNDED:
            factor_device[True](q)
        elif models == MODELS_MATERN:
            factor_device[False, MODELS_MATERN](q)
        else:
            factor_device[False](q)
    elif op == RUN_PREDICT:
        var q = PredictRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        var route = route_word(reader)
        if route != 0:
            predict_general_device[True](q, route)
        elif models == MODELS_UNBOUNDED:
            predict_device[True](q)
        elif models == MODELS_PERIODIC:
            predict_general_device(q)
        elif models == MODELS_MATERN:
            predict_device[False, MODELS_MATERN](q)
        else:
            predict_device[False](q)
    elif op == RUN_LOCAL:
        var q = LocalRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        var route = route_word(reader)
        if route != 0:
            local_device[True, True](q, route)
        elif models == MODELS_UNBOUNDED:
            local_device[False, True](q)
        elif models == MODELS_PERIODIC:
            local_device[True, False](q)
        elif models == MODELS_MATERN:
            local_device[False, False, MODELS_MATERN](q)
        else:
            local_device[False, False](q)
    elif op == RUN_BINS:
        var q = BinsRequest.read(reader)
        bins_device(q, reader.int() if reader.at < reader.count else 0)
    elif op == RUN_EVAL:
        var q = EvalRequest.read(reader)
        var models = models_of(q.model.kind, q.model.nu)
        if models == MODELS_UNBOUNDED:
            eval_device[MODELS_UNBOUNDED](q)
        elif models == MODELS_PERIODIC:
            eval_device[MODELS_PERIODIC](q)
        elif models == MODELS_MATERN:
            eval_device[MODELS_MATERN](q)
        else:
            eval_device[MODELS_COVARIANCE](q)
    elif op == RUN_FIT:
        var q = FitRequest.read(reader)
        var models = models_of(q.kind, q.nu)
        if models == MODELS_UNBOUNDED:
            fit_device[MODELS_UNBOUNDED](q)
        elif models == MODELS_PERIODIC:
            fit_device[MODELS_PERIODIC](q)
        elif models == MODELS_MATERN:
            fit_device[MODELS_MATERN](q)
        else:
            fit_device[MODELS_COVARIANCE](q)
    elif op == RUN_EXPFIT:
        var q = ExpFitRequest.read(reader)
        var models = models_of(q.kind, q.nu)
        if (route_word(reader) & GEO_SPHERE) != 0:
            if models == MODELS_UNBOUNDED:
                expfit_device[MODELS_UNBOUNDED, True](q)
            elif models == MODELS_PERIODIC:
                expfit_device[MODELS_PERIODIC, True](q)
            elif models == MODELS_MATERN:
                expfit_device[MODELS_MATERN, True](q)
            else:
                expfit_device[MODELS_COVARIANCE, True](q)
        elif models == MODELS_UNBOUNDED:
            expfit_device[MODELS_UNBOUNDED](q)
        elif models == MODELS_PERIODIC:
            expfit_device[MODELS_PERIODIC](q)
        elif models == MODELS_MATERN:
            expfit_device[MODELS_MATERN](q)
        else:
            expfit_device[MODELS_COVARIANCE](q)
    elif op == RUN_PREP:
        prep_device(PrepRequest.read(reader))
    elif op == RUN_SYSTEM:
        var q = SystemRequest.read(reader)
        var route = route_word(reader)
        if route != 0:
            system_device[True](q, route)
        else:
            system_device(q)
    elif op == RUN_PINV:
        pinv_device(PinvRequest.read(reader))
    elif op == RUN_STATS:
        stats_device(StatsRequest.read(reader))
    elif op == RUN_DRIFT:
        drift_device(DriftRequest.read(reader))
    else:
        raise Error("RuntimeError: unknown geostat request " + String(op))
