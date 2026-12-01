# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The geostat family on the device (lane nf-kriging, 2026-12-01): the requests of geostat/run.mojo, every item of
geostat/items.mojo one per device thread, the Cholesky factor and the triangular solves of the Gaussian-process
family (cholesky/checks/potrf.mojo `potrf_lower`, cholesky/checks/trsm.mojo `trsm_lower`), whose host spellings
(cholesky/host/chol_oracle.mojo) the host column calls, so both columns write the same words.

ONE UPLOAD PER INPUT, ONE DOWNLOAD PER RESULT. What runs on the host per call: the driver loop over target chunks
(each chunk's right-hand sides n x chunk stay under GEO_DEV_CELLS words); `drift_finish` between the solve and the
residual (an m x m system, m the drift terms: the Gram matrix of (m + 1)^2 words comes down, beta goes up). No host
loop over data points, pairs or targets.

Module state: this binding's DeviceContext slot (`_GEO_CTX`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_plan import DevicePlan
from core.neural_context import process_ctx
from core.identity_trace import IdentityTrace
from cholesky.checks.potrf import (
    CHOL_ELEM_TPB, CHOL_NB_PINNED, CHOL_PANEL_TPB, add_jitter, chol_default_nb_hint, chol_nb_for,
    chol_workspace_floats, potrf_lower,
)
from cholesky.checks.trsm import trsm_lower
from geostat.items import (
    FP, IP, LP, VG_STATS, range_row_item, range_fin_item, vario_row_item, vario_fin_item, cov_cell_item,
    cross_cell_item, gram_item, drift_finish, resid_item, finish_item, local_item, local_words,
)
from geostat.run import (
    WordReader, RangeRequest, VarioRequest, FactorRequest, PredictRequest, LocalRequest, RUN_RANGE, RUN_VARIO,
    RUN_FACTOR, RUN_PREDICT, RUN_LOCAL, fp, lp,
)

#: threads per block of every launch
comptime GEO_TPB = 128

#: the largest right-hand-side block (n x chunk words) or local workspace (chunk x words) of one chunk: 2^25 words
comptime GEO_DEV_CELLS = 33554432

comptime _GEO_CTX = (
    "MojolearnGeostatContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnGeostatContextFastV1"
)


def geo_ctx() raises -> DeviceContext:
    """The binding's process-lifetime context, on device 0 (the family's root, as x_neighbors' `xn_ctx`)."""
    var plan = DevicePlan("", 1, 0, List[Int](), False)
    return process_ctx[_GEO_CTX](plan)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(count: Int) -> Int:
    return (count + GEO_TPB - 1) // GEO_TPB if count > 0 else 1


def _up(ctx: DeviceContext, addr: Int, offset: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """A buffer of max(count, 1) words holding the `count` host words at addr + 4 offset."""
    var buf = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=FP(unsafe_from_address=addr + offset * 4))
    return buf^


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], addr: Int, offset: Int, count: Int) raises:
    """The whole of `buf` (exactly `count` words) to the host words at addr + 4 offset."""
    if count > 0:
        ctx.enqueue_copy(dst_ptr=FP(unsafe_from_address=addr + offset * 4), src_buf=buf)


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], addr: Int, offset: Int, count: Int) raises:
    if count > 0:
        ctx.enqueue_copy(dst_ptr=IP(unsafe_from_address=addr + offset * 4), src_buf=buf)


# ================================================================ kernels (one item per thread)


def k_range_row(pos: FP, n_: Int64, d_: Int64, lo: FP, hi: FP):
    var t = _tid()
    if t < Int(n_):
        range_row_item(t, pos, Int(n_), Int(d_), lo, hi)


def k_range_fin(lo: FP, hi: FP, n_: Int64, out2: FP):
    if _tid() == 0:
        range_fin_item(lo, hi, Int(n_), out2)


def k_vario_row(pos: FP, z: FP, n_: Int64, d_: Int64, edges: FP, nb_: Int64, dirs: FP, groups_: Int64,
                iso_: Int64, cos_tol: Float32, bw2: Float32, use_bw_: Int64, cressie_: Int64, rows: FP, leaf: FP,
                counts: IP):
    var t = _tid()
    if t < Int(n_):
        vario_row_item(t, pos, z, Int(n_), Int(d_), edges, Int(nb_), dirs, Int(groups_), Int(iso_), cos_tol, bw2,
                       Int(use_bw_), Int(cressie_), rows, leaf, counts)


def k_vario_fin(n_: Int64, nb_: Int64, groups_: Int64, cressie_: Int64, rows: FP, counts: IP, gamma: FP,
                mean_h: FP, n_pairs: LP):
    var t = _tid()
    if t < Int(groups_) * Int(nb_):
        vario_fin_item(t, Int(n_), Int(nb_), Int(groups_), Int(cressie_), rows, counts, gamma, mean_h, n_pairs)


def k_cov(pos: FP, n_: Int64, d_: Int64, kind_: Int64, nu_: Int64, psill: Float32, rng: Float32, nugget: Float32,
          dst: FP):
    var t = _tid()
    var n = Int(n_)
    if t < n * n:
        cov_cell_item(t, pos, n, Int(d_), Int(kind_), Int(nu_), psill, rng, nugget, dst)


def k_cross(pos: FP, tg: FP, n_: Int64, nt_: Int64, d_: Int64, exact_: Int64, kind_: Int64, nu_: Int64,
            psill: Float32, rng: Float32, nugget: Float32, dst: FP):
    var t = _tid()
    if t < Int(n_) * Int(nt_):
        cross_cell_item(t, pos, tg, Int(n_), Int(nt_), Int(d_), Int(exact_), Int(kind_), Int(nu_), psill, rng,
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


def k_finish(v: FP, n_: Int64, tc_: Int64, gr: FP, m_: Int64, beta: FP, la: FP, f0: FP, sill: Float32,
             offset: Float32, scratch: FP, mean: FP, var_: FP):
    var t = _tid()
    if t < Int(tc_):
        finish_item(t, v, Int(n_), Int(tc_), gr, Int(m_), beta, la, f0, sill, offset, scratch, mean, var_)


def k_local(tg: FP, f0: FP, pos: FP, zr: FP, fm: FP, n_: Int64, d_: Int64, m_: Int64, kind_: Int64, nu_: Int64,
            psill: Float32, rng: Float32, nugget: Float32, exact_: Int64, offset: Float32, k_: Int64, tc_: Int64,
            dist: FP, idx: IP, ws: FP, mean: FP, var_: FP, status: IP):
    var t = _tid()
    if t < Int(tc_):
        local_item(t, tg, f0, pos, zr, fm, Int(n_), Int(d_), Int(m_), Int(kind_), Int(nu_), psill, rng, nugget,
                   Int(exact_), offset, Int(k_), Int(tc_), dist, idx, ws, mean, var_, status)


# ================================================================ the requests on the device


def range_device(q: RangeRequest) raises:
    var ctx = geo_ctx()
    var n = q.n
    var dpos = _up(ctx, q.pos, 0, n * q.d)
    var dlo = ctx.enqueue_create_buffer[DType.float32](n)
    var dhi = ctx.enqueue_create_buffer[DType.float32](n)
    var dout = ctx.enqueue_create_buffer[DType.float32](2)
    ctx.enqueue_function[k_range_row](dpos.unsafe_ptr(), Int64(n), Int64(q.d), dlo.unsafe_ptr(), dhi.unsafe_ptr(),
                                      grid_dim=_grid(n), block_dim=GEO_TPB)
    ctx.enqueue_function[k_range_fin](dlo.unsafe_ptr(), dhi.unsafe_ptr(), Int64(n), dout.unsafe_ptr(),
                                      grid_dim=1, block_dim=1)
    _down(ctx, dout, q.dst, 0, 2)
    ctx.synchronize()
    _ = dpos^
    _ = dlo^
    _ = dhi^
    _ = dout^


def vario_device(q: VarioRequest) raises:
    var ctx = geo_ctx()
    var n = q.n
    var cells = q.groups * q.nb
    var s_cells = cells * VG_STATS
    var dpos = _up(ctx, q.pos, 0, n * q.d)
    var dz = _up(ctx, q.z, 0, n)
    var dedges = _up(ctx, q.edges, 0, q.nb + 1)
    var ddirs = _up(ctx, q.dirs, 0, q.groups * q.d)
    var drows = ctx.enqueue_create_buffer[DType.float32](n * s_cells)
    var dleaf = ctx.enqueue_create_buffer[DType.float32](n * s_cells)
    var dcounts = ctx.enqueue_create_buffer[DType.int32](n * cells)
    var dgamma = ctx.enqueue_create_buffer[DType.float32](cells)
    var dmean = ctx.enqueue_create_buffer[DType.float32](cells)
    var dnp = ctx.enqueue_create_buffer[DType.int64](cells)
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
    _down(ctx, dgamma, q.gamma, 0, cells)
    _down(ctx, dmean, q.mean_h, 0, cells)
    ctx.enqueue_copy(dst_ptr=LP(unsafe_from_address=q.n_pairs), src_buf=dnp)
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


def factor_device(q: FactorRequest) raises:
    var ctx = geo_ctx()
    var n = q.n
    var m = q.m
    var w = m + 1
    var info_p = lp(q.info)
    var dpos = _up(ctx, q.pos, 0, n * q.d)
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
    var gram = List[Float32](length=w * w, fill=Float32(0.0))
    _down(ctx, dg, Int(gram.unsafe_ptr()), 0, w * w)
    ctx.synchronize()
    # the drift system (m x m) on the host: the documented finish (module docstring)
    var dinfo = drift_finish(fp(Int(gram.unsafe_ptr())), 0, m, fp(q.la), 0, fp(q.beta), 0)
    _ = len(gram)
    if dinfo != 0:
        info_p.unsafe_store(0, Int64(-dinfo))
        _ = dk^
        _ = db^
        _ = dg^
        _ = dpos^
        return
    var dbeta = _up(ctx, q.beta, 0, m)
    ctx.enqueue_function[k_resid](db.unsafe_ptr(), Int64(n), Int64(m), dbeta.unsafe_ptr(),
                                  grid_dim=_grid(n), block_dim=GEO_TPB)
    _down(ctx, db, q.gr, 0, n * w)
    _down(ctx, dk, q.l, 0, n * n)
    ctx.synchronize()
    info_p.unsafe_store(0, Int64(0))
    _ = dpos^
    _ = dk^
    _ = db^
    _ = dg^
    _ = dbeta^


def predict_device(q: PredictRequest) raises:
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var m = q.m
    var nt = q.nt
    var dpos = _up(ctx, q.pos, 0, n * d)
    var dl = _up(ctx, q.l, 0, n * n)
    var dgr = _up(ctx, q.gr, 0, n * (m + 1))
    var dbeta = _up(ctx, q.beta, 0, m)
    var dla = _up(ctx, q.la, 0, m * m)
    var chunk = GEO_DEV_CELLS // n
    if chunk < 1:
        chunk = 1
    if chunk > nt:
        chunk = nt
    var sill = q.model.sill()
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
            df0.unsafe_ptr(), sill, q.offset, dscr.unsafe_ptr(), dmean.unsafe_ptr(), dvar.unsafe_ptr(),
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


def local_device(q: LocalRequest) raises:
    var ctx = geo_ctx()
    var n = q.n
    var d = q.d
    var m = q.m
    var k = q.k
    var nt = q.nt
    var words = local_words(k, m)
    var dpos = _up(ctx, q.pos, 0, n * d)
    var dfm = _up(ctx, q.fm, 0, n * m)
    var dzr = _up(ctx, q.zr, 0, n)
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
        var didx = ctx.enqueue_create_buffer[DType.int32](tc * k)
        var dmean = ctx.enqueue_create_buffer[DType.float32](tc)
        var dvar = ctx.enqueue_create_buffer[DType.float32](tc)
        var dst = ctx.enqueue_create_buffer[DType.int32](tc)
        ctx.enqueue_function[k_local](
            dtg.unsafe_ptr(), df0.unsafe_ptr(), dpos.unsafe_ptr(), dzr.unsafe_ptr(), dfm.unsafe_ptr(), Int64(n),
            Int64(d), Int64(m), Int64(q.model.kind), Int64(q.model.nu), q.model.psill, q.model.rng, q.model.nugget,
            Int64(q.exact), q.offset, Int64(k), Int64(tc), ddist.unsafe_ptr(), didx.unsafe_ptr(), dws.unsafe_ptr(),
            dmean.unsafe_ptr(), dvar.unsafe_ptr(), dst.unsafe_ptr(),
            grid_dim=_grid(tc), block_dim=GEO_TPB,
        )
        _down(ctx, dmean, q.mean, t0, tc)
        _down(ctx, dvar, q.var_, t0, tc)
        _down_i(ctx, dst, q.status, t0, tc)
        ctx.synchronize()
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


def run_device(address: Int, count: Int) raises:
    """RUN of a request on the device column (the GPU binding's `x_geostat_run`)."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op == RUN_RANGE:
        range_device(RangeRequest.read(reader))
    elif op == RUN_VARIO:
        vario_device(VarioRequest.read(reader))
    elif op == RUN_FACTOR:
        factor_device(FactorRequest.read(reader))
    elif op == RUN_PREDICT:
        predict_device(PredictRequest.read(reader))
    elif op == RUN_LOCAL:
        local_device(LocalRequest.read(reader))
    else:
        raise Error("RuntimeError: unknown geostat request " + String(op))
