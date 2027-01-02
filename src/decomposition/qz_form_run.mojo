# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ANSWERS OF linalg.qz AND ordqz (lane w746, 2026-12-23) from the pencils the QZ iteration made, on the host column
and on this library's GPU: the cells of decomposition/qz_form_cells.mojo (its module note names the steps), called by the
host's tasks and by the kernels alike, after decomposition/qz_run.mojo's iteration (its PENCIL form).

THE HOST COLUMN. A stack is one task per pencil; a single pencil splits its rows, its lines or its words over the cores.
THE GPU. Three launches per block pass (the records; the left factors' lines; the right factors'), two per round of the
order with one read of the state words every GE_ROUNDS_PER_READ rounds, one per form.

CARE: runs for qz, ordqz and the Riccati solvers only. No state."""
from std.memory import unsafe_memcpy
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import device_view, publish_words
from core.fn_entry_kit import FnResult, FN_C64, FN_F32, FN_I64
from core.host_parallel import host_parallelize
from decomposition.eig_general_run import (
    GE_ROUNDS_PER_READ, GE_TPB, GeRun, gek_scale_kernel, _dfp, _dip, _fp, _gid, _grid, _ip, _shape,
)
from decomposition.qz_form_cells import (
    GF_REC, GF_STATE, GF_WORK, gf_advance, gf_factor_unit, gf_far_unit, gf_form_unit, gf_lead_unit, gf_left_unit,
    gf_right_unit, gf_unitary_unit,
)
from decomposition.schur_order_cells import SO_AT, SO_DONE, SO_NONE, SO_REFUSED, SO_SDIM
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_ldexp

#: The fields of the run's FnResult, in its order
comptime GF_AA = 0
comptime GF_BB = 1
comptime GF_ALPHA = 2
comptime GF_BETA = 3
comptime GF_Q = 4
comptime GF_Z = 5
comptime GF_SDIM = 6  # how many eigenvalues met the condition (the Riccati solvers read it; ordqz does not answer it)


def gf_fields(complex: Bool) -> FnResult:
    """The fields a run of a pencil fills (alpha, beta and sdim only where they are wanted)."""
    var form = FN_C64 if complex else FN_F32
    var names: List[String] = [String("AA"), String("BB"), String("alpha"), String("beta"), String("Q"), String("Z"),
                               String("sdim")]
    var dtypes: List[Int] = [form, form, FN_C64, form, form, form, FN_I64]
    return FnResult(names^, dtypes^)


def _order_state(nb: Int) -> List[Int32]:
    var so = List[Int32](length=nb * GF_STATE, fill=Int32(0))
    for b in range(nb):  # small-loop(the stack's pencils: one word each, once per call)
        so[b * GF_STATE + SO_AT] = Int32(-1)
    return so^


def _order_settle(run: GeRun, so: List[Int32], mut fields: FnResult) raises:
    """After the order: SciPy's refusal of an exchange it cannot make, and the number of eigenvalues that met the
    condition."""
    for b in range(run.nb):  # small-loop(the stack's pencils: one word each, once per call)
        if Int(so[b * GF_STATE + SO_DONE]) == SO_REFUSED:
            raise Error("ValueError: Reordering of (A, B) failed because the transformed matrix pair (A, B) would be too "
                + "far from generalized Schur form; the problem is very ill-conditioned. (A, B) may have been partially "
                + "reordered.")
    var sdim = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fields.alloc(GF_SDIM, run.batch))
    for b in range(run.nb):  # small-loop(the stack's pencils: one word each, once per call)
        sdim[unsafe_offset=b] = Int64(so[b * GF_STATE + SO_SDIM])


@always_inline
def _values_unit(k: Int, val: F32Ptr, ea: Int, eb: Int, alpha: F32Ptr, beta: F32Ptr, complex: Bool):
    """Eigenvalue k's alpha (re, im) and beta, the scales undone; a complex form's beta has a zero imaginary part."""
    alpha.unsafe_store(2 * k, tf_ldexp(val.unsafe_load(3 * k), -ea))
    alpha.unsafe_store(2 * k + 1, tf_ldexp(val.unsafe_load(3 * k + 1), -ea))
    var b = tf_ldexp(val.unsafe_load(3 * k + 2), -eb)
    if complex:
        beta.unsafe_store(2 * k, b)
        beta.unsafe_store(2 * k + 1, Float32(0.0))
    else:
        beta.unsafe_store(k, b)


# ---------------------------------------------------------------- the host column


def _host_pass(h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, n: Int, rec: F32Ptr, mark: I32Ptr, standard: Bool):
    """One block pass of one pencil."""

    def lead(p: Int) {imm h, imm t, imm n, imm rec, imm mark, imm standard}:
        gf_lead_unit(p, n, h, t, rec, mark, standard)

    host_parallelize(lead, n, 32 * n)

    def left(u: Int) {imm h, imm t, imm q, imm n, imm rec, imm mark}:
        gf_left_unit(u, n, h, t, q, rec, mark)

    host_parallelize(left, 2 * n, 16 * n * n)

    def right(u: Int) {imm h, imm t, imm z, imm n, imm rec, imm mark}:
        gf_right_unit(u, n, h, t, z, rec, mark)

    host_parallelize(right, 2 * n, 16 * n * n)


def _host_order(h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, n: Int, sort: Int, shift: Int, so: I32Ptr, ws: F32Ptr):
    """The order of one pencil, round by round."""
    while so.unsafe_load(SO_DONE) == Int32(0):  # driver-loop: over the order's rounds
        gf_advance(h, t, n, sort, shift, so, ws)

        def lines(u: Int) {imm h, imm t, imm q, imm z, imm n, imm so, imm ws}:
            gf_far_unit(u, n, h, t, q, z, so, ws)

        host_parallelize(lines, 4 * n, 64 * 4 * n)


def gf_host_answers(run: GeRun, h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, ea: I32Ptr, eb: I32Ptr,
                    mut fields: FnResult) raises:
    """The pencils' forms, factors and eigenvalues from the iteration's words (changed in place)."""
    var nb = run.nb
    var n = run.n
    var cells = n * n
    var units = nb * n
    var sort = run.sort
    var complex = run.complex
    var recl = List[Float32](length=units * GF_REC, fill=Float32(0.0))
    var markl = List[Int32](length=units, fill=Int32(0))
    var sol = _order_state(nb)
    var wsl = List[Float32](length=nb * GF_WORK if sort != SO_NONE else 1, fill=Float32(0.0))
    var wl = List[Float32](length=8 * units, fill=Float32(0.0))
    var vall = List[Float32](length=3 * units, fill=Float32(0.0))
    var rec = _fp(recl)
    var mark = _ip(markl)
    var so = _ip(sol)
    var ws = _fp(wsl)
    var w = _fp(wl)
    var val = _fp(vall)

    def pencil(b: Int) {imm h, imm t, imm q, imm z, imm ea, imm eb, imm n, imm cells, imm rec, imm mark, imm so, imm ws,
                        imm w, imm val, imm sort}:
        var hb = h.unsafe_offset(b * cells)
        var tb = t.unsafe_offset(b * cells)
        var qb = q.unsafe_offset(b * cells)
        var zb = z.unsafe_offset(b * cells)
        _host_pass(hb, tb, qb, zb, n, rec.unsafe_offset(b * n * GF_REC), mark.unsafe_offset(b * n), False)
        if sort != SO_NONE:
            _host_order(hb, tb, qb, zb, n, sort, Int(eb.unsafe_load(b)) - Int(ea.unsafe_load(b)), so.unsafe_offset(b * GF_STATE),
                        ws.unsafe_offset(b * GF_WORK))
        _host_pass(hb, tb, qb, zb, n, rec.unsafe_offset(b * n * GF_REC), mark.unsafe_offset(b * n), True)

        def unitary(i: Int) {imm hb, imm tb, imm n, imm w, imm val, imm b}:
            gf_unitary_unit(i, n, hb, tb, w.unsafe_offset(8 * (b * n + i)), val.unsafe_offset(3 * b * n))

        host_parallelize(unitary, n, 64 * n)

    host_parallelize(pencil, nb, 64 * n * units)
    if sort != SO_NONE:
        _order_settle(run, sol, fields)
    var shape = _shape(run.batch, n, n)
    var aa = F32Ptr(unsafe_from_address=fields.alloc(GF_AA, shape))
    var bb = F32Ptr(unsafe_from_address=fields.alloc(GF_BB, shape))
    if run.values:
        var line = _shape(run.batch, 0, n)
        var alpha = F32Ptr(unsafe_from_address=fields.alloc(GF_ALPHA, line))
        var beta = F32Ptr(unsafe_from_address=fields.alloc(GF_BETA, line))

        def values(k: Int) {imm val, imm ea, imm eb, imm alpha, imm beta, imm complex, imm n}:
            _values_unit(k, val, Int(ea.unsafe_load(k // n)), Int(eb.unsafe_load(k // n)), alpha, beta, complex)

        host_parallelize(values, units, 4 * units)
    var qo = F32Ptr(unsafe_from_address=fields.alloc(GF_Q, shape))
    var zo = F32Ptr(unsafe_from_address=fields.alloc(GF_Z, shape))
    if complex:

        def row(r: Int) {imm h, imm t, imm q, imm z, imm ea, imm eb, imm n, imm cells, imm w, imm val, imm aa, imm bb,
                         imm qo, imm zo}:
            var b = r // n
            var at = b * cells
            var ka = Int(ea.unsafe_load(b))
            var kb = Int(eb.unsafe_load(b))
            for k in range((r - b * n) * n, (r - b * n + 1) * n):  # parallel: this task's row of the four answers
                gf_form_unit(k, n, h.unsafe_offset(at), t.unsafe_offset(at), w.unsafe_offset(8 * b * n), val.unsafe_offset(3 * b * n), ka, kb, aa.unsafe_offset(2 * at), bb.unsafe_offset(2 * at))
                gf_factor_unit(k, n, h.unsafe_offset(at), q.unsafe_offset(at), z.unsafe_offset(at), w.unsafe_offset(8 * b * n), qo.unsafe_offset(2 * at), zo.unsafe_offset(2 * at))

        host_parallelize(row, units, 64 * n * units)
    else:
        # (one split over the rows of the whole stack: many small pencils take the cores as one large one does)

        def plain(r: Int) {imm h, imm t, imm q, imm z, imm ea, imm eb, imm n, imm aa, imm bb, imm qo, imm zo}:
            var ka = -Int(ea.unsafe_load(r // n))
            var kb = -Int(eb.unsafe_load(r // n))
            for k in range(r * n, (r + 1) * n):  # parallel: this task's row, the scales undone
                aa.unsafe_store(k, tf_ldexp(h.unsafe_load(k), ka))
                bb.unsafe_store(k, tf_ldexp(t.unsafe_load(k), kb))
            unsafe_memcpy(dest=qo.unsafe_offset(r * n), src=q.unsafe_offset(r * n), count=n)
            unsafe_memcpy(dest=zo.unsafe_offset(r * n), src=z.unsafe_offset(r * n), count=n)

        host_parallelize(plain, units, 4 * n * units)
    _ = len(recl)  # every list is read through its pointer by the tasks above
    _ = len(markl)
    _ = len(sol)
    _ = len(wsl)
    _ = len(wl)
    _ = len(vall)


# ---------------------------------------------------------------- the device column


def gfk_lead_kernel(h: F32Ptr, t: F32Ptr, rec: F32Ptr, mark: I32Ptr, n: Int64, standard: Int32, units: Int64):
    var i = _gid()
    if i < Int(units):
        var b = i // Int(n)
        var at = b * Int(n) * Int(n)
        gf_lead_unit(i - b * Int(n), Int(n), h.unsafe_offset(at), t.unsafe_offset(at), rec.unsafe_offset(b * Int(n) * GF_REC), mark.unsafe_offset(b * Int(n)),
                     standard != Int32(0))


def gfk_left_kernel(h: F32Ptr, t: F32Ptr, q: F32Ptr, rec: F32Ptr, mark: I32Ptr, n: Int64, total: Int64):
    var i = _gid()
    if i < Int(total):
        var b = i // (2 * Int(n))
        var at = b * Int(n) * Int(n)
        gf_left_unit(i - b * 2 * Int(n), Int(n), h.unsafe_offset(at), t.unsafe_offset(at), q.unsafe_offset(at), rec.unsafe_offset(b * Int(n) * GF_REC), mark.unsafe_offset(b * Int(n)))


def gfk_right_kernel(h: F32Ptr, t: F32Ptr, z: F32Ptr, rec: F32Ptr, mark: I32Ptr, n: Int64, total: Int64):
    var i = _gid()
    if i < Int(total):
        var b = i // (2 * Int(n))
        var at = b * Int(n) * Int(n)
        gf_right_unit(i - b * 2 * Int(n), Int(n), h.unsafe_offset(at), t.unsafe_offset(at), z.unsafe_offset(at), rec.unsafe_offset(b * Int(n) * GF_REC), mark.unsafe_offset(b * Int(n)))


def gfk_order_kernel(h: F32Ptr, t: F32Ptr, ea: I32Ptr, eb: I32Ptr, so: I32Ptr, ws: F32Ptr, n: Int64, sort: Int32,
                     nb: Int64):
    """The lead of an order's round, one thread per pencil."""
    var b = _gid()
    if b < Int(nb):
        var at = b * Int(n) * Int(n)
        gf_advance(h.unsafe_offset(at), t.unsafe_offset(at), Int(n), Int(sort), Int(eb.unsafe_load(b)) - Int(ea.unsafe_load(b)),
                   so.unsafe_offset(b * GF_STATE), ws.unsafe_offset(b * GF_WORK))


def gfk_order_far_kernel(h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, so: I32Ptr, ws: F32Ptr, n: Int64, total: Int64):
    var i = _gid()
    if i < Int(total):
        var lines = 4 * Int(n)
        var b = i // lines
        var at = b * Int(n) * Int(n)
        gf_far_unit(i - b * lines, Int(n), h.unsafe_offset(at), t.unsafe_offset(at), q.unsafe_offset(at), z.unsafe_offset(at), so.unsafe_offset(b * GF_STATE), ws.unsafe_offset(b * GF_WORK))


def gfk_unitary_kernel(h: F32Ptr, t: F32Ptr, w: F32Ptr, val: F32Ptr, n: Int64, units: Int64):
    var i = _gid()
    if i < Int(units):
        var b = i // Int(n)
        var at = b * Int(n) * Int(n)
        gf_unitary_unit(i - b * Int(n), Int(n), h.unsafe_offset(at), t.unsafe_offset(at), w.unsafe_offset(8 * i), val.unsafe_offset(3 * b * Int(n)))


def gfk_values_kernel(val: F32Ptr, ea: I32Ptr, eb: I32Ptr, alpha: F32Ptr, beta: F32Ptr, n: Int64, complex: Int32,
                      units: Int64):
    var k = _gid()
    if k < Int(units):
        var b = k // Int(n)
        _values_unit(k, val, Int(ea.unsafe_load(b)), Int(eb.unsafe_load(b)), alpha, beta, complex != Int32(0))


def gfk_form_kernel(h: F32Ptr, t: F32Ptr, w: F32Ptr, val: F32Ptr, ea: I32Ptr, eb: I32Ptr, s: F32Ptr, p: F32Ptr,
                    n: Int64, total: Int64):
    var i = _gid()
    if i < Int(total):
        var cells = Int(n) * Int(n)
        var b = i // cells
        var at = b * cells
        gf_form_unit(i - at, Int(n), h.unsafe_offset(at), t.unsafe_offset(at), w.unsafe_offset(8 * b * Int(n)), val.unsafe_offset(3 * b * Int(n)), Int(ea.unsafe_load(b)),
                     Int(eb.unsafe_load(b)), s.unsafe_offset(2 * at), p.unsafe_offset(2 * at))


def gfk_factor_kernel(h: F32Ptr, q: F32Ptr, z: F32Ptr, w: F32Ptr, qc: F32Ptr, zc: F32Ptr, n: Int64, total: Int64):
    var i = _gid()
    if i < Int(total):
        var cells = Int(n) * Int(n)
        var b = i // cells
        var at = b * cells
        gf_factor_unit(i - at, Int(n), h.unsafe_offset(at), q.unsafe_offset(at), z.unsafe_offset(at), w.unsafe_offset(8 * b * Int(n)), qc.unsafe_offset(2 * at), zc.unsafe_offset(2 * at))


def _device_pass(ctx: DeviceContext, h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, rec: F32Ptr, mark: I32Ptr, n: Int,
                 units: Int, standard: Bool) raises:
    """One block pass of the stack (the caller holds every buffer to its own wait)."""
    var total = 2 * units
    ctx.enqueue_function[gfk_lead_kernel](h, t, rec, mark, Int64(n), Int32(1 if standard else 0), Int64(units),
                                          grid_dim=_grid(units), block_dim=GE_TPB)
    ctx.enqueue_function[gfk_left_kernel](h, t, q, rec, mark, Int64(n), Int64(total), grid_dim=_grid(total),
                                          block_dim=GE_TPB)
    ctx.enqueue_function[gfk_right_kernel](h, t, z, rec, mark, Int64(n), Int64(total), grid_dim=_grid(total),
                                           block_dim=GE_TPB)


def _answer(ctx: DeviceContext, run: GeRun, to: Int, words: DeviceBuffer[DType.float32], count: Int) raises:
    """One answer of `count` float32 words from the run's buffer to its place, enqueued: one download, or, when the answers
    stay on the device, one copy there and the publishing pass. Nothing for an answer that is not wanted (0)."""
    if to == 0:
        return
    if len(run.answers) == 0:
        ctx.enqueue_copy(dst_ptr=F32Ptr(unsafe_from_address=to), src_buf=words)
        return
    var field = device_view[DType.float32](ctx, to, count)
    ctx.enqueue_copy(dst_buf=field, src_buf=words)
    publish_words(ctx, to, count, FN_F32)


def gf_device_answers(ctx: DeviceContext, run: GeRun, hb: DeviceBuffer[DType.float32], tb: DeviceBuffer[DType.float32],
                      qb: DeviceBuffer[DType.float32], zb: DeviceBuffer[DType.float32], ea: I32Ptr, eb: I32Ptr,
                      mut fields: FnResult) raises:
    """`gf_host_answers` on this library's GPU. It ends on a wait."""
    var nb = run.nb
    var n = run.n
    var cells = n * n
    var total = nb * cells
    var units = nb * n
    var h = _dfp(hb)
    var t = _dfp(tb)
    var q = _dfp(qb)
    var z = _dfp(zb)
    var recb = ctx.enqueue_create_buffer[DType.float32](units * GF_REC)
    var markb = ctx.enqueue_create_buffer[DType.int32](units)
    var wb = ctx.enqueue_create_buffer[DType.float32](8 * units)
    var valb = ctx.enqueue_create_buffer[DType.float32](3 * units)
    var rec = _dfp(recb)
    var mark = _dip(markb)
    var w = _dfp(wb)
    var val = _dfp(valb)
    _device_pass(ctx, h, t, q, z, rec, mark, n, units, False)
    if run.sort != SO_NONE:
        var sol = _order_state(nb)
        var sob = ctx.enqueue_create_buffer[DType.int32](nb * GF_STATE)
        ctx.enqueue_copy(dst_buf=sob, src_ptr=_ip(sol))
        var wsb = ctx.enqueue_create_buffer[DType.float32](nb * GF_WORK)
        var owed = 4 * units
        var so = _dip(sob)
        var ws = _dfp(wsb)
        while True:  # driver-loop: over the groups of the order's rounds (one read of the state words each)
            for _ in range(GE_ROUNDS_PER_READ):  # driver-loop: over the rounds of a group
                ctx.enqueue_function[gfk_order_kernel](h, t, ea, eb, so, ws, Int64(n), Int32(run.sort), Int64(nb),
                                                       grid_dim=_grid(nb), block_dim=GE_TPB)
                ctx.enqueue_function[gfk_order_far_kernel](h, t, q, z, so, ws, Int64(n), Int64(owed),
                                                           grid_dim=_grid(owed), block_dim=GE_TPB)
            ctx.enqueue_copy(dst_ptr=_ip(sol), src_buf=sob)
            ctx.synchronize()
            var working = False
            for b in range(nb):  # small-loop(the stack's pencils: one word each per read)
                if sol[b * GF_STATE + SO_DONE] == 0:
                    working = True
            if not working:
                break
        _ = sob^  # read by the queued launches and copies above: named past the drain
        _ = wsb^
        # (the loop ended on a wait: a refusal here leaves no work queued)
        _order_settle(run, sol, fields)
    _device_pass(ctx, h, t, q, z, rec, mark, n, units, True)
    ctx.enqueue_function[gfk_unitary_kernel](h, t, w, val, Int64(n), Int64(units), grid_dim=_grid(units),
                                             block_dim=GE_TPB)
    var width = 2 if run.complex else 1
    var shape = _shape(run.batch, n, n)
    var to = List[Int]()  # by field: its address, host words or (`run.answers`) device words
    for which in range(GF_SDIM):  # small-loop(the answers, in the RESULT's order)
        if len(run.answers) > 0:
            to.append(run.answers[which])
        elif which == GF_ALPHA or which == GF_BETA:
            to.append(fields.alloc(which, _shape(run.batch, 0, n)) if run.values else 0)
        else:
            to.append(fields.alloc(which, shape))
    var values = units if run.values else 1
    var alb = ctx.enqueue_create_buffer[DType.float32](2 * values)
    var beb = ctx.enqueue_create_buffer[DType.float32](width * values)
    if run.values:
        ctx.enqueue_function[gfk_values_kernel](val, ea, eb, _dfp(alb), _dfp(beb), Int64(n),
                                                Int32(1 if run.complex else 0), Int64(units), grid_dim=_grid(units),
                                                block_dim=GE_TPB)
        _answer(ctx, run, to[GF_ALPHA], alb, 2 * values)
        _answer(ctx, run, to[GF_BETA], beb, width * values)
    if run.complex:
        var sb = ctx.enqueue_create_buffer[DType.float32](2 * total)
        var pb = ctx.enqueue_create_buffer[DType.float32](2 * total)
        var qcb = ctx.enqueue_create_buffer[DType.float32](2 * total)
        var zcb = ctx.enqueue_create_buffer[DType.float32](2 * total)
        ctx.enqueue_function[gfk_form_kernel](h, t, w, val, ea, eb, _dfp(sb), _dfp(pb), Int64(n), Int64(total),
                                              grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.enqueue_function[gfk_factor_kernel](h, q, z, w, _dfp(qcb), _dfp(zcb), Int64(n), Int64(total),
                                                grid_dim=_grid(total), block_dim=GE_TPB)
        _answer(ctx, run, to[GF_AA], sb, 2 * total)
        _answer(ctx, run, to[GF_BB], pb, 2 * total)
        _answer(ctx, run, to[GF_Q], qcb, 2 * total)
        _answer(ctx, run, to[GF_Z], zcb, 2 * total)
        ctx.synchronize()
        _ = sb^
        _ = pb^
        _ = qcb^
        _ = zcb^
    else:
        ctx.enqueue_function[gek_scale_kernel[DType.float32]](h, ea, Int32(-1), Int64(cells), Int64(total), grid_dim=_grid(total),
                                               block_dim=GE_TPB)
        ctx.enqueue_function[gek_scale_kernel[DType.float32]](t, eb, Int32(-1), Int64(cells), Int64(total), grid_dim=_grid(total),
                                               block_dim=GE_TPB)
        _answer(ctx, run, to[GF_AA], hb, total)
        _answer(ctx, run, to[GF_BB], tb, total)
        _answer(ctx, run, to[GF_Q], qb, total)
        _answer(ctx, run, to[GF_Z], zb, total)
        ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = recb^
    _ = markb^
    _ = wb^
    _ = valb^
    _ = alb^
    _ = beb^
