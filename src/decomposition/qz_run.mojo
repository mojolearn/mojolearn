# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUN OF linalg.eig AND eigvals WITH b (audit w729a, 2026-12-23), the generalized problem A x = lambda B x, on the
host column and on this library's GPU: nb pencils of order n, float32, through the one body decomposition/qz_cells.mojo
(its module note names the steps) and on the helpers of decomposition/eig_general_run.mojo (`GeRun`, the scale, the
identity, the grid). Every unit is a function of the cells, called by the host's tasks and by the kernels alike.

THE HOST COLUMN. A stack is one task per pencil; a single pencil runs on the calling thread and splits its lines over
the cores. THE GPU. One launch per stage over the whole stack: the scales, two launches per step of B's factorization
(the reflector; every line it touches), four per column of the reduction (the row rotations; their lines; the column
rotations; their lines), the thresholds, then the QZ rounds, each one block per pencil for the sweep's batches on the
window's columns and one thread per line for the rest, then one thread per eigenvalue and per eigenvector. The host
reads the pencils' state words once every GE_ROUNDS_PER_READ rounds and nothing else before the answers. Host loops on
the GPU path are over the factorization's steps, the reduction's columns and the rounds.

linalg.qz, ordqz and the Riccati solvers take the same iteration with both factors (`gq_run_host[True]`, `gq_run_device
[True]`: PENCIL, a compile-time choice) and other answers: decomposition/qz_form_run.mojo.

CARE: Q only for left vectors, Z only for right ones, the lines outside the active window only when a vector is wanted.
No state: a second binary compiling this file holds nothing; the device context is the tridiagonal functions'."""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext

from core.fn_entry_kit import FnResult, FN_F32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.neural_context import process_ctx
from decomposition.eig_general_cells import (
    GE_HOST_STEPS, GE_NONE, GE_STATE, GE_STEPS, GE_ST_COMPLEX, GE_ST_DONE, GE_ST_KIND, GE_ST_TOP, GE_ST_WIN, GE_SWEEP,
    ge_batch_edge, ge_house, ge_house_columns, ge_house_line,
)
from decomposition.eig_general_run import (
    GE_ROUNDS_PER_READ, GE_TEAM, GE_TPB, GeRun, gek_exponent_kernel, gek_eye_kernel, gek_rowmax_kernel,
    gek_scale_kernel, _dfp, _dip, _fp, _gid, _grid, _host_prepare, _ip, _settle, _shape, _state_words,
)
from decomposition.qz_cells import (
    GQ_STEP, gq_advance, gq_chase, gq_far_unit, gq_left_chain, gq_left_columns, gq_left_line, gq_reduce_left_unit,
    gq_reduce_right_unit, gq_right_chain, gq_round, gq_rows_columns, gq_square_sum, gq_thresholds, gq_value_unit,
    gq_vector_unit, gq_work_words,
)
from decomposition.qz_form_run import gf_device_answers, gf_host_answers
from core.device_lent import LentAnswers
from decomposition.tridiag_fn_run import TD_CTX_SLOT, td_answer, td_source
from x_decomp.cells import F32Ptr, I32Ptr


# ---------------------------------------------------------------- the host column


def _host_eye(z: F32Ptr, n: Int):
    for r in range(n):  # small-loop(the identity's diagonal; the words are zero)
        z.unsafe_store(r * n + r, Float32(1.0))


def _host_factor(h: F32Ptr, t: F32Ptr, q: F32Ptr, n: Int, wantq: Bool, rf: F32Ptr):
    """B = Q T, A = Q H. rf: the reflector, n running sums for each of H and T, tau."""
    var sums = rf.unsafe_offset(n)
    var tau_at = rf.unsafe_offset(3 * n)
    for k in range(n - 1):  # driver-loop: over the factorization's steps (each reflector reads the last one's answer)
        ge_house(t, rf, tau_at, n, k, k)
        var tau = tau_at.unsafe_load(0)
        if tau == Float32(0.0):
            continue
        var m = n - k
        var tasks = host_predict_task_count_work(n, 8 * m * n)
        var chunk = host_predict_chunk(n, tasks)

        def columns(u: Int) {imm h, imm t, imm rf, imm tau, imm n, imm k, imm chunk, imm sums}:
            var lo = u * chunk
            var hi = min(lo + chunk, n)
            ge_house_columns(h, rf, tau, n, k, lo, hi, sums)
            if max(lo, k + 1) < hi:
                ge_house_columns(t, rf, tau, n, k, max(lo, k + 1), hi, sums.unsafe_offset(n))

        host_parallelize(columns, tasks)
        if wantq:

            def rows(r: Int) {imm q, imm rf, imm tau, imm n, imm k}:
                ge_house_line(q.unsafe_offset(r * n), 1, rf, tau, n, k)

            host_parallelize(rows, n, 4 * m * n)


def _host_reduce(h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, n: Int, wantq: Bool, wantz: Bool, rf: F32Ptr):
    """H upper Hessenberg, T upper triangular."""
    for j in range(n - 2):  # driver-loop: over the reduction's columns (each one's rotations read the last one's words)
        gq_left_chain(h, n, j, rf)
        var m = n - j - 2
        var tasks = host_predict_task_count_work(n - j - 1, 20 * m * n)
        var chunk = host_predict_chunk(n - j - 1, tasks)

        def columns(u: Int) {imm h, imm t, imm n, imm j, imm chunk, imm rf}:
            var lo = j + 1 + u * chunk
            var hi = min(lo + chunk, n)
            gq_left_columns(h, n, j, lo, hi, False, rf)
            gq_left_columns(t, n, j, lo, hi, True, rf)

        host_parallelize(columns, tasks)
        if wantq:

            def q_rows(r: Int) {imm q, imm n, imm j, imm rf}:
                gq_left_line(q.unsafe_offset(r * n), 1, n - 1, j, rf)

            host_parallelize(q_rows, n, 10 * m * n)
        gq_right_chain(t, n, j, rf)
        var lines = 3 * n if wantz else 2 * n

        def rows(u: Int) {imm h, imm t, imm z, imm n, imm j, imm rf}:
            gq_reduce_right_unit(u, n, j, h, t, z, rf)

        host_parallelize(rows, lines, 10 * m * lines)


def _host_thresholds(h: F32Ptr, t: F32Ptr, hs: F32Ptr, ts: F32Ptr, n: Int, rf: F32Ptr):
    """`gq_thresholds`, the rows' sums of squares in hs and ts."""

    def squares(r: Int) {imm h, imm t, imm hs, imm ts, imm n}:
        hs.unsafe_store(r, gq_square_sum(h.unsafe_offset(r * n), n))
        ts.unsafe_store(r, gq_square_sum(t.unsafe_offset(r * n), n))

    host_parallelize(squares, n, 2 * n * n)
    gq_thresholds(hs, ts, n, rf)


def _host_iterate(h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, n: Int, wantq: Bool, wantz: Bool, ar: F32Ptr, ai: F32Ptr,
                  be: F32Ptr, block: I32Ptr, st: I32Ptr, rf: F32Ptr):
    """The QZ iteration to the end of one pencil: the rounds of `gq_round`, their lines split over the cores."""
    var whole = wantq or wantz
    var last = 4 * n if wantz else (3 * n if wantq else 2 * n)
    while st.unsafe_load(GE_ST_DONE) == Int32(0):  # driver-loop: over the rounds (each starts from the last one's words)
        gq_advance(h, t, n, ar, ai, be, block, st, rf)
        var kind = Int(st.unsafe_load(GE_ST_KIND))
        if kind == GE_NONE:
            continue
        var top = Int(st.unsafe_load(GE_ST_TOP))
        var bottom = Int(st.unsafe_load(GE_ST_WIN))
        var steps = 1
        var first = 0
        if kind == GE_SWEEP:
            # the batches take the columns right of the window along
            first = n
            steps = bottom - top
            var end_column = n if whole else bottom + 1
            var k0 = top
            while k0 < bottom:  # driver-loop: over the sweep's batches (each reads the last one's words)
                var k1 = min(k0 + GE_HOST_STEPS, bottom)
                gq_chase(h, t, n, k0, k1, top, bottom, rf)
                var from_column = ge_batch_edge(k1, bottom) + 1
                var columns = end_column - from_column
                if columns > 0:
                    var parts = host_predict_task_count_work(columns, 20 * (k1 - k0) * columns)
                    var each = host_predict_chunk(columns, parts)

                    def near(u: Int) {imm h, imm t, imm n, imm k0, imm k1, imm from_column, imm end_column, imm each,
                                      imm bottom, imm rf}:
                        var lo = from_column + u * each
                        var hi = min(lo + each, end_column)
                        gq_rows_columns(h, n, k0, k1, lo, hi, bottom, rf)
                        gq_rows_columns(t, n, k0, k1, lo, hi, bottom, rf)

                    host_parallelize(near, parts)
                k0 = k1
        var count = last - first
        var tasks = host_predict_task_count_work(count, 30 * steps * count)
        var chunk = host_predict_chunk(count, tasks)

        def lines(u: Int) {imm h, imm t, imm q, imm z, imm n, imm whole, imm wantq, imm wantz, imm st, imm rf, imm first,
                           imm last, imm chunk}:
            for i in range(first + u * chunk, min(first + (u + 1) * chunk, last)):  # parallel: this task's lines
                gq_far_unit[GE_HOST_STEPS](i, n, h, t, q, z, st, rf, whole, wantq, wantz)

        host_parallelize(lines, tasks)


def _host_vectors[LEFT: Bool, REAL: Bool](run: GeRun, h: F32Ptr, t: F32Ptr, z: F32Ptr, zero: I32Ptr, ar: F32Ptr,
                                          ai: F32Ptr, be: F32Ptr, block: I32Ptr, dst: F32Ptr):
    """The left or right eigenvectors, one task per eigenvalue."""
    var n = run.n
    var cells = n * n
    comptime width = 1 if REAL else 2
    var total = run.nb * n
    var scratch = List[Float32](unsafe_uninit_length=total * 2 * n)
    var x = _fp(scratch)

    def vector(u: Int) {imm h, imm t, imm z, imm zero, imm ar, imm ai, imm be, imm block, imm dst, imm x, imm n,
                        imm cells}:
        var b = u // n
        var at = b * n
        gq_vector_unit[LEFT, REAL](u - at, n, h.unsafe_offset(b * cells), t.unsafe_offset(b * cells), z.unsafe_offset(b * cells), x.unsafe_offset(u * 2 * n), zero, ar.unsafe_offset(at),
                                   ai.unsafe_offset(at), be.unsafe_offset(at), block.unsafe_offset(at), dst.unsafe_offset(width * b * cells))

    host_parallelize(vector, total, 5 * cells * total)
    _ = len(scratch)  # read through its pointer by the tasks above


def _host_answers(run: GeRun, h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, zero: I32Ptr, ar: F32Ptr, ai: F32Ptr,
                  be: F32Ptr, block: I32Ptr, ea: I32Ptr, eb: I32Ptr, st: I32Ptr, found: Bool,
                  mut fields: FnResult) raises:
    """eig's and eigvals' answers from the iteration's words."""
    var n = run.n
    var units = run.nb * n
    var rows = 2 if run.homogeneous else 1
    var homogeneous = run.homogeneous
    var w = F32Ptr(unsafe_from_address=fields.alloc(0, _shape(run.batch, 2 if homogeneous else 0, n)))

    def values(u: Int) {imm n, imm rows, imm ar, imm ai, imm be, imm ea, imm eb, imm st, imm homogeneous, imm w}:
        var b = u // n
        gq_value_unit(u - b * n, n, ar.unsafe_offset(b * n), ai.unsafe_offset(b * n), be.unsafe_offset(b * n), Int(ea.unsafe_load(b)), Int(eb.unsafe_load(b)),
                      st.unsafe_load(b * GE_STATE + GE_ST_COMPLEX) != Int32(0), homogeneous, w.unsafe_offset(2 * rows * b * n))

    host_parallelize(values, units, 4 * units)
    if not found:
        fields.dtypes[1] = FN_F32
        fields.dtypes[2] = FN_F32
    if run.left:
        var at = F32Ptr(unsafe_from_address=fields.alloc(1, _shape(run.batch, n, n)))
        if found:
            _host_vectors[True, False](run, h, t, q, zero, ar, ai, be, block, at)
        else:
            _host_vectors[True, True](run, h, t, q, zero, ar, ai, be, block, at)
    if run.right:
        var at = F32Ptr(unsafe_from_address=fields.alloc(2, _shape(run.batch, n, n)))
        if found:
            _host_vectors[False, False](run, h, t, z, zero, ar, ai, be, block, at)
        else:
            _host_vectors[False, True](run, h, t, z, zero, ar, ai, be, block, at)


def gq_run_host[PENCIL: Bool = False](run: GeRun, mut fields: FnResult) raises:
    """The call on the host's cores (module note). PENCIL: linalg.qz's and ordqz's answers instead of eig's
    (decomposition/qz_form_run.mojo; run.left and run.right are then both set)."""
    var nb = run.nb
    var n = run.n
    var cells = n * n
    var total = nb * cells
    var units = nb * n
    var wantq = run.left
    var wantz = run.right
    var src_a = F32Ptr(unsafe_from_address=run.a)
    var src_b = F32Ptr(unsafe_from_address=run.b)
    var hl = List[Float32](unsafe_uninit_length=total)
    var tl = List[Float32](unsafe_uninit_length=total)
    var ql = List[Float32](length=total if wantq else 1, fill=Float32(0.0))
    var zl = List[Float32](length=total if wantz else 1, fill=Float32(0.0))
    var arl = List[Float32](length=units, fill=Float32(0.0))
    var ail = List[Float32](length=units, fill=Float32(0.0))
    var bel = List[Float32](length=units, fill=Float32(0.0))
    var rfl = List[Float32](length=nb * gq_work_words(n), fill=Float32(0.0))
    var eal = List[Int32](length=nb, fill=Int32(0))
    var ebl = List[Int32](length=nb, fill=Int32(0))
    var bll = List[Int32](length=units, fill=Int32(0))
    var zerol = List[Int32](length=n, fill=Int32(0))
    var stl = _state_words(nb, n)
    var h = _fp(hl)
    var t = _fp(tl)
    var q = _fp(ql)
    var z = _fp(zl)
    var ar = _fp(arl)
    var ai = _fp(ail)
    var be = _fp(bel)
    var rf = _fp(rfl)
    var ea = _ip(eal)
    var eb = _ip(ebl)
    var block = _ip(bll)
    var zero = _ip(zerol)
    var st = _ip(stl)

    def pencil(b: Int) {imm src_a, imm src_b, imm h, imm t, imm q, imm z, imm ar, imm ai, imm be, imm rf, imm ea, imm eb,
                        imm block, imm st, imm n, imm cells, imm wantq, imm wantz}:
        var hb = h.unsafe_offset(b * cells)
        var tb = t.unsafe_offset(b * cells)
        var qb = q.unsafe_offset(b * cells) if wantq else q
        var zb = z.unsafe_offset(b * cells) if wantz else z
        var work = rf.unsafe_offset(b * gq_work_words(n))
        ea.unsafe_store(b, Int32(_host_prepare(src_a.unsafe_offset(b * cells), hb, n, work)))
        eb.unsafe_store(b, Int32(_host_prepare(src_b.unsafe_offset(b * cells), tb, n, work)))
        if wantq:
            _host_eye(qb, n)
        if wantz:
            _host_eye(zb, n)
        _host_factor(hb, tb, qb, n, wantq, work)
        _host_reduce(hb, tb, qb, zb, n, wantq, wantz, work)
        _host_thresholds(hb, tb, ar.unsafe_offset(b * n), ai.unsafe_offset(b * n), n, work)
        _host_iterate(hb, tb, qb, zb, n, wantq, wantz, ar.unsafe_offset(b * n), ai.unsafe_offset(b * n), be.unsafe_offset(b * n), block.unsafe_offset(b * n),
                      st.unsafe_offset(b * GE_STATE), work)

    host_parallelize(pencil, nb, 40 * n * total)
    var found = _settle(run, stl)
    comptime if PENCIL:
        gf_host_answers(run, h, t, q, z, ea, eb, fields)
    else:
        _host_answers(run, h, t, q, z, zero, ar, ai, be, block, ea, eb, st, found, fields)
    _ = len(hl)  # every list is read through its pointer by the tasks above
    _ = len(tl)
    _ = len(ql)
    _ = len(zl)
    _ = len(arl)
    _ = len(ail)
    _ = len(bel)
    _ = len(rfl)
    _ = len(eal)
    _ = len(ebl)
    _ = len(bll)
    _ = len(zerol)
    _ = len(stl)


# ---------------------------------------------------------------- the device column


def gqk_house_kernel(t: F32Ptr, rf: F32Ptr, n: Int64, k: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        var work = rf.unsafe_offset(b * gq_work_words(Int(n)))
        ge_house(t.unsafe_offset(b * Int(n) * Int(n)), work, work.unsafe_offset(3 * Int(n)), Int(n), Int(k), Int(k))


def gqk_house_lines_kernel(h: F32Ptr, t: F32Ptr, q: F32Ptr, rf: F32Ptr, n_in: Int64, k: Int64, lines: Int64,
                           total: Int64):
    """Unit t: of its pencil's lines, column u of H, u - n of T (right of the step's own), row u - 2 n of Q."""
    var i = _gid()
    if i < Int(total):
        var n = Int(n_in)
        var b = i // Int(lines)
        var u = i - b * Int(lines)
        var work = rf.unsafe_offset(b * gq_work_words(n))
        var tau = work.unsafe_load(3 * n)
        if tau == Float32(0.0) or (u >= n and u <= n + Int(k)):
            return
        if u < n:
            ge_house_line(h.unsafe_offset(b * n * n + u), n, work, tau, n, Int(k))
        elif u < 2 * n:
            ge_house_line(t.unsafe_offset(b * n * n + u - n), n, work, tau, n, Int(k))
        else:
            ge_house_line(q.unsafe_offset(b * n * n + (u - 2 * n) * n), 1, work, tau, n, Int(k))


def gqk_chain_kernel(h: F32Ptr, t: F32Ptr, rf: F32Ptr, n: Int64, j: Int64, right: Int32, nb: Int64):
    """The lead of a column's row rotations (right 0), or of its column rotations."""
    var b = _gid()
    if b < Int(nb):
        var work = rf.unsafe_offset(b * gq_work_words(Int(n)))
        if right == Int32(0):
            gq_left_chain(h.unsafe_offset(b * Int(n) * Int(n)), Int(n), Int(j), work)
        else:
            gq_right_chain(t.unsafe_offset(b * Int(n) * Int(n)), Int(n), Int(j), work)


def gqk_left_kernel(h: F32Ptr, t: F32Ptr, q: F32Ptr, rf: F32Ptr, n: Int64, j: Int64, lines: Int64, total: Int64):
    var i = _gid()
    if i < Int(total):
        var b = i // Int(lines)
        var at = b * Int(n) * Int(n)
        var qb = q
        if Int(lines) > 2 * Int(n):
            qb = q.unsafe_offset(at)
        gq_reduce_left_unit(i - b * Int(lines), Int(n), Int(j), h.unsafe_offset(at), t.unsafe_offset(at), qb, rf.unsafe_offset(b * gq_work_words(Int(n))))


def gqk_right_kernel(h: F32Ptr, t: F32Ptr, z: F32Ptr, rf: F32Ptr, n: Int64, j: Int64, lines: Int64, total: Int64):
    var i = _gid()
    if i < Int(total):
        var b = i // Int(lines)
        var at = b * Int(n) * Int(n)
        var zb = z
        if Int(lines) > 2 * Int(n):
            zb = z.unsafe_offset(at)
        gq_reduce_right_unit(i - b * Int(lines), Int(n), Int(j), h.unsafe_offset(at), t.unsafe_offset(at), zb, rf.unsafe_offset(b * gq_work_words(Int(n))))


def gqk_squares_kernel(h: F32Ptr, t: F32Ptr, hs: F32Ptr, ts: F32Ptr, n: Int64, units: Int64):
    var r = _gid()
    if r < Int(units):
        hs.unsafe_store(r, gq_square_sum(h.unsafe_offset(r * Int(n)), Int(n)))
        ts.unsafe_store(r, gq_square_sum(t.unsafe_offset(r * Int(n)), Int(n)))


def gqk_thresholds_kernel(hs: F32Ptr, ts: F32Ptr, rf: F32Ptr, n: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        gq_thresholds(hs.unsafe_offset(b * Int(n)), ts.unsafe_offset(b * Int(n)), Int(n), rf.unsafe_offset(b * gq_work_words(Int(n))))


def gqk_round_kernel(h: F32Ptr, t: F32Ptr, ar: F32Ptr, ai: F32Ptr, be: F32Ptr, block: I32Ptr, st: I32Ptr, rf: F32Ptr,
                     n: Int64):
    """One block per pencil: its threads share the round's columns (dev_barrier between the batches)."""
    var b = Int(block_idx.x)
    var at = b * Int(n)
    gq_round(Int(thread_idx.x), GE_TEAM, h.unsafe_offset(at * Int(n)), t.unsafe_offset(at * Int(n)), Int(n), ar.unsafe_offset(at), ai.unsafe_offset(at), be.unsafe_offset(at), block.unsafe_offset(at),
             st.unsafe_offset(b * GE_STATE), rf.unsafe_offset(b * gq_work_words(Int(n))))


def gqk_far_kernel(h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, st: I32Ptr, rf: F32Ptr, n: Int64, wantq: Int32,
                   wantz: Int32, first: Int64, lines: Int64, total: Int64):
    """Unit i: line `first` + (i mod lines) of its pencil (`gq_far_unit`)."""
    var i = _gid()
    if i < Int(total):
        var b = i // Int(lines)
        var at = b * Int(n) * Int(n)
        var left = wantq != Int32(0)
        var right = wantz != Int32(0)
        gq_far_unit[GE_STEPS](Int(first) + i - b * Int(lines), Int(n), h.unsafe_offset(at), t.unsafe_offset(at), q.unsafe_offset(at if left else 0),
                              z.unsafe_offset(at if right else 0), st.unsafe_offset(b * GE_STATE), rf.unsafe_offset(b * gq_work_words(Int(n))),
                              left or right, left, right)


def gqk_values_kernel(ar: F32Ptr, ai: F32Ptr, be: F32Ptr, ea: I32Ptr, eb: I32Ptr, st: I32Ptr, w: F32Ptr, n: Int64,
                      homogeneous: Int32, units: Int64):
    var u = _gid()
    if u < Int(units):
        var b = u // Int(n)
        var at = b * Int(n)
        var rows = 2 if homogeneous != Int32(0) else 1
        gq_value_unit(u - at, Int(n), ar.unsafe_offset(at), ai.unsafe_offset(at), be.unsafe_offset(at), Int(ea.unsafe_load(b)), Int(eb.unsafe_load(b)),
                      st.unsafe_load(b * GE_STATE + GE_ST_COMPLEX) != Int32(0), homogeneous != Int32(0),
                      w.unsafe_offset(2 * rows * at))


def gqk_vector_kernel[LEFT: Bool, REAL: Bool](h: F32Ptr, t: F32Ptr, z: F32Ptr, x: F32Ptr, zero: I32Ptr, ar: F32Ptr,
                                              ai: F32Ptr, be: F32Ptr, block: I32Ptr, vec: F32Ptr, n: Int64,
                                              units: Int64):
    var u = _gid()
    if u < Int(units):
        var b = u // Int(n)
        var at = b * Int(n)
        var cells = at * Int(n)
        comptime width = 1 if REAL else 2
        gq_vector_unit[LEFT, REAL](u - at, Int(n), h.unsafe_offset(cells), t.unsafe_offset(cells), z.unsafe_offset(cells), x.unsafe_offset(u * 2 * Int(n)), zero, ar.unsafe_offset(at),
                                   ai.unsafe_offset(at), be.unsafe_offset(at), block.unsafe_offset(at), vec.unsafe_offset(width * cells))


def _launch_vectors[LEFT: Bool](ctx: DeviceContext, real: Bool, h: F32Ptr, t: F32Ptr, z: F32Ptr, x: F32Ptr,
                                zero: I32Ptr, ar: F32Ptr, ai: F32Ptr, be: F32Ptr, block: I32Ptr, vec: F32Ptr, n: Int,
                                units: Int) raises:
    """One thread per eigenvalue (the caller holds every buffer to its own wait)."""
    if real:
        ctx.enqueue_function[gqk_vector_kernel[LEFT, True]](h, t, z, x, zero, ar, ai, be, block, vec, Int64(n),
                                                            Int64(units), grid_dim=_grid(units), block_dim=GE_TPB)
    else:
        ctx.enqueue_function[gqk_vector_kernel[LEFT, False]](h, t, z, x, zero, ar, ai, be, block, vec, Int64(n),
                                                             Int64(units), grid_dim=_grid(units), block_dim=GE_TPB)


def _device_answers(ctx: DeviceContext, run: GeRun, h: F32Ptr, t: F32Ptr, q: F32Ptr, z: F32Ptr, zero: I32Ptr,
                    ar: F32Ptr, ai: F32Ptr, be: F32Ptr, block: I32Ptr, ea: I32Ptr, eb: I32Ptr, st: I32Ptr, found: Bool,
                    mut fields: FnResult) raises:
    """eig's and eigvals' answers from the iteration's words (the caller holds them), on the device when a or b lies there
    (lane w910a). It ends on a wait."""
    var kept = len(run.wholes) == 1  # the right vectors go to the caller's buffer (GeRun.wholes)
    var stays = run.there != 0 and not kept
    var answers = LentAnswers(stays)
    var n = run.n
    var units = run.nb * n
    var total = units * n
    var wantq = run.left
    var wantz = run.right
    var rows = 2 if run.homogeneous else 1
    var wb = ctx.enqueue_create_buffer[DType.float32](2 * rows * units)
    ctx.enqueue_function[gqk_values_kernel](ar, ai, be, ea, eb, st, _dfp(wb), Int64(n),
                                            Int32(1 if run.homogeneous else 0), Int64(units), grid_dim=_grid(units),
                                            block_dim=GE_TPB)
    var w_at = answers.alloc(fields, 0, _shape(run.batch, 2 if run.homogeneous else 0, n))
    td_answer(ctx, wb, w_at, 2 * rows * units, stays, FN_F32)
    if not found:
        fields.dtypes[1] = FN_F32
        fields.dtypes[2] = FN_F32
    var width = 2 if found else 1
    var xb = ctx.enqueue_create_buffer[DType.float32](2 * total if wantq or wantz else 1)
    var vlb = ctx.enqueue_create_buffer[DType.float32](width * total if wantq else 1)
    var vrb = run.wholes[0].copy() if kept else ctx.enqueue_create_buffer[DType.float32](width * total if wantz else 1)
    if wantq:
        _launch_vectors[True](ctx, not found, h, t, q, _dfp(xb), zero, ar, ai, be, block, _dfp(vlb), n, units)
        var vl_at = answers.alloc(fields, 1, _shape(run.batch, n, n))
        td_answer(ctx, vlb, vl_at, width * total, stays, FN_F32)
    if wantz:
        _launch_vectors[False](ctx, not found, h, t, z, _dfp(xb), zero, ar, ai, be, block, _dfp(vrb), n, units)
        if not kept:
            var vr_at = answers.alloc(fields, 2, _shape(run.batch, n, n))
            td_answer(ctx, vrb, vr_at, width * total, stays, FN_F32)
    ctx.synchronize()
    answers.give(fields)
    _ = wb^  # read by the queued launches and copies above: named past the drain
    _ = xb^
    _ = vlb^
    _ = vrb^


def gq_run_device[PENCIL: Bool = False](run: GeRun, mut fields: FnResult) raises:
    """The call on this library's GPU (module note): two uploads, the stages' launches, the state words read once every
    GE_ROUNDS_PER_READ rounds, one download of each answer. PENCIL: as `gq_run_host`'s."""
    var nb = run.nb
    var n = run.n
    var cells = n * n
    var total = nb * cells
    var units = nb * n
    var wantq = run.left
    var wantz = run.right
    var ctx = process_ctx[TD_CTX_SLOT]()
    var hb = ctx.enqueue_create_buffer[DType.float32](total)
    var tb = ctx.enqueue_create_buffer[DType.float32](total)
    td_source(ctx, hb, run.a, total, run.there & 1 != 0)
    td_source(ctx, tb, run.b, total, run.there & 2 != 0)
    var qb = ctx.enqueue_create_buffer[DType.float32](total if wantq else 1)
    var zb = ctx.enqueue_create_buffer[DType.float32](total if wantz else 1)
    var arb = ctx.enqueue_create_buffer[DType.float32](units)
    var aib = ctx.enqueue_create_buffer[DType.float32](units)
    var beb = ctx.enqueue_create_buffer[DType.float32](units)
    var rfb = ctx.enqueue_create_buffer[DType.float32](nb * gq_work_words(n))
    var eab = ctx.enqueue_create_buffer[DType.int32](nb)
    var ebb = ctx.enqueue_create_buffer[DType.int32](nb)
    var blb = ctx.enqueue_create_buffer[DType.int32](units)
    var zerob = ctx.enqueue_create_buffer[DType.int32](n)
    zerob.enqueue_fill(Int32(0))
    var stl = _state_words(nb, n)
    var stb = ctx.enqueue_create_buffer[DType.int32](nb * GE_STATE)
    ctx.enqueue_copy(dst_buf=stb, src_ptr=_ip(stl))
    var h = _dfp(hb)
    var t = _dfp(tb)
    var q = _dfp(qb)
    var z = _dfp(zb)
    var ar = _dfp(arb)
    var ai = _dfp(aib)
    var be = _dfp(beb)
    var rf = _dfp(rfb)
    var ea = _dip(eab)
    var eb = _dip(ebb)
    var block = _dip(blb)
    var st = _dip(stb)
    # the scales (the rows' maxima in ar and ai, which the iteration writes later)
    ctx.enqueue_function[gek_rowmax_kernel[DType.float32]](h, ar, Int64(n), Int64(units), grid_dim=_grid(units), block_dim=GE_TPB)
    ctx.enqueue_function[gek_rowmax_kernel[DType.float32]](t, ai, Int64(n), Int64(units), grid_dim=_grid(units), block_dim=GE_TPB)
    ctx.enqueue_function[gek_exponent_kernel[DType.float32]](ar, ea, Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=GE_TPB)
    ctx.enqueue_function[gek_exponent_kernel[DType.float32]](ai, eb, Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=GE_TPB)
    ctx.enqueue_function[gek_scale_kernel[DType.float32]](h, ea, Int32(1), Int64(cells), Int64(total), grid_dim=_grid(total),
                                           block_dim=GE_TPB)
    ctx.enqueue_function[gek_scale_kernel[DType.float32]](t, eb, Int32(1), Int64(cells), Int64(total), grid_dim=_grid(total),
                                           block_dim=GE_TPB)
    if wantq:
        ctx.enqueue_function[gek_eye_kernel[DType.float32]](q, Int64(n), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
    if wantz:
        ctx.enqueue_function[gek_eye_kernel[DType.float32]](z, Int64(n), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
    var left_lines = 3 * n if wantq else 2 * n
    var right_lines = 3 * n if wantz else 2 * n
    var left_total = nb * left_lines
    var right_total = nb * right_lines
    for k in range(n - 1):  # driver-loop: over the factorization's steps
        ctx.enqueue_function[gqk_house_kernel](t, rf, Int64(n), Int64(k), Int64(nb), grid_dim=_grid(nb),
                                               block_dim=GE_TPB)
        ctx.enqueue_function[gqk_house_lines_kernel](h, t, q, rf, Int64(n), Int64(k), Int64(left_lines),
                                                     Int64(left_total), grid_dim=_grid(left_total), block_dim=GE_TPB)
    for j in range(n - 2):  # driver-loop: over the reduction's columns
        ctx.enqueue_function[gqk_chain_kernel](h, t, rf, Int64(n), Int64(j), Int32(0), Int64(nb), grid_dim=_grid(nb),
                                               block_dim=GE_TPB)
        ctx.enqueue_function[gqk_left_kernel](h, t, q, rf, Int64(n), Int64(j), Int64(left_lines), Int64(left_total),
                                              grid_dim=_grid(left_total), block_dim=GE_TPB)
        ctx.enqueue_function[gqk_chain_kernel](h, t, rf, Int64(n), Int64(j), Int32(1), Int64(nb), grid_dim=_grid(nb),
                                               block_dim=GE_TPB)
        ctx.enqueue_function[gqk_right_kernel](h, t, z, rf, Int64(n), Int64(j), Int64(right_lines), Int64(right_total),
                                               grid_dim=_grid(right_total), block_dim=GE_TPB)
    ctx.enqueue_function[gqk_squares_kernel](h, t, ar, ai, Int64(n), Int64(units), grid_dim=_grid(units),
                                             block_dim=GE_TPB)
    ctx.enqueue_function[gqk_thresholds_kernel](ar, ai, rf, Int64(n), Int64(nb), grid_dim=_grid(nb), block_dim=GE_TPB)
    # (`gq_far_unit`'s lines: columns, rows, Q, Z; without Z the last n are left out, without Q its n return at once)
    var last = 4 * n if wantz else (3 * n if wantq else 2 * n)
    var owed = nb * last
    while True:  # driver-loop: over the groups of rounds (one read of the state words each)
        for _ in range(GE_ROUNDS_PER_READ):  # driver-loop: over the rounds of a group
            ctx.enqueue_function[gqk_round_kernel](h, t, ar, ai, be, block, st, rf, Int64(n), grid_dim=nb,
                                                   block_dim=GE_TEAM)
            ctx.enqueue_function[gqk_far_kernel](h, t, q, z, st, rf, Int64(n), Int32(1 if wantq else 0),
                                                 Int32(1 if wantz else 0), Int64(0), Int64(last), Int64(owed),
                                                 grid_dim=_grid(owed), block_dim=GE_TPB)
        ctx.enqueue_copy(dst_ptr=_ip(stl), src_buf=stb)
        ctx.synchronize()
        var working = False
        for b in range(nb):  # small-loop(the stack's pencils: one word each per read)
            if stl[b * GE_STATE + GE_ST_DONE] == 0:
                working = True
        if not working:
            break
    # (the loop above ended on a wait: a refusal here leaves no work queued)
    var found = _settle(run, stl)
    comptime if PENCIL:
        gf_device_answers(ctx, run, hb, tb, qb, zb, ea, eb, fields)
    else:
        _device_answers(ctx, run, h, t, q, z, _dip(zerob), ar, ai, be, block, ea, eb, st, found, fields)
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = hb^
    _ = tb^
    _ = qb^
    _ = zb^
    _ = arb^
    _ = aib^
    _ = beb^
    _ = rfb^
    _ = eab^
    _ = ebb^
    _ = blb^
    _ = zerob^
    _ = stb^
    _ = len(stl)
